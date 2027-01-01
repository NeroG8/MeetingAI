"""Offline visual fixtures. Render with FFmpeg, measure the real scan/selection policy."""

from __future__ import annotations

import inspect
import subprocess
import tempfile
import time
from dataclasses import dataclass
from pathlib import Path

from . import __version__, keyframes, media, scan
from .errors import MeetingAIError
from .models import SCAN_VERSION, BriefManifest

WIDTH, HEIGHT = 960, 540
SUITE = "overlay-960x540-30fps-v1"
Box = tuple[int, int, int, int]


@dataclass(frozen=True)
class Flash:
    start: int
    length: int
    box: Box

    @property
    def end(self):
        return self.start + self.length


@dataclass(frozen=True)
class Clip:
    name: str
    seconds: int
    flashes: tuple[Flash, ...] = ()
    moving: bool = False


# Half-open time windows and pixel rectangles, specified before scanning.
_CORNER = (704, 34, 920, 90)
_SMALL = (820, 458, 876, 488)
_CENTER = (330, 192, 630, 334)
CLIPS = (
    Clip("static", 12),
    Clip("pointer", 10),
    Clip("motion-only", 12, moving=True),
    Clip(
        "toasts",
        18,
        (
            Flash(1100, 300, _CORNER),
            Flash(4600, 500, _CENTER),
            Flash(8100, 800, _SMALL),
            Flash(14400, 1500, _CORNER),
        ),
    ),
    Clip(
        "tiny",
        13,
        (
            Flash(2400, 300, _SMALL),
            Flash(5200, 600, (34, 34, 74, 58)),
            Flash(9200, 1200, (350, 400, 398, 430)),
        ),
    ),
    Clip(
        "game",
        18,
        (
            Flash(1600, 300, _CORNER),
            Flash(4300, 500, _SMALL),
            Flash(7600, 800, _CENTER),
            Flash(14200, 1500, _CORNER),
        ),
        moving=True,
    ),
    Clip(
        "motion-tail",
        12,
        (
            Flash(1800, 400, (64, 50, 244, 108)),
            Flash(5100, 700, _CORNER),
            Flash(10900, 500, _SMALL),
        ),
        moving=True,
    ),
)


def _make_clip(clip: Clip, path: Path) -> None:
    base = "testsrc2" if clip.moving else "color=c=0x1d2738"
    src = f"{base}{'=' if clip.moving else ':'}s={WIDTH}x{HEIGHT}:r=30:d={clip.seconds}"
    filters = [
        "drawbox=0:0:iw:24:0x334159:fill",
        "drawbox=0:ih-22:iw:22:0x334159:fill",
        "drawbox=10:35:12:ih-70:0x61708d:fill",
    ]
    targets = clip.flashes
    if clip.name == "pointer":
        # A small square moves, pauses briefly, then leaves the window.
        targets = tuple(
            Flash(400 + n * 200, 200, (x, y, x + 22, y + 22))
            for n in range(40)
            for x, y in [(44 + n * 20, 122 + (min(n, 39 - n) * 12))]
        )
    for f in targets:
        x, y, right, bottom = f.box
        w, h = right - x, bottom - y
        # Integer frame intervals avoid boundary jitter from floating-point comparisons.
        first, last = f.start * 30 // 1000, f.end * 30 // 1000 - 1
        gate = f"enable='between(n,{first},{last})'"
        filters.append(f"drawbox={x}:{y}:{w}:{h}:white:fill:{gate}")
        if clip.name != "pointer":
            filters.append(f"drawbox={x + 4}:{y + 4}:{w - 8}:6:0xd73030:fill:{gate}")
    cmd = [
        media.find_tool("ffmpeg"),
        "-v",
        "error",
        "-nostdin",
        "-n",
        "-f",
        "lavfi",
        "-i",
        src,
        "-vf",
        ",".join(filters),
        "-an",
        "-c:v",
        "libx264",
        "-threads",
        "1",
        "-preset",
        "ultrafast",
        "-crf",
        "18",
        "-pix_fmt",
        "yuv420p",
        str(path),
    ]
    made = subprocess.run(cmd, check=False, capture_output=True, timeout=60)
    if made.returncode:
        raise MeetingAIError(
            "video_unreadable",
            "Cannot generate offline eval fixture.",
            "Check that FFmpeg supports lavfi, drawbox and libx264.",
        )


def _area(box):
    return (box[2] - box[0]) * (box[3] - box[1])


def _intersection(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def _matches(f, event):
    overlap = max(0, min(f.end, event.end_ms) - max(f.start, event.start_ms))
    if overlap < 0.45 * max(f.length, event.end_ms - event.start_ms):
        return False
    b = event.bbox
    area = (
        b.x * WIDTH / 100,
        b.y * HEIGHT / 100,
        (b.x + b.w) * WIDTH / 100,
        (b.y + b.h) * HEIGHT / 100,
    )
    inter = _intersection(f.box, area)
    return inter >= 0.1 * (_area(f.box) + _area(area) - inter)


def _score(clip, detections, times, plans):
    unmatched = list(detections or [])
    rows = []
    for flash in clip.flashes:
        match = next((e for e in unmatched if _matches(flash, e)), None)
        if match is not None:
            unmatched.remove(match)
        overview = any(flash.start <= t < flash.end for t in times)
        detail = any(
            _intersection(p["box"], flash.box) >= 0.75 * _area(flash.box)
            and any(flash.start <= t < flash.end for t in p["times_ms"])
            for p in plans
        )
        rows.append(
            {
                "start_ms": flash.start,
                "duration_ms": flash.length,
                "detected": match is not None if detections is not None else None,
                "overview": overview,
                "planned_detail": detail,
                "covered": overview or detail,
            }
        )
    return rows, len(unmatched) if detections is not None else None


def _measure(clip: Clip, path: Path, variant: str) -> dict:
    _make_clip(clip, path)
    video = media.probe(path)
    if (video.width, video.height) != (WIDTH, HEIGHT) or abs(
        video.visual_duration_ms - clip.seconds * 1000
    ) > 50:
        raise MeetingAIError(
            "video_unreadable", "Generated fixture has unexpected dimensions or duration."
        )
    plans = []
    detections = None
    start = time.perf_counter()
    if variant == "E":
        times = list(range(0, clip.seconds * 1000, 15000))
    else:
        result = scan.scan_video(video)
        detections = [e for e in result.events if e.kind == "flash"]
        mode = "deep" if variant == "D" else "standard"
        opts = {} if variant == "A" else {"mode": mode, "max_frames": 0}
        if variant in ("C", "D"):
            from . import evidence

            reviews = evidence.prepare_replays(video, result, [], mode)
            opts["replay_times"] = tuple(r.anchor_ms for r in reviews)
        frames, unchanged = keyframes.select_frames(result, video.visual_duration_ms, [], **opts)
        times = [f.t_ms for f in frames]
        if variant in ("C", "D"):
            run = BriefManifest(
                run_id="00000000",
                run_dir=str(path.parent),
                fingerprint="",
                video=video,
                status="complete",
                speech="none (video has no audio)",
                scan_fps=result.scan_fps,
                min_flash_ms=result.min_flash_ms,
                states=result.states,
                events=result.events,
                frames=frames,
                unchanged=unchanged,
                segments=[],
                sheets=[],
                timings_ms={},
                mode=mode,
                pointers=result.pointers,
            )
            plans = evidence.plan(run, reviews)
    elapsed = round((time.perf_counter() - start) * 1000, 3)
    rows, extra = _score(clip, detections, times, plans)
    return {
        "clip": clip.name,
        "seconds": clip.seconds,
        "moving": clip.moving,
        "events": rows,
        "false_flashes": extra,
        "frame_times_ms": times,
        "sheets": (len(times) + 8) // 9,
        "planned_images": len(plans),
        "analysis_ms": elapsed,
    }


def _fraction(n, d):
    return round(n / d, 5) if d else None


def visual_report(variant):
    legacy = "mode" not in inspect.signature(keyframes.select_frames).parameters
    if variant != "E" and (variant == "A") != legacy:
        raise MeetingAIError(
            "invalid_args",
            "A requires a frozen v1 checkout. B/C/D require v2.",
            "Compare the saved v1 report instead of relabeling a v2 run.",
        )
    with tempfile.TemporaryDirectory(prefix="meetingai-eval-") as tmp:
        rows = [_measure(clip, Path(tmp) / f"{clip.name}.mkv", variant) for clip in CLIPS]
    events = [e for r in rows for e in r["events"]]
    moving = [e for r in rows if r["moving"] for e in r["events"]]
    seconds = sum(r["seconds"] for r in rows)
    false = sum(r["false_flashes"] for r in rows) if variant != "E" else None
    summary = {
        "seconds": seconds,
        "events": len(events),
        "detected": sum(e["detected"] for e in events) if variant != "E" else None,
        "flash_recall": _fraction(sum(bool(e["detected"]) for e in events), len(events))
        if variant != "E"
        else None,
        "false_flashes": false,
        "false_per_minute": _fraction(false * 60, seconds) if false is not None else None,
        "overview_hits": sum(e["overview"] for e in events),
        "evidence_hits": sum(e["covered"] for e in events),
        "evidence_coverage": _fraction(sum(e["covered"] for e in events), len(events)),
        "motion_coverage": _fraction(sum(e["covered"] for e in moving), len(moving)),
        "frames": sum(len(r["frame_times_ms"]) for r in rows),
        "sheets": sum(r["sheets"] for r in rows),
        "detail_images": sum(r["planned_images"] for r in rows),
        "analysis_ms": round(sum(r["analysis_ms"] for r in rows), 3),
    }
    return {
        "kind": "synthetic",
        "suite": SUITE,
        "variant": variant,
        "version": __version__,
        "scan_version": SCAN_VERSION,
        "summary": summary,
        "clips": rows,
        "scope": "Scan, frame selection and planned image geometry only. No rendered sheets, speech, agent, tokens, fees or end-to-end timing.",
    }
