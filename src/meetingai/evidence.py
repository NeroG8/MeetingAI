"""Plan a limited number of time-aligned strips. No remote inference or OCR by default."""

from __future__ import annotations

import math
import re
from bisect import bisect_left, bisect_right
from io import BytesIO
from operator import itemgetter
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from . import keyframes, media, replay, store
from .models import BriefManifest, Rect
from .timecode import format_timecode as tc

MODES = ("auto", "lite", "standard", "deep", "inspect")
_MOTION = keyframes.MOTION
_CHANGE = re.compile(
    r"点击|点了|点完|按了|按下|确认|松开|切换|消失|出现|之前|之后|刚才|闪|不对|报错|(?<![a-z])(?:errors?|click(?:ed|ing)?|press(?:ed|ing)?|before|after|flash\w*|disappear\w*)(?![a-z])",
    re.IGNORECASE,
)
_DETAIL = re.compile(
    r"数字|数值|参数|报错|文字|代码|生命值|属性|改成|改为|[0-9]|stack trace|value|setting|text|\bcheck\b",
    re.IGNORECASE,
)
_POSITIONS = {
    "top-right": (75, 25),
    "top-left": (25, 25),
    "bottom-right": (75, 75),
    "bottom-left": (25, 75),
    "center": (50, 50),
}
_DIRECTIONS = keyframes.REGION
_ZH = dict(zip(("右上", "左上", "右下", "左下", "中间", "中央"), (*_POSITIONS, "center")))


def resolve_mode(mode, result, segments):
    if mode not in MODES:
        raise ValueError(f"Unknown evidence mode {mode}")
    if mode != "auto":
        return mode
    request = " ".join(s.text for s in segments)
    if _MOTION.search(request) or any(
        replay.priority(s.text) for s in segments if not s.low_confidence
    ):
        return "deep"
    if _DETAIL.search(request) and _DIRECTIONS.search(request):
        return "standard"
    if not result.events and not getattr(result, "pointers", []) and not _CHANGE.search(request):
        return "lite"
    return "standard"


def _contextual_cues(run, matched=None):
    """Include action words even for segments with no pointing phrase."""
    found = (
        keyframes.contextual_cues(run.segments, run.events) if matched is None else list(matched)
    )
    seen = {id(s) for _, _, s, _ in found}
    for seg in run.segments:
        if id(seg) not in seen and any(p.search(seg.text) for p in (_CHANGE, _DETAIL, _MOTION)):
            found.append((seg.start_ms, seg.start_ms, seg, seg.text))
    return sorted(found, key=lambda x: x[0])


def cues(run, spoken=None):
    if spoken is None:
        spoken = _contextual_cues(run)
    return [(t, target, s) for t, target, s, _ in spoken]


def _pointer(run, t):
    points = [p for p in run.pointers if p["start_ms"] - 200 <= t <= p["end_ms"] + 600]
    return min(points, key=lambda p: abs(p["end_ms"] - t), default=None)


def _spoken_region(text):
    directions = {s.lower().replace(" ", "-") for s in _DIRECTIONS.findall(text)}
    if len(directions) == 1:
        name = next(iter(directions))
        x, y = _POSITIONS[_ZH.get(name, name)]
        return Rect(x - 25, y - 25, 50, 50), "spoken region"
    # A drag across the screen needs both ends.
    return Rect(0, 0, 100, 100), "full view"


def _target(run, t, text, changes):
    if _DIRECTIONS.search(text):
        return _spoken_region(text)
    pointer = _pointer(run, t)
    if pointer:
        return Rect(pointer["x"] - 15, pointer["y"] - 15, 30, 30), "possible pointer"
    lo = bisect_left(changes, t - 900, key=itemgetter(0))
    hi = bisect_right(changes, t + 900, key=itemgetter(0))
    if lo < hi:
        # Preserve the first input event on equal distances, even for unsorted input.
        _, _, box = min(changes[lo:hi], key=lambda c: (abs(c[0] - t), c[1]))
        return box, "local change"
    return Rect(0, 0, 100, 100), "full view"


def _box(video, region):
    def limits(center, extent, dim):
        size = min(dim, max(1, min(320, dim), math.ceil(dim * extent * 1.4 / 100)))
        start = max(0, min(dim - size, round(center * dim / 100 - size / 2)))
        return start, start + size

    x, x1 = limits(region.x + region.w / 2, region.w, video.width)
    y, y1 = limits(region.y + region.h / 2, region.h, video.height)
    return (x, y, x1, y1)


def prepare_replays(video, scan, segments, mode):
    if mode == "lite":
        return []
    requests = []
    # Replays use the original word time. Don't match the clause to flashes a second time.
    for speech, segment, _, text in keyframes._spoken(segments, once_per_clause=True):
        if segment.low_confidence or not 0 <= speech < video.visual_duration_ms:
            continue
        priority = replay.priority(text)
        if not priority:
            continue
        # An explicit region can narrow the search. A pointer or unrelated
        # HUD update should never move an automatic replay off the action.
        rect, _ = _spoken_region(text)
        box = _box(video, rect)
        requests.append(
            replay.Request(
                speech,
                speech,
                box,
                priority,
                bool(replay.PAST.search(text)),
                prefer_pause=bool(replay.STALL.search(text)),
            )
        )
    return replay.find(video, scan, mode, requests, silent=all(s.low_confidence for s in segments))


def plan(run: BriefManifest, replays=(), *, spoken=None) -> list[dict]:
    """One sheet per item, never more than the mode's allowance. No answer labels needed."""
    cap = {"lite": 0, "standard": 2, "deep": 4, "inspect": 6}[run.mode]
    if cap == 0:
        return []
    duration = run.video.visual_duration_ms
    flashes = [e for e in run.events if e.kind == "flash" and e.id]
    candidates = []

    def offer(score, kind, ts, rect, source, at, event=None):
        times = sorted({max(0, min(duration - 1, round(t))) for t in ts})
        if not times:
            return
        candidates.append(
            (
                score,
                {
                    "kind": kind,
                    "times_ms": times,
                    "box": _box(run.video, rect),
                    "source": source,
                    "anchor_ms": at,
                    "event_id": event.id if event else "",
                },
            )
        )

    if spoken is None:
        spoken = _contextual_cues(run)
    # Retimed visual targets need not follow speech order. Sort only the
    # lookup tables, leaving candidate and tie-breaking order unchanged.
    targets = sorted(t for _, t, _, _ in spoken)
    alerts = sorted(t for _, t, _, text in spoken if keyframes.ALERT.search(text))
    frame_times = sorted(f.t_ms for f in run.frames)
    changes = sorted(
        (e.start_ms, i, e.bbox)
        for i, e in enumerate(run.events if spoken else ())
        if e.kind in ("change", "scene") and e.bbox and e.bbox.w * e.bbox.h < 5000
    )
    # An alert is covered when more inclusive windows have started than expired.
    starts = sorted(e.start_ms - 500 for e in flashes)
    ends = sorted(e.end_ms + 550 for e in flashes)
    for review in replays:
        request = review.request
        candidates.append(
            (
                11 if request.cue_ms is not None else 5,
                {
                    "kind": "motion",
                    "source": "automatic replay",
                    "box": request.box,
                    "anchor_ms": review.anchor_ms,
                    "event_id": "",
                    "times_ms": review.times_ms,
                    "replay": {"cue_ms": request.cue_ms, "reason": review.reason},
                },
            )
        )
    # Prioritize flashes with speech nearby and flashes missing in the overview.
    for e in flashes:
        a, b = e.start_ms, e.end_ms
        nearby = bisect_left(targets, a - 800) < bisect_right(targets, b + 1500)
        alert = bisect_left(alerts, a) < bisect_left(alerts, b)
        visible = bisect_left(frame_times, a) < bisect_left(frame_times, b)
        if visible and not nearby and run.mode == "standard":
            continue
        # Only the observed onset is guaranteed to be visible at low scan rates.
        offer(
            10 if alert else 5 if nearby else 4,
            "flash",
            [a - 250, a, b + 125],
            e.bbox,
            "observed onset",
            a,
            e,
        )
    for speech, t, segment, text in spoken:
        if speech >= duration or t >= duration:
            continue
        # Suppress only the replaced cue. Two nearby utterances can refer
        # to entirely different actions, even in the same screen region.
        if any(r.request.cue_ms == speech for r in replays):
            continue
        rect, source = _target(run, t, text, changes)
        pos = bisect_left(frame_times, t)
        neighbors = frame_times[max(0, pos - 1) : pos + 1]
        gap = min((abs(f - t) for f in neighbors), default=duration)
        if _MOTION.search(text) or (not segment.low_confidence and replay.priority(text)):
            # Camera movement is a full-screen phenomenon, even if an inferred
            # pointer or a small HUD change happens to fall near the cue.
            if source != "spoken region":
                rect, source = Rect(0, 0, 100, 100), "full view"
            step = 80 if run.mode == "inspect" else 160
            offer(9, "motion", [t + i * step for i in range(-3, 3)], rect, source, t)
        elif (
            source != "spoken region"
            and keyframes.ALERT.search(text)
            and bisect_right(starts, t) > bisect_left(ends, t)
        ):
            continue
        elif _CHANGE.search(text) or gap > 2000:
            offer(
                8 if source == "spoken region" else 6,
                "transition",
                [t - 650, t, t + 400],
                rect,
                source,
                t,
            )
        elif _DETAIL.search(text) and (source != "full view" or run.mode in ("deep", "inspect")):
            offer(8 if source == "spoken region" else 6, "detail", [t], rect, source, t)
        elif source == "possible pointer" and gap > 500:
            offer(3, "pointer", [t], rect, source, t)
    if not candidates and run.mode in ("deep", "inspect"):
        for event in run.events:
            if event.kind == "motion":
                t = (event.start_ms + event.end_ms) // 2
                offer(
                    2, "motion", [t + i * 120 for i in range(-3, 3)], event.bbox, "motion sample", t
                )
    selected = []
    # Spread equally relevant strips across the clip. A second action with a
    # different crop is useful even when it happens in the same second.
    while candidates and len(selected) < cap:
        best = None
        best_rank = None
        for score, item in candidates:
            t = item["anchor_ms"]
            if any(
                abs(prev["anchor_ms"] - t) < 950 and prev["box"] == item["box"] for prev in selected
            ):
                continue
            gap = min((abs(prev["anchor_ms"] - t) for prev in selected), default=duration)
            # After the first motion strip, give an explicit UI detail a chance.
            repeat = any(prev["kind"] == item["kind"] for prev in selected)
            rank = (score - (2 if repeat and item["kind"] == "motion" else 0), gap, -t)
            if best_rank is None or rank > best_rank:
                best, best_rank = item, rank
        if best is None:
            break
        selected.append(best)
    return sorted(selected, key=lambda item: item["anchor_ms"])


def render(directory: Path, run: BriefManifest, replays=(), *, spoken=None) -> list[dict]:
    """Reuse extracted images across strips, retaining only resized crops in memory."""
    planned = plan(run, replays, spoken=spoken)
    jobs = {}
    for i, item in enumerate(planned):
        for t in item["times_ms"]:
            jobs.setdefault(t, []).append(i)
    if not jobs:
        return []
    tiles = [[] for _ in planned]
    times = sorted(jobs)
    for t, frame in zip(times, media.extract_frames(run.video, times), strict=True):
        for i in jobs[t]:
            item = planned[i]
            # thumbnail() mutates its input. Only the last consumer can reuse
            # the full source image without a second allocation at native size.
            full = item["box"] == (0, 0, frame.width, frame.height)
            tile = frame if full and i == jobs[t][-1] else frame.crop(item["box"])
            tile.thumbnail(
                (1080, 620) if len(item["times_ms"]) == 1 else (416, 252), Image.Resampling.LANCZOS
            )
            tiles[i].append((t, tile))
    results = []
    try:
        font = ImageFont.load_default(size=14)
    except TypeError:
        font = ImageFont.load_default()
    for item, images in zip(planned, tiles):
        # Collapse identical images, preserving source timestamps for the remaining evidence.
        unique = []
        for t, image in images:
            # Equal samples on either side of a suspected stall show its duration.
            if "replay" in item or not unique or image.tobytes() != unique[-1][1].tobytes():
                unique.append((t, image))
        if (
            len(unique) == 1
            and item["source"] == "full view"
            and any(abs(f.t_ms - unique[0][0]) < 200 for f in run.frames)
        ):
            continue
        cols = min(3, len(unique))
        w = max(152, unique[0][1].width) + 6
        h = unique[0][1].height + 30
        sheet = Image.new("RGB", (w * cols, h * math.ceil(len(unique) / cols)), "#101824")
        draw = ImageDraw.Draw(sheet)
        for pos, (t, image) in enumerate(unique):
            x, y = (pos % cols) * w, (pos // cols) * h
            sheet.paste(image, (x + (w - image.width) // 2, y + 26))
            draw.text((x + 6, y + 4), tc(t, 3), fill="#ffe089", font=font)
        out = BytesIO()
        sheet.save(out, "JPEG", quality=93, subsampling=0)
        path = f"evidence/S{len(results) + 1:02}.jpg"
        store.atomic_write(directory / path, out.getvalue())
        results.append(
            {**item, "path": path, "times_ms": [t for t, _ in unique], "box": list(item["box"])}
        )
    return results
