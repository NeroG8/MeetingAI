"""Resolve and validate every requested view before opening an output file."""

from __future__ import annotations

import io
import math
import re
from dataclasses import dataclass
from fractions import Fraction
from itertools import islice, tee
from pathlib import Path

import numpy as np
from PIL import Image

from . import media, store
from .errors import MeetingAIError
from .models import SCHEMA_VERSION, VideoMeta
from .timecode import format_timecode, parse_range, parse_timecode

_CROPS = {
    "full": (0, 0, 100, 100),
    "center": (25, 25, 50, 50),
    "top": (0, 0, 100, 50),
    "bottom": (0, 50, 100, 50),
    "left": (0, 0, 50, 100),
    "right": (50, 0, 50, 100),
    "top-left": (0, 0, 50, 50),
    "top-right": (50, 0, 50, 50),
    "bottom-left": (0, 50, 50, 50),
    "bottom-right": (50, 50, 50, 50),
}


def _crop_box(crop: str, video: VideoMeta, bbox: dict | None) -> tuple[int, int, int, int]:
    width, height = video.width, video.height
    if crop == "auto" and bbox:
        x, y, w, h = (bbox[k] for k in ("x", "y", "w", "h"))
        # Include enough surrounding content to identify the changed control.
        right, bottom = min(100, x + w * 1.1), min(100, y + h * 1.1)
        x, y = max(0, x - w * 0.1), max(0, y - h * 0.1)
        w, h = right - x, bottom - y
    elif crop == "auto" or crop in _CROPS:
        x, y, w, h = _CROPS.get(crop, _CROPS["full"])
    else:
        try:
            x, y, w, h = values = tuple(float(n) for n in crop.split(":"))
            if not all(math.isfinite(n) for n in values):
                raise ValueError
        except ValueError as exc:
            raise MeetingAIError("invalid_args", "Use a crop name or X:Y:W:H in percent.") from exc
        if max(values) > 100:
            relative = ":".join(
                f"{n / dim * 100:.6f}".rstrip("0").rstrip(".")
                for n, dim in zip(values, (width, height, width, height))
            )
            raise MeetingAIError(
                "invalid_args",
                "--crop expects percentages (0–100), not pixels.",
                f"For {width}x{height}, try --crop {relative}",
            )
    if min(x, y) < 0 or min(w, h) <= 0 or x + w > 100.000001 or y + h > 100.000001:
        raise MeetingAIError("invalid_args", "Crop must have positive area inside the video.")
    left, top = min(width - 1, round(x * width / 100)), min(height - 1, round(y * height / 100))
    right, bottom = round((x + w) * width / 100), round((y + h) * height / 100)
    return left, top, max(left + 1, right), max(top + 1, bottom)


@dataclass
class _View:
    target: str
    box: tuple[int, int, int, int]
    start: int
    end: int | None
    cached: str | None
    event: bool

    def times(self, fps: float):
        if self.end is None:
            yield self.start
            return
        # At most one distinct sample per integer millisecond.
        step = 1000 / Fraction(str(min(fps, 1000)))
        duration = self.end - self.start
        count = max(1, math.ceil(duration / step))
        if self.event:
            # Always include self.start (the first scanner-observed sample) so
            # short flashes detected at 4 fps are never missed by centering.
            for i in range(count):
                yield self.start + i * duration // count
            return
        for i in range(count):
            yield self.start + int(i * step)


def _view(target: str, crop: str, video: VideoMeta, handles: dict) -> _View:
    item = handles.get(target.upper(), {})
    event = "start_ms" in item
    try:
        if event:
            start, end = item["start_ms"], item["end_ms"]
        elif item:
            start, end = item["t_ms"], None
        elif "-" in target:
            start, end = parse_range(target)
        else:
            start, end = parse_timecode(target), None
        limit_ms = video.visual_duration_ms
        if not 0 <= start < limit_ms or (end is not None and not start < end <= limit_ms):
            raise ValueError
    except ValueError as exc:
        raise MeetingAIError(
            "target_not_found",
            f"Unknown or out-of-range target: {target} "
            f"(valid range: 00:00 - {format_timecode(video.visual_duration_ms, 1)}).",
        ) from exc
    return _View(
        target,
        _crop_box(crop, video, item.get("bbox")),
        start,
        end,
        item.get("path") if crop == "full" else None,
        event,
    )


def _scale(ratio: float) -> str:
    return "scale 1:1" if ratio == 1 else f"scaled to {ratio:.0%}"


def _cached(run: Path, views: list[_View], video: VideoMeta) -> dict:
    paths, scales, timestamps = [], [], []
    for view in views:
        path = (run / (view.cached or "")).resolve()
        if not path.is_relative_to(run) or not path.is_file():
            raise MeetingAIError(
                "file_not_found",
                f"Source video is missing: {video.path}",
                "Restore the video or request cached frames such as F01 with --crop full.",
            )
        with Image.open(path) as image:
            scales.append(_scale(image.width / video.width))
        paths.append(str(path))
        timestamps.append(view.start)
    return {"paths": paths, "scales": scales, "timestamps_ms": timestamps, "notices": []}


def _distinct(previous, image: Image.Image) -> np.ndarray | None:
    sample = np.asarray(image.resize((96, 54), Image.Resampling.BOX), dtype=np.int16)
    if previous is not None:
        diff = np.abs(previous - sample)
        # Keep high-contrast changes even for small status indicators.
        if diff.mean() < 1 and np.count_nonzero(diff.max(axis=2) > 24) < 12 and diff.max() < 52:
            return None
    return sample


def _render(
    video: VideoMeta, view: _View, fps: float, limit: int, notices: list[str], keep_all=False
):
    times = list(islice(view.times(fps), min(limit + 1, video.duration_ms)))
    previewed = len(times) > limit
    if previewed and keep_all:
        n = math.ceil((view.end - view.start) * min(fps, 1000) / 1000)
        indexes = set(np.linspace(0, n - 1, limit, dtype=int))
        times = [t for i, t in enumerate(view.times(fps)) if i in indexes]
        notices.append(f"Showing {limit} of {n} requested samples.")
    elif previewed:
        # First pass uses tiny cropped previews. Keep only timestamps, then
        # seek to the evenly spaced survivors at native resolution.
        unique, previous = [], None
        requests, timestamps = tee(view.times(fps))
        previews = media.extract_frames(video, requests, preview_box=view.box)
        for t, preview in zip(timestamps, previews, strict=True):
            sample = _distinct(previous, preview)
            if sample is not None:
                unique.append(t)
                previous = sample
        if len(unique) > limit:
            notices.append(
                f"Showing {limit} of {len(unique)} frames. Use a shorter range to see more."
            )
            times = [unique[i] for i in np.linspace(0, len(unique) - 1, limit, dtype=int)]
        else:
            times = unique
    previous = None
    for t, frame in zip(times, media.extract_frames(video, times), strict=True):
        image = frame.crop(view.box)
        if not keep_all and not previewed and len(times) > 1:
            sample = _distinct(previous, image)
            if sample is None:
                continue
            previous = sample
        longer = max(image.size)
        ratio = 2 if longer < 320 else min(1, 1568 / longer)
        if ratio != 1:
            size = tuple(max(1, round(dim * ratio)) for dim in image.size)
            image = image.resize(size, Image.Resampling.LANCZOS)
        encoded = io.BytesIO()
        image.save(encoded, format="JPEG", quality=92, subsampling=0)
        yield t, encoded.getvalue(), _scale(ratio)


def _safe(value: str) -> str:
    return re.sub("[^A-Za-z0-9.-]", "_", value)[:64]


def look(
    run_or_dir: str,
    targets: list[str],
    *,
    crop: str = "auto",
    fps: float = 3.0,
    max_frames: int = 12,
    keep_all: bool = False,
) -> dict:
    if not targets or max_frames < 1 or not math.isfinite(fps) or fps <= 0:
        raise MeetingAIError("invalid_args", "Supply targets and positive --fps and --max-frames.")
    run = store.resolve_run(str(run_or_dir))
    manifest = store.read_json(run / "manifest.json")
    if not manifest or manifest.get("schema_version") != SCHEMA_VERSION:
        raise MeetingAIError("invalid_args", "Invalid or incompatible run manifest.")
    with store.run_lock(run, manifest):
        if not (run / "manifest.json").exists():
            raise MeetingAIError("target_not_found", f"Run not found: {run_or_dir}")
        video = VideoMeta(**manifest["video"])
        handles = {i["id"]: i for i in manifest["frames"] + manifest["events"] if i["id"]}
        views = [_view(t, crop, video, handles) for t in targets]
        try:
            stat = Path(video.path).stat()
        except FileNotFoundError:
            return _cached(run, views, video)
        if (stat.st_size, stat.st_mtime_ns) != (video.size, video.mtime_ns) or store.fingerprint(
            Path(video.path)
        ) != manifest["fingerprint"]:
            raise MeetingAIError(
                "video_changed", "The video has changed since this run. Run meetingai brief again."
            )
        output = run / "looks"
        if output.resolve() != output:
            raise MeetingAIError("invalid_args", "The looks directory must be inside this run.")
        paths, scales, timestamps, notices = [], [], [], []
        written: list[Path] = []
        for view in views:
            for t, data, scale in _render(video, view, fps, max_frames, notices, keep_all):
                suffix = store.cache_key(view.target, crop, fps, max_frames, t, keep_all)[:10]
                filename = f"look_{_safe(view.target)}_{_safe(crop)}_{suffix}.jpg"
                path = output / filename
                store.atomic_write(path, data)
                written.append(path)
                paths.append(str(path))
                scales.append(scale)
                timestamps.append(t)
        # Re-verify source identity after extraction so mid-look replacement cannot mix evidence.
        try:
            after = Path(video.path).stat()
            unchanged = (after.st_size, after.st_mtime_ns) == (
                video.size,
                video.mtime_ns,
            ) and store.fingerprint(Path(video.path)) == manifest["fingerprint"]
        except FileNotFoundError:
            unchanged = False
        if not unchanged:
            for path in written:
                path.unlink(missing_ok=True)
            raise MeetingAIError(
                "video_changed", "The video has changed since this run. Run meetingai brief again."
            )
        return {
            "paths": paths,
            "scales": scales,
            "timestamps_ms": timestamps,
            "notices": notices,
        }
