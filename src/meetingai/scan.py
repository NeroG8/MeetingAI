"""Stream grayscale samples into compact block means and timed screen events."""

import base64
import zlib
from collections.abc import Iterable
from dataclasses import asdict, dataclass

import numpy as np

from . import media
from .errors import MeetingAIError
from .models import Event, Rect, ScreenState, VideoMeta

ROWS, COLS = 14, 24
MIN_AREA = 160
DIFF = 12


@dataclass
class ScanResult:
    states: list[ScreenState]
    events: list[Event]
    scan_fps: int
    min_flash_ms: int
    grids: np.ndarray

    def to_dict(self) -> dict:
        return {
            "states": [asdict(state) for state in self.states],
            "events": [asdict(event) for event in self.events],
            "scan_fps": self.scan_fps,
            "min_flash_ms": self.min_flash_ms,
            "grids": base64.b64encode(zlib.compress(self.grids.tobytes(), 1)).decode("ascii"),
        }

    @classmethod
    def from_dict(cls, data: dict) -> "ScanResult":
        def with_box(item):
            return {**item, "bbox": Rect(**item["bbox"]) if item["bbox"] else None}

        try:
            buf = zlib.decompress(base64.b64decode(data["grids"], validate=True))
        except zlib.error as exc:
            raise ValueError("Invalid grid data") from exc
        return cls(
            [ScreenState(**with_box(s)) for s in data["states"]],
            [Event(**with_box(e)) for e in data["events"]],
            data["scan_fps"],
            data["min_flash_ms"],
            np.frombuffer(buf, np.uint8).reshape(-1, ROWS, COLS),
        )


def scan_rate(duration_ms: int) -> int:
    if duration_ms < 5000:
        return 15
    return 8 if duration_ms <= 900_000 else 4


def _measure(samples: Iterable[np.ndarray]) -> tuple[np.ndarray, list[int]]:
    # Keep one reference image. Accumulated changes (e.g. typing) can cross the
    # threshold even when no two adjacent samples differ by enough on their own.
    reference = None
    grids = []
    cuts = []
    for i, image in enumerate(samples):
        h, w = image.shape
        blocks = image.reshape(ROWS, h // ROWS, COLS, w // COLS)
        grid = blocks.mean(axis=(1, 3), dtype=np.float32).astype(np.uint8)
        grids.append(grid)
        if reference is not None:
            delta = np.subtract(grid, grids[cuts[-1]], dtype=np.int16)
            if not (np.abs(delta) >= DIFF).any():
                continue
            # A box straddling four grid cells may really be just a pointer.
            pixels = np.subtract(image, reference, dtype=np.int16)
            if np.count_nonzero(np.abs(pixels) >= DIFF) < MIN_AREA:
                continue
        reference = image
        cuts.append(i)
    if not grids:
        raise MeetingAIError("video_unreadable", "No video frames could be decoded.")
    return np.stack(grids), cuts


def _bbox(mask: np.ndarray) -> Rect:
    y, x = np.nonzero(mask)
    left, top = int(x.min()), int(y.min())
    right, bottom = int(x.max()) + 1, int(y.max()) + 1
    return Rect(
        left * 100 / COLS,
        top * 100 / ROWS,
        (right - left) * 100 / COLS,
        (bottom - top) * 100 / ROWS,
    )


def _pointer_end(grids: np.ndarray, cuts: list[int], i: int, baseline: np.ndarray, fps: int) -> int:
    """Skip a moving pointer even when it never returns to its start point."""
    previous = None
    mask_start = np.abs(grids[cuts[i]] - baseline) >= DIFF
    returned_to_baseline = False
    travel = 0.0
    j = i
    while j < len(cuts):
        if j > i and (cuts[j] - cuts[j - 1]) * 1000 > 500 * fps:
            break
        delta = np.abs(grids[cuts[j]] - baseline)
        mask = delta >= DIFF
        y, x = np.nonzero(mask)
        if not len(x):
            returned_to_baseline = True
            j += 1
            break
        # Account for a small shape straddling block boundaries, including
        # both the disappearing and appearing pixels of a moving pointer.
        weights = delta[y, x]
        mass = int(weights.sum())
        if len(x) > 3 and (len(x) > 8 or mass > 3 * 255):
            break
        centroid = np.array([x @ weights, y @ weights]) / mass
        if previous is not None:
            travel += np.linalg.norm(centroid - previous)
        previous = centroid
        j += 1
        if j - i >= fps and travel < 0.2:
            break  # Flicker in a stationary block, not a moving pointer.
    if travel <= 0.6 or j <= i:
        return i
    if returned_to_baseline:
        return j
    # Persistent UI controls leave the original footprint intact; a moved cursor vacates it.
    mask_end = np.abs(grids[cuts[j - 1]] - baseline) >= DIFF
    if (mask_start & mask_end).any():
        return i
    return j


def _return_cut(
    grids: np.ndarray, cuts: list[int], i: int, baseline: np.ndarray, changed: np.ndarray, fps: int
) -> int | None:
    # Allow a small residual on return, e.g. the cursor now resting over
    # another button, but don't conflate distinct scene cuts with a flash.
    tolerance = changed.sum() * 0.08
    for j in range(i + 1, len(cuts)):
        if (cuts[j] - cuts[i]) * 1000 > 2200 * fps:
            break
        residual = np.abs(grids[cuts[j]] - baseline) >= DIFF
        if residual.sum() <= tolerance:
            return j
        if changed.mean() > 0.35 and residual.mean() > 0.35:
            break
    return None


def _classify(
    grids: np.ndarray, cuts: list[int], fps: int, duration_ms: int, min_samples: int
) -> tuple[list[ScreenState], list[Event]]:
    states = [ScreenState(0, duration_ms)]
    events = []
    flashes = 0
    i = 1
    while i < len(cuts):
        # Match keyframes._representative ceiling conversion so start hits the observed sample.
        start = (cuts[i] * 1000 + fps - 1) // fps
        if start >= duration_ms:
            break
        baseline = grids[cuts[i - 1]].astype(np.int16)
        changed = np.abs(grids[cuts[i]] - baseline) >= DIFF
        if changed.sum() <= 8:
            next_i = _pointer_end(grids, cuts, i, baseline, fps)
            if next_i > i:
                i = next_i
                continue
        # Group continuous movement first so a looping animation does not
        # generate one flash each time it passes the initial frame.
        j = i
        while j + 1 < len(cuts) and cuts[j + 1] - cuts[j] <= max(1, fps // 5):
            j += 1
        if cuts[j] - cuts[i] >= 2 * fps:
            kind = "motion"
            mask = np.zeros_like(changed)
            for k in range(i, j + 1):
                mask |= np.abs(grids[cuts[k]] - baseline) >= DIFF
        else:
            restored = _return_cut(grids, cuts, i, baseline, changed, fps)
            if restored is not None:
                if cuts[restored] - cuts[i] < min_samples:
                    i = restored + 1
                    continue
                flash_deltas = np.abs(grids[cuts[i:restored]] - baseline)
                flash_mask = (flash_deltas >= DIFF).any(axis=0)
                peak_delta = int(flash_deltas.max())
                # Suppress faint 1-2 block hover glows while keeping crisp popups/toasts.
                if int(flash_mask.sum()) < 3 and peak_delta < 24:
                    i = restored + 1
                    continue
                j = restored
                kind = "flash"
                flashes += 1
                mask = flash_mask
            else:
                j = i
                kind = "scene" if changed.mean() >= 0.35 else "change"
                mask = changed

        box = _bbox(mask)
        end_sample = cuts[j] if j > i else cuts[i] + 1
        end = min(duration_ms, (end_sample * 1000 + fps - 1) // fps)
        events.append(Event(f"E{flashes}" if kind == "flash" else "", kind, start, end, box))
        states[-1].end_ms = start
        states.append(ScreenState(start, duration_ms, kind, box))
        if j > i and end < duration_ms:
            states[-1].end_ms = end
            states.append(ScreenState(end, duration_ms, "change", box))
        i = j + 1
    return states, events


def scan_video(video: VideoMeta) -> ScanResult:
    v_dur = video.visual_duration_ms
    fps = scan_rate(v_dur)
    grids, cuts = _measure(media.gray_frames(video, fps))
    min_samples = (180 * fps + 999) // 1000
    states, events = _classify(grids, cuts, fps, v_dur, min_samples)
    return ScanResult(states, events, fps, min_samples * 1000 // fps, grids)
