"""Stream grayscale samples into compact block means and timed screen events."""

import base64
import zlib
from collections import deque
from collections.abc import Iterable
from dataclasses import asdict, dataclass, field

import numpy as np
from PIL import Image

from . import media
from .errors import MeetingAIError
from .models import Event, Rect, ScreenState, VideoMeta
from .tracking import PointerTracker

ROWS, COLS = 14, 24
MIN_AREA = 160
DIFF = 12
MAX_FLASH_MS = 2200


@dataclass
class ScanResult:
    states: list[ScreenState]
    events: list[Event]
    scan_fps: int
    min_flash_ms: int
    grids: np.ndarray
    pointers: list[dict] = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "states": [asdict(state) for state in self.states],
            "events": [asdict(event) for event in self.events],
            "pointers": self.pointers,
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
            data.get("pointers", []),
        )


def scan_rate(duration_ms: int) -> int:
    if duration_ms < 5000:
        return 15
    return 8 if duration_ms <= 900_000 else 4


def _measure(
    samples: Iterable[np.ndarray],
    tracker: PointerTracker | None = None,
    local: "_LocalDetector | None" = None,
) -> tuple[np.ndarray, list[int]]:
    # Keep one reference image. Accumulated changes (e.g. typing) can cross the
    # threshold even when no two adjacent samples differ by enough on their own.
    reference = None
    grids = []
    cuts = []
    for i, image in enumerate(samples):
        if tracker:
            tracker.observe(i, image)
        if local:
            local.observe(i, image)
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
    return _tile_rect(mask.shape, left, top, right, bottom)


def _tile_rect(shape, left, top, right, bottom) -> Rect:
    rows, cols = shape
    return Rect(
        left * 100 / cols,
        top * 100 / rows,
        (right - left) * 100 / cols,
        (bottom - top) * 100 / rows,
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
        if (cuts[j] - cuts[i]) * 1000 > MAX_FLASH_MS * fps:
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


def _regions(mask: np.ndarray) -> Iterable[tuple[int, int, int, int]]:
    """Connected changed tiles with enough area and compactness for a local overlay."""
    if mask.sum() > mask.size * 0.35:
        return  # Large screen-wide changes are handled by the scene classifier.
    order = list(zip(*[a.tolist() for a in np.nonzero(mask)]))
    cells = set(order)
    for first in order:
        if first not in cells:
            continue
        stack = [first]
        cells.remove(first)
        region = []
        while stack:
            y, x = stack.pop()
            region.append((y, x))
            for neighbor in ((y - 1, x), (y + 1, x), (y, x - 1), (y, x + 1)):
                if neighbor in cells:
                    stack.append(neighbor)
                    cells.remove(neighbor)
        if len(region) < 8:
            continue
        yy, xx = np.asarray(region).T
        w, h = int(np.ptp(xx)) + 1, int(np.ptp(yy)) + 1
        # Ignore thin streaks from the edge of a panning viewport.
        if min(w, h) < 2 or h > 4 * w or w > 12 * h:
            continue
        if w * h > 0.35 * mask.size or len(region) < 0.44 * w * h:
            continue
        x, y = int(xx.min()), int(yy.min())
        yield x, y, x + w, y + h


def _fixed_edges(first: np.ndarray, last: np.ndarray, bounds: tuple[int, int, int, int]) -> bool:
    """A passing sprite covers a stationary strip but its edges move past that strip."""
    x0, y0, x1, y1 = bounds
    weak = 0
    for a, b, lo, hi in (
        (first[y0:y1], last[y0:y1], x0, x1),
        (first[:, x0:x1].T, last[:, x0:x1].T, y0, y1),
    ):
        # Compare to two tiles outside, allowing for a partially covered edge tile.
        for inside, outside in ((lo, max(0, lo - 2)), (hi - 1, min(a.shape[1] - 1, hi + 1))):
            if inside == outside:
                continue  # Clipped at the screen border.
            start = a[:, inside] - a[:, outside]
            end = b[:, inside] - b[:, outside]
            stable = ((start >= DIFF) & (end >= DIFF)) | ((start <= -DIFF) & (end <= -DIFF))
            if np.count_nonzero(stable) * 4 < len(start):
                weak += 1
                if weak > 1:
                    return False
    if weak:
        # A partly restored popup can end inside an otherwise solid panel.
        # Only accept that missing edge if even the surrounding tiles stayed
        # stationary during display. A moving object disturbs this margin.
        patch = np.s_[max(0, y0 - 4) : y1 + 4, max(0, x0 - 4) : x1 + 4]
        return not np.any(np.abs(first[patch] - last[patch]) >= DIFF)
    return True


def _quiet_surroundings(
    before: np.ndarray, after: np.ndarray, bounds: tuple[int, int, int, int]
) -> bool:
    """One-sample flashes have no second view to establish a stationary boundary.

    Check the immediate surroundings for a sprite entering or leaving the box.
    Compare only samples outside the flash so its own contrast doesn't count.
    """
    x0, y0, x1, y1 = bounds
    w, h = x1 - x0, y1 - y0
    dx, dy = max(6, w), max(6, h)
    patch = np.s_[max(0, y0 - dy) : y1 + dy, max(0, x0 - dx) : x1 + dx]
    return np.count_nonzero(np.abs(before[patch] - after[patch]) >= DIFF) * 4 <= w * h


def _add_fragment(boxes: list, bounds: tuple[int, int, int, int]) -> None:
    """Join aligned pieces with identical timing across a gap of at most two tiles."""
    x0, y0, x1, y1 = bounds
    pieces = [bounds]
    for i in range(len(boxes) - 1, -1, -1):
        (left, top, right, bottom), previous = boxes[i]
        dx = min(x1, right) - max(x0, left)
        dy = min(y1, bottom) - max(y0, top)
        if (dx >= -2 and 2 * dy >= min(y1 - y0, bottom - top)) or (
            dy >= -2 and 2 * dx >= min(x1 - x0, right - left)
        ):
            boxes.pop(i)
            pieces.extend(previous)
            x0, y0 = min(x0, left), min(y0, top)
            x1, y1 = max(x1, right), max(y1, bottom)
    boxes.append(((x0, y0, x1, y1), pieces))


class _LocalDetector:
    """Record independent short A-B-A plateaus within a moving image.

    Each ~5x5 pixel tile tracks its own baseline and last transition. The
    additional per-tile working set is independent of recording length.
    A popup must return to its local background for two consecutive samples.
    """

    def __init__(self, fps: int, min_samples: int):
        self.fps = fps
        self.min_samples = min_samples
        self.pending = []
        self.events: list[Event] = []
        self.history = deque(maxlen=MAX_FLASH_MS * fps // 1000 + 2)

    def _stationary_boxes(self, matched: np.ndarray, age: int):
        # The previous sample and this one confirm restoration. Compare the
        # first and last visible samples unless we only have a single view.
        if age == 2:
            check, a, b = _quiet_surroundings, self.history[-3], self.history[-1]
        else:
            check, a, b = _fixed_edges, self.history[-age], self.history[-2]
        boxes = []
        for bounds in _regions(matched):
            _add_fragment(boxes, bounds)
        for bounds, pieces in boxes:
            if check(a, b, bounds):
                yield bounds
            elif len(pieces) > 1:
                # An adjacent moving fragment must not veto a stationary popup.
                yield from (piece for piece in pieces if check(a, b, piece))

    def observe(self, index: int, image: np.ndarray) -> None:
        size = 96, max(1, round(image.shape[0] / 5))
        grid = np.asarray(Image.fromarray(image).resize(size, Image.Resampling.BOX), np.int16)
        if not self.history:
            self.history.append(grid)
            self.baseline = grid.copy()
            self.entered = np.full(grid.shape, -1, np.int32)
            return
        previous = self.history[-1]
        changed = np.abs(grid - previous) >= DIFF
        for start, matched, baseline in self.pending:
            matched[matched] = np.abs(grid[matched] - baseline) < DIFF
            for bounds in self._stationary_boxes(matched, index - start):
                begin = (start * 1000 + self.fps - 1) // self.fps
                end = ((index - 1) * 1000 + self.fps - 1) // self.fps
                self.events.append(Event("", "flash", begin, end, _tile_rect(grid.shape, *bounds)))
        self.pending.clear()
        if changed.any():
            age = index - self.entered
            returned = (
                (np.abs(grid - previous) >= 24)
                & (self.entered > 0)
                & (age >= self.min_samples)
                & (age * 1000 <= MAX_FLASH_MS * self.fps)
                & (np.abs(grid - self.baseline) < 2 * DIFF)
            )
            if returned.sum() >= 8:
                starts, counts = np.unique(self.entered[returned], return_counts=True)
                for start in starts[counts >= 8]:
                    matched = returned & (self.entered == start)
                    self.pending.append((int(start), matched, self.baseline[matched]))
            self.baseline[changed] = previous[changed]
            self.entered[changed] = index
        self.history.append(grid)

    def during_motion(self, events: list[Event]) -> list[Event]:
        """Leave the established static detector and its cursor suppression intact."""
        windows = iter(e for e in events if e.kind == "motion")
        window = next(windows, None)
        found = []
        for event in sorted(self.events, key=lambda e: e.start_ms):
            while window and window.end_ms <= event.start_ms:
                window = next(windows, None)
            if not window:
                break
            if window.start_ms <= event.start_ms and event.end_ms <= window.end_ms:
                found.append(event)
        return found


def scan_video(video: VideoMeta) -> ScanResult:
    v_dur = video.visual_duration_ms
    fps = scan_rate(v_dur)
    tracker = PointerTracker(fps)
    min_samples = (180 * fps + 999) // 1000
    detector = _LocalDetector(fps, min_samples)
    grids, cuts = _measure(media.gray_frames(video, fps), tracker, detector)
    states, events = _classify(grids, cuts, fps, v_dur, min_samples)
    local = detector.during_motion(events)
    if local:
        events = sorted(events + local, key=lambda e: e.start_ms)
        for n, event in enumerate((e for e in events if e.kind == "flash"), 1):
            event.id = f"E{n}"
    return ScanResult(
        states, events, fps, min_samples * 1000 // fps, grids, tracker.finish(v_dur, len(grids))
    )
