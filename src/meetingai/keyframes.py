"""Time coverage first, then greedy selection for additional visual evidence."""

import re
from bisect import bisect_left
from itertools import pairwise

import numpy as np

from .models import Frame, ScreenState, Segment, UnchangedSpan
from .scan import ScanResult

MIN_GAIN = 0.25
_CUE = re.compile(
    r"这里|这儿|你看|看这|注意|报错|错误|异常|闪了|闪现|弹出|消失|卡住|问题|不对|改一下|点不动|"
    r"(?<![a-z0-9_])(?:here|there|look|notice|see this|watch|error|warning|failed|"
    r"flash(?:ed)?|pop[ -]?up)(?![a-z0-9_])",
    re.IGNORECASE,
)


def speech_cue_segments(segments: list[Segment]) -> list[tuple[int, Segment]]:
    """Locate the first pointing phrase in each utterance, retaining segment metadata."""
    cues = []
    for segment in segments:
        match = _CUE.search(segment.text)
        if not match:
            continue
        time = segment.start_ms
        if segment.words:
            phrase = "".join(match[0].lower().split())
            parts = ["".join(w.text.lower().split()) for w in segment.words]
            joined = "".join(parts)
            offset = len("".join(segment.text[: match.start()].split()))
            if not joined.startswith(phrase, offset):
                offset = joined.find(phrase)
            if offset >= 0:
                for word, part in zip(segment.words, parts):
                    if offset < len(part):
                        time = word.start_ms
                        break
                    offset -= len(part)
        cues.append((time, segment))
    return cues


def speech_cues(segments: list[Segment]) -> list[tuple[int, str]]:
    """Locate the first pointing phrase in each utterance, including split words."""
    return [(time, segment.text) for time, segment in speech_cue_segments(segments)]


def frame_budget(duration_ms: int) -> int:
    for limit, count in ((5000, 6), (120_000, 9), (300_000, 18), (900_000, 27), (1_800_000, 36)):
        if duration_ms <= limit:
            return count
    return 54


def _candidates(states: list[ScreenState], stop: int, buckets: list[int]) -> list[ScreenState]:
    # Sustained scrolling can span many buckets. Only a stationary state may
    # stand in for the rest of its interval via an "unchanged" annotation.
    slots = []
    for state in states:
        if state.start_ms >= stop:
            break
        if state.kind != "motion":
            slots.append(state)
            continue
        for left, right in pairwise(buckets):
            end = min(stop, state.end_ms, right)
            for t in range(max(left, state.start_ms), end, 1000):
                slots.append(ScreenState(t, min(t + 1000, end), "motion", state.bbox))
    return slots


def _representative(start: int, end: int, fps: int) -> int:
    # Last observed sample in the interval. An interpolated time nearer the
    # end may already belong to the next state on the original PTS timeline.
    sample = (end - 1) * fps // 1000
    return max(start, (sample * 1000 + fps - 1) // fps)


def _greedy(
    scan: ScanResult,
    slots: list[ScreenState],
    chosen: dict[int, int],
    cue_times: list[int],
    stop: int,
    budget: int,
    bucket_ms: int,
) -> None:
    indices = [i for i in range(len(slots)) if i not in chosen]
    if not indices:
        return
    candidates = [slots[i] for i in indices]
    times = np.array(
        [_representative(s.start_ms, min(stop, s.end_ms), scan.scan_fps) for s in candidates]
    )
    frames = scan.grids[np.minimum(times * scan.scan_fps // 1000, len(scan.grids) - 1)]
    cued = np.array(
        [
            bisect_left(cue_times, s.start_ms) < bisect_left(cue_times, min(s.end_ms, stop))
            for s in candidates
        ]
    )
    priority = {"flash": 1.0, "scene": 0.9, "change": 0.6, "motion": 0.4}
    dwell = np.array(
        [
            (priority[s.kind] + min(1, (min(stop, s.end_ms) - s.start_ms) / 1500)) / 2
            for s in candidates
        ]
    )

    # Maintain nearest-neighbor scores incrementally, one vectorized update
    # per chosen frame instead of comparing every selected pair each round.
    novelty = np.ones(len(candidates))
    spacing = np.ones(len(candidates))
    min_gap_ms = np.full(len(candidates), np.inf)
    is_flash = np.array([s.kind == "flash" for s in candidates])

    def include(t: int):
        ref = scan.grids[min(t * scan.scan_fps // 1000, len(scan.grids) - 1)]
        diff = np.abs(np.subtract(frames, ref, dtype=np.int16))
        np.minimum(novelty, diff.mean(axis=(1, 2)) / 32, out=novelty)
        delta_t = np.abs(times - t)
        np.minimum(min_gap_ms, delta_t, out=min_gap_ms)
        np.minimum(spacing, delta_t / bucket_ms, out=spacing)

    for time in chosen.values():
        include(time)
    for _ in range(min(budget - len(chosen), len(candidates))):
        gain = 0.45 * novelty + 0.25 * cued + 0.20 * dwell + 0.10 * spacing
        # Avoid picking near-duplicate frames inside the same second on longer videos.
        if stop > 15_000:
            near_dup = (~is_flash) & (min_gap_ms < 1200) & (novelty < 0.20)
            gain = np.where(near_dup, -np.inf, gain)
        best = int(gain.argmax())
        if gain[best] < MIN_GAIN:
            break
        time = int(times[best])
        chosen[indices[best]] = time
        include(time)
        novelty[best] = -np.inf


def select_frames(
    scan: ScanResult, duration_ms: int, segments: list[Segment]
) -> tuple[list[Frame], list[UnchangedSpan]]:
    budget = frame_budget(duration_ms)
    count = (budget + 1) // 2
    buckets = [b * duration_ms // count for b in range(count + 1)]
    stop = duration_ms - 1500 if duration_ms > 8000 else duration_ms
    slots = _candidates(scan.states, stop, buckets)
    cue_times = sorted(t for t, _ in speech_cues(segments))
    chosen = {}
    repeated = []
    for start, end in pairwise(buckets):
        if start >= min(end, stop):
            continue
        options = []
        for i, state in enumerate(slots):
            lo, hi = max(start, state.start_ms), min(end, stop, state.end_ms)
            if lo >= hi:
                continue
            if i in chosen:
                repeated.append((start, min(state.end_ms, end), i))
                continue
            cued = bisect_left(cue_times, lo) < bisect_left(cue_times, hi)
            options.append(((hi - lo) * (1 + cued), -i, lo, hi))
        if options:
            _, negative_index, lo, hi = max(options)
            chosen[-negative_index] = _representative(lo, hi, scan.scan_fps)

    _greedy(scan, slots, chosen, cue_times, stop, budget, max(1, duration_ms // count))
    frames = []
    identifiers = {}
    for i, time in sorted(chosen.items(), key=lambda item: item[1]):
        tag = f"F{len(frames) + 1:02}"
        identifiers[i] = tag
        frames.append(Frame(tag, time, slots[i].kind, f"frames/{tag}.jpg", slots[i].bbox))
    unchanged = []
    for start, end, i in repeated:
        if unchanged and unchanged[-1].frame_id == identifiers[i] and unchanged[-1].end_ms == start:
            unchanged[-1].end_ms = end
        else:
            unchanged.append(UnchangedSpan(start, end, identifiers[i]))
    return frames, unchanged
