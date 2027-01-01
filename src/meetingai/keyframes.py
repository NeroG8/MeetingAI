"""Time coverage first, then greedy selection for additional visual evidence."""

import re
from bisect import bisect_left, bisect_right
from itertools import pairwise

import numpy as np

from .models import Event, Frame, ScreenState, Segment, UnchangedSpan
from .scan import ScanResult

MIN_GAIN = 0.25
ACTION = (
    r"落地(?!页|方案)|起跳|跳起|跳跃|受击|击中|挥刀|闪避|打击感|撞到|卡了(?:一)?下|顿了(?:一)?下|"
    r"(?<![a-z])(?:landed|landing(?! page)|jump(?:s|ed|ing)?|dodg(?:e|ed|ing)|froze|hiccup)(?![a-z])"
)
MOTION = re.compile(
    r"穿模|动画|动作|抖动|卡顿|掉帧|抽搐|衔接|移到|拖[拽动]|跟着|镜头|视角|摄像机|"
    r"灵敏度|手感|顺滑|平移|转向|转身|跟随|摇晃|晃动|延迟|"
    r"(?<![a-z])(?:stutter\w*|motion|animat\w*|clipping|jitter\w*|drag(?:s|ged|ging)?|"
    r"camera|panning|sensitivity|lag(?:gy)?|frame drops?)(?![a-z])",
    re.IGNORECASE,
)
ALERT = re.compile(
    r"报错|错误|异常|闪|弹[出窗]|提示框|警告|(?<![a-z])(?:errors?|warning|flash\w*|"
    r"pop[ -]?up|toast|failed)(?![a-z])",
    re.IGNORECASE,
)
REGION = re.compile(
    r"右上|左上|右下|左下|中间|中央|(?<![a-z])(?:(?:top|bottom)[ -](?:left|right)|center)(?![a-z])",
    re.IGNORECASE,
)
_CLAUSE = re.compile(
    r"[，。！？；;!?]|(?<!\d)[.,]|[.,](?!\d)|然后|接着|再(?=次?点击|按|拖)|\bthen\b|"
    r"(?P<action>点击|双击|拖动|\bclick\b)",
    re.IGNORECASE,
)
REWIND = r"倒回去|回放一下|回看一下|(?<![a-z])(?:rewind|what just happened|replay that)\b"
PAST = rf"刚才|刚刚|之前|上一步|{REWIND}|(?<![a-z])(?:just now|a second ago|earlier|previously)\b"
FUTURE = r"接下来|马上|等一下|下一步|待会|(?<![a-z])(?:next|about to|in a second)\b"
_CUE = re.compile(
    rf"(?P<past>{PAST})|"
    rf"(?P<future>{FUTURE})|"
    r"这里|这儿|那里|那儿|这个|那个|这边|那边|左边|右边|你看|看这|注意|"
    rf"(?:{ACTION})|(?:{MOTION.pattern})|(?:{ALERT.pattern})|"
    r"消失|卡住|问题|不对|改一下|点不动|点击|点一下|双击|按下|"
    r"松开|滑动|滚动|打开|关闭|切换|悬停|鼠标|点了|点完|按了|确认|出现了|"
    r"数值|数字|参数|金额|改成|改为|第[一二三四五六七八九十]+|"
    r"(?<![a-z0-9_])(?:here|there|look|notice|see this|watch|check|"
    r"click(?:ed|ing)?|scroll(?:ed|ing)?|press(?:ed|ing)?|hover|cursor|"
    r"value|number|counter|\d+(?:,\d{3})*(?:\.\d+)?%?)(?![a-z0-9_])",
    re.IGNORECASE,
)


def _boundaries(text: str) -> list[int]:
    edges = [0]
    action = False
    for match in _CLAUSE.finditer(text):
        if match.lastgroup == "action":
            if action:
                edges.append(match.start())
            action = True
        else:
            edges.append(match.end())
            action = False
    edges.append(len(text))
    # Keep lead-ins and trailing descriptions with their action. In particular,
    # a location like "bottom right" can stand alone on either side of a comma.
    actions = [(a, b) for a, b in pairwise(edges) if _CUE.search(text, a, b)]
    result = [0]
    for (a, b), (c, d) in pairwise(actions):
        between = text[b:c]
        attach_left = REGION.search(text[c:d]) or re.match(
            r"\s*(?:在|位于|at\b|in\b)", between, re.IGNORECASE
        )
        result.append(c if attach_left and not REGION.search(text[a:b]) else b)
    return [*result, len(text)]


def _spoken(segments: list[Segment], *, once_per_clause=False):
    """Keep word-level timing even when an expression spans several ASR tokens."""
    for segment in segments:
        parts = ["".join(w.text.lower().split()) for w in segment.words]
        joined = "".join(parts)
        positions = [w.start_ms for w, part in zip(segment.words, parts) for _ in part]
        if not positions:
            # A single timestamp can still describe several clauses. Do not
            # discard the actual action after a lead-in such as "look here,".
            if match := _CUE.search(segment.text):
                yield segment.start_ms, segment, match.lastgroup, segment.text
            continue
        # Keep the original segment for quoting, but use only this action's words
        # to determine where to crop. ASR often groups several instructions.
        boundaries = _boundaries(segment.text)
        pending = None
        cursor = 0
        for match in _CUE.finditer(segment.text):
            phrase = "".join(match[0].lower().split())
            offset = len("".join(segment.text[: match.start()].split()))
            if not joined.startswith(phrase, offset):
                offset = joined.find(phrase, cursor)
            time = pending[0] if pending else segment.start_ms
            if offset >= 0:
                time = positions[offset]
                cursor = offset + len(phrase)
            i = bisect_right(boundaries, match.start())
            left, right = boundaries[i - 1], boundaries[i]
            if pending:
                prev, direction, lo, hi = pending
                # Coalesce repeated words within a gesture. Keep distinct timed
                # clauses, even when the speaker switches targets very quickly.
                if time <= prev or (left < hi and (once_per_clause or time - prev < 500)):
                    pending = prev, direction, lo, max(hi, right)
                    continue
                yield prev, segment, direction, segment.text[lo:hi]
            pending = time, match.lastgroup, left, right
        if pending:
            prev, direction, lo, hi = pending
            yield prev, segment, direction, segment.text[lo:hi]


def speech_cue_segments(segments: list[Segment]) -> list[tuple[int, Segment]]:
    return [(t, s) for t, s, _, _ in _spoken(segments)]


def speech_cues(segments: list[Segment]) -> list[tuple[int, str]]:
    """Legacy summary API, one string per utterance."""
    return [(t, s.text) for s in segments for t, _ in speech_cue_segments([s])[:1]]


def contextual_cues(
    segments: list[Segment], events: list[Event], *, once_per_clause=False
) -> list[tuple[int, int, Segment, str]]:
    """Pair a word time with a visual target and its local clause."""
    if not segments:
        return []
    flashes = sorted((e for e in events if e.kind == "flash"), key=lambda e: e.start_ms)
    starts = [e.start_ms for e in flashes]
    targets = []
    for time, segment, direction, clause in _spoken(segments, once_per_clause=once_per_clause):
        past, future = direction == "past", direction == "future"
        # A retrospective remark may refer to the last short event, a predictive
        # one to the next. Plain deictic phrases stay near their actual word.
        lo = time - (2500 if past else 0 if future else 350)
        hi = time + (2000 if future else 0 if past else 250)
        near = [
            e
            for e in flashes[bisect_left(starts, lo - 2200) : bisect_right(starts, hi)]
            if e.end_ms > lo
        ]
        target = max(0, time + (-1000 if past else 500 if future else 0))
        if near and (ALERT.search(clause) or ((past or future) and not MOTION.search(clause))):
            event = min(near, key=lambda e: max(e.start_ms - time, time - e.end_ms, 0))
            target = (event.start_ms + event.end_ms) // 2
        targets.append((time, target, segment, clause))
    return targets


def cue_targets(segments: list[Segment], events: list[Event]) -> list[tuple[int, int, Segment]]:
    """Return spoken time, estimated visual time, segment. Never retime the transcript."""
    return [(t, target, s) for t, target, s, _ in contextual_cues(segments, events)]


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
    if not indices or len(chosen) >= budget:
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


def _focus_points(
    scan: ScanResult,
    stop: int,
    slots: list[ScreenState],
    cue_times: list[int],
    replay_times: tuple[int, ...] = (),
) -> dict[int, tuple[int, int, ScreenState]]:
    """Priority, containing slot, display state, keyed by the exact selected time."""
    starts = [s.start_ms for s in slots]
    points = {}

    def add(t: int, priority: int, event: Event | None = None):
        if not 0 <= t < stop:
            return
        i = bisect_right(starts, t) - 1
        if i < 0:
            return
        state = slots[i]
        if event:
            state = ScreenState(event.start_ms, event.end_ms, "flash", event.bbox)
        # Nearest observed sample, clamped to the intended visual state. A
        # one-sample flash must not round to the restored screen.
        sample = (t * scan.scan_fps + 500) // 1000
        when = (sample * 1000 + scan.scan_fps - 1) // scan.scan_fps
        when = max(
            state.start_ms,
            min(when, _representative(state.start_ms, min(stop, state.end_ms), scan.scan_fps)),
        )
        if when not in points or priority > points[when][0]:
            points[when] = priority, bisect_right(starts, when) - 1, state

    for t in cue_times:
        add(t, 4)
    # Preserve the spoken times and prioritize the recovered action separately.
    for t in replay_times:
        add(t, 5)
    for e in scan.events:
        if e.kind != "flash" or e.start_ms >= stop:
            continue
        cued = bisect_left(cue_times, e.start_ms) < bisect_left(cue_times, e.end_ms)
        add((e.start_ms + min(e.end_ms, stop)) // 2, 5 if cued else 3, e)
    for p in scan.pointers:
        if bisect_left(cue_times, p["start_ms"]) == bisect_left(cue_times, p["end_ms"]):
            add((p["start_ms"] + p["end_ms"]) // 2, 1)
    return points


def select_frames(
    scan: ScanResult,
    duration_ms: int,
    segments: list[Segment],
    *,
    mode: str = "auto",
    max_frames: int = 0,
    replay_times: tuple[int, ...] = (),
    spoken=None,
) -> tuple[list[Frame], list[UnchangedSpan]]:
    normal = frame_budget(duration_ms)
    budget = {"lite": (normal + 1) // 2, "deep": normal * 2, "inspect": normal * 3}.get(
        mode, normal
    )
    if max_frames > 0:
        budget = min(max_frames, max(1, (duration_ms * scan.scan_fps + 999) // 1000))
    count = (budget + 1) // 2
    buckets = [b * duration_ms // count for b in range(count + 1)]
    stop = duration_ms - 1500 if duration_ms > 8000 else duration_ms
    if spoken is None:
        spoken = contextual_cues(segments, scan.events)
    cue_times = sorted(t for _, t, _, _ in spoken)
    if (
        any(stop <= t < duration_ms for t in replay_times)
        or mode in {"deep", "inspect"}
        and (
            any(stop <= t < duration_ms for t in cue_times)
            or any(e.kind == "flash" and e.start_ms >= stop for e in scan.events)
        )
    ):
        stop = duration_ms
    slots = _candidates(scan.states, stop, buckets)
    focus = _focus_points(scan, stop, slots, cue_times, replay_times)
    chosen = {}
    repeated = []

    def choose(t: int):
        i = focus[t][1]
        # Multiple words may point into one visually quiet state. Reserve a
        # separate frame instead of pointing back to a distant, stale sample.
        chosen[i if i not in chosen else -1 - t] = t

    def rank(t: int, center: int = 0):
        priority, _, state = focus[t]
        # Prefer a substantial overlay to small fragments of the same motion.
        area = state.bbox.w * state.bbox.h if state.kind == "flash" and state.bbox else 0
        return priority, area, -abs(t - center)

    for start, end in pairwise(buckets):
        if start >= min(end, stop):
            continue
        preferred = [t for t in focus if start <= t < end]
        if preferred:
            choose(max(preferred, key=lambda t: rank(t, (start + end) // 2)))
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

    crowded = len(focus) > 2 * budget
    for t in sorted(focus, key=rank, reverse=True):
        if len(chosen) >= budget:
            break
        distance = min((abs(t - v) for v in chosen.values()), default=duration_ms)
        if distance and (focus[t][0] >= 4 or distance >= 375 or (focus[t][0] == 3 and not crowded)):
            choose(t)
    _greedy(scan, slots, chosen, cue_times, stop, budget, max(1, duration_ms // count))
    frames = []
    identifiers = {}
    for i, time in sorted(chosen.items(), key=lambda item: item[1]):
        tag = f"F{len(frames) + 1:02}"
        identifiers[i] = tag
        state = focus[time][2] if time in focus else slots[i]
        frames.append(Frame(tag, time, state.kind, f"frames/{tag}.jpg", state.bbox))
    unchanged = []
    for start, end, i in repeated:
        if unchanged and unchanged[-1].frame_id == identifiers[i] and unchanged[-1].end_ms == start:
            unchanged[-1].end_ms = end
        else:
            unchanged.append(UnchangedSpan(start, end, identifiers[i]))
    return frames, unchanged
