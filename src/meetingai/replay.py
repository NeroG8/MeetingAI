"""Bounded second looks at the source. Movement is evidence, never an action label."""

from __future__ import annotations

import re
from dataclasses import dataclass
from itertools import pairwise

import numpy as np

from . import keyframes, media
from .errors import MeetingAIError
from .models import VideoMeta
from .scan import ScanResult

# Each selected window fits in one batch of tiny previews, even on 4K input.
LIMITS = {"lite": 0, "standard": 1, "deep": 2, "inspect": 3}
PAST = re.compile(keyframes.PAST, re.IGNORECASE)
_FUTURE = re.compile(keyframes.FUTURE, re.IGNORECASE)
_ACTION = re.compile(keyframes.ACTION, re.IGNORECASE)
STALL = re.compile(
    r"卡顿|卡了|顿了|卡住|掉帧|\b(?:stutter\w*|froze|frame drops?|hiccup)\b", re.IGNORECASE
)
_CONTEXT = re.compile(
    r"角色|玩家|人物|主角|怪物|这次(?:起跳|跳跃|落地|受击|挥刀|闪避)|画面|刚才那下|"
    r"\b(?:player|character|avatar|hero|gameplay|enemy|this jump)\b",
    re.IGNORECASE,
)
_PROBLEM = re.compile(
    r"穿模|抖动|卡顿|卡住|卡了|掉帧|抽搐|不顺|奇怪|有点怪|不对|延迟|顿了|"
    r"\b(?:stutter\w*|jitter\w*|frame drops?|lag(?:gy)?|clipping|weird|wrong|odd|hitch\w*)\b",
    re.IGNORECASE,
)
_REWIND = re.compile(keyframes.REWIND, re.IGNORECASE)
_SKIP = re.compile(
    r"(?:不用|不要|别|无需)(?:再)?(?:倒回|回看|回放)|(?:没有|没再|没有再)(?:卡顿|抖动|掉帧)|"
    r"\b(?:(?:do not|don't|no need to) (?:rewind|replay)|no (?:stutter\w*|lag|frame drops?))\b",
    re.IGNORECASE,
)


def priority(text: str) -> int:
    """Future instructions and ordinary settings talk need no backward seek."""
    past = PAST.search(text)
    future = _FUTURE.search(text)
    if _SKIP.search(text) or (future and (not past or future.start() < past.start())):
        return 0
    if _REWIND.search(text) or re.search(r"刚[才刚](?:是)?(?:怎么回事|发生了什么)", text):
        return 4
    problem = _PROBLEM.search(text)
    context = _CONTEXT.search(text)
    action = _ACTION.search(text)
    motion = keyframes.MOTION.search(text)
    if (
        (action and (past or problem or context))
        or (problem and (motion or (past and context)))
        or (STALL.search(text) and (past or context))
    ):
        return 3 if past else 2
    if past and motion:
        return 1
    return 0


@dataclass(frozen=True)
class Request:
    cue_ms: int | None
    center_ms: int
    box: tuple[int, int, int, int]
    priority: int
    past: bool
    prefer_pause: bool = False


@dataclass(frozen=True)
class Replay:
    request: Request
    anchor_ms: int
    times_ms: list[int]
    reason: str


def _runs(mask: np.ndarray):
    """Half-open spans of true samples."""
    edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    return zip(edges[::2].tolist(), edges[1::2].tolist())


def _silent_pause(scan: ScanResult) -> int | None:
    """Only explore a near-freeze between two stretches of substantial motion."""
    fps, grids = scan.scan_fps, scan.grids
    if len(grids) < fps:
        return None
    # Work in chunks so long clips never need a second full in-memory grid.
    activity = np.zeros(len(grids), dtype=np.int32)
    for i in range(1, len(grids), 512):
        block = grids[i - 1 : i + 512].astype(np.int16)
        delta = np.abs(np.diff(block, axis=0))
        activity[i : i + len(delta)] = (delta >= 10).sum(axis=(1, 2))
    side = max(2, round(fps * 0.4))
    best = None
    for a, b in _runs(activity <= 1):
        if not (0.24 * fps <= b - a <= fps and a > side and b + side <= len(activity)):
            continue
        strength = min(activity[a - side : a].min(), activity[b : b + side].min())
        if strength >= 12 and (best is None or strength > best[0]):
            best = (strength, (a + b) * 500 // fps)
    return best[1] if best else None


def _locate(
    times: list[int], activity: np.ndarray, request: Request
) -> tuple[int, int, str] | None:
    """Difference i belongs to times[i+1]. Ignore single cuts, flashes and isolated noise."""
    moving = activity >= 18  # out of 96 x 54 pixels
    joined = moving.copy()
    joined[1:-1] |= moving[:-2] & moving[2:]
    spans = [
        (times[a], times[b])
        for a, b in _runs(joined)
        if times[b] - times[a] >= 160 and moving[a:b].sum() >= 3
    ]
    center = request.center_ms
    current = [(a, b) for a, b in spans if a <= center <= b]
    if request.cue_ms is not None and not request.past and current and not request.prefer_pause:
        spans = current
    pauses = [
        (end, resume)
        for (_, end), (resume, _) in pairwise(spans)
        if 150 <= resume - end <= 1200 and (not request.past or end <= center)
    ]
    stops = [(a, b) for a, b in spans if b <= times[-1] - 150 and (not request.past or b <= center)]
    if pauses:
        a, b = min(pauses, key=lambda p: abs((p[0] + p[1]) // 2 - center))
        # Don't attach an earlier hesitation to a more recent landing.
        if (
            request.cue_ms is None
            or request.prefer_pause
            or not any(b < end <= center for _, end in stops)
        ):
            return a, b, "possible pause"
    if request.cue_ms is None:
        return None
    # If there was no pause to show, even a stutter cue in the present
    # tense should stay with the current movement, not an old stop.
    if not request.past and current:
        spans = current
        stops = [span for span in stops if span in current]
    if stops:
        a, b = min(stops, key=lambda p: abs(p[1] - center))
        return max(a, b - 600), b, "motion slowed or stopped"
    # A character or a camera can accelerate while the rest of the scene
    # never stops. Demand a sustained excursion above the local baseline.
    baseline = float(np.median(activity))
    if baseline >= 18:
        bursts = [
            (times[i], times[j])
            for i, j in _runs(activity > max(baseline * 1.5, baseline + 32))
            if j - i >= 3
            and (not request.past or times[j] <= center)
            and any(a <= times[i] and times[j] <= b for a, b in spans)
        ]
        if bursts:
            a, b = min(bursts, key=lambda p: abs(p[1] - center))
            return max(a, b - 800), b, "stronger movement"
    # Continuous movement has no defensible stop time. Show context without
    # inventing a specific landing, glitch or collision.
    if spans:
        a, b = min(spans, key=lambda p: max(p[0] - center, center - p[1], 0))
        if request.past:
            b = min(b, center)
        if b - a >= 160:
            return max(a, b - 1500), b, "motion timing uncertain"
    return None


def _inspect(video: VideoMeta, request: Request) -> Replay | None:
    center = request.center_ms
    silent = request.cue_ms is None
    # For retrospective speech, include a short lead-in to establish motion
    # just before the four-second boundary. Never anchor in that lead-in.
    history = 1400 if silent else 4350 if request.past else 4000
    start = max(0, center - history)
    last = min(
        video.visual_duration_ms - 1, center + (1400 if silent else 350 if request.past else 900)
    )
    step = max(63, round(1000 / max(video.fps, 1)))
    times = list(range(start, last + 1, step))
    if len(times) < 5:
        return None
    activity = []
    prev = None
    for image in media.extract_frames(video, times, preview_box=request.box):
        gray = np.asarray(image.convert("L"), dtype=np.int16)
        if prev is not None:
            activity.append(np.count_nonzero(np.abs(gray - prev) >= 12))
        prev = gray
    found = _locate(times, np.asarray(activity), request)
    if found is None:
        return None
    a, b, reason = found
    if reason == "possible pause":
        anchor = a
        samples = [a - 200, a - step, a, (a + b) // 2, b + step, b + 200]
    elif reason in {"motion slowed or stopped", "stronger movement"}:
        anchor = b
        samples = [a - 150, a, (a + b) // 2, b - step, b, b + 180]
    else:
        samples = [a + i * (b - a) // 5 for i in range(6)]
        anchor = samples[3]
    if anchor < center - 4000:
        return None
    selected = sorted({min(video.visual_duration_ms - 1, max(0, t)) for t in samples})
    return Replay(request, anchor, selected, reason)


def find(video: VideoMeta, scan: ScanResult, mode: str, requests: list[Request], *, silent: bool):
    """Cap the probes themselves, including empty and unsuccessful attempts."""
    limit = LIMITS[mode]
    if not limit:
        return []
    if silent and (center := _silent_pause(scan)) is not None:
        requests = [Request(None, center, (0, 0, video.width, video.height), 0, False)]
    probes = []
    results = []
    for request in sorted(requests, key=lambda r: -r.priority):
        if len(probes) >= limit:
            break
        if any(
            p.box == request.box and abs(p.center_ms - request.center_ms) < 1250 for p in probes
        ):
            continue
        probes.append(request)
        try:
            replay = _inspect(video, request)
        except MeetingAIError as exc:
            if exc.code != "video_unreadable":
                raise
            # An optional downscaled seek may fail even when ordinary frames decode.
            continue
        if replay and not any(
            old.request.box == request.box and abs(old.anchor_ms - replay.anchor_ms) < 650
            for old in results
        ):
            results.append(replay)
    return results
