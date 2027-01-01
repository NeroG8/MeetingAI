"""One bounded, local speech check after an empty regular decode."""

from __future__ import annotations

import re
from collections import Counter

import numpy as np

from ..models import Segment, Word
from .engine import RATE


def _windows(pcm: np.ndarray) -> list[dict]:
    duration = len(pcm) / RATE
    if duration < 0.5:
        return []
    if duration <= 30:
        windows = [(0, duration)]
    else:
        # Whole half seconds keep batch offsets exact in both samples and centiseconds.
        last = int((duration - 10) * 2) / 2
        middle = int(last) / 2
        windows = [(start, start + 10) for start in (0, middle, last)]
    return [
        {"start": start, "end": end}
        for start, end in windows
        if np.max(np.abs(pcm[int(start * RATE) : int(end * RATE)])) >= 0.001
    ]


def _candidate(raw, pcm, window) -> tuple[str, Segment] | None:
    # A VAD miss is weak evidence. Reject questionable output even if it is fluent.
    if not (
        raw.no_speech_prob <= 0.45
        and raw.avg_logprob >= -0.8
        and raw.compression_ratio <= 2.4
        and raw.words
        and sum(w.probability for w in raw.words) / len(raw.words) >= 0.5
    ):
        return None
    text = raw.text.strip()
    key = "".join(c for c in text.casefold() if c.isalnum())
    if (
        len(key) < 3
        or re.search(r"(.{1,24})\1{3,}", key)
        or key in {"thanksforwatching", "thankyouforwatching", "谢谢观看", "感谢观看"}
    ):
        return None

    # Explicit clips already have chunk-relative times. Guard against timestamps
    # aligned to Whisper's padded audio, including in the gaps between windows.
    lower = int(window["start"] * 1000)
    upper = int(window["end"] * 1000)
    start = max(lower, round(raw.start * 1000))
    end = min(upper, round(raw.end * 1000))
    if end - start < 300 or np.max(np.abs(pcm[start * 16 : end * 16])) < 0.001:
        return None
    words = []
    for word in raw.words:
        a = max(start, round(word.start * 1000))
        b = min(end, round(word.end * 1000))
        if a > b:
            return None
        words.append(Word(a, b, word.word))
    return key, Segment(start, end, text, words, low_confidence=True)


def probe_speech(whisper, pcm: np.ndarray, *, lang: str) -> list[Segment]:
    """Bypass VAD for at most 30 seconds. Return tentative evidence only."""
    clips = _windows(pcm)
    if not clips:
        return []
    raw, _ = whisper.pipeline.transcribe(
        pcm,
        language=lang,
        task="transcribe",
        batch_size=whisper.batch_size,
        chunk_length=30,
        clip_timestamps=clips,
        beam_size=1,
        vad_filter=False,
        word_timestamps=True,
        max_new_tokens=224,
    )
    # The batched backend sets seek to the originating clip offset in 10 ms frames.
    by_seek = {int(clip["start"] * 100): clip for clip in clips}
    candidates = []
    for item in raw:
        if item.seek in by_seek and (hit := _candidate(item, pcm, by_seek[item.seek])):
            candidates.append(hit)
    counts = Counter(key for key, _ in candidates)
    return [segment for key, segment in candidates if counts[key] == 1]
