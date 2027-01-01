"""Verify very dense repetition against a single independent audio window."""

from __future__ import annotations

import re
from dataclasses import replace

from ..models import Segment

_RUN = re.compile(r"([^\W_]{1,16}?)\1{7,}")
_SEPARATORS = " ,，、。!?！？…"


def _key(text: str) -> str:
    return "".join(c for c in text if c not in _SEPARATORS)


def _suspect(segment: Segment):
    """Match on letters, but keep offsets in whole ASR words, including punctuation."""
    text = _key(segment.text)
    if not _RUN.search(text):
        return None
    if "".join(w.text for w in segment.words).strip() != segment.text:
        return None
    boundaries = {0: 0}
    pos = 0
    for i, word in enumerate(segment.words, 1):
        pos += len(_key(word.text))
        boundaries[pos] = i
    for hit in _RUN.finditer(text):
        unit = hit[1]
        if any(c.isnumeric() for c in unit):
            continue
        if hit.start() not in boundaries or hit.end() not in boundaries:
            continue
        first, last = boundaries[hit.start()], boundaries[hit.end()]
        words = segment.words[first:last]
        count = len(hit[0]) // len(unit)
        # Repetition alone may be intentional. Require collapsed word timings too.
        duration = words[-1].end_ms - words[0].start_ms
        if 0 <= duration <= count * 70:
            return hit, boundaries, count
    return None


def _splice(segment, hit, boundaries, keep, *, note=""):
    """Only remove whole duplicate words. Never import new content from the retry."""
    split = hit.start() + keep * len(hit[1])
    if split not in boundaries:
        return None
    left = segment.words[: boundaries[split]]
    last = boundaries[hit.end()]
    right = segment.words[last:]
    # Preserve the final punctuation, rather than a comma between repetitions.
    final = segment.words[last - 1].text
    ending = final[len(final.rstrip(_SEPARATORS)) :]
    left[-1] = replace(left[-1], text=left[-1].text.rstrip(_SEPARATORS) + ending)
    text = "".join(w.text for w in left) + note + "".join(w.text for w in right)
    end = segment.end_ms if right else left[-1].end_ms
    return replace(segment, text=text.strip(), words=left + right, end_ms=end)


def brief_text(segment: Segment) -> str:
    """Compact inconclusive loops for the reader while keeping the raw transcript."""
    if segment.low_confidence and (suspect := _suspect(segment)):
        hit, boundaries, count = suspect
        note = f" [possible ASR loop ×{count}, verify audio] "
        if short := _splice(segment, hit, boundaries, 1, note=note):
            return short.text
    return segment.text


def review_loops(segments: list[Segment], pcm, retry) -> list[Segment]:
    """At most one retry per chunk. Keep unverified material as uncertain evidence."""
    result = list(segments)
    pending = []
    for i, segment in enumerate(segments):
        if suspect := _suspect(segment):
            result[i] = replace(segment, low_confidence=True)
            pending.append((i, suspect))
    if not pending:
        return result
    i, (hit, boundaries, _) = max(pending, key=lambda pair: pair[1][2])
    original = segments[i]
    start = max(original.start_ms, segments[i - 1].end_ms if i else 0)
    end = min(original.end_ms, len(pcm) // 16)
    if i + 1 < len(segments):
        end = min(end, segments[i + 1].start_ms)
    if not 300 <= end - start <= 30_000:
        return result
    try:
        heard = retry(pcm[start * 16 : end * 16])
    except (RuntimeError, ValueError, OSError, LookupError, ArithmeticError, TypeError):
        # A failed optional check must not discard the successful main transcription.
        return result
    if not heard or any(s.low_confidence for s in heard):
        return result
    key = _key("".join(s.text for s in heard))
    if _RUN.search(key):
        return result
    for keep in range(1, 8):
        shorter = _splice(original, hit, boundaries, keep)
        if (
            shorter
            and _key(shorter.text) == key
            and start < shorter.end_ms <= end
            and shorter.words[-1].end_ms <= shorter.end_ms
        ):
            result[i] = shorter
            break
    return result
