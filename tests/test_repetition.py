"""Local repetition recovery must preserve the rest of the user's instructions."""

from types import SimpleNamespace

import numpy as np
import pytest

from meetingai.asr.repetition import brief_text, review_loops
from meetingai.asr.worker import Whisper
from meetingai.models import Segment, Word


def loop(unit="行", count=47, step=20, prefix="不要调到-0.5，", suffix=""):
    words = [Word(1000, 1800, prefix)] if prefix else []
    for i in range(count):
        t = 1800 + step * i
        words.append(Word(t, t + step, unit + ("，" if i < count - 1 else "")))
    if suffix:
        words.append(Word(words[-1].end_ms, words[-1].end_ms + 300, suffix))
    return Segment(1000, words[-1].end_ms, "".join(w.text for w in words), words)


def test_bad_alignment_rechecks_only_region_before_next_sentence():
    pcm = np.ones(16000 * 4, dtype=np.float32)
    bad = loop()
    neighbor = Segment(2600, 3500, "下一句")
    calls = []

    def retry(clip):
        calls.append(len(clip))
        return [Segment(0, 920, "不要调到-0.5行")]

    first, other = review_loops([bad, neighbor], pcm, retry)
    assert calls == [1600 * 16]
    assert first.text == "不要调到-0.5，行"
    assert first.words == [bad.words[0], Word(1800, 1820, "行")]
    assert first.start_ms == 1000 and first.end_ms == 1820
    assert other is neighbor and bad.text.count("行") == 47


def test_preserve_intentional_double_and_suffix():
    bad = loop("不要", suffix="。改成8，9改成10")
    pcm = np.ones(4 * 16000)
    heard = Segment(0, 2100, "不要调到-0.5不要不要改成8，9改成10")
    (fixed,) = review_loops([bad], pcm, lambda _: [heard])
    assert fixed.text == "不要调到-0.5，不要，不要。改成8，9改成10"
    assert fixed.words[-1] == bad.words[-1]
    assert fixed.end_ms == bad.end_ms


def test_clear_speech_numeric_runs_and_symbols_never_retry():
    ordinary = [
        loop("行", count=3),
        loop("不要", count=7),
        loop("八", count=8),
        loop("1", count=12),
        loop("OK", count=10, step=300),
        loop(" C++ C# ", count=8),
        Segment(0, 200, "重复" * 30),
    ]
    # Zero-duration characters alone are common in otherwise well-timed Chinese.
    words = [
        w
        for i in range(8)
        for w in (Word(i * 800, i * 800, "点"), Word(i * 800, (i + 1) * 800, "击"))
    ]
    ordinary.append(Segment(0, 6400, "点击" * 8, words))
    mismatch = loop()
    mismatch.words[0].text = "不要调到05"
    ordinary.append(mismatch)
    for s in ordinary:
        result = review_loops([s], np.ones(16000 * 8), lambda _: pytest.fail("unnecessary retry"))
        assert result == [s] and brief_text(s) == s.text


@pytest.mark.parametrize(
    "outcome", ["lost_negative", "changed_number", "weak", "loop", "empty", "error"]
)
def test_uncertain_recheck_keeps_original_and_labels_brief(outcome):
    bad = loop(suffix="，六改八")
    same = "不要调到-0.5行六改八"

    def retry(clip):
        if outcome == "error":
            raise IndexError("optional decoding failed")
        if outcome == "empty":
            return []
        text = {
            "lost_negative": same[1:],
            "changed_number": same.replace("八", "九"),
            "loop": bad.text,
        }.get(outcome, same)
        return [Segment(0, 500, text, low_confidence=outcome == "weak")]

    (result,) = review_loops([bad], np.ones(4 * 16000), retry)
    assert result.low_confidence and result.text == bad.text and result.words == bad.words
    shown = brief_text(result)
    assert shown.startswith("不要调到-0.5") and shown.endswith("六改八")
    assert "×47" in shown and shown.count("行") == 1


def test_retry_budget_and_clip_options():
    bad = loop(count=12)
    another = loop(count=11)
    another.start_ms = 2600
    another.end_ms = 3200
    calls = []

    def transcribe(pcm, **options):
        calls.append((len(pcm), options))
        return [], None

    instance = object.__new__(Whisper)
    instance.pipeline = SimpleNamespace(transcribe=transcribe)
    result = review_loops([bad, another], np.ones(16000 * 4), lambda x: instance._retry(x, "zh"))
    assert all(s.low_confidence for s in result)
    ((size, opts),) = calls
    assert size == (bad.end_ms - bad.start_ms) * 16
    assert opts["beam_size"] == 3 and opts["language"] == "zh"
    assert not opts["vad_filter"] and opts["word_timestamps"]
    assert "initial_prompt" not in opts and "hotwords" not in opts
    assert opts["clip_timestamps"] == [{"start": 0, "end": size / 16000}]
    bad.end_ms = 32_000
    review_loops([bad], np.ones(16000 * 33), lambda _: pytest.fail("retry too long"))
