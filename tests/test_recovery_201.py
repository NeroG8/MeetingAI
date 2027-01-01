from itertools import pairwise
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import pytest

from meetingai.asr.engine import RATE
from meetingai.asr.recovery import probe_speech


def _fake(*segments):
    pipeline = SimpleNamespace(transcribe=Mock(return_value=(iter(segments), None)))
    return SimpleNamespace(pipeline=pipeline, batch_size=4)


def _raw(offset=0, text="把右上角按钮隐藏", **overrides):
    data = {
        "seek": int(offset * 100),
        "start": offset + 0.1,
        "end": offset + 2,
        "text": text,
        "no_speech_prob": 0.2,
        "avg_logprob": -0.5,
        "compression_ratio": 1.1,
        "words": [SimpleNamespace(start=offset + 0.1, end=offset + 2, word=text, probability=0.88)],
    }
    data.update(overrides)
    return SimpleNamespace(**data)


def _audio(seconds):
    return np.full(round(RATE * seconds), 0.1, dtype=np.float32)


def test_probe_one_prompt_free_batch_and_no_double_offsets():
    pcm = _audio(90.28)
    model = _fake(_raw(40), _raw(80, "保留原来的颜色"))
    hits = probe_speech(model, pcm, lang="zh")
    call = model.pipeline.transcribe
    call.assert_called_once()
    kwargs = call.call_args.kwargs
    assert call.call_args.args[0] is pcm
    assert kwargs["language"] == "zh" and "initial_prompt" not in kwargs
    assert kwargs["vad_filter"] is False and kwargs["word_timestamps"] is True
    assert kwargs["clip_timestamps"] == [
        {"start": 0, "end": 10},
        {"start": 40, "end": 50},
        {"start": 80, "end": 90},
    ]
    assert all(s.low_confidence for s in hits)
    assert [(s.start_ms, s.end_ms) for s in hits] == [(40100, 42000), (80100, 82000)]
    assert hits[-1].words[0].start_ms == 80100


@pytest.mark.parametrize("seconds", [1.125, 29.75, 30, 30.001, 30.999, 119.91])
def test_probe_budget_and_clip_boundaries(seconds):
    model = _fake()
    pcm = _audio(seconds)
    assert probe_speech(model, pcm, lang="en") == []
    clips = model.pipeline.transcribe.call_args.kwargs["clip_timestamps"]
    if seconds <= 30:
        assert clips == [{"start": 0, "end": seconds}]
    else:
        assert len(clips) == 3
        assert sum(c["end"] - c["start"] for c in clips) <= 30
        assert all(a["end"] <= b["start"] for a, b in pairwise(clips))
        assert clips[-1]["end"] <= seconds


def test_probe_ignores_silence_padding_and_duplicate_refrains():
    pcm = _audio(90)
    pcm[40 * RATE : 50 * RATE] = 0
    model = _fake(
        _raw(0, "重复的幻觉字幕"),
        _raw(0, "十秒外是填充", start=10.2, end=12),
        _raw(40, "这个窗口静音"),
        _raw(80, "重复的幻觉字幕。"),
    )
    assert probe_speech(model, pcm, lang="zh") == []
    assert len(model.pipeline.transcribe.call_args.kwargs["clip_timestamps"]) == 2
    silent = _fake()
    assert probe_speech(silent, np.zeros(RATE), lang="zh") == []
    assert probe_speech(silent, _audio(0.1), lang="zh") == []
    silent.pipeline.transcribe.assert_not_called()


def test_probe_clips_word_and_segment_to_short_audio():
    model = _fake(_raw())
    (hit,) = probe_speech(model, _audio(1.65), lang="zh")
    assert hit.end_ms == hit.words[-1].end_ms == 1650


@pytest.mark.parametrize(
    "change",
    [
        {"text": "订阅！" * 4},
        {"text": "Thanks for watching!"},
        {"text": "......"},
        {"text": "嗯"},
        {"compression_ratio": 3.0},
        {"no_speech_prob": 0.72},
        {"avg_logprob": -1.15},
        {"words": []},
        {"words": [SimpleNamespace(probability=0.03)]},
        {"words": [SimpleNamespace(probability=0.97, start=4.5, end=4.6)]},
    ],
)
def test_probe_rejects_weak_and_unaligned_evidence(change):
    assert probe_speech(_fake(_raw(**change)), _audio(6), lang="zh") == []
