"""Coverage for the empty-audio review as a pipeline behavior."""

from pathlib import Path

import numpy as np
import pytest

from meetingai import brief, config, media
from meetingai.asr import engine
from meetingai.models import Segment
from meetingai.pipeline import run_brief


class TestVoice:
    __test__ = False

    def __init__(self):
        self.calls = []

    def transcribe(self, pcm, *, lang):
        self.calls.append("normal")
        return [], "zh"

    def review(self, pcm, *, lang):
        self.calls.append("review-" + lang)
        return [Segment(220, 800, "Unverified action", low_confidence=True)]


def test_activity_and_bounded_review_over_long_files(monkeypatch):
    monkeypatch.setattr(engine, "CHUNK_SAMPLES", 32000)
    voice = TestVoice()
    samples = np.zeros(4 * 32000, np.float32)
    samples[32000:64000] = 0.08
    result = engine.transcribe(samples, engine=voice, cache_key="retry")
    assert voice.calls == ["normal"] * 4 + ["review-zh"]
    assert result.segments == [] and result.language == ""
    assert result.review["active_ms"] == 2000
    assert result.review["candidates"][0]["start_ms"] == 2220
    assert result.review["candidates"][0]["low_confidence"]
    voice.calls.clear()
    assert engine.transcribe(samples, engine=voice, cache_key="retry") == result
    assert voice.calls == ["review-zh"]


@pytest.mark.parametrize("kind", ["silence", "quiet", "spike", "late_voice"])
def test_no_review_on_quiet_or_eventual_speech(kind, monkeypatch):
    monkeypatch.setattr(engine, "CHUNK_SAMPLES", 32000)

    class LateVoice(TestVoice):
        def transcribe(self, pcm, **kwargs):
            if kind == "late_voice" and self.calls:
                return [Segment(100, 600, "actual words")], "en"
            return super().transcribe(pcm, **kwargs)

    voice = LateVoice()
    samples = np.zeros(64000, np.float32)
    if kind == "quiet":
        samples[:] = 0.0001
    elif kind == "spike":
        samples[:4000] = 0.8
    elif kind == "late_voice":
        samples[:] = 0.09
    result = engine.transcribe(samples, engine=voice, alternate=lambda: pytest.fail("unexpected"))
    assert result.review is None
    assert all(not k.startswith("review") for k in voice.calls)
    assert bool(result.segments) == (kind == "late_voice")


def test_auto_other_track_limited_and_time_base():
    voice = TestVoice()
    result = engine.transcribe(
        np.full(32000, 0.15, np.float32),
        engine=voice,
        alternate=lambda: (1, np.full(32000, 0.18, np.float32)),
    )
    assert voice.calls == ["normal", "review-auto"]
    assert result.review["alternate_track"] == 1
    assert result.review["outcome"] == "tentative"


def test_partial_review_isolated_and_cached(make_video):
    video = make_video(duration=2, audio=True)
    voice = TestVoice()
    run = run_brief(video, engine=voice)
    assert run.status == "partial" and not run.segments
    assert "Audio activity" in brief.receipt(run)
    text = (Path(run.run_dir) / "brief.md").read_text(encoding="utf8")
    assert "Audio warning" in text and "Check the microphone" in text
    timeline, candidates = text.split("## Tentative audio excerpts")
    assert "Unverified action" not in timeline
    assert "(?) Unverified action" in candidates
    again = run_brief(video, engine=voice)
    assert again.cached and again.run_id == run.run_id
    assert voice.calls == ["normal", "review-zh"]
    assert run_brief(video, engine=voice, mode="deep").asr == run.asr
    assert voice.calls == ["normal", "review-zh"]


def test_transient_review_failure_retains_warning_and_retries(make_video):
    class Recover(TestVoice):
        def review(self, pcm, *, lang):
            if len(self.calls) == 1:
                raise RuntimeError("failed")
            return []

    video = make_video(duration=2, audio=True)
    voice = Recover()
    failed = run_brief(video, engine=voice)
    assert failed.status == "partial" and failed.asr["review"]["outcome"] == "failed"
    good = run_brief(video, engine=voice)
    assert good.run_id != failed.run_id and "unconfirmed" == good.asr["review"]["outcome"]
    assert run_brief(video, engine=voice).cached


def test_automatic_vs_pinned_alternate(monkeypatch, make_video):
    video = make_video(duration=2, audio=True)
    meta = media.probe(video)
    meta.audio_tracks.append(media.AudioTrackInfo(1))
    monkeypatch.setattr(media, "probe", lambda _: meta)
    config.set_option("audio-track", "0")
    calls = []

    def other(video, index):
        calls.append(index)
        return 1, np.full(32000, 0.1, np.float32)

    monkeypatch.setattr(media, "alternate_speech_sample", other)
    primary = run_brief(video, engine=TestVoice())
    manual = run_brief(video, engine=TestVoice(), audio_track="0")
    assert primary.asr["review"]["alternate_track"] == 1
    assert manual.asr["review"]["alternate_track"] is None
    assert primary.run_id != manual.run_id and calls == [0]


def test_mic_candidate_silence_and_upper_limit(monkeypatch, make_video):
    meta = media.probe(make_video(duration=2, audio=True))
    meta.audio_tracks = [media.AudioTrackInfo(i) for i in range(5)]
    seen = []

    def fake(video, index, *, chunk_samples):
        seen.append(index)
        assert chunk_samples == 30 * 16000
        yield np.full(16000, 0.2, np.float32)
        pytest.fail("must not decode the entire alternate stream")

    monkeypatch.setattr(media, "iter_audio_chunks", fake)
    monkeypatch.setattr(media, "_voice_scores", lambda samples: [7000, 7900])
    assert media.alternate_speech_sample(meta, 1) is None
    assert seen == [0, 2]
    monkeypatch.setattr(media, "_voice_scores", lambda samples: [0, 9000])
    assert media.alternate_speech_sample(meta, 1)[0] == 2
