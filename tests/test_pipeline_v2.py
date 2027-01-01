"""Offline end-to-end checks with generated media and isolated cache roots."""

import os
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pytest

from meetingai import brief, config, look, media, store
from meetingai.asr import engine
from meetingai.errors import MeetingAIError
from meetingai.models import Segment
from meetingai.pipeline import run_brief


class _LocalVoice:
    def transcribe(self, pcm, *, lang):
        return [Segment(120, 700, "示例")], "zh"


def test_cold_and_cached_file_reads_and_budgets(make_video, monkeypatch):
    video = make_video(audio=True, duration=1)
    calls = []
    original = store.fingerprint

    def counted(path):
        calls.append(path)
        return original(path)

    monkeypatch.setattr(store, "fingerprint", counted)
    voice = _LocalVoice()
    first = run_brief(video, mode="lite", engine=voice)
    assert len(calls) == 2
    calls.clear()
    hit = run_brief(video, mode="lite", engine=voice)
    assert hit.cached and hit.run_id == first.run_id and len(calls) == 1
    second = run_brief(video, mode="deep", engine=voice)
    third = run_brief(video, mode="deep", max_frames=2, engine=voice)
    assert len({r.run_id for r in [first, second, third]}) == 3
    assert first.stage_keys == second.stage_keys == third.stage_keys
    assert second.stage_hits == {"scan": True, "asr": True}


def test_legacy_transcripts_are_never_reused_even_with_an_empty_prompt(make_video):
    video = make_video(audio=True, duration=1)
    old_key = store.stage_key(
        store.fingerprint(video),
        "asr-v2.0.1",
        "1.0",
        engine.model_cache_tag("auto"),
        f"{_LocalVoice.__module__}.{_LocalVoice.__qualname__}",
        "auto",
        "",
        "auto",
        False,
    )
    stale = engine.AsrResult([Segment(120, 700, "stale")], "en", "small", "cpu", "int8")
    path = config.home() / "stages" / "asr" / f"{old_key}.json"
    store.atomic_json(path, {"audio_track": 0, "result": asdict(stale)})
    run = run_brief(video, engine=_LocalVoice())
    assert not run.stage_hits["asr"] and run.stage_keys["asr"] != old_key
    assert run.segments == [Segment(120, 700, "示例")]
    assert path.is_file()


def test_fallback_tracked_retried_and_cleared(make_video, monkeypatch):
    video = make_video(audio=True, duration=1)
    monkeypatch.setattr(engine, "installed", lambda _: True)
    attempts = []

    def fake(*args, **kwargs):
        attempts.append(1)
        return engine.AsrResult([Segment(50, 600, "voice")], "en", "small", "cpu", "int8", "oom")

    monkeypatch.setattr(engine, "transcribe", fake)
    first = run_brief(video)
    root = config.home() / "stages" / "asr"
    stage = root / f"{first.stage_keys['asr']}.json"
    assert stage.is_file()
    second = run_brief(video)
    assert len(attempts) == 2 and first.run_id != second.run_id
    store.clear_runs(run_id=first.run_id)
    assert stage.exists()  # Still referenced by the second run.
    store.clear_runs(run_id=second.run_id)
    assert not list(root.iterdir())


def test_brief_resumes_after_keyboard_interrupt(make_video, monkeypatch):
    video = make_video(audio=True, duration=2)
    monkeypatch.setattr(engine, "CHUNK_SAMPLES", 16000)
    calls = []

    class Voice(_LocalVoice):
        def transcribe(self, pcm, **kwargs):
            calls.append(float(pcm[0]))
            if len(calls) == 2:
                raise KeyboardInterrupt
            return super().transcribe(pcm, **kwargs)

    chunks = [np.full(16000, value, np.float32) for value in (0.25, 0.5)]
    monkeypatch.setattr(media, "iter_audio_chunks", lambda *a, **k: iter(chunks))
    with pytest.raises(KeyboardInterrupt):
        run_brief(video, engine=Voice())
    assert len(list(config.home().rglob("000000.json"))) == 1
    run = run_brief(video, engine=Voice())
    assert run.status == "complete" and calls == [0.25, 0.5, 0.5]
    assert [s.start_ms for s in run.segments] == [120, 1120]


def test_resume_rechecks_decoded_chunk(monkeypatch):
    monkeypatch.setattr(engine, "CHUNK_SAMPLES", 16000)
    calls = []

    class Voice(_LocalVoice):
        def transcribe(self, pcm, **kwargs):
            calls.append(float(pcm[0]))
            return super().transcribe(pcm, **kwargs)

    for value in (0.25, 0.25, 0.5):
        engine.transcribe(np.full(16000, value, np.float32), cache_key="same", engine=Voice())
    assert calls == [0.25, 0.5]


def test_final_check_rejects_same_size_same_mtime_and_purges_checkpoints(make_video, monkeypatch):
    video = make_video(audio=True, duration=2)
    monkeypatch.setattr(engine, "CHUNK_SAMPLES", 16000)
    original = brief.write_brief

    def replace_synthetic_source(*args):
        original(*args)
        meta = video.stat()
        with video.open("r+b") as media_file:
            first = media_file.read(1)[0]
            media_file.seek(0)
            media_file.write(bytes([first ^ 1]))
        os.utime(video, ns=(meta.st_atime_ns, meta.st_mtime_ns))

    monkeypatch.setattr(brief, "write_brief", replace_synthetic_source)
    with pytest.raises(MeetingAIError) as exc:
        run_brief(video, engine=_LocalVoice())
    assert exc.value.code == "video_changed"
    assert not store.list_runs()
    assert not list((config.home() / "stages").rglob("*.json"))


def test_sensitive_isolated_and_explicit_clear(make_video, monkeypatch):
    video = make_video(audio=True, duration=2)
    monkeypatch.setattr(engine, "CHUNK_SAMPLES", 16000)
    with monkeypatch.context() as patch:
        patch.setattr(store, "clear_runs", lambda **kw: pytest.fail("unexpected shared pruning"))
        run = run_brief(video, sensitive=True, engine=_LocalVoice())
        another = run_brief(video, sensitive=True, engine=_LocalVoice())
    root = Path(run.run_dir)
    assert run.sensitive and not run.managed and not run.stage_keys and not run.cached
    assert run.run_id != another.run_id and root.parent == config.home() / "private"
    assert (root / "brief.md").exists() and (root / run.sheets[0]).exists()
    assert not (root / "frames").exists()
    assert not store.list_runs()
    assert look.look(str(root), ["F01"])["paths"]
    assert {p.name for p in config.home().iterdir()} == {"private"}
    store.clear_runs(all_runs=True)
    assert root.exists()
    with store.run_lock(root, run.to_dict()):
        assert store.clear_runs(run_id=run.run_id)["skipped"] == [run.run_id]
    assert store.clear_runs(run_id=run.run_id)["removed"] == [run.run_id]
    assert not root.exists() and Path(another.run_dir).exists() and video.exists()


def test_private_custom_out_is_user_managed(make_video, tmp_path):
    out = tmp_path / "local"
    run = run_brief(make_video(duration=1), sensitive=True, out=out)
    root = Path(run.run_dir)
    assert root.parent == out / "private"
    assert (root / ".gitignore").read_bytes() == b"*\n"
    with pytest.raises(MeetingAIError):
        store.clear_runs(run_id=run.run_id)
    assert root.exists() and not config.home().exists()


def test_clear_respects_ownership_even_in_same_home(make_video, cli):
    source = make_video(duration=1)
    custom = run_brief(source, out=config.home())
    private = run_brief(source, sensitive=True)
    store.clear_runs(all_runs=True)
    assert Path(custom.run_dir).exists() and Path(private.run_dir).exists()
    unowned = store.private_dir() / ("p-" + "a" * 16)
    unowned.mkdir()
    store.atomic_json(unowned / "manifest.json", {"run_id": unowned.name})
    assert cli("cache", "clear", unowned.name)[0] == 2
    assert cli("cache", "clear", private.run_id)[0] == 0
    assert not Path(private.run_dir).exists()
    assert unowned.exists() and Path(custom.run_dir).exists() and source.exists()


def test_broad_cleanup_skips_unowned_pending_and_installing_dirs():
    pending = store.runs_dir() / ".pending-other-job"
    pending.mkdir(parents=True)
    foreign = config.home() / "models" / "small"
    foreign.mkdir(parents=True)
    (foreign / ".installing").touch()
    mismatched = config.home() / "models" / "tiny"
    store.atomic_json(
        mismatched / store.MODEL_OWNER_FILE,
        {"managed_by": "meetingai", "model": "base"},
    )
    report = store.clear_runs(all_runs=True, include_models=True)
    assert not report["models_cleared"]
    assert pending.is_dir() and foreign.is_dir() and mismatched.is_dir()
