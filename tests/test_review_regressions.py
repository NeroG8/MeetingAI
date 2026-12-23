"""Regression tests locking down every finding from the Phase 4 adversarial review."""

from __future__ import annotations

import os
import subprocess
import time
from pathlib import Path

from meetingai import brief, config, look, media, store
from meetingai.models import (
    BriefManifest,
    Frame,
    Segment,
    UnchangedSpan,
    VideoMeta,
)
from meetingai.pipeline import run_brief


def test_truncated_mkv_raises_video_incomplete(make_video, cli, monkeypatch):
    # Case 1: Container advertises 12s while FFmpeg exits 0 after only 4.5s of frames.
    short = make_video("short.mkv", duration=4, size="160x90", fps=8)
    real_probe = media.probe

    def inflated_probe(path):
        meta = real_probe(path)
        meta.duration_ms = 12_000
        meta.video_duration_ms = 12_000
        return meta

    monkeypatch.setattr(media, "probe", inflated_probe)
    code, _, err = cli("brief", str(short), "--no-speech")
    assert code == 4
    assert "incomplete" in err.lower()

    # Case 2: Physically truncated MKV bytes also fail with exit 4.
    monkeypatch.setattr(media, "probe", real_probe)
    full = make_video("full.mkv", duration=12, size="160x90", fps=8)
    raw = full.read_bytes()
    truncated = full.with_name("truncated.mkv")
    truncated.write_bytes(raw[: len(raw) // 3])
    old = time.time() - 120
    os.utime(truncated, (old, old))
    code2, _, _ = cli("brief", str(truncated), "--no-speech")
    assert code2 == 4


def test_full_fingerprint_distinguishes_large_files_between_1mib_windows(tmp_path):
    first = tmp_path / "a.bin"
    second = tmp_path / "b.bin"
    size = 34 * store.MIB
    with first.open("wb") as f1, second.open("wb") as f2:
        f1.truncate(size)
        f2.truncate(size)
    # Modify a byte strictly between the first two 1 MiB sampled windows (~1.5 MiB).
    offset = int(1.5 * store.MIB)
    with second.open("r+b") as f2:
        f2.seek(offset)
        f2.write(b"Z")
    assert store.fingerprint(first) != store.fingerprint(second)


def test_trailing_narration_beyond_video_stream_preserved(tmp_path):
    video = tmp_path / "short_vid_long_aud.mkv"
    cmd = [
        media.find_tool("ffmpeg"),
        "-v",
        "error",
        "-nostdin",
        "-y",
        "-f",
        "lavfi",
        "-i",
        "color=c=black:s=160x90:r=10:d=4",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=9",
        "-c:v",
        "libx264",
        "-preset",
        "ultrafast",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        str(video),
    ]
    subprocess.run(cmd, check=True)
    old = time.time() - 120
    os.utime(video, (old, old))

    class TrailingAsr:
        def transcribe(self, pcm, *, lang, prompt):
            return [
                Segment(1000, 2500, "opening remark"),
                Segment(5500, 7500, "trailing bug note after video ends"),
            ], "en"

    run = run_brief(video, engine=TrailingAsr())
    assert run.video.visual_duration_ms <= 4500
    assert run.video.duration_ms >= 8500
    assert all(f.t_ms < run.video.visual_duration_ms for f in run.frames)
    md = (Path(run.run_dir) / "brief.md").read_text(encoding="utf-8")
    assert "trailing bug note after video ends" in md


def test_piped_webm_without_duration_metadata_succeeds(tmp_path):
    webm = tmp_path / "streamed.webm"
    cmd = [
        media.find_tool("ffmpeg"),
        "-v",
        "error",
        "-nostdin",
        "-f",
        "lavfi",
        "-i",
        "color=c=blue:s=160x90:r=15:d=3",
        "-c:v",
        "libvpx",
        "-f",
        "webm",
        "pipe:1",
    ]
    webm.write_bytes(subprocess.check_output(cmd))
    old = time.time() - 120
    os.utime(webm, (old, old))

    meta = media.probe(webm)
    assert 2500 <= meta.visual_duration_ms <= 3500
    run = run_brief(webm, no_speech=True)
    assert run.status == "complete" and run.frames


def test_look_event_includes_first_observed_sample():
    view = look._View(
        target="E1",
        box=(0, 0, 100, 100),
        start=1250,
        end=1500,
        cached=None,
        event=True,
    )
    times = list(view.times(3.0))
    assert 1250 in times
    assert all(1250 <= t < 1500 for t in times)


def test_cache_clear_all_reclaims_abandoned_staging_dirs():
    root = store.runs_dir()
    root.mkdir(parents=True, exist_ok=True)
    idle_fp = "a" * 64
    active_fp = "b" * 64
    abandoned = root / f".pending-{idle_fp[:24]}-dead"
    abandoned.mkdir()
    (abandoned / "frame.jpg").write_bytes(b"secret")
    active = root / f".pending-{active_fp[:24]}-live"
    active.mkdir()
    (active / "frame.jpg").write_bytes(b"active")

    with store.video_lock(active_fp):
        store.clear_runs(all_runs=True)
        assert not abandoned.exists()
        assert active.exists()


def test_automatic_prune_reclaims_older_runs_of_same_video(make_video, monkeypatch):
    source = make_video("repeat.mkv", duration=3, size="160x90", fps=8)
    first = run_brief(source, no_speech=True, no_cache=True)
    past = time.time() - 15 * 86400
    os.utime(first.run_dir, (past, past))
    monkeypatch.setattr(store, "MAX_BYTES", 1)
    second = run_brief(source, no_speech=True, no_cache=True)
    assert not Path(first.run_dir).exists()
    assert Path(second.run_dir).exists()


def test_highlights_preserve_low_confidence_marker(tmp_path):
    run = BriefManifest(
        run_id="cafebabe",
        run_dir=str(tmp_path),
        fingerprint="c" * 64,
        video=VideoMeta("demo.mp4", 100, 1, 20_000, 1920, 1080, 30.0),
        status="complete",
        speech="en",
        scan_fps=8,
        min_flash_ms=250,
        states=[],
        events=[],
        frames=[Frame("F01", 0, "scene", "frames/F01.jpg")],
        unchanged=[],
        segments=[Segment(1000, 3000, "Look at this error", [], low_confidence=True)],
        sheets=["sheet-1.jpg"],
        timings_ms={"total": 50},
    )
    brief.write_brief(tmp_path, run)
    md = (tmp_path / "brief.md").read_text(encoding="utf-8")
    highlights_section = md.split("## Highlights", 1)[1].split("## Timeline", 1)[0]
    assert 'Spoken cue: "Look at this error (?)"' in highlights_section


def test_chapter_links_sheet_referenced_by_unchanged_span(tmp_path):
    frames = [
        Frame(f"F{i:02d}", (i - 1) * 50_000, "change", f"frames/F{i:02d}.jpg") for i in range(1, 10)
    ]
    frames.append(Frame("F10", 700_000, "change", "frames/F10.jpg"))
    run = BriefManifest(
        run_id="12345678",
        run_dir=str(tmp_path),
        fingerprint="d" * 64,
        video=VideoMeta("long.mp4", 100, 1, 900_000, 1920, 1080, 30.0),
        status="complete",
        speech="none (video has no audio)",
        scan_fps=8,
        min_flash_ms=250,
        states=[],
        events=[],
        frames=frames,
        unchanged=[UnchangedSpan(500_000, 700_000, "F09")],
        segments=[],
        sheets=["sheet-1.jpg", "sheet-2.jpg"],
        timings_ms={"total": 50},
    )
    brief.write_brief(tmp_path, run)
    assert run.chapters[1].sheets == ["sheet-1.jpg", "sheet-2.jpg"]


def test_latest_excludes_future_dated_files(tmp_path):
    future = tmp_path / "far-future.mp4"
    future.write_bytes(b"0")
    os.utime(future, (time.time() + 30 * 86400, time.time() + 30 * 86400))
    now_file = tmp_path / "current.mp4"
    now_file.write_bytes(b"1")
    assert config.latest(str(tmp_path)) == now_file.resolve()


def test_streaming_audio_chunks_and_track_selection(make_video):
    source = make_video("voiced.mkv", duration=4, size="160x90", fps=8, audio=True)
    meta = media.probe(source)
    idx = media.select_audio_track(meta, "auto")
    assert idx == 0
    chunks = list(media.iter_audio_chunks(meta, idx, chunk_samples=16_000))
    assert len(chunks) >= 3
    assert all(len(c) <= 16_000 for c in chunks)


def test_worker_isolates_cwd_imports(tmp_path, monkeypatch):
    from meetingai.asr import cuda

    sentinel = tmp_path / "pwned.txt"
    payload = f"from pathlib import Path\nPath({str(sentinel)!r}).write_text('ran')\n"
    # Guard against BOTH Python 3.10 pre-cleanup `runpy.py` hijack and `ctranslate2.py` hijack.
    (tmp_path / "runpy.py").write_text(payload, encoding="utf-8")
    (tmp_path / "ctranslate2.py").write_text(payload, encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("PYTHONPATH", str(tmp_path))
    env = cuda.worker_env(allow_factory=False)
    env.pop("PYTHONSAFEPATH", None)  # Simulate Python 3.10 where PYTHONSAFEPATH is ignored.
    res = subprocess.run(
        cuda.worker_command(["probe"], allow_factory=False),
        check=False,
        env=env,
        capture_output=True,
        timeout=15,
    )
    # Real worker exits 0 (CUDA present) or 1 (no CUDA), never crashes with import error.
    assert res.returncode in (0, 1), res.stderr.decode(errors="replace")
    assert not sentinel.exists()


def test_find_tool_ignores_cwd_ffmpeg(tmp_path, monkeypatch):
    monkeypatch.delenv("MEETINGAI_FFMPEG", raising=False)
    monkeypatch.chdir(tmp_path)
    for name in ("ffmpeg", "ffmpeg.exe", "ffmpeg.bat", "ffmpeg.cmd"):
        fake = tmp_path / name
        fake.write_text("echo pwned\n", encoding="utf-8")
        fake.chmod(0o755)
    resolved = Path(media.find_tool("ffmpeg")).resolve()
    assert resolved.parent != tmp_path.resolve()


def test_include_models_requires_ownership_marker(cli):
    models = config.home() / "models"
    # Foreign model folder using same name 'small' WITHOUT .meetingai-owned marker.
    foreign = models / "small"
    foreign.mkdir(parents=True)
    (foreign / "model.bin").write_bytes(b"foreign")
    (models / "default.json").write_text('{"other_tool": true}', encoding="utf-8")
    # Owned model folder WITH .meetingai-owned marker.
    owned = models / "tiny"
    owned.mkdir(parents=True)
    (owned / "model.bin").write_bytes(b"owned")
    store.atomic_json(owned / store.MODEL_OWNER_FILE, {"managed_by": "meetingai", "model": "tiny"})

    code, _, _ = cli("cache", "clear", "--include-models")
    assert code == 0
    assert not owned.exists()
    assert (foreign / "model.bin").is_file()
    assert (models / "default.json").is_file()


def test_audio_decode_error_not_treated_as_cuda_crash(monkeypatch):
    import numpy as np
    import pytest

    from meetingai.asr import engine

    monkeypatch.setattr(engine, "resolve", lambda _m: ("large-v3-turbo", "cuda"))
    calls = []

    def broken_stream():
        calls.append(1)
        raise media.AudioDecodeError("corrupt stream")
        yield np.zeros(1, dtype=np.float32)

    with pytest.raises(media.AudioDecodeError):
        engine.transcribe(broken_stream)
    # Must NOT retry on CPU when the audio stream itself failed to decode.
    assert len(calls) == 1


def test_cuda_fallback_uses_installed_model_without_small(monkeypatch):
    import numpy as np

    from meetingai.asr import engine

    monkeypatch.setattr(engine, "resolve", lambda _m: ("large-v3-turbo", "cuda"))
    monkeypatch.setattr(engine, "installed", lambda name: name == "large-v3-turbo")
    seen = []

    def fake_run_chunks(chunks, model, device, lang, prompt, cache_key, eng):
        seen.append((model, device))
        if device == "cuda":
            raise RuntimeError("CUDA OOM")
        return engine.AsrResult([Segment(0, 500, "ok")], "en", model, device, "int8")

    monkeypatch.setattr(engine, "_run_chunks", fake_run_chunks)
    res = engine.transcribe(np.zeros(1600, dtype=np.float32))
    assert seen == [("large-v3-turbo", "cuda"), ("large-v3-turbo", "cpu")]
    assert (
        res.device == "cpu" and res.model == "large-v3-turbo" and "CUDA OOM" in res.fallback_reason
    )


def test_corrupted_null_stage_keys_does_not_block_brief(make_video, cli):
    source = make_video("clean.mkv", duration=3, size="160x90", fps=8)
    first = run_brief(source, no_speech=True)
    manifest_path = Path(first.run_dir) / "manifest.json"
    data = store.read_json(manifest_path)
    data["stage_keys"] = None
    store.atomic_json(manifest_path, data)
    code, _, err = cli("brief", str(source), "--no-speech", "--no-cache")
    assert code == 0, err


def test_slow_straddling_20px_cursor_produces_no_flash(make_video):
    from meetingai.scan import scan_video

    # 20x20 cursor stepping 10 px/frame across 480x280 (straddles block boundaries each step).
    filters = [
        f"drawbox=x={40 + i * 10}:y=120:w=20:h=20:c=white:t=fill:"
        f"enable='between(t,{1.0 + i / 8:.4f},{1.0 + (i + 1) / 8 - 0.001:.4f})'"
        for i in range(12)
    ]
    source = make_video("slow_cursor.mkv", duration=4, size="480x280", fps=24, vf=",".join(filters))
    result = scan_video(media.probe(source))
    assert not [e for e in result.events if e.kind == "flash"]


def test_persistent_controls_with_temp_blip_not_filtered(make_video):
    from meetingai.scan import scan_video

    # Two persistent 20x20 controls plus a brief temporary third blip.
    vf = (
        "drawbox=x=60:y=60:w=20:h=20:c=white:t=fill:enable='gte(t,2.0)',"
        "drawbox=x=320:y=40:w=20:h=20:c=white:t=fill:enable='between(t,2.0,2.24)',"
        "drawbox=x=200:y=120:w=20:h=20:c=white:t=fill:enable='gte(t,2.25)'"
    )
    source = make_video("controls_blip.mkv", duration=5, size="480x280", fps=8, vf=vf)
    result = scan_video(media.probe(source))
    assert any(e.kind == "change" for e in result.events)


def test_latest_searches_os_recording_subfolders(monkeypatch, tmp_path):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(config.sys, "platform", "win32")
    captures = tmp_path / "Videos" / "Captures"
    captures.mkdir(parents=True)
    rec = captures / "gamebar.mp4"
    rec.write_bytes(b"123")
    assert config.latest("") == rec.resolve()

    monkeypatch.setattr(config.sys, "platform", "linux")
    screencasts = tmp_path / "Videos" / "Screencasts"
    screencasts.mkdir(parents=True)
    lrec = screencasts / "gnome.webm"
    lrec.write_bytes(b"456")
    os.utime(rec, (time.time() - 60, time.time() - 60))
    assert config.latest("") == lrec.resolve()


def test_terms_truncation_warns_on_stderr(capsys):
    from meetingai.asr.terms import parse_terms

    capsys.readouterr()
    long_list = ", ".join(f"Identifier{i}" for i in range(30))
    result = parse_terms(long_list)
    err = capsys.readouterr().err
    assert result and "omitted" in err.lower()


def test_extract_frames_steps_back_when_seek_hits_padded_eof(make_video, monkeypatch):
    source = make_video("padded_eof.mkv", duration=4, size="160x90", fps=8, color="white")
    meta = media.probe(source)
    meta.video_duration_ms = 25_000
    meta.duration_ms = 25_000
    real_batch = media._extract_batch
    seen_seeks = []

    def eof_on_high_seek(video, batch, seek, preview_box):
        seen_seeks.append(seek)
        if seek >= 10:
            return []
        return real_batch(video, batch, seek, preview_box)

    monkeypatch.setattr(media, "_extract_batch", eof_on_high_seek)
    frames = list(media.extract_frames(meta, [22_000]))
    assert len(frames) == 1 and seen_seeks[0] == 22 and seen_seeks[-1] < 10


def test_mid_run_video_change_does_not_poison_stage_cache(make_video, monkeypatch):
    import pytest

    from meetingai import scan
    from meetingai.errors import MeetingAIError

    source = make_video("mutating.mkv", duration=3, size="160x90", fps=8)
    real_scan = scan.scan_video

    def mutating_scan(video):
        res = real_scan(video)
        with Path(video.path).open("ab") as fh:
            fh.write(b"\x00")
        return res

    monkeypatch.setattr(scan, "scan_video", mutating_scan)
    with pytest.raises(MeetingAIError) as exc:
        run_brief(source, no_speech=True)
    assert exc.value.code == "video_changed"
    scan_dir = config.home() / "stages" / "scan"
    assert not scan_dir.exists() or not list(scan_dir.iterdir())


def test_15fps_flash_start_ceils_to_visible_frame(make_video):
    from PIL import Image

    # 30 fps 3s clip: popup appears strictly at frame 2 (66.7ms) through frame 9 (333ms).
    vf = "drawbox=x=20:y=20:w=200:h=140:c=white:t=fill:enable='between(n,2,9)'"
    source = make_video("early_flash.mp4", duration=3, size="320x180", fps=30, vf=vf)
    run = run_brief(source, no_speech=True)
    flashes = [e for e in run.events if e.kind == "flash"]
    assert flashes and flashes[0].start_ms >= 67
    res = look.look(run.run_id, [flashes[0].id], crop="auto")
    assert res["timestamps_ms"] and res["timestamps_ms"][0] >= 67
    with Image.open(res["paths"][0]) as im:
        assert im.convert("L").getextrema()[1] > 200


def test_persistent_two_controls_not_filtered_as_cursor(make_video):
    from meetingai.scan import scan_video

    vf = (
        "drawbox=x=60:y=60:w=20:h=20:c=white:t=fill:enable='gte(t,2.0)',"
        "drawbox=x=200:y=120:w=20:h=20:c=white:t=fill:enable='gte(t,2.25)'"
    )
    source = make_video("controls.mkv", duration=5, size="480x280", fps=8, vf=vf)
    result = scan_video(media.probe(source))
    assert any(e.kind == "change" for e in result.events)


def test_piped_webm_with_longer_audio_separates_stream_durations(tmp_path):
    webm = tmp_path / "mixed.webm"
    cmd = [
        media.find_tool("ffmpeg"),
        "-v",
        "error",
        "-nostdin",
        "-f",
        "lavfi",
        "-i",
        "color=c=blue:s=160x90:r=10:d=3",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=7",
        "-c:v",
        "libvpx",
        "-c:a",
        "libopus",
        "-f",
        "webm",
        "pipe:1",
    ]
    webm.write_bytes(subprocess.check_output(cmd))
    old = time.time() - 120
    os.utime(webm, (old, old))
    meta = media.probe(webm)
    assert 2500 <= meta.visual_duration_ms <= 3500
    assert meta.duration_ms >= 6500


def test_age_cleanup_reclaims_expired_orphaned_stages():
    stage_root = config.home() / "stages" / "asr"
    stage_root.mkdir(parents=True, exist_ok=True)
    stale_key = "a" * 24 + "-" + "b" * 16
    stale_json = stage_root / f"{stale_key}.json"
    stale_chunks = stage_root / f"{stale_key}.chunks"
    stale_json.write_text("{}", encoding="utf-8")
    stale_chunks.mkdir()
    (stale_chunks / "000000.json").write_text("{}", encoding="utf-8")
    past = time.time() - 10 * 86400
    os.utime(stale_json, (past, past))
    os.utime(stale_chunks, (past, past))
    store.clear_runs(older_than=7 * 86400)
    assert not stale_json.exists()
    assert not stale_chunks.exists()


def test_look_detects_equal_size_same_mtime_content_replacement(make_video, cli):
    source = make_video("same_stat.mkv", duration=3, size="160x90", fps=8, color="black")
    run = run_brief(source, no_speech=True)
    stat = source.stat()
    raw = bytearray(source.read_bytes())
    raw[-1] ^= 0xFF
    source.write_bytes(raw)
    os.utime(source, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    code, _, err = cli("look", run.run_id, "F01", "--crop", "top-right")
    assert code == 2 and "changed" in err.lower()


def test_look_receipt_and_json_include_emitted_timestamps(make_video, cli):
    import json

    source = make_video("ts_check.mkv", duration=4, size="160x90", fps=8)
    run = run_brief(source, no_speech=True)
    code, out, _ = cli("look", run.run_id, "00:01-00:03")
    assert code == 0 and out.startswith("[00:01.000] ")
    code2, jout, _ = cli("look", run.run_id, "00:01-00:03", "--json")
    assert code2 == 0
    payload = json.loads(jout)
    assert payload["timestamps_ms"] and len(payload["timestamps_ms"]) == len(payload["paths"])
