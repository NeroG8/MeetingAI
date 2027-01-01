import errno
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

import pytest
from PIL import Image, JpegImagePlugin

from meetingai import config, media, scan, store
from meetingai.asr import engine
from meetingai.models import Segment, Word
from meetingai.pipeline import run_brief


def _ok(cli, *args):
    code, out, err = cli(*args, "--json")
    assert code == 0, (out, err)
    assert out.isascii() and len(out.splitlines()) == 1
    result = json.loads(out)
    assert result["ok"] is True
    return result


def _error(cli, code, exit_code, *args):
    status, out, _ = cli(*args, "--json")
    assert status == exit_code, out
    assert out.isascii() and len(out.splitlines()) == 1
    data = json.loads(out)
    assert set(data) == {"ok", "error"} and data["ok"] is False
    assert set(data["error"]) == {"code", "message", "fix"}
    assert data["error"]["code"] == code
    return data["error"]


def _popup(make_video):
    vf = "drawbox=x=480:y=20:w=120:h=80:c=white:t=fill:enable='between(t,1.2,1.55)'"
    return make_video(vf=vf)


def test_look_validates_entire_request_then_renders_native_jpeg(cli, make_video):
    video = _popup(make_video)
    run = _ok(cli, "brief", video)
    rid = run["run_id"]
    path = Path(run["run_dir"])
    assert run["schema_version"] == "1.0"
    assert run["events"][0]["label"] == "@top-right"
    assert all(isinstance(v, int) and v >= 0 for v in run["timings_ms"].values())
    for invalid in ["F88", "E3", "00:01-00:05", "00:04", "1:02:03.4"]:
        _error(cli, "target_not_found", 2, "look", rid, "F01", invalid)
    typo = _error(cli, "invalid_args", 2, "look", rid, "F01", "--crop", "320:90:160:90")
    assert "640x360" in typo["fix"] and "--crop 50:25:25:25" in typo["fix"]
    _error(cli, "invalid_args", 2, "look", rid, "F01", "--crop", "0:0:0:10")
    _error(cli, "invalid_args", 2, "look", rid, "F01", "--fps", "nan")
    assert not (path / "looks").exists()

    views = _ok(cli, "look", rid, "F01", "E1", "00:01.3", "00:00-00:03")
    assert len(views["paths"]) >= 6
    for file in map(Path, views["paths"]):
        assert file.parent == path / "looks"
        assert re.fullmatch(r"look_[\w.-]+_[\w.-]+_[a-f0-9]+\.jpg", file.name)
        with Image.open(file) as image:
            assert max(image.size) <= 1568
            assert JpegImagePlugin.get_sampling(image) == 0
            if file.name.startswith("look_E1"):
                assert image.getpixel((image.width // 2, image.height // 2))[0] > 235
    zoom = _ok(cli, "look", rid, "1.3", "--crop", "75:0:25:50")
    assert zoom["scales"] == ["scaled to 200%"]
    with Image.open(zoom["paths"][0]) as image:
        assert image.size == (320, 360)
    again = _ok(cli, "look", rid, "F01", "--crop", "top-right")
    assert again["scales"] == ["scale 1:1"]
    with Image.open(again["paths"][0]) as image:
        assert image.size == (320, 180)
    # Modifying the mtime alone invalidates even full cached views.
    os.utime(video, ns=(video.stat().st_atime_ns, video.stat().st_mtime_ns + 1_000_000_000))
    error = _error(cli, "video_changed", 2, "look", rid, "F01", "--crop", "full")
    assert error["message"] == "The video has changed since this run. Run meetingai brief again."
    video.rename(video.with_suffix(".bak"))
    full = _ok(cli, "look", rid, "F01", "--crop", "full")
    assert full["paths"] == [str(path / "frames" / "F01.jpg")]
    _error(cli, "file_not_found", 2, "look", rid, "E1", "--crop", "full")
    _error(cli, "file_not_found", 2, "look", rid, "F01")


def test_range_selection_dedup_truncation_and_distinct_hash(cli, make_video):
    vf = "drawbox=x=0:y=0:w=640:h=360:c=white:t=fill:enable='lt(mod(n+2,20),10)'"
    rid = _ok(cli, "brief", make_video(duration=5, vf=vf))["run_id"]
    first = _ok(cli, "look", rid, "00:00-00:05")
    assert len(first["paths"]) == 12
    assert first["notices"] == ["Showing 12 of 15 frames. Use a shorter range to see more."]
    second = _ok(cli, "look", rid, "00:00-00:05", "--fps", "6", "--max-frames", "4")
    assert len(second["paths"]) == 4
    assert not set(first["paths"]).intersection(second["paths"])
    assert all(Path(p).exists() for p in [*first["paths"], *second["paths"]])
    flat = _ok(cli, "look", rid, "0-0.2", "--fps", "30")
    assert len(flat["paths"]) == 1


def test_look_downscales_large_frames_and_receipts(cli, make_video):
    source = make_video(size="1920x1080", fps=2, duration=1)
    rid = _ok(cli, "brief", source)["run_id"]
    code, out, _ = cli("look", rid, "0", "--crop", "full")
    assert code == 0 and "scaled to 82%" in out and out.startswith("[00:00.000] ")
    with Image.open(out.partition("] ")[2].partition(" (scaled")[0]) as image:
        assert image.size == (1568, 882)


def test_out_directory_and_exact_receipt(cli, make_video, tmp_path):
    video = _popup(make_video)
    destination = tmp_path / "project output"
    code, out, err = cli("brief", video, "--out", destination)
    assert code == 0 and "\r" not in err
    assert (destination / "runs" / ".gitignore").read_bytes() == b"*\n"
    (run,) = [p for p in (destination / "runs").iterdir() if p.is_dir()]
    assert out.startswith(f"Status: complete | run {run.name} | ")
    assert "cached: false" in out
    assert f"Video:  {video} (00:04, 640x360)" in out
    assert f"Read:   {run / 'brief.md'}" in out
    assert f"View:   {run / 'sheet-1.jpg'}" in out
    assert f'Zoom:   meetingai look "{run}" E1' in out
    assert _ok(cli, "look", run, "E1")["paths"]
    assert not store.list_runs()
    md = (run / "brief.md").read_bytes().decode()
    assert md.startswith("# Meeting Brief: demo.mkv\n")
    assert "none (video has no audio)" in md and "**E1** `FLASH`" in md
    assert "## Timeline" in md and "## Run details" in md
    (destination / "runs" / ".gitignore").write_text("custom", encoding="utf-8")
    repeated = _ok(cli, "brief", video, "--out", destination)
    assert repeated["cached"] and repeated["run_dir"] == str(run)
    assert (destination / "runs" / ".gitignore").read_text() == "custom"
    assert _ok(cli, "cache", "clear", "--all")["removed"] == []
    assert run.exists()


def test_retired_speech_flag_is_rejected(cli):
    error = _error(cli, "invalid_args", 2, "brief", "example.mp4", "--terms", "custom")
    assert "--terms" in error["message"]


def test_stage_cache_reuse_rename_and_precise_clear(cli, make_video, monkeypatch):
    monkeypatch.setattr(engine, "installed", lambda model: True)
    video = make_video(audio=True)
    languages = []

    def fake(audio, **options):
        assert "prompt" not in options
        languages.append(options["lang"])
        segment = Segment(200, 800, "Look here", [Word(321, 500, "Look")], low_confidence=True)
        return engine.AsrResult([segment], "en", "small", "cpu", "int8")

    monkeypatch.setattr(engine, "transcribe", fake)
    first = _ok(cli, "brief", video, "--lang", "auto")
    assert not first["cached"]
    assert first["stage_hits"] == {"scan": False, "asr": False}
    md = (Path(first["run_dir"]) / "brief.md").read_text(encoding="utf-8")
    assert "Look here (?)" in md and "`[00:00.3]` Spoken cue" in md
    monkeypatch.setattr(scan, "scan_video", lambda *_: pytest.fail("scan repeated"))
    second = _ok(cli, "brief", video, "--lang", "en")
    assert second["stage_hits"] == {"scan": True, "asr": False}
    assert second["run_id"] != first["run_id"]
    renamed = video.rename(video.with_name("renamed.mkv"))
    third = _ok(cli, "brief", renamed, "--lang", "en")
    assert third["cached"] and third["video"]["path"] == str(renamed)
    assert third["fingerprint"] == first["fingerprint"] and languages == ["auto", "en"]
    assert len(_ok(cli, "cache", "list")["runs"]) == 3
    _error(cli, "invalid_args", 2, "cache", "clear")
    _error(cli, "invalid_args", 2, "cache", "clear", "--all", first["run_id"])
    _error(cli, "invalid_args", 2, "cache", "clear", "--older-than", "1d", "--all")
    _error(cli, "target_not_found", 2, "cache", "clear", "..")
    cleared = _ok(cli, "cache", "clear", first["run_id"])
    assert cleared["removed"] == [first["run_id"]]
    assert not Path(first["run_dir"]).exists() and Path(second["run_dir"]).exists()
    assert len(list((config.home() / "stages" / "asr").glob("*.json"))) == 1
    assert len(list((config.home() / "stages" / "scan").glob("*.json"))) == 1
    _ok(cli, "cache", "clear", "--all")
    assert not list((config.home() / "stages").rglob("*.json"))


def test_failed_run_retries_then_reuses_the_successful_run(cli, make_video, monkeypatch):
    monkeypatch.setattr(engine, "installed", lambda model: True)
    video = make_video(audio=True)
    attempts = []

    def intermittent(*args, **kwargs):
        attempts.append(1)
        if len(attempts) == 1:
            raise RuntimeError("worker stopped")
        return engine.AsrResult([Segment(0, 500, "hello")], "en", "small", "cpu", "int8")

    monkeypatch.setattr(engine, "transcribe", intermittent)
    partial, success, hit = [_ok(cli, "brief", video) for _ in range(3)]
    assert partial["status"] == "partial" and partial["run_id"] != success["run_id"]
    assert success["status"] == "complete" and success["stage_hits"]["scan"]
    assert hit["cached"] and hit["run_id"] == success["run_id"] and len(attempts) == 2
    assert Path(partial["run_dir"]).is_dir()


def test_no_cache_and_no_speech_skip_model(cli, make_video):
    video = make_video(audio=True)
    first, second = [_ok(cli, "brief", video, "--no-speech", "--no-cache") for _ in range(2)]
    assert first["run_id"] != second["run_id"]
    assert first["status"] == "complete" and first["speech"] == "skipped (--no-speech)"
    assert not first["cached"] and not (config.home() / "stages").exists()
    assert "screen unchanged" in (Path(first["run_dir"]) / "brief.md").read_text(encoding="utf-8")


def test_silence_and_partial_failure(cli, make_video, monkeypatch):
    monkeypatch.setattr(engine, "installed", lambda model: True)
    video = make_video(audio=True)
    monkeypatch.setattr(
        engine, "transcribe", lambda *_a, **_kw: engine.AsrResult([], "", "small", "cpu", "int8")
    )
    silent = _ok(cli, "brief", video)
    assert silent["status"] == "complete" and silent["speech"] == "none detected"

    def broken(*args):
        raise RuntimeError("audio decode failed")

    monkeypatch.setattr(media, "select_audio_track", broken)
    failed = _ok(cli, "brief", video, "--no-cache")
    assert failed["status"] == "partial" and failed["speech"] == "failed (audio decode failed)"
    assert (Path(failed["run_dir"]) / "sheet-1.jpg").is_file()


def test_latest_uses_30_min_window_and_lists_at_most_five(cli, make_video, tmp_path):
    folder = tmp_path / "videos"
    video = make_video("videos/fresh.mkv")
    for i in range(6):
        path = folder / f"old{i}.mov"
        path.touch()
        os.utime(path, (0, time.time() - 4000 - i))
    code, out, err = cli("brief", "--latest", folder)
    assert code == 0 and str(video) in err and str(video) in out
    assert "--crop top-right" in out
    _error(cli, "invalid_args", 2, "brief", video, "--latest", folder)
    _error(cli, "invalid_args", 2, "brief")
    os.utime(video, (0, time.time() - 1801))
    error = _error(cli, "latest_ambiguous", 2, "brief", "--latest", folder)
    assert "30 minutes" in error["message"]
    assert "fresh.mkv" in error["message"] and error["message"].count(".mov") == 4


@pytest.mark.parametrize(
    "platform,folder", [("win32", "Videos"), ("darwin", "Movies"), ("linux", "Videos")]
)
def test_default_latest_folders(monkeypatch, tmp_path, platform, folder):
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    monkeypatch.setattr(config.sys, "platform", platform)
    recording = tmp_path / folder / "recording.MOV"
    recording.parent.mkdir()
    recording.touch()
    assert config.latest("") == recording.resolve()
    desktop = tmp_path / "Desktop"
    desktop.mkdir()
    recent = desktop / "new.avi"
    os.utime(recording, (0, time.time() - 10))
    recent.touch()
    assert config.latest("") == recent.resolve()


def test_interrupted_publish_preserves_prior_file_and_hides_unfinished_run(tmp_path, monkeypatch):
    path = tmp_path / "existing.json"
    store.atomic_json(path, {"answer": 1})
    with monkeypatch.context() as context:

        def fail(source, destination):
            raise OSError(errno.ENOSPC, "disk full")

        context.setattr(os, "replace", fail)
        with pytest.raises(OSError):
            store.atomic_json(path, {"answer": 2})
    assert store.read_json(path) == {"answer": 1}
    assert list(tmp_path.iterdir()) == [path]
    final = tmp_path / "runs" / "abcdef12"
    with pytest.raises(KeyboardInterrupt), store.publish(final) as staging:
        store.atomic_json(staging / "manifest.json", {})
        raise KeyboardInterrupt
    assert not final.exists() and not list(final.parent.iterdir())


def test_age_filter_and_unchanged_user_directories(cli, make_video):
    recent = run_brief(make_video())
    expired = run_brief(make_video("another.mkv", color="red"))
    root = config.home() / "runs"
    unrelated = root / "abcd4321"
    unrelated.mkdir()
    (unrelated / "notes.txt").write_text("keep", encoding="utf-8")
    (root / "4321abcd").touch()
    past = time.time() - 8 * 86400
    os.utime(expired.run_dir, (past, past))
    _error(cli, "invalid_args", 2, "cache", "clear", "--older-than", "seven")
    cleared = _ok(cli, "cache", "clear", "--older-than", "7d")
    assert cleared["removed"] == [expired.run_id]
    assert Path(recent.run_dir).exists() and not Path(expired.run_dir).exists()
    _ok(cli, "cache", "clear", "--all")
    assert (unrelated / "notes.txt").is_file() and (root / "4321abcd").is_file()


def test_doctor_and_cli_failures_are_json(cli, tmp_path, monkeypatch):
    _error(cli, "setup_needed", 3, "doctor")
    monkeypatch.setattr(engine, "resolve", lambda model: ("small", "cpu"))
    result = _ok(cli, "doctor")
    assert result["status"] == "READY (CPU)" and result["ffprobe"] and result["ffmpeg"]
    _error(cli, "invalid_args", 2, "brief", "--bad-option")
    _error(cli, "file_not_found", 2, "brief", "不存在✨.mkv")
    damaged = tmp_path / "broken.mp4"
    damaged.write_bytes(b"broken")
    _error(cli, "video_incomplete", 4, "brief", damaged)
    monkeypatch.setenv("MEETINGAI_FFMPEG", "missing-meetingai-test-executable")
    _error(cli, "ffmpeg_missing", 3, "brief", damaged)


@pytest.mark.parametrize(
    ("cause", "code", "status"),
    [
        (PermissionError("denied"), "permission_denied", 2),
        (OSError(errno.ENOSPC, "no space"), "disk_full", 5),
        (RuntimeError("unexpected"), "internal_error", 5),
    ],
)
def test_exception_exit_map(cli, monkeypatch, cause, code, status):
    def fail():
        raise cause

    monkeypatch.setattr(store, "list_runs", fail)
    _error(cli, code, status, "cache", "list")


def test_chapters_and_manifest_roundtrip(make_video, cli):
    # A narrow one-fps recording exercises the full hour without large test assets.
    source = make_video(
        fps=1,
        duration=3800,
        size="256x16",
        vf="drawbox=x=0:y=0:w=256:h=16:c=white:t=fill:enable='eq(t,3723)'",
    )
    result = run_brief(source)
    directory = Path(result.run_dir)
    md = (directory / "brief.md").read_text(encoding="utf-8")
    assert "## Chapters" in md and "## Run details" in md and "## Timeline" not in md
    assert [c.path for c in result.chapters] == [f"chapters/ch{i:02d}.md" for i in range(1, 8)]
    for chapter in result.chapters:
        assert chapter.path in md and chapter.sheets == ["sheet-1.jpg"]
        text = (directory / chapter.path).read_text(encoding="utf-8")
        assert "## Timeline" in text and ("**E1**" in text) == (chapter.start_ms == 3_600_000)
    assert result.scan_fps == 4 and run_brief(source).chapters == result.chapters
    views = _ok(cli, "look", result.run_id, "1:02:03.4", "1:02:02-1:02:05")
    assert len(views["paths"]) == 4
    with Image.open(views["paths"][0]) as image:
        assert image.getpixel((10, 10))[0] > 235


def test_cleanup_locking_age_size_and_explicit_models(cli, make_video, monkeypatch):
    one = run_brief(make_video("a.mkv"))
    two = run_brief(make_video("b.mkv", color="white"))
    models = config.home() / "models"
    (models / "small").mkdir(parents=True)
    (models / "small" / "model.bin").touch()
    store.atomic_json(
        models / "small" / store.MODEL_OWNER_FILE,
        {"managed_by": "meetingai", "model": "small"},
    )
    store.atomic_json(
        models / "default.json",
        {"managed_by": "meetingai", "model": "small", "device": "cpu"},
    )
    unrelated = models / "unrelated" / "keep.txt"
    unrelated.parent.mkdir(parents=True)
    unrelated.write_text("do not delete", encoding="utf-8")
    past = time.time() - 15 * 86400
    os.utime(one.run_dir, (past, past))
    with store.video_lock(one.fingerprint):
        assert store.clear_runs(automatic=True)["skipped"] == [one.run_id]
        assert _ok(cli, "cache", "clear", one.run_id)["skipped"] == [one.run_id]
        assert Path(one.run_dir).exists()
    assert store.clear_runs(automatic=True)["removed"] == [one.run_id]
    assert Path(two.run_dir).exists()
    monkeypatch.setattr(store, "MAX_BYTES", 1)
    assert store.clear_runs(automatic=True)["removed"] == [two.run_id]
    assert models.is_dir()
    assert _ok(cli, "cache", "clear", "--include-models")["models_cleared"]
    assert not (models / "small").exists()
    assert not (models / "default.json").exists()
    assert unrelated.is_file()


def test_concurrent_wait_and_reclaim_stale_owner(tmp_path):
    key = "b" * 64
    script = (
        "from meetingai.store import video_lock\n"
        f"with video_lock('{key}'):\n"
        "    print('acquired')\n"
    )
    with store.video_lock(key):
        owner = next((config.home() / "locks").glob("*.json"))
        assert store.read_json(owner)["pid"] == os.getpid()
        child = subprocess.Popen(
            [sys.executable, "-c", script], stdout=subprocess.PIPE, stderr=subprocess.PIPE
        )
        try:
            assert child.stderr.readline().decode().strip() == (
                "Another process is already working on this video. Waiting..."
            )
        except BaseException:
            child.kill()
            child.wait()
            raise
    stdout, err = child.communicate(timeout=10)
    assert stdout.strip() == b"acquired" and not err
    store.atomic_json(owner, {"pid": 0, "timestamp": 0})
    with store.video_lock(key, wait=False) as locked:
        assert locked and store.read_json(owner)["pid"] == os.getpid()
    assert not owner.exists()


def test_fingerprint_sampling_and_cache_priority(tmp_path, monkeypatch):
    alias = tmp_path / "alias"
    monkeypatch.setenv("MEETINGAI_CACHE_DIR", str(alias))
    assert config.home() != alias
    monkeypatch.delenv("MEETINGAI_HOME")
    assert config.home() == alias
    monkeypatch.delenv("MEETINGAI_CACHE_DIR")
    monkeypatch.setattr(config.platformdirs, "user_cache_dir", lambda name: str(tmp_path / name))
    assert config.home() == tmp_path / "meetingai"
    video = tmp_path / "sparse.mkv"
    with video.open("wb") as stream:
        stream.truncate(32 * store.MIB)
    before = store.fingerprint(video)
    with video.open("r+b") as stream:
        stream.seek(31 * store.MIB * 8 // 15)
        stream.write(b"x")
    after = store.fingerprint(video)
    assert before != after and store.fingerprint(video.rename(tmp_path / "moved.mkv")) == after


def test_brief_hdr_notice_and_flash_highlight_cap(tmp_path):
    from meetingai.brief import MAX_HIGHLIGHT_FLASHES, write_brief
    from meetingai.models import BriefManifest, Event, Frame, Rect, VideoMeta

    flashes = [
        Event(f"E{i}", "flash", i * 1000, i * 1000 + 300, Rect(50.0, 0.0, 20.0, 15.0))
        for i in range(1, MAX_HIGHLIGHT_FLASHES + 4)
    ]
    run = BriefManifest(
        run_id="deadbeef",
        run_dir=str(tmp_path),
        fingerprint="a" * 64,
        video=VideoMeta("hdr.mp4", 100, 1, 20_000, 1920, 1080, 30.0, hdr=True),
        status="complete",
        speech="none (video has no audio)",
        scan_fps=8,
        min_flash_ms=250,
        states=[],
        events=flashes,
        frames=[Frame("F01", 0, "scene", "frames/F01.jpg")],
        unchanged=[],
        segments=[],
        sheets=["sheet-1.jpg"],
        timings_ms={"total": 100},
    )
    write_brief(tmp_path, run)
    md = (tmp_path / "brief.md").read_text(encoding="utf-8")
    assert "HDR color space detected" in md
    assert "3 additional transient flashes recorded" in md


def test_no_machine_specific_paths_in_distribution():
    root = Path(__file__).resolve().parents[1]
    files = [
        root / "pyproject.toml",
        *(root / "src").rglob("*.py"),
        *(root / "tests").rglob("*.py"),
    ]
    for path in files:
        text = path.read_text(encoding="utf-8")
        assert not re.search(r"(?i)[a-z]:[/\\](?:users|desktop|windows[/\\]fonts)\b", text), path
        assert not re.search(r"(?i)(?:/home|/users)/[^/\s]+/", text), path
