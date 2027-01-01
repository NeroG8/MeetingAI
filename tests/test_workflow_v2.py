"""V2 entry points and compatibility checks on isolated local inputs."""

import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from meetingai import brief, config, look, media, ocr
from meetingai.models import AudioTrackInfo, Event, Rect, Segment, VideoMeta
from meetingai.pipeline import run_brief


def test_obs_auto_explicit_override_and_ambiguity(cli, make_video, tmp_path, monkeypatch):
    video = make_video("obs/one.mp4", duration=2)
    profile = tmp_path / "studio/basic/profiles/gaming"
    profile.mkdir(parents=True)
    (tmp_path / "studio/user.ini").write_text("[Basic]\nProfileDir=gaming\n")
    (profile / "basic.ini").write_text(
        f"[Output]\nMode=Advanced\n[AdvOut]\nRecFilePath={video.parent}\n", encoding="utf8"
    )
    monkeypatch.setenv("MEETINGAI_OBS_CONFIG", str(tmp_path / "studio"))
    assert config.latest("") == video.resolve()
    alt = make_video("other/two.mp4", duration=2)
    assert cli("config", "set", "recordings-dir", alt.parent)[0] == 0
    assert config.latest("") == alt.resolve()
    assert config.latest(str(video.parent)) == video.resolve()
    other = alt.with_name("almost.mp4")
    other.touch()
    os.utime(other, (alt.stat().st_mtime, alt.stat().st_mtime))
    status, raw, _ = cli("brief", "--latest", "--json")
    assert status == 2 and json.loads(raw)["error"]["code"] == "latest_ambiguous"
    assert cli("config", "set", "recordings-dir", "auto")[0] == 0
    status, raw, _ = cli("brief", "--latest", "--json", "--max-frames", "1")
    assert status == 0 and len(json.loads(raw)["frames"]) == 1


def test_legacy_profiles_cannot_influence_speech_or_cache(tmp_path, monkeypatch, make_video):
    calls = []

    class Fake:
        def transcribe(self, pcm, **options):
            calls.append(options)
            return [Segment(0, 700, "Recorded")], "en"

    video = make_video(audio=True, duration=1)
    engine = Fake()
    clean = run_brief(video, engine=engine)
    (config.home() / "settings.json").write_text(
        json.dumps({"projects": {str(tmp_path.resolve()): "demo"}})
    )
    sub = tmp_path / "sub"
    sub.mkdir()
    monkeypatch.chdir(sub)
    legacy = {
        tmp_path / ".meetingai/terms.txt",
        sub / ".video-hotwords.txt",
        config.home() / "terms/common.txt",
        config.home() / "terms/demo.txt",
    }
    for path in legacy:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("UnrelatedProject")
    original_open = Path.open

    def guard(path, *args, **kwargs):
        if path.absolute() in legacy:
            pytest.fail(f"Opened obsolete profile {path.name}")
        return original_open(path, *args, **kwargs)

    monkeypatch.setattr(Path, "open", guard)
    cached = run_brief(video, engine=engine)
    assert cached.cached and cached.run_id == clean.run_id
    fresh = run_brief(video, engine=engine, no_cache=True)
    assert fresh.segments == clean.segments == [Segment(0, 700, "Recorded")]
    assert calls == [{"lang": "auto"}, {"lang": "auto"}]
    assert "prompt" not in fresh.asr
    md = (Path(fresh.run_dir) / "brief.md").read_text(encoding="utf-8")
    assert "UnrelatedProject" not in md and "Terms:" not in md


def test_vad_beats_loudness_and_prefers_configured_track(monkeypatch, cli):
    meta = VideoMeta(
        "", 10, 0, 3000, 500, 500, 30, False, 0, False, [AudioTrackInfo(0), AudioTrackInfo(1)]
    )
    monkeypatch.setattr(
        media, "_track_sample", lambda v, t: np.full(3000, 15000 if not t.index else 400, np.int16)
    )
    monkeypatch.setattr(media, "_voice_scores", lambda samples: [0, 12000])
    assert media.select_audio_track(meta) == 1
    assert cli("config", "set", "audio-track", "0")[0] == 0
    assert media.select_audio_track(meta, config.preferred_track(meta)) == 0
    assert cli("config", "set", "audio-track", "9")[0] == 0
    assert config.preferred_track(meta) == "auto"


def test_cross_chapter_preserves_spoken_clarification(make_video):
    run = run_brief(make_video(duration=2))
    run.segments = [Segment(599100, 601800, "Actually change ten to fifteen")]
    assert "fifteen" in str(brief._timeline(run, [], 0, 600000))
    assert "fifteen" in str(brief._timeline(run, [], 600000, 1200000))


def test_precise_cue_and_nonempty_tail_look(make_video):
    run = run_brief(make_video(duration=2))
    run.video.duration_ms = run.video.video_duration_ms = 9060
    run.segments = [Segment(6200, 7300, "look here")]
    run.events = [Event("", "change", 9000, 9060, Rect(5, 5, 20, 20))]
    content = " ".join(brief._highlights(run, []))
    assert "00:06.200" in content and "F01" not in content
    assert "00:09.000-00:09.060" in content
    assert look._view("00:09.000-00:09.060", "auto", run.video, {}).end == 9060


def test_keep_all_preserves_still_frames_with_limit_and_ocr(cli, make_video, monkeypatch):
    run = run_brief(make_video(duration=2))
    monkeypatch.setattr(ocr, "recognize", lambda paths: ["HEALTH 15"] * len(paths))
    status, out, _ = cli(
        "look",
        run.run_id,
        "0-1",
        "--fps",
        "8",
        "--max-frames",
        "4",
        "--keep-all",
        "--ocr",
        "--json",
    )
    assert status == 0
    result = json.loads(out)
    assert len(result["paths"]) == 4 and result["ocr"] == ["HEALTH 15"] * 4
    assert result["timestamps_ms"] == [0, 250, 500, 875]
    assert all(Path(p).is_file() for p in result["paths"])


def test_subtle_look_change():
    a = Image.new("RGB", (1920, 1080))
    b = a.copy()
    b.paste((255, 255, 255), (1680, 70, 1744, 102))
    assert look._distinct(look._distinct(None, a), b) is not None


@pytest.mark.parametrize("mode", ["lite", "standard", "deep", "inspect"])
def test_cli_receipt_and_private_clear(cli, make_video, mode):
    source = make_video(duration=2)
    code, msg, _ = cli("brief", source, "--mode", mode, "--sensitive", "--json")
    assert code == 0
    run = json.loads(msg)
    assert run["mode"] == mode and run["sensitive"]
    assert not (Path(run["run_dir"]) / "frames").exists()
    assert cli("cache", "clear", run["run_id"])[0] == 0
    assert not Path(run["run_dir"]).exists()
