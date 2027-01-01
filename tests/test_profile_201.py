"""Recording-only audio preferences must never follow unrelated files."""

import json
import subprocess

import pytest

from meetingai import config, media
from meetingai.models import AudioTrackInfo, Segment, VideoMeta
from meetingai.pipeline import run_brief


@pytest.fixture
def folder(monkeypatch, tmp_path):
    monkeypatch.delenv("MEETINGAI_RECORDINGS_DIR", raising=False)
    recordings = tmp_path / "OBS clips"
    recordings.mkdir()
    config.set_option("recordings-dir", str(recordings))
    return recordings


def _meta(path, tracks=2):
    return VideoMeta(
        str(path),
        1,
        0,
        1000,
        320,
        240,
        30,
        audio_tracks=[AudioTrackInfo(i) for i in range(tracks)],
    )


def test_recording_profile_cli_and_reset(cli, folder):
    _, raw, _ = cli("config", "set", "recordings-audio-track", "01", "--json")
    assert json.loads(raw)["recordings_audio_track"] == "1"
    _, raw, _ = cli("config", "show", "--json")
    assert json.loads(raw)["audio_track"] == "auto"
    assert config.preferred_track(_meta(folder / "one.mp4")) == "1"
    assert config.preferred_track(_meta(folder / "old.mp4", 1)) == "auto"
    assert config.preferred_track(_meta(folder / "silent.mp4", 0)) == "auto"
    _, raw, _ = cli("config", "set", "recordings-audio-track", "auto", "--json")
    assert "recordings_audio_track" not in json.loads(raw)
    assert config.preferred_track(_meta(folder / "one.mp4")) == "auto"


@pytest.mark.parametrize("track", ["no", "-1", "1.0"])
def test_bad_mic_preference_leaves_settings_untouched(cli, folder, track):
    before = config.settings()
    code, raw, _ = cli("config", "set", "recordings-audio-track", track, "--json")
    assert code == 2 and json.loads(raw)["error"]["code"] == "invalid_args"
    assert config.settings() == before


def test_relative_paths_and_folder_priority(folder, monkeypatch, tmp_path):
    config.set_option("audio-track", "0")
    config.set_option("recordings-audio-track", "1")
    inside = _meta(folder / "2026" / "game.mp4")
    outside = _meta(folder / ".." / "OBS clips copy" / "other.mp4")
    assert config.preferred_track(inside) == "1"
    assert config.preferred_track(outside) == "0"
    assert config.preferred_track(_meta(folder / "old.mp4", 1)) == "0"
    override = tmp_path / "other"
    override.mkdir()
    monkeypatch.setenv("MEETINGAI_RECORDINGS_DIR", str(override))
    assert config.preferred_track(inside) == "0"
    assert config.preferred_track(_meta(override / "latest.mkv")) == "1"


def test_auto_discovery_does_not_apply_saved_mic(folder, monkeypatch):
    config.set_option("recordings-audio-track", "1")
    config.set_option("recordings-dir", "auto")
    monkeypatch.setattr(config, "_obs_directory", lambda: folder)
    assert config.preferred_track(_meta(folder / "video.mp4")) == "auto"


def test_online_download_in_recording_tree_skips_mic(folder):
    config.set_option("recordings-audio-track", "1")
    cache = folder / "online"
    cache.mkdir()
    (cache / ".media-study-source").touch()
    assert config.preferred_track(_meta(cache / "video.mp4")) == "auto"


def test_manual_track_wins_and_invalidates_transcript(folder, make_video):
    source = make_video(audio=True, duration=1)
    clip = folder / "session.mkv"
    subprocess.run(
        [
            media.find_tool("ffmpeg"),
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(source),
            "-map",
            "0:v:0",
            "-map",
            "0:a:0",
            "-map",
            "0:a:0",
            "-c",
            "copy",
            str(clip),
        ],
        check=True,
    )
    config.set_option("recordings-audio-track", "1")

    class Voice:
        def transcribe(self, pcm, *, lang):
            return [Segment(50, 750, "speech")], "en"

    auto = run_brief(clip, engine=Voice())
    manual = run_brief(clip, audio_track="0", engine=Voice())
    assert auto.asr["audio_track"] == 1 and manual.asr["audio_track"] == 0
    assert manual.stage_hits == {"scan": True, "asr": False}
    assert run_brief(clip, engine=Voice()).run_id == auto.run_id
