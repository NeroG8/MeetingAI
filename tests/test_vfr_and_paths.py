"""Exercise real presentation timestamps and filesystem/pipe encodings offline."""

import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from meetingai import config, media
from meetingai.errors import MeetingAIError
from meetingai.models import Segment


class ToneDetector:
    def transcribe(self, pcm, *, lang, prompt):
        assert pcm.dtype == np.float32 and pcm.ndim == 1
        voiced = np.flatnonzero(np.abs(pcm) > 0.02)
        return [Segment(int(voiced[0]) // 16, int(voiced[-1]) // 16, "tone")], "en"


def test_vfr_offset_audio_tracks_and_frame_pts(tmp_path):
    from meetingai.pipeline import run_brief

    path = tmp_path / "offset.mkv"
    # Video and track zero start at 2s, track one starts at 3.2s. The frame
    # rate drops from 30 to 10 at 0.5s, before the simultaneous tone and box.
    vf = (
        "drawbox=x=200:y=0:w=120:h=90:color=white:t=fill:enable='between(t,1.2,1.58)',"
        "select='lt(t,0.5)+eq(mod(n,3),0)'"
    )
    cmd = [
        media.find_tool("ffmpeg"),
        "-nostdin",
        "-v",
        "error",
        "-f",
        "lavfi",
        "-i",
        "color=black:s=320x180:r=30:d=4",
        "-f",
        "lavfi",
        "-i",
        "anullsrc=r=16000:cl=mono:d=4",
        "-itsoffset",
        "1.200",
        "-f",
        "lavfi",
        "-i",
        "sine=duration=1:sample_rate=16000",
        "-map",
        "0:v:0",
        "-map",
        "1:a:0",
        "-map",
        "2:a:0",
        "-vf",
        vf,
        "-fps_mode",
        "vfr",
        "-c:v",
        "ffv1",
        "-c:a",
        "pcm_s16le",
        "-output_ts_offset",
        "2",
        str(path),
    ]
    subprocess.run(cmd, check=True)
    run = run_brief(path, engine=ToneDetector())
    video = run.video
    assert video.vfr and video.start_ms == 2000
    assert run.asr["audio_track"] == 1
    track = video.audio_tracks[1]
    assert track.start_ms == 1200 and track.end_ms == 2200
    flash = next(e for e in run.events if e.kind == "flash")
    assert abs(run.segments[0].start_ms - 1200) <= 10
    assert abs(flash.start_ms - run.segments[0].start_ms) <= 150
    frames = media.extract_frames(video, [1199, 1200, 1540, 1600, video.duration_ms - 1])
    assert [im.getpixel((280, 20))[0] > 128 for im in frames] == [False, True, True, False, False]
    pcm, index = media.decode_audio(video, "0")
    assert index == 0 and not pcm.any()
    assert not list(tmp_path.rglob("*.wav"))


def test_unicode_brief_and_piped_look(cli, make_video, tmp_path):
    source = make_video("共享 测试 📁/演示 🎙.mkv")
    code, out, err = cli("brief", source, "--out", tmp_path / "资料 ✨", "--json")
    assert code == 0, err
    run = Path(json.loads(out)["run_dir"])
    md = (run / "brief.md").read_text(encoding="utf-8")
    assert md.startswith("# Meeting Brief: " + source.name)
    assert json.loads((run / "manifest.json").read_text(encoding="utf-8"))["video"]["path"] == str(
        source
    )
    # The CLI must explicitly enable UTF-8 even on an ASCII pipe.
    result = subprocess.run(
        [sys.executable, "-m", "meetingai", "look", str(run), "F01", "--crop", "full"],
        env={**os.environ, "PYTHONIOENCODING": "ascii"},
        capture_output=True,
        check=True,
    )
    assert "资料 ✨" in result.stdout.decode("utf-8")
    assert b"\r" not in result.stderr
    with Image.open(next((run / "looks").glob("*.jpg"))) as im:
        assert im.size == (640, 360)


@pytest.mark.parametrize("space", ["\u202f", "\u00a0"])
def test_normalize_unicode_space_only_for_missing_name(space, tmp_path):
    actual = tmp_path / f"Screen Recording 10.00.00{space}AM.mov"
    actual.touch()
    alias = tmp_path / "Screen Recording 10.00.00 AM.mov"
    assert config.resolve_video(alias) == actual.resolve()
    alias.touch()
    assert config.resolve_video(alias) == alias.resolve()


def test_growth_detected_before_probe(make_video, monkeypatch):
    path = make_video("recording.mkv", duration=1)
    path.touch()

    def append(seconds):
        assert seconds == 0.3
        with path.open("ab") as stream:
            stream.write(b"more")

    monkeypatch.setattr(media.time, "sleep", append)
    with pytest.raises(MeetingAIError) as info:
        media.probe(path)
    assert info.value.code == "video_incomplete" and info.value.exit_code == 4
    assert info.value.message == 'Cannot read "recording.mkv": the file is incomplete.'
    assert info.value.fix == (
        "If you are still recording, stop and run this again.\n"
        "If recording has already stopped, the file is damaged. Try exporting it again."
    )


def test_decoder_failure_resumes_in_software(make_video, monkeypatch):
    video = media.probe(make_video(duration=1))
    # Simulate a successful hardware probe followed by a driver failure after
    # the first frame. Verify the real CPU decoder does not repeat that frame.
    raw = media._raw
    attempts = []

    def decode(meta, args, pixel_format, size):
        attempts.append("-hwaccel" in args)
        if attempts[-1]:
            yield bytes([255]) * size
            raise MeetingAIError("video_unreadable", "driver failed")
        yield from raw(meta, args, pixel_format, size)

    monkeypatch.setattr(media, "_hardware", lambda _: ["-hwaccel", "cuda"])
    monkeypatch.setattr(media, "_raw", decode)
    gray = list(media.gray_frames(video, 8))
    assert attempts == [True, False] and len(gray) == 8
    assert gray[0].min() == 255 and gray[1].max() < 30


def test_native_seek_across_one_hour(make_video):
    # A very small one-fps stream keeps this cheap, even beyond an hour.
    source = make_video(
        fps=1,
        duration=3800,
        size="32x18",
        vf="drawbox=x=0:y=0:w=32:h=18:color=white:t=fill:enable='eq(t,3723)'",
    )
    video = media.probe(source)
    frames = media.extract_frames(video, [3722999, 3723000, 3723400, 3723999, 3724000])
    assert [im.getpixel((1, 1))[0] > 128 for im in frames] == [False, True, True, True, False]


def test_display_rotation_and_hdr_hints(tmp_path, monkeypatch):
    video = tmp_path / "portrait.mov"
    video.touch()
    os.utime(video, (1000000, 1000000))
    stream = {
        "index": 0,
        "codec_type": "video",
        "width": 1920,
        "height": 1080,
        "duration": "3.250",
        "color_transfer": "smpte2084",
        "side_data_list": [{"rotation": -90}],
    }

    def probe_output(cmd, **kwargs):
        response = json.dumps({"streams": [stream]})
        return subprocess.CompletedProcess(cmd, 0, stdout=response.encode())

    monkeypatch.setattr(media.subprocess, "run", probe_output)
    meta = media.probe(video)
    assert (meta.width, meta.height, meta.rotation) == (1080, 1920, 270)
    assert meta.duration_ms == 3250 and meta.hdr
