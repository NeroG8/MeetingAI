"""Small, offline recordings and isolated homes for all CLI and library tests."""

import os
import subprocess

import pytest


@pytest.fixture(autouse=True)
def isolated_home(tmp_path, monkeypatch):
    monkeypatch.chdir(tmp_path)
    monkeypatch.setenv("MEETINGAI_HOME", str(tmp_path / "home"))
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    monkeypatch.delenv("MEETINGAI_ASR_FACTORY", raising=False)
    monkeypatch.setattr("meetingai.media._hardware", lambda video: [])


@pytest.fixture
def make_video(tmp_path):
    def create(
        name="demo.mkv", *, duration=4, size="640x360", fps=30, vf="", audio=False, color="black"
    ):
        from meetingai.media import find_tool

        video = tmp_path / name
        video.parent.mkdir(parents=True, exist_ok=True)
        source = f"color=c={color}:s={size}:r={fps}:d={duration}"
        command = [
            find_tool("ffmpeg"),
            "-v",
            "error",
            "-nostdin",
            "-y",
            "-f",
            "lavfi",
            "-i",
            source,
        ]
        if audio:
            command += ["-f", "lavfi", "-i", f"sine=frequency=440:duration={duration}"]
        if vf:
            command += ["-vf", vf]
        command += ["-c:v", "libx264", "-preset", "ultrafast", "-pix_fmt", "yuv420p"]
        subprocess.run([*command, str(video)], check=True)
        mtime = video.stat().st_mtime - 60
        os.utime(video, (mtime, mtime))
        return video

    return create


@pytest.fixture
def cli(capsys):
    def invoke(*args):
        from meetingai.cli import main

        capsys.readouterr()
        result = main(list(map(str, args)))
        captured = capsys.readouterr()
        return result, captured.out, captured.err

    return invoke
