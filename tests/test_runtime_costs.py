"""Bound the work of routine commands without relying on machine-specific timings."""

import json
import subprocess
import sys
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from meetingai import brief, keyframes, media, pipeline, store
from meetingai.models import AudioTrackInfo, Segment


def test_config_command_does_not_import_media_stack():
    src = Path(__file__).resolve().parents[1] / "src"
    code = """
import sys
sys.path.insert(0, sys.argv[1])
from meetingai.cli import main
assert main(["config", "show"]) == 0
assert not {"numpy", "PIL", "meetingai.asr.engine", "meetingai.media"} & sys.modules.keys()
"""
    subprocess.run([sys.executable, "-I", "-B", "-c", code, str(src)], check=True)


def test_brief_builds_only_requested_output(cli, monkeypatch):
    builds = []
    run = SimpleNamespace(to_dict=lambda: builds.append("json") or {"run_id": "abc"})
    monkeypatch.setattr(pipeline, "run_brief", lambda *args, **kwargs: run)
    monkeypatch.setattr(brief, "receipt", lambda result: builds.append("text") or "OK")
    assert cli("brief", "demo.mp4")[:2] == (0, "OK\n")
    for args in [("--json", "brief", "demo.mp4"), ("brief", "demo.mp4", "--json")]:
        assert json.loads(cli(*args)[1]) == {"ok": True, "run_id": "abc"}
    assert builds == ["text", "json", "json"]


def test_cue_alignment_once_per_run(make_video, monkeypatch):
    class Voice:
        def transcribe(self, pcm, *, lang):
            return [Segment(100, 500, "看这里"), Segment(600, 950, "参数")], "zh"

    calls = []
    original = keyframes.contextual_cues

    def counted(*args, **kwargs):
        calls.append(1)
        return original(*args, **kwargs)

    monkeypatch.setattr(keyframes, "contextual_cues", counted)
    run = pipeline.run_brief(make_video(audio=True, duration=2), engine=Voice())
    assert len(calls) == 1
    text = (Path(run.run_dir) / "brief.md").read_text(encoding="utf-8")
    assert text.count("Spoken cue:") == 2


def test_cache_size_counts_nested_files_but_not_links(tmp_path):
    root = tmp_path / "run"
    inner = root / "frames"
    inner.mkdir(parents=True)
    (inner / "frame").write_bytes(b"abcd")
    (root / "metadata").write_bytes(b"efg")
    assert store._size(root) == 7
    assert store._size(root / "gone") == 0
    try:
        (root / "linked").symlink_to(inner, target_is_directory=True)
        (root / "link").symlink_to(inner / "frame")
    except OSError:
        return  # Windows may not grant symlink privileges.
    assert store._size(root) == 7


def test_packet_scan_handles_reordering_missing_pts_and_side_data(monkeypatch):
    rows = [
        "packet|5|3.550000|0.125000|side_data|test",
        "packet|5|1.100000|0.125000",
        "packet|2|4.050000|N/A",
        "packet|3|N/A|N/A",
        "packet|3|N/A|N/A",
        "packet|99|9.000000|1.000000",
        "side_data|metadata",
    ]
    proc = SimpleNamespace(stdout=iter(rows), wait=lambda: 0)
    monkeypatch.setattr(media.subprocess, "Popen", lambda *args, **kwargs: nullcontext(proc))
    ends = media._probe_stream_ends(Path("sample"), {2: 25, 3: 20, 5: 0}, 1000)
    assert ends == {2: 3090, 3: 100, 5: 2675}


def test_one_packet_pass_for_all_untimed_streams(make_video, monkeypatch):
    source = make_video(audio=True, duration=3, fps=25)
    # Track tags may include codec padding. Compare against the old packet
    # calculation on this exact recording, independently of the container tags.
    raw = subprocess.check_output(
        [
            media.find_tool("ffprobe"),
            "-v",
            "error",
            "-show_entries",
            "packet=stream_index,pts_time,duration_time",
            "-of",
            "json",
            str(source),
        ]
    )
    packets = json.loads(raw)["packets"]
    calls = []
    original = media._probe_stream_ends

    def counted(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(media, "_probe_stream_ends", counted)
    monkeypatch.setattr(media, "_end_ms", lambda *_: 0)
    inferred = media.probe(source)
    assert len(calls) == 1
    for index, actual in enumerate([inferred.video_duration_ms, inferred.audio_tracks[0].end_ms]):
        expected = max(
            media._ms(p["pts_time"])
            - inferred.start_ms
            + (media._ms(p.get("duration_time")) or (40 if index == 0 else 0))
            for p in packets
            if p["stream_index"] == index and media._ms(p.get("pts_time"), -1) >= 0
        )
        assert actual == expected


@pytest.mark.parametrize("scores,expected", [([30, 30], 0), ([15, 30], 1)])
def test_multitrack_sampling_keeps_score_order(monkeypatch, scores, expected):
    video = SimpleNamespace(audio_tracks=[AudioTrackInfo(0), AudioTrackInfo(1)])

    def score(samples):
        assert [int(s[0]) for s in samples] == [1, 2]
        return scores

    monkeypatch.setattr(media, "_track_sample", lambda v, t: np.array([t.index + 1]))
    monkeypatch.setattr(media, "_voice_scores", score)
    assert media.select_audio_track(video) == expected
