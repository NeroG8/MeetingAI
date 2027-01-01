"""Exercise automatic replay with synthetic recordings and the isolated test home."""

from pathlib import Path

import pytest
from PIL import Image

from meetingai.models import Segment
from meetingai.pipeline import run_brief


class _LateNarration:
    def transcribe(self, pcm, *, lang):
        return [Segment(5500, 7500, "刚才角色落地的时候有点怪")], "zh"


@pytest.fixture
def landing(make_video):
    # A stationary block descends from 1.5 s and stays on the ground from 3 s.
    filters = ["drawbox=265:15:110:90:white:fill:enable='lt(n,36)'"]
    for i in range(13):
        start = 36 + 3 * i
        gate = f"between(n,{start},{start + 2})" if i < 12 else "gte(n,72)"
        filters.append(f"drawbox=265:{33 + 18 * i}:110:90:white:fill:enable='{gate}'")
    return make_video(duration=8, fps=24, audio=True, vf=",".join(filters))


def _replays(run):
    return [item for item in run.evidence if isinstance(item.get("replay"), dict)]


def test_late_narration_replays_the_landing(landing):
    run = run_brief(landing, engine=_LateNarration())
    assert run.segments[0].start_ms == 5500
    matches = [
        item
        for item in _replays(run)
        if item["kind"] == "motion"
        and item["replay"]["cue_ms"] == 5500
        and abs(item["anchor_ms"] - 3000) <= 300
    ]
    assert matches, run.evidence
    strip = matches[0]
    times = strip["times_ms"]
    assert 2 <= len(times) <= 6 and times == sorted(set(times))
    assert times[0] < 3000 <= times[-1]
    root = Path(run.run_dir)
    text = (root / "brief.md").read_text(encoding="utf-8")
    assert "## Automatic replay" in text and strip["path"] in text
    with Image.open(root / strip["path"]) as image:
        image.verify()


def test_silent_scroll_with_a_half_second_freeze(make_video):
    # Hold source frame 81 for twelve extra frames, then resume the same pan.
    video = make_video(
        duration=8,
        fps=24,
        vf=(
            "drawgrid=width=96:height=64:thickness=22:color=white,scroll=horizontal=0.008,"
            "setpts='PTS+if(gte(N,82),0.5/TB,0)',fps=24,trim=duration=8"
        ),
    )
    run = run_brief(video)
    assert not run.segments
    assert any(
        item["replay"]["cue_ms"] is None and 3100 <= item["anchor_ms"] <= 4200
        for item in _replays(run)
    ), run.evidence


def test_replay_mode_cache_and_privacy(landing):
    voice = _LateNarration()
    first = run_brief(landing, engine=voice)
    again = run_brief(landing, engine=voice)
    assert again.cached and again.run_id == first.run_id
    assert _replays(first) and _replays(again) == _replays(first)

    lite = run_brief(landing, mode="lite", engine=voice)
    assert lite.run_id != first.run_id and not _replays(lite)
    assert lite.stage_hits["scan"] and lite.stage_hits["asr"]

    private = run_brief(landing, sensitive=True, engine=voice)
    assert private.sensitive and not private.cached and not private.stage_keys
    assert not (Path(private.run_dir) / "frames").exists()
