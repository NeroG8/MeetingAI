"""The time indexes must preserve the evidence planner's original window rules."""

from types import SimpleNamespace

import pytest

from meetingai import evidence
from meetingai.models import Event, Frame, Rect, Segment, VideoMeta


def _run(events, frames=(), mode="inspect"):
    return SimpleNamespace(
        video=VideoMeta("synthetic", 0, 0, 10000, 1920, 1080, 30),
        events=events,
        frames=[Frame(str(i), t, "scene", "") for i, t in enumerate(frames)],
        mode=mode,
        segments=[],
        pointers=[],
    )


def _flash(name, start, end):
    return Event(name, "flash", start, end, Rect(70, 5, 12, 10))


def _cue(target, text="报错", speech=5000):
    return speech, target, Segment(speech, speech + 200, text), text


@pytest.mark.parametrize("t,include", [(3199, False), (3200, True), (5900, True), (5901, False)])
def test_visible_flash_uses_inclusive_nearby_visual_targets(t, include):
    run = _run([_flash("E1", 4000, 4400)], frames=[8500, 4000], mode="standard")
    # The visual targets are out of order even though speech is chronological.
    spoken = [_cue(8500, "这里", 4200), _cue(t, "这里")]
    assert any(s["event_id"] == "E1" for s in evidence.plan(run, spoken=spoken)) == include


def test_visibility_and_alert_priority_exclude_flash_end():
    later = _flash("E2", 4400, 4800)
    earlier = _flash("E1", 4000, 4400)
    run = _run([later, earlier], frames=[9000, 4400], mode="standard")
    # Only E2 is already visible. With speech, the alert inside the window wins.
    assert [s["event_id"] for s in evidence.plan(run)] == ["E1"]
    for t, winner in [(4399, "E1"), (4400, "E2")]:
        assert [s["event_id"] for s in evidence.plan(run, spoken=[_cue(t)])] == [winner]


@pytest.mark.parametrize(
    "t,covered", [(1499, False), (1500, True), (5000, True), (6550, True), (6551, False)]
)
def test_alert_suppression_handles_nested_unsorted_intervals(t, covered):
    run = _run([_flash("E2", 3500, 3700), _flash("E1", 2000, 6000)])
    plan = evidence.plan(run, spoken=[_cue(t)])
    assert any(s["kind"] == "transition" for s in plan) == (not covered)


@pytest.mark.parametrize("offset", [900, -900])
def test_local_change_ties_use_first_eligible_input_even_at_window_edges(offset):
    first = Rect(80, 80, 10, 10)
    other = Rect(0, 0, 10, 10)
    run = _run(
        [
            Event("", "change", 5000, 5100, Rect(0, 0, 100, 50)),
            Event("", "scene", 5000 + offset, 6000, first),
            Event("", "change", 5000 - offset, 6000, other),
            Event("", "change", 5000 + offset, 6000, other),
        ]
    )
    (strip,) = evidence.plan(run, spoken=[_cue(5000, "点击")])
    assert strip["box"] == evidence._box(run.video, first)
    (strip,) = evidence.plan(run, spoken=[_cue(7000, "点击")])
    assert strip["source"] == "full view"


@pytest.mark.parametrize("gap", [500, 501, 2000, 2001])
def test_nearest_frame_on_either_side_of_pointer(gap):
    run = _run([], frames=[5000 + gap, 9500, 2200])
    run.pointers = [{"start_ms": 5000, "end_ms": 5300, "x": 40, "y": 50}]
    strips = evidence.plan(run, spoken=[_cue(5000, "这里")])
    expected = ["transition"] if gap > 2000 else ["pointer"] if gap > 500 else []
    assert [s["kind"] for s in strips] == expected


def test_empty_precomputed_cues_are_reused_for_planning_and_rendering(monkeypatch, tmp_path):
    run = _run([])
    run.segments = [Segment(5000, 5300, "点击")]
    monkeypatch.setattr(evidence, "_contextual_cues", lambda _: pytest.fail("reparsed cues"))
    assert evidence.plan(run, spoken=[]) == []
    assert evidence.render(tmp_path, run, spoken=[]) == []
