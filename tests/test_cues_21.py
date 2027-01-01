"""Offline regressions for multi-action narration and busy game footage."""

import numpy as np
import pytest

from meetingai import brief, evidence, keyframes, pipeline, scan
from meetingai.models import (
    BriefManifest,
    Event,
    Frame,
    Rect,
    ScreenState,
    Segment,
    VideoMeta,
    Word,
)


def make_run(*segments, mode="standard"):
    return BriefManifest(
        run_id="0123abcd",
        run_dir=".",
        fingerprint="",
        status="complete",
        speech="zh",
        video=VideoMeta("clip.mkv", 0, 0, 20000, 1920, 1080, 30),
        scan_fps=8,
        min_flash_ms=250,
        states=[ScreenState(0, 20000, "motion")],
        events=[],
        frames=[Frame("F01", 2000, "motion", "frames/F01.jpg")],
        unchanged=[],
        segments=list(segments),
        sheets=["sheet-1.jpg"],
        timings_ms={},
        mode=mode,
    )


@pytest.mark.parametrize(
    "first,second",
    [
        ("点击左上角，", "点击右下角"),
        ("点击左上角", "然后点击右下角"),
        ("点击左上角", "点击右下角"),
        ("左上角点击，", "右下角点击"),
        ("Click the top left ", "then click the bottom right"),
        ("Top left is 15. ", "Check bottom right"),
        ("Top left is 15.25. ", "Check bottom right"),
    ],
)
def test_crops_follow_each_instruction_in_one_segment(first, second):
    segment = Segment(
        900, 5000, first + second, [Word(1000, 2000, first), Word(4300, 4900, second)]
    )
    run = make_run(segment)
    a, b = evidence.plan(run)
    assert [a["anchor_ms"], b["anchor_ms"]] == [1000, 4300]
    assert a["box"][:2] == (0, 0) and a["box"][2] < 1920
    assert b["box"][2:] == (1920, 1080) and b["box"][0] > 0
    assert [s for _, _, s in evidence.cues(run)] == [segment, segment]


@pytest.mark.parametrize(
    "text", ["鼠标灵敏度过高", "视角转动不顺滑", "camera lag", "从左上角拖动到右下角"]
)
def test_motion_not_replaced_by_unrelated_flash_or_cursor(text):
    run = make_run(Segment(6700, 7600, text))
    run.events = [
        Event(f"E{i + 1}", "flash", t, t + 300, Rect(1, 1, 5, 5))
        for i, t in enumerate(range(100, 18500, 400))
    ]
    run.pointers = [{"start_ms": 6500, "end_ms": 6900, "x": 90, "y": 80}]
    assert evidence.resolve_mode("auto", run, run.segments) == "deep"
    assert evidence.cues(run)[0][:2] == (6700, 6700)
    strips = evidence.plan(run)
    motion = next(s for s in strips if s["kind"] == "motion")
    assert motion["box"] == (0, 0, 1920, 1080)
    assert len(motion["times_ms"]) == 6 and 6700 in motion["times_ms"]
    assert len(strips) <= 2


def test_camera_cues_leave_space_for_late_ui_feedback():
    run = make_run(
        Segment(1000, 1800, "转动视角"),
        Segment(3000, 3600, "镜头抖动"),
        Segment(15800, 16500, "点击右上角"),
    )
    strips = evidence.plan(run)
    assert [s["anchor_ms"] for s in strips] == [1000, 15800]
    assert [s["kind"] for s in strips] == ["motion", "transition"]


@pytest.mark.parametrize("delay", [None, 0, 250])
@pytest.mark.parametrize("action,kind", [("抖动很明显", "motion"), ("右下角报错", "transition")])
def test_short_lead_in_preserves_the_following_action(delay, action, kind):
    intro = "你看这里，"
    words = []
    if delay is not None:
        words = [Word(6700, 6700 + delay, intro), Word(6700 + delay, 7600, action)]
    run = make_run(Segment(6700, 7600, intro + action, words))
    run.frames[0].t_ms = 6700
    (item,) = evidence.plan(run)
    assert item["kind"] == kind and item["anchor_ms"] == 6700 + (delay or 0)
    if kind == "motion":
        assert len(item["times_ms"]) == 6
    else:
        assert item["box"][0] > 0 and item["box"][1] > 0


def test_fast_two_clicks_keep_both_positions():
    words = [Word(1000, 1250, "点击左上角，"), Word(1250, 1600, "点击右下角")]
    run = make_run(Segment(1000, 1600, "".join(w.text for w in words), words))
    left, right = evidence.plan(run)
    assert left["box"][:2] == (0, 0) and right["box"][2:] == (1920, 1080)
    assert (left["anchor_ms"], right["anchor_ms"]) == (1000, 1250)


@pytest.mark.parametrize(
    "first,second",
    [
        ("右下角，", "数值改成十五"),
        ("数值改成十五，", "在右下角"),
        ("Bottom right, ", "check the value"),
        ("Check the value, ", "in the bottom right"),
    ],
)
def test_direction_only_clause_keeps_its_action(first, second):
    words = [Word(6700, 7200, first), Word(7200, 8000, second)]
    run = make_run(Segment(6700, 8000, first + second, words))
    run.frames[0].t_ms = 6700
    (item,) = evidence.plan(run)
    assert item["kind"] == "detail"
    assert item["box"][0] > 0 and item["box"][1] > 0


def test_thousands_separator_is_one_spoken_value():
    words = [Word(1200, 1500, "右上角 1,"), Word(1900, 2200, "000.25")]
    run = make_run(Segment(1200, 2200, "右上角 1,000.25", words))
    assert len(evidence.cues(run)) == 1
    (item,) = evidence.plan(run)
    assert item["box"][0] > 0 and item["box"][1] == 0


def test_highlights_include_last_timed_correction():
    run = make_run(
        *(Segment(t, t + 500, "看这里") for t in range(1000, 16000, 1000)),
        Segment(17100, 18000, "改成十五"),
    )
    highlights = brief._highlights(run, [])
    assert any("改成十五" in line for line in highlights)
    assert sum("Spoken cue:" in line for line in highlights) == brief.MAX_HIGHLIGHT_CUES


def test_speech_beats_uncued_flashes_with_one_frame():
    run = make_run(Segment(12500, 13100, "看这里"))
    events = [
        Event(f"E{i + 1}", "flash", t, t + 375, Rect(10, 25, 15, 4))
        for i, t in enumerate(range(500, 10000, 500))
    ]
    result = scan.ScanResult(run.states, events, 8, 250, np.zeros((160, 14, 24), np.uint8))
    frames, _ = keyframes.select_frames(result, 20000, run.segments, max_frames=1)
    assert [f.t_ms for f in frames] == [12500]


def test_compact_timeline_keeps_every_handle_and_the_last_correction():
    run = make_run(Segment(19000, 19500, "改成十五"))
    flashes = [
        Event(f"E{i + 1}", "flash", i * 500, i * 500 + 250, Rect(70, 0, 12, 10)) for i in range(32)
    ]
    text = "\n".join(brief._timeline(run, flashes, 0, 20000))
    assert all(text.count(f"**{e.id}**") == 1 for e in flashes)
    assert text.count("meetingai look") == 1
    assert "00:15.500 **E32** 250ms @top-right" in text and "改成十五" in text


@pytest.mark.parametrize("previous", ["3", "4", "5"])
def test_new_scan_invalidates_visual_cache_without_retranscribing(
    make_video, monkeypatch, previous
):
    class Voice:
        calls = 0

        def transcribe(self, pcm, *, lang):
            self.calls += 1
            return [Segment(10, 200, "说明")], "zh"

    voice = Voice()
    path = make_video(duration=1, audio=True)
    with monkeypatch.context() as m:
        m.setattr(pipeline, "SCAN_VERSION", previous)
        old = pipeline.run_brief(path, engine=voice)
    new = pipeline.run_brief(path, engine=voice)
    assert new.run_id != old.run_id
    assert voice.calls == 1 and new.stage_hits == {"scan": False, "asr": True}
    assert pipeline.run_brief(path, engine=voice).cached
