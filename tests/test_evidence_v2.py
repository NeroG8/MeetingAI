"""Check evidence policy independently of the detector and the ASR model."""

import numpy as np
import pytest
from PIL import Image

from meetingai import evidence, media
from meetingai.models import BriefManifest, Event, Frame, Rect, Segment, VideoMeta


def _run(mode="standard", *, text="", at=2100):
    return BriefManifest(
        run_id="00000000",
        run_dir=".",
        fingerprint="",
        video=VideoMeta("fixture.mkv", 1, 1, 12000, 1920, 1080, 30),
        status="complete",
        speech="zh",
        scan_fps=8,
        min_flash_ms=250,
        states=[],
        events=[],
        frames=[Frame("F01", 2000, "scene", "frame.jpg")],
        unchanged=[],
        segments=[Segment(at, at + 500, text)] if text else [],
        sheets=[],
        timings_ms={},
        mode=mode,
    )


def _flash(t=1000, n=1):
    return Event(f"E{n}", "flash", t, t + 400, Rect(80, 10, 15, 15))


@pytest.mark.parametrize("mode,limit", [("lite", 0), ("standard", 2), ("deep", 4), ("inspect", 6)])
def test_budget_is_per_strip_and_order_is_chronological(mode, limit):
    run = _run(mode, text="刚才的报错", at=11400)
    run.events = [_flash(200 + 1500 * i, i + 1) for i in range(8)]
    planned = evidence.plan(run)
    assert len(planned) == limit
    starts = [p["anchor_ms"] for p in planned]
    assert starts == sorted(starts)
    if limit:
        # A retrospective cue should promote the last popup over earlier unmentioned ones.
        assert planned[-1]["event_id"] == "E8"


def test_visible_unmentioned_flash_does_not_duplicate_in_standard():
    run = _run()
    run.events = [_flash(1950)]
    assert evidence.plan(run) == []
    run.segments = [Segment(3100, 3550, "刚才报错")]
    (strip,) = evidence.plan(run)
    assert strip["kind"] == "flash" and 1950 in strip["times_ms"]


def test_explicit_region_beats_cursor_and_cursor_crop_stays_in_bounds():
    run = _run(text="右下角的参数改成5")
    run.pointers = [{"start_ms": 1800, "end_ms": 2600, "x": 1, "y": 1}]
    (region,) = evidence.plan(run)
    x, y, right, bottom = region["box"]
    assert x > 0 and y > 0 and (right, bottom) == (1920, 1080)
    run.segments = [Segment(2100, 2600, "这个参数改成5")]
    (pointer,) = evidence.plan(run)
    x, y, right, bottom = pointer["box"]
    assert (x, y) == (0, 0) and 0 < right < 1920 and 0 < bottom < 1080


@pytest.mark.parametrize("at", [10, 11995])
def test_boundary_motion_times_are_ordered_unique_and_clamped(at):
    run = _run("deep", text="动作穿模", at=at)
    (strip,) = evidence.plan(run)
    times = strip["times_ms"]
    assert strip["kind"] == "motion" and at in times
    assert times == sorted(set(times)) and 0 <= times[0] < times[-1] < 12000


def test_skip_request_after_visual_timeline():
    run = _run("inspect", text="右上角的参数", at=15000)
    assert evidence.plan(run) == []


@pytest.mark.parametrize("text", ["The dragon is blue.", "Keep the expression.", "Show emotions."])
def test_auto_avoids_english_substring_triggers(text):
    run = _run(text=text)
    run.mode = evidence.resolve_mode("auto", run, run.segments)
    assert run.mode == "lite" and evidence.plan(run) == []


def test_static_spoken_detail_must_remain_visible_in_auto():
    run = _run(text="右上角的生命值从10改成15")
    run.mode = evidence.resolve_mode("auto", run, run.segments)
    (strip,) = evidence.plan(run)
    assert strip["box"][2] == 1920
    assert strip["box"][0] > 0 and strip["box"][1] == 0 and strip["box"][3] < 1080


def test_render_flash_contains_before_onset_after_pixels(make_video, tmp_path):
    path = make_video(
        "flash.mkv",
        duration=3,
        size="640x360",
        fps=30,
        vf="drawbox=x=530:y=42:w=68:h=44:color=white:t=fill:enable='between(n,30,41)'",
    )
    run = _run()
    run.video = media.probe(path)
    run.events = [_flash()]
    (item,) = evidence.render(tmp_path, run)
    times = item["times_ms"]
    assert len(times) == 3 and times[0] < 1000 == times[1] < 1400 <= times[2]
    left, top, right, bottom = item["box"]
    assert 0 <= left <= 530 and 598 <= right <= 640
    assert 0 <= top <= 42 and 86 <= bottom <= 360
    with Image.open(tmp_path / item["path"]) as image:
        pixels = np.asarray(image.convert("L"))[32:, :]
        assert pixels.shape[1] % 3 == 0
        before, onset, after = np.split(pixels, 3, axis=1)
        assert before.max() < 40 and after.max() < 40 and (onset > 220).sum() > 500


def test_render_collapses_unchanged_frames_and_skips_empty_plan(make_video, tmp_path):
    run = _run("deep", text="右上角的动画", at=1000)
    run.video = media.probe(make_video("still.mkv", duration=3, size="480x270"))
    (item,) = evidence.render(tmp_path, run)
    assert len(item["times_ms"]) == 1
    run.mode = "lite"
    assert evidence.render(tmp_path / "not-created", run) == []
    assert not (tmp_path / "not-created").exists()
