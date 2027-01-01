"""Regression fixtures for timeline alignment, moving backgrounds and pointer stops."""

import json

import numpy as np
import pytest

from meetingai import keyframes, media, scan
from meetingai.models import Event, Rect, ScreenState, Segment, VideoMeta, Word


def _samples(monkeypatch, images, duration=10_000):
    video = VideoMeta("synthetic", 0, 0, duration, 1920, 1080, 30)
    monkeypatch.setattr(media, "gray_frames", lambda _v, _fps: iter(images))
    return scan.scan_video(video)


def test_independent_overlay_in_game_with_scrolling_left_panel(make_video):
    # Half-second popup on the right while the viewport on the left animates.
    vf = (
        "drawbox=24:32:360:280:white:fill:enable='gte(mod(t+0.05,0.25),0.125)',"
        "drawbox=492:40:100:48:yellow:fill:enable='gte(t,4.2)*lt(t,4.7)'"
    )
    video = media.probe(make_video(duration=10, vf=vf))
    result = scan.scan_video(video)
    assert any(e.kind == "motion" for e in result.events)
    (flash,) = [e for e in result.events if e.kind == "flash"]
    assert flash.id == "E1" and flash.bbox.label == "@top-right"
    assert flash.bbox.x < 85 < flash.bbox.x + flash.bbox.w
    assert abs(flash.start_ms - 4200) <= 125 and abs(flash.end_ms - 4700) <= 125
    frames, _ = keyframes.select_frames(
        result, video.visual_duration_ms, [Segment(4250, 5000, "这里有报错")], max_frames=1
    )
    assert len(frames) == 1 and frames[0].kind == "flash"
    assert 4200 <= frames[0].t_ms < 4700
    assert frames[0].bbox == flash.bbox


def test_local_and_global_flashes_ordered_without_duplicates(monkeypatch):
    def draw(i):
        image = np.zeros((266, 480), np.uint8)
        if i < 40:
            image[:, :320] = 70 if i % 2 else 130
        if 8 <= i < 12 or 45 <= i < 50:
            image[20:46, 368:448] = 220
        return image

    result = _samples(monkeypatch, (draw(i) for i in range(80)))
    flashes = [e for e in result.events if e.kind == "flash"]
    assert [(e.id, e.start_ms, e.end_ms) for e in flashes] == [
        ("E1", 1000, 1500),
        ("E2", 5625, 6250),
    ]


def test_compact_moving_pointer_then_dwell_is_not_a_click_or_flash(monkeypatch):
    def draw(i):
        image = np.full((266, 480), 16, np.uint8)
        if 8 <= i < 24:
            x = 100 + 22 * min(6, i - 8)
            image[100:108, x : x + 7] = 246
        return image

    result = _samples(monkeypatch, (draw(i) for i in range(80)))
    assert not result.events
    (stop,) = result.pointers
    assert stop["kind"] == "possible_pointer"
    assert (stop["start_ms"], stop["end_ms"]) == (1750, 3000)
    assert stop["x"] == pytest.approx(49.06, abs=0.1)
    assert stop["y"] == pytest.approx(39.10, abs=0.1)
    assert stop["trail"][0]["x"] < stop["trail"][-1]["x"]
    assert stop["trail"][-1]["t_ms"] == stop["start_ms"]
    frames, _ = keyframes.select_frames(result, 10_000, [])
    assert any(1750 <= f.t_ms < 3000 for f in frames)
    data = json.loads(json.dumps(result.to_dict()))
    assert scan.ScanResult.from_dict(data).pointers == result.pointers
    data.pop("pointers")
    assert scan.ScanResult.from_dict(data).pointers == []


@pytest.mark.parametrize("effect", ["unrelated", "no_dwell", "blinking", "empty"])
def test_do_not_report_unsubstantiated_stops(monkeypatch, effect):
    def draw(i):
        image = np.zeros((266, 480), np.uint8)
        if effect == "no_dwell" and i < 16:
            image[100:110, 15 * i : 15 * i + 10] = 255
        elif effect == "blinking" and (i // 5) % 2:
            image[80:86, 200:210] = 255
        elif effect == "unrelated":
            if i > 8:
                image[100:110, 120:132] = 230
            if i > 9:
                image[100:110, 195:207] = 230
        return image

    result = _samples(monkeypatch, (draw(i) for i in range(80)))
    assert not result.pointers


def test_multiple_word_cues_and_past_future_reference_positions():
    segment = Segment(
        3000,
        8200,
        "刚才那个，next click，数值42",
        [
            Word(3110, 3160, "刚"),
            Word(3160, 3660, "才那个，"),
            Word(5010, 5200, "next"),
            Word(5220, 5500, " click，"),
            Word(7000, 7200, "数"),
            Word(7200, 7300, "值"),
            Word(7810, 8100, "42"),
        ],
    )
    events = [
        Event("E1", "flash", 1800, 2300, Rect(74, 10, 10, 10)),
        Event("E2", "flash", 5600, 6000, Rect(20, 70, 10, 10)),
    ]
    assert [(t, target) for t, target, _ in keyframes.cue_targets([segment], events)] == [
        (3110, 2050),
        (5010, 5800),
        (7000, 7000),
        (7810, 7810),
    ]
    no_words = Segment(3000, 4000, "看这里，然后点击数值")
    assert keyframes.cue_targets([no_words], []) == [(3000, 3000, no_words)]
    assert keyframes.cue_targets([Segment(200, 300, "刚才")], [])[0][1] == 0


def test_late_deictic_keeps_small_ignored_value_at_true_time(monkeypatch):
    normal = np.zeros((266, 480), np.uint8)
    changed = normal.copy()
    # Smaller than the cursor suppression floor, yet important when mentioned.
    changed[20:28, 380:396] = 240
    result = _samples(
        monkeypatch,
        (changed if 103 * 8 <= i < 104 * 8 else normal for i in range(120 * 8)),
        120_000,
    )
    speech = [Segment(103_000, 104_000, "看这里")]
    for mode in ("auto", "lite", "standard", "deep", "inspect"):
        frames, unchanged = keyframes.select_frames(result, 120_000, speech, mode=mode)
        assert any(f.t_ms == 103_000 for f in frames)
        assert not any(s.start_ms <= 103_000 < s.end_ms for s in unchanged)


def test_mode_budgets_and_overrides_remain_chronological_and_cover_full_motion():
    duration = 60_000
    result = scan.ScanResult(
        [ScreenState(0, duration, "motion")],
        [],
        8,
        250,
        np.random.default_rng(15).integers(0, 255, (480, 14, 24), np.uint8),
    )
    for mode, expected in (("lite", 5), ("standard", 9), ("deep", 18), ("inspect", 27)):
        for maximum in (0, 1, 3, 12):
            frames, unchanged = keyframes.select_frames(
                result, duration, [], mode=mode, max_frames=maximum
            )
            times = [f.t_ms for f in frames]
            assert times == sorted(set(times))
            assert len(times) == (maximum or expected)
            assert not unchanged
            if len(times) >= 3:
                assert any(t < 30_000 for t in times) and any(t > 30_000 for t in times)


def test_deep_mode_preserves_cued_tail_but_standard_keeps_tail_guard():
    result = scan.ScanResult([ScreenState(0, 10_000)], [], 8, 250, np.zeros((80, 14, 24), np.uint8))
    cue = Segment(9250, 9700, "click")
    for mode in ("standard", "deep"):
        frames, _ = keyframes.select_frames(result, 10_000, [], mode=mode)
        assert all(f.t_ms < 8500 for f in frames)
        frames, _ = keyframes.select_frames(result, 10_000, [cue], mode=mode)
        assert any(f.t_ms == 9250 for f in frames) == (mode == "deep")
