"""Distinguish a stationary overlay from objects crossing a moving viewport."""

import numpy as np
import pytest
from PIL import Image, ImageFilter

from meetingai import media, scan
from meetingai.models import VideoMeta


def _pan(step, count, textured=False):
    width = 480 + count * abs(step)
    strip = np.full((266, width), 55, np.uint8)
    if textured:
        rng = np.random.default_rng(11)
        for y in range(68, 244, 48):
            for x in range(0, width, 48):
                w, h = rng.integers(20, 44), rng.integers(16, 38)
                strip[y : y + h, x : x + w] = rng.choice([100, 122, 150, 179])
        strip = np.asarray(Image.fromarray(strip).filter(ImageFilter.GaussianBlur(1)))
    else:
        for x in range(0, width, 160):
            strip[116:146, x : x + 30] = 150
    for i in range(count):
        left = (i if step > 0 else i - count) * step
        yield strip[:, left : left + 480].copy()


def _scan(monkeypatch, samples, count, fps=8):
    video = VideoMeta("synthetic", 0, 0, count * 1000 // fps, 1920, 1080, 60)
    monkeypatch.setattr(scan, "scan_rate", lambda _: fps)
    monkeypatch.setattr(media, "gray_frames", lambda *_: samples)
    result = scan.scan_video(video)
    assert any(e.kind == "motion" for e in result.events)
    return [e for e in result.events if e.kind == "flash"]


@pytest.mark.parametrize(
    "step,textured", [(11, False), (13, False), (-15, False), (9, True), (-17, True)]
)
def test_scrolling_landscape_does_not_create_flashes(monkeypatch, step, textured):
    assert not _scan(monkeypatch, _pan(step, 160, textured), 160)


@pytest.mark.parametrize("fps,step,visible", [(4, 30, 1), (8, 13, 2), (8, 13, 4), (15, 11, 5)])
def test_short_overlay_survives_scrolling(monkeypatch, fps, step, visible):
    def samples():
        for i, frame in enumerate(_pan(step, 160)):
            if 103 <= i < 103 + visible:
                frame[17:45, 352:460] = 240
            yield frame

    (event,) = _scan(monkeypatch, samples(), 160, fps)
    assert event.id == "E1" and event.bbox.label == "@top-right"
    assert event.start_ms == (103_000 + fps - 1) // fps
    assert event.end_ms == ((103 + visible) * 1000 + fps - 1) // fps


def test_separate_notifications_in_same_interval(monkeypatch):
    def samples():
        for i, frame in enumerate(_pan(15, 64)):
            if 9 <= i < 13:
                frame[30:60, 10:120] = 225
                frame[30:60, 370:480] = 15
            yield frame

    flashes = _scan(monkeypatch, samples(), 64)
    assert {e.bbox.label for e in flashes} == {"@top-left", "@top-right"}
    assert len(flashes) == 2


def test_adjacent_fragments_with_identical_times_form_one_overlay(monkeypatch):
    def samples():
        for i, frame in enumerate(_pan(13, 64)):
            if 24 <= i < 27:
                frame[30:60, 300:345] = 130
                frame[30:60, 355:415] = 220
            yield frame

    (event,) = _scan(monkeypatch, samples(), 64)
    assert (event.start_ms, event.end_ms) == (3000, 3375)
    assert event.bbox.x == pytest.approx(300 / 480 * 100)
    assert event.bbox.w == pytest.approx(115 / 480 * 100)


def test_partial_restore_does_not_hide_the_flash(monkeypatch):
    def samples():
        for i, frame in enumerate(_pan(13, 160)):
            if 103 <= i < 107:
                frame[17:45, 352:460] = 240
            elif i >= 107:
                # The right half changes to a third color instead of returning.
                frame[17:45, 406:460] = 150
            yield frame

    (event,) = _scan(monkeypatch, samples(), 160)
    assert event.bbox.label == "@top-right"
    assert (event.start_ms, event.end_ms) == (12875, 13375)


def test_adjacent_moving_fragment_does_not_veto_popup(monkeypatch):
    def samples():
        for i, frame in enumerate(_pan(13, 64)):
            if 1 <= i < 3:
                # A passing object immediately below overlaps these same samples.
                frame[85:105, 100:200] = 240
            yield frame

    (event,) = _scan(monkeypatch, samples(), 64)
    assert (event.start_ms, event.end_ms) == (125, 375)
    assert event.bbox.x == pytest.approx(100 / 480 * 100)
    assert event.bbox.w == pytest.approx(100 / 480 * 100)
    assert event.bbox.y + event.bbox.h < 116 / 266 * 100


@pytest.mark.parametrize("shade", [56, 82])
def test_dark_panel_blending_into_one_side_of_background(monkeypatch, shade):
    def samples():
        for i, frame in enumerate(_pan(13, 64)):
            frame[:80, :160] = 135
            frame[25:55, 30:80] = shade + 7
            if 15 <= i < 18:
                frame[25:55, 30:125] = shade
            yield frame

    (event,) = _scan(monkeypatch, samples(), 64)
    assert event.bbox.label == "@top-left"
    assert (event.start_ms, event.end_ms) == (1875, 2250)
