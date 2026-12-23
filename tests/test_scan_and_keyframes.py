import json

import numpy as np
import pytest
from PIL import Image, JpegImagePlugin

from meetingai import media
from meetingai.keyframes import frame_budget, select_frames, speech_cues
from meetingai.models import ScreenState, Segment, Word
from meetingai.scan import ScanResult, scan_rate, scan_video
from meetingai.sheets import render_sheets


def _box(x, y, w, h, start, end, color="white"):
    return f"drawbox=x={x}:y={y}:w={w}:h={h}:c={color}:t=fill:enable='between(t,{start},{end})'"


def test_bucket_coverage_with_dense_opening(make_video):
    # Luma-contrasting cuts every half second, then two long held screens.
    filters = [
        _box(0, 0, 640, 360, i / 2, (i + 1) / 2, ("white", "blue", "yellow")[i % 3])
        for i in range(20)
    ]
    filters.append(_box(0, 0, 640, 360, 16, 20, "gray"))
    video = media.probe(make_video(duration=20, vf=",".join(filters)))
    scan = scan_video(video)
    frames, unchanged = select_frames(scan, video.duration_ms, [])
    assert scan.scan_fps == 8
    assert any(e.kind == "scene" for e in scan.events)
    assert 5 <= len(frames) <= 9
    assert [f.t_ms for f in frames] == sorted({f.t_ms for f in frames})
    for start in range(0, 20_000, 4000):
        assert any(start <= f.t_ms < start + 4000 for f in frames) or any(
            span.start_ms <= start and span.end_ms >= start + 4000 for span in unchanged
        )


@pytest.mark.parametrize("duration,fps", [(4, 15), (7, 8)])
def test_brief_popup_timing_and_location(make_video, duration, fps):
    video = media.probe(make_video(duration=duration, vf=_box(480, 20, 120, 80, 1.2, 1.55)))
    scan = scan_video(video)
    assert scan.scan_fps == fps
    (flash,) = [e for e in scan.events if e.kind == "flash"]
    assert flash.id == "E1" and flash.bbox.label == "@top-right"
    assert abs(flash.start_ms - 1200) <= 150 and abs(flash.end_ms - 1550) <= 150
    box = flash.bbox
    assert box.x < 540 / 640 * 100 < box.x + box.w
    assert box.y < 60 / 360 * 100 < box.y + box.h
    restored = ScanResult.from_dict(json.loads(json.dumps(scan.to_dict())))
    assert (restored.states, restored.events) == (scan.states, scan.events)
    assert np.array_equal(restored.grids, scan.grids)
    assert restored.grids.shape[1:] == (14, 24)


@pytest.mark.parametrize("side", [8, 20])
def test_moving_cursor_not_a_popup(make_video, side):
    # Move the pointer through grid boundaries and finally back to blank.
    filters = [
        _box(50 + i * 26, 88, side, side, 1 + i / 8, 1 + (i + 1) / 8 - 0.001) for i in range(12)
    ]
    video = media.probe(make_video(duration=6, fps=24, vf=",".join(filters)))
    scan = scan_video(video)
    assert not scan.events
    assert len(select_frames(scan, video.duration_ms, [])[0]) == 1


def test_tail_change_is_visible_to_look_but_not_selected(make_video, tmp_path):
    video = media.probe(make_video(duration=10, vf=_box(20, 30, 300, 200, 9, 10)))
    scan = scan_video(video)
    assert any(e.kind == "change" and e.start_ms >= 8750 for e in scan.events)
    frames, _ = select_frames(scan, video.duration_ms, [Segment(9500, 9900, "look here")])
    assert frames and all(0 <= f.t_ms < video.duration_ms - 1500 for f in frames)
    render_sheets(tmp_path, video, frames, scan.events)
    for frame in frames:
        with Image.open(tmp_path / frame.path) as image:
            assert max(image.getpixel((80, 80))) < 12


def test_static_micro_recording(make_video, tmp_path):
    video = media.probe(make_video(duration=2, size="360x640"))
    scan = scan_video(video)
    frames, spans = select_frames(scan, video.duration_ms, [])
    assert scan.scan_fps == 15 and len(frames) == 1
    assert spans and spans[-1].end_ms == video.duration_ms and spans[-1].frame_id == "F01"
    assert render_sheets(tmp_path, video, frames, scan.events) == ["sheet-1.jpg"]
    with Image.open(tmp_path / "sheet-1.jpg") as sheet:
        assert 1290 <= sheet.width <= 1300
        assert JpegImagePlugin.get_sampling(sheet) == 0
    with Image.open(tmp_path / frames[0].path) as native:
        assert native.size == (360, 640)


def test_sustained_motion_has_representatives(make_video):
    filters = [_box(i * 13, 40, 96, 130, i / 8, (i + 1) / 8 - 0.001) for i in range(38)]
    video = media.probe(make_video(duration=6, fps=24, vf=",".join(filters)))
    scan = scan_video(video)
    assert any(e.kind == "motion" for e in scan.events)
    frames, _ = select_frames(scan, video.duration_ms, [])
    assert len([f for f in frames if f.kind == "motion"]) >= 3


def test_speech_cues_use_word_boundaries():
    phrases = [
        Segment(
            0,
            3200,
            "现在你看这个",
            [
                Word(0, 450, "现在"),
                Word(521, 740, "你"),
                Word(810, 920, "看"),
                Word(930, 2300, "这个"),
            ],
        ),
        Segment(
            4000,
            5300,
            "An error here",
            [Word(4100, 4400, "An"), Word(4447, 4600, " error"), Word(4900, 5150, " here")],
        ),
        Segment(5500, 6000, "Let's continue."),
        Segment(6100, 6900, "出现error了", [Word(6100, 6340, "出现"), Word(6340, 6700, "error")]),
        Segment(
            7000, 7900, "Overlook, look", [Word(7000, 7400, "Overlook,"), Word(7444, 7900, " look")]
        ),
    ]
    assert speech_cues(phrases) == [
        (521, phrases[0].text),
        (4447, phrases[1].text),
        (6340, phrases[3].text),
        (7444, phrases[4].text),
    ]


def test_round_two_uses_visual_novelty_and_precise_cues():
    grids = np.zeros((80, 14, 24), np.uint8)
    states = [
        ScreenState(0, 1500),
        ScreenState(1500, 1750, "change"),
        ScreenState(1750, 10_000),
    ]
    scan = ScanResult(states, [], 8, 250, grids)

    def picks(segments):
        frames, _ = select_frames(scan, 10_000, segments)
        return [f.t_ms for f in frames if f.kind == "change"]

    # Too brief to win a bucket, too similar to the others to earn a slot.
    assert not picks([])
    phrase = Segment(500, 1800, "Now look", [Word(500, 820, "Now"), Word(1604, 1700, " look")])
    assert picks([phrase]) == [1625]
    grids[12:14] = 120
    assert picks([]) == [1625]


def test_budget_and_sampling_cutoffs():
    assert [scan_rate(t) for t in (4999, 5000, 900_000, 900_001)] == [15, 8, 8, 4]
    durations = [5000, 120_000, 300_000, 900_000, 1_800_000, 1_800_001]
    assert list(map(frame_budget, durations)) == [6, 9, 18, 27, 36, 54]
