"""Bounded seeking, evidence timing and conservative fallbacks for automatic replay."""

from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image

from meetingai import brief, evidence, keyframes, media, pipeline, replay, scan
from meetingai.errors import MeetingAIError
from meetingai.models import Event, Frame, Rect, ScreenState, Segment, VideoMeta, Word


def _scan():
    return scan.ScanResult(
        [ScreenState(0, 12000)], [], 8, 250, np.zeros((96, 14, 24), dtype=np.uint8)
    )


def _video():
    return VideoMeta("synthetic", 0, 0, 14000, 1920, 1080, 60, video_duration_ms=12000)


@pytest.mark.parametrize(
    "text",
    [
        "下一步我们看落地",
        "接下来跳起来",
        "I'm about to jump",
        "don't rewind",
        "不用回看一下刚才的卡顿",
        "这里没有卡顿",
        "no stuttering",
        "Change the landing page",
        "落地页的颜色",
        "镜头灵敏度设成三",
        "刚才右上角闪了一个报错",
        "打开菜单",
    ],
)
def test_no_seek_for_future_or_unrelated_feedback(text):
    # There is deliberately no media file to open.
    assert evidence.prepare_replays(_video(), _scan(), [Segment(6200, 6800, text)], "deep") == []


@pytest.mark.parametrize(
    "text",
    [
        "这个需求下季度落地",
        "Revenue jumped 20%",
        "把跳跃高度改成三",
        "之前的价格不对",
        "这次需求下季度落地",
        "这里之前的价格不对",
        "之前的价格怎么回事",
    ],
)
def test_business_or_setting_changes_do_not_upgrade_to_deep(text):
    segments = [Segment(5500, 6700, text)]
    mode = evidence.resolve_mode("auto", _scan(), segments)
    assert mode in {"lite", "standard"}
    assert evidence.prepare_replays(_video(), _scan(), segments, "deep") == []


def test_unreliable_speech_and_audio_tail_do_not_seek():
    segments = [
        Segment(5000, 6000, "刚才卡顿", low_confidence=True),
        Segment(12500, 13500, "Rewind"),
    ]
    assert not evidence.prepare_replays(_video(), _scan(), segments, "deep")


@pytest.mark.parametrize("mode,limit", [("lite", 0), ("standard", 1), ("deep", 2), ("inspect", 3)])
def test_even_unproductive_probes_are_bounded(mode, limit, monkeypatch):
    seen = []

    def seek(video, times, *, preview_box):
        assert 0 <= times[0] < times[-1] < video.visual_duration_ms
        assert len(times) <= 80
        seen.append(preview_box)
        for i in range(len(times)):
            # Just a hard cut, no sequence of motion.
            yield Image.new("L", (96, 54), 255 if i > 20 else 0)

    monkeypatch.setattr(media, "extract_frames", seek)
    segments = [Segment(t, t + 250, "刚才卡了一下") for t in range(1000, 11600, 500)]
    assert not evidence.prepare_replays(_video(), _scan(), segments, mode)
    assert len(seen) == limit


def test_word_time_region_and_peak_over_a_moving_background(monkeypatch):
    words = [Word(1200, 1800, "昨天调过设置。"), Word(6200, 6500, "刚才右下角落地不对")]

    def seek(video, times, *, preview_box):
        x, y, right, bottom = preview_box
        assert x > 0 and y > 0 and (right, bottom) == (1920, 1080)
        for i, t in enumerate(times):
            image = Image.new("L", (96, 54))
            if i % 2:
                image.paste(255, (0, 0, 96, 6 if 3100 <= t <= 3700 else 1))
            yield image

    monkeypatch.setattr(media, "extract_frames", seek)
    segments = [Segment(1200, 6600, "".join(w.text for w in words), words)]
    (item,) = evidence.prepare_replays(_video(), _scan(), segments, "deep")
    assert item.request.cue_ms == 6200
    assert 3500 <= item.anchor_ms <= 3900
    assert item.reason == "stronger movement"
    assert segments[0].start_ms == 1200


@pytest.mark.parametrize("at", [380, 11000, 11990])
def test_continuous_movement_preserves_uncertainty_and_past_bounds(monkeypatch, at):
    def seek(video, times, *, preview_box):
        for i in range(len(times)):
            yield Image.new("L", (96, 54), i % 2 * 255)

    monkeypatch.setattr(media, "extract_frames", seek)
    segments = [Segment(at, at + 200, "What just happened?")]
    (item,) = evidence.prepare_replays(_video(), _scan(), segments, "standard")
    assert item.reason == "motion timing uncertain"
    assert 0 <= min(item.times_ms) < item.anchor_ms <= max(item.times_ms) <= at
    assert len(item.times_ms) <= 6


def test_silent_scan_chunk_boundary_and_short_clip():
    result = _scan()
    assert replay._silent_pause(result) is None
    result.grids = np.zeros((530, 14, 24), np.uint8)
    result.grids[::2] = 120
    result.grids[510:515] = 120
    assert 63500 < replay._silent_pause(result) < 64500


def test_failed_optional_preview_does_not_mask_source_changes(monkeypatch):
    segments = [Segment(5500, 5700, "rewind")]

    def fail(*args, **kwargs):
        raise MeetingAIError(code, "unavailable")

    monkeypatch.setattr(media, "extract_frames", fail)
    code = "video_unreadable"
    assert not evidence.prepare_replays(_video(), _scan(), segments, "standard")
    code = "video_changed"
    with pytest.raises(MeetingAIError, match="unavailable"):
        evidence.prepare_replays(_video(), _scan(), segments, "standard")


def test_render_version_refresh_keeps_scan_and_speech(make_video, monkeypatch):
    class Voice:
        def transcribe(self, pcm, *, lang):
            return [Segment(200, 800, "正常")], "zh"

    video = make_video(duration=1, audio=True)
    with monkeypatch.context() as m:
        m.setattr(pipeline, "RENDER_VERSION", "older")
        old = pipeline.run_brief(video, engine=Voice())
    new = pipeline.run_brief(video, engine=Voice())
    assert old.run_id != new.run_id and new.stage_hits == {"scan": True, "asr": True}


def test_replay_in_protected_tail_gets_overview_slot():
    frames, _ = keyframes.select_frames(
        _scan(), 12000, [], mode="standard", max_frames=1, replay_times=(11750,)
    )
    assert [f.t_ms for f in frames] == [11750]


def _movement(monkeypatch, *intervals):
    def seek(video, times, *, preview_box):
        shade = 0
        for t in times:
            if any(a <= t < b for a, b in intervals):
                shade = 255 - shade
            yield Image.new("L", (96, 54), shade)

    monkeypatch.setattr(media, "extract_frames", seek)


@pytest.mark.parametrize(
    "text,expected",
    [
        ("刚才卡了一下", 2500),
        ("it froze earlier", 2500),
        ("刚才落地后马上卡了一下", 2500),
        ("刚才落地不对", 4900),
    ],
)
def test_distinguish_a_pause_from_a_later_stop(monkeypatch, text, expected):
    _movement(monkeypatch, (1600, 2500), (3000, 4900))
    (review,) = evidence.prepare_replays(_video(), _scan(), [Segment(5500, 6100, text)], "deep")
    assert abs(review.anchor_ms - expected) < 90


@pytest.mark.parametrize("text", ["这次跳跃有点怪", "这里有点卡顿"])
def test_present_motion_beats_a_stale_stop(monkeypatch, text):
    _movement(monkeypatch, (1600, 2200), (3800, 8500))
    segments = [Segment(5500, 6000, text)]
    (review,) = evidence.prepare_replays(_video(), _scan(), segments, "deep")
    assert min(review.times_ms) < 5500 < max(review.times_ms)


def test_retrospective_motion_near_the_history_boundary(monkeypatch):
    _movement(monkeypatch, (1600, 3000))
    segments = [Segment(6800, 7100, "刚才落地不对")]
    (review,) = evidence.prepare_replays(_video(), _scan(), segments, "deep")
    assert abs(review.anchor_ms - 3000) < 90
    assert min(review.times_ms) < 3000 < max(review.times_ms)
    older = [Segment(7200, 7600, "刚才落地不对")]
    assert not evidence.prepare_replays(_video(), _scan(), older, "deep")


def test_back_to_back_actions_keep_a_strip_for_the_second_cue(monkeypatch):
    _movement(monkeypatch, (1600, 3000), (6100, 9000))
    segments = [Segment(5500, 6100, "刚才落地不对"), Segment(6500, 7300, "还有这次跳跃")]
    run = SimpleNamespace(
        video=_video(), segments=segments, events=[], frames=[], mode="deep", pointers=[]
    )
    reviews = evidence.prepare_replays(run.video, _scan(), segments, "deep")
    earlier, later = evidence.plan(run, reviews)
    assert abs(earlier["anchor_ms"] - 3000) < 90
    assert 6500 in later["times_ms"]


def test_one_probe_per_clause_keeps_the_later_action(monkeypatch):
    calls = []
    monkeypatch.setattr(replay, "_inspect", lambda _, r: calls.append(r.cue_ms))
    words = [
        Word(3500, 3800, "刚才"),
        Word(5000, 5400, "落地有点怪，"),
        Word(8100, 8700, "刚才卡了一下"),
    ]
    segments = [Segment(3500, 8700, "".join(w.text for w in words), words)]
    evidence.prepare_replays(_video(), _scan(), segments, "deep")
    assert calls == [3500, 8100]


def test_unconfirmed_speech_leaves_visual_detection_enabled(monkeypatch):
    calls = []
    monkeypatch.setattr(replay, "_silent_pause", lambda _: 4000)
    monkeypatch.setattr(replay, "_inspect", lambda _, r: calls.append(r.cue_ms))
    uncertain = Segment(5000, 5600, "刚才卡了一下", low_confidence=True)
    evidence.prepare_replays(_video(), _scan(), [uncertain], "standard")
    assert calls == [None]


def test_replay_highlight_keeps_original_flash_reference():
    popup = Event("E1", "flash", 4950, 5250, Rect(72, 5, 23, 10))
    run = SimpleNamespace(
        video=_video(),
        frames=[Frame("F01", 3000, "motion", "frame.jpg")],
        segments=[Segment(5500, 6500, "刚才落地报错")],
        events=[popup],
        pointers=[],
        evidence=[{"path": "evidence/S01.jpg", "anchor_ms": 3000, "replay": {"cue_ms": 5500}}],
        managed=True,
        run_id="ab12cd34",
    )
    cue = next(line for line in brief._highlights(run, [popup]) if "Spoken cue:" in line)
    assert "E1" in cue and "S01.jpg" in cue and "00:03.000" in cue
