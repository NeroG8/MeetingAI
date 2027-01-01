"""Streaming ffmpeg I/O on a single timeline relative to the container start."""

from __future__ import annotations

import json
import os
import shutil
import subprocess
import sys
import time
from collections import deque
from collections.abc import Iterable, Iterator
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal, InvalidOperation
from fractions import Fraction
from itertools import chain, groupby, pairwise
from pathlib import Path

import numpy as np
from PIL import Image

from .errors import MeetingAIError
from .models import AudioTrackInfo, VideoMeta


class AudioDecodeError(RuntimeError):
    """Raised when FFmpeg cannot decode an audio stream (distinct from CUDA worker failure)."""


def _install_ffmpeg_hint() -> str:
    if sys.platform == "win32":
        return "Install FFmpeg (winget install Gyan.FFmpeg) or set MEETINGAI_FFMPEG."
    if sys.platform == "darwin":
        return "Install FFmpeg (brew install ffmpeg) or set MEETINGAI_FFMPEG."
    return "Install FFmpeg (sudo apt install ffmpeg) or set MEETINGAI_FFMPEG."


def _which_no_cwd(name: str, search_path: str) -> str | None:
    """Resolve an executable from search_path without trusting the current working directory."""
    cwd = Path.cwd().resolve()
    exts = (
        [e.lower() for e in os.environ.get("PATHEXT", ".COM;.EXE;.BAT;.CMD").split(";") if e]
        if os.name == "nt"
        else [""]
    )
    has_ext = os.name == "nt" and Path(name).suffix.lower() in exts
    for raw_dir in search_path.split(os.pathsep):
        if not raw_dir or raw_dir in (".", "./", ".\\"):
            continue
        directory = Path(raw_dir)
        try:
            if not directory.is_dir() or directory.resolve() == cwd:
                continue
        except OSError:
            continue
        candidates = [name] if (has_ext or os.name != "nt") else [name + ext for ext in exts]
        for candidate in candidates:
            target = directory / candidate
            if target.is_file() and os.access(target, os.X_OK):
                return str(target)
    return None


def find_tool(name: str) -> str:
    override = os.environ.get(f"MEETINGAI_{name.upper()}")
    if override:
        tool = shutil.which(override)
    else:
        tool = _which_no_cwd(name, os.environ.get("PATH", ""))
        if not tool and sys.platform == "win32":
            shims = Path(os.environ.get("USERPROFILE", "")) / "scoop/shims"
            tool = _which_no_cwd(name, str(shims))
    if not tool:
        raise MeetingAIError("ffmpeg_missing", f"Cannot find {name}.", _install_ffmpeg_hint())
    return tool


def _ffmpeg() -> list[str]:
    return [find_tool("ffmpeg"), "-nostdin", "-v", "error"]


def _incomplete(path: Path) -> MeetingAIError:
    return MeetingAIError(
        "video_incomplete",
        f'Cannot read "{path.name}": the file is incomplete.',
        "If you are still recording, stop and run this again.\n"
        "If recording has already stopped, the file is damaged. Try exporting it again.",
    )


def _unreadable(path: Path) -> MeetingAIError:
    return MeetingAIError(
        "video_unreadable", f'Cannot decode video from "{path.name}".', "Try exporting it again."
    )


def _ms(seconds, default: int = 0) -> int:
    try:
        return int(Decimal(seconds) * 1000)
    except (InvalidOperation, OverflowError, TypeError, ValueError):
        return default


def _rate(value: str) -> float:
    try:
        return float(Fraction(value))
    except (ValueError, ZeroDivisionError):
        return 0.0


def _end_ms(stream: dict, start: int, default: int) -> int:
    duration = _ms(stream.get("duration"))
    if duration:
        return _ms(stream.get("start_time"), start) - start + duration
    # Matroska's per-track DURATION tag stores an absolute end time, including
    # container and track offsets (unlike ffprobe stream.duration).
    stamp = stream.get("tags", {}).get("DURATION", "")
    try:
        hours, minutes, seconds = stamp.split(":")
        return (int(hours) * 60 + int(minutes)) * 60000 + _ms(seconds) - start
    except ValueError:
        return default


def _is_vfr(stream: dict, packets: list[dict]) -> bool:
    # Matroska often reports the same nominal and average rates even on VFR.
    # Inspect a bounded sample of display timestamps as well, allowing for
    # millisecond timebase jitter and reordering of B-frames.
    avg = _rate(stream.get("avg_frame_rate", "0"))
    nominal = _rate(stream.get("r_frame_rate", "0"))
    pts = sorted(
        _ms(p["pts_time"])
        for p in packets
        if p["stream_index"] == stream["index"] and "pts_time" in p
    )
    if len(pts) > 1 and avg and nominal and abs(avg - nominal) > nominal * 0.01:
        return True
    gaps = [b - a for a, b in pairwise(pts)]
    return len(gaps) > 3 and max(gaps[:-2]) - min(gaps[:-2]) > 2


def _probe_stream_ends(path: Path, rates: dict[int, float], start: int) -> dict[int, int]:
    """Resolve all missing track durations with one streaming pass over packet timestamps."""
    cmd = [
        find_tool("ffprobe"),
        "-v",
        "error",
        "-show_entries",
        "packet=stream_index,pts_time,duration_time",
        "-of",
        "compact=p=1:nk=1",
        str(path),
    ]
    counts = dict.fromkeys(rates, 0)
    ends = dict.fromkeys(rates, 0)
    with subprocess.Popen(
        cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL, encoding="utf-8", errors="replace"
    ) as proc:
        for line in proc.stdout:
            # packet|stream_index|pts_time|duration_time[|side data ...]
            fields = line.split("|", 4)
            if len(fields) < 4 or fields[0] != "packet" or not fields[1].isdecimal():
                continue
            index = int(fields[1])
            if index not in rates:
                continue
            counts[index] += 1
            pts = _ms(fields[2], -1)
            if pts < 0:
                continue
            duration = _ms(fields[3])
            if duration <= 0:
                duration = int(1000 / rates[index]) if rates[index] > 0 else 0
            ends[index] = max(ends[index], pts - start + duration)
        if proc.wait():
            return {}
    for index, fps in rates.items():
        if not ends[index] and fps > 0:
            ends[index] = int(counts[index] * 1000 / fps)
    return ends


def probe(path: Path) -> VideoMeta:
    path = path.resolve()
    stat = path.stat()
    if time.time() - stat.st_mtime < 30:
        time.sleep(0.3)
        if path.stat().st_size != stat.st_size:
            raise _incomplete(path)
    with path.open("rb"):  # Preserve PermissionError rather than reporting damaged media.
        pass
    find_tool("ffmpeg")
    cmd = [
        find_tool("ffprobe"),
        "-v",
        "error",
        "-show_format",
        "-show_streams",
        "-read_intervals",
        "%+#128",
        "-show_entries",
        "packet=stream_index,pts_time",
        "-of",
        "json",
        str(path),
    ]
    result = subprocess.run(cmd, capture_output=True, check=False)
    if result.returncode:
        raise _incomplete(path)
    try:
        data = json.loads(result.stdout)
    except ValueError as exc:
        raise _unreadable(path) from exc
    streams = data.get("streams", [])
    video = next(
        (
            s
            for s in streams
            if s.get("codec_type") == "video" and not s.get("disposition", {}).get("attached_pic")
        ),
        None,
    )
    if not video or not video.get("width") or not video.get("height"):
        raise _unreadable(path)
    fmt = data.get("format", {})
    start = _ms(fmt.get("start_time"))
    container_duration = _ms(fmt.get("duration"))
    if start > 0 and fmt.get("format_name", "").startswith("matroska"):
        # With nonzero timecodes Matroska's Duration is the end timestamp.
        container_duration -= start
    fps = _rate(video.get("avg_frame_rate", "0")) or _rate(video.get("r_frame_rate", "0"))
    audio_streams = [s for s in streams if s.get("codec_type") == "audio"]
    video_duration = _end_ms(video, start, 0)
    audio_ends = {s["index"]: _end_ms(s, start, 0) for s in audio_streams}
    missing = {i: 0.0 for i, end in audio_ends.items() if end <= 0}
    if video_duration <= 0 and (audio_streams or container_duration <= 0):
        missing[video["index"]] = fps
    measured = _probe_stream_ends(path, missing, start) if missing else {}
    if video_duration <= 0:
        video_duration = measured.get(video["index"]) or container_duration
    if video_duration <= 0:
        raise _incomplete(path)
    rotation = next(
        (side["rotation"] for side in video.get("side_data_list", []) if "rotation" in side),
        video.get("tags", {}).get("rotate", 0),
    )
    rotation = int(rotation) % 360
    width, height = video["width"], video["height"]
    if rotation in (90, 270):
        width, height = height, width
    hdr = any(
        video.get(key, "").startswith(("smpte2084", "arib-std-b67", "bt2020"))
        for key in ("color_transfer", "color_space", "color_primaries")
    )
    tracks = []
    for stream in audio_streams:
        offset = _ms(stream.get("start_time"), start) - start
        end = audio_ends[stream["index"]]
        if end <= 0:
            end = measured.get(stream["index"]) or max(container_duration, video_duration)
        tracks.append(
            AudioTrackInfo(
                len(tracks),
                offset,
                end,
                stream.get("tags", {}).get("language", ""),
                stream.get("channels", 0),
            )
        )
    audio_end = max((t.end_ms for t in tracks), default=0)
    duration = max(video_duration, container_duration, audio_end)
    return VideoMeta(
        path=str(path),
        size=stat.st_size,
        mtime_ns=stat.st_mtime_ns,
        duration_ms=duration,
        width=width,
        height=height,
        fps=fps,
        vfr=_is_vfr(video, data.get("packets", [])),
        rotation=rotation,
        hdr=hdr,
        audio_tracks=tracks,
        start_ms=start,
        video_duration_ms=video_duration,
    )


def iter_audio_chunks(
    video: VideoMeta, index: int, *, chunk_samples: int = 120 * 16_000
) -> Iterator[np.ndarray]:
    """Stream mono 16 kHz float32 PCM in bounded chunks to keep memory O(chunk)."""
    # ffmpeg subtracts the container start time. Resampling with first_pts=0
    # retains a track's leading delay as silence, including in a VFR container.
    cmd = [
        *_ffmpeg(),
        "-xerror",
        "-i",
        video.path,
        "-map",
        f"0:a:{index}",
        "-af",
        "aresample=async=1:first_pts=0",
        "-ac",
        "1",
        "-ar",
        "16000",
        "-f",
        "s16le",
        "pipe:1",
    ]
    chunk_bytes = max(320, chunk_samples) * 2
    emitted = False
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        try:
            assert proc.stdout is not None
            remainder = b""
            while True:
                buf = bytearray(remainder)
                remainder = b""
                while len(buf) < chunk_bytes:
                    piece = proc.stdout.read(chunk_bytes - len(buf))
                    if not piece:
                        break
                    buf.extend(piece)
                if not buf:
                    break
                if len(buf) % 2:
                    remainder = bytes(buf[-1:])
                    del buf[-1:]
                if buf:
                    emitted = True
                    samples = np.frombuffer(buf, dtype="<i2").astype(np.float32)
                    samples /= 32768
                    yield samples
            if proc.wait() or not emitted:
                raise AudioDecodeError("audio decode failed")
        finally:
            if proc.poll() is None:
                proc.kill()
                proc.wait()


def _activity(samples: np.ndarray) -> float:
    # Score active 20 ms windows, limiting the impact of a single loud spike.
    blocks = samples[: samples.size // 320 * 320].reshape(-1, 320)
    power = np.einsum("ij,ij->i", blocks, blocks) / 320
    return float(np.log1p(power[power > 1e-5] * 1e5).sum())


def _track_sample(video: VideoMeta, track: AudioTrackInfo) -> np.ndarray:
    """Bound the speech comparison to 36 seconds per audio stream."""
    start = max(0, track.start_ms) / 1000
    length = max(0, track.end_ms / 1000 - start)
    starts = [start] if length <= 36 else [start, start + (length - 12) / 2, start + length - 12]
    blocks = []
    for pos in starts:
        args = [
            *_ffmpeg(),
            "-ss",
            str(pos),
            "-i",
            video.path,
            "-t",
            "36" if length <= 36 else "12",
            "-map",
            f"0:a:{track.index}",
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "s16le",
            "pipe:1",
        ]
        res = subprocess.run(args, capture_output=True, check=False)
        if not res.returncode and res.stdout:
            blocks.append(np.frombuffer(res.stdout, dtype="<i2"))
    return np.concatenate(blocks) if blocks else np.empty(0, dtype="<i2")


def _voice_scores(samples: list[np.ndarray]) -> list[int] | None:
    """Run bundled Silero in a disposable process, with no network or extra weights."""
    from .asr import cuda

    try:
        proc = subprocess.run(
            cuda.worker_command(["voice"]),
            env=cuda.worker_env(),
            input=b"".join(len(s).to_bytes(4, "little") + s.tobytes() for s in samples),
            capture_output=True,
            check=False,
            timeout=35,
        )
        if not proc.returncode:
            scores = json.loads(proc.stdout)
            if len(scores) == len(samples) and all(isinstance(x, int) for x in scores):
                return scores
    except (OSError, ValueError, subprocess.TimeoutExpired):
        pass
    return None


def alternate_speech_sample(video: VideoMeta, selected: int) -> tuple[int, np.ndarray] | None:
    """Consider up to two other tracks only after a failed automatic selection.

    Bound the check to the first 30 seconds of each. Unlike a concatenated
    multi-seek sample, these offsets are directly usable in a tentative excerpt.
    """
    samples = {}
    others = [a.index for a in video.audio_tracks if a.index != selected]
    for index in others[:2]:
        stream = iter_audio_chunks(video, index, chunk_samples=30 * 16000)
        try:
            pcm = next(stream, None)
            if pcm is not None and pcm.size:
                samples[index] = pcm
        except AudioDecodeError:
            continue
        finally:
            stream.close()
    if not samples:
        return None
    scores = _voice_scores(
        [(pcm * 32768).clip(-32768, 32767).astype("<i2") for pcm in samples.values()]
    )
    if scores and max(scores) >= 8000:
        index = list(samples)[scores.index(max(scores))]
        return index, samples[index]
    return None


def select_audio_track(video: VideoMeta, track: str = "auto") -> int:
    """Prefer speech over energy when multiple audio tracks are present."""
    if track != "auto":
        if not str(track).isdecimal() or not 0 <= int(track) < len(video.audio_tracks):
            raise MeetingAIError("invalid_args", f"Unknown audio track: {track}.")
        return int(track)
    if not video.audio_tracks:
        raise AudioDecodeError("audio decode failed")
    if len(video.audio_tracks) == 1:
        return video.audio_tracks[0].index
    # Keep the track order for score ties, and leave room for the simultaneous video scan.
    with ThreadPoolExecutor(max_workers=2) as pool:
        clips = pool.map(lambda track: _track_sample(video, track), video.audio_tracks)
        samples = {t.index: clip for t, clip in zip(video.audio_tracks, clips, strict=True)}
    active = {i: s for i, s in samples.items() if s.size and np.any(s)}
    if active:
        speech = _voice_scores(list(active.values()))
        if speech is not None and max(speech) > 0:
            return list(active)[speech.index(max(speech))]
    # No reliable voiced excerpt: retain the activity fallback for sparse or damaged tracks.
    best_index: int | None = None
    best_score = -1.0
    for info in video.audio_tracks:
        try:
            score = sum(
                _activity(chunk)
                for chunk in iter_audio_chunks(video, info.index, chunk_samples=16_000)
            )
        except AudioDecodeError:
            continue
        if score > best_score:
            best_score, best_index = score, info.index
    if best_index is None:
        raise AudioDecodeError("audio decode failed")
    return best_index


def decode_audio(video: VideoMeta, track: str = "auto") -> tuple[np.ndarray, int]:
    """Return mono float32 PCM and its zero-based index among audio streams."""
    index = select_audio_track(video, track)
    chunks = list(iter_audio_chunks(video, index))
    if not chunks:
        raise AudioDecodeError("audio decode failed")
    return (chunks[0] if len(chunks) == 1 else np.concatenate(chunks)), index


def _hardware(video: VideoMeta) -> list[str]:
    accelerator = "videotoolbox" if sys.platform == "darwin" else "cuda"
    flags = ["-hwaccel", accelerator]
    cmd = [
        *_ffmpeg(),
        *flags,
        "-i",
        video.path,
        "-map",
        "0:V:0",
        "-frames:v",
        "1",
        "-f",
        "null",
        "-",
    ]
    try:
        if subprocess.run(cmd, capture_output=True, check=False, timeout=10).returncode == 0:
            return flags
    except subprocess.TimeoutExpired:
        pass
    return []


def _raw(video: VideoMeta, args: list[str], pixel_format: str, size: int) -> Iterator[bytes]:
    cmd = [*_ffmpeg(), *args, "-pix_fmt", pixel_format, "-f", "rawvideo", "pipe:1"]
    with subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL) as proc:
        try:
            while frame := proc.stdout.read(size):
                if len(frame) != size:
                    raise _unreadable(Path(video.path))
                yield frame
            if proc.wait():
                raise _unreadable(Path(video.path))
        finally:
            if proc.poll() is None:
                proc.kill()


def gray_frames(video: VideoMeta, fps: int) -> Iterator[np.ndarray]:
    height = max(14, round(480 * video.height / video.width / 14) * 14)
    filters = (
        f"fps={fps}:start_time=0:round=up:eof_action=pass,"
        f"scale=480:{height}:flags=fast_bilinear,format=gray"
    )
    hardware = _hardware(video)
    emitted = 0
    v_dur = video.visual_duration_ms
    frame_pad = int(2000 / max(video.fps, 0.5)) if video.fps > 0 else 1500
    tol_ms = max(1500, frame_pad, v_dur // 50)
    # A driver may accept the probe but fail later. Resume at the same PTS.
    for flags in [hardware, []] if hardware else [[]]:
        args = [*flags, "-i", video.path, "-map", "0:V:0", "-vf", filters]
        try:
            for i, data in enumerate(_raw(video, args, "gray", 480 * height)):
                if i >= emitted:
                    yield np.frombuffer(data, dtype=np.uint8).reshape(height, 480)
                    emitted += 1
            if emitted:
                decoded_ms = emitted * 1000 // fps
                if v_dur - decoded_ms > tol_ms:
                    if flags:
                        continue
                    raise _incomplete(Path(video.path))
                return
        except MeetingAIError as exc:
            if exc.code == "video_incomplete" or not flags:
                raise
    raise _unreadable(Path(video.path))


def _batches(times_ms: Iterable[int], limit: int = 96) -> Iterator[list[int]]:
    batch = []
    for t in times_ms:
        if batch and (t < batch[-1] or t - batch[-1] > 5000 or len(batch) >= limit):
            yield batch
            batch = []
        batch.append(t)
    if batch:
        yield batch


def _extract_batch(
    video: VideoMeta,
    batch: list[int],
    seek: int,
    preview_box: tuple[int, int, int, int] | None,
    *,
    threads: int = 0,
) -> list[Image.Image]:
    args = ["-copyts", "-start_at_zero"]
    if threads:
        args += ["-threads", str(threads), "-filter_threads", "1"]
    if seek:
        args += ["-ss", str(seek), "-noaccurate_seek"]
    expr = "+".join(f"gt(PTS,{t * 1000})" for t in batch)
    # A final clone flushes the last slot even on ffmpeg releases that
    # leave EOF on the original timeline after a setpts filter.
    filters = (
        "tpad=stop_mode=clone:stop=1,"
        f"settb=AVTB,setpts='({expr})*1000000',fps=1:start_time=0:round=up:eof_action=pass"
    )
    size = video.width, video.height
    if preview_box is not None:
        x, y, right, bottom = preview_box
        filters += f",crop={right - x}:{bottom - y}:{x}:{y}:exact=1,scale=96:54:flags=area"
        size = 96, 54
    args += ["-i", video.path, "-map", "0:V:0", "-vf", filters, "-frames:v", str(len(batch))]
    if threads:
        args += ["-threads", "1"]
    return [
        Image.frombytes("RGB", size, data)
        for data in _raw(video, args, "rgb24", size[0] * size[1] * 3)
    ]


def _last_frame(
    video: VideoMeta,
    preview_box: tuple[int, int, int, int] | None,
) -> Image.Image | None:
    """Decode the actual final video frame (handles FFmpeg 6.x EOF past padded duration)."""
    size = video.width, video.height
    vf = []
    if preview_box is not None:
        x, y, right, bottom = preview_box
        vf.append(f"crop={right - x}:{bottom - y}:{x}:{y}:exact=1,scale=96:54:flags=area")
        size = 96, 54
    for sseof in ("-5", None):
        args: list[str] = []
        if sseof is not None:
            args += ["-sseof", sseof]
        args += ["-i", video.path, "-map", "0:V:0"]
        if vf:
            args += ["-vf", ",".join(vf)]
        last: bytes | None = None
        try:
            for data in _raw(video, args, "rgb24", size[0] * size[1] * 3):
                last = data
        except MeetingAIError:
            if sseof is None:
                raise
            continue
        if last is not None:
            return Image.frombytes("RGB", size, last)
    return None


def _seek_frames(
    video: VideoMeta,
    batch: list[int],
    preview_box: tuple[int, int, int, int] | None,
    threads: int = 0,
) -> list[Image.Image]:
    # Preserve preroll for VFR. Older FFmpeg can hit immediate EOF on padded
    # containers, so retry further back before filling from the real last frame.
    base = batch[0] // 1000
    for seek in dict.fromkeys((base, max(0, base - 15))):
        if threads:
            images = _extract_batch(video, batch, seek, preview_box, threads=threads)
        else:
            images = _extract_batch(video, batch, seek, preview_box)
        if len(images) >= len(batch):
            return images[: len(batch)]
    tail = _last_frame(video, preview_box)
    if tail is None and not images:
        raise _unreadable(Path(video.path))
    fill = tail or images[-1]
    while len(images) < len(batch):
        images.append(fill.copy())
    return images


def _sparse_frames(
    video: VideoMeta, batches: Iterator[list[int]], workers: int, threads: int
) -> Iterator[Image.Image]:
    first = next(batches)
    second = next(batches, None)
    if second is None:
        yield from _seek_frames(video, first, None)
        return
    # executor.map eagerly submits every job on Python 3.10. Bound both the
    # outstanding work and decoded frames, preserving input order and errors.
    with ThreadPoolExecutor(max_workers=workers) as pool:
        pending = deque()
        try:
            for batch in chain((first, second), batches):
                pending.append(pool.submit(_seek_frames, video, batch, None, threads))
                if len(pending) == workers:
                    yield from pending.popleft().result()
            while pending:
                yield from pending.popleft().result()
        finally:
            for future in pending:
                future.cancel()


def extract_frames(
    video: VideoMeta,
    times_ms: Iterable[int],
    *,
    preview_box: tuple[int, int, int, int] | None = None,
) -> Iterator[Image.Image]:
    """Sample the last displayed frame at each requested time, including on VFR."""
    max_t = max(0, video.visual_duration_ms - 1)
    clamped = (min(max(0, t), max_t) for t in times_ms)
    # PIL RGB takes four bytes per pixel. Budget ~128 MiB for decoded images
    # (separate from the codec's working set). 4K+ stays serial with smaller batches.
    capacity = max(1, (128 << 20) // (video.width * video.height * 4))
    limit = 96 if preview_box is not None else min(96, capacity)
    cores = os.cpu_count() or 1
    workers = min(4, cores // 2, capacity // 4)
    parallel = workers >= 2 and preview_box is None and video.visual_duration_ms > 10_000
    for sparse, group in groupby(_batches(clamped, limit), lambda b: parallel and len(b) <= 3):
        if sparse:
            threads = min(4, cores // workers)
            yield from _sparse_frames(video, group, workers, threads)
        else:
            for batch in group:
                yield from _seek_frames(video, batch, preview_box)
