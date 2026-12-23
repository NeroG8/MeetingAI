"""Coordinate local stages while holding one content lock per source video."""

from __future__ import annotations

import secrets
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from dataclasses import asdict
from pathlib import Path

from . import brief, config, keyframes, media, scan, sheets, store
from .asr import engine as asr
from .asr.terms import parse_terms
from .errors import MeetingAIError
from .models import SCAN_VERSION, SCHEMA_VERSION, BriefManifest, VideoMeta


def _now() -> int:
    return time.perf_counter_ns() // 1_000_000


@contextmanager
def _stage(timings: dict, name: str, message: str):
    start = _now()
    print(message, file=sys.stderr, flush=True)
    yield
    timings[name] = _now() - start


def _unchanged(video: VideoMeta, expected_fp: str | None = None) -> None:
    path = Path(video.path)
    stat = path.stat()
    if (stat.st_size, stat.st_mtime_ns) != (video.size, video.mtime_ns) or (
        expected_fp is not None and store.fingerprint(path) != expected_fp
    ):
        raise MeetingAIError(
            "video_changed",
            "The video has changed since this run. Run meetingai brief again.",
        )


def _cached_run(directory: Path, video: VideoMeta, fingerprint: str) -> BriefManifest | None:
    data = store.read_json(directory / "manifest.json")
    if not data or data.get("status") != "complete":
        return None
    try:
        run = BriefManifest.from_dict(data)
        if run.fingerprint != fingerprint or run.video != video or run.run_dir != str(directory):
            return None
        paths = [
            "brief.md",
            *run.sheets,
            *(f.path for f in run.frames),
            *(c.path for c in run.chapters),
        ]
        if run.frames and all((directory / name).is_file() for name in paths):
            return run
    except (TypeError, ValueError, KeyError):
        pass
    return None


def _scan(video: VideoMeta, key: str | None, hits: dict, fingerprint: str) -> scan.ScanResult:
    hits["scan"] = False
    if not key:
        return scan.scan_video(video)
    path = config.home() / "stages" / "scan" / f"{key}.json"
    data = store.read_json(path)
    if data:
        try:
            result = scan.ScanResult.from_dict(data)
            if result.states and len(result.grids):
                hits["scan"] = True
                return result
        except (ValueError, TypeError, KeyError):
            pass
    result = scan.scan_video(video)
    _unchanged(video, fingerprint)
    store.atomic_json(path, result.to_dict())
    return result


def _speech(
    video: VideoMeta,
    key: str | None,
    hits: dict,
    fingerprint: str,
    model: str,
    lang: str,
    prompt: str,
    track: str,
    engine: asr.AsrEngine | None,
) -> tuple[asr.AsrResult, int]:
    hits["asr"] = False
    path = config.home() / "stages" / "asr" / f"{key}.json" if key else None
    data = store.read_json(path) if path else None
    if data:
        try:
            result = asr.AsrResult.from_dict(data["result"])
            index = data["audio_track"]
            hits["asr"] = True
            return result, index
        except (TypeError, ValueError, KeyError):
            pass
    index = media.select_audio_track(video, track)
    result = asr.transcribe(
        lambda: media.iter_audio_chunks(video, index, chunk_samples=asr.CHUNK_SAMPLES),
        model=model,
        lang=lang,
        prompt=prompt,
        cache_key=key,
        engine=engine,
    )
    _unchanged(video, fingerprint)
    if path:
        if result.fallback_reason:
            # Record CPU fallback under its actual model/device key so future GPU
            # invocations are not pinned to a transient fallback transcript.
            actual_key = store.stage_key(
                fingerprint,
                "asr",
                SCHEMA_VERSION,
                f"{result.model}:{result.device}",
                lang,
                prompt,
                track,
            )
            fallback_path = config.home() / "stages" / "asr" / f"{actual_key}.json"
            store.atomic_json(fallback_path, {"audio_track": index, "result": asdict(result)})
        else:
            store.atomic_json(path, {"audio_track": index, "result": asdict(result)})
    return result, index


def _purge_fresh_stages(keys: dict[str, str], hits: dict[str, bool]) -> None:
    """Drop newly written stage files/checkpoints if the source video changed mid-run."""
    for name in ("scan", "asr"):
        key = keys.get(name)
        if key and not hits.get(name):
            base = config.home() / "stages" / name / key
            store._remove_stage(base.with_suffix(".json"))
            if name == "asr":
                store._remove_stage(base.with_suffix(".chunks"))


def run_brief(
    video: Path,
    *,
    terms: str | None = None,
    lang: str = "auto",
    model: str = "auto",
    audio_track: str = "auto",
    out: Path | None = None,
    no_speech: bool = False,
    no_cache: bool = False,
    engine: asr.AsrEngine | None = None,
) -> BriefManifest:
    start = _now()
    timings = {}
    with _stage(timings, "probe", "Checking video..."):
        path = config.resolve_video(video)
        meta = media.probe(path)
        if audio_track != "auto" and str(audio_track) not in {
            str(t.index) for t in meta.audio_tracks
        }:
            raise MeetingAIError("invalid_args", f"Unknown audio track: {audio_track}.")
        fingerprint = store.fingerprint(path)
    speech = "skipped (--no-speech)" if no_speech else "none (video has no audio)"
    transcribe = bool(meta.audio_tracks) and not no_speech
    prompt = parse_terms(terms) if transcribe else ""
    keys = {}
    hits = {}
    if not no_cache:
        keys["scan"] = store.stage_key(fingerprint, "scan", SCHEMA_VERSION, SCAN_VERSION)
        if transcribe:
            backend = type(engine) if engine is not None else None
            backend_tag = f"{backend.__module__}.{backend.__qualname__}" if backend else None
            keys["asr"] = store.stage_key(
                fingerprint,
                "asr",
                SCHEMA_VERSION,
                asr.model_cache_tag(model),
                backend_tag,
                lang,
                prompt,
                audio_track,
            )
    # Prune old managed runs before acquiring this video's lock so repeated
    # runs on the same recording can still reclaim its own expired artifacts.
    try:
        store.clear_runs(automatic=True)
    except OSError as exc:
        print(f"Could not clean old runs: {exc}", file=sys.stderr)
    with store.video_lock(fingerprint):
        _unchanged(meta, fingerprint)
        root = store.runs_dir(out)
        request = store.cache_key(keys, meta.path, meta.mtime_ns, no_speech, out is None)
        run_id = request[:8]
        collision = 0
        while not no_cache and (root / run_id).exists():
            cached = _cached_run(root / run_id, meta, fingerprint)
            if cached and cached.stage_keys == keys:
                cached.cached = True
                cached.stage_hits = dict.fromkeys(keys, True)
                cached.timings_ms = {**timings, "total": _now() - start}
                return cached
            # Never overwrite an existing run, even if an artifact has gone missing.
            collision += 1
            run_id = store.cache_key(request, collision)[:8]

        # Check missing weights before a long scan unless a transcript is available.
        transcript_cached = (
            "asr" in keys and (config.home() / "stages" / "asr" / f"{keys['asr']}.json").is_file()
        )
        if transcribe and engine is None and not transcript_cached:
            asr.require_model(model)

        segments = []
        details = {}
        status = "complete"
        try:
            if transcribe:
                print(
                    "Scanning screen changes and transcribing audio...", file=sys.stderr, flush=True
                )

                def run_scan_task() -> scan.ScanResult:
                    t0 = _now()
                    try:
                        return _scan(meta, keys.get("scan"), hits, fingerprint)
                    finally:
                        timings["scan"] = _now() - t0

                def run_asr_task() -> tuple[asr.AsrResult, int]:
                    t0 = _now()
                    try:
                        return _speech(
                            meta,
                            keys.get("asr"),
                            hits,
                            fingerprint,
                            model,
                            lang,
                            prompt,
                            audio_track,
                            engine,
                        )
                    finally:
                        timings["asr"] = _now() - t0

                with ThreadPoolExecutor(max_workers=2) as pool:
                    scan_future = pool.submit(run_scan_task)
                    asr_future = pool.submit(run_asr_task)
                    result = scan_future.result()
                    try:
                        transcript, index = asr_future.result()
                    except RuntimeError as exc:
                        status = "partial"
                        reason = " ".join(str(exc).split())[:100] or "transcription error"
                        speech = f"failed ({reason})"
                    else:
                        segments = transcript.segments
                        speech = transcript.language if segments else "none detected"
                        details = {
                            "audio_track": index,
                            "model": transcript.model,
                            "device": transcript.device,
                            "compute_type": transcript.compute_type,
                            "prompt": prompt,
                            "fallback_reason": transcript.fallback_reason,
                        }
            else:
                with _stage(timings, "scan", "Scanning screen changes..."):
                    result = _scan(meta, keys.get("scan"), hits, fingerprint)
            with _stage(timings, "keyframes", "Selecting frames..."):
                frames, unchanged = keyframes.select_frames(
                    result, meta.visual_duration_ms, segments
                )
            # A failed transcription or transient CPU fallback must not reserve
            # the reusable ID. The next invocation should retry cleanly.
            if no_cache or status == "partial" or details.get("fallback_reason"):
                run_id = secrets.token_hex(4)
            directory = root / run_id
            with store.publish(directory, fingerprint=fingerprint) as pending:
                with _stage(timings, "sheets", "Rendering contact sheets..."):
                    names = sheets.render_sheets(pending, meta, frames, result.events)
                with _stage(timings, "brief", "Writing brief..."):
                    run = BriefManifest(
                        run_id=run_id,
                        run_dir=str(directory),
                        fingerprint=fingerprint,
                        video=meta,
                        status=status,
                        speech=speech,
                        scan_fps=result.scan_fps,
                        min_flash_ms=result.min_flash_ms,
                        states=result.states,
                        events=result.events,
                        frames=frames,
                        unchanged=unchanged,
                        segments=segments,
                        sheets=names,
                        timings_ms=timings,
                        asr=details,
                        stage_keys=keys,
                        stage_hits=hits,
                        managed=out is None,
                        cached=bool(hits) and all(hits.values()),
                    )
                    brief.write_brief(pending, run)
                _unchanged(meta, fingerprint)
                timings["total"] = _now() - start
                store.atomic_json(pending / "manifest.json", run.to_dict())
            return run
        except BaseException:
            # Never leave newly written stages or checkpoints behind if the run
            # failed (e.g., source video changed mid-run or scan failed).
            _purge_fresh_stages(keys, hits)
            raise
