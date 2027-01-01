"""Coordinate local stages while holding one content lock per source video."""

from __future__ import annotations

import secrets
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from dataclasses import asdict
from pathlib import Path

from . import brief, config, evidence, keyframes, media, scan, sheets, store
from .asr import engine as asr
from .errors import MeetingAIError
from .models import SCAN_VERSION, SCHEMA_VERSION, BriefManifest, VideoMeta

RENDER_VERSION = "automatic-replay-1"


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
    try:
        stat = path.stat()
        same = (stat.st_size, stat.st_mtime_ns) == (video.size, video.mtime_ns)
        if same and expected_fp is not None:
            same = store.fingerprint(path) == expected_fp
            stat = path.stat()
            same = same and (stat.st_size, stat.st_mtime_ns) == (video.size, video.mtime_ns)
    except FileNotFoundError:
        same = False
    if not same:
        raise MeetingAIError(
            "video_changed",
            "The video has changed since this run. Run meetingai brief again.",
        )


def _cached_run(directory: Path, video: VideoMeta, fingerprint: str) -> BriefManifest | None:
    data = store.read_json(directory / "manifest.json")
    if not data:
        return None
    if data.get("status") != "complete" and not (
        data.get("status") == "partial"
        and isinstance(data.get("asr"), dict)
        and isinstance(data["asr"].get("review"), dict)
        and data["asr"]["review"].get("outcome") in {"tentative", "unconfirmed"}
        and not data["asr"].get("fallback_reason")
    ):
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
            *(item["path"] for item in run.evidence),
        ]
        if run.frames and all(
            (directory / name).resolve().is_relative_to(directory) and (directory / name).is_file()
            for name in paths
        ):
            return run
    except (TypeError, ValueError, KeyError):
        pass
    return None


def _scan(video: VideoMeta, key: str | None, hits: dict) -> scan.ScanResult:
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
    return scan.scan_video(video)


def _speech(
    video: VideoMeta,
    key: str | None,
    hits: dict,
    model: str,
    lang: str,
    track: str,
    engine: asr.AsrEngine | None,
    allow_alternate: bool,
) -> tuple[asr.AsrResult, int]:
    hits["asr"] = False
    path = config.home() / "stages" / "asr" / f"{key}.json" if key else None
    data = store.read_json(path) if path else None
    if data:
        try:
            result = asr.AsrResult.from_dict(data["result"])
            index = data["audio_track"]
            # A fallback is tracked for removal but must never pin later GPU runs to CPU.
            if not result.fallback_reason and (result.review or {}).get("outcome") != "failed":
                hits["asr"] = True
                return result, index
        except (TypeError, ValueError, KeyError):
            pass
    index = media.select_audio_track(video, track)
    result = asr.transcribe(
        lambda: media.iter_audio_chunks(video, index, chunk_samples=asr.CHUNK_SAMPLES),
        model=model,
        lang=lang,
        cache_key=key,
        engine=engine,
        alternate=(lambda: media.alternate_speech_sample(video, index))
        if allow_alternate and len(video.audio_tracks) > 1
        else None,
    )
    return result, index


def _save_stages(
    keys: dict[str, str],
    hits: dict[str, bool],
    result: scan.ScanResult,
    transcript: asr.AsrResult | None,
    details: dict,
) -> None:
    """Commit only after the final full source check, under the per-video lock."""
    if not keys:
        return
    root = config.home() / "stages"
    if not hits["scan"]:
        store.atomic_json(root / "scan" / f"{keys['scan']}.json", result.to_dict())
    if transcript is not None and not hits["asr"]:
        # Keep the transcript and its checkpoints under one recorded key, including
        # for a fallback. Both are reachable through a single-run cache clear.
        store.atomic_json(
            root / "asr" / f"{keys['asr']}.json",
            {"audio_track": details["audio_track"], "result": asdict(transcript)},
        )


def run_brief(
    video: Path,
    *,
    lang: str = "auto",
    model: str = "auto",
    audio_track: str = "auto",
    out: Path | None = None,
    no_speech: bool = False,
    no_cache: bool = False,
    mode: str = "auto",
    max_frames: int = 0,
    sensitive: bool = False,
    engine: asr.AsrEngine | None = None,
) -> BriefManifest:
    start = _now()
    timings = {}
    no_cache = no_cache or sensitive
    if mode not in evidence.MODES or max_frames < 0:
        raise MeetingAIError("invalid_args", "Invalid mode or frame budget.")
    with _stage(timings, "probe", "Checking video..."):
        path = config.resolve_video(video)
        meta = media.probe(path)
        allow_alternate = audio_track == "auto" and len(meta.audio_tracks) > 1
        if audio_track == "auto" and meta.audio_tracks and not no_speech:
            audio_track = config.preferred_track(meta)
        if audio_track != "auto" and str(audio_track) not in {
            str(t.index) for t in meta.audio_tracks
        }:
            raise MeetingAIError("invalid_args", f"Unknown audio track: {audio_track}.")
        fingerprint = store.fingerprint(path)
    speech = "skipped (--no-speech)" if no_speech else "none (video has no audio)"
    transcribe = bool(meta.audio_tracks) and not no_speech
    keys = {}
    hits = {}
    if not no_cache:
        keys["scan"] = store.stage_key(fingerprint, "scan", SCHEMA_VERSION, SCAN_VERSION)
        if transcribe:
            backend = type(engine) if engine is not None else None
            backend_tag = f"{backend.__module__}.{backend.__qualname__}" if backend else None
            keys["asr"] = store.stage_key(
                fingerprint,
                "asr-v2.0.2",
                SCHEMA_VERSION,
                asr.model_cache_tag(model),
                backend_tag,
                lang,
                audio_track,
                allow_alternate,
            )
    # Prune old managed runs before acquiring this video's lock so repeated
    # runs on the same recording can still reclaim its own expired artifacts.
    if not sensitive:
        try:
            store.clear_runs(automatic=True)
        except OSError as exc:
            print(f"Could not clean old runs: {exc}", file=sys.stderr)
    # Private outputs never share a stage, run ID or lock file with normal runs.
    with nullcontext() if sensitive else store.video_lock(fingerprint):
        _unchanged(meta)
        root = store.private_dir(out) if sensitive else store.runs_dir(out)
        request = store.cache_key(
            keys, meta.path, meta.mtime_ns, no_speech, out is None, mode, max_frames, RENDER_VERSION
        )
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
        transcript = None
        status = "complete"
        try:
            if transcribe:
                print(
                    "Scanning screen changes and transcribing audio...", file=sys.stderr, flush=True
                )

                def run_scan_task() -> scan.ScanResult:
                    t0 = _now()
                    try:
                        return _scan(meta, keys.get("scan"), hits)
                    finally:
                        timings["scan"] = _now() - t0

                def run_asr_task() -> tuple[asr.AsrResult, int]:
                    t0 = _now()
                    try:
                        return _speech(
                            meta,
                            keys.get("asr"),
                            hits,
                            model,
                            lang,
                            audio_track,
                            engine,
                            allow_alternate,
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
                            "fallback_reason": transcript.fallback_reason,
                        }
                        if transcript.review:
                            details["review"] = {**transcript.review}
                            status = "partial"
            else:
                with _stage(timings, "scan", "Scanning screen changes..."):
                    result = _scan(meta, keys.get("scan"), hits)
            _unchanged(meta)
            resolved_mode = evidence.resolve_mode(mode, result, segments)
            with _stage(timings, "replay", "Checking motion cues..."):
                replays = evidence.prepare_replays(meta, result, segments, resolved_mode)
            with _stage(timings, "keyframes", "Selecting frames..."):
                matched = keyframes.contextual_cues(segments, result.events)
                frames, unchanged = keyframes.select_frames(
                    result,
                    meta.visual_duration_ms,
                    segments,
                    mode=resolved_mode,
                    max_frames=max_frames,
                    replay_times=tuple(r.anchor_ms for r in replays),
                    spoken=matched,
                )
            # A failed transcription or transient CPU fallback must not reserve
            # the reusable ID. The next invocation should retry cleanly.
            reusable_review = (details.get("review") or {}).get("outcome") in {
                "unconfirmed",
                "tentative",
            }
            if sensitive:
                run_id = "p-" + secrets.token_hex(8)
            elif (
                no_cache
                or (status == "partial" and not reusable_review)
                or details.get("fallback_reason")
            ):
                run_id = secrets.token_hex(4)
            directory = root / run_id
            with store.publish(
                directory, fingerprint=None if sensitive else fingerprint
            ) as pending:
                if sensitive:
                    store.atomic_write(pending / ".gitignore", b"*\n")
                with _stage(timings, "sheets", "Rendering contact sheets..."):
                    names = sheets.render_sheets(
                        pending,
                        meta,
                        frames,
                        result.events,
                        **({"sensitive": True} if sensitive else {}),
                    )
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
                        managed=out is None and not sensitive,
                        cached=bool(hits) and all(hits.values()),
                        mode=resolved_mode,
                        sensitive=sensitive,
                        pointers=getattr(result, "pointers", []),
                    )
                    # Detail-only terms belong in the brief, not the overview frame budget.
                    spoken = evidence._contextual_cues(run, matched)
                    run.evidence = evidence.render(pending, run, replays, spoken=spoken)
                    brief.write_brief(pending, run, spoken)
                _unchanged(meta, fingerprint)
                _save_stages(keys, hits, result, transcript, details)
                timings["total"] = _now() - start
                store.atomic_json(pending / "manifest.json", run.to_dict())
            return run
        except BaseException as exc:
            # The only pre-validation writes are PCM-bound checkpoints. A genuine
            # cancellation on an unchanged file must leave them available to resume.
            if "asr" in keys and hits.get("asr") is False:
                invalid = isinstance(exc, MeetingAIError) and exc.code == "video_changed"
                if not invalid:
                    try:
                        _unchanged(meta, fingerprint)
                    except (MeetingAIError, OSError):
                        invalid = True
                if invalid:
                    stage = config.home() / "stages" / "asr" / f"{keys['asr']}.chunks"
                    store._remove_stage(stage)
            raise
