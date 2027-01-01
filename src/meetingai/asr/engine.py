"""Parent-side ASR orchestration. No native speech libraries in this process."""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from collections.abc import Callable, Iterable, Iterator
from contextlib import ExitStack, contextmanager, suppress
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Protocol

import numpy as np

from .. import config, store
from ..errors import MeetingAIError
from ..media import AudioDecodeError
from ..models import Segment, Word
from . import cuda

RATE = 16_000
CHUNK_SAMPLES = 120 * RATE
MODELS = ("large-v3-turbo", "small", "base", "tiny")


class AsrEngine(Protocol):
    def transcribe(self, pcm: np.ndarray, *, lang: str) -> tuple[list[Segment], str]:
        """Return chunk-relative timestamps and detected language(s)."""
        ...


def decode_segments(rows: list[dict]) -> list[Segment]:
    return [Segment(**{**row, "words": [Word(**w) for w in row["words"]]}) for row in rows]


@dataclass
class AsrResult:
    segments: list[Segment]
    language: str
    model: str
    device: str
    compute_type: str
    fallback_reason: str = ""
    review: dict | None = None

    @classmethod
    def from_dict(cls, data: dict) -> AsrResult:
        return cls(**{**data, "segments": decode_segments(data["segments"])})


def model_path(model: str) -> Path:
    if model not in MODELS:
        raise MeetingAIError("invalid_args", f"Unsupported model: {model}.")
    return config.home() / "models" / model


def model_files_present(model: str) -> bool:
    # Missing tokenizer.json would let WhisperModel attempt a network lookup.
    path = model_path(model)
    required = ("model.bin", "config.json", "tokenizer.json")
    return all((path / f).is_file() and (path / f).stat().st_size for f in required)


def installed(model: str) -> bool:
    return model_files_present(model) and not (model_path(model) / ".installing").exists()


def _defaults() -> dict:
    defaults = store.read_json(config.home() / "models" / "default.json") or {}
    if defaults.get("model") in MODELS and defaults.get("device") in ("cuda", "cpu"):
        return defaults
    return {}


def model_cache_tag(model: str) -> str:
    defaults = _defaults()
    return store.cache_key(
        defaults.get("model", "auto") if model == "auto" else model,
        defaults.get("device", "auto"),
        os.environ.get("MEETINGAI_ASR_FACTORY"),
    )


def missing_model(model: str) -> MeetingAIError:
    command = "meetingai setup" if model == "default" else f"meetingai setup --model {model}"
    return MeetingAIError("model_missing", f"The {model} speech model is not installed.", command)


def require_model(model: str) -> str:
    """Check local files without loading CUDA or importing the inference runtime."""
    defaults = _defaults()
    if model == "auto" and defaults:
        model = defaults["model"]
    if not os.environ.get("MEETINGAI_ASR_FACTORY"):
        if model != "auto" and not installed(model):
            raise missing_model(model)
        if model == "auto" and not any(installed(name) for name in MODELS):
            raise missing_model("default")
    return model


def resolve(model: str) -> tuple[str, str]:
    model = require_model(model)
    device = _defaults().get("device") or ("cuda" if cuda.available() else "cpu")
    if model == "auto":
        model = "large-v3-turbo" if device == "cuda" else "small"
        if not os.environ.get("MEETINGAI_ASR_FACTORY") and not installed(model):
            model = next(name for name in MODELS if installed(name))
    return model, device


def precision(device: str) -> str:
    return "float16" if device == "cuda" else "int8"


class _Remote:
    """One request at a time. Only the parent writes stage/checkpoint files."""

    def __init__(self, process: subprocess.Popen):
        self.process = process

    def transcribe(self, pcm: np.ndarray, *, lang: str) -> tuple[list[Segment], str]:
        return self._send(pcm, lang, False)

    def review(self, pcm: np.ndarray, *, lang: str) -> list[Segment]:
        return self._send(pcm, lang, True)[0]

    def _send(self, pcm, lang, review):
        header = {"samples": len(pcm), "lang": lang, "review": review}
        try:
            self.process.stdin.write(json.dumps(header).encode("ascii") + b"\n")
            self.process.stdin.write(np.ascontiguousarray(pcm, dtype=np.float32).tobytes())
            self.process.stdin.flush()
            line = self.process.stdout.readline()
        except OSError as exc:
            raise RuntimeError("ASR worker disconnected") from exc
        if not line:
            raise RuntimeError(f"ASR worker exited with code {self.process.wait()}")
        try:
            response = json.loads(line)
            if "code" in response:
                raise MeetingAIError(**response)
            if "error" in response:
                raise RuntimeError(response["error"])
            return decode_segments(response["segments"]), response["language"]
        except (KeyError, TypeError, ValueError) as exc:
            raise RuntimeError("Invalid ASR worker response") from exc


@contextmanager
def worker(model: str, device: str, *, smoke: bool = False):
    command = cuda.worker_command(
        ["smoke" if smoke else "infer", model, device, str(os.getpid())],
        allow_factory=True,
    )
    with subprocess.Popen(
        command,
        env=cuda.worker_env(allow_factory=True),
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
    ) as process:
        try:
            yield _Remote(process)
            try:
                process.stdin.close()
                status = process.wait(timeout=10)
            except (OSError, subprocess.TimeoutExpired) as exc:
                raise RuntimeError("ASR worker failed") from exc
            if status:
                raise RuntimeError(f"ASR worker exited with code {status}")
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
            # A native crash during a write can leave buffered input. Do not
            # let a second broken pipe on Popen.__exit__ hide the original error.
            with suppress(OSError):
                process.stdin.close()


def _shift(segment: Segment, offset_ms: int) -> Segment:
    def shifted(item):
        return replace(item, start_ms=item.start_ms + offset_ms, end_ms=item.end_ms + offset_ms)

    return replace(shifted(segment), words=[shifted(w) for w in segment.words])


def _checkpoint(path: Path, model: str, device: str, pcm_digest: str) -> AsrResult | None:
    data = store.read_json(path)
    if (
        data
        and data.get("model") == model
        and data.get("device") == device
        and data.pop("pcm_digest", None) == pcm_digest
    ):
        try:
            return AsrResult.from_dict(data)
        except (KeyError, TypeError, ValueError):
            pass
    return None


Alternate = Callable[[], tuple[int, np.ndarray] | None]


def _active_samples(pcm: np.ndarray) -> int:
    """Count 20 ms blocks above -50 dBFS. Audio activity is not proof of speech."""
    frames = pcm[: len(pcm) // 320 * 320].reshape(-1, 320)
    power = np.einsum("ij,ij->i", frames, frames) / 320
    return int(np.count_nonzero(power > 1e-5)) * 320


def _review_empty(engine, best, active, lang, alternate):
    _, pcm, offset, detected = best
    check = {
        "active_ms": active // 16,
        "alternate_track": None,
        "candidates": [],
        "outcome": "unavailable",
    }
    if not callable(getattr(engine, "review", None)):
        return check
    if alternate:
        try:
            other = alternate()
        except (OSError, RuntimeError, ValueError):
            other = None
        if other is not None:
            check["alternate_track"], pcm = other
            offset, detected = 0, ""
    language = detected if lang == "auto" and detected else lang
    try:
        hits = engine.review(pcm, lang=language)
    except (RuntimeError, OSError, ValueError, MeetingAIError):
        check["outcome"] = "failed"
        return check
    # A small diagnostic sample cannot stand in for a transcript. Keep it out of
    # downstream cue extraction, timeline actions and first-pass language claims.
    check["candidates"] = [
        {
            "start_ms": s.start_ms + offset,
            "end_ms": s.end_ms + offset,
            "text": s.text[:220],
            "low_confidence": True,
        }
        for s in hits[:4]
    ]
    check["outcome"] = "tentative" if hits else "unconfirmed"
    return check


def _run_chunks(
    chunks: Iterable[np.ndarray],
    model: str,
    device: str,
    lang: str,
    cache_key: str | None,
    engine: AsrEngine | None,
    alternate: Alternate | None = None,
) -> AsrResult:
    result = AsrResult([], "", model, device, precision(device))
    languages = []
    directory = config.home() / "stages" / "asr" / f"{cache_key}.chunks" if cache_key else None
    offset_samples = 0
    active = 0
    best = None
    with ExitStack() as stack:
        for index, pcm in enumerate(chunks):
            save_checkpoint = directory is not None and (index > 0 or len(pcm) >= CHUNK_SAMPLES)
            path = directory / f"{index:06d}.json" if save_checkpoint else None
            # A force-killed process cannot perform the final video validation. Bind
            # each resumable result to the decoded audio it actually saw.
            digest = hashlib.sha256(np.ascontiguousarray(pcm)).hexdigest() if path else ""
            chunk = _checkpoint(path, model, device, digest) if path else None
            if chunk is None:
                if engine is None:
                    engine = stack.enter_context(worker(model, device))
                segments, language = engine.transcribe(pcm, lang=lang)
                chunk = AsrResult(segments, language, model, device, result.compute_type)
                if path:
                    store.atomic_json(path, {**asdict(chunk), "pcm_digest": digest})
            if chunk.segments:
                best = None
                languages.extend(chunk.language.split("+"))
                result.segments.extend(
                    _shift(seg, offset_samples * 1000 // RATE) for seg in chunk.segments
                )
            elif not result.segments:
                activity = _active_samples(pcm)
                active += activity
                if activity and (best is None or activity > best[0]):
                    best = (activity, pcm, offset_samples // 16, chunk.language)
            offset_samples += len(pcm)
        # Fire at most once, after the entire first pass, including resumed chunks.
        if best is not None and active >= RATE and not result.segments:
            if engine is None:
                engine = stack.enter_context(worker(model, device))
            result.review = _review_empty(engine, best, active, lang, alternate)
    result.language = "+".join(dict.fromkeys(languages))
    return result


def transcribe_stream(
    chunk_factory: Callable[[], Iterator[np.ndarray]],
    *,
    model: str = "auto",
    lang: str = "auto",
    cache_key: str | None = None,
    engine: AsrEngine | None = None,
    alternate: Alternate | None = None,
) -> AsrResult:
    if engine is not None:
        return _run_chunks(
            chunk_factory(),
            "small" if model == "auto" else model,
            "cpu",
            lang,
            cache_key,
            engine,
            alternate,
        )
    name, device = resolve(model)
    try:
        return _run_chunks(chunk_factory(), name, device, lang, cache_key, None, alternate)
    except AudioDecodeError:
        raise
    except RuntimeError as exc:
        if device != "cuda":
            raise
        # Prefer the faster small CPU model if installed (or under a test factory),
        # otherwise reuse the already-installed model on CPU int8 so fallback works
        # out of the box without requiring a second download.
        fallback_model = (
            "small" if (os.environ.get("MEETINGAI_ASR_FACTORY") or installed("small")) else name
        )
        reason = f"CUDA failed ({exc}). Retrying on CPU with {fallback_model}/int8."
        print(reason, file=sys.stderr, flush=True)
    try:
        result = _run_chunks(
            chunk_factory(), fallback_model, "cpu", lang, cache_key, None, alternate
        )
    except MeetingAIError as exc:
        if exc.code == "model_missing":
            raise RuntimeError(f"{reason} {exc.message}") from exc
        raise
    result.fallback_reason = reason
    return result


def transcribe(
    pcm: np.ndarray | Callable[[], Iterator[np.ndarray]],
    *,
    model: str = "auto",
    lang: str = "auto",
    cache_key: str | None = None,
    engine: AsrEngine | None = None,
    alternate: Alternate | None = None,
) -> AsrResult:
    if callable(pcm):
        chunk_factory = pcm
    else:

        def chunk_factory() -> Iterator[np.ndarray]:
            for start in range(0, len(pcm), CHUNK_SAMPLES):
                yield pcm[start : start + CHUNK_SAMPLES]

    return transcribe_stream(
        chunk_factory,
        model=model,
        lang=lang,
        cache_key=cache_key,
        engine=engine,
        alternate=alternate,
    )
