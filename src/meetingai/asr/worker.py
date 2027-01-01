"""Short-lived inference process. Input is framed float32 PCM, output is JSON lines."""

from __future__ import annotations

import importlib
import json
import os
import re
import sys
import threading
import time
from collections import Counter
from dataclasses import asdict

import numpy as np

from ..errors import MeetingAIError
from ..models import Segment, Word
from . import cuda
from .engine import RATE, installed, missing_model, model_path, precision
from .repetition import review_loops

MAX_NEW_TOKENS = 352


def _watch_parent(pid: int) -> None:
    # Also reap a worker whose parent was killed without executing its finally block.
    if os.name == "nt":
        import _winapi

        try:
            parent = _winapi.OpenProcess(_winapi.SYNCHRONIZE, False, pid)
            _winapi.WaitForSingleObject(parent, _winapi.INFINITE)
        except OSError:
            pass
    else:
        while os.getppid() == pid:
            time.sleep(0.2)
    os._exit(1)


def detect_language(model, pcm: np.ndarray) -> str | None:
    """Vote across up to three voiced windows instead of trusting the opening."""
    step = RATE // 4
    blocks = pcm[: len(pcm) // step * step].reshape(-1, step)
    active = np.flatnonzero(np.mean(blocks**2, axis=1) > 1e-6)
    if not active.size:
        return None
    votes = Counter()
    width = min(10 * RATE, max(3 * RATE, len(pcm) // 3))
    previous = -width
    for centers in np.array_split(active, min(3, len(active))):
        start = max(0, min(len(pcm) - width, int(centers[len(centers) // 2]) * step - width // 2))
        if start - previous < width // 2:
            continue
        previous = start
        _, _, probabilities = model.detect_language(audio=pcm[start : start + width])
        votes.update(dict(probabilities))
    # English UI vocabulary can dominate a mixed-language opening.
    if votes["zh"] >= 0.25 * sum(votes.values()):
        return "zh"
    return votes.most_common(1)[0][0]


def _segment(raw, pcm: np.ndarray) -> Segment | None:
    def ms(seconds: float) -> int:
        return max(0, min(len(pcm) // 16, int(seconds * 1000)))

    start, end = ms(raw.start), ms(raw.end)
    text = raw.text.strip()
    if not text or end <= start or (raw.no_speech_prob > 0.6 and raw.avg_logprob < -1):
        return None
    if np.max(np.abs(pcm[start * 16 : end * 16])) < 0.001:
        return None
    words = [Word(ms(w.start), ms(w.end), w.word) for w in raw.words or []]
    low = raw.avg_logprob < -0.8 or raw.no_speech_prob > 0.45 or raw.compression_ratio > 2.4
    return Segment(start, end, text, words, low_confidence=bool(low))


class Whisper:
    def __init__(self, model: str, device: str, smoke: bool):
        if not installed(model):
            raise missing_model(model)
        from faster_whisper import BatchedInferencePipeline, WhisperModel

        self.model = WhisperModel(
            str(model_path(model)),
            device=device,
            compute_type=precision(device),
            local_files_only=True,
        )
        self.pipeline = BatchedInferencePipeline(model=self.model)
        self.batch_size = 16 if device == "cuda" else 4
        self.smoke = smoke

    def transcribe(self, pcm: np.ndarray, *, lang: str) -> tuple[list[Segment], str]:
        if lang == "auto":
            lang = detect_language(self.model, pcm)
            if not lang:
                return [], ""
        if lang not in self.model.supported_languages:
            raise MeetingAIError("invalid_args", f"Unsupported language: {lang}.")
        raw, info = self.pipeline.transcribe(
            pcm,
            language=lang,
            task="transcribe",
            batch_size=self.batch_size,
            chunk_length=15,
            beam_size=1,
            vad_filter=not self.smoke,
            word_timestamps=True,
            max_new_tokens=MAX_NEW_TOKENS,
        )
        segments = [item for s in raw if (item := _segment(s, pcm))]
        if not self.smoke:
            segments = review_loops(segments, pcm, lambda clip: self._retry(clip, lang))
        language = info.language
        if language in ("en", "zh"):
            text = " ".join(s.text for s in segments)
            if re.search(r"[\u4e00-\u9fff]", text) and re.search("[A-Za-z]{2,}", text):
                language = "zh+en"
        return segments, language

    def _retry(self, pcm: np.ndarray, lang: str) -> list[Segment]:
        raw, _ = self.pipeline.transcribe(
            pcm,
            language=lang,
            task="transcribe",
            batch_size=1,
            chunk_length=30,
            clip_timestamps=[{"start": 0, "end": len(pcm) / RATE}],
            beam_size=3,
            vad_filter=False,
            word_timestamps=True,
            max_new_tokens=MAX_NEW_TOKENS,
        )
        return [item for s in raw if (item := _segment(s, pcm))]

    def review(self, pcm: np.ndarray, *, lang: str) -> list[Segment]:
        from .recovery import probe_speech

        if lang == "auto":
            lang = detect_language(self.model, pcm)
        if not lang or lang not in self.model.supported_languages:
            return []
        return probe_speech(self, pcm, lang=lang)


def _engine(model: str, device: str, smoke: bool):
    factory = os.environ.get("MEETINGAI_ASR_FACTORY")
    if factory:
        module, name = factory.split(":")
        constructor = getattr(importlib.import_module(module), name)
        return constructor(model=model, device=device, compute_type=precision(device))
    return Whisper(model, device, smoke)


def main() -> int:
    mode = sys.argv[1]
    if mode == "voice":
        from faster_whisper.vad import get_speech_timestamps

        scores = []
        while raw := sys.stdin.buffer.read(4):
            n = int.from_bytes(raw, "little")
            if n > RATE * 40:
                return 2
            pcm = (
                np.frombuffer(sys.stdin.buffer.read(n * 2), dtype="<i2").astype(np.float32) / 32768
            )
            spans = get_speech_timestamps(
                pcm, min_speech_duration_ms=160, min_silence_duration_ms=200, speech_pad_ms=0
            )
            scores.append(sum(s["end"] - s["start"] for s in spans))
        print(json.dumps(scores))
        return 0
    if mode != "probe":
        model, device, parent = sys.argv[2:]
        parents = {int(parent)}
        if os.name == "nt":
            # A Windows venv may place a redirector between the CLI and Python.
            parents.add(os.getppid())
        for pid in parents:
            threading.Thread(target=_watch_parent, args=(pid,), daemon=True).start()
    _dll_handles = cuda.register_dlls()
    if mode == "probe":
        import ctranslate2

        return int(ctranslate2.get_cuda_device_count() == 0)

    engine = None
    output = sys.stdout.buffer
    sys.stdout = sys.stderr
    for line in sys.stdin.buffer:
        try:
            header = json.loads(line)
            block = sys.stdin.buffer.read(header["samples"] * 4)
            if len(block) != header["samples"] * 4:
                return 1
            if engine is None:
                engine = _engine(model, device, mode == "smoke")
            pcm = np.frombuffer(block, dtype=np.float32)
            if header.get("review"):
                review = getattr(engine, "review", None)
                segments = review(pcm, lang=header["lang"]) if review else []
                language = ""
            else:
                segments, language = engine.transcribe(pcm, lang=header["lang"])
            response = {"segments": [asdict(s) for s in segments], "language": language}
        except MeetingAIError as exc:
            response = {"code": exc.code, "message": exc.message, "fix": exc.fix}
        except (ImportError, RuntimeError, OSError, ValueError) as exc:
            response = {"error": f"ASR inference failed ({type(exc).__name__})"}
        output.write(json.dumps(response).encode("ascii") + b"\n")
        output.flush()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
