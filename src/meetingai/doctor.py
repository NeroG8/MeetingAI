"""Environment diagnostics and the one explicit model-download entry point."""

import shutil
import sys

import numpy as np

from . import config, media, store
from .asr import cuda, engine
from .errors import MeetingAIError, translate_error

_SIZE_MB = {"large-v3-turbo": 1620, "small": 490, "base": 150, "tiny": 80}


def _report(ffmpeg: str, ffprobe: str, model: str, device: str, reason="", fix="") -> dict:
    return {
        "status": "SETUP NEEDED" if fix else "READY" if device == "cuda" else "READY (CPU)",
        "model": model,
        "device": device,
        "compute_type": engine.precision(device),
        "ffmpeg": ffmpeg,
        "ffprobe": ffprobe,
        "fallback_reason": reason,
        "fix": fix,
    }


def doctor() -> dict:
    ffmpeg = ffprobe = model = reason = fix = ""
    device = "cpu"
    try:
        ffmpeg = media.find_tool("ffmpeg")
        ffprobe = media.find_tool("ffprobe")
        model, device = engine.resolve("auto")
        if device == "cuda" and not cuda.available():
            device, model = "cpu", "small"
            reason = "CUDA unavailable."
            if not engine.installed(model):
                fix = "meetingai setup --device cpu --model small"
    except MeetingAIError as exc:
        fix = exc.fix or "meetingai setup"
    return _report(ffmpeg, ffprobe, model, device, reason, fix)


def _download(model: str) -> None:
    if engine.installed(model):
        return
    root = engine.model_path(model)
    root.mkdir(exist_ok=True, parents=True)
    free_mb = shutil.disk_usage(root).free // 1_000_000
    print(
        f"Downloading {model} (~{_SIZE_MB[model]} MB). Free disk space: {free_mb} MB.",
        file=sys.stderr,
        flush=True,
    )
    owner = "mobiuslabsgmbh" if model == "large-v3-turbo" else "Systran"
    # Different files finish in arbitrary order. A canceled download must never
    # look installed just because the three core files happened to finish first.
    marker = root / ".installing"
    store.atomic_write(marker, b"")
    try:
        # Hub's local_dir retains partial downloads across setup interruptions.
        from huggingface_hub import snapshot_download
        from tqdm.auto import tqdm

        class DownloadProgress(tqdm):
            def __init__(self, *args, **kwargs):
                if not sys.stderr.isatty():
                    kwargs["disable"] = True
                super().__init__(*args, **kwargs)

        snapshot_download(
            f"{owner}/faster-whisper-{model}",
            local_dir=str(root),
            tqdm_class=DownloadProgress,
            allow_patterns=[
                "model.bin",
                "config.json",
                "preprocessor_config.json",
                "tokenizer.json",
                "vocabulary.*",
            ],
        )
        if not engine.model_files_present(model):
            raise RuntimeError("Incomplete model")
        store.atomic_json(
            root / store.MODEL_OWNER_FILE,
            {"managed_by": "meetingai", "model": model},
        )
        marker.unlink(missing_ok=True)
    except Exception as exc:
        error = translate_error(exc)
        if error.code in {"permission_denied", "disk_full"}:
            raise error from exc
        raise MeetingAIError(
            "setup_needed",
            f"Could not download {model}.",
            "Check the connection or HF_ENDPOINT and rerun meetingai setup to resume.",
        ) from exc


def _smoke(model: str, device: str) -> None:
    print(f"Testing {model} on {device}...", file=sys.stderr, flush=True)
    with engine.worker(model, device, smoke=True) as remote:
        # VAD is off for this check so silence still exercises the decoder.
        remote.transcribe(np.zeros(engine.RATE, np.float32), lang="en", prompt="")


def setup(*, model: str = "auto", device: str = "auto", no_smoke: bool = False) -> dict:
    ffmpeg = media.find_tool("ffmpeg")
    ffprobe = media.find_tool("ffprobe")
    reason = ""
    if device != "cpu":
        if cuda.available():
            device = "cuda"
        else:
            if device == "cuda":
                reason = "CUDA unavailable. Switching to CPU small/int8."
                print(reason, file=sys.stderr)
                model = "small"
            device = "cpu"
    if model == "auto":
        model = "large-v3-turbo" if device == "cuda" else "small"
    while True:
        _download(model)
        if no_smoke:
            break
        try:
            _smoke(model, device)
            break
        except RuntimeError as exc:
            if device == "cpu":
                raise MeetingAIError(
                    "setup_needed", f"CPU self-test failed: {exc}.", "Check the model installation."
                ) from exc
            reason = f"CUDA self-test failed ({exc}). Switching to CPU small/int8."
            print(reason, file=sys.stderr, flush=True)
            model, device = "small", "cpu"
    store.atomic_json(
        config.home() / "models" / "default.json",
        {"managed_by": "meetingai", "model": model, "device": device},
    )
    return _report(ffmpeg, ffprobe, model, device, reason)
