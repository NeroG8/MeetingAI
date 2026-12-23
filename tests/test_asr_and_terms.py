import json
import os
import socket
import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from meetingai import config, doctor
from meetingai.asr import cuda, engine, terms, worker
from meetingai.errors import MeetingAIError
from meetingai.models import Segment, Word


def test_terms_are_whole_prioritized_and_bounded():
    project = Path(".meetingai")
    project.mkdir()
    (project / "terms.txt").write_text("Zustand\nuseEffect\n项目", encoding="utf-8-sig")
    assert (
        terms.parse_terms('"useEffect, API; SDK，入口"')
        == "useEffect, API, SDK, 入口, Zustand, 项目"
    )
    prompt = terms.parse_terms("x" * 5000 + "," + ";".join(f"术语{i}" for i in range(5000)))
    assert prompt.startswith("术语0, 术语1")
    assert len(prompt) <= 120 and len(prompt.encode()) <= 80
    assert terms.MAX_NEW_TOKENS + terms.MAX_PROMPT_TOKENS + 8 < 448


@pytest.fixture
def crashing_cuda(tmp_path, monkeypatch):
    # Run an actual subprocess. os._exit skips all Python exception handlers and cleanup.
    (tmp_path / "stub_asr.py").write_text(
        """
import os
from pathlib import Path
from meetingai.models import Segment, Word

class Fake:
    def __init__(self, *, model, device, compute_type):
        assert os.environ.get("HF_HUB_OFFLINE") == "1"
        with Path("workers.log").open("a", encoding="utf-8") as fh:
            print(model, device, compute_type, os.getpid(), file=fh)
        if device == "cuda" or os.getenv("FAIL_CPU"):
            os._exit(79)

    def transcribe(self, pcm, *, lang, prompt):
        assert pcm.dtype.name == "float32"
        return [Segment(20, 300, "test", [Word(20, 300, "test")])], "en"
""",
        encoding="utf-8",
    )
    monkeypatch.setenv("MEETINGAI_ASR_FACTORY", "stub_asr:Fake")
    monkeypatch.setattr(cuda, "available", lambda: True)
    monkeypatch.delenv("FAIL_CPU", raising=False)
    return tmp_path / "workers.log"


def test_killed_cuda_worker_falls_back_without_poisoning_chunks(crashing_cuda):
    pcm = np.ones(engine.CHUNK_SAMPLES + engine.RATE, dtype=np.float32)
    result = engine.transcribe(pcm, cache_key="restart")
    calls = crashing_cuda.read_text().splitlines()
    assert len(calls) == 2 and calls[0].startswith("large-v3-turbo cuda float16 ")
    assert calls[1].startswith("small cpu int8 ") and calls[1].split()[-1] != calls[0].split()[-1]
    assert result.device == "cpu" and result.model == "small"
    assert "79" in result.fallback_reason and result.language == "en"
    assert result.segments[-1].words[0].start_ms == 120_020
    checkpoints = list((config.home() / "stages" / "asr" / "restart.chunks").iterdir())
    assert len(checkpoints) == 2
    assert all(json.loads(p.read_bytes())["device"] == "cpu" for p in checkpoints)


def test_worker_is_reaped_on_parent_exception(crashing_cuda):
    with pytest.raises(KeyboardInterrupt), engine.worker("small", "cpu") as remote:
        remote.transcribe(np.ones(engine.RATE), lang="en", prompt="")
        raise KeyboardInterrupt
    assert remote.process.poll() is not None


def test_worker_crash_before_reading_pcm(crashing_cuda, monkeypatch):
    popen = engine.subprocess.Popen

    def early_exit(command, **kwargs):
        if "cuda" in command:
            command = [sys.executable, "-c", "import os; os._exit(79)"]
        return popen(command, **kwargs)

    monkeypatch.setattr(engine.subprocess, "Popen", early_exit)
    result = engine.transcribe(np.zeros(engine.CHUNK_SAMPLES, np.float32))
    assert result.device == "cpu" and result.fallback_reason


def test_checkpoint_resume_only_replays_unfinished_chunks():
    sizes = []

    class Interrupted:
        def transcribe(self, pcm, *, lang, prompt):
            sizes.append(len(pcm))
            if len(sizes) == 2:
                raise KeyboardInterrupt
            return [Segment(0, 30, prompt, [Word(0, 30, prompt)])], "zh"

    pcm = np.zeros(241 * engine.RATE, dtype=np.float32)
    options = {"cache_key": "resume", "engine": Interrupted(), "prompt": "继续"}
    with pytest.raises(KeyboardInterrupt):
        engine.transcribe(pcm, **options)
    assert len(list(config.home().rglob("*.json"))) == 1
    result = engine.transcribe(pcm, **options)
    assert sizes == [engine.CHUNK_SAMPLES] * 3 + [engine.RATE]
    assert [s.words[0].start_ms for s in result.segments] == [0, 120_000, 240_000]
    assert all(s.text == "继续" for s in result.segments)
    assert engine.transcribe(pcm, **options) == result and len(sizes) == 4


def test_offline_brief_requires_model_before_worker_or_network(cli, make_video, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("Offline brief attempted to load or download a missing model")

    video = make_video(audio=True)
    monkeypatch.setattr(socket.socket, "connect", forbidden)
    monkeypatch.setattr(doctor, "_download", forbidden)
    monkeypatch.setattr(engine, "worker", forbidden)
    monkeypatch.setattr("meetingai.scan.scan_video", forbidden)
    monkeypatch.setattr("meetingai.media.decode_audio", forbidden)
    code, out, _ = cli("brief", video, "--json")
    assert code == 3 and out.isascii() and len(out.splitlines()) == 1
    data = json.loads(out)
    assert data["ok"] is False and data["error"]["code"] == "model_missing"
    assert data["error"]["fix"] == "meetingai setup"


@pytest.mark.parametrize("cpu_fails", [False, True])
def test_crash_status_and_stage_publication(make_video, crashing_cuda, monkeypatch, cpu_fails):
    from meetingai.pipeline import run_brief

    if cpu_fails:
        monkeypatch.setenv("FAIL_CPU", "1")
    result = run_brief(make_video(audio=True))
    stages = list((config.home() / "stages" / "asr").glob("*.json"))
    if cpu_fails:
        assert result.status == "partial" and result.speech.startswith("failed (")
        assert not stages
    else:
        assert result.status == "complete" and result.speech == "en"
        data = json.loads(stages[0].read_bytes())["result"]
        assert data["device"] == "cpu" and data["fallback_reason"]


def _fake_download(repo, *, local_dir, allow_patterns, tqdm_class):
    assert repo in {
        "mobiuslabsgmbh/faster-whisper-large-v3-turbo",
        "Systran/faster-whisper-small",
        "Systran/faster-whisper-tiny",
        "Systran/faster-whisper-base",
    }
    for name in ["model.bin", "config.json", "tokenizer.json"]:
        assert name in allow_patterns
        (Path(local_dir) / name).write_bytes(b"{}")


def test_setup_smoke_falls_back_and_remembers_cpu(crashing_cuda, monkeypatch, capsys):
    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=_fake_download)
    )
    result = doctor.setup()
    stderr = capsys.readouterr().err
    assert "Free disk space" in stderr and "CUDA self-test failed" in stderr
    assert result["status"] == "READY (CPU)" and result["model"] == "small"
    assert result["fallback_reason"] and doctor.doctor()["device"] == "cpu"
    assert len(crashing_cuda.read_text().splitlines()) == 2
    doctor.setup(model="tiny", device="cpu", no_smoke=True)
    assert len(crashing_cuda.read_text().splitlines()) == 2
    assert doctor.doctor()["model"] == "tiny"


def test_setup_download_failure_message(monkeypatch):
    def disconnected(*args, **kwargs):
        raise RuntimeError

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=disconnected)
    )
    with pytest.raises(MeetingAIError) as caught:
        doctor.setup(device="cpu")
    assert caught.value.code == "setup_needed" and "HF_ENDPOINT" in caught.value.fix


def test_setup_retries_incomplete_snapshot_in_same_directory(monkeypatch):
    paths = []

    def interrupted(*args, **kwargs):
        paths.append(kwargs["local_dir"])
        _fake_download(*args, **kwargs)
        if len(paths) == 1:
            raise KeyboardInterrupt

    monkeypatch.setitem(
        sys.modules, "huggingface_hub", SimpleNamespace(snapshot_download=interrupted)
    )
    with pytest.raises(KeyboardInterrupt):
        doctor.setup(model="base", device="cpu", no_smoke=True)
    assert not engine.installed("base")
    doctor.setup(model="base", device="cpu", no_smoke=True)
    assert paths[0] == paths[1] and engine.installed("base")


@pytest.mark.parametrize("device,batch_size", [("cpu", 4), ("cuda", 16)])
def test_local_only_batched_inference_and_language_vote(monkeypatch, device, batch_size):
    options = {}
    windows = []

    class Model:
        supported_languages = ("zh", "en")

        def __init__(self, path, **kwargs):
            options.update(kwargs)
            self.hf_tokenizer = SimpleNamespace(encode=lambda s, **kw: SimpleNamespace(ids=list(s)))

        def detect_language(self, audio):
            windows.append(len(audio))
            zh = 0.95 if len(windows) == 2 else 0.05
            return None, None, [("zh", zh), ("en", 1 - zh)]

    class Batch:
        def __init__(self, model):
            assert isinstance(model, Model)

        def transcribe(self, pcm, **kwargs):
            options.update(kwargs)
            raw = {
                "words": [],
                "no_speech_prob": 0.1,
                "avg_logprob": -0.9,
                "compression_ratio": 1.2,
            }
            return [
                SimpleNamespace(start=0, end=1, text="silent hallucination", **raw),
                SimpleNamespace(start=2, end=3, text="你好 API", **raw),
            ], SimpleNamespace(language="zh")

    mock = SimpleNamespace(WhisperModel=Model, BatchedInferencePipeline=Batch)
    monkeypatch.setitem(sys.modules, "faster_whisper", mock)
    monkeypatch.setattr(worker, "installed", lambda name: True)
    pcm = np.zeros(engine.RATE * 40, np.float32)
    whisper = worker.Whisper("small", device, smoke=False)
    assert whisper.transcribe(pcm, lang="auto", prompt="")[0] == []
    pcm[engine.RATE * 2 :] = 0.1
    segments, language = whisper.transcribe(pcm, lang="auto", prompt="z" * 1000)
    assert language == "zh+en" and len(windows) == 3
    assert segments == [Segment(2000, 3000, "你好 API", low_confidence=True)]
    assert options["local_files_only"] and options["language"] == "zh"
    assert options["batch_size"] == batch_size and options["beam_size"] == 1
    assert options["chunk_length"] == 15 and options["word_timestamps"] and options["vad_filter"]
    assert "hotwords" not in options and len(options["initial_prompt"]) <= 80
    assert options["max_new_tokens"] == terms.MAX_NEW_TOKENS


def test_cuda_library_paths_are_child_only(tmp_path, monkeypatch):
    if sys.platform == "darwin":
        assert not cuda.library_dirs()
        return
    key, leaf = ("PATH", "bin") if os.name == "nt" else ("LD_LIBRARY_PATH", "lib")
    original = os.environ.get(key)
    libs = [
        tmp_path / "nvidia" / n / leaf for n in ("cudnn", "cublas", "cuda_runtime", "cuda_nvrtc")
    ]
    for path in libs:
        path.mkdir(parents=True)
    monkeypatch.setattr(cuda.site, "getsitepackages", lambda: [str(tmp_path)])
    env = cuda.worker_env()
    assert os.environ.get(key) == original and env["HF_HUB_OFFLINE"] == "1"
    assert set(map(str, libs)).issubset(env[key].split(os.pathsep))
