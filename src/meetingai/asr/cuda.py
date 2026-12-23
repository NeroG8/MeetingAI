"""Locate wheel-provided NVIDIA libraries before importing native extensions."""

import os
import site
import subprocess
import sys
from pathlib import Path


def library_dirs() -> list[Path]:
    if sys.platform == "darwin":
        return []
    roots = list(site.getsitepackages())
    if site.ENABLE_USER_SITE:
        roots.append(site.getusersitepackages())
    roots.extend(p for p in sys.path if Path(p).name in {"site-packages", "dist-packages"})
    leaf = "bin" if os.name == "nt" else "lib"
    paths = []
    for root in dict.fromkeys(roots):
        for package in ("cublas", "cudnn", "cuda_nvrtc", "cuda_runtime"):
            path = Path(root) / "nvidia" / package / leaf
            if path.is_dir():
                paths.append(path.resolve())
    return paths


# Import only the C built-in `sys` first and strip relative cwd entries before
# importing `os` or `runpy`, so Python 3.10 (without PYTHONSAFEPATH) cannot
# execute project-local `os.py`, `runpy.py`, or `ctranslate2.py`.
_ISOLATED_MODULE = (
    "import sys; "
    "sys.path[:] = [p for p in sys.path if p not in ('', '.', './', '.\\\\')]; "
    "import os, runpy; "
    "cwd = os.path.realpath(os.getcwd()); "
    "sys.path[:] = [p for p in sys.path if os.path.realpath(p) != cwd]; "
    "sys.argv = ['meetingai.asr.worker', *sys.argv[1:]]; "
    "runpy.run_module('meetingai.asr.worker', run_name='__main__')"
)


def worker_command(args: list[str], *, allow_factory: bool = False) -> list[str]:
    """Launch the worker isolated from the caller's cwd unless a factory was opted into."""
    if allow_factory and os.environ.get("MEETINGAI_ASR_FACTORY"):
        return [sys.executable, "-m", "meetingai.asr.worker", *args]
    return [sys.executable, "-c", _ISOLATED_MODULE, *args]


def worker_env(*, allow_factory: bool = False) -> dict[str, str]:
    env = os.environ.copy()
    env.update(HF_HUB_OFFLINE="1", HF_HUB_DISABLE_TELEMETRY="1", PYTHONUTF8="1")
    if not (allow_factory and env.get("MEETINGAI_ASR_FACTORY")):
        env["PYTHONSAFEPATH"] = "1"
        env.pop("PYTHONPATH", None)
        env.pop("MEETINGAI_ASR_FACTORY", None)
    paths = [str(p) for p in library_dirs()]
    if paths:
        key = "PATH" if os.name == "nt" else "LD_LIBRARY_PATH"
        if env.get(key):
            paths.append(env[key])
        env[key] = os.pathsep.join(paths)
    return env


def register_dlls() -> list:
    """The caller keeps these directory handles alive for the worker's lifetime."""
    return [os.add_dll_directory(p) for p in library_dirs()] if os.name == "nt" else []


def available() -> bool:
    if sys.platform == "darwin":
        return False
    try:
        probe = subprocess.run(
            worker_command(["probe"], allow_factory=False),
            check=False,
            env=worker_env(allow_factory=False),
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=15,
        )
        return probe.returncode == 0
    except (OSError, subprocess.TimeoutExpired):
        return False
