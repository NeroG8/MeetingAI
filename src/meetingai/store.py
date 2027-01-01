"""Content-addressed stages and atomically published runs."""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import shutil
import stat
import sys
import tempfile
import time
from contextlib import contextmanager
from pathlib import Path

from .config import home
from .errors import MeetingAIError

MIB = 1024 * 1024
MAX_BYTES = 5_000_000_000
MAX_AGE = 14 * 86400
RUN_ID = re.compile("[0-9a-f]{8}")
PRIVATE_ID = re.compile("p-[0-9a-f]{16}")
STAGE_KEY = re.compile("[0-9a-f]{24}-[0-9a-f]{16}")


PENDING_DIR = re.compile(r"\.pending-([0-9a-f]{24})-[A-Za-z0-9_-]+")
MODEL_OWNER_FILE = ".meetingai-owned"


def fingerprint(path: Path) -> str:
    """Hash size and full file content in streaming chunks to prevent cache collisions."""
    with path.open("rb") as stream:
        size = os.fstat(stream.fileno()).st_size
        digest = hashlib.sha256(size.to_bytes(8, "big"))
        while chunk := stream.read(4 * MIB):
            digest.update(chunk)
        return digest.hexdigest()


def cache_key(*parts) -> str:
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode("ascii")).hexdigest()


def stage_key(video_hash: str, *parts) -> str:
    # The prefix lets clear --all also lock orphan stages from interrupted runs.
    return video_hash[:24] + "-" + cache_key(video_hash, *parts)[:16]


def atomic_write(path: Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as temp:
        pending = Path(temp.name)
        try:
            temp.write(data)
            temp.close()
            os.replace(pending, path)
        finally:
            temp.close()
            pending.unlink(missing_ok=True)


def atomic_json(path: Path, data: dict) -> None:
    atomic_write(path, json.dumps(data, ensure_ascii=False, allow_nan=False).encode("utf-8"))


def read_json(path: Path) -> dict | None:
    try:
        data = json.loads(path.read_bytes())
    except (FileNotFoundError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _try_lock(stream) -> bool:
    try:
        if os.name == "nt":
            import msvcrt

            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl

            fcntl.flock(stream, fcntl.LOCK_EX | fcntl.LOCK_NB)
        return True
    except OSError as exc:
        if exc.errno in (errno.EACCES, errno.EAGAIN, errno.EDEADLK):
            return False
        raise


@contextmanager
def video_lock(fingerprint: str, *, wait: bool = True):
    if not re.fullmatch("[0-9a-f]{24,64}", fingerprint):
        raise MeetingAIError("invalid_args", "Invalid video fingerprint.")
    guard = home() / "locks" / f"{fingerprint[:24]}.lock"
    guard.parent.mkdir(parents=True, exist_ok=True)
    # Keep the guard inode stable. A dead process automatically loses its OS
    # lock, so stale PID metadata is harmless even after a reboot or PID reuse.
    with guard.open("a+b") as stream:
        announced = False
        while not _try_lock(stream):
            if not wait:
                yield False
                return
            if not announced:
                print(
                    "Another process is already working on this video. Waiting...",
                    file=sys.stderr,
                    flush=True,
                )
                announced = True
            time.sleep(0.1)
        owner = guard.with_suffix(".json")
        atomic_json(owner, {"pid": os.getpid(), "timestamp": time.time()})
        try:
            yield True
        finally:
            owner.unlink(missing_ok=True)


def runs_dir(out: Path | None = None) -> Path:
    base = Path(out).expanduser().resolve() if out else home()
    runs = base / "runs"
    if out and not (runs / ".gitignore").exists():
        atomic_write(runs / ".gitignore", b"*\n")
    return runs


def private_dir(out: Path | None = None) -> Path:
    """Private outputs have no global index and are never subject to auto-pruning."""
    parent = Path(out).expanduser().resolve() if out else home()
    root = parent / "private"
    if not _direct_child(root):
        raise MeetingAIError("invalid_args", "The private output directory must not be redirected.")
    return root


@contextmanager
def run_lock(run: Path, manifest: dict, *, wait: bool = True):
    """Coordinate private look/clear without recording the video fingerprint or PID."""
    if not manifest.get("sensitive"):
        with video_lock(manifest["fingerprint"], wait=wait) as locked:
            yield locked
        return
    if not PRIVATE_ID.fullmatch(run.name) or run.name != manifest.get("run_id"):
        raise MeetingAIError("invalid_args", "Invalid private run ID.")
    # Keep the lock outside the deletable run (Windows disallows deleting open files).
    # No per-run data is written. Only private look/clear operations use this lock.
    guard = run.parent / ".meetingai-private.lock"
    if not _direct_child(guard):
        raise MeetingAIError("invalid_args", "Invalid private lock path.")
    with guard.open("a+b") as stream:
        while not _try_lock(stream):
            if not wait:
                yield False
                return
            time.sleep(0.1)
        yield True


def resolve_run(run_or_dir: str) -> Path:
    if PRIVATE_ID.fullmatch(run_or_dir):
        path = private_dir() / run_or_dir
    else:
        path = runs_dir() / run_or_dir if RUN_ID.fullmatch(run_or_dir) else Path(run_or_dir)
    if not (path / "manifest.json").is_file():
        raise MeetingAIError(
            "target_not_found", f"Run not found: {run_or_dir}", "meetingai cache list"
        )
    return path.resolve()


@contextmanager
def publish(directory: Path, fingerprint: str | None = None):
    directory.parent.mkdir(parents=True, exist_ok=True)
    prefix = f".pending-{fingerprint[:24]}-" if fingerprint else ".pending-"
    staging = Path(tempfile.mkdtemp(prefix=prefix, dir=directory.parent))
    try:
        yield staging
        os.replace(staging, directory)
    finally:
        if staging.exists():
            shutil.rmtree(staging)


def _direct_child(path: Path) -> bool:
    # Avoid traversing symlinks or Windows junctions while reclaiming space.
    return path.resolve() == path.absolute()


def _clear_private(run_id: str) -> dict:
    """Accept exactly one owned private run ID, never a path or a wildcard."""
    run = private_dir() / run_id
    marker = run / "manifest.json"
    if not run.is_dir() or not _direct_child(run) or not _direct_child(marker):
        raise MeetingAIError("target_not_found", f"Private run not found: {run_id}")
    manifest = read_json(marker)
    if (
        not manifest
        or manifest.get("sensitive") is not True
        or manifest.get("managed") is not False
        or manifest.get("run_id") != run_id
        or manifest.get("run_dir") != str(run)
    ):
        raise MeetingAIError("target_not_found", f"Private run not found: {run_id}")
    with run_lock(run, manifest, wait=False) as locked:
        if not locked:
            return {"removed": [], "skipped": [run_id], "models_cleared": False}
        if not _direct_child(run) or not _direct_child(marker) or read_json(marker) != manifest:
            raise MeetingAIError("target_not_found", f"Private run changed: {run_id}")
        shutil.rmtree(run)
    return {"removed": [run_id], "skipped": [], "models_cleared": False}


def _size(path: Path) -> int:
    """Use directory metadata once per entry. Never descend into links or junctions."""
    total = 0
    pending = [os.fspath(path)]
    while pending:
        try:
            with os.scandir(pending.pop()) as entries:
                for entry in entries:
                    try:
                        info = entry.stat(follow_symlinks=False)
                    except FileNotFoundError:
                        continue  # Concurrent look or cache clear.
                    if getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
                        continue
                    if stat.S_ISDIR(info.st_mode):
                        pending.append(entry.path)
                    elif stat.S_ISREG(info.st_mode):
                        total += info.st_size
        except FileNotFoundError:
            continue
    return total


def list_runs() -> list[dict]:
    rows = []
    root = runs_dir()
    if not root.is_dir() or not _direct_child(root):
        return rows
    for directory in root.iterdir():
        if (
            not RUN_ID.fullmatch(directory.name)
            or not directory.is_dir()
            or not _direct_child(directory)
        ):
            continue
        try:
            manifest = read_json(directory / "manifest.json")
            if not manifest or manifest.get("run_id") != directory.name:
                continue
            if not re.fullmatch("[0-9a-f]{64}", manifest.get("fingerprint", "")):
                continue
            raw_stage_keys = manifest.get("stage_keys")
            stage_keys = (
                {k: v for k, v in raw_stage_keys.items() if isinstance(v, str)}
                if isinstance(raw_stage_keys, dict)
                else {}
            )
            rows.append(
                {
                    "run_id": directory.name,
                    "fingerprint": manifest["fingerprint"],
                    "path": str(directory),
                    "video": manifest["video"]["path"],
                    "bytes": _size(directory),
                    "modified": directory.stat().st_mtime,
                    "managed": manifest.get("managed", True),
                    "stage_keys": stage_keys,
                }
            )
        except (FileNotFoundError, KeyError, TypeError):
            continue
    return sorted(rows, key=lambda row: row["modified"])


def _remove_stage(path: Path) -> None:
    if _direct_child(path):
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)


OWNED_MODEL_DIRS = ("large-v3-turbo", "small", "base", "tiny")


def _active_stage_keys_for_fp(fp24: str) -> set[str]:
    """Re-read surviving run manifests inside the video lock to avoid TOCTOU deletion."""
    keys: set[str] = set()
    root = runs_dir()
    if not root.is_dir() or not _direct_child(root):
        return keys
    # A reference check needs no recursive JPEG size walk through every other run.
    for run in root.iterdir():
        if not RUN_ID.fullmatch(run.name) or not run.is_dir() or not _direct_child(run):
            continue
        data = read_json(run / "manifest.json") or {}
        stages = data.get("stage_keys")
        if (
            data.get("run_id") == run.name
            and str(data.get("fingerprint", "")).startswith(fp24)
            and isinstance(stages, dict)
        ):
            keys.update(k for k in stages.values() if isinstance(k, str))
    return keys


def _clear_orphans(protected: set[str], *, older_than: int | None = None) -> None:
    for name in ("scan", "asr"):
        root = home() / "stages" / name
        if not root.is_dir() or not _direct_child(root):
            continue
        for path in root.iterdir():
            if path.suffix not in (".json", ".chunks") or not STAGE_KEY.fullmatch(path.stem):
                continue
            if path.stem in protected:
                continue
            # Do not acquire locks or enumerate every run for a fresh checkpoint.
            # Repeat the age check inside the lock if cleanup is actually due.
            if older_than is not None:
                try:
                    if time.time() - path.stat().st_mtime <= older_than:
                        continue
                except FileNotFoundError:
                    continue
            fp24 = path.stem[:24]
            with video_lock(fp24, wait=False) as locked:
                if not locked:
                    continue
                if path.stem in _active_stage_keys_for_fp(fp24):
                    continue
                if older_than is not None:
                    try:
                        if time.time() - path.stat().st_mtime <= older_than:
                            continue
                    except FileNotFoundError:
                        continue
                _remove_stage(path)


def _clear_owned_models() -> bool:
    """Remove only MeetingAI-owned Whisper installs (verified by ownership marker)."""
    models = home() / "models"
    if not models.is_dir() or not _direct_child(models):
        return False
    cleared = False
    for name in OWNED_MODEL_DIRS:
        target = models / name
        if not target.is_dir() or not _direct_child(target):
            continue
        # An in-progress marker is neither ownership proof nor permission to race setup.
        marker = target / MODEL_OWNER_FILE
        if (target / ".installing").exists() or not _direct_child(marker):
            continue
        owner = read_json(marker)
        if owner and owner.get("managed_by") == "meetingai" and owner.get("model") == name:
            shutil.rmtree(target)
            cleared = True
    default_file = models / "default.json"
    if default_file.is_file() and _direct_child(default_file):
        meta = read_json(default_file)
        if meta and meta.get("managed_by") == "meetingai":
            default_file.unlink(missing_ok=True)
            cleared = True
    if cleared:
        try:
            models.rmdir()
        except OSError:
            pass
    return cleared


def _clear_abandoned_staging(*, older_than: int | None = None) -> None:
    root = runs_dir()
    if not root.is_dir() or not _direct_child(root):
        return
    now = time.time()
    for path in root.iterdir():
        match = PENDING_DIR.fullmatch(path.name)
        if not match or not path.is_dir() or not _direct_child(path):
            continue
        with video_lock(match.group(1), wait=False) as locked:
            if (
                locked
                and path.is_dir()
                and _direct_child(path)
                and (older_than is None or now - path.stat().st_mtime > older_than)
            ):
                shutil.rmtree(path, ignore_errors=True)


def clear_runs(
    *,
    run_id: str | None = None,
    older_than: int | None = None,
    all_runs: bool = False,
    include_models: bool = False,
    automatic: bool = False,
) -> dict:
    """Private results are excluded from all broad cleanup operations."""
    if run_id and PRIVATE_ID.fullmatch(run_id):
        if all_runs or automatic or older_than is not None or include_models:
            raise MeetingAIError("invalid_args", "Clear a private run by its ID alone.")
        return _clear_private(run_id)
    rows = list_runs()
    if run_id and not any(row["run_id"] == run_id and row["managed"] for row in rows):
        raise MeetingAIError("target_not_found", f"Run not found: {run_id}", "meetingai cache list")
    total = sum(row["bytes"] for row in rows if row["managed"])
    now = time.time()
    removed, skipped = [], []
    for row in rows:
        if not row["managed"]:
            continue
        age = now - row["modified"]
        if automatic:
            if age <= MAX_AGE and total <= MAX_BYTES:
                continue
        elif not (
            all_runs or run_id == row["run_id"] or (older_than is not None and age > older_than)
        ):
            continue
        with video_lock(row["fingerprint"], wait=False) as locked:
            if not locked:
                skipped.append(row["run_id"])
                continue
            path = Path(row["path"])
            if not path.is_dir() or not _direct_child(path):
                continue
            current = read_json(path / "manifest.json") or {}
            if (
                current.get("run_id") != row["run_id"]
                or current.get("fingerprint") != row["fingerprint"]
                or not current.get("managed", True)
            ):
                skipped.append(row["run_id"])
                continue
            # Rename to a .pending-* directory before deletion so an interrupted
            # Windows rmtree (e.g. locked image file) is still tracked for cleanup.
            trash = path.parent / f".pending-{row['fingerprint'][:24]}-del-{row['run_id']}"
            try:
                os.replace(path, trash)
            except OSError:
                trash = path
            shutil.rmtree(trash)
            removed.append(row["run_id"])
            total -= row["bytes"]
            if not automatic and not all_runs:
                # A new run may have been committed since the pre-lock snapshot.
                shared = _active_stage_keys_for_fp(row["fingerprint"][:24])
                for name, key in row["stage_keys"].items():
                    if (
                        name in ("scan", "asr")
                        and STAGE_KEY.fullmatch(key)
                        and key.startswith(row["fingerprint"][:24] + "-")
                        and key not in shared
                    ):
                        stage = home() / "stages" / name / key
                        _remove_stage(stage.with_suffix(".json"))
                        if name == "asr":
                            _remove_stage(stage.with_suffix(".chunks"))
    surviving_keys = {
        key for row in rows if row["run_id"] not in removed for key in row["stage_keys"].values()
    }
    if all_runs:
        _clear_orphans(surviving_keys)
        _clear_abandoned_staging()
    elif automatic:
        _clear_orphans(surviving_keys, older_than=MAX_AGE)
        _clear_abandoned_staging(older_than=3600)
    elif older_than is not None:
        _clear_orphans(surviving_keys, older_than=older_than)
        _clear_abandoned_staging(older_than=older_than)
    models_cleared = _clear_owned_models() if include_models else False
    return {"removed": removed, "skipped": skipped, "models_cleared": models_cleared}
