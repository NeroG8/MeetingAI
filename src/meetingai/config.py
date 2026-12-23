"""Runtime paths and recording discovery."""

import os
import re
import sys
import time
from contextlib import suppress
from pathlib import Path

import platformdirs

from .errors import MeetingAIError

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".avi"}


def home() -> Path:
    path = (
        os.getenv("MEETINGAI_HOME")
        or os.getenv("MEETINGAI_CACHE_DIR")
        or platformdirs.user_cache_dir("meetingai")
    )
    return Path(path).expanduser().resolve()


def resolve_video(video: Path) -> Path:
    path = Path(video).expanduser().absolute()
    if path.is_file():
        return path.resolve()
    if path.parent.is_dir():
        name = re.sub(r"\s", " ", path.name)
        matches = [
            p for p in path.parent.iterdir() if re.sub(r"\s", " ", p.name) == name and p.is_file()
        ]
        if len(matches) == 1:
            return matches[0].resolve()
    raise MeetingAIError("file_not_found", f'Cannot find "{path}".', "Check the video path.")


def _latest_folders(directory: str) -> list[Path]:
    if directory:
        return [Path(directory).expanduser()]
    home_dir = Path.home()
    real_home = Path(os.path.expanduser("~"))
    use_platformdirs = home_dir.resolve() == real_home.resolve()
    folders: list[Path] = []
    if use_platformdirs:
        for fn in (platformdirs.user_videos_path, platformdirs.user_desktop_path):
            with suppress(OSError, RuntimeError):
                folders.append(fn())
    names = ("Desktop", "Movies") if sys.platform == "darwin" else ("Videos", "Desktop")
    folders.extend(home_dir / n for n in names)
    subfolders = (
        ("Captures", "Screen Recordings")
        if sys.platform == "win32"
        else (("Screencasts",) if sys.platform != "darwin" else ())
    )
    expanded: list[Path] = []
    for folder in folders:
        expanded.append(folder)
        if folder.name.lower() in {"videos", "movies"} or (
            use_platformdirs and folder == platformdirs.user_videos_path()
        ):
            expanded.extend(folder / sub for sub in subfolders)
    return list(dict.fromkeys(expanded))


def latest(directory: str) -> Path:
    folders = _latest_folders(directory)
    now = time.time()
    recent = []
    candidates = []
    seen: set[Path] = set()
    for folder in folders:
        if folder.is_dir():
            for entry in folder.iterdir():
                if entry.suffix.lower() in VIDEO_EXTENSIONS and entry.is_file():
                    resolved = entry.resolve()
                    if resolved in seen:
                        continue
                    seen.add(resolved)
                    mtime = entry.stat().st_mtime
                    candidates.append((mtime, resolved))
                    # Exclude future-dated files beyond small clock-skew tolerance.
                    if -60 <= now - mtime <= 1800:
                        recent.append((mtime, resolved))
    if recent:
        recent.sort(reverse=True)
        return recent[0][1]
    candidates.sort(reverse=True)
    lines = ["No recording found in the last 30 minutes."]
    if candidates:
        lines += ["Recent recordings:", *(str(path) for _, path in candidates[:5])]
    raise MeetingAIError("latest_ambiguous", "\n".join(lines), "Specify the video path explicitly.")
