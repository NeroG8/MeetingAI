"""Runtime paths and recording discovery."""

import configparser
import os
import re
import sys
import time
from contextlib import suppress
from pathlib import Path

import platformdirs

from .errors import MeetingAIError

VIDEO_EXTENSIONS = {".mp4", ".mkv", ".mov", ".webm", ".avi"}
SETTING_KEYS = ("recordings-dir", "audio-track", "recordings-audio-track")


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


def settings() -> dict:
    from .store import read_json

    return read_json(home() / "settings.json") or {}


def set_option(key: str, value: str) -> dict:
    from .store import atomic_json

    if key not in SETTING_KEYS:
        raise MeetingAIError("invalid_args", f"Unknown setting: {key}.")
    current = settings()
    if value == "auto":
        current.pop(key, None)
    elif key == "recordings-dir":
        path = Path(value).expanduser().resolve()
        if not path.is_dir():
            raise MeetingAIError("invalid_args", f"Not a directory: {path}")
        current[key] = str(path)
    elif value.isdecimal():
        try:
            current[key] = str(int(value))
        except ValueError as exc:
            raise MeetingAIError("invalid_args", f"Invalid value for {key}.") from exc
    else:
        raise MeetingAIError("invalid_args", f"Invalid value for {key}.")
    atomic_json(home() / "settings.json", current)
    return current


def _recording_directory(opts: dict | None = None) -> str | None:
    return os.getenv("MEETINGAI_RECORDINGS_DIR") or (settings() if opts is None else opts).get(
        "recordings-dir"
    )


def preferred_track(meta) -> str:
    """Apply the microphone preference only within an explicitly designated folder."""
    opts = settings()
    available = {str(t.index) for t in meta.audio_tracks}
    mic = str(opts.get("recordings-audio-track", "auto"))
    folder = _recording_directory(opts)
    if mic in available and folder and meta.path:
        with suppress(OSError, RuntimeError, ValueError, TypeError):
            path = Path(meta.path).resolve()
            root = Path(folder).expanduser().resolve()
            # A custom media-study download folder can live inside the OBS tree.
            if path.is_relative_to(root) and not (path.parent / ".media-study-source").exists():
                return mic
    track = str(opts.get("audio-track", "auto"))
    return track if track in available else "auto"


def _obs_directory() -> Path | None:
    """Only use the active profile's local recording path. Never read service credentials."""
    if os.environ.get("MEETINGAI_OBS_CONFIG"):
        root = Path(os.environ["MEETINGAI_OBS_CONFIG"])
    elif sys.platform == "win32":
        root = Path(os.environ.get("APPDATA", Path.home() / "AppData/Roaming")) / "obs-studio"
    elif sys.platform == "darwin":
        root = Path.home() / "Library/Application Support/obs-studio"
    else:
        root = Path(os.environ.get("XDG_CONFIG_HOME", Path.home() / ".config")) / "obs-studio"

    def parse(p):
        cfg = configparser.ConfigParser(interpolation=None, strict=False)
        with suppress(OSError, UnicodeError, configparser.Error):
            cfg.read(p, encoding="utf-8-sig")
        return cfg

    profile = next(
        (
            name
            for ini in ["user.ini", "global.ini"]
            if (name := parse(root / ini).get("Basic", "ProfileDir", fallback=""))
        ),
        "",
    )
    profiles = root / "basic/profiles"
    if not profile:
        with suppress(OSError):
            options = [p.name for p in profiles.iterdir() if (p / "basic.ini").is_file()]
            if len(options) == 1:
                profile = options[0]
    if not profile or profile in (".", "..") or Path(profile).name != profile:
        return None
    cfg = parse(profiles / profile / "basic.ini")
    if cfg.get("Output", "Mode", fallback="Simple").lower() == "advanced":
        key = (
            "FFFilePath"
            if cfg.get("AdvOut", "RecType", fallback="").lower() == "ffmpeg"
            else "RecFilePath"
        )
        value = cfg.get("AdvOut", key, fallback="")
    else:
        value = cfg.get("SimpleOutput", "FilePath", fallback="")
    if not value or value.startswith(("\\\\", "//")):
        return None
    path = Path(value).expanduser()
    return path if path.is_absolute() and path.is_dir() else None


def _latest_folders(directory: str) -> list[Path]:
    if directory:
        return [Path(directory).expanduser()]
    home_dir = Path.home()
    real_home = Path(os.path.expanduser("~"))
    use_platformdirs = home_dir.resolve() == real_home.resolve()
    configured = _recording_directory()
    if configured:
        return [Path(configured).expanduser()]
    if use_platformdirs:
        with suppress(OSError, ValueError):
            obs = _obs_directory()
            if obs is not None:
                return [obs]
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
            use_platformdirs and folder == folders[0]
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
        if len(recent) > 1 and recent[0][0] - recent[1][0] <= 5:
            names = "\n".join(str(p) for _, p in recent[:5])
            raise MeetingAIError(
                "latest_ambiguous",
                f"Several recordings finished together:\n{names}",
                "Specify the intended recording.",
            )
        return recent[0][1]
    candidates.sort(reverse=True)
    lines = ["No recording found in the last 30 minutes."]
    if candidates:
        lines += ["Recent recordings:", *(str(path) for _, path in candidates[:5])]
    raise MeetingAIError("latest_ambiguous", "\n".join(lines), "Specify the video path explicitly.")
