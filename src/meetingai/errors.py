"""Stable errors shared by command-line and library callers."""

import errno

EXIT_CODES = {
    "invalid_args": 2,
    "file_not_found": 2,
    "latest_ambiguous": 2,
    "target_not_found": 2,
    "video_changed": 2,
    "permission_denied": 2,
    "ffmpeg_missing": 3,
    "model_missing": 3,
    "setup_needed": 3,
    "video_unreadable": 4,
    "video_incomplete": 4,
    "disk_full": 5,
    "internal_error": 5,
}


class MeetingAIError(Exception):
    def __init__(self, code: str, message: str, fix: str = ""):
        super().__init__(message)
        self.code = code
        self.message = message
        self.fix = fix
        self.exit_code = EXIT_CODES[code]

    def as_dict(self) -> dict:
        return {"code": self.code, "message": self.message, "fix": self.fix}


def translate_error(exc: Exception) -> MeetingAIError:
    if isinstance(exc, MeetingAIError):
        return exc
    if isinstance(exc, PermissionError):
        return MeetingAIError("permission_denied", str(exc), "Check file and folder permissions.")
    if isinstance(exc, FileNotFoundError):
        return MeetingAIError("file_not_found", str(exc), "Check the path and try again.")
    if isinstance(exc, OSError) and (
        exc.errno in (errno.ENOSPC, getattr(errno, "EDQUOT", -1))
        or getattr(exc, "winerror", None) in (39, 112)
    ):
        return MeetingAIError("disk_full", str(exc), "Free up space and run this again.")
    return MeetingAIError("internal_error", str(exc) or type(exc).__name__, "Run meetingai doctor.")
