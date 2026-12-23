"""Integer-only parsing and display of timestamps and half-open ranges."""

import re


def format_timecode(ms: int, precision: int = 0) -> str:
    if ms < 0 or precision not in (0, 1, 3):
        raise ValueError("Expected a non-negative time and 0, 1 or 3 decimal places.")
    seconds, millis = divmod(ms, 1000)
    minutes, seconds = divmod(seconds, 60)
    hours, minutes = divmod(minutes, 60)
    prefix = f"{hours}:" if hours else ""
    suffix = f".{millis:03d}"[: precision + 1] if precision else ""
    return f"{prefix}{minutes:02d}:{seconds:02d}{suffix}"


def parse_timecode(value: str) -> int:
    value = value.strip()
    if not re.fullmatch(r"(?:[0-9]+:){0,2}[0-9]+(?:\.[0-9]{1,3})?", value):
        raise ValueError(f"Invalid time: {value}")
    whole, _, decimal = value.partition(".")
    parts = [int(n) for n in whole.split(":")]
    if any(n >= 60 for n in parts[1:]):
        raise ValueError(f"Invalid time: {value}")
    seconds = 0
    for number in parts:
        seconds = seconds * 60 + number
    return seconds * 1000 + int(decimal.ljust(3, "0"))


def parse_range(value: str) -> tuple[int, int]:
    left, _, right = value.partition("-")
    start, end = parse_timecode(left), parse_timecode(right)
    if end <= start:
        raise ValueError("The range must end after it starts.")
    return start, end


def format_range(start_ms: int, end_ms: int, precision: int = 3) -> str:
    if start_ms >= end_ms:
        raise ValueError("The range must end after it starts.")
    return f"{format_timecode(start_ms, precision)}-{format_timecode(end_ms, precision)}"
