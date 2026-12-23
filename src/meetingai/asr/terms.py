"""Construct a compact Whisper prompt without loading a tokenizer in the CLI."""

import re
import sys
from pathlib import Path

from ..errors import MeetingAIError

MAX_PROMPT_TOKENS = 80
MAX_PROMPT_CHARS = 120
# Leave additional room for language/task and timestamp control tokens.
MAX_NEW_TOKENS = 352


def parse_terms(value: str | None = None) -> str:
    """Prefer explicit terms, then project terms. Keep whole terms in priority order."""
    path = Path.cwd() / ".meetingai" / "terms.txt"
    sources = [value or ""]
    if path.is_file():
        try:
            sources.append(path.read_text(encoding="utf-8-sig"))
        except UnicodeDecodeError as exc:
            raise MeetingAIError("invalid_args", f"Expected UTF-8 in {path}.") from exc
    selected = []
    dropped = []
    seen = set()
    for source in sources:
        for item in re.split(r"[,;，；\r\n]", source):
            term = item.strip(" \t\"'")
            if not term or term in seen:
                continue
            seen.add(term)
            candidate = ", ".join([*selected, term])
            # Whisper uses byte-level BPE. Even if no bytes merge, the prompt fits.
            if len(candidate) <= MAX_PROMPT_CHARS and len(candidate.encode()) <= MAX_PROMPT_TOKENS:
                selected.append(term)
            else:
                dropped.append(term)
    if dropped:
        preview = ", ".join(dropped[:3])
        suffix = f" (+{len(dropped) - 3} more)" if len(dropped) > 3 else ""
        print(
            f"Note: omitted {len(dropped)} term(s) to stay within Whisper's prompt budget: "
            f"{preview}{suffix}.",
            file=sys.stderr,
            flush=True,
        )
    return ", ".join(selected)
