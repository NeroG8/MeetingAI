"""Command-line interface. Stdout carries receipts, stderr carries progress."""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

from . import __version__, config, store
from .errors import MeetingAIError, translate_error


class _Parser(argparse.ArgumentParser):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, allow_abbrev=False, **kwargs)
        self.add_argument("--json", action="store_true", help="Write one JSON object to stdout.")

    def error(self, message):
        raise MeetingAIError("invalid_args", message, f"{self.prog} --help")


def _parser() -> _Parser:
    from .asr import MODELS

    root = _Parser(prog="meetingai", description="Index screen recordings locally.")
    root.add_argument("--version", action="version", version=__version__)
    commands = root.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("setup", help="Download a speech model and test it locally.")
    setup.add_argument("--model", choices=("auto", *MODELS), default="auto")
    setup.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    setup.add_argument("--no-smoke", action="store_true", help="Skip the inference self-test.")
    commands.add_parser("doctor", help="Check local tools and speech model readiness.")
    cfg = commands.add_parser(
        "config", help="Inspect recording folders or set an explicit preference."
    )
    config_cmd = cfg.add_subparsers(dest="action", required=True)
    config_cmd.add_parser("show")
    setter = config_cmd.add_parser("set")
    setter.add_argument("key", choices=config.SETTING_KEYS)
    setter.add_argument("value", help="Directory, zero-based track, or auto to reset.")
    from . import evaluation

    evaluation.add_arguments(
        commands.add_parser("eval", help="Offline benchmark and graded log comparisons.")
    )

    brief = commands.add_parser("brief", help="Create the timeline, contact sheets and manifest.")
    source = brief.add_mutually_exclusive_group(required=True)
    source.add_argument("video", type=Path, nargs="?")
    source.add_argument(
        "--latest",
        metavar="DIR",
        nargs="?",
        const="",
        help="Pick the newest recording in the past 30 minutes.",
    )
    brief.add_argument(
        "--mode", choices=("auto", "lite", "standard", "deep", "inspect"), default="auto"
    )
    brief.add_argument(
        "--sensitive",
        action="store_true",
        help="Private output only. No stage cache or retained native frames.",
    )
    brief.add_argument(
        "--max-frames",
        type=int,
        default=0,
        help="Override overview frame budget; 0 uses mode defaults.",
    )
    brief.add_argument("--lang", default="auto", help="Language code or auto.")
    brief.add_argument("--model", choices=("auto", *MODELS), default="auto")
    brief.add_argument("--audio-track", default="auto", help="Zero-based audio track or auto.")
    brief.add_argument("--out", type=Path, help="Keep the run under DIR/runs.", metavar="DIR")
    brief.add_argument("--no-speech", action="store_true")
    brief.add_argument("--no-cache", action="store_true", help="Bypass stage and run reuse.")

    look = commands.add_parser("look", help="Inspect frames, flashes or time ranges.")
    look.add_argument("run_or_dir")
    look.add_argument(
        "targets", metavar="target", nargs="+", help="F01, E1, 01:12.4 or 01:12-01:15"
    )
    look.add_argument("--crop", default="auto", help="auto, full, a position or X:Y:W:H in percent")
    look.add_argument(
        "--keep-all", action="store_true", help="Keep near-identical samples up to --max-frames."
    )
    look.add_argument(
        "--ocr",
        action="store_true",
        help="Read selected local crops with Windows OCR or Tesseract.",
    )
    look.add_argument("--fps", type=float, default=3.0)
    look.add_argument("--max-frames", type=int, default=12)

    cache = commands.add_parser("cache", help="Inspect or clear local runs.")
    actions = cache.add_subparsers(dest="action", required=True)
    actions.add_parser("list")
    clear = actions.add_parser("clear")
    target = clear.add_mutually_exclusive_group()
    target.add_argument("run_id", nargs="?")
    target.add_argument("--older-than", metavar="7d")
    target.add_argument("--all", action="store_true")
    clear.add_argument("--include-models", action="store_true")
    return root


def _cache(args: argparse.Namespace) -> tuple[dict, str]:
    if args.action == "list":
        rows = store.list_runs()
        lines = [f"{r['run_id']}  {r['bytes']} bytes  {r['video']}" for r in rows]
        return {"runs": rows}, "\n".join(lines) or "No cached runs."
    if not any([args.run_id, args.older_than, args.all, args.include_models]):
        size = sum(r["bytes"] for r in store.list_runs())
        raise MeetingAIError(
            "invalid_args",
            f"Cached runs occupy {size} bytes. Choose what to clear.",
            "Specify a run ID, --older-than 7d or --all.",
        )
    age = None
    if args.older_than is not None:
        if not re.fullmatch("[0-9]{1,8}d", args.older_than):
            raise MeetingAIError("invalid_args", "Use a duration in days, e.g. --older-than 7d.")
        age = int(args.older_than[:-1]) * 86400
    result = store.clear_runs(
        run_id=args.run_id, older_than=age, all_runs=args.all, include_models=args.include_models
    )
    lines = [f"Cleared {len(result['removed'])} runs."]
    if result["skipped"]:
        lines.append("Locked runs skipped: " + ", ".join(result["skipped"]))
    if result["models_cleared"]:
        lines.append("Models cleared.")
    return result, "\n".join(lines)


def _execute(args: argparse.Namespace, *, as_json: bool) -> tuple[dict, str]:
    if args.command == "eval":
        from . import evaluation

        return evaluation.execute(args)
    if args.command == "config":
        if args.action == "set":
            config.set_option(args.key, args.value)
        opts = config.settings()
        data = {
            "recording_folders": [str(p) for p in config._latest_folders("")],
            "audio_track": opts.get("audio-track", "auto"),
        }
        if "recordings-audio-track" in opts:
            data["recordings_audio_track"] = opts["recordings-audio-track"]
        return data, json.dumps(data, ensure_ascii=False, indent=2)
    if args.command == "brief":
        from .brief import receipt
        from .pipeline import run_brief

        if not 0 <= args.max_frames <= 512:
            raise MeetingAIError("invalid_args", "--max-frames must be between 0 and 512.")
        path = args.video
        if args.latest is not None:
            path = config.latest(args.latest)
            print(f"Selected: {path}", file=sys.stderr, flush=True)
        if not re.fullmatch("[a-z]{2,3}|auto", args.lang):
            raise MeetingAIError("invalid_args", "Specify a language code such as zh, en or auto.")
        result = run_brief(
            path,
            lang=args.lang,
            model=args.model,
            audio_track=args.audio_track,
            out=args.out,
            no_speech=args.no_speech,
            no_cache=args.no_cache,
            mode=args.mode,
            max_frames=args.max_frames,
            sensitive=args.sensitive,
        )
        # Avoid copying the full transcript and all word timings for a text receipt.
        return (result.to_dict(), "") if as_json else ({}, receipt(result))
    if args.command == "look":
        from .look import look
        from .timecode import format_timecode

        if args.max_frames > 512:
            raise MeetingAIError("invalid_args", "Request at most 512 frames per target.")
        data = look(
            args.run_or_dir,
            args.targets,
            crop=args.crop,
            fps=args.fps,
            max_frames=args.max_frames,
            keep_all=args.keep_all,
        )
        lines = [
            f"[{format_timecode(t, 3)}] {path} ({scale})"
            for t, path, scale in zip(data["timestamps_ms"], data["paths"], data["scales"])
        ]
        if args.ocr:
            from .ocr import recognize

            data["ocr"] = recognize(data["paths"])
            for i, match in enumerate(data["ocr"]):
                lines.append(f"OCR {i + 1} (verify on image): {match}")
        return data, "\n".join([*data["notices"], *lines])
    if args.command == "cache":
        return _cache(args)

    from . import doctor

    if args.command == "doctor":
        report = doctor.doctor()
    else:
        report = doctor.setup(model=args.model, device=args.device, no_smoke=args.no_smoke)
    if report["status"] == "SETUP NEEDED":
        raise MeetingAIError("setup_needed", report["status"], report["fix"])
    lines = [
        report["status"],
        f"{report['model']} on {report['device']} ({report['compute_type']})",
    ]
    if report["fallback_reason"]:
        lines.append(report["fallback_reason"])
    return report, "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure") and not stream.isatty():
            stream.reconfigure(encoding="utf-8", errors="backslashreplace", newline="\n")
    values = sys.argv[1:] if argv is None else argv
    as_json = "--json" in values
    try:
        args = _parser().parse_args(values)
        data, message = _execute(args, as_json=as_json)
        print(json.dumps({"ok": True, **data}, ensure_ascii=True) if as_json else message)
        return 0
    except Exception as exc:  # noqa: BLE001 - the CLI must translate unexpected errors to exit 5
        error = translate_error(exc)
        if as_json:
            print(json.dumps({"ok": False, "error": error.as_dict()}, ensure_ascii=True))
        else:
            print(error.message, file=sys.stderr)
            if error.fix:
                print(error.fix, file=sys.stderr)
        return error.exit_code
