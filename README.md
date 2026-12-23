# MeetingAI

[![CI](https://github.com/NeroG8/MeetingAI/actions/workflows/ci.yml/badge.svg)](https://github.com/NeroG8/MeetingAI/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)

**Record your screen. Talk it through. Hand it to your coding agent.**

[English](README.md) | [简体中文](README.zh-CN.md)

![MeetingAI overview: OBS gameplay recording to 3x3 contact sheet, 1:1 flash crop, and AI coding agent diagnosis](docs/assets/hero.png)

> **Why I built this:** I've been building an indie game lately and constantly record short OBS gameplay clips to show my coding agent what broke. Handing raw videos directly to models like GPT turned out to be painfully slow and token-heavy — so I built this skill to cut down the time and tokens an AI agent needs to understand a screen recording.

MeetingAI is a local-first CLI and Agent Skill that turns a local screen recording (`.mp4`, `.mkv`, `.mov`, `.webm`, `.avi`) into a compact, handle-addressed evidence brief (`brief.md`) plus labeled 4:4:4 contact sheets (`sheet-*.jpg`). Instead of typing long bug reports or uploading raw videos, any coding agent that can run commands and view images (Claude Code, Codex CLI, Cursor, Windsurf, Antigravity) reads the overview first and zooms into native-pixel crops only where details matter.

---

## Why MeetingAI

- **Works even when your model does not accept video** — Bridges text+image coding agents (such as Claude Code and Codex CLI) to narrated or silent screen recordings using 3×3 contact sheets and timestamped speech transcripts.
- **Scans the entire timeline for visual changes, not just fixed intervals** — Uses a fast 480px 24×14 block-diff pass with coverage-first keyframe selection, collapsing long static stretches (`screen unchanged, still F07`) and skipping the final 1.5s so the recorder's Stop button does not waste a slot (while noting in Highlights if a change happened in that final 1.5s).
- **Catches brief UI flashes automatically** — Detects 0.25–2.2s transient popups, error toasts, and tooltips (`E1 FLASH @top-right`) with bounding-box locations while filtering out moving mouse cursors.
- **Native-pixel 1:1 crops for tiny code and stack traces** — `meetingai look <run> F07 --crop bottom-right` or `meetingai look <run> E1` extracts sharp 1:1 crops (capped at 1568px, JPEG 4:4:4 chroma so colored syntax on dark themes stays crisp) with millisecond timestamps.
- **Resilient local ASR in an isolated worker** — Bypasses PyAV quirks via bounded-memory FFmpeg PCM streaming, runs `faster-whisper` in an isolated child process (CUDA `large-v3-turbo` on GPU, automatic CPU `int8` fallback using `small` if installed or the existing model otherwise), supports bilingual Chinese + English narration, and checkpoints chunks every 120s so interrupted runs resume cleanly.
- **Cross-platform with zero daemon** — One pure Python CLI + thin `SKILL.md` for Windows, macOS, and Linux. Stage-level caching means changing `--terms` re-runs speech only without re-scanning video.

---

## Prerequisites

- **Python 3.10+** and **[uv](https://docs.astral.sh/uv/)** (or `pipx` / `pip`)
- **FFmpeg & FFprobe** on `PATH` (or set `MEETINGAI_FFMPEG` / `MEETINGAI_FFPROBE`):
  - Windows: `winget install Gyan.FFmpeg` (or `scoop install ffmpeg`)
  - macOS: `brew install ffmpeg`
  - Ubuntu / Debian: `sudo apt install ffmpeg`
- **Node.js** (only needed if you install the Agent Skill with `npx skills add`)

---

## Quick Start

Run each command on its own line (works in bash, zsh, PowerShell 5.1, and PowerShell 7):

### 1. Install the CLI

```text
uv tool install git+https://github.com/NeroG8/MeetingAI
```

*(NVIDIA GPU on Windows/Linux? Install with CUDA runtime libraries: `uv tool install "meetingai[cuda] @ git+https://github.com/NeroG8/MeetingAI"`. If `meetingai` is not found right after install, run `uv tool update-shell` and reopen your terminal.)*

### 2. One-time model download and self-test

```text
meetingai setup
```

Options: `meetingai setup [--model auto|large-v3-turbo|small|base|tiny] [--device auto|cuda|cpu] [--no-smoke]`.

`setup` checks FFmpeg, detects CUDA or CPU, downloads the default Whisper model (`large-v3-turbo` on CUDA, `small` on CPU), and runs a 1-second local inference check. If you only need visuals right now, `meetingai brief "<video>" --no-speech` works immediately without downloading any model.

### 3. Install the Agent Skill

```text
npx skills add NeroG8/MeetingAI
```

### 4. Use it with your AI agent

Record a quick screen capture explaining a bug or UI tweak, then tell your coding agent:

> "Check my latest screen recording and fix the bug I pointed out."

Your agent will run `meetingai brief --latest`, read `brief.md` and the contact sheets, zoom into any tiny stack trace or flash with `meetingai look`, summarize each timestamped item, and get straight to work.

---

## Commands

### `meetingai brief` — Generate overview brief & contact sheets

```text
meetingai brief "path/to/recording.mp4"
meetingai brief --latest
meetingai brief "path/to/recording.mp4" --terms "useEffect, Zustand, ShaderMaterial"
meetingai brief "path/to/recording.mp4" --lang zh --model small --audio-track 0
meetingai brief "path/to/recording.mp4" --no-speech
meetingai brief "path/to/recording.mp4" --out ./.meetingai
meetingai brief "path/to/recording.mp4" --no-cache
```

- `--latest [DIR]` picks the newest recording modified within the last 30 minutes across standard OS video/desktop folders (including `Videos/Captures`, `Videos/Screen Recordings` on Windows and `Videos/Screencasts` on Linux) or `DIR`; lists up to 5 candidates and exits `2` if older.
- `--terms "..."` passes project-specific terms (comma-separated, up to ~10 short terms within Whisper's 80-byte / 120-char prompt budget; extra terms are trimmed with a stderr note). You can also keep project terms in `.meetingai/terms.txt` (one per line).
- `--lang <code>` overrides auto language detection (`auto`, `zh`, `en`, etc.); `--model <name>` selects a cached Whisper model; `--audio-track <index>` picks a zero-based audio stream; `--no-cache` bypasses stage and run reuse.
- `--out DIR` writes the run under `DIR/runs/<run_id>/` and creates `DIR/runs/.gitignore` (`*`) automatically. Runs created with `--out` are **user-managed**: they are not pruned automatically and are not touched by `meetingai cache clear`; delete `DIR/runs/` manually when finished.
- Recordings longer than 10 minutes automatically split into `chapters/ch01.md`..`chNN.md` so `brief.md` stays lightweight.

### `meetingai look` — Zoom into frames, flashes, or time ranges

```text
meetingai look 7f3a9c21 E1
meetingai look 7f3a9c21 F07 --crop bottom-right
meetingai look 7f3a9c21 01:12-01:15 --fps 4 --max-frames 12
meetingai look 7f3a9c21 F03 --crop 58:0:42:28
```

- Accepts frame handles (`F07`), event handles (`E1`), timestamps (`01:12.4`, `1:02:03.4`), or ranges (`01:12-01:15`) — multiple targets in one call are validated upfront before writing any file.
- `--crop` accepts `auto` (uses the event or changed-frame bounding box with margin, or `full` if none), `full`, named positions (`top-left`, `top-right`, `bottom-left`, `bottom-right`, `center`, `left`, `right`, `top`, `bottom`), or percentages `X:Y:W:H` (`0–100`, colon-separated for PowerShell safety).

### `meetingai doctor` & `meetingai cache`

```text
meetingai doctor
meetingai cache list
meetingai cache clear <run_id>
meetingai cache clear --older-than 7d
meetingai cache clear --all
meetingai cache clear --include-models
```

- Managed runs in `MEETINGAI_HOME` older than 14 days or exceeding 5 GB (along with expired unreferenced stage caches) are cleaned up automatically on the next `brief` run.
- `--include-models` removes MeetingAI-owned Whisper model installs (verified by ownership markers, leaving unrelated files in shared directories untouched); it can be passed alone or combined with `--all` / `--older-than`.

---

## Sample Output

Stdout receipt from `meetingai brief`:

```text
Status: complete | run fce3b54c | 14.5s | cached: false
Video:  D:\Videos\checkout-bug.mp4 (03:52, 1920x1080)
Read:   C:\Users\me\AppData\Local\meetingai\meetingai\Cache\runs\fce3b54c\brief.md
View:   C:\Users\me\AppData\Local\meetingai\meetingai\Cache\runs\fce3b54c\sheet-1.jpg
        C:\Users\me\AppData\Local\meetingai\meetingai\Cache\runs\fce3b54c\sheet-2.jpg
Found:  18 frames, 2 flashes (E1 00:41, E2 01:12), speech in zh+en
Zoom:   meetingai look fce3b54c E1
```

Measured locally on Windows 10 + NVIDIA RTX 5070 (1080p 30fps recordings, `large-v3-turbo` `float16`, including full-file SHA-256 verification):

| Recording | Cold run (scan + ASR + sheets) | Cached run | Single `look` crop / burst |
| --- | --- | --- | --- |
| 3m 52s (254 MB, 1080p) | ~14.5s | 0.3s | 0.4–0.7s |
| 0m 54s (63 MB, 1080p) | ~9.7s | 0.2s | 0.4–0.7s |

---

## Privacy & Data Boundary

- **What MeetingAI itself does**: Video decoding, change/flash detection, Whisper speech transcription, and caching run **100% locally** on your machine. MeetingAI sends zero telemetry and uploads zero media. The only network request MeetingAI makes is during `meetingai setup` to download Whisper weights from Hugging Face (configurable via `HF_ENDPOINT`; you can also place a pre-downloaded CTranslate2 model under `<MEETINGAI_HOME>/models/<model_name>/`).
- **What your AI agent sees**: When your coding agent opens `brief.md`, `sheet-*.jpg`, or `look` crops, those selected text and images are sent to your agent's model provider under your agent's privacy policy.
- **Cleaning sensitive recordings**: Delete any managed run immediately with `meetingai cache clear <run_id>`, or wipe all managed runs and stage caches with `meetingai cache clear --all`. Runs created via `--out DIR` live in `DIR/runs/` and must be deleted manually.

---

## Configuration & Environment Variables

| Variable | Purpose |
| --- | --- |
| `MEETINGAI_HOME` (or `MEETINGAI_CACHE_DIR`) | Override cache & model directory (default: OS cache dir via `platformdirs`) |
| `MEETINGAI_FFMPEG` / `MEETINGAI_FFPROBE` | Explicit paths to `ffmpeg` and `ffprobe` binaries |
| `HF_ENDPOINT` | Custom Hugging Face mirror used during `meetingai setup` |
| `MEETINGAI_ASR_FACTORY` | Test-only opt-in hook (`module:Class`) to inject a custom ASR backend; loads from caller environment — do not set on untrusted projects |

## Exit Codes

All commands support `--json` (single-line ASCII-escaped JSON to stdout, including structured errors).

| Code | Meaning |
| --- | --- |
| `0` | Success (`complete` or `partial` — check `Status` when `partial`) |
| `2` | Invalid arguments, missing file/target, source video changed, permission denied, or `--latest` needs confirmation |
| `3` | Missing `ffmpeg`/`ffprobe`, missing speech model, or `doctor` reported `SETUP NEEDED` |
| `4` | Unreadable, damaged, or still-recording video file |
| `5` | Disk full or unexpected internal error |

---

## Development & Evaluation

```text
uv venv --python 3.12 .venv
uv pip install --python .venv -e ".[dev]"
uv run --no-project --python .venv ruff check src tests
uv run --no-project --python .venv ruff format --check src tests
uv run --no-project --python .venv pytest -q
```

See [eval/README.md](eval/README.md) for the agent comprehension and flash-detection evaluation rubric.

## License

[MIT](LICENSE)
