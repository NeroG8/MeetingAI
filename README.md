# MeetingAI

[![Stable v2.1.0](https://img.shields.io/badge/release-v2.1.0-16825d.svg)](https://github.com/NeroG8/MeetingAI/releases/tag/v2.1.0)
[![CI](https://github.com/NeroG8/MeetingAI/actions/workflows/ci.yml/badge.svg)](https://github.com/NeroG8/MeetingAI/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![License MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[English](README.md) · [简体中文](README.zh-CN.md)

**Record the bug. Talk through what you expected. Give your coding agent a timeline it can inspect.**

MeetingAI is a local CLI and an optional [Agent Skill](skills/meetingai/SKILL.md). It turns a screen recording into a timestamped brief and contact sheets. A coding agent such as Claude Code or Codex can read the overview, then zoom in on an error message or replay a drag as a short sequence of images.

![An OBS gameplay clip, a labeled contact sheet and a close-up of a brief error](docs/assets/hero.png)

> I built MeetingAI while making an indie game. A bug can take minutes to reproduce and disappear in a fraction of a second. I wanted to say “watch the top right when I turn the camera” and give my agent a way to find that moment.

## Try it on a recording

Use Python 3.10+ and [uv](https://docs.astral.sh/uv/). Install FFmpeg with FFprobe on your `PATH`. On Windows use `winget install Gyan.FFmpeg`, on macOS `brew install ffmpeg`, or on Debian/Ubuntu `sudo apt install ffmpeg`.

Replace `demo.mp4` with a local `.mp4`, `.mkv`, `.mov`, `.webm` or `.avi` file. This first run works without a speech model.

```sh
uv tool install https://github.com/NeroG8/MeetingAI/releases/download/v2.1.0/meetingai-2.1.0-py3-none-any.whl
meetingai --version
meetingai brief "demo.mp4" --no-speech
```

Open the `brief.md` and `sheet-*.jpg` paths printed by the command. Each sheet shows up to nine labeled frames. Keep the original recording available for zooms. If the command is missing after installation, run `uv tool update-shell` and reopen the terminal.

**For narration**, download and test a local Whisper model once. By default `setup` chooses `small` on CPU or `large-v3-turbo` on CUDA. For NVIDIA GPU libraries on Windows or Linux, you can install the CUDA extra with Git using `uv tool install "meetingai[cuda] @ git+https://github.com/NeroG8/MeetingAI.git@v2.1.0"`.

```sh
meetingai setup
meetingai doctor
meetingai brief "demo.mp4"
```

**For a coding agent**, install or refresh the skill with `npx skills add NeroG8/MeetingAI` (requires Node.js), or use the [skill file](skills/meetingai/SKILL.md) directly. Try a request like this.

> Check my latest screen recording. Find the warning that appears when I turn the camera and quote the message with its timestamp.

## What changed in 2.1.0

- **Camera motion.** The detector checks whether a short-lived overlay stays in place as the scene moves and combines neighboring fragments with matching timing. A flash is a candidate to inspect. Faint overlays can be missed and scenery can still trigger a match.
- **Spoken directions.** Chinese and English cues guide frame selection. With word timings, “click the top right, then check the bottom left” can yield two distinct crops. Camera, drag and sensitivity cues can trigger a motion sequence.
- **Upgrading from 0.1.0.** If you installed with `uv tool`, repeat the install command above with `--force` after `install`. Refresh the skill too. Remove `--terms` from old scripts. The first run rescans the video. Compatible 2.0.2 speech stages can still be reused.

## Find the right moment

Read the timeline in `brief.md` alongside the sheets. For recordings over ten minutes, follow the links to `chapters/chNN.md`. Optional `evidence/S*.jpg` images show a detail, a before/during/after comparison or a short sequence. A possible pointer stop alone cannot establish a click.

Replace `7f3a9c21` with the run ID or quoted output directory from your receipt. Use an event ID to inspect a flash, a frame ID for small text, or timestamps when the overview skips a moment.

```sh
meetingai look 7f3a9c21 E1
meetingai look 7f3a9c21 F07 --crop bottom-right --ocr
meetingai look 7f3a9c21 01:10.125 01:10.625 --crop center
meetingai look 7f3a9c21 01:10-01:11 --fps 8 --max-frames 8 --keep-all
```

`--crop` accepts `auto`, `full`, positions such as `top-right` or percentages `X:Y:W:H`. Optional OCR uses Windows OCR or Tesseract on `PATH`. Verify important text against the image. `--keep-all` retains similar samples within the frame limit.

### Choose how many images to review

**Automatic replay in the 2.2.0.dev0 checkout** is a development feature beyond the 2.1.0 download above. Try saying “that landing looked odd” a few seconds after the character stops. MeetingAI searches up to four seconds back from your words and resamples the original video at low resolution. Without narration it can also check a brief pause surrounded by motion. Look under `Automatic replay` for a strip of up to six frames and a timed `look` command. Timing is approximate. A pause may be a recording artifact. Small movements, busy backgrounds and late narration can lead to missed or unrelated moments.

Replays share the detail image limits below. Lite skips replays. Standard, deep and inspect check at most one, two and three windows per recording, respectively. The first run rebuilds the brief and can reuse compatible scan and speech caches.

`--mode auto` uses activity and narration to choose `lite`, `standard` or `deep`. Request `inspect` explicitly. To limit the overview, try `meetingai brief "demo.mp4" --mode deep --max-frames 18`.

| Mode | Overview frame limit | Optional detail images per run |
| --- | --- | --- |
| `lite` | Half of standard, rounded up | 0 |
| `standard` | 6–54, depending on duration | Up to 2 |
| `deep` | Twice standard | Up to 4 |
| `inspect` | Three times standard | Up to 6 |

### Pick the right OBS recording and microphone

If your first track is a mix and the second is the microphone, point MeetingAI at your existing recording folder. Audio tracks start at zero.

```sh
meetingai config set recordings-dir "./recordings"
meetingai config set recordings-audio-track 1
meetingai config show
meetingai brief --latest
```

- `--latest` checks the configured folder, otherwise the active OBS profile, then system video and desktop folders. Use `--latest "./recordings"` for a one-time override. Supply a file path if nothing changed in the last 30 minutes or the two newest candidates are within five seconds of each other.
- The microphone preference applies within the designated folder. `meetingai brief "demo.mkv" --audio-track 1 --lang en` pins a track and language for one run. Set `recordings-audio-track` or `recordings-dir` to `auto` to reset that preference.
- If speech is missing despite audible activity, check the warning and selected track. Automatic selection can check other tracks. A numeric `--audio-track` stays pinned. MeetingAI can recheck repetitive speech once. Tentative excerpts stay outside the transcript and must be verified before acting.

## Privacy and storage

MeetingAI decodes video, analyzes frames and transcribes speech locally. `setup` downloads model weights. An agent may forward any text and images it reads to its model provider. Check the content before sharing it.

- `meetingai brief "demo.mp4" --sensitive` skips shared stages, resume files and retained full keyframes. Local briefs, transcripts, previews and requested zooms persist **without encryption or redaction**. Private runs are excluded from automatic and bulk cleanup. For a single default private run, use `meetingai cache clear` followed by the full `p-…` ID printed on the receipt.
- `--no-cache` bypasses reuse and still writes results. `--out DIR` puts results under `DIR/runs/` or `DIR/private/` for you to manage. Ordinary custom runs can use shared stages. Pass the run directory to `look`.
- `meetingai cache list` shows managed runs. Use `meetingai cache clear <run_id>` for one. Normal runs are subject to automatic cleanup after 14 days or when the cache exceeds 5 GB.

<details>
<summary>Configuration and scripting</summary>

| Setting | Purpose |
| --- | --- |
| `MEETINGAI_HOME` or `MEETINGAI_CACHE_DIR` | Cache, models and settings |
| `MEETINGAI_RECORDINGS_DIR` | Override the configured recording directory |
| `MEETINGAI_FFMPEG` and `MEETINGAI_FFPROBE` | Paths to the two binaries |
| `HF_ENDPOINT` | Model download endpoint |

Use `meetingai brief --help` for options. Add `--json` for machine-readable results. `brief --json` includes paths and transcript content. Prefer the text receipt for agent workflows.

| Exit | Meaning |
| --- | --- |
| 0 | Complete or partial result. Check status and warnings. |
| 2 | Check arguments, path, recording selection, source changes or permissions. |
| 3 | Missing tool or speech model. Run `meetingai doctor`. |
| 4 | Unreadable or unfinished recording |
| 5 | Disk full or internal error |

</details>

## Reproduce the visual benchmark

Seven silent synthetic recordings contain 14 overlays lasting 0.3–1.5 seconds. This local run compared 2.1.0 with the [frozen 0.1.0 baseline](eval/baseline-v1.json).

| Version and mode | Detected | False alarms | In overview | Including planned details | Overview frames |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.1.0 (A) | 7/14 | 0 | 7/14 | 7/14 | 27 |
| 2.1.0 standard (C) | 14/14 | 0 | 13/14 | 14/14 | 27 |
| 2.1.0 deep (D) | 14/14 | 0 | 14/14 | 14/14 | 43 |

One standard-mode event needed a detail image for coverage. These checks measure detection, timing and crop geometry. They cannot establish text legibility, speech accuracy, agent comprehension or token savings. See the [evaluation guide](eval/README.md) for the scoring rules and human review protocol.

From a checkout with the CLI installed, use fresh output filenames.

```sh
meetingai eval run --variant C --out standard.json
meetingai eval run --variant D --out deep.json
meetingai eval compare eval/baseline-v1.json standard.json deep.json
```

### Development

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv -e ".[dev]"
uv run --no-project --python .venv ruff check src tests
uv run --no-project --python .venv ruff format --check src tests
uv run --no-project --python .venv pytest -q
```

[MIT License](LICENSE)
