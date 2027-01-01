# GlitchCue

[![Stable v2.2.0](https://img.shields.io/badge/release-v2.2.0-16825d.svg)](https://github.com/NeroG8/MeetingAI/releases/tag/v2.2.0)
[![CI](https://github.com/NeroG8/MeetingAI/actions/workflows/ci.yml/badge.svg)](https://github.com/NeroG8/MeetingAI/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![License MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[English](README.md) · [简体中文](README.zh-CN.md)

**What did that error say?** GlitchCue finds brief events in local screen recordings and gives you a timestamp and a native-size crop to check with Codex or Claude Code.

![A robot reaches a gate. A message flashes in the top right. GlitchCue shows the crop at 00:02.250.](docs/demo/glitchcue.gif)

[Original 5-second clip](docs/demo/flash.mp4) · [Brief](docs/demo/brief.md) · [Contact sheet](docs/demo/sheet-1.jpg) · [Full-size crop](docs/demo/E1.jpg)

The game scene is synthetic. The results are from the released CLI. At **00:02.250**, the crop shows `E042 GATE_LOCKED` and `Switch 03 is offline.` The message lasts half a second. The brief rounds the interval to tenths. We shortened the two local paths for publication.

**GlitchCue is the display name of MeetingAI.** The repository, package, command and [optional skill](skills/meetingai/) still use `meetingai`. Existing installs keep working.

### When is it worth using?

For a quick question about an obvious moment in a short clip, your assistant's video input may be enough. I built this while making an indie game because a bug could take minutes to reproduce and vanish before I could grab a screenshot.

| What happened | What you can check |
| --- | --- |
| “Something flashed when I turned the camera.” | Open the event ID to read the message at its original resolution. |
| “That landing looked wrong.” You say it **after** the jump. | Automatic replay can search up to four seconds back from a spoken cue and show up to six frames around the movement. |
| A teammate wants to check your finding. | Share just the relevant time and crop. Keep the full OBS recording local and return to it for more detail. |

GlitchCue can miss a brief event. A screenshot tells you what appeared. Check the code before deciding why. Your assistant may send any images or text it opens to its provider.

## Try the demo

**With a coding agent**, paste this into Codex or Claude Code with terminal access.

```text
Help me set up GlitchCue from https://github.com/NeroG8/MeetingAI.
Check the meetingai CLI, FFmpeg, FFprobe and the meetingai skill first.
Ask before downloads or installs. Use only the repo's docs/demo/flash.mp4
with --no-speech. Show me when the message flashed and the actual crop.
```

**From a terminal**, use Python 3.10+, [uv](https://docs.astral.sh/uv/) and FFmpeg with FFprobe. See the [setup guide](skills/meetingai/references/first-run.md) if a command is missing. [Download flash.mp4](https://raw.githubusercontent.com/NeroG8/MeetingAI/main/docs/demo/flash.mp4) and run these commands in its folder. No speech model is needed.

```sh
uv tool install https://github.com/NeroG8/MeetingAI/releases/download/v2.2.0/meetingai-2.2.0-py3-none-any.whl
meetingai --version
meetingai brief "flash.mp4" --no-speech
```

Open `brief.md` and `sheet-1.jpg` at the paths shown. Run the **Zoom** command from your own output. In the demo, `meetingai look 5cd6b999 E1` prints two crop paths. Open the first one at `00:02.250`. Your run ID may differ. Keep the recording for follow-up requests.

### Connect a coding agent

The skill teaches the agent how to use the CLI. Install it separately using Node.js, or copy the entire [skill folder](skills/meetingai/) including `references/` into your agent's skills directory.

```sh
npx skills add NeroG8/MeetingAI --skill meetingai
```

Try asking “Check my latest screen recording. What warning appeared when I turned the camera? Show me the time and the image.” For a silent recording, ask it to skip speech. Supported local files include `.mp4`, `.mkv`, `.mov`, `.webm` and `.avi`.

### Add narration when you need it

`setup` downloads a local Whisper model, typically `small` on CPU or `large-v3-turbo` on CUDA. Replace `demo.mp4` with your own narrated recording.

```sh
meetingai setup
meetingai doctor
meetingai brief "demo.mp4"
```

<details>
<summary>Upgrading, NVIDIA support and other 2.2.0 changes</summary>

- For an existing `uv tool` install, add `--force` after `install` when upgrading and refresh the skill. The first run rebuilds the brief and can reuse compatible 2.1.0 scan and transcription data. Remove `--terms` from 0.1.0 scripts.
- For the optional NVIDIA libraries on Windows or Linux, use `uv tool install "meetingai[cuda] @ git+https://github.com/NeroG8/MeetingAI.git@v2.2.0"` instead of the wheel.
- Help, config and cache commands load fewer modules. Long recordings reuse cue alignment. A single scan can recover missing durations for multiple tracks.

</details>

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

### When to open a replay

Look under `Automatic replay` for the spoken time, the estimated time of the movement and the matching `evidence/S*.jpg`. For example, a comment at 00:05.500 might point to a stop near 00:03.000. The speech timestamp stays unchanged. If the strip is inconclusive, use the suggested `look` command to inspect a denser sequence.

A pause may come from recording or an intentional stop. Faint overlays, small movements, busy backgrounds and late narration can produce a missed or unrelated result. Check the original before diagnosing a bug.

### Choose how many images to review

Replays count toward the detail image limits below. Lite skips replays. Standard, deep and inspect check at most one, two and three windows per recording, respectively.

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

Seven silent synthetic recordings contain 14 overlays lasting 0.3–1.5 seconds. This local run compared 2.2.0 with the [frozen 0.1.0 baseline](eval/baseline-v1.json).

| Version and mode | Detected | False alarms | In overview | Including planned details | Overview frames |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.1.0 (A) | 7/14 | 0 | 7/14 | 7/14 | 27 |
| 2.2.0 standard (C) | 14/14 | 0 | 13/14 | 14/14 | 27 |
| 2.2.0 deep (D) | 14/14 | 0 | 14/14 | 14/14 | 43 |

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
