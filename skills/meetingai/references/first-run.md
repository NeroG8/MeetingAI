# GlitchCue first run

GlitchCue uses the `meetingai` command. The optional skill and the CLI install separately.
For the skill, check your agent's existing skills before running
`npx skills add NeroG8/MeetingAI --skill meetingai` with Node.js. For manual installation,
copy the complete [meetingai directory](../) including `references/` to your agent's skills folder.

Check what is already installed. Explain what is missing and why. Install only what
the user authorized, using their preferred package manager and location. For a
check-only request, report the findings and stop.

## Check the commands

1. Locate `meetingai` with PowerShell `Get-Command meetingai` or POSIX `command -v meetingai`.
   If absent and uv is installed, check `uv tool dir --bin` for an existing launcher.
   Use its absolute path if needed. Run `meetingai --version` once found.
   If it exists but fails to start, report the error before attempting a reinstall.
2. Verify `ffmpeg -version` and `ffprobe -version`, respecting any `MEETINGAI_FFMPEG`
   and `MEETINGAI_FFPROBE` paths. Both tools are required even for silent video.
   A stale override takes precedence over PATH. Check it before proposing an install.

## Fill only the gaps

- For either missing media tool, install FFmpeg. Common options are `winget install Gyan.FFmpeg`
  on Windows, `brew install ffmpeg` on macOS and `sudo apt install ffmpeg` on Debian or Ubuntu.
  Confirm any required elevation first.
- For a missing CLI, check for Python 3.10+ and uv. The default command below installs
  the CLI and its dependencies. uv may also download Python if needed.
  If uv is missing, [installation options](https://docs.astral.sh/uv/getting-started/installation/)
  include `winget install --id=astral-sh.uv -e` on Windows, `brew install uv` on macOS
  and `pipx install uv` where pipx is available. For users who prefer pip, skip uv
  and use `python -m pip install` with the same wheel URL in their chosen environment.

```sh
uv tool install https://github.com/NeroG8/MeetingAI/releases/download/v2.2.0/meetingai-2.2.0-py3-none-any.whl
```

Repeat the affected checks. If a command still fails, report the exact failure and
next step. Avoid forcing upgrades or changing shell startup files.

## Verify the first result

From a MeetingAI checkout, run `meetingai brief "docs/demo/flash.mp4" --no-speech`.
If only the skill is installed and the user requests the demo, use the
[public sample](https://raw.githubusercontent.com/NeroG8/MeetingAI/main/docs/demo/flash.mp4)
with download permission. Save it to a new temporary folder and run
`meetingai brief "flash.mp4" --no-speech` there. Otherwise use an explicitly supplied
test clip or stop after the command checks if no test clip is available.
Never use `--latest` for an installation test. Verify the receipt, `brief.md` and an
overview sheet. For a flash, run `meetingai look <run> E1` with the actual run and event IDs.

For narration, run `meetingai doctor` only after the CLI works. If only the speech model
is missing, doctor exits 3 but `--no-speech` still works. With approval for the model download, run
`meetingai setup` then `meetingai doctor`. Resume the original request using the same
recording and privacy options. State explicitly if narration was skipped.
