# MeetingAI Evaluation Guide

Unit tests verify invariants on synthetic clips; this guide defines how to measure whether
an AI coding agent actually understands real screen recordings faster and more accurately
than a naive interval-sampling baseline.

## 1. Recommended Public Benchmark Set (10–12 Recordings)

Record or curate short, clean recordings containing **zero secrets, tokens, or proprietary
code**, covering:

1. **Web UI bug + transient toast** (0.3–0.8s error banner in a corner)
2. **IDE stack trace + small code diff** (dark theme colored syntax, 1080p/1440p)
3. **Silent repro** (no microphone track — visual state transitions only)
4. **Static screen + long narration** (verifies static collapse `unchanged, still FXX`)
5. **Fast cursor movement across UI** (verifies cursor anti-false-positive filter)
6. **Bilingual Chinese + English technical narration** (code-switched symbols & repo names)
7. **3D / game editor viewport orbit** (continuous motion vs scene cuts)
8. **Micro-clip (< 5s)** (15 fps scan path)
9. **Long walkthrough (> 12 min)** (chaptered `chapters/chNN.md` navigation)
10. **Recording ending with OBS / recorder Stop button** (verifies tail 1.5s guard)

## 2. Scoring Rubric (5 Ground-Truth Questions per Clip)

For each recording, prepare 5 objective questions (e.g., exact error text, exact timestamp
of a flash, which control failed, which parameter value was shown, what the speaker asked to
change) and compare **MeetingAI** against a fixed-interval baseline (e.g., 1 frame every
15s + raw transcript):

| Metric | Target |
| --- | --- |
| Question accuracy | Higher than fixed-interval baseline |
| Vision tokens consumed (overview + `look` calls) | <= baseline |
| Transient flash recall (0.3–1.5s UI events) | >= 90% |
| Flash false positives | <= 1 per minute |
| Domain term recognition with `--terms` | Measurable improvement vs without `--terms` |
| Agent protocol adherence (`SKILL.md`) | Reads `brief.md` + sheets first; skips `manifest.json` and raw `frames/` |

## 3. Running a Reproducible Local Timing Check

Run each command on its own line (first `brief` warms the cache, second measures cache hit):

```text
meetingai doctor --json
meetingai cache clear --all
meetingai brief "sample.mp4" --json
meetingai brief "sample.mp4" --json
meetingai look <run_id> E1 --json
```

Inspect `timings_ms` inside `manifest.json` (`probe`, `scan`, `asr`, `keyframes`, `sheets`,
`brief`, `total`) to catch performance regressions across releases.
