# MeetingAI evaluation

**先测画面，再测理解。** `eval run` 默认只用本地合成素材，分别记录弹窗检测和选帧覆盖。真实首答正确率、纠错、时间和费用要用人工盲评的 `--agent-log`，缺失值保留为 `null`。所有命令都不会调用远程模型、清理用户缓存或覆盖同名报告。

## 1. Local visual benchmark

Run from the checkout root with the installed v2 CLI, FFmpeg (lavfi, drawbox, libx264) and FFprobe. Reports are optional. Use a new filename for each run.

```text
meetingai eval run --variant B --out b.json
meetingai eval run --variant C --out c.json
meetingai eval run --variant D --out d.json
meetingai eval run --variant E --out e.json
meetingai eval compare eval/baseline-v1.json b.json c.json d.json e.json --json
```

| Arm | Policy |
| --- | --- |
| A | Frozen MeetingAI v0.1.0 pre-v2 scan and frame selection |
| B | v2 scan and standard frame selection only |
| C | v2 standard frame selection with automatic detail planning, the benchmark default |
| D | v2 deep frame selection and detail planning |
| E | Full frames at 0, 15, 30… seconds. No flash detector |

The A report in this directory was produced with v1 commit `228e2b8`. To remeasure A on the same hardware, point a trusted Python environment at that checkout's `src` directory and run the **v2** script `python eval/run_v1.py --out a-local.json`. The script loads the v1 package before adding the evaluation modules. The v2 CLI rejects synthetic A runs to prevent relabeling the current algorithm.

Seven silent 960×540, 30 fps H.264 clips last 95 seconds altogether. The fixtures include static UI, a small moving cursor surrogate, motion without popups and 14 overlays lasting 300–1500 ms. Seven overlays appear over FFmpeg's moving test pattern. Flash windows and pixel boxes are fixed in [eval_visual.py](../src/meetingai/eval_visual.py) before inference. The harness generates files under a private temporary directory and removes only its fixtures. It bypasses the ordinary run cache.

* **Detection** counts one-to-one matches. Time overlap must cover at least 45% of the longer interval. Box intersection over union must reach 0.10 to allow for quantized blocks. Unmatched predictions, including duplicates, count as false alarms. No detector gives null metrics.
* **Overview** counts each event with at least one selected frame in its half-open time window, even if the detector missed it. **Coverage** also accepts a planned detail time inside that window whose crop contains at least 75% of the marked area. These measures do not establish legibility, interpretation, or a correct response.
* **Images** count nine overview frames per sheet and one image per planned detail strip. The time measured covers visual scanning, selection and planning. It excludes generation, probing, rendering, ASR, reading and answering. E times only timestamp generation. Do not use these timings for the 1080p end-to-end target.
* FFmpeg builds, hardware decoding, and concurrent work can affect timings and scores. Record versions and use the same host, a fresh process and multiple trials. Keep real holdout recordings separate from these development fixtures.

## 2. Paired human evaluation

Prepare a ground-truth checklist before looking at responses. Use clean, authorized recordings without credentials, private conversations or unpublished code. Keep recordings and answer text out of version control. Evaluate each arm in fresh agent contexts with a fixed model, reasoning effort, task prompt, instruction budget, allowed tools and correction limit. Randomize the order and hide arm names from the scorer. Use identical transcripts when isolating visual differences. Include the raw transcript with E. The offline scorer never sends a recording to an agent.

| ID | Task | A check the grader should make |
| --- | --- | --- |
| T01 | Static screen and long narration | Retain the last spoken constraint |
| T02 | Gameplay bug | Distinguish expected and actual behavior |
| T03 | 300 ms toast | Identify text, time and location |
| T04 | Moving background with UI error | Identify the affected control |
| T05 | Pointing with the mouse | Distinguish neighboring controls |
| T06 | Chinese and English names | Preserve exact symbols and terms |
| T07 | Multiple requests | Recover every requested change |
| T08 | Code error | Verify message and line number |
| T09 | Model animation | Identify affected joint, timing and direction |
| T10 | Silent demonstration | Avoid invented spoken instructions |
| T11 | Longer than ten minutes | Check requirements across chapters |
| T12 | Mid-recording correction | Apply only the final intended value |

A first response can use several autonomous tool calls. It succeeds only if every requirement, associated object, number and constraint is correct, with no unsupported claims or extra edits, before any user correction. A clarification that needs user input counts as another round. Record the complete answer state after each round. Stop at the first correct state or at the fixed cutoff. Keep unsuccessful trials in the denominator and in spending totals.

Use a separate UTF-8 JSONL file per variant, one object per task and cache state. The following **invented format example** demonstrates one missed requirement, then a correction. Replace all values with actual observations.

```json
{"variant":"C","task":"clip07-run1","scenario":"T07","model":"model-version","protocol":"blind-v1","cache":"cold","width":1920,"height":1080,"duration_ms":240000,"preprocess_ms":12560,"requirements":["R1","R2"],"flashes":{"expected":1,"hits":1,"false":0},"rounds":[{"covered":["R1"],"errors":0,"invented":0,"elapsed_ms":8100,"images":2,"look_calls":1,"tokens":null,"cost_usd":null},{"covered":["R1","R2"],"errors":0,"invented":0,"elapsed_ms":4200,"images":1,"look_calls":0,"tokens":null,"cost_usd":null}]}
```

* Use stable pseudonymous task and requirement IDs. A task ID must identify the same trial, recording and prompt across arms. Give repeats distinct IDs. Set `protocol` to a versioned combination of prompt, rubric, model settings and test environment. Pairing rejects mismatched metadata.
* `cold` means no pre-existing result or stage for that input. Use a separate test home and locally installed models. `warm` repeats the identical request with cached results. Keep a fresh agent context for each. Never clear unrelated user runs.
* `preprocess_ms` measures initial local preparation once. Each `elapsed_ms` is additional time until the user's verdict, including reading, tool calls, follow-ups and rework. Exclude unrelated idle time. Use positive integer milliseconds. `images` counts images actually viewed, including repeats. `look_calls` counts invocations. `errors` counts incorrect claims beyond omissions. Record the number of unrequested changes or invented requirements separately in `invented`. Each counts as an error. Do not also put it in `errors`. Legacy logs may combine both in `errors` and omit `invented`. The separate first-answer rate is the fraction of tasks with at least one invented requirement. It is null if any first answer in a group lacks this label.
* `tokens` and `cost_usd` are incremental provider totals per round across every model call, including images, tools, cached input and output. Avoid double-counting categories already included by the provider. Use null for missing measurements. A missing value makes that aggregate unavailable. USD tracks reported charges only. Human effort and local compute remain separately visible in time.
* Optional `flashes` counts labelled 0.3–1.5 s events, matched detections and extra predictions. If unmeasured, omit the object. Missing measurements suppress the group's detection scores.
* The reports retain IDs and counts. Keep private text out of all fields. Use `--json` or `--out` to inspect full denominators, omitted scenarios and per-cache metrics.

```text
meetingai eval run --agent-log a-graded.jsonl --out a-graded.json
meetingai eval run --agent-log c-graded.jsonl --out c-graded.json
meetingai eval compare a-graded.json c-graded.json --json
```

**Cost per correct task** divides total time, tokens or charges, including failures and corrections, by the number of tasks eventually correct. No successes yield null. First-answer accuracy uses all tasks. First-answer requirement recall divides covered requirements across tasks by all labelled requirements. First-answer error rate counts tasks with at least one incorrect claim.

The sample targets are 90% first-answer accuracy, 95% requirement recall, 90% flash recall and C total tokens at most 1.3 times A for paired tasks. For 1920×1080 footage lasting 235–245 seconds, report median and maximum local preparation times. Each sample should meet 25 seconds cold or 1 second warm. These targets describe measured samples only. Inspect missing scenarios and raw counts before interpreting a percentage. A synthetic result cannot certify real agent quality or cost.
