# MeetingAI

[![CI](https://github.com/NeroG8/MeetingAI/actions/workflows/ci.yml/badge.svg)](https://github.com/NeroG8/MeetingAI/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)

**录屏讲一遍，AI 就能看懂。**

[English](README.md) | [简体中文](README.zh-CN.md)

![MeetingAI 首屏示意：OBS 游戏录屏转为 3x3 拼图、1:1 闪现报错裁剪与 AI 诊断闭环](docs/assets/hero.png)

> **为什么做这个：** 最近我一直在制作自己的独立游戏，经常用 OBS 录制玩游戏的视频给 Agent 看哪里出了问题。但直接把视频丢给像 GPT 这样的模型阅读非常缓慢、消耗 token 也很大，所以我创建了这个 Skill，核心目的就是减少 AI 理解录屏视频所消耗的时间和 token。

在本地把录屏（`.mp4`、`.mkv`、`.mov`、`.webm`、`.avi`）整理成带时间点句柄的文字稿（`brief.md`）和高清晰度拼图（`sheet-*.jpg`），交给 Claude Code、Codex CLI、Cursor、Windsurf、Antigravity 等能运行命令并看图的 AI Agent 阅读。不用打大段文字描述 Bug，也不用直接传几百 MB 原始视频。

---

## 核心特性

- **模型不支持视频也能用** — 让仅支持文本+图片的编程 Agent（如 Claude Code、Codex CLI）也能看懂带讲解或静默的本地录屏，用少量拼图代替整段原视频。
- **检查整段画面变化，不只是定时截图** — 480px 24×14 网格差分扫描全片变化，采用覆盖优先的两轮选帧策略；长时间静止自动合并（`screen unchanged, still F07`），并自动避开最后 1.5 秒防止拍到录屏软件“停止录制”按钮（若最后 1.5 秒内出现变化，会在 Highlights 附注查看命令）。
- **自动捕捉 0.25–2.2 秒闪现事件** — 主动识别一闪而过的报错弹窗、toast 与 tooltip（`E1 FLASH @top-right`）并记录区域坐标，同时过滤移动鼠标光标误报。
- **代码小字 1:1 原生裁剪不糊边** — 通过 `meetingai look <run> F07 --crop bottom-right` 或 `meetingai look <run> E1` 输出原生像素裁剪（长边 ≤ 1568px，JPEG 4:4:4 采样，深色 IDE 里的彩色代码与红字报错清晰锐利），回执精确到毫秒时间戳。
- **独立子进程本地语音转写** — FFmpeg 有界流式管道直出 PCM 绕开 PyAV 兼容坑；隔离的独立子进程跑 `faster-whisper`（GPU 默认 `large-v3-turbo` `float16`，CUDA 异常自动降级 CPU `int8`——优先用已安装的 `small`，否则直接复用现有模型）；支持中英混说多窗口语言投票，超 120 秒自动分段保存断点，超时重跑可续接。
- **跨平台、无常驻进程** — 一套 Python CLI + 薄 `SKILL.md` 覆盖 Windows、macOS、Linux。采用分阶段缓存，修改 `--terms` 仅重跑语音转写、不重扫画面。

---

## 前置条件

- **Python 3.10+** 与 **[uv](https://docs.astral.sh/uv/)**（或 `pipx` / `pip`）
- 系统已安装 **FFmpeg 与 FFprobe**（或通过 `MEETINGAI_FFMPEG` / `MEETINGAI_FFPROBE` 指定路径）：
  - Windows：`winget install Gyan.FFmpeg`（或 `scoop install ffmpeg`）
  - macOS：`brew install ffmpeg`
  - Ubuntu / Debian：`sudo apt install ffmpeg`
- **Node.js**（仅在使用 `npx skills add` 安装 Skill 时需要）

---

## 快速开始

以下命令请逐行运行（兼容 bash、zsh、PowerShell 5.1 与 PowerShell 7）：

### 1. 安装 CLI

```text
uv tool install git+https://github.com/NeroG8/MeetingAI
```

*（Windows/Linux 有 NVIDIA 显卡可安装 CUDA 依赖：`uv tool install "meetingai[cuda] @ git+https://github.com/NeroG8/MeetingAI"`。若安装后终端提示找不到 `meetingai`，请运行 `uv tool update-shell` 并重开终端。）*

### 2. 一次性下载语音模型并自检

```text
meetingai setup
```

可选参数：`meetingai setup [--model auto|large-v3-turbo|small|base|tiny] [--device auto|cuda|cpu] [--no-smoke]`。

国内网络下载较慢时，可先设置镜像再执行：

- **PowerShell**：
  ```powershell
  $env:HF_ENDPOINT = "https://hf-mirror.com"
  meetingai setup
  ```
- **bash / zsh**：
  ```bash
  export HF_ENDPOINT="https://hf-mirror.com"
  meetingai setup
  ```

*（如果只想先看画面不转语音，无需下载模型，直接运行 `meetingai brief "<视频路径>" --no-speech` 即可。）*

### 3. 安装 Agent Skill

```text
npx skills add NeroG8/MeetingAI
```

### 4. 开始“给 AI 开会”

录一段屏讲清楚遇到的问题或想改的界面，然后直接对你的 AI 编程助手说：

> “看下我刚录的视频，把里面的问题修了。”

Agent 会自动运行 `meetingai brief --latest`，先看 `brief.md` 和拼图，遇到看不清的报错或闪现弹窗再用 `meetingai look` 局部放大，核对要点后直接开始干活。

---

## 常用命令

### `meetingai brief` — 生成时间线简报与拼图

```text
meetingai brief "path/to/recording.mp4"
meetingai brief --latest
meetingai brief "path/to/recording.mp4" --terms "useEffect, Zustand, ShaderMaterial"
meetingai brief "path/to/recording.mp4" --lang zh --model small --audio-track 0
meetingai brief "path/to/recording.mp4" --no-speech
meetingai brief "path/to/recording.mp4" --out ./.meetingai
meetingai brief "path/to/recording.mp4" --no-cache
```

- `--latest [DIR]` 自动选择最近 30 分钟内的新录屏（不传目录时自动查找系统默认视频/桌面目录，含 Windows 的 `Videos/Captures`、`Videos/Screen Recordings` 与 Linux 的 `Videos/Screencasts`；若超过 30 分钟会列出最近 5 个候选并退出 `2`，防止误选旧视频）。
- `--terms "..."` 传入逗号分隔的项目专有名词提升识别率（受 Whisper 紧凑提示词 80 字节 / 120 字符预算约束，约支持 10 个以内短词，超出部分会在 stderr 提醒并截断），也支持在项目目录放 `.meetingai/terms.txt`（每行一个词）。
- `--lang` 手动指定语种（`auto`/`zh`/`en` 等）；`--model` 指定已缓存模型；`--audio-track` 指定从 0 开始的音轨序号；`--no-cache` 跳过缓存重算。
- `--out DIR` 将结果保存在 `DIR/runs/<run_id>/`，并在 `DIR/runs/.gitignore` 自动写入 `*` 防止敏感截图误提交。`--out` 产物由用户自行管理，不参与自动清理，也不会被 `meetingai cache clear` 删除，用完手动删 `DIR/runs/` 即可。
- 超过 10 分钟的长录屏自动拆分为 `chapters/ch01.md`..`chNN.md`，`brief.md` 仅保留摘要与章节目录。

### `meetingai look` — 按句柄放大细节或连拍

```text
meetingai look 7f3a9c21 E1
meetingai look 7f3a9c21 F07 --crop bottom-right
meetingai look 7f3a9c21 01:12-01:15 --fps 4 --max-frames 12
meetingai look 7f3a9c21 F03 --crop 58:0:42:28
```

- 统一支持帧句柄（`F07`）、闪现事件（`E1`）、时间点（`01:12.4`、`1:02:03.4`）与区间（`01:12-01:15`），一次可传多个目标并先做全量校验。
- `--crop` 支持 `auto`（事件或带变化区域的帧自动留边裁剪，无区域则全帧）、`full`、方位名（`top-left`、`top-right`、`bottom-left`、`bottom-right`、`center`、`left`、`right`、`top`、`bottom`）或百分比 `X:Y:W:H`（`0–100`，使用冒号避免 PowerShell 拆参）。

### `meetingai doctor` 与 `meetingai cache`

```text
meetingai doctor
meetingai cache list
meetingai cache clear <run_id>
meetingai cache clear --older-than 7d
meetingai cache clear --all
meetingai cache clear --include-models
```

- 下次运行 `brief` 时，会自动清理 `MEETINGAI_HOME` 下超过 14 天或总计超过 5 GB 的受管运行记录及过期孤立阶段缓存。
- `--include-models` 只清理带有 MeetingAI 归属标记的 Whisper 模型目录（不误删共享目录中的其他文件）；可单独传入，也可配合 `--all` / `--older-than` 使用。

---

## 实测耗时参考

以下数据实测于 Windows 10 + NVIDIA RTX 5070（1080p 30fps 真实中文技术录屏，`large-v3-turbo` `float16`，含全文件 SHA-256 指纹校验）：

| 录屏样本 | 首次冷跑（画面扫描 + 语音转写 + 拼图） | 缓存命中 | 单次 `look` 放大 / 连拍 |
| --- | --- | --- | --- |
| 3 分 52 秒（254 MB，1080p） | 约 14.5 秒 | 0.3 秒 | 0.4–0.7 秒 |
| 54 秒（63 MB，1080p） | 约 9.7 秒 | 0.2 秒 | 0.4–0.7 秒 |

---

## 隐私与数据边界

- **MeetingAI 自身严格本地运行**：视频解码、画面差分、闪现检测、Whisper 语音转写和缓存全部在你的电脑本地完成。MeetingAI 不收集任何遥测数据，也不上传任何音视频文件。联网仅发生在执行 `meetingai setup` 下载 Hugging Face 模型权重时（支持 `HF_ENDPOINT` 镜像，也可将已下载的 CTranslate2 模型放到 `<MEETINGAI_HOME>/models/<model_name>/`）。
- **AI Agent 读取的部分**：当你的编程 Agent 打开 `brief.md`、`sheet-*.jpg` 或 `look` 裁剪图时，这些被打开的文字和图片会按该 Agent 自身的隐私策略发送给对应的模型服务商。
- **随时清除敏感录屏**：受管记录可随时运行 `meetingai cache clear <run_id>` 立即删除，或运行 `meetingai cache clear --all` 清空全部受管运行与阶段缓存。使用 `--out DIR` 输出的目录需手动删除。

---

## 环境变量配置

| 变量 | 用途 |
| --- | --- |
| `MEETINGAI_HOME`（或 `MEETINGAI_CACHE_DIR`） | 自定义缓存与模型目录（例如 Windows 不想占 C 盘可设为 `D:\meetingai-cache`） |
| `MEETINGAI_FFMPEG` / `MEETINGAI_FFPROBE` | 手动指定 `ffmpeg` / `ffprobe` 可执行文件路径 |
| `HF_ENDPOINT` | 指定 `meetingai setup` 下载模型时使用的 Hugging Face 镜像地址 |
| `MEETINGAI_ASR_FACTORY` | 仅供测试注入自定义 ASR 后端的钩子（`module:Class`），会从调用环境导入模块，切勿在不可信项目中设置 |

## 退出码约定

所有命令均支持 `--json`（stdout 输出单行 ASCII 转义 JSON，报错同样返回结构化 JSON，避免 Windows 终端编码乱码）。

| 退出码 | 含义 |
| --- | --- |
| `0` | 成功（`complete` 或 `partial`，若为 `partial` 请查看缺失原因） |
| `2` | 参数错误、文件/句柄不存在、源视频已被修改、权限不足，或 `--latest` 超时需确认 |
| `3` | 缺少 `ffmpeg`/`ffprobe`、缺少语音模型，或 `doctor` 提示 `SETUP NEEDED` |
| `4` | 视频损坏、无视频流，或疑似仍在录制尚未写完 |
| `5` | 磁盘空间不足或未预期内部错误 |

---

## 本地开发与评测

```text
uv venv --python 3.12 .venv
uv pip install --python .venv -e ".[dev]"
uv run --no-project --python .venv ruff check src tests
uv run --no-project --python .venv ruff format --check src tests
uv run --no-project --python .venv pytest -q
```

Agent 真实理解力评测方法见 [eval/README.md](eval/README.md)。

## 开源协议

[MIT](LICENSE)
