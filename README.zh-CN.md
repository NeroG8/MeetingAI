# GlitchCue

[![Stable v2.2.0](https://img.shields.io/badge/release-v2.2.0-16825d.svg)](https://github.com/NeroG8/MeetingAI/releases/tag/v2.2.0)
[![CI](https://github.com/NeroG8/MeetingAI/actions/workflows/ci.yml/badge.svg)](https://github.com/NeroG8/MeetingAI/actions/workflows/ci.yml)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776AB.svg)](pyproject.toml)
[![License MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)

[English](README.md) · [简体中文](README.zh-CN.md)

**刚才那条报错写了什么？** GlitchCue 从本地录屏里找出一闪而过的提示，留下时间点和原尺寸局部截图，方便你和 Codex 或 Claude Code 一起核对。

![机器人走到门前，右上角闪过一条报错。GlitchCue 随后展示第 2.250 秒的局部截图。](docs/demo/glitchcue-zh.gif)

[5 秒原片](docs/demo/flash.mp4) · [分析简报](docs/demo/brief.md) · [画面拼图](docs/demo/sheet-1.jpg) · [原尺寸截图](docs/demo/E1.jpg)

游戏画面是专门制作的合成样例，分析结果来自已发布的命令行工具。**第 2.250 秒**的截图里写着 `E042 GATE_LOCKED` 和 `Switch 03 is offline.`，这条报错只出现了半秒。简报把区间显示到十分之一秒，发布时仅缩短了两处本地路径。

**GlitchCue 是 MeetingAI 的新展示名。** 仓库地址不变，安装包、命令和[可选技能](skills/meetingai/)仍叫 `meetingai`。已经装好的版本可以继续用。

### 什么时候值得用？

如果视频很短，问题一眼就能看出来，直接问支持视频的助手就够了。我做独立游戏时常遇到另一种情况，复现问题要花好几分钟，等我想起来截图，报错早就消失了。

| 操作时遇到的情况 | 能回头核对什么 |
| --- | --- |
| “转镜头的时候右上角闪了一下。” | 按事件编号回到原视频，按原分辨率读出报错。 |
| 角色落地后，你才说“刚才落地有点怪”。 | 自动回看可以从这句讲解向前找最多四秒，选出动作前后最多六张画面。 |
| 队友想确认你看到的现象。 | 可以只分享时间点和局部截图。整段 OBS 录屏留在本机，想看其他细节时还能继续查。 |

短暂的提示也可能漏检。截图可以证明当时显示了什么，具体原因还要结合代码判断。编程助手可能把它读取的图片和文字发送给模型服务商。

## 先试一下样例

**用编程助手安装**时，把下面这段话复制给能操作终端的 Codex 或 Claude Code。

```text
帮我安装 https://github.com/NeroG8/MeetingAI 里的 GlitchCue。
先检查 meetingai 命令、FFmpeg、FFprobe 和 meetingai 技能是否已装好。
下载或安装前先问我。只用仓库的 docs/demo/flash.mp4 做测试，
加上 --no-speech，告诉我报错出现的时间，并给我看实际截图。
```

**自己在终端里试**时，准备 Python 3.10+、[uv](https://docs.astral.sh/uv/) 和包含 FFprobe 的 FFmpeg。如果找不到命令，查看[安装指南](skills/meetingai/references/first-run.md)。[下载 flash.mp4](https://raw.githubusercontent.com/NeroG8/MeetingAI/main/docs/demo/flash.mp4) 后，在视频所在文件夹运行下面的命令。这一步不需要下载语音模型。

```sh
uv tool install https://github.com/NeroG8/MeetingAI/releases/download/v2.2.0/meetingai-2.2.0-py3-none-any.whl
meetingai --version
meetingai brief "flash.mp4" --no-speech
```

打开命令列出的 `brief.md` 和 `sheet-1.jpg`，再运行自己输出里 **Zoom** 后面的命令。演示中的 `meetingai look 5cd6b999 E1` 会列出两张截图的路径，打开第一张就能看到 `00:02.250` 的报错。你的运行编号可能不同。后续放大还需要原视频，请保留原文件。

### 让编程助手使用它

技能负责教助手调用工具，需要单独安装。装好 Node.js 后运行下方命令，或将[整个技能文件夹](skills/meetingai/)连同 `references/` 复制到助手的技能目录中。

```sh
npx skills add NeroG8/MeetingAI --skill meetingai
```

可以这样问：“看一下我刚录的视频。转镜头的时候右上角闪了一条警告，帮我找出时间点和截图。” 无声录屏可以让助手跳过语音识别。支持本地 `.mp4`、`.mkv`、`.mov`、`.webm` 和 `.avi` 文件。

### 需要分析讲解时再装语音模型

`setup` 会下载本地 Whisper 模型，默认在 CPU 上用 `small`，在 CUDA 上用 `large-v3-turbo`。把下面的 `demo.mp4` 换成你自己边操作边讲解的录屏。

```sh
meetingai setup
meetingai doctor
meetingai brief "demo.mp4"
```

<details>
<summary>旧版升级、NVIDIA 加速和 2.2.0 的其他改动</summary>

- 如果之前用 `uv tool` 安装，升级时在安装命令的 `install` 后面加上 `--force`，并更新技能。首次运行会重新生成简报，兼容的 2.1.0 画面扫描和语音转写缓存仍可复用。使用 0.1.0 旧脚本的用户还需移除 `--terms`。
- Windows 或 Linux 用户若需要 NVIDIA 加速库，可以改用 `uv tool install "meetingai[cuda] @ git+https://github.com/NeroG8/MeetingAI.git@v2.2.0"` 安装。
- 查看帮助、配置或缓存时加载的模块更少。长录屏可以复用讲解和画面的对应关系。多条音视频轨道缺少时长信息时，只需扫描一次。

</details>

## 找到要看的那一刻

先对照 `brief.md` 的时间线看拼图。录屏超过十分钟时，按简报链接阅读 `chapters/chNN.md`。需要更多细节时，再打开相关的 `evidence/S*.jpg`，查看局部放大、操作前中后对比或连续动作。光标疑似停留的位置只能作为线索，无法证明发生了点击。

把下方的 `7f3a9c21` 换成命令输出里的运行 ID，或用引号括起结果目录。用事件编号查闪现，用帧编号读小字。如果拼图恰好跳过了关键画面，可以直接指定时间点或时间段。

```sh
meetingai look 7f3a9c21 E1
meetingai look 7f3a9c21 F07 --crop bottom-right --ocr
meetingai look 7f3a9c21 01:10.125 01:10.625 --crop center
meetingai look 7f3a9c21 01:10-01:11 --fps 8 --max-frames 8 --keep-all
```

`--crop` 支持 `auto`、`full`、`top-right` 等方位，或百分比坐标 `X:Y:W:H`。可选的文字识别使用 Windows OCR 或 `PATH` 中的 Tesseract。重要文字请对照图片核实。`--keep-all` 会在帧数上限内保留相似画面。

### 什么时候看回放

如果简报中出现 `Automatic replay`，可以对照讲解时间、推测的动作时间和对应的 `evidence/S*.jpg`。例如，第 5.5 秒才说出的问题，可能指向第 3 秒附近的动作。原始讲解时间保持不变。看不清时，按简报中的 `look` 命令提取更密集的连续画面。

停顿可能来自录制过程，也可能是主动停手。提示太淡、动作太小、背景复杂或讲解太晚时，工具仍可能找错或漏掉，判断故障前请结合原视频核实。

### 控制看图数量

回看与其他细节图共用下表的数量上限。轻量模式跳过回看，标准、深度和检查模式每段录屏最多分别复查 1、2、3 个时间段。

默认的 `--mode auto` 会根据画面变化和讲解选择 `lite`、`standard` 或 `deep`。`inspect` 需要手动指定。要限制总览帧数，可以用 `meetingai brief "demo.mp4" --mode deep --max-frames 18`。

| 模式 | 总览帧数上限 | 每次运行可选的细节图 |
| --- | --- | --- |
| `lite` | 标准模式的一半，向上取整 | 0 张 |
| `standard` | 随录屏时长从 6 帧增至 54 帧 | 最多 2 张 |
| `deep` | 标准模式的两倍 | 最多 4 张 |
| `inspect` | 标准模式的三倍 | 最多 6 张 |

### 选择 OBS 录屏和麦克风

如果第一条音轨是混音，第二条是独立麦克风，可以按下面的方式设置。音轨从 0 开始编号，请把目录换成已有的录屏文件夹。

```sh
meetingai config set recordings-dir "./recordings"
meetingai config set recordings-audio-track 1
meetingai config show
meetingai brief --latest
```

- `--latest` 优先使用指定目录。没有配置时，会查找当前 OBS 配置中的录屏目录，再回退到系统视频和桌面目录。`--latest "./recordings"` 可以临时指定目录。如果过去 30 分钟没有录屏，或最新两条候选的修改时间相差不超过 5 秒，请直接指定文件路径。
- 麦克风偏好仅用于指定录屏目录内的文件。单次指定音轨和语言可以用 `meetingai brief "demo.mkv" --audio-track 1 --lang zh`。把 `recordings-audio-track` 或 `recordings-dir` 设为 `auto` 可重置对应选项。
- 明明有声音却没有转写时，先看提示和选中的音轨。自动选轨可以复核其他音轨，手动传入数字 `--audio-track` 则固定该轨。遇到异常重复，工具可以再核听一次。待核实的片段会单列在正文之外，确认前请勿当作指令执行。

## 隐私与文件留存

MeetingAI 在本地解码视频、分析画面和转写语音。`setup` 会联网下载模型。编程助手可能把它读到的文字和图片发给模型服务商，分享前请检查内容。

- `meetingai brief "demo.mp4" --sensitive` 跳过共享缓存和断点文件，不保留完整原始关键帧。简报、转写、预览和主动请求的放大图仍会留在本地，**不会自动加密或打码**。私密结果不参与自动或批量清理。要清理默认目录中的单次私密结果，在 `meetingai cache clear` 后加上输出中的完整 `p-…` 编号。
- `--no-cache` 跳过缓存复用，仍然会写出结果。使用 `--out DIR` 时，请自行管理 `DIR/runs/` 或 `DIR/private/`。普通自定义输出仍可使用共享缓存，放大时把结果目录传给 `look`。
- `meetingai cache list` 列出托管的普通结果。`meetingai cache clear <run_id>` 清理指定的一次运行。普通结果超过 14 天或缓存超过 5 GB 时，工具会自动清理。

<details>
<summary>环境变量和脚本调用</summary>

| 设置 | 用途 |
| --- | --- |
| `MEETINGAI_HOME` 或 `MEETINGAI_CACHE_DIR` | 缓存、模型与设置目录 |
| `MEETINGAI_RECORDINGS_DIR` | 临时覆盖录屏目录配置 |
| `MEETINGAI_FFMPEG` 和 `MEETINGAI_FFPROBE` | 两个程序的路径 |
| `HF_ENDPOINT` | 模型下载地址 |

运行 `meetingai brief --help` 查看选项。脚本可以加 `--json` 获取结构化结果。`brief --json` 包含文件路径和转写内容，编程助手通常只需先读终端的文字摘要。

| 退出码 | 含义 |
| --- | --- |
| 0 | 完成或部分完成，仍需检查状态与警告 |
| 2 | 检查参数、路径、录屏选择、源文件变动或权限 |
| 3 | 缺少工具或语音模型，运行 `meetingai doctor` |
| 4 | 文件无法读取或尚未停止录制 |
| 5 | 磁盘已满或内部错误 |

</details>

## 复现画面评测

7 段无声合成录屏共有 14 个持续 0.3 至 1.5 秒的弹窗。下面是本地运行 2.2.0 与[固定的 0.1.0 基线](eval/baseline-v1.json)的对比。

| 版本与模式 | 检出 | 误报 | 总览覆盖 | 含计划生成的细节图 | 总览帧数 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 0.1.0 (A) | 7/14 | 0 | 7/14 | 7/14 | 27 |
| 2.2.0 standard (C) | 14/14 | 0 | 13/14 | 14/14 | 27 |
| 2.2.0 deep (D) | 14/14 | 0 | 14/14 | 14/14 | 43 |

标准模式有一个弹窗需要靠细节图才能覆盖。测试只检查检出、选帧时间和裁剪范围，无法判断文字是否清晰、转写是否正确、编程助手是否理解需求或节省了多少 token。评分规则和人工盲评方法见[评测指南](eval/README.md)。

安装 CLI 后，在仓库根目录运行以下命令。每次评测请使用新的报告文件名。

```sh
meetingai eval run --variant C --out standard.json
meetingai eval run --variant D --out deep.json
meetingai eval compare eval/baseline-v1.json standard.json deep.json
```

### 本地开发

```sh
uv venv --python 3.12 .venv
uv pip install --python .venv -e ".[dev]"
uv run --no-project --python .venv ruff check src tests
uv run --no-project --python .venv ruff format --check src tests
uv run --no-project --python .venv pytest -q
```

[MIT 开源协议](LICENSE)
