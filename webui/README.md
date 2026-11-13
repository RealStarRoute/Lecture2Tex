# VidSum —— 本地视频语音转写 + GLM 智能总结

一个纯本地运行的工具：用本地已缓存的 **faster-whisper** 模型识别视频/音频中的语音（GPU 加速），
再调用智谱 **GLM-5.3-Flash** 生成分块总结，提供本地网页界面管理任务。

## 功能

- 🎬 支持常见音视频格式（mp4 / mkv / ts / flv / mp3 …），自动用 ffmpeg 抽取 16kHz 单声道音频
- 🎧 本地 ASR：faster-whisper（默认 large-v3，float16，GPU 优先；CUDA 环境异常时自动回退 CPU）
- 📝 产出：`transcript.srt` 字幕、`transcript.txt` 带时间戳全文、`transcript.json`
- 🤖 GLM-5.3-Flash 总结：长转写稿自动分块（map）→ 汇总（reduce），支持并发、失败重试
- ⏸ 断点续传：转写/分块摘要落盘缓存，失败或重启后可"从断点继续"，不重复烧 API
- 🖥 网页界面：目录浏览选文件、实时进度与日志、结果在线预览（Markdown 渲染）与下载

## 在 Lecture2Tex 仓库里（2026-11 并入）

VidSum 作为 `webui/` 并入讲义项目（`git subtree`，保留原提交历史），多了这些：

- **任务类型「完整讲义 PDF」**：在网页里选视频，后台跑仓库根目录的 `run.sh`
  （① 整板采集 → ② ASR → ③ OCR → ④ 手绘图 → ⑤ 互证 → ⑥ 写稿 → ⑦ PDF），
  任务详情显示当前在第几步，完成后可下载 `notes.pdf` / `notes.tex`。
  - 产物在 `outputs/<任务id>/work/`（视频以软链放进去，不复制）；流水线各步日志在 `work/logs/`。
  - 「讲义识别/写稿」**默认云端 API**（读 `steps/03_ocr/api_config.json`，或环境变量
    `DEEPSEEK_API_KEY`）；没配 key 时默认退回 **本地模型** = `run.sh --OCRlocal`，全程离线。
    语音转写（②）始终在本地，不上传。
  - 勾选「讲义完成后再生成一份总结」时，总结直接用流水线的转写（Qwen3-ASR + 板书上下文），
    不再用 whisper 识别一遍；已出过讲义的任务「重新总结」不会重跑流水线。
  - 取消任务会给整个流水线进程组发 SIGINT，`run.sh` 的 trap 会关掉它自己拉起的 llama-server。
- **总结默认「自动」**：配了智谱 API Key 就用智谱云端，没配就用本地 Qwen3-8B。
- **总结可以离线**：⚙ 设置 → 「总结用的大模型」选 **本地 Qwen3-8B**，用仓库约定的
  `~/llm` llama-server（与 `run.sh` 同一套参数，端口 8080）；没在跑会自动拉起、用完关掉，
  不需要 API Key。选「智谱 GLM」时讲稿会发到智谱——**带版权的课程内容请用本地模型**。
- **安全**：只接受本机同源页面的请求（校验 Host / Origin / Sec-Fetch-Site，POST 只收
  `application/json`），防止别的网页借浏览器改设置、把 API Key 和讲稿转发出去；
  文件名、模型回复写进页面前转义；公式渲染的 LaTeX 禁 shell-escape、只许读写工作目录。
- Python 解释器优先用 `~/venvs/scinote`（与主流水线同一个）。`run.sh` 为 whisper 注入的
  CUDA 库路径不会带进主流水线（各步在不同 venv，混用 cuDNN 会让 Qwen3-ASR 报
  `CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED`）。
- 实测（data/4，8 分钟）：网页提交「完整讲义 + 本地总结」→ 13 分 33 秒出 3 页 PDF + summary.md，
  结束后没有遗留 llama-server；中途取消会连同流水线进程组一起退出。
- 网页里的公式渲染需要 `latex` + `dvisvgm`（见上文系统依赖）；没装时显示公式源码，PDF 讲义不受影响。
- 测试：`cd webui && python -m unittest discover -s tests`

## 快速开始

```bash
./run.sh                # 默认 http://127.0.0.1:8322
./run.sh --port 9000    # 换端口
```

## 从零部署（新机器）

**1) 系统依赖**（Ubuntu/Debian 示例）：

```bash
sudo apt install ffmpeg \
  texlive-latex-base texlive-latex-extra texlive-fonts-recommended \
  texlive-xetex texlive-lang-chinese texlive-extra-utils \
  fonts-arphic-ukai        # 公式渲染（本地 LaTeX，无外部服务）
```
> 公式渲染为可选：不装 LaTeX 时总结正常，公式以源码形式显示。

**2) Python 依赖**（建议 conda/venv，Python ≥ 3.10）：

```bash
pip install -r requirements.txt
# GPU 加速转写（可选，需 NVIDIA 驱动）：
pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
```

**3) 首次下载 ASR 模型**（约 3GB，之后完全离线运行）：

```bash
HF_HUB_OFFLINE=0 ./run.sh
# 或手动预下载：
python -c "from huggingface_hub import snapshot_download; snapshot_download('Systran/faster-whisper-large-v3')"
```

**4) 配置 API Key**：

```bash
cp config.example.json config.json   # 编辑 api_key（智谱 open.bigmodel.cn 申请）
```
（也可启动后在网页 ⚙ 设置里粘贴）

**5) 启动**：`./run.sh` → 打开 http://127.0.0.1:8322

首次打开页面 → 右上角 **⚙ 设置** → 粘贴智谱 API Key（open.bigmodel.cn）→ **测试 GLM 连接** → 保存。

然后：选择音视频文件 → 语言/风格 → **开始转写并总结**。

## 配置

所有配置保存在 `config.json`（也可用环境变量 `ZHIPUAI_API_KEY` 覆盖 key）：

| 配置 | 默认 | 说明 |
|---|---|---|
| `asr.model` | faster-whisper-large-v3 | 本地 HF 缓存中的模型名或目录绝对路径 |
| `asr.device` | auto | auto / cuda / cpu |
| `asr.vad_filter` | true | VAD 静音过滤（长视频明显提速） |
| `asr.initial_prompt` | "" | 热词提示，帮助识别专有名词 |
| `llm.provider` | auto | auto（有 key 用智谱，否则本地）/ glm / local |
| `llm.model` | glm-5.3-flash | 智谱模型 code |
| `llm.chunk_chars` | 6000 | 长转写稿分块阈值（字符） |
| `llm.max_workers` | 2 | 分块摘要并发数 |
| `server.port` | 8322 | 网页端口 |

## 目录结构

```
vidsum/
├── run.sh              启动脚本（自动设置 CUDA 库路径）
├── server.py           HTTP 服务 + API
├── app/
│   ├── transcribe.py   ffmpeg 抽音频 + faster-whisper 转写
│   ├── summarize.py    GLM 调用 + 分块 map-reduce 总结
│   ├── jobs.py         任务线程、进度事件、断点续传
│   ├── config.py       配置读写
│   └── utils.py        SRT/文本生成、模型路径解析
├── web/index.html      前端单页
└── outputs/<任务id>/   audio.wav / transcript.* / summary.md / blocks/
```

## 常见问题

- **未找到模型**：模型需在 `~/.cache/huggingface/hub` 中（如 `models--Systran--faster-whisper-large-v3`），
  或在设置里填模型目录的绝对路径。
- **GPU 转写失败自动回退 CPU**：`run.sh` 已自动注入 pip `nvidia-*` 包的库路径；
  若仍失败（如驱动问题），任务会继续用 CPU 完成但速度慢很多。
- **GLM 401**：API Key 错误；在设置里重新粘贴并测试。
