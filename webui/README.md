# Lecture2TeX WebUI —— 课程视频讲义生成与学习工作台

一个纯本地运行的工具：用本地已缓存的 **faster-whisper** 模型识别视频/音频中的语音（GPU 加速），
再调用智谱 **GLM-5.3-Flash** 生成分块总结，提供本地网页界面管理任务。

## 功能

- 🎬 支持常见音视频格式（mp4 / mkv / ts / flv / mp3 …），自动用 ffmpeg 抽取 16kHz 单声道音频
- 🎧 本地 ASR：faster-whisper（默认 large-v3，float16，GPU 优先；CUDA 环境异常时自动回退 CPU）
- 📝 产出：`transcript.srt` 字幕、`transcript.txt` 带时间戳全文、`transcript.json`
- 🤖 GLM-5.3-Flash 总结：长转写稿自动分块（map）→ 汇总（reduce），支持并发、失败重试
- ⏸ 断点续传：转写/分块摘要落盘缓存，失败或重启后可"从断点继续"，不重复烧 API
- 🖥 网页界面：上传本机音视频或目录浏览选文件、实时进度与日志、结果在线预览（Markdown 渲染）与下载

## 服务化运行（批次 1：Server + 独立 Worker）

讲义任务现在可以走持久化队列：浏览器/API 与流水线执行分开，关掉浏览器或重启 API Server 不会杀掉正在跑的 Worker。

```bash
cd webui
./run.sh                         # API Server + 静态前端（WEBUI_QUEUE 默认 1）
./run_worker.sh                  # 另开终端：流水线 Worker（单 GPU 一个执行槽）
```

- 队列数据库默认 `~/lecture2tex-webui/queue.sqlite3`（放 Linux 文件系统，避免 drvfs 上的 WAL 锁问题），可用 `WEBUI_QUEUE_DB` 覆盖。
- `mode=notes`（完整讲义）和 `mode=summary`（转写/总结）都走同一队列；Worker 直接复用现有 `_exec_notes` / `_exec_summary`。
- 任务事件用数据库自增 ID 游标，刷新页面后用 `/api/jobs/{id}?after=...` 续读；任务详情包含 `stages`。
- 支持原始字节分块续传：`POST /api/upload/chunk`，请求头 `X-Upload-Id / X-Upload-Name / X-Upload-Offset / X-Upload-Total`；offset 不匹配返回 409 和当前 `offset`。前端对大于 8 MB 的文件自动走分块上传，失败按原 offset 重试 3 次。
- Worker 在每次进入下一步时写 `work/.pipeline_manifest.json`（已完成步骤 + 视频指纹 + backend/mode + 关键产物 SHA-256）；任一哈希不符则整条重跑。重试时按清单选择 SKIP：例如采集后失败从 ASR 续跑、OCR 后失败从提图续跑、TeX 后失败只编译。视频或 backend/mode 改变时清单失效，整条重跑。
- 取消写 `cancel_requested`，Worker 心跳发现后终止整个流水线进程组；重试用 `/api/jobs/{id}/retry`。
- `WEBUI_QUEUE=0 ./run.sh` 可退回旧的内存任务执行（仅用于兼容/排查）。
- 第一版限制：一个 Worker、一条 GPU 流水线；Worker 异常退出后任务进入 `interrupted`，需要显式 retry；阶段级产物复用尚未实现。

### 零板书回归（data/3/16 考试课，约 2 小时）

- 0 块板 → audio-only 降级路径
- PDF **2 页**
- 总耗时 **10m36s**（采集 7.9m、ASR 2.2m，无 OCR/提图）
- 任务 `succeeded`，证明 0 板任务不会卡在 OCR/提图

### 批次 1 实测（data/3/2，约 2 小时课程）

| 阶段 | 用时 |
|---|---:|
| ① 整板采集 | 454.3s |
| ③ OCR 首轮 | 23.0s |
| ② Qwen3-ASR | 1930.2s |
| ③ OCR 终稿 | 102.8s |
| ④ 手绘图 | 75.9s |
| ⑤ 互证+嵌图 | 63.9s |
| ⑥ 写稿 | 41.6s |
| ⑦ 编译 | 24.3s |
| **合计** | **2732.7s（45.5m）** |

任务 `succeeded`，26 页 PDF；ASR 是主要耗时，占约 32 分钟。

### 批次 1 实测（data/4，8 分钟课程）

独立 Worker + SQLite 队列，云端 OCR/写稿、单 GPU：

| 阶段 | 用时 |
|---|---:|
| ① 整板采集 | 58.1s |
| ③ OCR 首轮 | 2.8s |
| ② Qwen3-ASR | 68.3s |
| ③ OCR 终稿 | 6.1s |
| ④ 手绘图 | 39.6s |
| ⑤ 互证+嵌图 | 9.9s |
| ⑥ 写稿 | 10.3s |
| ⑦ 编译 | 8.1s |
| **合计** | **219s（3m39s）** |

任务状态 `succeeded`，产物在 `webui/outputs/<job_id>/work/`；此数据仅作为当前机器/模型版本基线。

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
- **上传本机视频**：工作台「新建任务」支持拖拽 / 点击选择本机音视频文件，
  `POST /api/upload` 流式 multipart 落盘到 `webui/uploads/`（几十 GB 也不占内存），
  成功后自动填入路径，再点「开始」建任务；上限默认 20 GB（`config.json` 的
  `upload.max_gb` 可调），扩展名白名单与任务侧一致，断连/超时会清掉半截临时文件。
- **安全**：只接受本机同源页面的请求（校验 Host / Origin / Sec-Fetch-Site，POST 只收
  `application/json`——唯一例外是 `/api/upload` 的 multipart，same-origin 检查照常生效），
  防止别的网页借浏览器改设置、把 API Key 和讲稿转发出去；
  文件名、模型回复写进页面前转义；公式渲染的 LaTeX 禁 shell-escape、只许读写工作目录。
- Python 解释器优先用 `~/venvs/scinote`（与主流水线同一个）。`run.sh` 为 whisper 注入的
  CUDA 库路径不会带进主流水线（各步在不同 venv，混用 cuDNN 会让 Qwen3-ASR 报
  `CUDNN_STATUS_SUBLIBRARY_LOADING_FAILED`）。
- 实测（data/4，8 分钟）：网页提交「完整讲义 + 本地总结」→ 13 分 33 秒出 3 页 PDF + summary.md，
  结束后没有遗留 llama-server；中途取消会连同流水线进程组一起退出。
- 网页里的公式渲染需要 `latex` + `dvisvgm`（见上文系统依赖）；没装时显示公式源码，PDF 讲义不受影响。
- 测试：`cd webui && python -m unittest discover -s tests`

## 学生端学习与备考工作台（2026-11）

Web 界面现在是“工作台 + 课程学习/备考”结构，默认 `#/workspace` 保留原有转写/讲义流程；其余页面全部是原生 JS + ES modules，无构建步骤、无登录。没有真实任务或 API Key 时，页面自动读取 `data.example/`，仍可完整点通。

### 页面路由

| 路由 | 页面 | 能力 |
|---|---|---|
| `#/workspace` | 工作台 | 新建转写/讲义任务、进度、结果预览与下载；讲义结果支持 PDF / TeX 页签 |
| `#/courses` | 我的课程 | 课程/讲次/考点覆盖、课程健康度、任务分类归组 |
| `#/exam` | 考点汇总 | 重要度/掌握度/关键词筛选、来源抽屉、CSV 导出 |
| `#/knowledge` | 知识库 | 知识点、术语表、公式库、历年真题、思维导图、对比表、时间线、大纲对齐；支持搜索与当前视图 CSV |
| `#/plan` | 复习计划 | 按考试日期与每天可用时长排期，月历负载、完成勾选、CSV |
| `#/practice` | 练习与测验 | 自动出题、六项质量检测、组卷、答题判分、闪卡间隔重复、错题本 |
| `#/generate` | 资料生成 | 多讲义合并、分层/专题/双语、考前速查、导图、对比表；输出 MD/TeX/JSON/CSV，支持预览、删除、版本对比 |
| `#/grading` | 作业批改 | 提交概览、rubric 评分、置信度、教师确认、申诉、CSV 导出、班级统计 |
| `#/library` | 资料库 | 汇总 `outputs/<job>/` 的 summary / transcript / notes，也能看到生成资料 |
| `#/search` | 跨讲搜索 | 搜课程、考点、讲次，并扫描 `transcript.json` / `summary.md` 原文片段 |
| `#/jobs` | 任务中心 | 类型/状态/分类/关键词筛选；新建/取消仍回工作台 |
| `#/settings` | 设置 | 只读系统状态；完整配置仍走右上角 ⚙ 弹窗 |

筛选条件会写进 hash（如 `#/exam?importance=high&mastery=low`），刷新/前进/后退不丢；`/` 聚焦当前页搜索框，`Ctrl/Cmd+Enter` 提交当前表单。

### 数据文件

- `data.example/courses.json`、`exam_points.json`、`plans.json`、`submissions.json` 是 `source: "demo"` 示例数据，页面显示“示例数据”徽章；接真实课程时复制到 `data/` 并替换内容，`data/` 优先读取。
- 生成资料落在 `data/generated/<id>/`（`notes.md` / `notes.tex` / `notes.json` / `notes.csv` / `meta.json`），已被 `.gitignore` 忽略。
- 练习运行数据：`data/questions.json`、`quizzes.json`、`flashcards.json`、`wrongbook.json`。
- 批改运行数据：`data/submissions.json`；首次访问会从 `data.example/submissions.json` 初始化。
- 复习计划：`data/plans.json`，示例在 `data.example/plans.json`。

### 主要 API

只读汇总：`GET /api/system`、`/api/courses`、`/api/courses/<id>`、`/api/exam-points`、`/api/library`、`/api/search`、`/api/health`、`/api/knowledge`、`/api/glossary`、`/api/formulas`、`/api/past-exams`、`/api/graph`、`/api/mindmap`、`/api/compare`、`/api/timeline`、`/api/syllabus`。

资料生成：`GET/POST /api/generated`、`GET /api/generated/<id>`、`GET /api/generated/<id>/file?name=...`、`GET /api/generated/diff?left=&right=`、`POST /api/generated/<id>/delete`。下载只允许白名单文件名，路径穿越返回 400。

练习：`GET/POST /api/questions`、`POST /api/questions/check`、`POST /api/questions/<id>/delete`、`GET/POST /api/quizzes`、`GET /api/quizzes/<id>`、`POST /api/quizzes/<id>/submit`、`GET /api/flashcards`、`POST /api/flashcards/<id>/review`、`GET /api/wrongbook`、`POST /api/wrongbook/<id>/resolve|delete`。

批改：`GET/POST /api/grading`、`GET /api/grading?assignment=<id>`、`GET /api/grading/<sid>`、`POST /api/grading/<sid>/grade|accept|appeal`、`GET /api/grading/export.csv`。 相似度：`GET /api/grading/similarity?assignment=<id>`。

复习计划：`GET/POST /api/plans`、`POST /api/plans/<id>`、`POST /api/plans/<id>/delete`。

所有 POST 只收 `application/json`，并保留原有 Host/Origin/Sec-Fetch-Site 同源校验。

### 测试与演示

```bash
cd webui
python -m unittest discover -s tests -v      # 37 项：只读汇总 + 计划 + 知识库/生成 + 练习/批改 + 自动云端/本地
python server.py --host 0.0.0.0 --port 8399 # WSL2 本机预览；不需要局域网时改回 127.0.0.1
# WSL2 NAT 下 Windows 打不开 127.0.0.1 时，用日志里的 WSL / 局域网地址；
# 也可在 WSL 执行 hostname -I 查看。
```

无模型、无 API Key、无真实任务时也能演示：工作台保持空任务状态，课程/考点/计划/批改读示例数据，资料生成与练习使用确定性模板。

静态资源通过 `/assets/*` 提供（`server.py`），前端拆分为 `web/styles.css` + `web/js/*`。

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
webui/
├── run.sh              启动脚本（自动设置 CUDA 库路径）
├── server.py           HTTP 服务 + 只读/生成/练习/批改 API
├── app/
│   ├── transcribe.py   ffmpeg 抽音频 + faster-whisper 转写
│   ├── summarize.py    GLM 调用 + 分块 map-reduce 总结
│   ├── jobs.py         任务线程、进度事件、断点续传
│   ├── pipeline.py     完整讲义流水线（7 步）
│   ├── readonly.py     课程/考点/资料库/搜索/健康度
│   ├── knowledge.py    知识库、术语、公式、真题、图谱、导图、对比、时间线、大纲
│   ├── plans.py        复习计划排期与持久化
│   ├── generate.py     7 类资料生成、多格式导出、版本对比
│   ├── practice.py     出题、质量检测、组卷、判分、闪卡、错题本
│   ├── grading.py      作业评分、rubric、确认、申诉、相似度、统计、CSV
│   ├── config.py       配置读写
│   └── utils.py        SRT/文本生成、模型路径解析
├── web/
│   ├── index.html      页面 shell + 各页面容器
│   ├── styles.css      全部样式
│   └── js/*.js         原生 ES modules（无构建）
├── data.example/       示例课程/考点/计划/作业
├── data/               运行期数据（默认 .gitignore）
├── tests/              unittest（37 项）
└── outputs/<任务id>/   audio.wav / transcript.* / summary.md / work/notes.*
```

## 常见问题

- **未找到模型**：模型需在 `~/.cache/huggingface/hub` 中（如 `models--Systran--faster-whisper-large-v3`），
  或在设置里填模型目录的绝对路径。
- **GPU 转写失败自动回退 CPU**：`run.sh` 已自动注入 pip `nvidia-*` 包的库路径；
  若仍失败（如驱动问题），任务会继续用 CPU 完成但速度慢很多。
- **GLM 401**：API Key 错误；在设置里重新粘贴并测试。

## 账号登录

打开 WebUI 后登录，也可点击“创建账号”注册。用户名为 3–32 位字母、数字或下划线，密码为 8–128 位。页面右上角显示当前账号并可退出。

账号和会话保存在本机 `webui/data/auth.sqlite3`，密码使用 scrypt 哈希，会话有效期为 7 天，退出后立即失效。业务接口、文件下载和诊断页要求登录。当前账号共用现有课程和任务数据。

使用反向代理分享时，可通过环境变量 `VIDSUM_PUBLIC_ORIGIN=https://你的域名` 精确允许该站点来源。代理须将上游 Host 设为本地监听地址。
