# Lecture2TeX 客户端服务 —— 课程视频讲义生成与学习工作台

桌面启动器直接使用本目录的 server.py、worker.py 和 web/ 资源。需要单独运行服务时，可用本目录的 run.sh 和 run_worker.sh。

## 从旧版目录迁移

旧版的 webui/ 已并入 client/。升级已有安装时，先停止该安装的服务与 Worker，再将旧目录中已有的 config.json、data/、uploads/、outputs/ 迁入 client/ 对应位置。目标位置已有数据时，先核对两边内容再迁移。外置的 SQLite 队列路径保持原值，包括 WEBUI_QUEUE_DB 显式配置。

云端已有 systemd 单元时，部署新版本前，把 Web 服务和 Worker 的 WorkingDirectory 改为仓库的 client/。ExecStart 中的 server.py、worker.py 或脚本路径也改到 client/，继续沿用原 Python 环境和环境变量。更新后运行 systemctl daemon-reload，再使用仓库的 deploy/deploy_cloud.sh。服务探活 URL 和反向代理端口沿用现有配置。

一个纯本地运行的工具：用本地已缓存的 **Qwen3-ASR** 模型识别视频/音频中的语音（GPU 加速），
再调用智谱 **GLM-5.3-Flash** 生成分块总结，提供本地网页界面管理任务。

## 功能

「仅语音讲义 PDF」通过主流水线按 0 块板处理，跳过画面采集、板级 OCR 和提图，使用语音转写分节生成讲义 PDF、TeX、转写全文和 SRT。要处理板书和课件时选择「完整讲义 PDF」。

- 🎬 支持常见音视频格式（mp4 / mkv / ts / flv / mp3 …），自动用 ffmpeg 抽取 16kHz 单声道音频
- 🎧 本地 ASR：Qwen3-ASR 1.7B + ForcedAligner（独立 ASR 环境）
- 📝 产出：`transcript.srt` 字幕、`transcript.txt` 带时间戳全文、`transcript.json`
- 🤖 GLM-5.3-Flash 总结：长转写稿自动分块（map）→ 汇总（reduce），支持并发、失败重试
- ⏸ 断点续传：转写/分块摘要落盘缓存，失败或重启后可"从断点继续"，不重复烧 API
- 🖥 网页界面：上传本机音视频或目录浏览选文件、实时进度与日志、结果在线预览（Markdown 渲染）与下载

## 服务化运行（批次 1：Server + 独立 Worker）

讲义任务现在可以走持久化队列：浏览器/API 与流水线执行分开，关掉浏览器或重启 API Server 不会杀掉正在跑的 Worker。

```bash
cd client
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

### 云端讲义阅读入口

- 学生视频、转写、写稿与 PDF 编译在桌面客户端所在电脑运行。HTTPS 服务设置 `LECTURE_HOSTED_SERVICE=1`、`VIDSUM_PUBLIC_ORIGIN=https://<入口域名>` 和 `L2T_GATEWAY_URL=https://<入口域名>`，提供云端目录、PDF 读取和成品 PDF 归档与受限模型转发。公开视频上传和云端生成入口关闭。
- 入口使用 [`deploy/lecture2tex-https.conf.example`](../deploy/lecture2tex-https.conf.example)。域名应指向独立入口，源站通过内网或隧道接到入口机的回环端口。源站的 Web、Hub 和 SSH 端口不对学生开放。健康检查使用 `/healthz`。
- 阅读服务设置 `L2T_HUB_READ_URL` 与可选的 `L2T_HUB_READ_TOKEN`，用于目录和 PDF 转发。归档服务使用 `L2T_GENERATED_HUB_URL` 与 `L2T_GENERATED_HUB_TOKEN`，Hub 配置匹配的 `HUB_GENERATED_TOKEN`。入口和 Hub 均需安装 PyMuPDF。学生安装包无需分发 Hub 写凭据。
- `PUT /api/cloud/contributions/<教学网课程 ID>` 接收 `application/pdf`，单讲上限 32 MiB。请求携带 `X-Video-Id`，可附 `X-Lecture-Title`、`X-Lecture-Date`、`X-Course-Name` 和 `X-Course-Term`；中文元数据按 UTF-8 百分号编码。成功返回 `ok` 和 `skipped_existing`。已归档单讲会保留现有 PDF，合订失败后重试同一请求会补做合订。
- 内网入口的 TLS 证书随桌面端分发在 `client/app/l2t-edge.pem`，换证时需同步更新客户端。桌面发行时预置公开的 `L2T_GATEWAY_URL`。教学网登录只负责获取课程实录。同步实录和本机 Worker 生成完成时，客户端按课程及实录 ID 检查缺失的单讲，上传时设置 `X-Defer-Booklet: 1`，最后请求 `POST /api/cloud/contributions/<课程 ID>/finish` 更新合订本。Hub 用 `booklet_pending` 记录待合订课程，下一次同步自动补做。
- 学生端不持有团队密钥。入口服务设置 `L2T_MODEL_BASE_URL`（上游 HTTPS 地址，含版本路径）、`L2T_MODEL_KEY`、`L2T_TEXT_MODEL`、`L2T_VISION_MODEL` 和 `L2T_MODEL_DAILY_REQUESTS`（按 UTC 日统计，默认 0 表示关闭）。`/api/model/v1/chat/completions` 转发非流式文本及内嵌板书图像，模型由服务端选择。该接口按整台入口的调用次数限制，无法区分同学，调用次数与费用不等价。手绘重绘走同一入口的 `/api/model/v1/images/generations`，由服务端轮询可灵 2.1，另设 `L2T_IMAGE_DAILY_REQUESTS`，默认 0 关闭。
- 统一入口的读写接口免登录，部署者需按预期使用范围配置网络访问。知道入口的人均可提交合规格式的 PDF 和使用已开启的模型配额。Nginx 示例按来源 IP 限制写请求速率，发布时需替换域名及证书路径。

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

任务状态 `succeeded`，产物在 `client/outputs/<job_id>/work/`；此数据仅作为当前机器/模型版本基线。

## 在 Lecture2Tex 仓库里（2026-11 并入）

VidSum 作为 `client/` 并入讲义项目（`git subtree`，保留原提交历史），多了这些：

- **任务类型「完整讲义 PDF」**：在网页里选视频，后台跑仓库根目录的 `run.sh`
  （① 整板采集 → ② ASR → ③ OCR → ④ 手绘图 → ⑤ 互证 → ⑥ 写稿 → ⑦ PDF），
  任务详情显示当前在第几步，完成后可下载 `notes.pdf` / `notes.tex`。
  - 产物在 `outputs/<任务id>/work/`（视频以软链放进去，不复制）；流水线各步日志在 `work/logs/`。
  - 「讲义识别/写稿」**默认云端 API**（读 `steps/03_ocr/api_config.json`，或环境变量
    `DEEPSEEK_API_KEY`）；没配 key 时默认退回 **本地模型** = `run.sh --OCRlocal`，全程离线。
    语音转写（②）始终在本地，不上传。
  - 勾选「讲义完成后再生成一份总结」时，总结直接用流水线的转写（Qwen3-ASR + 板书上下文），
    复用现有转写；已出过讲义的任务「重新总结」不会重跑流水线。
  - 取消任务会给整个流水线进程组发 SIGINT，`run.sh` 的 trap 会关掉它自己拉起的 llama-server。
- **总结默认「自动」**：配了智谱 API Key 就用智谱云端，没配就用本地 Qwen3-8B。
- **总结可以离线**：⚙ 设置 → 「总结用的大模型」选 **本地 Qwen3-8B**，用仓库约定的
  `~/llm` llama-server（与 `run.sh` 同一套参数，端口 8080）；没在跑会自动拉起、用完关掉，
  不需要 API Key。选「智谱 GLM」时讲稿会发到智谱——**带版权的课程内容请用本地模型**。
- **上传本机视频**：工作台「新建任务」支持拖拽 / 点击选择本机音视频文件，
  `POST /api/upload` 流式 multipart 落盘到 `client/uploads/`（几十 GB 也不占内存），
  成功后自动填入路径，再点「开始」建任务；上限默认 20 GB（`config.json` 的
  `upload.max_gb` 可调），扩展名白名单与任务侧一致，断连/超时会清掉半截临时文件。
- **安全**：只接受本机同源页面的请求（校验 Host / Origin / Sec-Fetch-Site，POST 只收
  `application/json`——唯一例外是 `/api/upload` 的 multipart，same-origin 检查照常生效），
  防止别的网页借浏览器改设置、把 API Key 和讲稿转发出去；
  文件名、模型回复写进页面前转义；公式渲染的 LaTeX 禁 shell-escape、只许读写工作目录。
- 主流水线优先使用 `~/venvs/scinote`。Qwen3-ASR 通过独立环境 `~/venvs/asr` 启动。
- 实测（data/4，8 分钟）：网页提交「完整讲义 + 本地总结」→ 13 分 33 秒出 3 页 PDF + summary.md，
  结束后没有遗留 llama-server；中途取消会连同流水线进程组一起退出。
- 网页里的公式渲染需要 `latex` + `dvisvgm`（见上文系统依赖）；没装时显示公式源码，PDF 讲义不受影响。
- 测试：`cd client && python -m unittest discover -s tests`

## 学生端学习与备考工作台（2026-11）

Web 界面现在是“工作台 + 课程学习/备考”结构，默认 `#/workspace` 保留原有转写/讲义流程；其余页面使用原生 JS 和 ES modules，无构建步骤。课程列表显示已导入的讲义课程、已配置的课程或任务分类。

### 页面路由

| 路由 | 页面 | 能力 |
|---|---|---|
| `#/workspace` | 工作台 | 新建转写/讲义任务、进度、结果预览与下载；讲义结果支持 PDF / TeX 页签 |
| `#/courses` | 我的课程 | 课程/讲次/考点覆盖、课程健康度、任务分类归组 |
| `#/exam` | 考点汇总 | 课程和关键词筛选、来源抽屉、CSV 导出 |
| `#/knowledge` | 知识库 | 知识点、术语表、公式库、历年真题、思维导图、对比表、时间线、大纲对齐；支持搜索与当前视图 CSV |
| `#/practice` | 练习与测验 | 自动出题、六项质量检测、组卷、答题判分、闪卡间隔重复、错题本 |
| `#/generate` | 资料生成 | 多讲义合并、分层/专题/双语、考前速查、导图、对比表；输出 MD/TeX/JSON/CSV，支持预览、删除、版本对比 |
| `#/library` | 资料库 | 汇总 `outputs/<job>/` 的 summary / transcript / notes，也能看到生成资料 |
| `#/search` | 跨讲搜索 | 搜课程、考点、讲次，并扫描 `transcript.json` / `summary.md` 原文片段 |
| `#/jobs` | 任务中心 | 类型/状态/分类/关键词筛选；新建/取消仍回工作台 |
| `#/settings` | 设置 | 只读系统状态；完整配置仍走右上角 ⚙ 弹窗 |

筛选条件会写进 hash（如 `#/exam?importance=high&mastery=low`），刷新/前进/后退不丢；`/` 聚焦当前页搜索框，`Ctrl/Cmd+Enter` 提交当前表单。

### 从讲义提取考点

默认启用 DeepSeek 精简，会先在本地生成带出处的候选，再把少量候选片段发送给 DeepSeek。单份讲义最多保留 5 条，每批最多 16 条，每条概述最多一句。取消勾选后用本地规则提取。精简模式需要在设置中配置 DeepSeek API Key，服务失败时当前结果继续可用。之前用规则导入的讲义可重新上传以升级为精简版。

登录后打开「考点汇总 → 从讲义提取考点」，填写已有或新的课程名称，上传一份 PDF 或包含多份 PDF 的 ZIP。服务器需要安装 Poppler 的 `pdftotext`（Ubuntu 软件包 `poppler-utils`）。上传上限 64 MB，ZIP 最多 40 份 PDF、解压后的 PDF 总大小最多 128 MB，单份 PDF 最多 200 页。 使用 Nginx 反向代理时，上传路由的 `client_max_body_size` 也应覆盖所需的上传大小。

提取在服务器本地完成，识别 Lecture2TeX 的带时间章节和具名定义、定理、公式、例题等。考点按同一课程内的规范化标题归组，频次表示包含该考点的讲义数，重要度由规则估计。可在考点详情查看各个来源的 PDF 文件名、页码、时间范围和原文片段，并导出 CSV。纯扫描件需要先做 OCR，无法识别的文件会列出原因。 PDF 文本层可能打乱分式、矢量和上下标，提取时会保留可读的正文，并在讲义出处提供受影响页面的公式预览。旧版导入的讲义可上传同一 PDF 或 ZIP 更新。

导入接口为 `POST /api/exam-points/import?course=…&filename=…`，请求体为原始文件字节。相同课程下按 PDF 内容去重，结果写到 `client/data/exam_imports.sqlite3`，与现有考点文件合并供已登录用户查看。源 PDF 和 ZIP 不落盘。受影响页的 JPEG 预览保存在同一数据库，上传一次最多生成 64 MB 预览。

### 数据文件

- 可在 `data/courses.json` 和 `data/exam_points.json` 配置课程和考点。
- 生成资料落在 `data/generated/<id>/`（`notes.md` / `notes.tex` / `notes.json` / `notes.csv` / `meta.json`），已被 `.gitignore` 忽略。
- 练习运行数据：`data/questions.json`、`quizzes.json`、`flashcards.json`、`wrongbook.json`。

### 主要 API

只读汇总：`GET /api/system`、`/api/courses`、`/api/courses/<id>`、`/api/exam-points`、`/api/library`、`/api/search`、`/api/health`、`/api/knowledge`、`/api/glossary`、`/api/formulas`、`/api/past-exams`、`/api/graph`、`/api/mindmap`、`/api/compare`、`/api/timeline`、`/api/syllabus`。

资料生成：`GET/POST /api/generated`、`GET /api/generated/<id>`、`GET /api/generated/<id>/file?name=...`、`GET /api/generated/diff?left=&right=`、`POST /api/generated/<id>/delete`。下载只允许白名单文件名，路径穿越返回 400。

练习：`GET/POST /api/questions`、`POST /api/questions/check`、`POST /api/questions/<id>/delete`、`GET/POST /api/quizzes`、`GET /api/quizzes/<id>`、`POST /api/quizzes/<id>/submit`、`GET /api/flashcards`、`POST /api/flashcards/<id>/review`、`GET /api/wrongbook`、`POST /api/wrongbook/<id>/resolve|delete`。

所有 POST 只收 `application/json`，并保留原有 Host/Origin/Sec-Fetch-Site 同源校验。

### 测试与演示

```bash
cd client
python -m unittest discover -s tests -v
python server.py --host 0.0.0.0 --port 8399 # WSL2 本机预览；不需要局域网时改回 127.0.0.1
# WSL2 NAT 下 Windows 打不开 127.0.0.1 时，用日志里的 WSL / 局域网地址；
# 也可在 WSL 执行 hostname -I 查看。
```


静态资源通过 `/assets/*` 提供（`server.py`），前端拆分为 `web/styles.css` + `web/js/*`。

## 本地 API 实际开销与用量看板（2026-12-01）

用量看板直接统计通过「设置」（`client/config.json`）或流水线 `steps/03_ocr/api_config.json` 发起的全部云端 API 直连调用（不再需要中转 Key 与积分系统）。

- **覆盖范围**：完整讲义流水线（③ 板级 OCR、④ 手绘图提取与精修、⑤ 互证融合、⑥ JSON→TeX 写稿，含命令行 `./run.sh`）以及网页端所有直连功能（纯语音总结、有问必答、刷题出题、AI 考点提取、考前速览、连接测试）。本地离线 `llama-server` 调用不计入费用。
- **计费优先级**：
  1. 响应 `usage` 自带 `cost_cny` / `cost` / `total_cost` 时优先采用；
  2. 设置页填写了自定义输入/输出单价（`llm.price_prompt` / `llm.price_completion`，元 / 百万 token）且匹配当前设置模型时优先覆盖内置价目表；
  3. 内置常见模型参考价目表（DeepSeek 含北京工作日峰谷价、GLM 视觉与文本、Qwen、OpenAI 等）；
  4. 未知模型若填了自定义单价则回退采用，否则仍完整记录 token 并标注「未定价」。
- **看板视图**：顶部累计 / 本月 / 本周 / 今日合计卡片；每天 / 每周 / 每月费用切换趋势图；各阶段费用占比；各视频费用表（支持导出 CSV）；最近调用明细。
- **存储**：写入 `~/lecture2tex-webui/usage.sqlite3`（Linux FS WAL 模式，可用 `LECTURE_USAGE_DB` / `WEBUI_USAGE_DB` 覆盖）。
- **接口**：`GET /api/usage/overview?days=30`、`GET /api/usage/export.csv?days=30`。
- **测试**：`cd client && python -m unittest tests.test_usage`；`python -m unittest discover -s steps/03_ocr -p 'test_usage_*.py' -t steps/03_ocr`。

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
python -c "from huggingface_hub import snapshot_download; snapshot_download('Qwen/Qwen3-ASR-1.7B'); snapshot_download('Qwen/Qwen3-ForcedAligner-0.6B')"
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
| `asr.initial_prompt` | "" | 热词提示，帮助识别专有名词 |
| `llm.provider` | auto | auto（有 key 用智谱，否则本地）/ glm / local |
| `llm.model` | glm-5.3-flash | 智谱模型 code |
| `llm.chunk_chars` | 6000 | 长转写稿分块阈值（字符） |
| `llm.max_workers` | 2 | 分块摘要并发数 |
| `server.port` | 8322 | 网页端口 |

## 目录结构

```
client/
├── run.sh              启动脚本（自动设置 CUDA 库路径）
├── server.py           HTTP 服务和业务接口
├── app/
│   ├── transcribe.py   FFmpeg 抽音频 + Qwen3-ASR 转写
│   ├── summarize.py    GLM 调用 + 分块 map-reduce 总结
│   ├── jobs.py         任务线程、进度事件、断点续传
│   ├── pipeline.py     完整讲义流水线（7 步）
│   ├── readonly.py     课程/考点/资料库/搜索/健康度
│   ├── knowledge.py    知识库、术语、公式、真题、图谱、导图、对比、时间线、大纲
│   ├── generate.py     7 类资料生成、多格式导出、版本对比
│   ├── practice.py     出题、质量检测、组卷、判分、闪卡、错题本
│   ├── config.py       配置读写
│   └── utils.py        SRT/文本生成、模型路径解析
├── web/
│   ├── index.html      页面 shell + 各页面容器
│   ├── styles.css      全部样式
│   └── js/*.js         原生 ES modules（无构建）
├── data/               运行期数据（默认 .gitignore）
├── tests/              unittest
└── outputs/<任务id>/   audio.wav / transcript.* / summary.md / work/notes.*
```

## 常见问题

- **未找到模型**：在 Qwen3-ASR 环境中缓存识别和对齐模型。见 [语音转写说明](../steps/02_asr/README.md)。
- **GPU 转写失败自动回退 CPU**：`run.sh` 已自动注入 pip `nvidia-*` 包的库路径；
  若仍失败（如驱动问题），任务会继续用 CPU 完成但速度慢很多。
- **GLM 401**：API Key 错误；在设置里重新粘贴并测试。

## 账号登录

打开 WebUI 后登录，也可点击“创建账号”注册。用户名为 3–32 位字母、数字或下划线，密码为 8–128 位。页面右上角显示当前账号并可退出。

账号和会话保存在本机 `client/data/auth.sqlite3`，密码使用 scrypt 哈希，会话有效期为 7 天，退出后立即失效。业务接口、文件下载和诊断页要求登录。当前账号共用现有课程和任务数据。

使用反向代理分享时，可通过环境变量 `VIDSUM_PUBLIC_ORIGIN=https://你的域名` 精确允许该站点来源。代理须将上游 Host 设为本地监听地址。
