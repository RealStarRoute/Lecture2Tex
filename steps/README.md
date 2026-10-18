# steps/ —— 一个流程一个文件夹

代码按**运行流程**分目录：哪一步要改，只需进对应的文件夹。
**每个文件夹里都有一份 `README.md`，写的是那一步的「运行目标」** ——
它要解决什么问题、为什么这么设计、输入输出是什么、有哪些坑。**改代码前先看那一份。**
跨流程调用只有一处（档2 复用档1 的 `build_tex.py`），已在代码里用
`sys.path` 处理，不需要额外配置。

## 路线图位置

⭐ **权威清单是 `../方案-挑战杯版.md` §5（12 项）**。各步对应关系：

| 步骤 | 对应路线图项 |
|---|---|
| `00_env/` | **第 9 项** 非 API 调用处的离线自检脚本 ✅ 已有 |
| `01_wholeboard_capture/` | **第 1 项** 融帧截图算法重构（书写完成检测、自动追踪黑板） |
| `02_asr/` | **第 4 项** ASR / turbo 性能比较 |
| `03_ocr/` | **第 3 项** 完整黑板 OCR 与大型数学对象识别（默认本地） |
| `04_pictures/` | **第 2 项** 提取板书中的手绘图（✅ 切图→筛选→--prune 已就位） |
| `05_refine/` | **第 5 项** API 辅助的 OCR × ASR 互证互补（✅ L1–L4 已实现；旧精筛归档 `archive/`） |
| `06_assemble/` | **第 2 项（嵌入）** 根据时间戳嵌入非文本图形资源（⬜ 占位） |
| `07_tier1_tex/` | **第 6 项** 时间戳笔记、**第 7 项** 生成 tex |
| `08_tier2_llm/` | **第 7 项** 校验与编译、**第 6 项** 时间戳 |
| `09_test/` | **第 8 项** 自检评测算法（针对 step1–8 逐步骤建评测） |

> **2026-10-16 步骤重排**：第 5 项（OCR × ASR 互证互补）落在 `05_refine/`；
> 第 2 项的嵌入部分独立为 `06_assemble/`（按时间戳嵌入非文本图形）。
> ⑤ 已实现；⑥ 仍未就位。
> 设计意图见 `../结构化输入与笔记生成.md` §4.5；旧精筛归档 `archive/refine_lines.py`。

## 当前全链路（run.sh，2026-10-17 板级换代后）

```
① 整板采集          capture.py           视频 → boards/*.png + boards.json
② ASR 转写          asr_whisper.py       → asr.json + .srt
③ 板级 OCR          board_ocr.py         整板图 → 每板区域 LaTeX（board_ocr/）
                    collect_board_ocr.py 汇成单文件 ocr.json（人工核对 + ④ 文字擦除）
③.5 ⑤ 互证          tune_ocr_asr.py      → fuse.json + fuse.audit.json（REFINE=1）
④ 手绘图提取        extract_pictures.py  整板图 → pictures/ + pictures.json（--prune 筛真图）
⑤ 档1 素材稿        build_tex_boards.py  只读 fuse.json → notes.tex + tier1.json
⑥ 档2 LLM 笔记      polish_tex.py --tier1 → notes_polished.tex
```

`05_refine/` 默认接入；档1 优先只读 `fuse.json`（`REFINE=0` 时才回退上游）；
`06_assemble/` 仍是占位（⑥ 嵌图吃 ④ 的 pictures.json 时间戳）。
旧按行切产物（lines.json）的下游已从正式入口移除，`build_tex.py` /
`polish_tex.py` 的行级模式保留给历史数据。

```
steps/
├── 00_env/                  环境自检
│   └── test_env.py
├── 01_wholeboard_capture/   ① 整板捕获（写完一块板截一张图）【最慢，约占全程 40%】
│   ├── capture.py              ← 全流程入口（采样/定位/累积/事件/落盘）
│   ├── board_cut/              ← 滑动板边缘轨迹 + 换位检测（cut_surface 等）
│   ├── boardloc.py / accum.py / events.py / edge_*.py ← 定位/累积/状态机/边缘身份
│   ├── CAPTURE_GUIDE.md        ← 运行指南（参数/产物/调参顺序）
│   └── weights.py              ← YOLOE 权重定位（全模块共用）
├── 02_asr/                  ② 语音转写
│   ├── asr_whisper.py
│   └── hotwords-default.txt   ← 默认热词，每行一个词（最要紧的重复三行）
├── 03_ocr/                  ③ 整张黑板 OCR（大型数学对象）
│   ├── board_ocr.py     ← 整板区域→对象级 formula→board_ocr.json（链路第③步）
│   ├── BOARD_OCR.md     ← 整板入口说明（流程图/失败模式/评测）
│   ├── ocr_api.py       ← API 分支（deepseek-v4.1，行级旧契约；供实验对比）
│   ├── api_base.py      ← API 基座：配置/重试/chat/batch 生命周期（05_refine 复用）
│   ├── api_mock.py      ← 无 key 假服务器（测通 API 全链路）
│   ├── API_OCR.md       ← API 分支说明（配置/选分支/坑）
│   ├── board_coverage.py ← 评测①：spotting 框覆盖核对（有墨无框=漏检）
│   ├── board_eval.py    ← 评测②：tectonic 编译 + 手写↔排版对照图
│   ├── ocr_lines.py     ← 旧逐行流程（保留供历史数据读取）
│   └── ocr_paddle.py    ← PaddleOCR-VL-1.6 封装
├── 04_pictures/             ④ 板书手绘图（切图→筛选→--prune）
│   ├── extract_pictures.py ← 切图（codex 写）；filter_pictures.py 筛文字+只留真图
├── 05_refine/               ⑤ OCR×ASR 互证互补（L1–L4）
│   └── tune_ocr_asr.py     ← 入口约定；见本文件夹 README
├── 06_assemble/             ⑥ 按时间戳嵌入非文本图形（占位）
│   └── assemble_figures.py ← 入口约定；见本文件夹 README
├── 07_tier1_tex/            ⑦ 档1：确定性素材稿（不用 LLM）
│   ├── build_tex_boards.py ← 板级版（链路第④步）：板×片段配对（键 t_done）→ notes.tex
│   └── build_tex.py    ← 行级版（旧契约，历史数据用）：硬切检测 + 行×ASR 配对
├── 08_tier2_llm/            ⑧ 档2：只读档1 的 tier1.json，本地 LLM 写成真笔记
│   ├── polish_tex.py   ← 逐片段调 llama-server，结构校验 + 覆盖率统计（--boards 走板级）
│   └── prompts/        ← system / user prompt 模板（改 prompt 不用碰代码）
└── 09_test/                 评测算法（**不在 run.sh 里**）
    └── 针对 step1–8 各建一份，只测性能、不干扰主流程
```

各步的运行目标（点进去看）：

| 文件夹 | 一句话目标 |
|---|---|
| [`00_env/README.md`](00_env/README.md) | 跑任何流程之前先确认环境没坏 |
| [`01_wholeboard_capture/README.md`](01_wholeboard_capture/README.md) | 等一块黑板写完，截一张干净的整板图（不再按行切） |
| [`02_asr/README.md`](02_asr/README.md) | 语音转成**带时间戳**的文字，术语要准 |
| [`03_ocr/README.md`](03_ocr/README.md) | 旧的逐行 OCR 说明 |
| [`03_ocr/BOARD_OCR.md`](03_ocr/BOARD_OCR.md) | 完整黑板与大型数学对象 OCR |
| [`04_pictures/README.md`](04_pictures/README.md) | 抽板书里手绘的图（函数图像/数轴/几何图），：切图→筛文字→--prune 只留真图（已就位） |
| [`05_refine/README.md`](05_refine/README.md) | ⑤ OCR×ASR 互证互补：时间细化 + 纠错 + `fuse.json`（L1–L4 已实现） |
| [`06_assemble/README.md`](06_assemble/README.md) | ⑥ 根据时间戳嵌入非文本图形资源（未实现占位；上一版 emit 见 git 208d754） |
| [`07_tier1_tex/README.md`](07_tier1_tex/README.md) | 板书 + 讲解按时间拼成确定性素材稿，并缓存硬切点 |
| [`08_tier2_llm/README.md`](08_tier2_llm/README.md) | 只读档1 的 `tier1.json`，逐片段交给本地 LLM，写成能读的真笔记 |
| [`09_test/README.md`](09_test/README.md) | 给 step1–8 各建一份评测算法，量性能且不干扰主流程 |

## 数据流

> ⚠️ **下面这张图画的是「现状」（① 仍按行切）；① 的运行目标已改成「整板截图」**——
> 见 [`01_wholeboard_capture/README.md`](01_wholeboard_capture/README.md) 的「运行目标」与「迁移清单」。
> 代码迁移完成后本节要跟着改（`lines.json` → `boards.json`）。

```
video
  │
  ├─(1) board_lines_batch ──→ lines/line_XXXX.png + lines.json
  ├─(2) asr_whisper ───────→ asr.json（带时间戳）
  │
  └─(3) ocr_lines ─────────→ ocr.json（按 id join lines.json）
        │
        (4) extract_pictures → filter --prune → pictures/（只留真图）+ pictures.json
        │
        (5) ⑤_互证互补 ────→ 校正 ocr.json / asr.json（占位未实现，表直通）
        │
        (6) ⑥_嵌图 ────────→ notes.tex 插入图形（占位未实现）
        │
        (7) build_tex ─────→ cuts.json（硬切点，缓存）+ notes.tex（档1）
        │
        (8) polish_tex ────→ notes2.tex + llm_raw/（每段 prompt 与裸输出）
                             └→ tectonic → build2/notes2.pdf
```

> (4)(6) 是**可选步骤**：它们不产出下游必需的文件，入口程序不存在时
> `run.sh` 打印提示并跳过。全部跑完的编排见 `../run.sh`。
>
> 上面这张图是速览。**步骤递进依赖图、每步输入输出表、四层 join（`id` / `t_first` /
> 时间窗 / 文档串接）的细节**见 [`数据流图.md`](数据流图.md)。
>
> **以文件夹为节点、以文件位置为边权的依赖图（出边 / 入边表 + PNG / DOT / JSON）**见
> [`依赖图.md`](依赖图.md)（由 `build_dep_graph.py` 生成，改流程后重跑它）。

## 约定

- **程序内部路径全部按 `__file__` 解析**（权重、DBNet helper、prompt 文件），
  与当前工作目录无关，可从任意位置调用。
- **YOLOE 权重自动定位**：`weights.py` 依次找 `<仓库根>/yoloe-26s-seg.pt`、
  `<仓库根>/yolo26/yoloe-26s-seg.pt`。**本机实测在仓库根**（`yoloe-26s-seg.pt`，30 M），
  **`yolo26/` 下没有** —— 两处都找不到时它不会报错。**必须给 ultralytics 一个
  存在的路径** —— 给不存在的路径它会自己去 GitHub 下载，断网失败且失败被吞。
- **共享资源**：`yoloe-26s-seg.pt`（权重）、
  `yolo26/reference/dbnet_detect.py`（队友的 DBNet 实现，勿改）。
- **中间产物一律落在工作目录 `data/N/`**，不落在 `steps/` 里。

怎么跑见 `../运行手册.md`；环境、参数依据、坑与评测见 `../experience.md`。
