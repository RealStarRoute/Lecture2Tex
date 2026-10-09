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
| `01_board_lines/` | **第 1 项** 融帧截图算法重构（书写完成检测、自动追踪黑板）、**第 2 项** 提取手绘图 |
| `02_asr/` | **第 4 项** ASR / turbo 性能比较 |
| `03_ocr/` | **第 3 项** OCR 本地 / API 可自选（**默认本地，防隐私泄露**） |
| `04_refine/` | 支撑**第 3 项**与**第 5 项** |
| `05_tier1_tex/` | **第 6 项** 时间戳笔记、**第 7 项** 生成 tex |
| `06_tier2_llm/` | **第 7 项** 校验与编译、**第 8 项** 自检评测算法、**第 6 项** 时间戳 |

> ⚠️ **第 5 项（OCR × ASR 互证互补）目前没有对应文件夹。**
> 设计意图见 `../结构化输入与笔记生成.md` §4.5。
> 落地时是**新增一步**还是并进 03/04，**开工前先定**——
> 否则容易写成两份半成品。

```
steps/
├── 00_env/            环境自检
│   └── test_env.py
├── 01_board_lines/    ① 抽板书行   【最慢的一步，约占全程 40%】
│   ├── board_lines_batch.py   ← 外层：按 chunk 分块、跨块去重、编号、落盘
│   ├── board_timeline.py      ← 内层：单块全链路（被上面用 subprocess 调用）
│   ├── detect_board.py        ← YOLOE-26 开放词汇分割（黑板/白板/幕布/老师）
│   └── weights.py             ← YOLOE 权重定位（三个模块共用）
│   └── pyenv.py               ← DBNet 解释器定位（paddle_det → conda 20260930）
├── 02_asr/            ② 语音转写
│   ├── asr_whisper.py
│   └── hotwords-default.txt   ← 默认热词，每行一个词（最要紧的重复三行）
├── 03_ocr/            ③ 板书行 OCR
│   ├── ocr_lines.py    ← 批量跑行图，产出 ocr.json
│   └── ocr_paddle.py   ← PaddleOCR-VL-1.6 封装
├── 04_refine/         ④ 精筛（水印 / 播放器 UI / 包含式重复）
│   └── refine_lines.py
├── 05_tuneOcrAsr/     ⑤ OCR/ASR 调优（程序未就位，run.sh 缺则跳过）
│   └── tune_ocr_asr.py ← 入口约定；见本文件夹 README
├── 06_tier1_tex/      ⑥ 档1：确定性素材稿（不用 LLM）
│   └── build_tex.py    ← 硬切检测 + 片段划分 + 板书写 ASR 配对 → notes.tex
└── 07_tier2_llm/      ⑦ 档2：本地 LLM 写成真笔记
    ├── polish_tex.py   ← 逐片段调 llama-server，结构校验 + 覆盖率统计
    └── prompts/        ← system / user prompt 模板（改 prompt 不用碰代码）
```

各步的运行目标（点进去看）：

| 文件夹 | 一句话目标 |
|---|---|
| [`00_env/README.md`](00_env/README.md) | 跑任何流程之前先确认环境没坏 |
| [`01_board_lines/README.md`](01_board_lines/README.md) | 把整片出现过的板书行逐行切出来并标上最早出现时刻 |
| [`02_asr/README.md`](02_asr/README.md) | 语音转成**带时间戳**的文字，术语要准 |
| [`03_ocr/README.md`](03_ocr/README.md) | 每行板书图识别成文字，按 `id` 与行表对齐 |
| [`04_refine/README.md`](04_refine/README.md) | 删掉水印/播放器 UI/重复行，只留真板书 |
| [`05_tuneOcrAsr/README.md`](05_tuneOcrAsr/README.md) | 校正 OCR/ASR 两路证据，削幻觉、标冲突（程序待实现） |
| [`06_tier1_tex/README.md`](06_tier1_tex/README.md) | 板书 + 讲解按时间拼成确定性素材稿，并缓存硬切点 |
| [`07_tier2_llm/README.md`](07_tier2_llm/README.md) | 逐片段交给本地 LLM，写成能读的真笔记 |

## 数据流

```
video
  │
  ├─(1) board_lines_batch ──→ lines/line_XXXX.png + lines.json
  ├─(2) asr_whisper ───────→ asr.json（带时间戳）
  │
  └─(3) ocr_lines ─────────→ ocr.json（按 id join lines.json）
        │
        (4) refine_lines ──→ 删掉水印/UI/重复行（审计信息留在 lines.json）
        │
        (5) build_tex ─────→ cuts.json（硬切点，缓存）+ notes.tex（档1）
        │
        (6) polish_tex ────→ notes2.tex + llm_raw/（每段 prompt 与裸输出）
                             └→ tectonic → build2/notes2.pdf
```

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
