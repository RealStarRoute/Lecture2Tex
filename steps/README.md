# steps/ —— 一个流程一个文件夹

代码按**运行流程**分目录：哪一步要改，只需进对应的文件夹。
**每个文件夹里都有一份 README.md，写的是那一步的「运行目标」** ——
它要解决什么问题、为什么这么设计、输入输出是什么、有哪些坑。

## 路线图位置

⭐ 权威清单是 `../方案-挑战杯版.md` §5（12 项）。各步对应关系：

| 步骤 | 对应路线图项 |
|---|---|
| `00_env/` | **第 9 项** 非 API 调用处的离线自检脚本 |
| `01_wholeboard_capture/` | **第 1 项** 融帧截图算法重构（书写完成检测、自动追踪黑板） |
| `02_asr/` | **第 4 项** ASR / turbo 性能比较 |
| `03_ocr/` | **第 3 项** 完整黑板 OCR 与大型数学对象识别 |
| `04_pictures/` | **第 2 项** 提取板书中的手绘图 |
| `05_refine/` | **第 5 项** API 辅助的 OCR × ASR 互证互补 **+ 第 2 项嵌入**（按 ASR 时间嵌图） |
| `06_json_to_tex/` | **第 6 项** 时间戳笔记、**第 7 项** 调用 API 生成 tex |
| `07_tex_to_pdf/` | **第 7 项** 本地编译出 PDF（内容/格式零改动） |
| `08_test/` | **第 8 项** 自检评测算法（针对 step 1–8 逐步骤建评测） |

> **步骤编号（2026-11-10 起为连续编号）**：
> - 原 ⑤（互证）与原 ⑥（嵌图）合并为 **⑤ `05_refine/`**，图片作为第三路输入；
> - 原 ⑥（档1）+ ⑦（档2）合并/重命名为 **⑥ `06_json_to_tex/`**（JSON to TeX，调 API）；
> - 新增 **⑦ `07_tex_to_pdf/`**（Text to PDF，只本地编译）；
> - `09_test` 改名 **⑧ `08_test/`**（评测，不在 `run.sh` 里）。
> - 2026-10-20 曾把编号 6 空出，2026-11-10 起改回连续编号。旧名 `06_assemble`、
>   `07_tier1_tex`、`08_tier2_llm`、`07_json_to_tex`、`08_tex_to_pdf`、`09_test` 一律作废。

## 当前全链路（run.sh）

```
① 整板采集          capture.py           视频 → boards/*.png + boards.json
③a 板级 OCR 首轮    board_ocr.py         整板图 → board_ocr/*.json（无语音上下文）
② ASR 转写          asr_qwen.py          → asr.json + .srt（默认；用 ③a 的板书当上下文）
③b 板级 OCR 终稿    board_ocr.py         用 ② 的讲话当辨认参考（仅 API+qwen 时两轮）
                    collect_board_ocr.py 汇成单文件 ocr.json
④ 手绘图提取        extract_pictures.py  整板图 → pictures.json
                    filter/refine/beautify  剔文字 → 补裁框 → 矢量化
⑤ 互证 + 嵌图       tune_ocr_asr.py      → fuse.json（含 figure 块）+ fuse.audit.json
⑥ JSON to TeX       json_to_tex.py       fuse.json → notes.tex（调 API；可点击时间戳）
> ② 的 qwen 后端不参与上面的 ①∥② 并行：它必须在 ③a 之后串行（要板书上下文，且峰值 7.7 GB 显存）。
> `ASR_BACKEND=whisper` 时仍与 ① 并行，③ 单轮。
⑦ Text to PDF       tex_to_pdf.py       notes.tex → build/notes.pdf（只编译）
```

`05_refine/` 默认接入；⑥ 只读 `fuse.json`，不再回读 `boards.json` /
`board_ocr/` / `asr.json` / `pictures.json`。⑦ 不改任何内容。

```
steps/
├── 00_env/                  环境自检 + 模型清单
├── 01_wholeboard_capture/   ① 整板捕获
├── 02_asr/                  ② 语音转写
├── 03_ocr/                  ③ 整板 OCR
├── 04_pictures/             ④ 手绘图提取
├── 05_refine/               ⑤ 互证（OCR×ASR）+ 按 ASR 嵌图
│   ├── tune_ocr_asr.py        入口
│   ├── fuse.py / align.py / ingest.py / guard.py / llm.py
│   ├── figures.py             ← 原 06_assemble 的嵌图逻辑
│   └── report.py              人能读的互证报告
├── 06_json_to_tex/          ⑥ JSON to TeX（调 API）
│   ├── json_to_tex.py         入口（原 polish_tex.py）
│   ├── build_tex_boards.py    确定性 TeX 构建 + 时间戳宏
│   ├── build_tex.py           混排转换/校验等底层
│   └── prompts/notes.zh.txt
├── 07_tex_to_pdf/          ⑦ Text to PDF（本地编译）
│   └── tex_to_pdf.py
└── 08_test/                 评测算法（不在 run.sh 里）
```

各步一句话目标：

| 文件夹 | 一句话目标 |
|---|---|
| [`00_env/README.md`](00_env/README.md) | 跑任何流程之前先确认环境没坏 |
| [`01_wholeboard_capture/README.md`](01_wholeboard_capture/README.md) | 等一块黑板写完，截一张干净的整板图 |
| [`02_asr/README.md`](02_asr/README.md) | 语音转成**带时间戳**的文字，术语要准 |
| [`03_ocr/README.md`](03_ocr/README.md) | 完整黑板与大型数学对象 OCR |
| [`04_pictures/README.md`](04_pictures/README.md) | 抽板书里手绘的图（切图→筛文字→--prune） |
| [`05_refine/README.md`](05_refine/README.md) | OCR×ASR 互证互补，并按 **ASR 时间**把图放进正确的节 |
| [`06_json_to_tex/README.md`](06_json_to_tex/README.md) | fuse.json → 带可点击时间戳的 notes.tex（调 API） |
| [`07_tex_to_pdf/README.md`](07_tex_to_pdf/README.md) | notes.tex → notes.pdf（本地编译，零改动） |
| [`08_test/README.md`](08_test/README.md) | 给 step 1–8 各建一份评测，量性能且不干扰主流程 |

## 数据流

```
video
  ├─(1) 01_wholeboard_capture ──→ boards/*.png + boards.json
  ├─(2) 02_asr ────────────────→ asr.json（带时间戳）
  └─(3) 03_ocr ────────────────→ board_ocr/*.json + ocr.json
        │
        (4) 04_pictures ──────→ pictures/ + pictures.json
        │
        (5) 05_refine ────────→ fuse.json（节 + 块 + 图，时间以 ASR 为主）
        │
        (7) 06_json_to_tex ───→ notes.tex（LLM 润色 + 可点击时间戳）
        │
        (8) 07_tex_to_pdf ───→ build/notes.pdf
```

> (4) 是可选步骤：没有手绘图时 ⑤ 自动跳过嵌图。
> 更细的依赖图见 [`依赖图.md`](依赖图.md) 和 [`数据流图.md`](数据流图.md)。

## 约定

- **程序内部路径全部按 `__file__` 解析**，可从任意位置调用。
- **YOLOE 权重自动定位** 见 `01_wholeboard_capture/weights.py`；
  本机实测在仓库根 `yoloe-26s-seg.pt`。
- **中间产物一律落在工作目录 `data/N/`**，不落在 `steps/` 里。
- ⑥ 的 API 走 OpenAI 兼容接口；本地默认 `http://127.0.0.1:8080/v1`、模型
  `qwen3-8b`。⑦ 的引擎默认 `~/bin/tectonic`。

怎么跑见 `../运行手册.md`；环境、参数依据、坑与评测见 `../experience.md`。
