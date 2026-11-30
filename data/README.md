# data/ 目录说明

本目录被 `.gitignore` 忽略（体积大、含版权课程内容），只存在于本地。

> ⚠️ **版权提醒**：课程视频带版权水印，内容绝不能进仓库、竞赛材料或任何公开渠道。

## 目录结构

`data/` 按**课程目录 → 连续数字讲次子目录（`1`, `2`, `3`…）**组织（与 WebUI 本地 Vault 及自动顺序续编上传一致），共 4 门课 + 测试夹具目录 `test/`：

```text
data/
├── 信物/          1…18（《信息科学中的物理学（上）》，原 data/3）
├── 数学分析/      1…5（原 data/8, 9, 1, 2, 7 按 Lecture 序整理）
├── 高等数学/      1…2（宋浩《高等数学》，原 data/5, 6）
├── 高等代数/      1（原 data/10/1）
├── test/          回归测试夹具（含短切片测试样本 short_lecture_4，原 data/4）
└── README.md
```

| 课程目录 | 讲次与原目录映射 | 内容与当前状态 |
|---|---|---|
| `信物/1`…`18` | 原 `3/1`…`3/18`（含 `output/`） | 《信息科学中的物理学（上）》18 讲，2026-09-09 → 11-11，全部有成稿。`信物/1` 为参照版；`信物/16` 为考试课（无板书降级路径出 2 页事务纪要）。逐讲板/页/图数见仓库根 `AGENTS.md` §3 |
| `数学分析/1` | 原 `8/`（`8.mp4` → `1.mp4`） | Lecture 2：集合论（公理 A6–A8、无穷集、映射）；整板采集 + 提图（未跑 TeX/PDF） |
| `数学分析/2` | 原 `9/`（`9.mp4` → `2.mp4`） | Lecture 5：上确界原理、极限；整板采集 + 提图（未跑 TeX/PDF） |
| `数学分析/3` | 原 `1/`（`1.mp4/srt` → `3.mp4/srt`） | Lecture 8：Cauchy 准则；完整成稿（含 `build/notes.pdf`） |
| `数学分析/4` | 原 `2/`（`2.srt` → `4.srt`） | Lecture 9：实数系基本性质（Heine-Borel、紧集）；完整成稿（含 `build/notes.pdf`，无 `.mp4`） |
| `数学分析/5` | 原 `7/`（`7.mp4` → `5.mp4`） | Lecture 12：函数极限、连续函数、振幅；整板采集 + 提图（未跑 TeX/PDF） |
| `高等数学/1` | 原 `5/`（`5.mp4/srt` → `1.mp4/srt`） | 宋浩《高等数学 2.0》第一讲（34m）；旧行级完整成稿（`notes.pdf`，18 页） |
| `高等数学/2` | 原 `6/`（`6.mp4/srt` → `2.mp4/srt`） | 宋浩《高等数学》极限与导数（51m）；旧行级完整成稿（`notes.pdf`，33 页） |
| `高等代数/1` | 原 `10/1/`（`1.mp4/srt`） | 域与数域、域同构、纠错码、数域与多项式；完整成稿（`build/notes.pdf`，13 页） |
| `test/` | 保留原夹具 + `short_lecture_4/`（原 `4/`） | 回归测试小样本、图片、ASR 夹具及 8 分钟短讲测试样本 |

每讲的常用核心文件：

```text
N.mp4 / N.srt         源视频与字幕
asr.json              语音转写
ocr.json              板书 OCR 汇总
boards/ + boards.json 整板图（v2 板级流程，幕布假板已过滤）
lines/ + lines.json   行图（旧行级流程，高等数学/1..2 与 short_lecture_4 在用）
pictures/ + pictures.json  手绘图裁片
fuse.json             互证后的结构化讲义
notes.tex             生成的 LaTeX
build/notes.pdf       编译成稿
logs/                 分步日志
```

`数学分析/1, 2, 5` 目前只有采集/提图阶段结果，没有 `notes.tex` 和 PDF，这是现状，不是漏文件。

## 版本归档

以前混在 `data/` 里的低版本、重复跑和只跑到 ① 的目录移出到：

```text
/mnt/d/CS230/data_archive_2026-11-15/
/mnt/d/CS230/data_archive_2026-11-20/   # 诊断帧、cls 训练数据集、旧训练 runs
```

包括 `1_off2/`、`1_v2/`、`2_old/`、`2_v2*/`、`3_*` 校验目录、`4_v2/`…`9_v2/`、
`_parked/`，以及各讲内部的 `boards_v1/`、`notes2.*`、`fuse.prev.*`、
`board_ocr_pass1/`、诊断日志等。需要对比或恢复时从归档目录移回即可。
`labels/dataset`（YOLO 训练集）已归档，可用 `eval/train_diagram_detector.py` 从
`labels/labels.json` 一键重建。

## 重新跑一条链路

```bash
./run.sh data/高等数学/2 2.mp4                             # 全链路
SKIP=1,2 ./run.sh data/信物/1 1.mp4 --OCRapi --TEXapi      # 复用采集/ASR，只重跑 ③–⑦
python run_incremental.py data/高等数学/2 --video 2.mp4 --plan   # 只看增量计划
```

分步运行与产物说明见仓库根目录 `运行手册.md`。
