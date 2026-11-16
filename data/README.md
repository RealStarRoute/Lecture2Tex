# data/ 目录说明

本目录被 `.gitignore` 忽略（体积大、含版权课程内容），只存在于本地。

> ⚠️ **版权提醒**：课程视频带版权水印，内容绝不能进仓库、竞赛材料或任何公开渠道。

## 目录结构

`data/` 现在只保留 10 个目录：

| 目录 | 内容 |
|---|---|
| `1/` | 第 1 讲完整产物（视频、ASR、OCR、fuse、TeX、PDF） |
| `2/` | 第 2 讲完整产物（当前采用原 `2_e2e` 成稿） |
| `3/1/` | 第 3 讲完整产物（PPT + 上下分板教室黑板，最新版）；`data/3/` 本身只是容器 |
| `4/` | 第 4 讲完整产物（行级板书，含 notes.pdf） |
| `5/` | 第 5 讲完整产物（行级板书，主力测试集） |
| `6/` | 第 6 讲完整产物（行级板书） |
| `7/` | 第 7 讲整板采集与提图结果（未跑最终 TeX/PDF） |
| `8/` | 第 8 讲整板采集与提图结果（未跑最终 TeX/PDF） |
| `9/` | 第 9 讲整板采集与提图结果（未跑最终 TeX/PDF） |
| `test/` | 回归测试用的小样本、图片与 ASR 夹具 |

每讲的常用核心文件：

```text
N.mp4 / N.srt         源视频与字幕
asr.json              语音转写
ocr.json              板书 OCR 汇总
boards/ + boards.json 整板图（v2 板级流程）
lines/ + lines.json   行图（旧行级流程，4/5/6 在用）
pictures/ + pictures.json  手绘图裁片
fuse.json             互证后的结构化讲义
notes.tex             生成的 LaTeX
build/notes.pdf       编译成稿
logs/                 分步日志
```

`7/8/9` 目前只有采集/提图阶段结果，没有 `notes.tex` 和 PDF，这是现状，不是漏文件。

## 版本归档

以前混在 `data/` 里的低版本、重复跑和只跑到 ① 的目录已移出到：

```text
/mnt/d/CS230/data_archive_2026-11-15/
```

包括 `1_off2/`、`1_v2/`、`2_old/`、`2_v2*/`、`3_*` 校验目录、`4_v2/`…`9_v2/`、
`_parked/`，以及各讲内部的 `boards_v1/`、`notes2.*`、`fuse.prev.*`、
`board_ocr_pass1/`、诊断日志等。需要对比或恢复时从归档目录移回即可。

## 重新跑一条链路

```bash
./run.sh data/6 6.mp4                                  # 全链路
SKIP=1,2 ./run.sh data/3/1 3.mp4 --OCRapi --TEXapi     # 复用采集/ASR，只重跑 ③–⑦
python run_incremental.py data/6 --video 6.mp4 --plan   # 只看增量计划
```

分步运行与产物说明见仓库根目录 `运行手册.md`。
