# 01_wholeboard_capture 运行手册

本手册说明如何运行当前整板采集流程，以及输出图片分别表示什么。正式入口是本目录的 `capture.py`；请从仓库根目录执行，以便模型依赖能正确定位。

## 运行方式

### 直接运行整板采集

```bash
cd /home/tichec/ai/Lecture2Tex
python steps/01_wholeboard_capture/capture.py data/1010/1.mp4 \
  --outdir /tmp/lecture2tex_1mp4 \
  --repair-sample-interval 1.5 \
  --repair-sample-limit 12
```

`--outdir` 指定结果目录。省略时，程序会按输入视频生成默认输出目录；建议显式指定，以免结果落在不易找到的位置。`--duration 0` 表示处理完整视频；例如只处理第 10 分钟开始的 5 分钟：

```bash
python steps/01_wholeboard_capture/capture.py data/1010/1.mp4 \
  --outdir /tmp/lecture2tex_1mp4_10to15min \
  --start 600 --duration 300 --fps 2
```

查看完整参数：

```bash
python steps/01_wholeboard_capture/capture.py --help
```

常用参数：

| 参数 | 当前默认值 | 含义 |
|---|---:|---|
| `video` | 必填 | 输入视频路径 |
| `--outdir` | 自动生成 | 输出目录 |
| `--start` | `0` 秒 | 从视频的哪个时间点开始 |
| `--duration` | `0`（全片） | 处理时长 |
| `--fps` | `2` | 采样帧率 |
| `--person` | `yoloe` | 人物/遮挡检测方式；也可设 `off` 或 `heuristic` |
| `--polarity` | `light` | 板书颜色；浅色字用 `light`，深色字用 `dark` |
| `--repair-sample-interval` | `1.5` 秒 | 页面活动期间保存候选图的间隔 |
| `--repair-sample-limit` | `12` | 每页最多保留的候选图数 |
| `--keep-empty` | 关闭 | 默认不导出判为空白的板页；加此开关可保留 |
| `--no-diag` | 关闭 | 加此开关可跳过诊断图生成 |
| `--keep-intermediates` | 关闭 | 保留中间产物（`_ocr`/`_src`/`_revealed`/`_ink` 变体、`boards_diag/`、`board_cut/`、`boards_review/`、`run.log`）。**默认成功后自动清掉，只留 `boards.json` + `boards/`**（调参/排障时才加） |

### 仓库流水线入口

```bash
./run.sh data/1010 1.mp4
```

`run.sh` 会先调用本目录 `capture.py`，结果写入 `data/1010/`（包括 `boards/` 和 `boards.json`），之后继续运行 ASR 及仓库配置的下游步骤。若只想运行整板采集，不要用总流水线，直接运行上面的 `capture.py` 命令即可。

增量编排器可先用计划模式查看将运行的步骤，再实际执行：

```bash
python run_incremental.py data/1010 --video 1.mp4 --plan
python run_incremental.py data/1010 --video 1.mp4
```

## 输出目录与图片说明

典型输出结构如下（具体辅助文件取决于参数和运行阶段）：

**默认（成功结束后自动清理）——只有这两样**：

```text
<outdir>/
├── boards.json                   板表（时间戳/事件/丢弃原因都在这里）
└── boards/
    └── b00e00_s00.png            最终板页图（唯一保留的板页产物）
```

**加 `--keep-intermediates` 才会留下**：

```text
<outdir>/
├── boards/
│   ├── b00e00_s00.png
│   ├── b00e00_s00_src.png        所选来源帧的板面裁剪（含遮挡，溯证用）
│   ├── b00e00_s00_ocr.png        黑字白底 ×2（派生的 OCR 输入图）
│   ├── b00e00_s00_revealed.png   像素可见度热图（若保存）
│   └── b00e00_s00_ink.png        墨迹掩码（若保存）
├── boards_diag/                  曲线/事件打点（除非 --no-diag）
├── board_cut/                    边缘轨迹、换位检测诊断
├── boards_review/                被筛掉的页图（人工复核用）
└── run.log
```

清理只在**成功路径**执行（`return 0` 之前），失败时中间物一律保留，方便排障。
删 `boards_review/` 前会把 `boards.json` 里 `dropped_pages` 的 `review_images`
指针一并摘掉，不留悬空引用。下游（③④…）只读 `boards/<编号>.png`，
**不读** `_ocr`/`_src`/`_ink`，所以默认清理不影响流水线。

### `boards/` 中的图片

- **`b00e00_s00.png`：最终板页图。** 这是供人查看及下游处理的主要图片。候选取样间隔内，程序挑选质量较好的图像，并用同一页面其他时刻可见的像素补齐人物或短时遮挡部分；不会把不同时间的整板内容拼成一张图。默认输出偏向保留浅色板书。
- **`*_src.png`：所选来源帧的板面裁剪。** 保留该帧原有遮挡，可用来核对最终图的来源和修复位置。它不是最终清理图。
- **`*_ocr.png`：OCR 输入图。** 将板书转换为深色字/浅色底并缩放，便于文字识别；它是派生图，不代表另一次采集。
- **`*_revealed.png`：像素可见度图（若存在）。** 颜色/亮度表示该位置在候选时段内被观察到的程度，用于检查遮挡区域是否曾被其他帧看到。它不是板书成品。
- **`*_ink.png`：墨迹掩码（若存在）。** 二值/灰度形式的书写区域，用于事件判断或质量诊断，不是可读板书图。

采集阶段会为每页生成主图、`_src`、`_ocr`（以及可能的热图/墨迹掩码），但**默认在成功结束时只留主图和 `boards.json`**——其余按上面的 `--keep-intermediates` 规则清理。判断本次实际留存了哪些文件，以 `boards/` 目录和 `boards.json` 的路径为准。

文件名中的 `b00e00_s00` 可读作：`b00` 为板柜/板组编号，`e00` 为跟踪到的实体板编号，`s00` 为该实体板的一次板面内容状态；擦除后重新书写可能产生更大的 `s` 序号。编号不代表视频时间顺序，时间应查看 `boards.json`。

### `boards.json`

机器可读的结果索引，包含板页编号、实体关联、开始/结束/选帧时间、质量与保留状态、输出图片路径、事件记录、丢弃原因、运行参数和耗时统计。排查“为什么出现/缺少某张图”时，应将 `boards.json` 与日志一起查看；不要只依据文件名推断先后。

### `boards_diag/` 中的图

- **`_overview.png`**：各板随时间变化的总览，用于快速定位活动、结页或异常区间。
- **`board_XXXX.png`**：单板诊断图。曲线展示墨迹/新增变化、可见度、遮挡及跟踪情况，竖线或标记对应程序记录的事件。用于解释事件判定，不是板书截图。
- **`track_*.json`、`split_dbg_*.npy`**（若存在）：更细的跟踪或面板切分数据，供开发调试。

`board_cut/` 是边缘预扫描与板框跟踪的中间诊断目录，可能包含 `board_boxes.json`、`tracks.json`、轨迹图及交换检测图。正常结束时程序可能清理中间产物；如果某个运行日志提示已清理，应以采集结果、`boards.json` 及诊断图为最终留存内容。

## 判断运行是否完成

确认进程正常结束，并检查 `<outdir>/boards.json` 是否存在且可解析。`boards/` 为空不一定代表程序失败：默认会跳过空白/墨迹不足的页；可以查看 JSON 中的页面与丢弃原因，或在重新运行时使用 `--keep-empty`。若要核对检测到的板边和交换过程，应在运行期间查看日志，或使用未被清理的 `board_cut/` 中间文件。

验收标准（用户 2026-10-17 定的交付契约）：跑完后 `<outdir>` 里**只有
`boards.json` 和 `boards/`**，`boards/` 里只有编号板页图，没有变体文件。

更多算法背景见同目录 `README.md` 与 `CAPTURE_GUIDE.md`；当其中示例文件名或旧流程说明与本手册不一致时，以当前 `capture.py --help` 和本手册描述的输出文件为准。
