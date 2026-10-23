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
| `--erase-refractory` | `30` 秒 | 擦板翻页后的残留变化抑制时长 |
| `--fps` | `2` | 采样帧率 |
| `--person` | `yoloe` | 人物/遮挡检测方式；也可设 `off` 或 `heuristic` |
| `--polarity` | `light` | 板书颜色；浅色字用 `light`，深色字用 `dark` |
| `--repair-sample-interval` | `1.5` 秒 | 页面活动期间保存候选图的间隔 |
| `--repair-sample-limit` | `12` | 每页最多保留的候选图数 |
| `--wipe-min-abs` | `0.03` | 稳定擦板判据要求的最小窗口移除量；写作状态下同样设为下限 |
| `--wipe-min-hits` | `3` | 普通擦板判据要求的最少强移除观测数 |
| `--wipe-min-peak` | `0.008` | 普通擦板判据要求的单帧移除峰值下限 |
| `--wipe-min-span-s` | `0.75` 秒 | 普通擦板判据的强移除观测最短跨度 |
| `--erase-stable-min-peak` | `0.045` | 普通稳定擦板事件要求的单帧峰值下限 |
| `--erase-writing-min-window-rm` | `0.03` | WRITING 状态下触发擦板所需的窗口移除量 |
| `--erase-writing-min-peak` | `0.006` | WRITING 状态下单次移除峰值下限 |
| `--erase-writing-min-cell-support` | `6` | WRITING 状态下稳定擦除证据至少覆盖的网格数 |
| `--erase-writing-cell-min-rm` | `0.004` | 单个网格计入擦除分布的窗口移除量 |
| `--erase-stable-max-cell-share` | `0.34` | 稳定擦除证据中单个网格占总移除量的最大比例，过滤集中在局部的书写/重配准差分 |
| `--erase-writing-min-rm-add-ratio` | `3.0` | WRITING 状态下触发稳定擦板所需的最低窗口移除/新增比 |
| `--erase-max-window-rm` | `0.12` | 短窗口移除量超过此值时仍按突变/配准异常处理 |
| `--edge-erase-reacquire-guard-s` | `12` 秒 | 重新配准后普通擦板判据的保护时长；保护期另有严格的广域移除判据 |
| `--erase-reacquire-min-window-rm` | `0.105` | 保护期内广域移除判据的 5 秒最小移除量 |
| `--erase-reacquire-min-peak` | `0.023` | 保护期内移除判据要求的单帧峰值下限 |
| `--erase-reacquire-min-cell-support` | `7` | 保护期内移除量至少覆盖的网格数 |
| `--erase-reacquire-max-cell-share` | `0.35` | 保护期内单个网格允许占的最大移除比例 |
| `--erase-reacquire-max-window-rm` | `0.20` | 对齐保护期内允许的最大窗口移除量 |
| `--erase-reacquire-max-peak` | `0.13` | 对齐保护期内允许的最大单帧移除峰值 |
| `--erase-reacquire-rebind-max-window-rm` | `0.14` | 边缘重绑定保护期内允许的最大窗口移除量 |
| `--erase-reacquire-rebind-max-peak` | `0.06` | 边缘重绑定保护期内允许的最大单帧移除峰值 |
| `--erase-reacquire-max-rm-add-ratio` | `2.8` | 保护期内移除/新增率的最大比值 |
| `--erase-reacquire-writing-max-rm-add-ratio` | `1.6` | 保护期内仍处于书写状态时的移除/新增率上限 |
| `--erase-reacquire-fast-min-window-rm` | `0.055` | 保护期内空间分布很广的移除证据可以快速确认的窗口下限 |
| `--erase-reacquire-fast-min-hits` | `2` | 快速确认需要的强移除观测数 |
| `--erase-reacquire-fast-min-span-s` | `0.4` 秒 | 快速确认需要的最短证据跨度 |
| `--erase-reacquire-fast-min-cell-support` | `8` | 非书写状态快速确认要求的最少网格数 |
| `--erase-reacquire-fast-max-peak` | `0.06` | 非书写状态快速确认的单帧移除峰值上限 |
| `--erase-reacquire-fast-rebind-min-window-rm` | `0.08` | 边缘重绑定后快速确认的窗口移除量下限 |
| `--erase-reacquire-fast-rebind-min-peak` | `0.03` | 边缘重绑定后快速确认的单帧移除峰值下限 |
| `--erase-reacquire-fast-rebind-max-peak` | `0.05` | 边缘重绑定后快速确认的单帧移除峰值上限 |
| `--erase-reacquire-fast-rebind-min-ratio` | `0.8` | 边缘重绑定后快速确认的移除/新增率下限 |
| `--erase-reacquire-fast-idle-min-ink` | `0.12` | 非书写且非重绑定状态快速确认所需的当前墨迹比例下限 |
| `--erase-reacquire-idle-min-peak` | `0.08` | 非书写且非重绑定状态常规重捕获路径要求的单帧移除峰值 |
| `--erase-reacquire-fast-writing-max-window-rm` | `0.075` | 仍在书写时快速擦除通道的窗口移除量上限 |
| `--erase-reacquire-fast-writing-max-peak` | `0.04` | 仍在书写时快速擦除通道的单帧移除峰值上限 |
| `--erase-reacquire-fast-writing-max-cell-share` | `0.30` | 仍在书写时快速擦除通道的最大单网格移除占比 |
| `--erase-reacquire-fast-writing-min-ratio` | `1.4` | 仍在书写时快速擦除通道通常要求的移除/新增率下限 |
| `--erase-reacquire-fast-writing-min-ink` | `0.14` | 仍在书写时低移除/新增率候选允许通过所需的墨迹比例 |
| `--erase-reacquire-fast-writing-min-current-rm` | `0.005` | 仍在书写时快速擦除确认帧的最低当前移除率 |
| `--erase-reacquire-fast-writing-max-ratio` | `2.0` | 仍在书写时快速擦除通道的移除/新增率上限 |
| `--erase-reacquire-fast-writing-weak-min-window-rm` | `0.065` | 书写中较弱擦除补充通道的窗口移除量下限 |
| `--erase-reacquire-fast-writing-weak-min-peak` | `0.012` | 书写中较弱擦除补充通道的单帧峰值下限 |
| `--erase-reacquire-fast-writing-weak-max-peak` | `0.020` | 书写中较弱擦除补充通道的单帧峰值上限 |
| `--erase-reacquire-fast-writing-weak-min-ratio` | `1.3` | 书写中较弱擦除补充通道的移除/新增率下限 |
| `--erase-reacquire-fast-writing-weak-min-cell-support` | `5` | 书写中较弱擦除补充通道要求的最少网格数 |
| `--erase-reacquire-fast-writing-weak-min-cell-share` | `0.38` | 书写中较弱擦除补充通道要求的最小单网格占比 |
| `--erase-reacquire-fast-writing-weak-max-cell-share` | `0.50` | 书写中较弱擦除补充通道允许的最大单网格占比 |
| `--erase-reacquire-fast-writing-weak-min-ink` | `0.13` | 书写中较弱擦除补充通道要求的当前墨迹比例 |
| `--erase-reacquire-fast-writing-broad-min-window-rm` | `0.10` | 书写中分布广泛的擦除补充通道窗口移除量下限 |
| `--erase-reacquire-fast-writing-broad-min-peak` | `0.03` | 书写中分布广泛的擦除补充通道单帧峰值下限 |
| `--erase-reacquire-fast-writing-broad-max-peak` | `0.04` | 书写中分布广泛的擦除补充通道单帧峰值上限 |
| `--erase-reacquire-fast-writing-broad-min-ratio` | `1.2` | 书写中分布广泛的擦除补充通道移除/新增率下限 |
| `--erase-reacquire-fast-writing-broad-max-ratio` | `2.0` | 书写中分布广泛的擦除补充通道移除/新增率上限 |
| `--erase-reacquire-fast-writing-broad-min-cell-support` | `4` | 书写中分布广泛的擦除补充通道要求的最少网格数 |
| `--erase-reacquire-fast-writing-broad-max-cell-share` | `0.45` | 书写中分布广泛的擦除补充通道允许的最大单网格占比 |
| `--erase-reacquire-fast-writing-broad-min-ink` | `0.17` | 书写中分布广泛的擦除补充通道要求的当前墨迹比例 |
| `--erase-reacquire-fast-min-ratio` | `0.5` | 快速确认的窗口移除/新增率下限；上限由 `--erase-reacquire-fast-max-ratio` 设置 |
| `--erase-reacquire-fast-max-ratio` | `8.0` | 快速确认的窗口移除/新增率上限 |
| `--erase-partial-min-peak` | `0.006` | 弱移除后短时间出现新书写时，部分擦除候选的单帧峰值下限；候选峰值还必须低于普通擦除峰值门槛 |
| `--erase-partial-min-window-rm` | `0.03` | 弱擦除候选的窗口移除量下限，独立于普通擦除阈值 |
| `--erase-partial-min-cell-support` | `3` | 弱擦除补充路径要求覆盖的网格数 |
| `--erase-partial-max-cell-share` | `0.6` | 弱擦除补充路径中单个网格允许占的最大移除比例 |
| `--erase-partial-max-window-rm` | `0.043` | 弱擦除候选窗口移除量上限 |
| `--erase-partial-min-ink` | `0.15` | 弱擦除候选要求的当前墨迹比例下限 |
| `--erase-partial-max-illum-delta` | `6.0` | 弱擦除候选允许的最大亮度偏移 |
| `--erase-partial-max-rm-add-ratio` | `3.0` | 弱擦除候选允许的最大窗口移除/新增比 |
| `--keep-empty` | 关闭 | 默认不导出判为空白的板页；加此开关可保留 |
| `--no-diag` | 关闭 | 加此开关可跳过诊断图生成 |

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

```text
<outdir>/
├── boards/
│   ├── b00e00_s00.png
│   ├── b00e00_s00_src.png
│   ├── b00e00_s00_ocr.png
│   ├── b00e00_s00_revealed.png   # 若本次保存了可见度热图
│   └── b00e00_s00_ink.png        # 若本次保存了墨迹掩码
├── boards.json
├── boards_diag/                  # 除非使用 --no-diag
└── run.log                       # 某些入口/运行配置会保存日志
```

### `boards/` 中的图片

- **`b00e00_s00.png`：最终板页图。** 这是供人查看及下游处理的主要图片。候选取样间隔内，程序挑选质量较好的图像，并用同一页面其他时刻可见的像素补齐人物或短时遮挡部分；不会把不同时间的整板内容拼成一张图。默认输出偏向保留浅色板书。
- **`*_src.png`：所选来源帧的板面裁剪。** 保留该帧原有遮挡，可用来核对最终图的来源和修复位置。它不是最终清理图。
- **`*_ocr.png`：OCR 输入图。** 将板书转换为深色字/浅色底并缩放，便于文字识别；它是派生图，不代表另一次采集。
- **`*_revealed.png`：像素可见度图（若存在）。** 颜色/亮度表示该位置在候选时段内被观察到的程度，用于检查遮挡区域是否曾被其他帧看到。它不是板书成品。
- **`*_ink.png`：墨迹掩码（若存在）。** 二值/灰度形式的书写区域，用于事件判断或质量诊断，不是可读板书图。

当前周期采样后的最终导出保证生成主图、`_src` 和 `_ocr`；热图、墨迹掩码及中间调试文件可能由具体分支生成或在结束清理时移除。判断本次实际生成了哪些文件，应以 `boards/` 目录和 `boards.json` 中的路径为准。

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

更多算法背景见同目录 `README.md` 与 `CAPTURE_GUIDE.md`；当其中示例文件名或旧流程说明与本手册不一致时，以当前 `capture.py --help` 和本手册描述的输出文件为准。

## 擦板标注验收

`check_wipes.py` 按事件的实体板标签（如 `b00e01`）与标注时间进行一对一、保序匹配；
默认只把 60 秒内的事件视为同一次（可用 `--pair-window` 调整），
输出漏报、误报、逐事件时间差及 MAE。擦板事件的 `t` 是检测到的擦板起始时刻；
`confirmed_at` 是状态机确认时刻，仅用于诊断延迟。标签时间是近似时间时，优化目标是
先做到零漏报、零误报和零身份错配，再降低 MAE。

```bash
python steps/01_wholeboard_capture/capture.py data/wzf/test1/1.mp4 \
  --outdir /tmp/wzf_test1
python steps/01_wholeboard_capture/check_wipes.py \
  data/wzf/test1/123.txt /tmp/wzf_test1/boards.json

python steps/01_wholeboard_capture/capture.py data/wzf/test2/2.mp4 \
  --duration 3000 --outdir /tmp/wzf_test2_50m
python steps/01_wholeboard_capture/check_wipes.py \
  data/wzf/test2/标注.txt /tmp/wzf_test2_50m/boards.json --limit 3000

python steps/01_wholeboard_capture/capture.py data/wzf/test3/3.mp4 \
  --duration 3000 --outdir /tmp/wzf_test3_50m
python steps/01_wholeboard_capture/check_wipes.py \
  data/wzf/test3/标注.txt /tmp/wzf_test3_50m/boards.json --limit 3000
```

每次算法迭代应使用独立输出目录，并记录代码版本、运行参数和三组对照结果。只有三组
均无漏报、误报及板身份错配才算通过；`check_wipes.py` 在仍有漏报或误报时返回非零状态。
