# 01_wholeboard_capture：整板采集

正式流程由仓库根目录的 `run.sh` 和 `run_incremental.py` 调用 `capture.py`，生成 `<工作目录>/boards/`、`boards.json` 和 `board_cut/` 诊断结果。采集按固定间隔保留候选帧，并从候选帧中选择清晰度较高的一帧；被人遮挡的像素只用同一页其他时刻可见的像素修复。

## 目录内容

- `capture.py`：整板采集、事件判断、候选帧修复与落盘。
- `accum.py`、`events.py`、`boardloc.py`：累积、事件状态和板面跟踪。
- `edge_gate.py`、`edge_identity.py`：用板边轨迹确认完整框并关联板面身份。
- `board_cut/`：板边预扫描、轨迹图和交换检测；`cut_surface.py` 是采集时调用的预扫描程序。
- `detect_board.py`、`weights.py`：YOLOE 板面检测及模型权重定位，仍被新流程使用。
- `test_*.py`：整板采集流程的单元测试；其余诊断脚本可单独运行，不属于正式流水线必跑步骤。

旧的按行切板实现及其专属采样、融合和实验脚本已从本目录清理。下游已全面改吃 `boards.json`：`run.sh` 的板页主图清单直接读其中登记的 `image` 字段，并在喂给 ③/④ 前过滤掉 `_src` / `_ocr` / `_revealed` / `_ink` 等派生图；⑤ 也用 `boards.json` 的 `t_start` / `t_done` 把板书和讲话按时间窗联结。

## 验证

```bash
cd steps/01_wholeboard_capture
python -m unittest test_capture_quality.py test_motion_reacquire.py test_edge_gate.py test_edge_identity.py
```

详细参数和输出说明见 [`CAPTURE_GUIDE.md`](CAPTURE_GUIDE.md)。

当前运行入口、常用命令和各类输出图片说明见 [`RUNBOOK.md`](RUNBOOK.md)。

## 2026-11-20 追加（boardscan.py，PPT 录屏课三类修复）

正式分页主入口是 `boardscan.py`（run.sh 默认 v2；上述 capture.py 为 v1 旧路径）。本轮在 data/3 系列 17 讲实测中修了三类问题：

- **校准兜底**：纯 PPT 录屏课检测器只认出照片栏小幕布时 ROI 为空（兜底一：按列亮度断崖裁栏+重算板面颜色）；ROI 钉在照片栏黑板条、左侧亮区覆盖不足时补断崖左侧 ROI（兜底二）。
- **slide 翻页信号**：白底文字 PPT 页间灰度直方图几乎不动，补「旧内容消失率」与「Jaccard≥0.55 重组」两路信号；pick 帧无内容时取本页时段内 dark 最多帧；`slide_bbox` 乱序框返回 None + deliver 兜底过滤。
- **空板过滤**：教室分支黑板条墨迹 <40 格时，有亮底大块转 slide 取课件页，否则丢页（data/3/2 曾 4 段假板流入 OCR）。

附带：合并 slide 页时保留旧页时间起点（内容被新页覆盖时，旧页几分钟的讲解窗口不再丢失——⑤ 互证按板窗口对齐语音）。
