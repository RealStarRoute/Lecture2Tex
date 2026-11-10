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
