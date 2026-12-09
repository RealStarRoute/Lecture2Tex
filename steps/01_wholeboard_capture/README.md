# 01_wholeboard_capture：整板采集

阶段 ① 采用「先粗扫、后精修」的 v2 架构（`calibrate → scan → paginate → render`），由仓库根目录的 `run.sh`、`pipeline_dag.py` 和 `run_incremental.py` 统一调用 `boardscan.py`，单进程一步产出 `<工作目录>/boards/*.png`、`boards.json` 与粗扫缓存 `scan.npz`。

## 目录结构

- `boardscan.py`：统一 CLI 入口与对外兼容门面。
- `scan_config.py`：全局分辨率、网格、分页与去重常量。
- `calibrate.py`：视频画像校准（960 宽降采样 + 批量 YOLOE 检测，自动识别纯黑板 / 左右分栏 PPT / 画中画 PiP PPT 与板面颜色 ROI）。
- `scanner.py`：1 fps 分段并行粗扫（ffmpeg 管道预缩放 + CPU/GPU 自适应批量人形检测 + PPT/静止帧跳过）及 `scan.npz` 读写。
- `paginate.py`：布局分段、黑板擦除分页、分栏 PPT 翻页与画中画 PiP 混合课分页。
- `render.py`：笔画/网格去重、多视角曝光对齐羽化精修、内存态幕布假板过滤（复调 `eval/filter_screen_boards.py`）与 `boards.json` 写出。
- `detect_board.py`、`weights.py`：YOLOE-26 零样本板面/人形检测器（支持单帧与批量推理）及模型权重自动定位。
- `test_boardscan.py`、`test_dedup_time_spans.py`、`test_filter_screen_boards.py`：本阶段单元测试套件。

## 常用命令

```bash
# 运行整板采集（默认内置幕布假板过滤，可用 --no-filter-screen 或 FILTER_SCREEN_BOARDS=0 关闭）
~/venvs/scinote/bin/python steps/01_wholeboard_capture/boardscan.py data/高等代数/1/1.mp4 --outdir data/高等代数/1

# 复用 scan.npz 仅重跑分页与精修渲染
~/venvs/scinote/bin/python steps/01_wholeboard_capture/boardscan.py data/高等代数/1/1.mp4 --outdir data/高等代数/1 --reuse-scan

# 运行单元测试
~/venvs/scinote/bin/python -m unittest discover -s steps/01_wholeboard_capture -p 'test_*.py' -t steps/01_wholeboard_capture -v
```
