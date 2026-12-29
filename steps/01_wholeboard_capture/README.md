# 整板采集与幻灯片分页

[流水线](../README.md) · [后续板书识别](../03_ocr/README.md)

这一阶段决定后续模型能看到哪些课堂画面。一块黑板可能经历书写、遮挡和擦除，连续几十秒的静止画面也可能只是同一张幻灯片。采集器要保留有教学内容的状态和时间范围，减少重复帧。

## 从视频到板页

| 模块 | 负责的判断 |
| --- | --- |
| [calibrate.py](calibrate.py) · [detect_board.py](detect_board.py) | 板面、人物、画面布局与目标区域 |
| [scanner.py](scanner.py) · [cpu_scan.py](cpu_scan.py) | 视频抽样、批量检测与扫描缓存 |
| [paginate.py](paginate.py) · [mixed_capture.py](mixed_capture.py) | 擦板、换页、分栏及黑板和投影混合场景 |
| [render.py](render.py) | 选帧、去重、板面合成并输出清单 |

## 在独立目录复现

```sh
python steps/01_wholeboard_capture/boardscan.py "data/演示课程/1/1.mp4" --outdir "data/演示课程/1"
python steps/01_wholeboard_capture/boardscan.py "data/演示课程/1/1.mp4" --outdir "data/演示课程/1" --reuse-scan
```

第二条用于调整分页或渲染后复用同一视频的 `scan.npz`。更换视频、检测器、采样策略或画面区域后请重新扫描。`--no-filter-screen` 可以在对照实验中关闭幕布过滤，需另存结果以便比较。

## 如何检查

先看 `logs/wholeboard_capture.log` 的已处理帧数，再抽查 `boards.json` 对应的原视频。分别选一次擦板、一次翻页和一次教师遮挡。核对公式末行、左右分栏、投影边缘以及分页前后的时间范围。扫描耗时应区分解码、推理和渲染；进度仍在增加时，先记录单位时间处理帧数再判断是否停滞。
