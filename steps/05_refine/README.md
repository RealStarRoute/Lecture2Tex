# ⑤ refine — API 辅助下的 OCR × ASR 互证互补（未实现，占位）

> 2026-10-16 步骤重排：本目录由「精筛」改为 **⑤ API 辅助下的 OCR × ASR 互证互补**。
> 旧精筛（`refine_lines.py`：水印 / 播放器 UI / 包含式重复判据，就地改写
> `lines.json` / `ocr.json`）整目录归档在 `archive/refine_lines.py`
> （配套说明同目录 `archive/refine_lines_README.md`）。

状态：**未实现**。`run.sh` 第 5 步打印占位提示后跳过，流水线不受影响。

入口约定（实现时沿用）：`steps/05_refine/tune_ocr_asr.py <workdir> [--video <vid>]`
—— 就地校正/标注 `ocr.json` / `asr.json`，**不产出下游必需文件**（程序缺位时
跳过而不是报错，整条流水线仍能跑完）。
