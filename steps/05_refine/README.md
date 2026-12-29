# 板书、语音与插图互证

[语音](../02_asr/README.md) · [板书](../03_ocr/README.md) · [插图](../04_pictures/README.md) · [分章写稿](../06_dsh_writer/README.md)

本阶段按课堂时间组织材料。老师可能先讲后写，也可能在整页板书完成后补讲一个条件。对齐时既要保留只写在板上的公式，也要保留只在语音中出现的解释和题目要求。

## 怎样读中间结果

1. [ingest.py](ingest.py) 读取转写、板页和识别记录。先确认它们来自同一视频，时间单位一致。
2. [align.py](align.py) 将语句匹配到相关板面。相邻页内容相似时，重点检查跨页推导和教师回看上一页的片段。
3. [figures.py](figures.py) 与 [figure_clock.py](figure_clock.py) 处理插图关联及时间线索。检查图像来源和讲解位置。
4. [fuse.py](fuse.py) 汇总材料并调用必要的检查或修正逻辑。`fuse.json` 是写稿输入；`fuse.audit.json` 和互证报告用于追溯处理过程。

仅语音任务允许零块板。完整视频若意外变成零块板，应先检查采集结果和模式参数。

## 调试入口

下列命令在独立工作目录中运行。每一步都可能写入阶段输出，比较方案时不要共享同一份结果目录。

```sh
python steps/05_refine/tune_ocr_asr.py "data/演示课程/1" --inspect
python steps/05_refine/tune_ocr_asr.py "data/演示课程/1" --stop-after align
python steps/05_refine/tune_ocr_asr.py "data/演示课程/1" --no-llm
```

[tune_ocr_asr.py](tune_ocr_asr.py) 转发到 `fuse.main`。`--profile` 选择处理方式，配置见 [profiles.json](profiles.json)。主流水线读取 `REFINE_PROFILE`，默认值为 `stub`。不要把只完成对齐的结果当作完整模型互证。

## 排错示例

物理课出现与语境不符的化学名词时，先回听原句，核对同一时间段的公式、单位和板书。再查 `asr.json` 的原始词、`ocr.json` 的符号和 `fuse.json` 中的合并结果。如果证据不充分，保留不确定性。全局替换同音词会破坏真正讲到该术语的其他课程。
