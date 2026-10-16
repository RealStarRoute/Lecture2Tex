# archive/ —— 已归档的早期探索代码
> 📌 **状态说明**：本文是**归档说明**，**不作为当前施工依据**。
> 当前权威任务清单是 `方案-挑战杯版.md` §5（12 项路线图）。
> 本文描述已归档的早期探索代码，不属于主链路，与 12 项路线图无直接对应。

这里的六个文件**不属于主链路**，保留是为了留痕（实验记录、可复现的中间结论），
**不保证维护**。

📄 同目录的 **`已清理的临时数据.md`** 记录了 2026-10 删除的 `data/frames/`、
`data/videos/`、`data/images/` 三个临时目录（60.9 MB / 552 文件）——
为什么可以删、删了什么、哪些不可重建、怎么重建。

| 文件 | 原用途 | 被谁取代 |
|---|---|---|
| `compose_board.py` | 多帧逐像素中位数 + inpaint，把同一块板拼成一张干净图（**抹掉老师**） | `steps/01_wholeboard_capture/board_timeline.py` 的 M2 中值底板 + 差分投票累积 |
| `segment_board.py` | 按内容相似度找板书状态边界，段内融合（484s → 40 段） | `steps/01_wholeboard_capture/board_lines_batch.py`（按硬切 + 内容分块） |
| `extract_frames.py` | 按 ASR 时间戳抽帧，每段出一张干净板书图（112 段 → 112 张） | 同上 |
| `refine_lines.py` | 精筛：水印 / 播放器 UI / 包含式重复判据，就地改写 `lines.json` / `ocr.json`（run.sh 第 5 步） | 2026-10-16 步骤重排：⑤ 改为 OCR×ASR 互证互补（`steps/05_refine/` 占位） |
| `refine_lines_README.md` | 上者的说明文档 | 同上 |
| `tuneOcrAsr_README.md` | ⑥ 旧「OCR/ASR 调优」步骤说明（程序从未就位） | 2026-10-16 步骤重排：⑥ 改为按时间戳嵌入非文本图形（`steps/06_assemble/` 占位） |

## 为什么归档

主链路是（见 `run.sh`）：

```
board_lines_batch → asr_whisper → ocr_lines → extract_pictures+filter → build_tex → polish_tex

> 2026-10-16 重排：原链上的 `refine_lines` 归档（第 5 步改为 ⑤ 互证占位），
> 第 4 步新增筛图（`filter_pictures.py --prune`）。
```

这三个模块**一个都不在这条链路上**。它们的思路在方案探索阶段是对的，
`segment_board` 的「按内容切段」甚至一度是最佳方案，但队友那套
（ECC 对齐 + 中值底板 + 差分投票 + DBNet 逐行检测 + 回原始分辨率挑最清晰帧）
在实测中明显更好，所以整条思路被换掉了。

留着它们的实际代价：

- `compose_board` 第一遍把**每帧全分辨率图**存进列表，第二遍又重读一遍。
  944×1790 约 5 MB/帧 × 484 帧 ≈ **2.4 GB 常驻**。
- `segment_board` / `extract_frames` 的 `--person-dilate` / `--align` 是
  **静默 no-op**（参数收下了、函数体从不引用，还写进 manifest），
  看代码的人会以为它生效了。
- 三个文件里「参照四边形 + 剔离群」的阈值口径互不一致。
- `extract_frames` 帧名用 `f%05d`，仓库其他地方用 `f%04d`。
- 两套「粉笔掩码」实现：这里只认亮字，`board_timeline` 那份是极性感知的，
  所以白板/幻灯片的结论会分叉。

详见 `代码审计报告.md` §5.1。

## 怎么跑（仍然能跑）

它们原本靠「以 `src/` 为脚本目录运行」才能 `import detect_board`，
移到 `archive/` 之后每个文件顶部加了一行把 `src/` 塞回 `sys.path` 的垫片。
**从仓库根运行即可：**

```bash
python archive/compose_board.py data/frames/v4 --start 0 --end 60 --out clean.png
python archive/segment_board.py data/frames/v4 --out data/seg
python archive/extract_frames.py data/4/4.mp4 --asr data/4/asr.json --out data/ex
```

⚠️ `segment_board` **至少需要约 12 帧**：它的参照四边形迭代要足够样本，
帧太少会得到空的 `diffs`（已加了明确的前置检查，不再抛 numpy 内部错误）。

## 什么**没有**归档

`steps/01_wholeboard_capture/detect_board.py` 留下了——它被这三个文件 import，但**同时**是一个
可以独立使用的单帧/目录检测 CLI，`experience.md` §3.5 里还在引用：

```bash
python steps/01_wholeboard_capture/detect_board.py data/frames --json out.json
```
