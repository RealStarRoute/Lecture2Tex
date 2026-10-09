# 02_asr —— 语音转写

## 路线图位置

> 对应 `方案-挑战杯版.md` §5 第 4 项（ASR / turbo 性能比较）。**状态**：🟡 已实测、待补。turbo 实测 **6.24×**（221.73s → 35.52s），模型 **3.09 → 1.62 GB**，术语召回 25% → 46%（**反直觉，尚未复现**）；**生产 hotwords 组合未测**。

## 运行目标

**把讲课语音转成文字，并且每一个字都带时间戳。**

两个目标缺一不可，而且**第二个比第一个更关键**：

> 「带时间戳」不是可选项。整条流水线要把**板书行**和**讲解**按时间配对
> （`build_tex.py` 用 `t0 <= start < t1` 把 ASR 段落分给屏幕片段），
> 没有时间戳就做不了对齐。所以本模块返回的是 `Transcript`（含 `Segment` 列表），
> **不是一个字符串**。

第二个目标：**术语要准**。Whisper 对专业名词错得很离谱——实测把「映射」听成「影射」15 次。

## 输入 / 输出

| | |
|---|---|
| 输入 | 视频或音频文件（视频直接传，自动取音轨） |
| 输出 | `asr.json` —— 结构化结果，含全文 + 分段（带时间戳 + 质量指标） |
| 输出 | `*.srt` —— 字幕（可选，给人看的副产品） |

```jsonc
{
  "text": "...", "language": "zh", "duration": 2076.0,
  "segments": [
    { "start": 12.3, "end": 18.7, "text": "...",
      "avg_logprob": -0.21,      // 幻觉过滤依据
      "no_speech_prob": 0.02,    // 留着排查用，⚠️ 不做过滤依据
      "compression_ratio": 1.8 }
  ]
}
```

## 怎么跑

```bash
# 正常跑（理论热词默认从 hotwords-default.txt 读）
python steps/02_asr/asr_whisper.py <视频> --language zh --model large-v3 --beam-size 5 \
    --hotwords "$(paste -sd, steps/02_asr/hotwords-default.txt)" \
    --json <工作目录>/asr.json --srt <工作目录>/x.srt

# 不知道这节课讲什么：先花 1 分钟探底，再定热词
python steps/02_asr/asr_whisper.py <视频> --language zh --quiet 2>&1 | head -40
```

## 热词（本步骤唯一被基准量出来的收益）

`hotwords-default.txt` 是**默认热词表**：**每行一个词，最要紧的词重复三行**。
改热词只改这个文件。用 `HOTWORDS='a,b,c'` 可以临时覆盖。

三条实测结论：

1. **`--hotwords` 是唯一被基准测出来的 ASR 收益**。术语召回率 **25% → 91%**
   （`映射` 13/16、`定义域` 7/7、`值域` 11/11、`原像` 2/2）。
2. **最要紧的词重复写三遍效果最好**——Whisper 对只出现一次的热词加权不足：
   ```
   --hotwords '映射'            → 映射×1   影射×15  ❌
   --hotwords '映射,映射,映射'  → 映射×16  影射×0   ✅
   ```
3. **不要开 `--vad`** —— 长音频上它会丢内容。

量化改动效果用 `../../eval/asr_terms.py`。

## 关键设计

| 设计 | 为什么 |
|---|---|
| 用 **faster-whisper**（CTranslate2）而不是 openai-whisper | 同一份权重推理快约 4 倍、显存更省，自带 VAD 模型离线可用 |
| 解码走 **PyAV** | 不需要额外装 ffmpeg |
| **幻觉过滤只看 `avg_logprob`** | 长度/重复度硬阈值是物理上不可能的判据。⚠️ **不要用 `no_speech_prob`**：它是「每 30 秒窗口」一个值而非每段一个，拿它做段级过滤会把真实讲课内容成片删掉 |
| **响度归一**：自适应增益 + 严格防削波 | 不是无脑放大。**降噪（ffmpeg `afftdn`）实测有害** |
| `_patch_av_open()` 兜底 | `av>=19` 删掉了 `metadata_errors` 参数会导致 `TypeError`，本机固定在 16.1.0 |

## 常见坑

- **`--hotwords` 与 `--prompt` 互斥**，同时给的话 hotwords 会被忽略。
- 显存 8GB 要**串行**：转写完记得 `unload()`，否则后面抽帧/OCR 会显存不足。
- 与第 1 步**互不依赖**，显存够就并行跑（whisper ~3GB + 抽行 ~2.5GB）。

## 相关

- 实测数据与坑：`../../experience.md` §7.1、§7.5、§7.6、§7.8
- 下一步：`../03_ocr/`
