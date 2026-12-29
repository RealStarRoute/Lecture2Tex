# 课堂语音转写

[流水线](../README.md) · [首轮板书](../03_ocr/README.md) · [材料互证](../05_refine/README.md)

转写把课堂音轨整理成带起止时间的语句。下游依靠这些时间将公式、讲解和插图关联到同一段视频。只有连续文本时，即使读起来通顺，也无法验证联动定位。

## 设备与后端

| 路径 | 实现 | 运行特点 |
| --- | --- | --- |
| Windows 本地 | [asr_qwen.py](asr_qwen.py) | Qwen3-ASR 与对齐模型，按显存预算调整批量 |
| Mac 本地 | [mac_sense.py](mac_sense.py) | SenseVoiceSmall，按静音位置切分。与视觉 MPS 路径独立 |
| 云端 Filetrans | [asr_api.py](asr_api.py) · [filetrans.py](filetrans.py) | 本地提取音频，提交转写任务并获取句级时间 |
| 其他接口 | [asr_api.py](asr_api.py) | 保留分片接口；返回格式和时间精度取决于接入方式 |

Windows 学生版先做设备检测。Mac 入口即使调用 `asr_api.py`，也会在有 `JIXUE_SENSE_DIR` 时先尝试本地识别。排查是否用了云端应看 `logs/asr.log`、`asr.json` 和请求账单，不能只看文件名或设备型号。

## 独立运行

在仓库根目录使用已安装依赖的解释器。以下本地例子需要可用模型和首轮 OCR 文件。缺少首轮结果时可去掉 `--ocr` 做无上下文对照。

```sh
python steps/02_asr/asr_qwen.py "data/演示课程/1/1.mp4" --ocr "data/演示课程/1/ocr.pass1.json" --json "data/演示课程/1/asr.json" --srt "data/演示课程/1/1.srt"
```

准备云端对照时，在单独工作目录中配置授权的网关和 `ASR_MODE=filetrans`，调用 `asr_api.py` 的 `--json`、`--srt` 参数。确认音频可用于该服务后再提交。不要把模型密钥写入命令行或转写文件。

## 质量检查

1. 以原视频为准，比对开头、中段、结尾、长停顿和切片交界处。注意重复句、漏句和时间漂移。
2. 对照首轮 OCR 与 [热词文件](hotwords-default.txt) 检查专有名词。若模型复述提示词或术语与语境冲突，回听原句并检查板书。
3. 比较两个后端时使用同一音轨、同一时间范围和相同抽样点。记录解码、转写、对齐、上传等待与失败重试，单列首次下载耗时。
4. 对物理量、符号和单位继续做跨来源核对。识别出的词不能单独决定公式。
