# 板书与幻灯片识别

[整板采集](../01_wholeboard_capture/README.md) · [语音转写](../02_asr/README.md) · [材料互证](../05_refine/README.md)

识别阶段将一页画面中的文字、公式和区域整理成可追溯的记录。诊断时先查原图，再看逐板结果，最后检查合并后的 `ocr.json`。上游没有采到的笔画无法靠合并恢复。

## 两轮识别怎样配合

1. [board_ocr.py](board_ocr.py) 先识别板页主图。首轮结果通常放在 `board_ocr_pass1/`，汇总为 `ocr.pass1.json`，供语音识别提取词汇和上下文。
2. 取得带时间范围的转写后，用相关语句辅助复读板页。首轮可以提前开始，最终板页若发生变化，需要重新核对。
3. [arbitrate.py](arbitrate.py) 核对两轮有分歧的内容。[collect_board_ocr.py](collect_board_ocr.py) 将逐板记录汇总为后续可用的文件。
4. 语音里没有念出的板书仍可能是关键证据。重点核对正负号、上下标、分母、单位、积分限和相邻行的从属关系。

## 复现一次识别

先把待测的板页主图放入独立的 `sample-boards/`。不要把原图、增强图、去遮挡图和同一板面的多个副本同时当作不同板页。使用 API 需要具备视觉能力的接口，下面第一条命令会产生用量。

```sh
python steps/03_ocr/board_ocr.py "data/演示课程/1/sample-boards" --mode whole --ocr-backend api --outdir "data/演示课程/1/board_ocr"
python steps/03_ocr/collect_board_ocr.py "data/演示课程/1" --out "data/演示课程/1/ocr.json"
```

需要带语音复读时查看 `--asr` 和 `--boards-json`。进行模型对照时将不同批次放在独立工作目录里，记录模型、图片尺寸和实际成功板数。`--OCRlocal` 是主流水线的本地后端开关，需要另行准备模型。

## 遇到异常

| 现象 | 检查顺序 |
| --- | --- |
| 界面长时间停在首轮 | 先看 `logs/board_ocr_pass1.log` 和逐板文件是否继续增加，再看超时、网络、服务额度 |
| 同一公式重复多遍 | 先排查辅助图混入输入，再检查分区和重叠区域 |
| 公式字符缺失 | 放大原始板页，区分采集不清、区域切断、模型漏识别与合并丢行 |
| 两轮结果冲突 | 保留两轮原始记录、板号和时间范围，核对画面与原音 |

接口配置见[配置示例](api_config.example.json)。分区逻辑见 [board_regions.py](board_regions.py) 和 [board_structure.py](board_structure.py)。
