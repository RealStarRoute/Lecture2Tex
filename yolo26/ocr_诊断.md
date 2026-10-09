# 三方 OCR 对照结论（test1.mp4 / 板1 / 21 行）
> 📌 **状态说明**：本文是**参考存档**（OCR 诊断记录），**不作为当前施工依据**。
> 当前权威任务清单是 `方案-挑战杯版.md` §5（12 项路线图）。
> 与第 3 项「OCR：本地 / API 可自选」相关，仅供诊断参考。

输入为**同一批原始 `m3_lines/lines/*.png` 裁剪**，只换识别器。

| 识别器 | 模型 | 设备 | 备注 |
|---|---|---|---|
| mobile | PP-OCRv5_mobile_rec (16.5 MB) | CPU | `paddle_rec.py --model PP-OCRv5_mobile_rec` |
| server | PP-OCRv5_server_rec (84.4 MB) | CPU | `paddle_rec.py --model PP-OCRv5_server_rec` |
| VL | PaddleOCR-VL-1.6 (0.906 B) | **cuda / bfloat16** | `ocr_paddle.py` |

两两字符集合重合率（越低 = 分歧越大）：

```
mobile ↔ server : 0.489
server ↔ VL     : 0.358
mobile ↔ VL     : 0.350
```

## 结论一：识别器各有所长，但都不是主要瓶颈

- **数学公式 → VL 完胜**。`line_0013`：
  - VL：`\(a_{14}-a_{n}=\frac{1}{n+1}+\frac{1}{n+2}+\cdots+\frac{1}{2n}\geq\frac{n}{2n}=\frac{1}{2}\)` ✅
  - PP-OCR mobile/server：`A-q=m++…+==2` / `a-a=+=` ❌（完全不成立）
- **中文正文 → server 略优**。`line_0009`：server `如何判定an仅敛？`（“仅敛”≈“收敛”）比 VL 的 `及敛` 更接近；`line_0008` server 的 `对于n≥1` 也正确，VL 丢成 `n=1`。
- **VL 会编造**。`line_0012` 尾部凭空补出 `，则称 f(Q) 为 C_n→∞ 的极值。`；`line_0011` 补出 `证对于 n≥2，计算`。—— 板书残缺时 VLM 倾向“猜完整句子”。
- **增强反而有害**：同一识别器下，原始 `lines/` 明显优于我增强过的 `lines_tuned/`
  （server 0.578 → 0.457，mobile 0.518 → 0.367）。**增强结果已偏离识别器的训练分布，默认不要用。**

## 结论二：真正的瓶颈是上游裁剪质量

对 21 个框做几何自检（`python` 统计见下），发现的是**系统性缺陷**，不是噪声：

### 1) 13/21 对框互相重叠，且重叠量恒为 ~17–21 px

```
line_0001 ∩ line_0003  IoU=0.16  重叠区 479x15px
line_0002 ∩ line_0004  IoU=0.22  重叠区 122x17px
line_0004 ∩ line_0007  IoU=0.18  重叠区 138x13px
line_0007 ∩ line_0009  IoU=0.13  重叠区 148x17px
line_0008 ∩ line_0010  IoU=0.15  重叠区 270x17px
line_0012 ∩ line_0019  IoU=0.21  重叠区 365x21px
line_0013 ∩ line_0014  IoU=0.21  重叠区 416x21px
line_0020 ∩ line_0021  IoU=0.21  重叠区 428x21px
... 共 13 对
```

重叠量 ~17 px ≈ `2 × --band-pad-y(8) + 1`。原因很清楚：**行带先在墨迹核心行上量化，然后各自独立向上下各 padding 8 px**，
相邻两行在核心空间只差 1 px，扩完就必然咬在一起。后果是**每一行的裁剪里都混进了相邻行的笔画**——
这正是 `line_0009` 读出 `如何判定a反欲？`、`line_0011` 读出 `定义Cacy对于教A，0` 这类“多出半截字”的直接来源。
单行识别器（PP-OCR rec）对此毫无抵抗力。

### 2) 贴边伪行把首行切两半

```
line_0001  491x32 @(615,0)   贴板顶(y=0) / 宽高比 15.3
```

`y0 = 0`、宽高比 15.3 的扁条，实际抓到的是**板的上边框 + 第一行字的上半截**。
肉眼可见：裁剪图上半是板外灰墙，下半是黑板和被切断的字。三个识别器分别读成
`H3870` / `Me` / `No.15` —— 全是瞎猜。这是**板四边形上边缘压字**所致。

### 3) 笔画碎片当行

```
line_0006  9x30 @(1184,57)   过窄(9px) / 宽高比 0.3
```

一个 9 px 宽的笔画残片。`m3_lines.py:317` 的下限是 `cx2-cx1 < 8`，形同虚设。
三个识别器分别给出 `/`、`/`、`7`。

### 4) 跨栏粘连

```
line_0011  960x61 @(64,147)   宽高比 15.7   ← 板宽仅 1286
line_0015  871x68 @(109,316)  宽高比 12.8
```

`line_0011` 横跨左右两栏，把两行并成一个裁剪，任何单行识别器都读不对。

## 建议

1. **行带 padding 改为“只向空白生长”**：band 上下扩边时，不得越过相邻 band 的墨迹核心边界。
   这样既满足“完整包含字”，又不引入邻行污染 —— 这是收益最大的一处修改。
2. **板四边形外扩 2–3 %** 后再透视矫正（`m3_boards.py:328` 的 `rectify(quad)` 目前是零边距），
   让贴边首行不再被切。
3. **`m3_lines.py:317` 的最小尺寸下限提到 ~14 px**，并把不合格框标 `suspect` 而不是静默丢弃
   （用户要求“一定完整包含字”，故保留 + 标红复核，不删）。
4. **分层用识别器**：公式行 → VL-1.6；中文正文 → PP-OCRv5_server_rec；两者不一致的行自动进人工复核队列。
5. 默认**关闭** `lines_tune` 增强，除非确认为识别器重新调过参。

## 复现命令

```bash
# PP-OCR 两档（.venv_paddle）
.venv_paddle/bin/python paddle_rec.py m3_lines/lines/*.png --model PP-OCRv5_server_rec --out rec_server.json
.venv_paddle/bin/python paddle_rec.py m3_lines/lines/*.png --model PP-OCRv5_mobile_rec --out rec_mobile.json

# VL-1.6（主环境，自动选 cuda）
python ocr_paddle.py m3_lines/lines/*.png --task ocr --out vl_raw.txt
```
