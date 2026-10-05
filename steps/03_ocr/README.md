# 03_ocr —— 板书行 OCR

## 运行目标

**把第 1 步切出来的每一张板书行图，识别成文字，产出一份与行表按 `id` 对齐的 `ocr.json`。**

板书是碎片、还混着公式，所以这一步的输出不是给人读的，而是给下游
`build_tex.py` / `polish_tex.py` 当**素材**用的。

## 两个文件的分工

| 文件 | 角色 |
|---|---|
| `ocr_lines.py` | **批量执行 + 落盘**：读 `lines.json`，逐张图跑识别，写 `ocr.json` |
| `ocr_paddle.py` | **模型封装**：PaddleOCR-VL-1.6 的加载与推理，可单独当工具用 |

## 输入 / 输出

| | |
|---|---|
| 输入 | `<工作目录>/lines.json`（第 1 步的产出）+ `lines/line_XXXX.png` |
| 输出 | `<工作目录>/ocr.json` |

```jsonc
{
  "video": "...", "model": "PaddleOCR-VL-1.6", "task": "ocr",
  "n_lines": 24, "n_ok": 24, "n_empty": 0,
  "lines": [
    { "id": 1, "image": "lines/line_0001.png",   // ⚠️ 沿用 lines.json 的值，带 lines/ 前缀
      "t_first": 0.0, "t_picked": 483.0,
      "w": 412, "h": 48, "quality": 874,
      "text": "..." }
  ]
}
```

## 为什么单独存一份 JSON，不写回 `lines.json`

行表是**视觉侧**的产物（切割 / 去重 / 书写顺序），OCR 结果是**文字侧**的产物。
两者分开存，**任何一边重跑都不用重跑另一边**——改了 OCR 模型不用重新抽板书行，
调了抽行参数也不用重新 OCR。下游按 `id` join 即可。

## 怎么跑

```bash
python steps/03_ocr/ocr_lines.py <工作目录>            # 全部
python steps/03_ocr/ocr_lines.py <工作目录> --limit 5  # 先试 5 张
python steps/03_ocr/ocr_paddle.py 板书.jpg --task formula   # 单图自测
```

实测：`5.mp4` 110 行 / 3807 字 / 500 秒。模型加载约 20 秒（第一张图 20.3s），之后约 1s/张。

## ⚠️ 必须在第 4 步（精筛）之前跑

`refine_lines.py` 的**包含关系去重**要用 **OCR 文本算相似度**（`text_sim`）。
没有 `ocr.json`，那一步的判据就缺一半。

## 关键设计：为什么是「transformers 原生实现」

| 决定 | 理由 |
|---|---|
| **必须用 transformers 5.x 的内置实现，绝对不要加 `trust_remote_code=True`** | 模型仓库自带的那份 remote code 是 PaddleOCR-VL-1.5 时代的遗留版本，和 5.x 接口对不上。加载出来参数量 0.959B、**能跑但输出全是乱码**（读出藏文、无限重复「我读完了《中国》…」）。用原生实现是 0.906B，识别逐字正确 |
| **不需要安装 PaddlePaddle** | 模型本体就是纯 PyTorch。而且 PaddlePaddle 官方轮子最高只到 cp313，主环境是 Python 3.14 根本装不上 |
| 只支持**元素级识别** | 官方 transformers 路径不支持整页文档解析。对本项目恰好合适——我们是先裁出板书区域再逐区域识别，本来就是元素级的 |
| `task` 可选 `ocr / formula / table / chart / spotting / seal` | 公式用 `formula`，普通文字用 `ocr` |

## 常见坑

- **可复现的 OCR 错字**：`4.mp4` 和 `5.mp4` 都把板书上的同一个字读错——不是随机抖动，
  是稳定复现的，值得在报告里当案例。
- 显存 8GB 要**串行**：跑完 `unload()`。
- **HF 缓存位置**：`ocr_paddle.py` 会在 `HF_HUB_CACHE` / `HF_HOME/hub` /
  `~/.cache/huggingface/hub` 多个位置找模型，并且**会校验权重文件真的在**
  （HF 下载是先落 `config.json` 的，中断会留下「有 config 没权重」的快照，
  只看 `config.json` 会挑中那个坏快照）。详见 `../../清理记录.md` 里 `.hf_cache` 那条。

## 相关

- `../../experience.md` §7.2
- 下一步：`../04_refine/`
