# 03_ocr —— 整板 OCR（板级）

## 路线图位置

> 对应 `方案-挑战杯版.md` §5 第 3 项。**当前主链是板级识别**：① 产出的整板图（`boards.json`
> 登记的 `image`）逐张识别成「每板的区域 LaTeX」，再汇成 `ocr.json`。
> 旧的**行级**链路（`ocr_lines.py` + `lines.json`）只服务历史数据，不在 `run.sh` 里。

## 运行目标

把一张整板图识别成这块板书的结构化内容：文本行 + 行内 `$…$` 公式 + 大型数学对象
（矩阵 / 行列式 / 方程组按**整体**作为一个识别单位）。产出与板表按文件名对齐的 JSON，
供 ④ 擦文字、⑤ 互证、⑥ 排版使用。

**不是给人读的稿子，是给下游当素材用的。**

## 文件分工

| 文件 | 角色 |
|---|---|
| `board_ocr.py` | 入口：逐板识别、区域分组、结果落盘（`board_ocr/<stem>.board_ocr.json`） |
| `board_regions.py` | 区域框：spotting → 按列重叠/同行近距分组 → 巨组按成员间隙递归二分 |
| `collect_board_ocr.py` | 把每板 JSON 汇成单文件 `ocr.json` |
| `ocr_paddle.py` | 本地 PaddleOCR-VL-1.6 封装（transformers 原生实现） |
| `api_base.py` / `ocr_api.py` | OpenAI 兼容 API 后端（鉴权、重试、限流；密钥不上命令行） |
| `arbitrate.py` | 两轮仲裁：首轮 vs 终稿的分歧交给 LLM 裁决 |
| `board_eval.py` / `api_mock.py` | 评测与离线 mock |

## 输入 / 输出

| | |
|---|---|
| 输入 | `<V>/boards.json` + `<V>/boards/*.png`（只认登记的 `image`；`_src` / `_ocr` / `_revealed` / `_ink` 是派生图，`run.sh` 会过滤） |
| 输入（可选） | `<V>/asr.json` —— 讲话上下文，终稿轮使用 |
| 输出 | `<V>/board_ocr/<stem>.board_ocr.json` —— 每板一份 |
| 输出 | `<V>/ocr.json` —— 汇总（④ 的文字擦除、⑤ 互证吃这个） |
| 输出 | `<V>/ocr.pass1.json` —— 两轮模式下的首轮结果 |

## 两种后端、两种模式

| 后端 | 默认模式 | 实测（data/1，10 块板，对 `ocr_gt.json`） |
|---|---|---|
| API（默认；`task=board`、关思考、放大 2×） | `whole` | TER **6.8% → 2.7%**，再带讲话上下文 **1.7%**；每板 68 s → **约 5 s** |
| 本地 PaddleOCR-VL-1.6（`--OCRlocal`） | **`hybrid`** | TER **21.3%**（whole 46.6%）、中文召回 **88.7%**（70.4%）、数学 **81.8%**（60.8%）；耗时 7 → 14 分钟 |

- 本地**整图**会把整块板当成一个公式，输出乱码甚至循环，所以 `local` 默认强制 `hybrid`：
  先找文字行再逐块识别，找不到行才退回切片。
- `OCR_TASK=auto` 可退回旧的 `formula` 提示词。
- API 后端需要 `steps/03_ocr/api_config.json`（gitignored）。**没有它，默认链路会在 ③ 直接失败**；
  本机目前没有这个文件，跑全流程请显式加 `--OCRlocal`。

## 两轮：OCR ⇄ ASR 互相喂上下文

```
③a  OCR 首轮（无语音上下文）
②   Qwen3-ASR（拿 ③a 的板书当上下文）
③b  OCR 终稿（拿 ② 的讲话当辨认参考）
```

只有 **API OCR + qwen ASR** 才分两轮（一轮约 1 分钟）。whisper 与 ① 并行跑完，
③ 直接单轮带上现成的 `asr.json`。③b 结束时 `arbitrate.py` 用 `disputes()` 找出两轮分歧，
交 LLM 裁决后写回终稿。

## 关键设计：本地为什么走 transformers 原生实现

| 决定 | 理由 |
|---|---|
| **必须用 transformers 5.x 内置实现，绝对不要 `trust_remote_code=True`** | 仓库自带 remote code 是 1.5 时代遗留，与 5.x 接口对不上：参数量 0.959B，能跑但**输出全是乱码**（读成藏文、无限复读「我读完了《中国》…」）。原生实现 0.906B，逐字正确 |
| 不需要装 PaddlePaddle | 模型本体是纯 PyTorch；PaddlePaddle 轮子最高到 cp313，主环境是 3.14 |
| 只做元素级识别 | 官方 transformers 路径不支持整页文档解析——本项目本来就是先裁区域再识别 |

> `~/venvs/paddle_det`（paddlepaddle-gpu + paddleocr）**只服务 ④c 的 DBNet 剔正文**，与 ③ 无关。
> 本机结论：DBNet 走 CPU（`--device cpu`），GPU 路径会静默出 0 框，见 `AGENTS.md` §5。

## 怎么跑

```bash
source ~/ChallengeCup/env.sh
cd ~/ChallengeCup/Lecture2Tex

# 单步：本地后端（没有 API Key 时用这个）
$PY steps/03_ocr/board_ocr.py <V>/boards --mode hybrid     --ocr-backend local --task auto --outdir <V>/board_ocr
$PY steps/03_ocr/collect_board_ocr.py <V>     --ocr-dir <V>/board_ocr --out <V>/ocr.json

# 只看区域框，不加载 0.9B 模型
$PY steps/03_ocr/board_ocr.py <V>/boards --dry-run --save-crops --outdir /tmp/board_dry
```

`run.sh` 已封装上面这一套（派生图过滤、两轮调度、仲裁），一般不必直接调。

## 常见坑

- **可复现的错字**：`4.mp4`、`5.mp4` 把板书上同一个字稳定读错——不是随机抖动，适合当报告案例。
- 显存 8 GB 必须串行：本地模型用完要 `unload()`。
- **HF 缓存位置**：`HF_HOME` 指向 `/mnt/d/AI_Cache/huggingface`；非交互 shell 不读 `.bashrc`，
  不 `source env.sh` 会把「模型已就位」误判成缺失。`ocr_paddle.py` 会校验权重文件真的在
  （HF 先落 `config.json`，中断会留下「有 config 没权重」的坏快照）。
- 旧行级代码（`ocr_lines.py`）仍保留，但依赖 `lines.json`，新流程不会生成它。

## 相关

- 细节：`BOARD_OCR.md`（区域算法）、`OCR_优化评测.md`（各项数字与口径）
- 下一步：`../04_pictures/`（提图）→ `../05_refine/`（互证）
