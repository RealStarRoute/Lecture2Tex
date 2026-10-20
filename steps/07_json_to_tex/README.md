# ⑦ JSON to TeX —— fuse.json → 带可点击时间戳的成品 TeX

> 路线图第 6 项（时间戳笔记）+ 第 7 项（调用 LLM 生成 tex）。
> **状态：已接入默认链路（2026-10-20）。**

## 运行目标

把 ⑤ 的 **fuse.json** 变成一份人能读、能编译的 **notes.tex**：

1. **逐节调用 API**（默认本地 llama-server，也支持任意 OpenAI 兼容云端），
   把「板书 + 讲解」写成定义/定理/例等可读结构；
2. **时间戳由代码注入，不交给模型**：每节开头有时间条，节末有「时间锚点」，
   图注也带时间；
3. 时间标签是**可点击的**：点一下在原处展开精确秒数、来源 id、时间质量；
   再点一下收起。

这一步**只产出 .tex**。编译成 PDF 是 ⑧ 的事。

## 输入 / 输出

| | |
|---|---|
| 输入 | `<V>/fuse.json` —— ⑤ 的互证成品（文本已纠正、已分节、图已按 ASR 时间插入） |
| 输入 | `steps/07_json_to_tex/prompts/notes.zh.txt` —— prompt 模板 |
| 输入 | 本地 `http://127.0.0.1:8080/v1`（默认 `qwen3-8b`）或 `TIER2_API` 云端 |
| 输出 | `<V>/notes.tex` —— **成品 TeX**（带可点击时间戳） |
| 输出 | `<V>/tier1.json` —— 调试/评测快照（不是 ⑧ 的必需输入） |
| 输出 | `<V>/llm_raw/` —— 每节 prompt 与模型裸输出（调 prompt 第一现场） |

## 时间戳怎么做成「点一下弹出来」

TeX 里用两条宏（`build_tex_boards.py` 的 `TS_MACROS`）：

```tex
\\usepackage{ocgx2}
\\newcommand{\\tstamp}[2]{...
  % 蓝色小标签显示 #1；点一下展开隐藏层 #2
}
```

- 可见部分：`12:34--15:20` 这样的蓝色时间标签；
- 点开：`00:12:34--00:15:20 · 本节 18 个互证块 · 2 张图`，
  或单条证据的 `00:12:34--00:12:41 · speech · unit · asr:u0042 · 原话片段`；
- 用 **OCG（可选内容组）** 实现，不依赖 JavaScript；Acrobat、PDF-XChange、
  多数浏览器 PDF 阅读器都支持 `SetOCGState`。不支持时标签仍可见，只是点不开。

> 为什么不把时间戳塞进 prompt 让模型写：模型会漏、会编、会改格式。
> 秒数、来源、质量全部由代码从 fuse.json 读取，模型只负责写正文。

## 怎么跑

先起本地模型（显存 8GB；跑 ①/③ 前记得停）：

```bash
cd ~/llm && ./bin13/llama-b11382/llama-server -m models/Qwen3-8B-Q4_K_M.gguf \\
    --host 127.0.0.1 --port 8080 -ngl 99 -c 8192 -ctk q8_0 -ctv q8_0 -t 8 \\
    --jinja -a qwen3-8b > logs/server.log 2>&1 &
curl -s http://127.0.0.1:8080/health
```

```bash
source ~/ChallengeCup/env.sh
cd ~/ChallengeCup/Lecture2Tex

# 默认：本地 API（需要 8080 健康）
$PY steps/07_json_to_tex/json_to_tex.py data/1

# 云端 OpenAI 兼容端点
TIER2_API=https://... TIER2_API_KEY=... TIER2_MODEL=GLM-4.6 \\
  $PY steps/07_json_to_tex/json_to_tex.py data/1 --api "$TIER2_API" --model "$TIER2_MODEL"

# 不调 API：确定性出稿（同样带可点击时间戳，适合离线验收/对照）
# 会对每个公式块试编译（约 30–60 s）；过不了的块降级成转义源码，
# 保证 ⑧ 一定能出 PDF。
$PY steps/07_json_to_tex/json_to_tex.py data/1 --no-llm

# 调 prompt：只看第一节
$PY steps/07_json_to_tex/json_to_tex.py data/1 --show-prompt
```

然后编译：

```bash
$PY steps/08_text_to_pdf/text_to_pdf.py data/1
```

## API 失败/空输出怎么办

- 单节 API 异常或返回空：该节自动换成**确定性兜底**（把 fuse.json 的块原样排出），
  不静默缺节；日志里会标出来。
- 本地 8080 没起：每节都会走兜底，TeX 仍然完整，只是没有润色。
- 公式漏写：默认从板书补录（`--no-repair-formulas` 可关）。

## 与前后的关系

- **上游**：⑤ 已把 OCR/ASR 纠错、分节、图块时间都做好；本步不回读
  `boards.json` / `board_ocr/` / `asr.json` / `pictures.json`。
- **下游**：⑧ 只做本地编译，**不改内容、不改格式**。所以本步是最后一次
  动内容的地方，排版问题也应在这里修。
- 旧的「档1 素材稿 / 档2 LLM」已合并：原 `build_tex_boards.py` 保留为
  确定性构建（`--no-llm`），原 `polish_tex.py` 的 LLM 逻辑就在
  `json_to_tex.py` 里。

## 相关

- prompt 说明：`prompts/README.md`
- 确定性构建：`build_tex_boards.py`（`build_document_fuse` / `TS_MACROS`）
- 评测：`../../eval/repeat_tier2.py`
