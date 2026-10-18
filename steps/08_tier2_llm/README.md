# 08_tier2_llm —— 档 2：本地 LLM 生成真笔记

## 路线图位置

> 对应 `方案-挑战杯版.md` §5 第 7 项、第 8 项（建立自检评测算法）和第 6 项。**状态**：🟡 已跑通但缺校验。⚠️ **已知重伤**：档2 的**公式保留率仅 40.3%（31/77）**，17 段中只有 7 段无公式丢失；且**档2 的时间戳引用为 0**——LLM 把档1 已有的时间戳全删了。指标说明见 `eval/README.md`。

## 运行目标

**逐片段把「板书 + 讲解」交给本地 LLM，让它写出一节真正的 LaTeX 笔记。**

档 2 干的事只有一件：补上档 1 补不了的那一环 —— **层级判断**。
档 1 的素材稿里，这两样东西都不含「这句话在笔记里该是哪一级标题」的信息：

- 板书是碎片（`映射：` / `range` / `(2) x 的像 y`），不成句；
- 讲解是口语稿（"对不对""是吧"），不能直接读。

所以 LLM 负责：**定义/定理环境、公式整理、口语删减、层级判断**。

## 输入 / 输出

| | |
|---|---|
| 输入 | **`tier1.json`（链路默认）**：档1 的结构化素材稿，走 `load_segments_tier1`；档2 不再回读 `boards/board_ocr/asr`，也不直接读 `fuse.json` |
| 输入 | 旧板级 `--boards`：`boards.json` + `board_ocr/` + `asr.json`（仅历史数据/对照） |
| 输入 | 行级旧契约：`ocr.json` + `asr.json` + `lines.json`（历史数据用） |
| 输入 | `steps/08_tier2_llm/prompts/notes.zh.txt` —— prompt 模板 |
| 输入 | 本地 `llama-server` 服务（OpenAI 兼容接口） |
| 输出 | `<工作目录>/notes_polished.tex` —— 成品笔记 ⭐（`run.sh` 第⑤步的名字；直跑 `--out` 自定） |
| 输出 | `<工作目录>/llm_raw/` —— **每个片段的 prompt 与裸输出**（调 prompt 时看这里最有用） |
| 输出 | `<工作目录>/build2/notes_polished.pdf`（`--compile` 时） |

## 怎么跑

先起模型（显存 8GB 全上 GPU）：

```bash
cd ~/llm
nohup ./bin13/llama-b11382/llama-server \
  -m models/Qwen3-8B-Q4_K_M.gguf --host 127.0.0.1 --port 8080 \
  -ngl 99 -c 8192 -ctk q8_0 -ctv q8_0 -t 8 --jinja -a qwen3-8b \
  > logs/server.log 2>&1 &
curl -s http://127.0.0.1:8080/health     # {"status":"ok"}
```

实测：显存 5292/8151 MiB，生成 ~58 t/s（纯 CPU 只有 6.9 t/s）。

然后（`run.sh` 里 `START_LLM=1` 可以自动拉起模型）：

```bash
# 正常链路：只读档1 的 tier1.json
python steps/08_tier2_llm/polish_tex.py <工作目录> --tier1 <工作目录>/tier1.json \
    --out <工作目录>/notes_polished.tex --compile

# 旧板级路径（不接档1，仅对照）
python steps/08_tier2_llm/polish_tex.py <工作目录> --out <工作目录>/notes2.tex \
    --boards --compile
```

实测：18 个片段约 90 秒，产出 6063 字，编译 0 错误。

调 prompt 时的两个利器：

```bash
python steps/08_tier2_llm/polish_tex.py <工作目录> --show-prompt   # 只渲染第一段的 prompt
python steps/08_tier2_llm/polish_tex.py <工作目录> --dry-run       # 打印 prompt，不调模型
```

档2 默认会在每段生成后做一次**公式补录**：如果模型漏写了板书里的某条公式，
会用 `tier1.json` 的原文补回，避免最终笔记静默丢公式。要保留模型原样输出可用
`--no-repair-formulas`。

## prompt 全在外部文件里

`prompts/notes.zh.txt` 用 `===SYSTEM===` / `===USER===` 两个标记分段，
**改 prompt 不用碰代码**。做 A/B 实验就复制一份改：

```bash
cp steps/08_tier2_llm/prompts/notes.zh.txt steps/08_tier2_llm/prompts/exp-a.txt
# 改 exp-a.txt，然后
python steps/08_tier2_llm/polish_tex.py <工作目录> --prompt-file steps/08_tier2_llm/prompts/exp-a.txt ...
```

## 跑完会报两个数，⚠️ 先看懂再下结论

| 指标 | 是什么 |
|---|---|
| **结构校验** | `check_tex()` 查 `$` 成对 / `{}` 配平 / 环境配对。不过就说明有硬错误 |
| **公式 a/b** | 模型输出里命中了该片段板书中的几个公式 |
| **中文 2-gram** | 与板书的 2-gram 重合率 |

> ⚠️ **这两个数只拿模型输出跟「板书」比，不跟讲解 ASR 比**（数据源是 `seg["lines"]`）。
> 而 prompt 是让模型按「板书 + 讲解」写的 —— 所以它们是**下界，不是质量分**，
> **低分不等于模型在编**。要判"编没编"，必须回去看该时段的 ASR。

实测 `data/6` 就是这个陷阱：53 个片段里 5 个 `中文2-gram 0%`、公式总命中只有 38%，
看着很差；但抽查最差的那段会发现**输出是忠实的** —— 低分的原因是
**板书那边本身没内容可对**（8 行板书里只有 `It no`、`(宋词)` 这种碎片）。

**真正该警惕的是相反的情况**：分数很高但内容与讲解无关（模型在抄板书原文而不理解）。
所以这两个数只适合**看趋势、做 A/B**，不要当验收指标。

## 为什么不能去掉档 1 直接上 LLM

档 2 从 `build_tex.py` 导入 `assign_segments` / `detect_cuts` / `check_tex` /
`ocrmix_to_tex`（见文件顶部的跨目录 import），再在它们之上定义自己的
`load_segments()`（`polish_tex.py:310`）。**片段怎么切、板书和讲解怎么配**这套
确定性逻辑留在档 1，档 2 只负责"写"，职责不混。

## ⚠️ 改 prompt 之后怎么判断「真的有效」

**先跑 `../../eval/repeat_tier2.py`** —— 它会量出「**同一个 prompt 跑 N 次的抖动幅度**」
（噪声地板），**只有超过这个幅度的改动才算真实效果**。见 `../../experience.md` §20。

## 常见坑

- **用完记得停模型**，不然抽帧/OCR 会显存不够：
  ```bash
  pkill -x llama-server     # ⚠️ 用 -x，不要用 -f（-f 会匹配到你自己 shell 并自杀）
  ```
- 只用标准库 `urllib` 调 `/v1/chat/completions`，**不依赖任何 SDK**。
- `llm_raw/` 是调试 prompt 的第一现场，别删。

## 相关

- prompt 说明：`prompts/README.md`
- 评测：`../../eval/repeat_tier2.py`、`../../experience.md` §20
