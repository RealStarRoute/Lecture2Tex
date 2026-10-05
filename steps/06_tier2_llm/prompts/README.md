# prompt 放在这里 —— 改 prompt 不用碰代码

档 2（`steps/06_tier2_llm/polish_tex.py`）的 system prompt 和 user prompt 模板**全部**在这个目录里。
以前它们硬编码在 Python 源码里，现在抽出来了，你可以直接改。

| 文件 | 用途 |
|---|---|
| `notes.zh.txt` | 默认 prompt（中文笔记）。`polish_tex.py --prompt-file` 可以指向别的文件 |

---

## 1. 文件格式

一个纯文本文件，两个标记行，**各出现恰好一次，顺序固定**：

```
===SYSTEM===
<system prompt 原文>

===USER===
<user prompt 模板，可以含 {{占位符}}>
```

`===SYSTEM===` 之后、`===USER===` 之前是 system prompt；
`===USER===` 之后到文件结尾就是 user prompt 模板。

**文件里写什么就是什么**——除了 `===USER===` 那个标记行本身的换行，两头不做任何
裁剪。所以末尾留一个空行，prompt 末尾就有一个空行。

---

## 2. ⭐ 占位符是**双花括号**，单个花括号就是字面量

这是最要紧的一条，也是和别处相反的：

| 你写 | 结果 |
|---|---|
| `{{board}}` | **被替换**成板书内容 |
| `{{asr}}` | 被替换成讲解内容 |
| `{{n_lines}}` | 被替换成板书行数 |
| `{{n_asr}}` | 被替换成讲解句数 |
| `\section{映射的三要素}` | **原样保留**，不用转义 |
| `$D_{f} = X$` | 原样保留，不用转义 |
| `\begin{definition}[名称]` | 原样保留，不用转义 |

**为什么反过来设计**：这份 prompt 里全是 LaTeX。用 Python 的 `str.format()` 那套
语法（单花括号是占位符）意味着**每一个 LaTeX 花括号都得写成 `{{` `}}`**——原来
2600 字的 prompt 里有 21 处，而且漏一个就直接
`KeyError: '本节标题'`。改一次 prompt 要数一遍花括号。

现在你直接写 `\section{标题}`，只有真要插内容的地方才写 `{{board}}`。
**一个转义都不需要。**

> ⚠️ 反过来要注意：如果你想在输出里得到 `{{`，那是做不到的——`{{` 一定是占位符
> 的开始。不过 LaTeX 里没有这种写法（要写花括号用 `\{` `\}`），所以不构成问题。

---

## 3. 可用的占位符

| 占位符 | 内容 |
|---|---|
| `{{n_lines}}` | 这个片段的板书**行数** |
| `{{board}}` | 板书内容，每行形如 `1. 定义域 $D_{f} = X$`（**已经过 `ocrmix_to_tex()` 转换**，可以直接放进 TeX） |
| `{{n_asr}}` | 这个片段配到的讲解**句数** |
| `{{asr}}` | 讲解原文，每句形如 `[363s] 那下面是说啊,映射的三要素……`。若这段没有语音，值是 `（这段时间没有语音）` |

写了别的占位符（比如 `{{foo}}`）会**直接报错退出**，不会静默忽略——
这样拼错名字能立刻发现。

> ⚠️ 板书是用 `ocrmix_to_tex()` 转过的版本，不是原始 OCR。
> 直接给模型原始 OCR（`x_{1}为非空集合`）模型会**原样抄进 TeX**，
> 实测直接导致 `! Missing $ inserted.` 编译失败。别改成原始文本。

---

## 4. 怎么调 prompt

**不用跑模型、不用等整片**，先看渲染结果：

```bash
# 只看第一个片段的 prompt（秒出，不调模型）
python steps/06_tier2_llm/polish_tex.py data/5 --cuts "$(cat data/5/cuts.json | tr -d '[] ')" --show-prompt

# 看全部片段（每个片段只在本地渲染，不调模型）
python steps/06_tier2_llm/polish_tex.py data/5 --cuts "..." --dry-run
```

`--dry-run` 会把每个片段的完整 prompt 写到 `data/N/llm_raw/seg_NN.prompt.txt`。

改完真跑：

```bash
# 先起模型服务（见 experience.md §8）
python steps/06_tier2_llm/polish_tex.py data/5 --cuts "..." --out data/5/notes2.tex --compile
```

每次运行的**原始输出**都留在 `data/N/llm_raw/seg_NN.tex`，出问题可以逐片段对比。

指定别的 prompt 文件（做 A/B 对比时用）：

```bash
cp steps/06_tier2_llm/prompts/notes.zh.txt steps/06_tier2_llm/prompts/exp-a.txt
$EDITOR steps/06_tier2_llm/prompts/exp-a.txt
python steps/06_tier2_llm/polish_tex.py data/5 --prompt-file steps/06_tier2_llm/prompts/exp-a.txt --out /tmp/a.tex
```

---

## 5. 写 prompt 时的几条经验（都是实测踩出来的）

- **在 `data/5` 上跑，别在 `data/4` 上跑。** `data/4` 只有 11 行板书，
  统计噪声大；`data/5` 有 62 行、474 句 ASR，改动的效果看得出来。
- **一次只改一条规则。** 同一份输入同一个 prompt 跑两次，输出**本来就会变**
  （实测某片段中文 2-gram 覆盖率 71% → 0%，公式命中 6/6 → 3/6）。
  一次改多条规则，你分不清是规则起作用还是模型在抖。
- **要下结论就重复 5~10 次取平均**，`--temperature 0` 也一样会变（服务端
  还有采样路径）。单次对比得不出结论。
- **改完一定 `--compile`。** 模型很容易写出漏 `$`、`\begin` 不配对的 TeX。
  `check_tex()` 只查 `$` 成对 / `{}` 配平 / 环境配对，查不出裸 `_` `^`，
  最终以 tectonic 的退出码为准。
- **覆盖率指标只用来看趋势，不要当 KPI。** `coverage()` 拿板书 OCR 的
  2-gram 和公式命令去比，而 prompt 明确要求"不要逐行照抄板书"（B3b）、
  "手绘示意图的 OCR 残渣要跳过"（D0）——**照着 prompt 做的好输出天然低分**。
  它现在会把 `\to`/`\rightarrow`、`\subset`/`\subseteq` 这类等价写法算作命中，
  但假阴假阳仍然存在。
- **片段输出为空会被当成失败**并打印 `❌ 片段 N 返回空内容`，不再静默丢一节。
  看到这个说明服务端出问题了（拒答 / 接口异常），不是 prompt 的错。
