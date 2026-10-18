# 07_tier1_tex —— 档 1：素材稿

## 路线图位置

> 对应 `方案-挑战杯版.md` §5 第 6 项（时间戳笔记）和第 7 项（调用 llm 生成 tex、校验与编译）。**状态**：🟡 档1 已跑通。档1（`notes.tex`）**每条板书行都带 `t=NNNs` 时间戳**，按 30 秒时间桶算，证据溯源覆盖约 **90%**。

## 运行目标

**把两条链路的结果（板书写了什么 / 老师讲了什么）按可复现的规则拼成一份能编译的
TeX，并顺带算出硬切点缓存。**

> **2026-10-17 互证接线（当前默认）**：`build_tex_boards.py` 优先吃 ⑤ 的
> `fuse.json`。互证已经把 OCR/ASR 纠正、行级时间戳和分节做完；档1 再回读
> `boards.json` / `board_ocr/` / `asr.json` 会把这些修正丢掉。
> `--source auto`（默认）= 有 `fuse.json` 就只读它；`--source fuse` 强制要求；
> `--source upstream` 才走旧板级路径。
>
> **2026-10-17 板级换代**：01 换成整板捕获后，本步有两个入口——
> - `build_tex_boards.py`（**链路默认**）：互证版吃 `fuse.json`；旧版吃
>   `boards.json` + `board_ocr/` + `asr.json`（键 `t_done`）。
> - `build_tex.py`（行级旧契约）：吃 `lines.json` + `ocr.json`，配对键 t_first。
>   保留给历史数据（data/4、data/5 的行级产物）。
> 两者共用 `ocrmix_to_tex`（中英混排转换）、`detect_cuts`（硬切检测 + cuts.json
> 缓存约定）和 `check_tex`（结构校验）。

具体是两件事：

1. **验证骨架链路**：`片段切分 + 几何排序 + 时间配对` 这条骨架对不对；
2. **产出档 2 的输入**：`notes.tex` 给人核对；旧上游路径才额外产出
   `cuts.json`，fuse 路径不需要切点。

**档 1 是、也不是什么：**

| 是 | 不是 |
|---|---|
| 按可复现规则拼成的、能编译的 TeX | ❌ 能通读的笔记 |
| 零 LLM 依赖，每次跑结果完全一样 | ❌ 判断「这是定义还是定理」「该用 `\section` 还是 `\subsection`」——**那只能靠 LLM 或人（档 2 / 档 3）** |

板书是碎片（`映射：`／`range`／`(2) x 的像 y`），ASR 是口语稿（"对不对""是吧"）。
**档 1 的价值在于把骨架验证对，顺便产出档 2 的输入**，而不是直接交付。

## 输入 / 输出

| | |
|---|---|
| 输入（默认） | `fuse.json` —— ⑤ 的互证成品（纠正后的文本 + 代码装配的时间戳 + 分节） |
| 输入（回退） | `boards.json` + `board_ocr/` + `asr.json`（`--source upstream`） |
| 输出 | `notes.tex` —— 素材稿 |
| 输出（旧路径） | `cuts.json` —— 硬切点缓存；`fuse` 路径不需要切点 |

## 关键设计

### ① 核心难点：OCR 输出是「中文和 LaTeX 混在一条里」

实测 OCR 原文长这样：

```
x_{1}为非空集合，存在法则f，对x中每个元素x，按法则
(1) 映射三要素: \(D_{f}=X\), \(R_{f} \subset Y\), f.
```

直接塞进 TeX 会炸 —— `x_{1}` 之后紧跟中文，TeX 会以为下标后面还是数学模式。
所以 `ocrmix_to_tex()` 干这件事：

1. `\(...\)` → `$...$`；
2. 其余部分里，把「含 `\ { } _ ^ = < >` 的连续片段」或「1~3 个拉丁字母」当数学；
3. 剩下的当文本，转义 TeX 特殊字符。

### ② 为什么按「屏幕片段」分，而不是按 `t_first` 的秒数分

板书行的 `t_first` 是它**被看见**的时刻（= 剪切点），**不是老师讲它的时刻**。
实测 `line_0018` 的 `t_first=316s`，但讲它的那段 ASR 在 267~300s —— **黑板是先写好、后切镜头的**。

所以 `detect_cuts()` 逐帧差找硬切，用切点划分「屏幕片段」，再让板书行按 `t_first` 归入片段。

### ③ `t_first = null` 的行不能硬配讲解

`t_first` 可能是 `None`（该行内容在采样帧里一次都没匹配上）。
**绝不能当成 0.0** —— 那样这些行会落进第 1 片段、配上片头的讲解，排序键也从「最后」跳到
「最前」，而且完全静默。

正确做法：单列「时刻未知」一节，排在最后，**不配任何 ASR**
（`t0 == t1 == duration`，于是配对窗口恒为空）。**我们确实不知道它们是什么时候写的，
就不该假装知道。**

### ④ 排序：几何 + 编号合并

- 片段内按 `几何(y, x)` 从上到下、从左到右；
- **带编号的项（如 `(1)` `(2)`）优先按编号排**，且**跨片段合并**：
  实测 `(2) x 的像 y` 在片段 5、`(1) 映射三要素` 在片段 7，分属不同片段，
  片段内排序救不了它们 —— 整体看是 (2) 在 (1) 前，错的。
- 试过「把两个片段按编号对调位置」，但那会让文档**时间倒流**（片段 7 排到片段 5 前面），
  读起来很别扭。改成**合并**：时间上相邻、且都带编号的片段并成一节，节内按编号排。

## ⚠️ 切点缓存：算一次存下来，之后用 `--cuts` 复用

`detect_cuts()` 要**逐帧扫全片**（`5.mp4` 是 62195 帧，约 15 分钟），
而档 1 和档 2 都需要切点。所以：

```bash
# 第一遍：不带 --cuts，它会扫全片并把结果写进 <工作目录>/cuts.json
python steps/07_tier1_tex/build_tex.py <工作目录> --out <工作目录>/notes.tex

# 之后所有命令都复用（秒级）
CUTS=$(python -c "import json;print(','.join(map(str,json.load(open('<工作目录>/cuts.json')))))")
python steps/07_tier1_tex/build_tex.py <工作目录> --out <工作目录>/notes.tex --cuts "$CUTS"
```

> **不要再从日志里正则抠切点。** 这里原来这么写过，而且只看「硬切检测」之后的
> **400 个字符** —— `5.mp4` 32 处约 200 字符侥幸够用，`6.mp4` 有 **100 处**、
> 那一行 **18532 字符**，于是只抠出 55 个，断言直接崩。
> **切点由本文件落盘，外部只读文件。**

## 怎么跑

```bash
# 互证版（默认）：只读 <工作目录>/fuse.json，不再碰上游
python steps/07_tier1_tex/build_tex_boards.py <工作目录> --compile
python steps/07_tier1_tex/build_tex_boards.py <工作目录> --fuse /path/to/fuse.json
python steps/07_tier1_tex/build_tex_boards.py <工作目录> --source fuse          # 缺 fuse 直接报错

# 旧板级路径（只有没有 fuse 时才需要）
python steps/07_tier1_tex/build_tex_boards.py <工作目录> --source upstream
python steps/07_tier1_tex/build_tex_boards.py <工作目录> --segmentation boards  # 强制按板分段
python steps/07_tier1_tex/build_tex_boards.py <工作目录> --asr-mode comment     # 讲解以注释形式附上

# 行级旧版（历史数据）
python steps/07_tier1_tex/build_tex.py <工作目录> --out <工作目录>/notes.tex --cuts "$CUTS"
python steps/07_tier1_tex/build_tex.py <工作目录> --asr-mode comment   # 讲解以注释形式附上
python steps/07_tier1_tex/build_tex.py <工作目录> --asr-mode none      # 只要板书
```

### 板级版实测踩过的三个坑（data/1，2026-10-17）

1. **固定机位视频没有真硬切**。逐帧差中位 0.09、p99 才 1.26、最大 3.58——
   σ=6 的默认阈值把 585 处手腕/光照噪声全当切点（平均 5s 一段，片段概念
   退化）。`--segmentation auto` 的退化检测（中位段长 < 30s）会自动落回
   **按板 t_done 网格分段**：每段 = 一簇板写完 → 下一簇写完，段的 ASR 窗口
   恰好是「讲这块板」的讲解。
2. **board_ocr 的区域 latex 不能过 `ocrmix_to_tex`**。那是行级裸混排的转换器；
   板级输出自带 `\[...\]`，再包一层 `$…$` 直接 Bad math environment
   delimiter。见 `row_tex()`。
3. **模型伪影修不胜修，靠逐区域编译验证兜底**。实测的伪影：array 单元格里的
   `$$…$$`、`\text{}` 里乱配对的 `$`、裸数学命令段、U+FFFD、unicode 数学符
   （`+∞`）。`row_tex()` 三级退化：原文 → 清洗版（`sanitize_region_latex`，
   逐条 tectonic 试编译 ~1.5s/条）→ 转义 quote 块。**转义不能用 `\fbox`**：
   超长原码（实测 776 字符）是不可断行的整体，盒子宽度直接算爆
   （Dimension too large）。

编译（本文件不自带编译）：

```bash
mkdir -p <工作目录>/build && ~/bin/tectonic -X compile <工作目录>/notes.tex --outdir <工作目录>/build
```

> ⚠️ tectonic **不会自己建输出目录**，少了 `mkdir` 会报
> `error: output directory ... does not exist` 而静默不出 PDF。

## 看切点是否合理

切点过密会把一节内容切碎。参考：`4.mp4` 10 处、`5.mp4` 32 处、`6.mp4` 100 处
（`6.mp4` 三个视频里最碎，讲解段落也被切得很短）。

## 相关

- 后端设计（发什么给 LLM / 接地验证）：`../../结构化输入与笔记生成.md`
- 下一步：`../08_tier2_llm/`
