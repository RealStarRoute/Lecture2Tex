r"""build_tex.py —— 07 共用的底层工具：混排转 TeX、切点检测、校验。

> 2026-10-20 步骤重排：原「档 1 素材稿」入口已并入 ⑦ `json_to_tex.py`；
> 本文件的 CLI 仍保留，用于旧数据/对照，但默认链路不再单独调它。
> 下面的说明是这段历史设计，数值与坑仍然有效。

═══════════════════════════════════════════════════════════════════════
档 1 是什么，不是什么（历史说明）
═══════════════════════════════════════════════════════════════════════
**是**：把两条链路的结果按**可复现的规则**拼成一份能编译的 TeX——
板书行按「屏幕片段 → 几何(y,x)」排好序当骨架，每段的 ASR 原文当讲解。
零 LLM 依赖，每次跑结果完全一样。

**不是**：能通读的笔记。板书是碎片（`映射：`／`range`／`(2) x 的像 y`），
ASR 是口语稿（"对不对""是吧"）。**判断"这是定义还是定理""该用 \section 还是
\subsection"只能靠 LLM 或人（档 2 / 档 3）。**

所以档 1 的价值是：**验证「片段切分 + 几何排序 + 时间配对」这条骨架链路对不对**，
顺便产出档 2 的输入。

═══════════════════════════════════════════════════════════════════════
最大的技术难点：OCR 输出是「中文和 LaTeX 混在一条里」
═══════════════════════════════════════════════════════════════════════
实测 OCR 原文长这样：

    x_{1}为非空集合，存在法则f，对x中每个元素x，按法则
    (1) 映射三要素: \\(D_{f}=X\\), \\(R_{f} \\subset Y\\), f.

直接塞进 TeX 会炸——`x_{1}` 之后紧跟中文，TeX 会以为下标后面还是数学模式。
所以必须把**数学片段挑出来加 `$...$`，把其余部分转义成文本**。
`ocrmix_to_tex()` 就是干这个的，规则：
  1. `\\(...\\)` → `$...$`
  2. 其余部分里，把「含 \\ { } _ ^ = < > 的连续片段」或「1~3 个拉丁字母」当数学
  3. 剩下的当文本，转义 TeX 特殊字符

用法：
    python steps/06_json_to_tex/build_tex.py data/4 --out data/4/notes.tex
    python steps/06_json_to_tex/build_tex.py data/4 --out data/4/notes.tex --asr-mode comment
    python steps/06_json_to_tex/build_tex.py data/4 --out data/4/notes.tex --cuts 2,8,40,213,308,313,322
"""
from __future__ import annotations

import argparse
import json
import re
import subprocess
import time
from pathlib import Path

def provenance_line(explicit: str | None = None, engine: str | None = None) -> str:
    r"""生成页脚那一行：这份讲义是谁、什么时候、从哪次提交生成的。

    为什么值得印在 PDF 上
    ---------------------
    这份 PDF 会脱离仓库流传（发给同学、交比赛材料）。出问题时最常见的问题是
    「这是哪一版代码、什么参数跑的」——不印上去就只能靠猜。印一行极小的灰字，
    读者不被打扰，但可追溯。

    ⚠️ 这一行**刻意用纯 ASCII**，理由不是懒惰：
      实测本项目产出的 PDF **中文全都不可搜索**（见下方 DEFECT 说明），因为
      ctex 默认的 Fandol 中文字体是以 `/Identity-H` 嵌入的 Type0 字体，
      **字体字典里没有 `/ToUnicode` 键**（pypdf 实测：FandolSong 的键只有
      /BaseFont /DescendantFonts /Encoding /Subtype /Type，没有 /ToUnicode）。
      后果：读者能看到中文，但**搜索、复制、无障碍朗读全都拿不到文字**。
      试过两种修法都不行（bundle 里换 HaranoAji 同样无 ToUnicode；
      `\XeTeXgenerateactualtext=1` 也无效）。
      所以出处行用 ASCII —— 至少这一行的信息还能被 grep 到。
      彻底修复需要换 LuaLaTeX 或后处理注入 ToUnicode CMap，见 docs 待办。
    """
    if explicit:
        return explicit
    bits: list[str] = []
    try:
        r = subprocess.run(["git", "-C", str(Path(__file__).resolve().parents[2]),
                            "rev-parse", "--short", "HEAD"],
                           capture_output=True, text=True, timeout=10)
        c = r.stdout.strip()
        if c:
            bits.append("commit " + c)
    except Exception:
        pass                       # 没有 git 命令行也照样出稿，只是少一段
    # engine：谁写的正文（ASCII）。原来写死 "offline build (local LLM, no cloud)"，
    # 走云端模型出的稿也印着这句，页脚反而成了错误出处。
    bits.append(engine or "offline build (no LLM)")
    bits.append(time.strftime("%Y-%m-%d %H:%M"))
    return " | ".join(bits)

# ═══════════════════════════════════════════════════════════════════════════
# ① 硬切检测 —— 用切点划分「屏幕片段」
# ═══════════════════════════════════════════════════════════════════════════
def detect_cuts(video: Path, sigma: float = 6.0, min_gap: float = 3.0,
                step: int = 1, verbose: bool = True) -> list[float]:
    """逐帧差找硬切。

    为什么需要它：板书行的 `t_first` 是它**被看见**的时刻（= 剪切点），
    不是老师**讲它**的时刻。实测 line_0018 的 t_first=316s，但讲它的那段
    ASR 在 267~300s——黑板是先写好、后切镜头的。
    所以「哪几行属于同一块板书」必须按**屏幕片段**分，不能按 t_first 的秒数分。
    """
    # 只在真正扫视频时导入 OpenCV；档1 的 fuse.json 路径不需要 cv2。
    import cv2
    import numpy as np

    cap = cv2.VideoCapture(str(video))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    # ⚠️ 必须逐帧 `read()` 并**用真实帧号算时间**。
    # 我第一版写成 `for i in range(0, n, step): cap.read()` —— 每次只读一帧，
    # 实际比较的是相邻帧，但时间戳按 i/fps 算（i 每次 +2），
    # 于是**时间被拉长 2 倍**，而且只扫了前一半视频。
    # 那次报出来的"7 处切点 2/8/40/213/308/313/322s"其实在
    # 1/4/20/106/154/156/161s，是错的。
    prev_g = None
    ts, ds = [], []
    for i in range(n):
        ok, fr = cap.read()
        if not ok:
            break
        if i % step:                  # 只处理每 step 帧；step=1 即逐帧
            continue
        g = cv2.resize(cv2.cvtColor(fr, cv2.COLOR_BGR2GRAY),
                       (160, 90)).astype(np.float32)
        if prev_g is not None:
            ts.append(i / fps)        # 真实帧号 -> 时间
            ds.append(float(np.abs(g - prev_g).mean()))
        prev_g = g
    cap.release()
    if not ds:
        return []
    d = np.asarray(ds)
    med = float(np.median(d))
    mad = float(np.median(np.abs(d - med))) * 1.4826
    thr = med + sigma * (mad if mad > 1e-6 else 1.0)
    out: list[float] = []
    for t, v in zip(ts, d):
        if v > thr and (not out or t - out[-1] > min_gap):
            out.append(t)
    if verbose:
        print(f"  硬切检测：中位 {med:.2f} MAD {mad:.2f} 阈值 {thr:.2f} "
              f"-> {len(out)} 处")
        print(f"    " + ", ".join("%.0fs" % c for c in out))
    return out


# ═══════════════════════════════════════════════════════════════════════════
# ② 中文/LaTeX 混排 -> 合法 TeX
# ═══════════════════════════════════════════════════════════════════════════
_TEX_SPECIAL = {
    "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$",
    "#": r"\#", "_": r"\_", "{": r"\{", "}": r"\}",
    "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
}
_STRONG = set("\\{}_^=<>")
# 数学候选：ASCII 字母数字 + 常见数学符号 + 空格（空格后面会被裁掉）
_MATHISH = re.compile(r"[A-Za-z0-9\\{}_^=+\-*/<>|().,:;\[\] ]+")
# 非数学片段（中文、全角标点等）
# ⚠️ `$` 必须在「允许集」里 —— 也就是**不能**被 _NONMATH 匹配到。
#    不排除的话，`中文$$x$$中文` 会被整段当成文本转义成 `中文\$\$x\$\$中文`，
#    数学定界符直接毁掉（实测 data/6 有 `$$\frac{1}{2}x^{2}+y^{2}=1$$` 这样的行）。
#    `$` 由 ocrmix_to_tex 里 s[i] == "$" 那个分支专门处理。
_NONMATH = re.compile(r"[^A-Za-z0-9\\{}_^=+\-*/<>|().,:;\[\] $]+")


def _esc_text(t: str) -> str:
    return "".join(_TEX_SPECIAL.get(ch, ch) for ch in t)


def _looks_math(body: str) -> bool:
    """判断一段 ASCII 片段该不该当数学式。body 必须是已去掉前后标点空白的内核。"""
    if not body:
        return False
    if any(c in _STRONG for c in body):
        return True
    # 1~3 个纯拉丁字母（f / x / y 这类变量）也当数学
    return bool(re.fullmatch(r"[A-Za-z]{1,3}", body))


def _split_punct(run: str):
    """把一段 ASCII 片段切成 head(前导空白标点) / body(内核) / tail(尾部空白标点)。"""
    i0 = 0
    while i0 < len(run) and run[i0] in " ,.;:":
        i0 += 1
    i1 = len(run)
    while i1 > i0 and run[i1 - 1] in " ,.;:":
        i1 -= 1
    return run[:i0], run[i0:i1], run[i1:]


def _balance_braces(body: str) -> str:
    r"""把数学段里**配不平**的 `{` `}` 转义掉，保证整篇文档括号平衡。

    OCR 会吐出不闭合的括号：实测 `data/6` 有一条板书原文是 `exists {0`，
    直接塞进 `$...$` 会让整篇 1818 行的文档少一个 `}`，
    LaTeX 编译直接失败（`check_tex` 只能提前警告，拦不住）。

    **本来就配平的必须原样保留** —— `\frac{1}{2}` 里的括号是真的分组，
    转义了就变成字面花括号，公式就毁了。所以这里先判断、只在配不平时动手。
    """
    # ① 本来就配平？直接返回，一个字符都不动
    depth, i, ok = 0, 0, True
    while i < len(body):
        ch = body[i]
        if ch == "\\" and i + 1 < len(body):   # 跳过 \{ \} \\ \frac 这类
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                ok = False
                break
        i += 1
    if ok and depth == 0:
        return body

    # ② 配不平：标出该转义的位置
    #    - 多余的 `}`（栈空时遇到）就地转义
    #    - 到末尾还没闭合的 `{` 全部转义
    esc: set[int] = set()
    stack: list[int] = []
    i = 0
    while i < len(body):
        ch = body[i]
        if ch == "\\" and i + 1 < len(body):
            i += 2
            continue
        if ch == "{":
            stack.append(i)
        elif ch == "}":
            if stack:
                stack.pop()
            else:
                esc.add(i)
        i += 1
    esc.update(stack)
    return "".join(("\\" + c) if k in esc else c for k, c in enumerate(body))


def _fix_scripts(body: str) -> str:
    r"""把数学段里**落单**的 `_` `^` 转义掉。

    `_` 和 `^` 在数学模式里是「下标/上标」，后面必须跟一个参数。
    落单就报 `Missing { inserted`，整篇编译失败。
    实测 `data/6` 有一条板书 OCR 成 `_√_`，转出来是 `$_$√$_$`，
    TeX 停在 `notes.tex:1577: Missing { inserted`。

    转义写法是**真编译实测过的**（`/tmp/textest/t.tex`）：
        `_`  ->  `\_`            数学模式里合法，印出下划线
        `^`  ->  `\text{\^{}}`   印出真正的脱字符（`\hat{}` 也能过，但会画成帽子，语义不对）
    """
    out, i, n = [], 0, len(body)
    while i < n:
        ch = body[i]
        if ch == "\\" and i + 1 < n:          # 跳过 \{ \frac 之类
            out.append(body[i:i + 2])
            i += 2
            continue
        if ch in "_^":
            j = i + 1
            while j < n and body[j] == " ":
                j += 1
            # 后面还有合法参数吗？没有就转义
            if j >= n or body[j] in "_^}":
                out.append("\\_" if ch == "_" else r"\text{\^{}}")
                i += 1
                continue
        out.append(ch)
        i += 1
    return "".join(out)


def _safe_math(body: str) -> str:
    """数学段进 `$...$` 前统一过一遍。"""
    return _fix_scripts(_balance_braces(body))


def ocrmix_to_tex(s: str) -> str:
    r"""把 OCR 的「中文+LaTeX 混排」转成能编译的 TeX。

    先取出已经带 `\(...\)` 的数学片段（原样保留，只把定界符换成 `$`），
    再把剩余文本按「ASCII 片段 / 非 ASCII 片段」交替切开：ASCII 片段里像数学的
    加 `$`，不像的转义成文本。

    ⚠️ 前导和尾部的空白标点**必须留在文本里**，不能进数学模式。
    实测少做这一步会把 `\(R_{f}\subset Y\), f.` 变成 `$R_{f}\subset Y$$, f$`，
    多出来的那个 `$,` 是 TeX 错误。
    """
    s = s.replace(r"\(", "$").replace(r"\)", "$")
    # $$...$$ 是「行间公式」，但本管线每条板书都塞在 \item 里、只能用行内 $...$
    # （TeX 要求 $$ 严格成对，而 OCR 吐出来的 $$ 长短不一 —— data/6 里 567/584 两条
    #  是规整的 $$...$$，另外还有 $$$…、$$$$… 混着来的。直接放行必然报
    #  "Display math should end with $$"）。把连续 2 个以上的 $ 折成一个。
    s = re.sub(r"\${2,}", "$", s)
    out, i, n = [], 0, len(s)
    while i < n:
        if s[i] == "$":                       # 已标记的数学片段
            j = s.find("$", i + 1)
            if j == -1:                       # 不闭合 -> 当文本处理
                out.append(_esc_text(s[i:]))
                break
            inner = s[i + 1:j].strip()
            if inner:
                out.append("$" + _safe_math(inner) + "$")
            else:
                # 空数学段（`$ $`）必须拦住：两个相邻的 $ 会被 TeX 读成 $$（行间公式），
                # 于是报 "Display math should end with $$"。当字面量处理最安全。
                out.append(_esc_text(s[i:j + 1]))
            i = j + 1
            continue
        m = _MATHISH.match(s, i)
        if m:
            head, body, tail = _split_punct(m.group(0))
            if _looks_math(body):
                out.append(_esc_text(head) + "$" + _safe_math(body) + "$"
                           + _esc_text(tail))
            else:
                out.append(_esc_text(m.group(0)))
            i = m.end()
            continue
        m2 = _NONMATH.match(s, i)
        if m2:
            out.append(_esc_text(m2.group(0)))
            i = m2.end()
            continue
        out.append(_esc_text(s[i]))
        i += 1
    return "".join(out)


# ═══════════════════════════════════════════════════════════════════════════
# ③ 结构校验 —— 没有 TeX 引擎时的兜底
# ═══════════════════════════════════════════════════════════════════════════
def check_tex(src: str) -> list[str]:
    """检查 TeX 源的结构性问题。

    环境里没装 TeX 引擎（xelatex/pdflatex/tectonic 都没有），所以编译验证做不了。
    退而求其次，检查最容易出错的三件事：
      - `$` 是否成对（数学模式没闭合）
      - `{}` 是否配平
      - `\\begin{}` / `\\end{}` 是否配对
    注意：这是**必要条件不是充分条件**，过了也可能编译失败。
    """
    problems: list[str] = []
    body = re.sub(r"(?<!\\)%.*", "", src)          # 去掉注释
    body_nodollar = body.replace(r"\$", "")
    if body_nodollar.count("$") % 2:
        problems.append(f"$ 不成对（{body_nodollar.count('$')} 个）")
    # 注意：`$$` 本身**不是**错误 —— 两个相邻的行内数学段（`$a$`+`$b$`）拼出来就是
    # `$a$$b$`，TeX 认它是「行内 a 后面跟行内 b」，实测能编译（/tmp/textest/t2.tex）。
    # 真正会出事的是**空数学段**：`$ $` 产出的裸 `$$` 才会被读成行间公式。
    #
    # ⚠️ 但扫描前必须先把 `$$` 摘掉，否则会**误报**：
    #   档 1（build_tex）只产行内 `$...$`，可档 2 的 LLM **会自己输出行间公式**
    #   —— `$$ \lim_{x\to0} ... $$` 独占若干行。`re.findall(r"\$([^$]*)\$")`
    #   会把这两个 `$` 之间那个**空串**算成一个空数学段，于是一篇编译通过的
    #   notes2.tex 被报「有 90 个空数学段」（实测 data/6 就是这样）。
    #   摘掉 `$$` 之后，真正的 `$ $` 仍然抓得到。
    n_empty = sum(1 for x in re.findall(r"\$([^$]*)\$", body_nodollar.replace("$$", ""))
                  if not x.strip())
    if n_empty:
        problems.append(f"有 {n_empty} 个空数学段（$ $），会被 TeX 读成行间公式 $$")
    depth = 0
    for ch in body.replace(r"\{", "").replace(r"\}", ""):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                problems.append("} 多余")
                depth = 0
    if depth:
        problems.append(f"{{}} 不配平（差 {depth}）")
    stack = []
    for m in re.finditer(r"\\(begin|end)\{([^}]+)\}", body):
        kind, name = m.group(1), m.group(2)
        if kind == "begin":
            stack.append(name)
        else:
            if not stack:
                problems.append(f"\\end{{{name}}} 没有对应的 begin")
            elif stack[-1] != name:
                problems.append(f"\\end{{{name}}} 与 \\begin{{{stack[-1]}}} 不匹配")
                stack.pop()
            else:
                stack.pop()
    for name in stack:
        problems.append(f"\\begin{{{name}}} 没闭合")
    return problems


# ═══════════════════════════════════════════════════════════════════════════
# ④ 组装
# ═══════════════════════════════════════════════════════════════════════════
# ⚠️ `[.、]` 后面必须**不是数字**：否则 "2.0 片反" 会被当成"第 2 项"，
# 实测它就是这么把标题卡那三行排乱的。
_ORD_MARK = re.compile(r"^\s*[（(]\s*(\d+)\s*[)）]|^\s*(\d+)\s*[.、](?!\d)")


def _ord_mark(text: str):
    """取板书行开头的编号 `(1)`/`（2）`/`1.`/`一、`，没有就返回 None。

    为什么需要：实测 `(2) x 的像 y` 出现在 348s、`(1) 映射三要素` 出现在 379s，
    两者还落在不同的切点片段里 —— 无论按时间还是按片段排都会得到 (2)(1)，
    但黑板上 (1) 在 (2) 上面、内容顺序也是 (1) 在前。
    **板书自己写的编号是最可靠的顺序信号**，优先用它。
    """
    m = _ORD_MARK.match(text or "")
    if not m:
        return None
    return int(m.group(1) or m.group(2))


def assign_segments(lines: list[dict], cuts: list[float], duration: float,
                    gap: float = 60.0):
    """把板书行按 t_first 分到屏幕片段里，片段内按 (y1, x1) 排序。

    ⚠️ 片段内**必须**用几何排序，不能用 t_first：
    实测 `(2) x 的像 y` 出现在 348s、`(1) 映射三要素` 出现在 379s，
    按时间排会得到 (2)(1) 的**错误**顺序；按框的 y 排才是 (1)(2)。
    """
    bounds = [0.0] + list(cuts) + [duration]
    segs: dict[int, list[dict]] = {}
    unknown: list[dict] = []
    for r in lines:
        tf = r.get("t_first")
        # ⚠️ t_first 可能是 None —— `board_lines_batch.first_appearance()`
        #    在该行的内容于采样帧里**一次都没匹配上**时返回 None。
        #    **绝不能把它当 0.0**：那样这些行会落进第 1 片段、配上片头的
        #    ASR 讲解，排序键也从「最后」跳到「最前」，而且完全静默。
        #    实测 data/5 的 id 108/109/110 就是 t_first=None。
        #    正确做法：单列「时刻未知」桶，排在最后，**不配任何 ASR**
        #    （我们确实不知道它们是什么时候写的，就不该假装知道）。
        if tf is None:
            unknown.append(r)
            continue
        tf = float(tf)
        idx = len(bounds) - 2
        for i in range(len(bounds) - 1):
            if bounds[i] <= tf < bounds[i + 1]:
                idx = i
                break
        segs.setdefault(idx, []).append(r)
    ordered = []
    for i in sorted(segs):
        rs = sorted(segs[i], key=lambda r: (
            _ord_mark(r.get("text")) if _ord_mark(r.get("text")) is not None else 10 ** 6,
            r["bbox_native"][1], r["bbox_native"][0]))
        ordered.append({"index": i + 1, "t0": bounds[i], "t1": bounds[i + 1],
                        "lines": rs})
    ordered = [x for x in ordered if x["lines"]]

    # 「时刻未知」的板书行单独一节挂最后：t0 == t1 == duration，
    # 于是 ASR 配对窗口 `t0 <= start < t1` 恒为空 —— 它们不会配上任何讲解，
    # 这正是我们想要的（不知道时间就不硬配）。
    if unknown:
        rs = sorted(unknown, key=lambda r: (
            _ord_mark(r.get("text")) if _ord_mark(r.get("text")) is not None else 10 ** 6,
            r["bbox_native"][1], r["bbox_native"][0]))
        ordered.append({"index": len(ordered) + 1, "t0": duration, "t1": duration,
                        "lines": rs, "unknown": True})
        print("  ⚠️ %d 行板书无法定位出现时刻（t_first=None），"
              "单独归入「时刻未知」一节，不配讲解" % len(rs))

    # 只给有板书行的片段连续编号（空片段会让编号出现 1,4,5,7 这样的跳号）
    for k, seg in enumerate(ordered, 1):
        seg["label"] = k

    # 编号项**跨片段合并**：板书自己写的编号比切点更能反映内容顺序。
    # 实测 `(2) x 的像 y` 在片段5 [345,365)、`(1) 映射三要素` 在片段7 [371,394)，
    # 分属不同片段，片段内排序救不了它们——整体看是 (2) 在 (1) 前，错的。
    #
    # 试过「把两个片段按编号对调位置」，但那会让文档**时间倒流**
    # （片段7 排到片段5 前面），读起来很别扭。改成**合并**：
    # 时间上相邻、且都带编号的片段并成一节，节内按编号排。
    def _seg_mark(seg):
        ms = [m for m in (_ord_mark(r.get("text")) for r in seg["lines"])
              if m is not None]
        return min(ms) if ms else None

    merged: list[dict] = []
    for seg in ordered:
        if (merged and _seg_mark(seg) is not None
                and _seg_mark(merged[-1]) is not None
                and seg["t0"] - merged[-1]["t1"] <= gap):
            last = merged[-1]
            last["lines"] = last["lines"] + seg["lines"]
            last["t1"] = seg["t1"]
            last["lines"].sort(key=lambda r: (
                _ord_mark(r.get("text"))
                if _ord_mark(r.get("text")) is not None else 10 ** 6,
                r["bbox_native"][1], r["bbox_native"][0]))
        else:
            merged.append(seg)
    for k, seg in enumerate(merged, 1):
        seg["label"] = k
    return merged


def build_document(segments, asr, meta, asr_mode: str = "quote",
                   provenance: str | None = None) -> str:
    L: list[str] = []
    L.append(r"\documentclass[11pt]{ctexart}")
    L.append(r"\usepackage{amsmath,amssymb,amsthm}")
    L.append(r"\usepackage{geometry}")
    L.append(r"\geometry{margin=2.5cm}")
    L.append(r"\usepackage{xcolor}")
    # 出处页脚：极小的灰字，每页底部一行，读者几乎看不见，但 PDF 一旦脱离
    # 仓库流传，靠它才能回答「这是哪版代码、什么时候生成的」。
    # ⚠️ 这里必须用 fancyhdr 而不是 \fancyfoot 之类的裸命令；ctexart 本身不带
    #    页脚定制能力。headrule 关掉，避免多出一条横线改变版面。
    L.append(r"\usepackage{fancyhdr}")
    L.append(r"\pagestyle{fancy}")
    L.append(r"\fancyhf{}")
    L.append(r"\renewcommand{\headrulewidth}{0pt}")
    L.append(r"\fancyfoot[C]{\tiny\color{gray} %s}"
             % _esc_text(provenance or provenance_line()))
    L.append(r"\newtheorem{definition}{定义}[section]")
    L.append(r"\newtheorem{theorem}{定理}[section]")
    L.append(r"\title{%s}" % _esc_text(meta["title"]))
    L.append(r"\author{档 1 素材稿（未整理）}")
    L.append(r"\date{}")
    L.append(r"\begin{document}")
    L.append(r"\maketitle")
    L.append(r"\noindent\colorbox{yellow!25}{\parbox{\dimexpr\linewidth-2\fboxsep}{")
    L.append(r"\small\textbf{这是档 1 素材稿，不是能通读的笔记。} 每条板书按"
             r"「屏幕片段 $\to$ 框的 (y,x)」排序，讲解是该时段 ASR 原文。"
             r"层级判断、公式整理、口语删减需要档 2（LLM）或人工。}}")
    L.append("")
    for seg in segments:
        t0, t1 = seg["t0"], seg["t1"]
        if not seg["lines"]:
            continue
        L.append(r"\section*{片段 %d\quad\small\normalfont t=%.0f--%.0fs}"
                 % (seg["label"], t0, t1))
        L.append(r"\begin{itemize}")
        for r in seg["lines"]:
            L.append(r"  \item \texttt{\scriptsize %04d}\quad %s"
                     % (r["id"], ocrmix_to_tex(r["text"])))
            L.append(r"        \hfill{\scriptsize\color{gray} t=%.0fs}"
                     % (r.get("t_first") or 0))
        L.append(r"\end{itemize}")
        segs = [s for s in asr if t0 <= s["start"] < t1]
        txt = "".join(s["text"] for s in segs)
        if asr_mode == "quote" and txt:
            L.append(r"\begin{quote}\small")
            # ⚠️ 必须**按 ASR 段分段**。整段拼成一坨的话，实测片段4 会输出
            # 3000+ 字一整块，完全读不了。分句后至少能扫。
            for k, sg in enumerate(segs):
                head = r"\textbf{【讲解】}" if k == 0 else r"\hspace*{1.2em}"
                L.append(r"%s\textcolor{gray}{\scriptsize %.0f--%.0fs}\quad %s"
                         % (head, sg["start"], sg["end"], _esc_text(sg["text"])))
                L.append("")
            L.append(r"\end{quote}")
        elif asr_mode == "comment" and txt:
            for k in range(0, len(txt), 60):
                L.append("% " + txt[k:k + 60])
        L.append("")
    L.append(r"\end{document}")
    return "\n".join(L) + "\n"


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="档 1：ocr.json + asr.json -> TeX 素材稿")
    ap.add_argument("data_dir", help="含 ocr.json / asr.json / lines.json 的目录")
    ap.add_argument("--out", default=None, help="输出 .tex（默认 <dir>/notes.tex）")
    ap.add_argument("--cuts", default=None,
                    help="切点秒数，逗号分隔；不给就现场检测")
    ap.add_argument("--sigma", type=float, default=6.0, help="硬切检测灵敏度")
    ap.add_argument("--asr-mode", choices=["quote", "comment", "none"],
                    default="quote", help="讲解怎么放：引用块 / 注释 / 不放")
    ap.add_argument("--title", default=None, help="文档标题")
    ap.add_argument("--merge-gap", type=float, default=60.0,
                    help="时间上相隔多少秒内的「带编号片段」合并成一节（默认 60）")
    ap.add_argument("--provenance", default=None,
                    help="覆盖 PDF 页脚的出处文字（默认自动取 git commit + 时间）")
    args = ap.parse_args(argv)

    d = Path(args.data_dir)
    ocr = json.loads((d / "ocr.json").read_text(encoding="utf-8"))
    asr = json.loads((d / "asr.json").read_text(encoding="utf-8"))
    # 几何在 lines.json（ocr.json 只管文字）。按 id join。
    lj = d / "lines.json"
    box = {}
    if lj.exists():
        for r in json.loads(lj.read_text(encoding="utf-8"))["lines"]:
            box[r["id"]] = r.get("bbox_native")
    lines = []
    for r in ocr["lines"]:
        if not r.get("keep", True):
            continue
        r = dict(r)
        r["bbox_native"] = box.get(r["id"]) or [0, 0, 0, 0]
        lines.append(r)
    duration = float(asr.get("duration") or 0.0)
    print("=" * 68)
    print(f"目录   : {d}")
    print(f"板书   : {len(lines)} 行   ASR: {len(asr['segments'])} 段 / {duration:.0f}s")
    print("=" * 68)

    if args.cuts:
        cuts = [float(x) for x in args.cuts.split(",") if x.strip()]
    else:
        vid = next(d.glob("*.mp4"), None)
        if vid is None:
            print("[错误] 目录里没有 mp4，用 --cuts 手动给切点")
            return 2
        cuts = detect_cuts(vid, sigma=args.sigma)
    # 去掉落在文档外的切点
    cuts = sorted(c for c in cuts if 1.0 < c < duration - 1.0)

    # 把切点落盘，供重复调用复用（省掉重扫全片帧 —— 5.mp4 是 62195 帧 / 约 15 分钟）。
    #
    # 为什么由这里写、而不是外面从日志里抠：切点是本函数算出来的，它自己落盘才是
    # 唯一真源。run.sh 原来从 build1.log 里正则抠，而且只看 `硬切检测` 之后的
    # **400 个字符** —— data/4、data/5 切点少（32 处约 200 字符）时侥幸够用，
    # data/6 有 100 处切点、那一行 18532 字符，于是只抠出 55 个，
    # 触发 assert 直接炸掉。上限这种东西不该出现在解析里。
    try:
        (d / "cuts.json").write_text(json.dumps(cuts), encoding="utf-8")
        print(f"  切点已缓存 -> {d/'cuts.json'}（{len(cuts)} 处）")
    except OSError as e:
        print(f"  ⚠️ 切点缓存写失败（不影响本次生成）：{e}")

    segments = assign_segments(lines, cuts, duration, gap=args.merge_gap)
    title = args.title or "高等数学 2.0 · 第一讲（%s）" % d.name
    src = build_document(segments, asr["segments"],
                         {"title": title}, args.asr_mode,
                         provenance=args.provenance)

    out = Path(args.out) if args.out else (d / "notes.tex")
    out.write_text(src, encoding="utf-8")

    print()
    print("  片段划分：")
    for seg in segments:
        n = len(seg["lines"])
        print("    片段%d  t=%5.0f--%5.0fs  %d 行"
              % (seg.get("label", seg["index"]), seg["t0"], seg["t1"], n))
        for r in seg["lines"]:
            print("        %04d  %s" % (r["id"], ocrmix_to_tex(r["text"])[:64]))
    print()
    probs = check_tex(src)
    if probs:
        print("  ⚠️ 结构校验发现问题：")
        for p in probs:
            print("     - %s" % p)
    else:
        print("  ✅ 结构校验通过（$ 成对 / {} 配平 / 环境配对）")
        print("     注意：这只是必要条件 —— 环境里没装 TeX 引擎，"
              "编译验证没做")
    print(f"\n  -> {out.resolve()}  ({len(src.splitlines())} 行)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
