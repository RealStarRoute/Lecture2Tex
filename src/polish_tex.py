r"""polish_tex.py —— 档 2：用本地 LLM 把「板书骨架 + 讲解原文」写成真笔记。

═══════════════════════════════════════════════════════════════════════
档 2 补的是档 1 补不了的那一环
═══════════════════════════════════════════════════════════════════════
档 1（`build_tex.py`）产出的是**素材稿**：板书行原样列出，讲解原文贴在下面。
它把「片段切分 + 几何排序 + 时间配对」这条骨架链路验证对了，但：

- 板书是碎片（`映射：` / `range` / `(2) x 的像 y`），不成句
- 讲解是口语稿（"对不对""是吧"），不能直接读
- **这两者都不含「这句话在笔记里该是哪一级标题」的信息**

所以档 2 干的事只有一件：**逐片段把「板书 + 讲解」交给 LLM，让它写出一节
真正的 LaTeX 笔记**（定义/定理环境、公式整理、口语删减、层级判断）。

═══════════════════════════════════════════════════════════════════════
本机部署（实测）
═══════════════════════════════════════════════════════════════════════
llama.cpp b11382（**CUDA 13.4 版**，直接吃系统的 `/usr/local/cuda/lib64`，
不需要那 594MB 的 cudart 包）+ Qwen3-8B-Q4_K_M（ModelScope 下载，6.15 MB/s）：

    ~/llm/bin13/llama-b11382/llama-server \
      -m ~/llm/models/Qwen3-8B-Q4_K_M.gguf \
      --host 127.0.0.1 --port 8080 \
      -ngl 99 -c 8192 -ctk q8_0 -ctv q8_0 -t 8 --jinja

实测：显存 5292/8151 MiB，**生成 ~58 t/s**（CPU 只有 6.9 t/s）。
服务暴露 OpenAI 兼容接口 `/v1/chat/completions`，所以本脚本只用标准库调它，
不依赖任何 SDK。

用法：
    # 看 prompt（不调模型）
    python src/polish_tex.py data/4 --dry-run
    # 真跑
    python src/polish_tex.py data/4 --out data/4/notes2.tex
    # 跑完自动编译验证
    python src/polish_tex.py data/4 --out data/4/notes2.tex --compile
"""
from __future__ import annotations

import argparse
import json
import sys
import time
import urllib.request
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from build_tex import (  # noqa: E402
    assign_segments, check_tex, detect_cuts, ocrmix_to_tex,
)

# ═══════════════════════════════════════════════════════════════════════════
# Prompt
# ═══════════════════════════════════════════════════════════════════════════
SYSTEM = (
    "你是一位数学助教，负责把课堂录像的板书和讲解整理成规范的 LaTeX 笔记。"
    "你输出的内容会被直接放进 .tex 文件里用 XeLaTeX 编译，所以必须是可以编译的"
    "合法 LaTeX，不能有 markdown 代码围栏，不能有解释性前后缀。"
)

# ⚠️ 这是 raw 字符串 + `str.format()` 模板，两个坑：
#   ① 必须用 raw（r"""），否则 `\section` 会触发 SyntaxWarning；
#   ② LaTeX 的 `{` `}` 必须写成 `{{` `}}`，否则 .format() 会当成字段
#      （实测 `\section{本节标题}` 直接抛 KeyError: '本节标题'）。
PROMPT = r"""下面是一节课堂录像中**同一段时间**的【板书】和【讲解】。

【板书】是老师写在黑板上的字，按黑板上的阅读顺序排列（OCR 结果，可能有错字）。
【讲解】是老师同时说的话，语音转写结果（有口语冗余、口误、同音错字）。

请你**以板书为骨架、以讲解为血肉**，写出这一节的 LaTeX 笔记正文。

要求：

**A. 准确性（最重要）**

1. **数学记号以板书为准，讲解只用来补充上下文。**
   板书是老师斟酌后写下的，讲解是即兴口语、常有口误。
   实测反例：讲解说"原来的这个 X，我们给它一个名字，叫做原像"，
   但板书写的是小写 `x 原像 y 像` —— 正确说法是
   **元素 $x$ 是原像、元素 $y$ 是像**（集合 $X$/$Y$ 是定义域/陪域）。
   照抄口语就会写出"$X$ 称为原像"这种错误。
2. 板书 OCR 有错字时，结合讲解判断正确写法，但**不要凭空编造**。
   例如板书 OCR 成 `2.0 片反`、讲解说"我们今天的课叫做一个 2.0 版"，
   正确写法是 **2.0 版**（不是"2.0 版反"）。
3. 板书里已经给出的 LaTeX 公式（形如 $...$）原文照用，不要改写。
   **但如果公式本身自相矛盾，按数学含义修正。**
   实测反例：板书 OCR 成 `f: x \rightarrow Y`（左端小写、右端大写），
   而同一段的文字都在说"从集合 $X$ 到集合 $Y$ 的映射"，
   正确写法是 **$f: X \rightarrow Y$**（两端都是大写集合）——
   OCR 把小写 x 和大写 X 认混了。**记号在同一篇输出里必须一致。**

**B. 结构**

3b. **【板书】是骨架，不是正文。绝对不要逐行照抄板书。**
   板书的作用是告诉你"这一节有哪些数学对象、哪些公式、什么顺序"，
   具体行文要用你自己的话重新组织，把板书和讲解**融合成通顺的段落**。
   板书里的公式和记号必须**全部出现在笔记里**，但排列方式由你决定。

4. **第一行输出 `\section{{本节标题}}`**，标题要短（不超过 12 字）、
   概括本节的数学内容，**不要用时间戳**。
   如果这一段是**课程封面**（书名、版本、主讲人），
   就**不要输出 section**，改用 `\begin{{center}}...\end{{center}}` 排出来。
5. 判断层级：
   - 板书上写明是"定义"的内容 -> `\begin{{definition}}[名称]...\end{{definition}}`
   - 板书上写明是"定理"的内容 -> `\begin{{theorem}}[名称]...\end{{theorem}}`
   - 其余讲解和说明 -> 普通正文段落
   **本节的第一个板书写的就是"映射的定义"，那它就必须用 definition 环境。**

**C. 内容取舍**

6b. **严禁编造。只写板书和讲解里确实有的内容。**
   **被禁止的是「评价、鼓励、课程意义」这类话**，
   以及讲解里根本没提过的具体事实。
   数学性的补充说明**不算编造**——例如老师说到"映射比函数更广、
   矩阵到矩阵的线性变换也是映射"，这是讲课内容，必须保留。
   实测反例：板书只有"《高等数学》/2.0版/主讲：宋浩"、讲解只有
   "各位同学上午好""我们今天又开始了高等数学的学习"，
   模型却写出"本次课程内容进行了更新和优化""希望大家认真听讲、积极参与"
   —— **这些全是编的**。
   **宁可写得很短，也不要凑字数。** 一段内容少，输出就短。
6c. 板书上出现过的记号（例如 $D_{{f}}$、$R_{{f}}$）**要保留**，
   不要在改写时把记号丢掉、只用文字代替。

6. 讲解里补充了、但板书上没有的**数学内容**（推导、例子、记号来源的解释）
   要写进去 —— 这正是讲解的价值。例如"$D$ 来自 Domain、$R$ 来自 Range"
   这种记号来源就该保留。
7. 删掉纯口语（"对不对""是吧""啊""老师""大家"）和与数学无关的闲聊。
   但**数学性的题外话要保留**，例如"映射比函数更广，矩阵到矩阵的线性变换
   也是映射"——这是内容，不是闲聊。

**D. 格式**

8. 只输出这一节的正文，不要 \documentclass / \begin{{document}} 等导言区内容
9. 不要在正文里出现"板书""讲解""OCR"这类字样
10. 直接给 LaTeX，不要 markdown 代码围栏，也不要任何前言后语

**E. 示例（照这个风格写）**

板书：`1. (1) 映射三要素: $D_{{f}}=X$, $R_{{f}} \subset Y$, $f$.` / `2. (2) $x$ 的像 $y$`
讲解：[363s] 那下面是说啊,映射的三要素,第一个就是它的定义域,定义域就等于X……

✅ 正确写法（注意：用了 definition 环境、列了 enumerate、没有照抄板书原文）：

    \section{{映射的三要素}}
    映射 $f$ 由以下三个要素唯一确定：
    \begin{{definition}}[映射的三要素]
    \begin{{enumerate}}
      \item 定义域 $D_{{f}} = X$；
      \item 值域 $R_{{f}} \subset Y$；
      \item 对应法则 $f$。
    \end{{enumerate}}
    \end{{definition}}

❌ 错误写法（照抄板书原文，这不是笔记）：

    (1) 映射三要素: $D_{{f}}=X$, $R_{{f}} \subset Y$, $f$.
    (2) $x$ 的像 $y$

【板书】（共 {n_lines} 行，按黑板阅读顺序）
{board}

【讲解】（共 {n_asr} 句）
{asr}
"""


def build_prompt(seg: dict, asr: list[dict]) -> str:
    # ⚠️ 给模型的板书必须是 ocrmix_to_tex() 转过的版本。
    # 直接给原始 OCR（`x_{1}为非空集合`）模型会**原样抄进 TeX**，
    # 实测直接导致 `! Missing $ inserted.` 编译失败。
    board = "\n".join(
        "%d. %s" % (i, ocrmix_to_tex(r["text"]))
        for i, r in enumerate(seg["lines"], 1))
    rows = [s for s in asr if seg["t0"] <= s["start"] < seg["t1"]]
    spoken = "\n".join("[%.0fs] %s" % (s["start"], s["text"]) for s in rows)
    return PROMPT.format(n_lines=len(seg["lines"]), board=board,
                         n_asr=len(rows), asr=spoken or "（这段时间没有语音）")


# ═══════════════════════════════════════════════════════════════════════════
# LLM 调用（只用标准库，服务是 OpenAI 兼容接口）
# ═══════════════════════════════════════════════════════════════════════════
def chat(api: str, model: str, system: str, user: str, *,
         max_tokens: int = 2048, temperature: float = 0.2,
         timeout: int = 900) -> tuple[str, dict]:
    body = json.dumps({
        "model": model,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.9,
        "chat_template_kwargs": {"enable_thinking": False},
    }).encode("utf-8")
    req = urllib.request.Request(
        api.rstrip("/") + "/chat/completions", data=body,
        headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=timeout) as r:
        d = json.loads(r.read().decode("utf-8"))
    return d["choices"][0]["message"]["content"], d.get("usage", {})


def coverage(seg: dict, out: str) -> dict:
    r"""检查板书内容有多少出现在 LLM 输出里。**这是防止模型悄悄漏内容的主要手段。**

    ⚠️ 度量本身踩过两个坑，改过一次：
      ① 数学记号没归一化：板书是 `D_{f}`、输出是 `D_f`，被误报成"漏了"。
         必须把 `{}` `\` `$` 空格全去掉再比。
      ② 中文锚点原来是"最长的连续汉字串"，那会把 `x_{1}为非空集合` 里的
         `为非空集合` 整段当一个锚点（"为"其实是数学式的尾巴）。
         模型改写成"两个非空集合"就匹配不上。改成 **2-gram 比例**更稳。
    """
    import re

    def norm(t: str) -> str:
        return re.sub(r"[\${}\s]", "", t)

    # 公式：反斜杠命令 + 带下标的记号
    math = []
    for r in seg["lines"]:
        math += re.findall(r"\\[a-zA-Z]+", r["text"])
        math += re.findall(r"[A-Za-z]_\{[^}]+\}", r["text"])
        math += re.findall(r"[A-Za-z]_[A-Za-z0-9]", r["text"])
    math = list(dict.fromkeys(norm(m) for m in math))
    flat = norm(out)
    math_hit = [m for m in math if m in flat]

    # 中文：2-gram 覆盖率
    grams: list[str] = []
    for r in seg["lines"]:
        zh = re.sub(r"[^\u4e00-\u9fff]", "", r["text"])
        grams += [zh[i:i + 2] for i in range(len(zh) - 1)]
    grams = list(dict.fromkeys(grams))
    gram_hit = [g for g in grams if g in flat]

    return {"math_hit": len(math_hit), "math_tot": len(math),
            "math_miss": [m for m in math if m not in flat],
            "gram_hit": len(gram_hit), "gram_tot": len(grams),
            "gram_miss": [g for g in grams if g not in flat]}


def strip_fences(t: str) -> str:
    """模型爱用 markdown 代码围栏把 LaTeX 包起来，去掉。"""
    t = t.strip()
    if t.startswith("```"):
        lines = t.splitlines()
        lines = lines[1:]
        if lines and lines[-1].strip().startswith("```"):
            lines = lines[:-1]
        t = "\n".join(lines).strip()
    return t


# ═══════════════════════════════════════════════════════════════════════════
# 组装
# ═══════════════════════════════════════════════════════════════════════════
PREAMBLE = r"""\documentclass[11pt]{ctexart}
\usepackage{amsmath,amssymb,amsthm}
\usepackage{geometry}
\geometry{margin=2.5cm}
\newtheorem{definition}{定义}[section]
\newtheorem{theorem}{定理}[section]
\title{%(title)s}
\author{%(author)s}
\date{}
\begin{document}
\maketitle
"""


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="档 2：LLM 把素材稿写成真笔记")
    ap.add_argument("data_dir")
    ap.add_argument("--out", default=None)
    ap.add_argument("--api", default="http://127.0.0.1:8080/v1",
                    help="OpenAI 兼容接口的基地址")
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--cuts", default=None, help="切点秒数，逗号分隔")
    ap.add_argument("--merge-gap", type=float, default=60.0)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--title", default=None)
    ap.add_argument("--dry-run", action="store_true", help="只打印 prompt，不调模型")
    ap.add_argument("--compile", action="store_true", help="跑完调 tectonic 编译")
    args = ap.parse_args(argv)

    d = Path(args.data_dir)
    asr = json.loads((d / "asr.json").read_text(encoding="utf-8"))
    lines = json.loads((d / "ocr.json").read_text(encoding="utf-8"))["lines"]
    box = {}
    if (d / "lines.json").exists():
        for r in json.loads((d / "lines.json").read_text(encoding="utf-8"))["lines"]:
            box[r["id"]] = r.get("bbox_native")
    rows = []
    for r in lines:
        r = dict(r)
        r["bbox_native"] = box.get(r["id"]) or [0, 0, 0, 0]
        rows.append(r)
    duration = float(asr.get("duration") or 0.0)

    if args.cuts:
        cuts = [float(x) for x in args.cuts.split(",") if x.strip()]
    else:
        vid = next(d.glob("*.mp4"), None)
        cuts = (detect_cuts(vid) if vid else [])
    cuts = sorted(c for c in cuts if 1.0 < c < duration - 1.0)
    segs = assign_segments(rows, cuts, duration, gap=args.merge_gap)

    print("=" * 70)
    print("档 2：%d 个片段 -> %s" % (len(segs), args.api))
    print("=" * 70)
    raw_dir = d / "llm_raw"
    raw_dir.mkdir(exist_ok=True)

    bodies: list[tuple[dict, str]] = []
    for seg in segs:
        prompt = build_prompt(seg, asr["segments"])
        (raw_dir / ("seg_%02d.prompt.txt" % seg["label"])).write_text(
            prompt, encoding="utf-8")
        if args.dry_run:
            print("\n" + "─" * 70)
            print("片段 %d  t=%.0f--%.0fs  (%d 行板书)"
                  % (seg["label"], seg["t0"], seg["t1"], len(seg["lines"])))
            print("─" * 70)
            print(prompt[:1500])
            if len(prompt) > 1500:
                print("…（prompt 共 %d 字，完整版见 %s）"
                      % (len(prompt), raw_dir / ("seg_%02d.prompt.txt" % seg["label"])))
            continue
        t0 = time.time()
        print("\n片段 %d  t=%.0f--%.0fs  (%d 行板书) 生成中…"
              % (seg["label"], seg["t0"], seg["t1"], len(seg["lines"])), flush=True)
        txt, usage = chat(args.api, args.model, SYSTEM, prompt,
                          max_tokens=args.max_tokens,
                          temperature=args.temperature)
        txt = strip_fences(txt)
        (raw_dir / ("seg_%02d.tex" % seg["label"])).write_text(txt, encoding="utf-8")
        dt = time.time() - t0
        cov = coverage(seg, txt)
        print("  ✅ %.1fs  输出 %d 字  (prompt %s tok / completion %s tok)"
              % (dt, len(txt), usage.get("prompt_tokens"),
                 usage.get("completion_tokens")))
        gp = cov["gram_hit"] / cov["gram_tot"] * 100 if cov["gram_tot"] else 100.0
        print("     公式 %d/%d   中文2-gram %.0f%%%s"
              % (cov["math_hit"], cov["math_tot"], gp,
                 ("   公式漏: " + ", ".join(cov["math_miss"][:6]))
                 if cov["math_miss"] else ""))
        bodies.append((seg, txt))

    if args.dry_run:
        return 0

    title = args.title or "高等数学 2.0 · 第一讲（%s）" % d.name
    out = Path(args.out) if args.out else (d / "notes2.tex")
    L = [PREAMBLE % {"title": title, "author": "档 2：本地 Qwen3-8B 生成"}]
    for seg, body in bodies:
        # section 标题由模型在第一行给出（脚本加时间戳当标题很难看，
        # 而且"这一节讲什么"只有模型知道）
        L.append(body)
        L.append("")
    L.append(r"\end{document}")
    src = "\n".join(L) + "\n"
    out.write_text(src, encoding="utf-8")

    print()
    probs = check_tex(src)
    if probs:
        print("  ⚠️ 结构校验：")
        for p in probs:
            print("     - %s" % p)
    else:
        print("  ✅ 结构校验通过（$ 成对 / {} 配平 / 环境配对）")
    print("  -> %s  (%d 行)" % (out.resolve(), len(src.splitlines())))

    if args.compile:
        import subprocess
        bd = d / "build2"
        bd.mkdir(exist_ok=True)
        print("\n  编译…")
        r = subprocess.run(["/tmp/tectonic", "-X", "compile", str(out),
                            "--outdir", str(bd), "--keep-logs"],
                           capture_output=True, text=True, timeout=2400)
        log = bd / (out.stem + ".log")
        print("  tectonic 退出码 %d" % r.returncode)
        if log.exists():
            import re as _re
            bad = [ln for ln in log.read_text(errors="ignore").splitlines()
                   if _re.match(r"^!", ln)]
            print("  错误 %d 条" % len(bad))
            for ln in bad[:8]:
                print("    %s" % ln)
        pdf = bd / (out.stem + ".pdf")
        if pdf.exists():
            print("  ✅ -> %s (%.1f KB)" % (pdf, pdf.stat().st_size / 1024))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
