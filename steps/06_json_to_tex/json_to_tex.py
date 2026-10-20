r"""json_to_tex.py —— ⑦ JSON to TeX：fuse.json → 带可点击时间戳的成品 TeX。

这一步是本流程唯一「写内容」的环节，**调用 API**（默认本地 llama-server，
也支持任意 OpenAI 兼容云端）。它逐节把 ⑤ 已经互证好的「板书 + 讲解 + 图」
写成可读的讲义，然后由代码注入时间戳（不交给模型）。

        fuse.json ──▶ 逐节 LLM（API）──▶ notes.tex（带可点击时间戳）
                                    └── tier1.json（调试/评测快照）

为什么还要 LLM
==============
fuse.json 里的板书是碎片（「映射：」/「range」/「(2) x 的像 y」），讲解是
口语稿（「对不对」「是吧」），两者都不含「这句话该是哪一级标题」的信息。
LLM 只负责写正文（定义/定理环境、公式整理、口语删减、层级判断）；
秒数、来源 id、时间质量全部由代码从 fuse.json 读取后注入，模型不碰。

确定性与兜底
============
- ``--no-llm``：完全跳过 API，用 build_tex_boards.build_document_fuse()
  做确定性构建（同样带时间戳宏），适合离线验收 / 对照。
- 单节 API 异常、超时或返回空：该节自动退回确定性构建，不静默缺节；
  日志里会标出来，最终 notes.tex 始终完整。
- 公式漏写：默认从板书补录（``--no-repair-formulas`` 可关）。

API
===
默认 ``http://127.0.0.1:8080/v1``、模型 ``qwen3-8b``；``--api/--model/--api-key``
或环境变量 ``TIER2_API / TIER2_MODEL / TIER2_API_KEY`` 可切到云端。
本机 llama-server 是 **CUDA 12.8 构建**（驱动 573.24 只到 12.8），加载约 35 s，
生成约 35.7 tok/s，常驻显存约 6.9 GB / 8 GB。服务暴露 OpenAI 兼容接口
``/v1/chat/completions``，所以本脚本只用标准库 urllib，不依赖任何 SDK。

用法：
    # 看 prompt（不调模型）
    python steps/06_json_to_tex/json_to_tex.py data/4 --dry-run
    # 真跑（默认读 <V>/fuse.json，写 <V>/notes.tex）
    python steps/06_json_to_tex/json_to_tex.py data/4
    # 不调 API：确定性出稿（同样带可点击时间戳）
    python steps/06_json_to_tex/json_to_tex.py data/4 --no-llm
"""
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent            # steps/06_json_to_tex
ROOT = HERE.parents[1]                            # 仓库根目录


def find_tectonic() -> str:
    """定位 tectonic：显式 $TECTONIC → ~/bin → /tmp → PATH。

    ⚠️ 原来这里写死 `/tmp/tectonic`（见 代码审计报告.md §281）。本机 /tmp 是
    每次调用都重建的 tmpfs，写死的路径下一分钟就没了，所以必须解析。
    """
    for c in (os.environ.get("TECTONIC"), str(Path.home() / "bin/tectonic"),
              "/tmp/tectonic"):
        if c and Path(c).is_file() and os.access(c, os.X_OK):
            return c
    return shutil.which("tectonic") or "/tmp/tectonic"

# 档1 的 build_tex.py 是上一个流程（07_tier1_tex），跨文件夹 import。
sys.path.insert(0, str(HERE))
from build_tex import (  # noqa: E402
    assign_segments, check_tex, detect_cuts, ocrmix_to_tex, provenance_line,
)
from build_tex_boards import (  # noqa: E402
    TS_MACROS, _fuse_block_tex, assign_board_segments, block_anchor_line,
    build_document_fuse, enrich_tier1, fit_width, fix_glyphs, fmt_clock,
    fmt_span, load_board_rows, row_tex, section_time_line, split_long_rows,
    tstamp,
)

# ═══════════════════════════════════════════════════════════════════════════
# Prompt —— 全部放在外部文件里，改 prompt 不用碰代码
# ═══════════════════════════════════════════════════════════════════════════
DEFAULT_PROMPT_FILE = HERE / "prompts" / "notes.zh.txt"

_SYS_MARK = "===SYSTEM==="
_USR_MARK = "===USER==="


def load_prompt(path) -> tuple[str, str]:
    r"""读外部 prompt 文件，返回 (system, user模板)。

    文件格式 —— 两个标记行各出现一次，顺序固定：

        ===SYSTEM===
        <system prompt 原文>
        ===USER===
        <user prompt 模板，可含 {{占位符}}>

    ⭐ **占位符是双花括号 `{{name}}`，单个 `{` `}` 就是字面字符。**

    这是刻意反过来的。原来的 prompt 硬编码在源码里用 `str.format()`，
    于是 **LaTeX 的每一个花括号都得写成 `{{` `}}`** —— 2600 字的 prompt 里
    有 21 处（`\section{{标题}}`、`$D_{{f}}$`…），而且漏一个就抛
    `KeyError: '本节标题'`。改一次 prompt 要数一遍花括号，体验很差。

    换到外部文件后语法反过来：**你直接写 `\section{标题}`、`$D_{f}$`，
    只有真正要插入内容的地方才写 `{{board}}`。** 一个转义都不需要。
    """
    p = Path(path)
    if not p.exists():
        raise SystemExit(
            "❌ 找不到 prompt 文件：%s\n"
            f"   仓库里应该自带 {DEFAULT_PROMPT_FILE}；\n"
            "   也可以用 --prompt-file <路径> 指定别的。" % p)
    txt = p.read_text(encoding="utf-8")

    if txt.count(_SYS_MARK) != 1 or txt.count(_USR_MARK) != 1:
        raise SystemExit(
            "❌ %s 里 %s 和 %s 必须**各出现恰好一次**"
            "（现在分别是 %d 次和 %d 次）。"
            % (p, _SYS_MARK, _USR_MARK,
               txt.count(_SYS_MARK), txt.count(_USR_MARK)))

    i, j = txt.index(_SYS_MARK), txt.index(_USR_MARK)
    if i > j:
        raise SystemExit("❌ %s 里 %s 必须排在 %s 之前。" % (p, _SYS_MARK, _USR_MARK))

    system = txt[i + len(_SYS_MARK):j].strip()
    # user 段**原样保留**，只去掉标记行本身那个换行 —— 文件里写什么就是什么。
    # （用 .strip("\n") 会把结尾换行也吃掉，实测和旧 prompt 差 1 个字符）
    user = txt[j + len(_USR_MARK):]
    if user.startswith("\n"):
        user = user[1:]
    if not system or not user.strip():
        raise SystemExit("❌ %s 的 system 或 user 段是空的。" % p)

    # 占位符检查：模板里出现但 fill() 不认识的，说明是笔误，早点报出来
    known = {"n_lines", "board", "n_asr", "asr"}
    used = set(re.findall(r"\{\{(\w+)\}\}", user))
    unknown = used - known
    if unknown:
        raise SystemExit(
            "❌ %s 里有不认识的占位符 %s\n"
            "   可用的只有：%s"
            % (p, sorted(unknown), sorted(known)))
    missing = known - used - {"n_lines", "n_asr"}     # 只强求 board/asr
    if "board" not in used or "asr" not in used:
        print("  ⚠️  %s 里没有 {{board}} 或 {{asr}}，模型将拿不到内容。"
              % p, file=sys.stderr)
    return system, user


def fill(template: str, **kw) -> str:
    """把模板里的 `{{name}}` 换成 kw[name]。单花括号原样保留。"""
    def sub(m):
        k = m.group(1)
        if k not in kw:
            raise SystemExit("❌ 模板里的占位符 {{%s}} 没有提供值" % k)
        return str(kw[k])
    return re.sub(r"\{\{(\w+)\}\}", sub, template)


def build_prompt(seg: dict, asr: list[dict], template: str) -> str:
    # ⚠️ 给模型的板书必须是 TeX 呈现，但来源分两种：
    #   - 行级 OCR 的裸混排（`x_{1}为非空集合`）必须过 ocrmix_to_tex 转换，
    #     否则模型原样抄进 TeX（实测 `! Missing $ inserted.`）；
    #   - 板级 board_ocr 的 latex 字段**本来就是完整 LaTeX**（自带
    #     `\[...\]`/`$...$`），再包一层会 Bad math delimiter —— 原样给。
    _ENV_ZH = {"definition": "定义", "theorem": "定理", "lemma": "引理",
               "corollary": "推论", "proposition": "命题", "example": "例",
               "remark": "注记"}

    def _one_line(i: int, r: dict) -> str:
        body = r["text"] if r.get("is_latex") else ocrmix_to_tex(r["text"])
        env = _ENV_ZH.get(str(r.get("env") or ""))
        if not env:
            return "%d. %s" % (i, body)
        tag = "〔板书标注：%s%s〕" % (env, ("「%s」" % r["env_name"]) if r.get("env_name") else "")
        return "%d. %s %s" % (i, tag, body)

    board = "\n".join(_one_line(i, r) for i, r in enumerate(seg["lines"], 1))
    # tier1.json 已经把本节 speech 块切好了；旧行级/板级路径才按时间过滤 asr。
    rows = seg["speech"] if "speech" in seg else [
        s for s in asr if seg["t0"] <= s["start"] < seg["t1"]]
    spoken = "\n".join("[%.0fs] %s" % (s["start"], s["text"]) for s in rows)
    base = fill(template, n_lines=len(seg["lines"]), board=board,
                n_asr=len(rows), asr=spoken or "（这段时间没有语音）")
    return base + _context_block(seg)


# ═══════════════════════════════════════════════════════════════════════════
# LLM 调用（只用标准库，服务是 OpenAI 兼容接口）
# ═══════════════════════════════════════════════════════════════════════════
def _context_block(seg: dict) -> str:
    """给模型补「它在整门课里的位置」——每节独立生成时最缺的东西。

    实测症状：相邻两节各写一次「Cauchy 列的定义」、记号前后不一致
    （lim vs limsup）、节与节之间没有过渡。
    """
    parts: list[str] = []
    outline = seg.get("_outline") or []
    if outline:
        rows = []
        for o in outline:
            mark = "  ← 你现在写这一节" if o.get("id") == seg.get("label") else ""
            rows.append("%s. %s（%d 个公式 / %d 段讲解）%s"
                        % (o.get("id"), o.get("title") or "（无标题）",
                           o.get("n_formula") or 0, o.get("n_speech") or 0, mark))
        parts.append("【全课大纲】本讲共 %d 节，你只写标注的那一节，"
                     "不要重复别节已经写过的定义：\n%s" % (len(outline), "\n".join(rows)))
    ctx = []
    if seg.get("prev_title"):
        ctx.append("上一节：%s" % seg["prev_title"])
    if seg.get("next_title"):
        ctx.append("下一节：%s" % seg["next_title"])
    gap = seg.get("gap_before")
    if isinstance(gap, (int, float)) and gap > 120:
        ctx.append("与上一节间隔 %.0f 秒，中间可能换过板书" % gap)
    if ctx:
        parts.append("【上下文】" + "；".join(ctx))
    notation = seg.get("_notation") or []
    if notation:
        top = "、".join("%s×%d" % (r["cmd"], r["count"]) for r in notation[:15])
        parts.append("【本讲已用记号】%s —— 沿用同一记号，不要自造同义写法。" % top)
    parts.append("【本节收尾】正文最后另起一段写 `\\paragraph{本节小结}` 加 2~3 句概括，"
                 "讲清本节讲了什么、结论是什么，不要写废话。")
    return ("\n\n" + "\n".join(parts)) if parts else ""

def chat(api: str, model: str, system: str, user: str, *,
         max_tokens: int = 2048, temperature: float = 0.2,
         timeout: int = 900, api_key: str | None = None) -> tuple[str, dict]:
    _body = {
        "model": model,
        "messages": [{"role": "system", "content": system},
                     {"role": "user", "content": user}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "top_p": 0.9,
        "chat_template_kwargs": {"enable_thinking": False},
    }
    _headers = {"Content-Type": "application/json"}
    if api_key:
        # 云端 OpenAI 兼容端点要 Bearer；本地 llama-server 不校验，给了也无害
        _headers["Authorization"] = "Bearer " + api_key
        _body["thinking"] = {"type": "disabled"}
    # ⚠️ 云端推理模型必须关思考，否则 completion 预算全烧在思维链上、正文为空：
    #    实测 GLM-4.6（本文件 7293 字符的 prompt，max_tokens=8192）
    #      带 thinking=disabled → 21s / reasoning 0 / 正文 1083 字 ✅
    #      不带                 → 97s / reasoning 3164 / 正文被挤短甚至为空 ❌
    #    DeepSeek-V4.1-Flash 的同类参数是 chat_template_kwargs.enable_thinking，
    #    那个网关**不认**（reasoning 照样拉满），所以这里两个都给。
    body = json.dumps(_body).encode("utf-8")
    req = urllib.request.Request(
        api.rstrip("/") + "/chat/completions", data=body, headers=_headers)

    # ⚠️ 必须对 503 重试。llama-server **在加载模型期间 /health 就返回
    #    HTTP 503 + {"error":{"message":"Loading model"}}**，而加载要 20~60 秒。
    #    原来这里没有重试，于是"刚起服务就跑档2"必然崩在第一段：
    #      urllib.error.HTTPError: HTTP Error 503: Service Unavailable
    #    实测就是这么踩的（netns 断网自检里暴露出来）。
    #    顺带把连接被拒也一起重试 —— 服务还没起来的场景是同一回事。
    last = None
    for attempt in range(1, 61):          # 最多等 ~5 分钟
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                d = json.loads(r.read().decode("utf-8"))
            content = d["choices"][0]["message"]["content"]
            if content is None:
                raise RuntimeError("模型返回的 content 是 null")
            return content, d.get("usage", {})
        except urllib.error.HTTPError as e:
            last = e
            if e.code not in (503, 502, 504, 429):
                raise
            if attempt == 1:
                print("      ⏳ 服务端 %d（多半在加载模型），等待中就绪…" % e.code)
            time.sleep(5)
        except urllib.error.URLError as e:
            last = e
            if attempt == 1:
                print("      ⏳ 连不上服务端（%s），等待中就绪…" % e.reason)
            time.sleep(5)
    raise RuntimeError("等了 ~5 分钟服务端仍未就绪：%s" % last)


def _canon(cmd: str) -> str:
    """把等价的数学命令归一，免得 `\to` 和 `\rightarrow` 互相判成漏。"""
    return _MATH_ALIAS.get(cmd, cmd)


# 等价写法表：同一个意思、不同命令，不该算"漏"。
# ⚠️ 必须把每个变体都映到**同一个代表元**，不能写成 A->B、B->A 的对称表 ——
#    对称表归一化后两边永远不相等，等于没做（这是我第一版的错，靠实测才发现）。
_MATH_ALIAS = {
    r"\rightarrow": r"\to",
    r"\leq": r"\le",
    r"\geq": r"\ge",
    r"\wedge": r"\land",
    r"\vee": r"\lor",
    r"\varnothing": r"\emptyset",
    r"\subseteq": r"\subset",
}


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
    # ⚠️ 公式匹配原来是**裸子串** `m in flat`，有真假两类错：
    #    假阳：`\subset` 是 `\subseteq` 的前缀、`\in` 是 `\infty` 的前缀
    #          -> 模型写 `\subseteq` 会被当成"命中了 \subset"
    #    假阴：板书写 `\rightarrow`、模型写等价的 `\to` -> 判成"漏了"
    #    改成：① 等价命令规范化  ② 按 token 边界（而不是裸子串）匹配。
    # ⚠️ 命令必须从**原始输出** out 里抽，不能从 flat 里抽。
    #    norm() 会把空格和 $ 去掉，于是 `\subseteq Y` 变成 `\subseteqY` ——
    #    命令名和后面的字母粘成一个 token，永远匹配不上（实测就踩了这个）。
    toks = set(re.findall(r"\\[a-zA-Z]+", out))
    canon_out = {_canon(t) for t in toks}
    math_hit = [m for m in math if _canon(m) in canon_out]

    # 中文：2-gram 覆盖率
    grams: list[str] = []
    for r in seg["lines"]:
        zh = re.sub(r"[^\u4e00-\u9fff]", "", r["text"])
        grams += [zh[i:i + 2] for i in range(len(zh) - 1)]
    grams = list(dict.fromkeys(grams))
    gram_hit = [g for g in grams if g in flat]

    return {"math_hit": len(math_hit), "math_tot": len(math),
            "math_miss": [m for m in math if _canon(m) not in canon_out],
            "gram_hit": len(gram_hit), "gram_tot": len(grams),
            "gram_miss": [g for g in grams if g not in flat]}


_SEC_RE = re.compile(r"\\(section|subsection|paragraph)(\*?)\{([^{}]*)\}")


_ALIGN_ENVS = {
    "align", "align*", "aligned", "alignedat", "array", "tabular", "tabular*",
    "matrix", "pmatrix", "bmatrix", "Bmatrix", "vmatrix", "Vmatrix", "smallmatrix",
    "cases", "split", "gathered", "eqnarray", "eqnarray*", "subequations",
}


# 本地小模型常把口头禅原样留下（云端 GLM 基本为 0）。这些词在任何数学语境里
# 都不会出现，删掉不损失内容；但**必须只匹配纯文字上下文**——第一版正则写宽了，
# 实测把 `$a_n$` 整个吃掉过，所以下面每条都要求两侧是中文/标点。
_FILLER_WORDS = ("这个这个", "就是说", "我们来看", "我们先看", "大家注意", "对不对",
                 "对吧", "是吧")


_BARE_LATEX_HINT = re.compile(
    r"\\(text|textbf|quad|cdots|varepsilon|forall|exists|leq|geq|frac|dfrac|"
    r"lim|sup|inf|sum|prod|int|infty|mathbb|left|right|to)\b")
_LINE_SKIP = ("\\section", "\\subsection", "\\paragraph", "\\begin{", "\\end{",
              "%", "\\tstamp", "\\includegraphics", "\\item", "\\adjustbox",
              "\\includegraphics", "\\[", "\\]")


_MATHY = re.compile(r"[|_^=<>]")

# 只对「数学环境」内部豁免守卫：这些环境里的行是已经排好的公式
_MATH_ENVS = ("align", "align*", "aligned", "alignedat", "array", "cases", "matrix",
              "pmatrix", "bmatrix", "Bmatrix", "vmatrix", "Vmatrix", "smallmatrix",
              "equation", "equation*", "gather", "gather*", "multline", "multline*",
              "split", "tabular", "tabular*")


def _looks_bare_latex(line: str) -> bool:
    r"""这一行是不是「板书 latex 混进正文」（模型偶尔原样抄板书）。

    判据：先去掉行内数学 `$…$`，剩下部分若**还有反斜杠命令**且带数学符号
    （`|_^=<>`）或数学命令，就认定是板书碎片。
    这样「由 $\{a_n\}$ 收敛可得」这种正常句子不会被误判（数学都在 $ 里），
    而 `|a_n| \le |a_n - a_{N+1}| + …` 这种裸式子一定被抓到
    （实测它漏过一版只认 `\leq` 的判据，于是 `\le` 裸进正文报 Missing $）。
    """
    st = line.strip()
    if not st or st.startswith(_LINE_SKIP):
        return False
    if st.count("$") % 2 == 1:
        return False                     # 行内数学没闭合，先不动
    if "\\[" in st or "$$" in st or "\\]" in st:
        return False
    outside = re.sub(r"\$[^$]*\$", "", st)
    if "\\" not in outside:
        return False
    return bool(_MATHY.search(outside) or _BARE_LATEX_HINT.search(outside))


_STRAY_DELIM_LINE = re.compile(r"^\s*(?:\$\$|\\\[|\\\])\s*$")


def drop_stray_delims(t: str) -> str:
    r"""删掉**单独占一行**的 `$$` / `\[` / `\]`。

    实测模型会写：`$$` 换行 内容 换行 `$$`；一旦内容被守卫收进 adjustbox，
    那个孤立的 `$$` 就悬空了 → "Missing $ inserted"。
    """
    if not t:
        return t
    return "\n".join(ln for ln in t.split("\n") if not _STRAY_DELIM_LINE.match(ln))


_MATH_SYMS = ("varepsilon", "epsilon", "leq", "geq", "neq", "notin", "forall",
              "exists", "infty", "rightarrow", "Rightarrow", "iff", "cdots",
              "ldots", "pm", "mp", "times", "cdot", "subseteq", "subset",
              "sum", "prod", "int", "sup", "inf", "to", "in", "lim")


def _strip_scripts(t: str) -> str:
    """去掉 `_{…}` / `^{…}`：降级成纯文本后这些上下标只会留下 `$_{m}$` 碎片。"""
    for _ in range(3):                       # 处理嵌套
        new = re.sub(r"[_^]\{[^{}]*\}", "", t)
        if new == t:
            break
        t = new
    return re.sub(r"[_^](?=[A-Za-z0-9])", " ", t)


def _latex_to_plain(line: str) -> str:
    r"""把一行板书 latex 还原成可读中文（丢掉排版命令，保留文字与符号）。

    为什么不包成公式：板书行里常有裸中文（「即」「于是」），进了数学环境会被排成
    数学字体 → 大量缺字形（实测 576 个）。剩下的只是模型没消化掉的板书碎片，
    按纯文本引用最稳。

    顺序：先去掉上下标 → 拆 `\text{}` → 清 `$` → 护住符号占位符 → 清其余命令
    → 还原符号。数学符号提前用占位符保护，否则会在「清命令」那步被抹掉
    （实测 ε、∃ 凭空消失）。
    """
    t = _strip_scripts(line)
    t = re.sub(r"\\(?:text|textbf|textit|textrm|mathbf|mathrm)\{([^{}]*)\}", r"\1", t)
    t = t.replace("$", "")
    for cmd in _MATH_SYMS:
        t = re.sub(r"\\" + cmd + r"(?![A-Za-z])", "\x00" + cmd + "\x00", t)
    t = re.sub(r"\\[A-Za-z]+\*?", " ", t)
    t = t.replace("\\{", "{").replace("\\}", "}")
    t = re.sub(r"\x00([A-Za-z]+)\x00", lambda m: "$\\" + m.group(1) + "$", t)
    return re.sub(r"\s+", " ", t).strip(" {})(")


def fix_bare_latex(t: str) -> str:
    r"""丢弃混进正文的「板书 latex 碎片行」，只留一行不可见注释。

    ⑥ 的最后一道保险。模型偶尔把板书原文整段抄进正文（`\text{证：设 } \{a_n\}…`）
    或把裸式子直接写出来（`|a_n| \le …`），这两种在文本模式下都会让整篇编译挂掉
    （"Missing $ inserted"）。先后试过「包成公式」和「降级成 quote 引用」，都会和
    补录/收宽产生的 adjustbox 盒子互相嵌套（math 模式里塞文本环境 → “Command
    \item invalid in math mode”）。所以最终策略是**丢弃**：
    这些碎片本来就在 tier1.json / board_ocr 里，素材稿（`--no-llm`）也保留全量，
    成品笔记里不需要它们。

    ⚠️ 只丢「独立的板书碎片行」：数学环境/括号盒子内部、行间公式内部一律不动。
    """
    if not t:
        return t
    lines = drop_stray_delims(t).split("\n")
    out: list[str] = []
    dropped = 0
    math_depth = 0
    box_depth = 0

    def _flush() -> None:
        nonlocal dropped
        if dropped:
            out.append("%% [已省略 %d 行无法排版的板书 latex 碎片]" % dropped)
            dropped = 0

    for ln in lines:
        st = ln.strip()
        opening = any(st.startswith("\\begin{%s}" % e) for e in _MATH_ENVS)
        closing = any(st.startswith("\\end{%s}" % e) for e in _MATH_ENVS)
        in_box = box_depth > 0 or "\\adjustbox{" in ln
        if (math_depth == 0 and box_depth == 0 and not opening and not closing
                and not in_box and _looks_bare_latex(ln)):
            dropped += 1
            continue
        _flush()
        out.append(ln)
        if opening:
            math_depth += 1
        elif closing:
            math_depth = max(0, math_depth - 1)
        if "\\adjustbox{" in ln and "}}" not in ln:
            box_depth += 1
        elif box_depth and st.endswith("$}"):
            box_depth -= 1
    _flush()
    return "\n".join(out)

# 句子切分：只在中文句末标点后断（保留标点）
_SENT_SPLIT = re.compile(r"(?<=[。！？])")


def add_sentence_marks(txt: str, seg: dict, clock=None, mode: str = "copy") -> str:
    r"""给每个句子前面加一个时间戳标记 `\tsmark`（默认内部超链接）。

    时间：本节有 N 段讲稿（带真实时刻）、正文有 M 句，第 k 句对到第
    ``floor(k*N/M)`` 段讲稿的时刻——单调、稳定，用的是真实 ASR 时间。

    ⚠️ 只给**纯散文行**加：行间公式、任何环境内部（center/quote/theorem/
    adjustbox…）、注释、图、裸 latex 行一律跳过。实测在 adjustbox 数学盒子里
    插标记会报 "Command \item invalid in math mode"。
    """
    rows = [r for r in (seg.get("speech") or []) if isinstance(r.get("start"), (int, float))]
    if not rows or not txt:
        return txt
    mode = "copy" if str(mode).lower() == "copy" else "link"
    anchor = "tsline-%s" % seg.get("label")
    lines = txt.split("\n")

    def _scan(mark_sentences: bool):
        out: list[str] = []
        in_math = False
        depth = 0
        for ln in lines:
            st = ln.strip()
            opening = st.startswith("\\begin{")
            closing = st.startswith("\\end{")
            if not opening and not closing and st.endswith("\\]"):
                in_math = False
            countable = not (in_math or depth > 0 or not st
                             or st.startswith(_LINE_SKIP) or _looks_bare_latex(st))
            if countable and mark_sentences:
                parts = [x for x in _SENT_SPLIT.split(ln) if x.strip()]
                out.append(" ".join(_mark(p.strip()) for p in parts))
            else:
                out.append(ln)
            if st.startswith("\\[") or st == "$$":
                in_math = True
            if opening:
                depth += 1
            elif closing:
                depth = max(0, depth - 1)
        return out

    def _count() -> int:
        return sum(len([x for x in _SENT_SPLIT.split(ln) if x.strip()])
                   for ln in _scan(False))

    total = _count()
    if not total:
        return txt
    state = {"k": 0}

    def _mark(sentence: str) -> str:
        idx = min(len(rows) - 1, int(state["k"] * len(rows) / total))
        state["k"] += 1
        t = rows[idx]["start"]
        label = clock(t) if clock else ("%.0f" % t)
        if mode == "copy":
            return "\\tsmarkcopy{%s}{%s}" % (label, sentence)
        return "\\tsmark{%s}{%s}{%s}" % (anchor, label, sentence)

    return "\n".join(_scan(True))

def strip_fillers(t: str) -> str:
    """删掉纯口头禅（「…由定义，对吧，可得」→「…由定义，可得」）。

    两条规则，都只在纯中文上下文里生效：
    1. 孤立的口头禅（前后都是中文/标点）直接删，并把重复标点合并；
    2. 句首的引导语 + 紧跟的逗号一起删。
    调用后可以用 `$`/命令计数前后一致来验证没伤到数学。
    """
    if not t:
        return t
    out = t
    for w in _FILLER_WORDS:
        out = re.sub(r"(?<=[\u4e00-\u9fff，,；;：:])[，,]?\s*" + re.escape(w) +
                     r"\s*(?=[，。；：！？,.;、])", "", out)
        out = re.sub(r"(?:^|(?<=[。！？\n]))\s*" + re.escape(w) + r"[，,、]?\s*", "", out,
                     flags=re.M)
    out = re.sub(r"([，。；：、])\1+", r"\1", out)
    return out


def sanitize_stray_ampersands(t: str) -> str:
    r"""把**非对齐环境**里的 ``&`` 转义成 ``\&``。

    实测（GLM-4.6，data/1）：模型有时把板书里的 ``&``（本来是 ``align`` 的
    列分隔符）抄进普通段落，TeX 报 "Misplaced alignment tab character &"。
    对齐环境内部不动（那里 ``&`` 是分隔符）。
    """
    out: list[str] = []
    stack: list[str] = []
    i, n = 0, len(t or "")
    while i < n:
        if t.startswith("\\begin{", i):
            j = t.find("}", i)
            if j < 0:
                out.append(t[i:])
                break
            stack.append(t[i + 7:j])
            out.append(t[i:j + 1])
            i = j + 1
            continue
        if t.startswith("\\end{", i):
            j = t.find("}", i)
            if j < 0:
                out.append(t[i:])
                break
            env = t[i + 5:j]
            if env in stack:
                while stack and stack[-1] != env:
                    stack.pop()
                if stack:
                    stack.pop()
            out.append(t[i:j + 1])
            i = j + 1
            continue
        ch = t[i]
        if ch == "\\" and i + 1 < n:
            out.append(t[i:i + 2])          # \& / \% 这类转义原样保留
            i += 2
            continue
        if ch == "&" and not any(e in _ALIGN_ENVS for e in stack):
            out.append("\\&")
        else:
            out.append(ch)
        i += 1
    return "".join(out)


def sanitize_section_titles(t: str) -> str:
    r"""转义 ``\section{...}`` 里会炸编译的字符。

    实测（data/1，GLM-4.6）：模型把板书 OCR 的乱码抄进标题——
    ``\section{Cauchy准则21,#3B2!>E#<D(2.5?<+下极限)}``，
    ``#`` 在正文里报 "You can't use `macro parameter character #'"。
    这里只动标题参数：``#``/``%``/``&`` 直接转义，下划线在没有数学环境时转义。
    """
    def _fix(m: re.Match) -> str:
        cmd, star, body = m.group(1), m.group(2), m.group(3)
        has_math = "$" in body
        body = (body.replace("\\#", "#").replace("\\%", "%")
                    .replace("\\&", "&"))
        body = body.replace("#", "\\#").replace("%", "\\%").replace("&", "\\&")
        if not has_math:
            body = re.sub(r"(?<!\\)_", r"\\_", body)
        return "\\%s%s{%s}" % (cmd, star, body)
    return _SEC_RE.sub(_fix, t)


def strip_fences(t: str) -> str:
    r"""模型爱用 markdown 代码围栏把 LaTeX 包起来，去掉。

    ⚠️ 原来只处理"整段以 ``` 开头"的情况，实测两个边界都漏：
      ① "以下是笔记：\n```latex\n\section{…}\n```" -> 围栏原样留下
      ② "```\n…\n```\n希望有帮助"               -> 结尾 ``` 留下
    围栏行进 .tex 会直接编译失败，而 check_tex() 查不出来（只看 $/{}/环境）。
    改成：只要出现过围栏行，就取**第一个围栏行之后、最后一个围栏行之前**的内容。
    """
    t = t.strip()
    lines = t.splitlines()
    fence = [i for i, ln in enumerate(lines) if ln.strip().startswith("```")]
    if fence:
        first, last = fence[0], fence[-1]
        if last > first:
            t = "\n".join(lines[first + 1:last]).strip()
        else:                       # 只有一个围栏行，直接去掉它
            t = "\n".join(lines[:first] + lines[first + 1:]).strip()
    return t


_TEX_COMMANDS = frozenset("""
alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa
lambda mu nu xi omicron pi varpi rho varrho sigma varsigma tau upsilon phi
varphi chi psi omega Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega
frac dfrac tfrac cfrac sqrt sum prod coprod int iint iiint oint lim limsup
liminf sup inf max min det dim ker deg gcd exp log ln sin cos tan cot sec csc
arcsin arccos arctan sinh cosh tanh
to rightarrow leftarrow Rightarrow Leftarrow leftrightarrow Leftrightarrow
longrightarrow longleftarrow Longrightarrow Longleftarrow xrightarrow
xleftarrow mapsto implies iff
leq geq le ge neq ne approx sim simeq equiv cong propto
subset subseteq supset supseteq cup cap setminus emptyset varnothing
in notin ni forall exists nexists neg land lor lnot
pm mp times div cdot cdots ldots dots vdots ddots
infty partial nabla prime backslash
mathbb mathbf mathrm mathsf mathit mathcal mathfrak mathscr mathop mathrel
mathbin mathord text textbf textit textrm operatorname
hat widehat bar overline underline vec dot ddot tilde widetilde
langle rangle lfloor rfloor lceil rceil vert Vert lvert rvert lVert rVert
left right big Big bigg Bigg quad qquad hspace vspace
limits nolimits displaystyle textstyle scriptstyle
begin end item label ref eqref cite section subsection subsubsection
paragraph chapter title author date maketitle tableofcontents newpage
clearpage includegraphics caption center itemize enumerate description
equation align aligned cases pmatrix bmatrix vmatrix Vmatrix matrix array
documentclass usepackage geometry fancyhf fancyfoot newtheorem renewcommand
color textcolor fcolorbox hline cline multicolumn
because therefore triangle square angle
varlimsup varliminf
""".split())


def sanitize_llm_commands(t: str) -> str:
    r"""Repair pseudo-commands the model splices into a word.

    Local models occasionally turn "Cauchy" into ``Cau\ch{y}``; ``ch`` is
    (unloaded) mhchem and kills the compile.  Only a backslash *inside a Latin
    word* is a candidate, and a real command name is kept even there: math
    frequently writes ``C\theta`` / ``k\varepsilon``, which the old generic
    rule silently flattened to "Ctheta"/"kvarepsilon" in the PDF.  The name set
    below is a validity check, not a formatting whitelist: unknown names are
    dropped, known ones keep their backslash.
    """

    def _fix(m: re.Match) -> str:
        cmd = m.group(1)
        return ("\\" + cmd) if cmd in _TEX_COMMANDS else cmd

    return re.sub(r"(?<=[A-Za-z])\\([A-Za-z]+)", _fix, t)


def _canon_tex(s: str) -> str:
    return re.sub(r"\s+", "", s).replace("$", "").replace(r"\[", "").replace(
        r"\]", "").replace(r"\(", "").replace(r"\)", "")


def repair_missing_formulas(seg: dict, txt: str) -> tuple[str, int]:
    """LLM 漏写的板书公式做确定性补录，避免最终笔记静默丢公式。"""
    missing: list[str] = []
    body = _canon_tex(txt)
    for r in seg.get("lines", []):
        if not r.get("is_latex"):
            continue
        raw = str(r.get("text") or "").strip()
        core = _canon_tex(raw)
        if core and core not in body:
            missing.append(raw)
    if not missing:
        return txt, 0
    out = txt.rstrip() + "\n\n% [档2 公式补录：模型输出缺失以下板书公式]\n"
    skipped = 0
    for raw in missing:
        # ⚠️ 补录要过 row_tex 三级兜底（raw→sanitize→转义引用，逐条 tectonic
        # 验证）：原始 OCR latex 常把数学命令包在 \text{} 里（实测 2026-10-18：
        # 「\text{证：设 \lim\limits_{...}}」→ Missing $ inserted 整篇挂）。
        # 裸公式（如 D_f=X）没有定界符时先包 \[ \]（同档1 _fuse_block_tex
        # 的公式分支），包完能编译就原文进，编不过再降级转义引用——内容不丢
        # 且成稿必能编译。
        try:
            # 只认**行间**定界符：只有行内 `$…$` 的块原样输出会在正文里执行
            # \text{}（实测 notes_polished.tex:223 "Missing $ inserted"）。
            # 只有行内 `$…$`、没有行间定界符的，是「散文夹公式」，按散文输出：
            # 包成 \[…\] 会嵌套 $（实测 notes_polished.tex:201 Missing $ inserted）。
            # 板书 latex 的主体是 `\text{…}`/多行排版，不是散文：包成 array 行间
            # 公式再走「验证 → 收宽 → 断行」。原来这里一律按散文原样塞进正文，
            # 结果 PDF 里出现 `(2) \text{任意收敛的数列都是} Cauchy \text{列}` 这种
            # 半源码半文字的东西（实测 data/1 每节末尾都有一坨）。
            if "$" in raw and not any(x in raw for x in (r"\[", "$$")):
                rows = [ln.rstrip().rstrip("\\\\").rstrip()
                        for ln in raw.splitlines() if ln.strip()]
                if len(rows) > 1 or "\\text{" in raw or "\\begin{" in raw:
                    # 板书行里的 `$…$` 是**行内数学定界符**，包进 \[…\] 之后就变成
                    # 嵌套数学 → "Missing $ inserted"，15 条补录全被跳过。
                    # 进 array 前把它们去掉（内容本身已经是数学）。
                    rows = [re.sub(r"(?<!\\)\$", "", r) for r in rows]
                    raw = "\\[\n\\begin{array}{l}\n%s\n\\end{array}\n\\]" % (
                        " \\\\\n".join(rows))
                else:
                    # 裸 latex 碎片直接丢（包装成公式/引用都会和收宽盒子冲突）
                    if not _looks_bare_latex(raw):
                        out += fix_glyphs(raw) + "\n\n"
                    continue
                    continue
            complete = any(x in raw for x in (r"\[", "$$")) or bool(
                re.search(r"\\begin\{(equation|align|gather|multline|displaymath)\*?\}", raw))
            body = raw if complete else "\\[\n%s\n\\]" % raw
            # 不再二次 split：包成 array 后每行已经是独立行，再插 \ 会落在
            # `\end{array}` 之后（实测 "There's no line here to end"）。
            rendered = fit_width(fix_glyphs(
                row_tex({"text": body, "is_latex": True}, verify=True)))
        except Exception:                                    # noqa: BLE001
            rendered = ""
        # ⚠️ row_tex 验证不过时会**降级成转义引用块**（`\begin{quote}\texttt{…}}`
        # 加 "原码编译不过"）。那在档1 素材稿里是对的（保内容、保编译），但档2 是
        # 给人读的成品——塞一堆 latex 源码只会更难读（实测 8 个块全变成代码块）。
        # 所以成品里编不过就**跳过**，只留一行不显示的注释，到素材稿里查原文。
        if not rendered or "原码编译不过" in rendered or "\\begin{quote}" in rendered:
            out += ("% [档2 公式补录跳过：该区域原文无法编译，"
                    "请对照 notes.tex / board_ocr 查看]\n")
            skipped += 1
            continue
        out += rendered + "\n"
    if skipped:
        print(f"  ℹ️ 补录时跳过 {skipped} 个无法编译的板书公式（成品不塞 latex 源码）")
    return out, len(missing) - skipped


# ═══════════════════════════════════════════════════════════════════════════
# 组装
# ═══════════════════════════════════════════════════════════════════════════
PREAMBLE = r"""\documentclass[11pt]{ctexart}
\usepackage{amsmath,amssymb,amsthm}
\usepackage{geometry}
\usepackage{graphicx}
\usepackage{adjustbox}
\setlength{\emergencystretch}{3em}
\sloppy
\geometry{margin=2.5cm}
\usepackage{xcolor}
%(ts_macros)s
\usepackage{fancyhdr}
\pagestyle{fancy}
\fancyhf{}
\renewcommand{\headrulewidth}{0pt}
\fancyfoot[C]{\tiny\color{gray} %(provenance)s}
\newtheorem{definition}{定义}[section]
\newtheorem{theorem}{定理}[section]
\newtheorem{lemma}{引理}[section]
\newtheorem{corollary}{推论}[section]
\newtheorem{proposition}{命题}[section]
\newtheorem{example}{例}[section]
\newtheorem{remark}{注}[section]
\title{%(title)s}
\author{%(author)s}
\date{}
\begin{document}
\maketitle
"""


def load_segments(data_dir, cuts=None, merge_gap: float = 60.0):
    """载入「档1 的产物」并切成片段，返回 (segs, asr)。

    ⚠️ 重复实验脚手架（`eval/repeat_tier2.py`）**必须走这里**，不能自己再实现
       一遍。否则「冻结档1输入、只测档1→档2」就只是口头保证 —— 两边的片段
       切法（keep 过滤、cuts 过滤、gap 合并）可能悄悄分叉，测出来的就不是
       同一个东西了。

    cuts=None 时会去 data_dir 里找第一个 *.mp4 自动检测硬切点。
    """
    d = Path(data_dir)
    asr = json.loads((d / "asr.json").read_text(encoding="utf-8"))
    lines = json.loads((d / "ocr.json").read_text(encoding="utf-8"))["lines"]
    box = {}
    if (d / "lines.json").exists():
        for r in json.loads((d / "lines.json").read_text(encoding="utf-8"))["lines"]:
            box[r["id"]] = r.get("bbox_native")
    rows = []
    for r in lines:
        # 与档1（build_tex）保持一致：refine_lines 判掉的行（水印/播放器 UI/
        # 重复行）不能喂给模型。原来档1 有这句、档2 漏了。
        if not r.get("keep", True):
            continue
        r = dict(r)
        r["bbox_native"] = box.get(r["id"]) or [0, 0, 0, 0]
        rows.append(r)
    duration = float(asr.get("duration") or 0.0)

    if cuts is None:
        # 先看 cuts.json 缓存（约定与 build_tex / build_tex_boards 一致），
        # 没有才重扫全片（见 load_segments_boards 里的注释）
        cf = d / "cuts.json"
        if cf.exists():
            cuts = json.loads(cf.read_text(encoding="utf-8"))
        else:
            vid = next(d.glob("*.mp4"), None)
            cuts = (detect_cuts(vid) if vid else [])
    cuts = sorted(c for c in cuts if 1.0 < c < duration - 1.0)
    segs = assign_segments(rows, cuts, duration, gap=merge_gap)
    return segs, asr


def load_segments_boards(data_dir, cuts=None):
    """档 1 **板级版**的输入装载：boards.json + board_ocr/ → (segs, asr)。

    01 换代（整板捕获）后的新契约。板 × 片段配对键是 t_done；片段内板按
    t_done、板内区域按 (y,x)（都由 build_tex_boards.load_board_rows 保证）。
    这里只把「按板分组」摊平成 seg["lines"]——build_prompt / 覆盖率统计
    都只消费行的 text 字段，形状对齐即可。

    ⚠️ --merge-gap 在板级模式无效：相邻片段合并是行级时代「同一块板被切
    点打散」的补丁；板本身就是语义单元，不再需要。
    """
    d = Path(data_dir)
    asr = json.loads((d / "asr.json").read_text(encoding="utf-8"))
    rows, meta, skipped = load_board_rows(d)
    if skipped:
        print("  ⚠️ %d 块板没有 board_ocr 结果，已跳过：%s"
              % (len(skipped), "、".join(skipped)))
    duration = float(asr.get("duration") or 0.0)
    if cuts is None:
        # ⚠️ 先看 cuts.json 缓存（与 build_tex / build_tex_boards 同一约定）。
        #    不读缓存的话，没显式传 --cuts 就会现场重扫全片帧（data/1 要
        #    好几分钟），run.sh 第⑤步不带 --cuts 直调时直接卡死。
        cf = d / "cuts.json"
        if cf.exists():
            cuts = json.loads(cf.read_text(encoding="utf-8"))
        else:
            vid = next(d.glob("*.mp4"), None)
            cuts = (detect_cuts(vid) if vid else [])
    cuts = sorted(c for c in cuts if 1.0 < c < duration - 1.0)
    segs = assign_board_segments(meta, cuts, duration)
    by_board: dict[str, list[dict]] = {}
    for r in rows:
        by_board.setdefault(r["board"], []).append(r)
    for seg in segs:
        seg["lines"] = [r for bm in seg["boards"]
                        for r in by_board.get(bm["image"], [])]
    return segs, asr


def load_segments_tier1(path_or_doc):
    """把 fuse/tier1 的 sections 转成逐节生成用的 segs。

    path_or_doc 可以是 tier1.json 的路径，也可以已经是内存里的 dict
    （⑦ 直接从 fuse.json 调 enrich_tier1 得到，不再落中间文件）。
    """
    if isinstance(path_or_doc, dict):
        doc = path_or_doc
        label = "fuse.json"
    else:
        p = Path(path_or_doc)
        doc = json.loads(p.read_text(encoding="utf-8"))
        label = str(p)
    sections = doc.get("sections") or []
    if not sections:
        raise SystemExit("❌ %s 里没有 sections" % label)
    segs: list[dict] = []
    asr: list[dict] = []
    for sec in sections:
        lines: list[dict] = []
        speech: list[dict] = []
        figures: list[dict] = []
        for b in sec.get("blocks") or []:
            if not isinstance(b, dict):
                continue
            kind = b.get("kind")
            text = str(b.get("text") or "")
            if kind == "figure" and b.get("image"):
                # ⑥ 插进来的图：档2 不交给模型改写（改写只会丢图/改错路径），
                # 由代码在节末原样排出来。
                figures.append({"image": str(b["image"]), "text": text,
                                "t": b.get("t"), "src": b.get("src", "")})
                continue
            if kind == "speech":
                t = b.get("t")
                span = b.get("t_span") or [t, t]
                rec = {"start": float(span[0] if span[0] is not None else 0.0),
                       "end": float(span[1] if span[1] is not None else 0.0),
                       "text": text, "src": b.get("src", "")}
                speech.append(rec)
                asr.append(rec)
            elif text:
                lines.append({"text": text, "is_latex": kind == "formula",
                              "id": b.get("src", ""), "t": b.get("t"),
                              "src": b.get("src", ""),
                              # 档1 已经从板书前缀认出「定义/定理/例…」，带上它
                              # 模型才知道该用 theorem/definition 环境
                              "env": b.get("env"), "env_name": b.get("env_name")})
        segs.append({
            "label": sec.get("id", len(segs) + 1),
            "blocks": sec.get("blocks") or [],
            "prev_title": sec.get("prev_title"),
            "next_title": sec.get("next_title"),
            "gap_before": sec.get("gap_before"),
            "t0": float(sec.get("t_start") or 0.0),
            "t1": float(sec.get("t_end") or 0.0),
            "boards": sec.get("boards") or [],
            "lines": lines,
            "speech": speech,
            "figures": figures,
        })
    for seg in segs:
        seg["_outline"] = doc.get("meta", {}).get("outline") or []
        seg["_notation"] = doc.get("meta", {}).get("notation") or []
    return segs, {"segments": asr,
                  "duration": float((doc.get("meta") or {}).get("duration") or 0.0)}


def load_segments_fuse(fuse_path):
    """⑦ 的正式入口：直接吃 ⑤ 的 fuse.json（不要求先落 tier1.json）。"""
    p = Path(fuse_path)
    fuse = json.loads(p.read_text(encoding="utf-8"))
    sections = fuse.get("sections") or []
    if not sections:
        raise SystemExit("❌ %s 里没有 sections" % p)
    meta = dict(fuse.get("meta") or {})
    meta["source"] = "fuse.json"
    tier1 = enrich_tier1(sections, meta)
    segs, asr = load_segments_tier1(tier1)
    for seg, sec in zip(segs, tier1.get("sections") or []):
        seg["_section"] = sec
    return segs, asr, tier1, fuse


def _fallback_section_tex(seg: dict, verify: bool = True) -> str:
    """API 失败时的确定性兜底：本节按 fuse 的块原样排出，不丢内容。

    ``verify=True`` 会让每个公式块先用 tectonic 试编译；过不了的降级成
    转义源码。兜底路径本来就不追求排版，**整篇能编译**更重要。
    """
    sec = seg.get("_section") or {}
    title = str(sec.get("title") or ("第 %s 节" % seg.get("label")))
    parts = [r"\section{%s}" % ocrmix_to_tex(fix_glyphs(title))]
    for b in sec.get("blocks") or []:
        if not isinstance(b, dict):
            continue
        body = _fuse_block_tex(b, verify_formulas=verify)
        if body:
            parts.append(body)
    if len(parts) == 1:
        parts.append(r"\textit{\small\color{gray}（本节没有可排的内容）}")
    return "\n\n".join(parts)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="⑦ JSON to TeX：fuse.json → 带可点击时间戳的 notes.tex（调用 API）")
    ap.add_argument("data_dir")
    ap.add_argument("--out", default=None,
                    help="输出 .tex（默认 <data_dir>/notes.tex）")
    ap.add_argument("--fuse", default=None,
                    help="⑤ 的 fuse.json（默认 <data_dir>/fuse.json）")
    ap.add_argument("--tier1", default=None,
                    help="旧入口：直接读 tier1.json（默认不用）")
    ap.add_argument("--no-llm", action="store_true",
                    help="不调 API，直接用确定性构建出 notes.tex（离线/调试）")
    ap.add_argument("--api", default="http://127.0.0.1:8080/v1",
                    help="OpenAI 兼容接口的基地址")
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--api-key", default=None,
                    help="云端 Bearer key；默认读 TIER2_API_KEY / OPENAI_API_KEY"
                         "（本地 llama-server 不用给）")
    ap.add_argument("--cuts", default=None, help="旧链路：切点秒数，逗号分隔")
    ap.add_argument("--merge-gap", type=float, default=60.0)
    ap.add_argument("--boards", action="store_true",
                    help="旧链路：boards.json + board_ocr/（正常请用 fuse.json）")
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--title", default=None)
    ap.add_argument("--provenance", default=None,
                    help="覆盖 PDF 页脚的出处文字（默认自动取 git commit + 时间）")
    ap.add_argument("--prompt-file", default=str(DEFAULT_PROMPT_FILE),
                    help="prompt 文件（默认 steps/06_json_to_tex/prompts/notes.zh.txt）")
    ap.add_argument("--show-prompt", action="store_true",
                    help="只渲染并打印第一个片段的 prompt 就退出（不调模型）")
    ap.add_argument("--dry-run", action="store_true", help="只打印 prompt，不调模型")
    ap.add_argument("--compile", action="store_true",
                    help="已废弃：编译归 ⑧ tex_to_pdf（这里只提示）")
    ap.add_argument("--no-repair-formulas", action="store_true",
                    help="不补录 LLM 漏写的板书公式（默认会补）")
    ap.add_argument("--mark-mode", choices=("link", "copy"), default="copy",
                    help="句级时间戳形态：copy=点正文整句即把时间戳复制到剪贴板（默认）；"
                         "link=整句内部超链接跳到本节时间行（任何阅读器可用）")
    args = ap.parse_args(argv)
    _api_key = (args.api_key or os.environ.get("TIER2_API_KEY")
                or os.environ.get("OPENAI_API_KEY"))

    d = Path(args.data_dir)
    cuts = None
    if args.cuts:
        cuts = [float(x) for x in args.cuts.split(",") if x.strip()]

    fuse_doc = None
    tier1_doc = None
    if args.tier1:
        tier1_path = Path(args.tier1)
        segs, asr = load_segments_tier1(tier1_path)
        tier1_doc = json.loads(tier1_path.read_text(encoding="utf-8"))
        print("输入   : %s（tier1.json，旧入口）" % tier1_path)
    else:
        fuse_path = Path(args.fuse) if args.fuse else (d / "fuse.json")
        if fuse_path.exists() and not args.boards:
            segs, asr, tier1_doc, fuse_doc = load_segments_fuse(fuse_path)
            # 中间快照：07 的调试/评测仍可以看 tier1.json，但**不再是必需输入**
            (d / "tier1.json").write_text(
                json.dumps(tier1_doc, ensure_ascii=False, indent=2), encoding="utf-8")
            print("输入   : %s（⑤ 互证成品）" % fuse_path)
        elif args.boards:
            segs, asr = load_segments_boards(args.data_dir, cuts=cuts)
            print("输入   : 旧板级路径（boards.json + board_ocr/）")
        else:
            print("  ❌ 找不到 fuse.json：%s（先跑 05_refine）" % fuse_path,
                  file=sys.stderr)
            return 2

    title = args.title or "高等数学讲义（%s）" % d.name
    title = ocrmix_to_tex(title)
    out = Path(args.out) if args.out else (d / "notes.tex")

    # --no-llm：完全确定性出稿（不需要 8080）。时间戳同样可点。
    if args.no_llm:
        if fuse_doc is None:
            print("  ❌ --no-llm 需要 fuse.json（旧 tier1/board 路径不含原文块）",
                  file=sys.stderr)
            return 2
        src = build_document_fuse(fuse_doc, title,
                                  provenance=provenance_line(args.provenance),
                                  verify_formulas=True)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(src, encoding="utf-8")
        print("  ✅ 确定性出稿（未调 API）：%s (%d 行)" % (out, len(src.splitlines())))
        print("  下一步：python steps/07_tex_to_pdf/tex_to_pdf.py %s" % out)
        return 0

    system, user_template = load_prompt(args.prompt_file)
    print("=" * 70)
    print("⑦ JSON to TeX：%d 节 -> %s" % (len(segs), args.api))
    print("prompt : %s" % args.prompt_file)
    print("         system %d 字 / user 模板 %d 字"
          % (len(system), len(user_template)))
    print("=" * 70)
    raw_dir = d / "llm_raw"
    raw_dir.mkdir(exist_ok=True)

    if args.show_prompt:
        seg = segs[0]
        print("─" * 70)
        print("片段 %d  t=%.0f--%.0fs  (%d 行板书)"
              % (seg["label"], seg["t0"], seg["t1"], len(seg["lines"])))
        print("─" * 70)
        print("▼ SYSTEM")
        print(system)
        print("▼ USER")
        print(build_prompt(seg, asr["segments"], user_template))
        print("─" * 70)
        print("（--show-prompt：只渲染，没调模型。共 %d 个片段，"
              "用 --dry-run 可以看全部）" % len(segs))
        return 0

    bodies: list[tuple[dict, str]] = []
    empty_segs: list[int] = []
    for seg in segs:
        prompt = build_prompt(seg, asr["segments"], user_template)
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
        try:
            txt, usage = chat(args.api, args.model, system, prompt,
                              max_tokens=args.max_tokens,
                              temperature=args.temperature,
                              api_key=_api_key)
        except Exception as exc:                       # noqa: BLE001
            print("      ❌ API 失败：%s；本节改用确定性兜底" % exc)
            bodies.append((seg, _fallback_section_tex(seg)))
            continue
        txt = strip_fences(txt)
        txt = sanitize_llm_commands(txt)
        txt = sanitize_section_titles(txt)
        # 字形替换 → 转义游离 & → 删口头禅尾巴 → 裸 latex 行收成公式块
        txt = fix_bare_latex(strip_fillers(
            sanitize_stray_ampersands(fix_glyphs(txt))))
        if seg.get("figures"):
            _parts = []
            for _g in seg["figures"]:
                _cap = ocrmix_to_tex(_g.get("text") or "")
                _t = _g.get("t")
                if isinstance(_t, (int, float)):
                    _cap = (_cap + " " + tstamp(
                        fmt_clock(_t),
                        "图 · %s · %s" % (fmt_span(_t, _t), _g.get("src") or "figure")))
                _parts.append("\\begin{center}")
                _parts.append(
                    "\\includegraphics[width=.78\\linewidth,"
                    "height=.42\\textheight,keepaspectratio]{%s}" % _g["image"])
                if _cap:
                    _parts.append("\\\\[2pt]{\\small %s}" % _cap)
                _parts.append("\\end{center}")
            txt = (txt.rstrip() + "\n\n" + "\n".join(_parts)).strip()
        if not txt.strip():
            print("      ❌ 片段 %d 返回空内容（模型拒答或接口异常），"
                  "本节改用确定性兜底" % seg["label"])
            bodies.append((seg, _fallback_section_tex(seg)))
            empty_segs.append(seg["label"])
            continue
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
        if not args.no_repair_formulas:
            txt, n_rep = repair_missing_formulas(seg, txt)
            if n_rep:
                print("     公式补录 %d 条（确定性，防止最终笔记丢公式）" % n_rep)
            # 补录附在节末的板书原文也可能是裸 latex → 再过一遍守卫
            txt = fix_bare_latex(txt)
        # 一句一个时间戳（默认内部超链接；MARK_MODE=copy 则复制到剪贴板）
        txt = add_sentence_marks(txt, seg, fmt_clock, args.mark_mode)
        bodies.append((seg, txt))

    if empty_segs:
        print("\n  ⚠️ 有 %d 个片段输出为空：%s（已用确定性兜底）"
              % (len(empty_segs), empty_segs))

    if args.dry_run:
        return 0

    L = [PREAMBLE % {"title": title,
                     "author": "(7) JSON to TeX：%s 生成" % args.model,   # 圈号字体里无字形
                     "provenance": provenance_line(args.provenance),
                     "ts_macros": TS_MACROS}]
    L.append(r"\noindent\colorbox{yellow!20}{\parbox{\dimexpr\linewidth-2\fboxsep}{"
             r"\small\textbf{时间戳用法：}蓝色时间标签点一下，会在原处展开"
             r"精确秒数、来源 id 与时间质量；再点一下收起。}}")
    L.append("")
    for seg, body in bodies:
        sec = seg.get("_section") or {}
        _chip = section_time_line(sec) if sec else ""
        if _chip:
            L.append(_chip)


        L.append(body)
        L.append("")
        _anchors = block_anchor_line(sec) if sec else ""
        if _anchors:
            L.append(_anchors)
            L.append("")
    L.append(r"\end{document}")
    src = "\n".join(L) + "\n"
    out.parent.mkdir(parents=True, exist_ok=True)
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
        print("  ⚠️ --compile 已废弃：编译请走 ⑧ tex_to_pdf")
    print("  下一步：python steps/07_tex_to_pdf/tex_to_pdf.py %s" % out)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
