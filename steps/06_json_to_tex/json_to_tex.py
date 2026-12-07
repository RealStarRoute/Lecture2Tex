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
    _esc_text, assign_segments, check_tex, detect_cuts, ocrmix_to_tex, provenance_line,
)
from build_tex_boards import (  # noqa: E402
    TS_MACROS, _fuse_block_tex, assign_board_segments, block_anchor_line,
    build_document_fuse, enrich_tier1, fit_width, fix_glyphs, fmt_clock,
    fmt_span, load_board_rows, row_tex, section_time_line, split_long_rows,
    tstamp,
)
from plan import replan as replan_sections  # noqa: E402
import tex_commands as TC  # noqa: E402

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
    figs = seg.get("figures") or []
    if figs:
        rows = []
        for k, g in enumerate(figs, 1):
            row = "%%%%FIG%d%%%%  → 图 %s：%s" % (k, g.get("_n", k), g.get("text") or "板书手绘图")
            if g.get("anchor_text"):
                row += "（画在这行旁边：%s）" % g["anchor_text"]
            rows.append(row)
        parts.append("【插图】本节有 %d 幅老师手绘的图，由程序排版。请在正文里**最合适的位置**"
                     "（一般是它所配的那道例题/那句话之后）单独一行写下占位符，每个恰好一次；"
                     "正文请写「如下图所示」，不要自编「图 N」编号（程序会自动统一编号），"
                     "也不要自己写 \\includegraphics 或凭想象描述图里没说明的细节：\n%s" % (len(figs), "\n".join(rows)))
    parts.append("【本节收尾】正文最后另起一段写 `\\paragraph{本节小结}` 加 2~3 句概括，"
                 "讲清本节讲了什么、结论是什么，不要写废话。")
    feedback = seg.get("_feedback")
    if feedback:
        parts.append(feedback)
    return ("\n\n" + "\n".join(parts)) if parts else ""


def apply_feedback(segs: list[dict], feedback: dict, err_lines) -> tuple[int, set, bool]:
    """把报告反馈写进 segment 的 ``_feedback``；返回 (命中节数, 待改标题, 是否全局兜底)。

    报告里的 ``tex_line`` 是对**上一稿**说的，所以先用报告记下的节表
    （行号 → 标题）换算成「哪几节要改」。但重分节/写稿换了标题时可能**一节都
    对不上** —— 那种情况下绝不能把反馈丢掉（否则「按报告重写」等于空跑），
    改为给每一节都附上带位置的全局反馈，并说明行号可能已漂移。
    """
    titles = feedback.get("titles") or []
    hit: set = set()
    for ln in err_lines:
        cur = ""
        for t in titles:
            if int(t.get("line") or 0) <= ln:
                cur = str(t.get("title") or "")
            else:
                break
        if cur:
            hit.add(re.sub(r"\s+", "", cur))

    for seg in segs:
        sec = seg.get("_section") or {}
        key = re.sub(r"\s+", "", str(sec.get("title") or ""))
        if not hit or key in hit:
            seg["_feedback"] = feedback["summary"]

    fed = sum(1 for sg in segs if sg.get("_feedback"))
    used_global = False
    if hit and fed == 0 and segs:
        glob = ("【上一稿经校验发现以下**已确认错误**（行号按上一稿，可能已变化，"
                "请按引文定位到本节对应内容）】" + feedback["summary"])
        for seg in segs:
            seg["_feedback"] = glob
        fed, used_global = len(segs), True
    return fed, hit, used_global


def load_feedback(path) -> dict:
    r"""读 ⑥b 内容校验报告，生成「按报告重写」的提示块。

    只接受**已确认错误**（``confirmed_errors``）：解析失败、格式不支持、
    证据不足的疑点不在这里出现，也就不会引导模型改稿。返回
    ``{"summary": str, "by_section": {section_line: str}, "n": int,
       "notes_sha256": str}``；报告不存在/不可用/没有确认错误时返回空 dict
    （调用方据此**不重写**）。
    """
    if not path:
        return {}
    p = Path(path)
    if not p.is_file():
        return {}
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        print("  ⚠️ 校验报告读不动（%s），按「无确认错误」处理：不重写" % p)
        return {}
    errs = [e for e in (doc.get("confirmed_errors") or [])
            if isinstance(e, dict) and e.get("confirmed", True)]
    if not errs:
        return {}

    def _clock(t):
        return fmt_clock(t) if isinstance(t, (int, float)) else ""

    lines: list[str] = []
    for i, e in enumerate(errs[:20], 1):
        ev = e.get("evidence") or {}
        rows = ["%d) 第 %s 行" % (i, e.get("tex_line"))]
        if e.get("section"):
            rows.append("（%s）" % e["section"])
        rows.append("：%s" % (e.get("reason") or e.get("kind") or "确认错误"))
        lines.append("".join(rows))
        lines.append("   原文：%s" % str(e.get("quote") or "")[:200])
        if e.get("counterexample"):
            lines.append("   复核：%s" % str(e["counterexample"])[:200])
        if ev.get("src"):
            when = (" @%s" % ev["clock"]) if ev.get("clock") else (
                " @%.0fs" % ev["t"] if isinstance(ev.get("t"), (int, float)) else "")
            lines.append("   依据：%s%s" % (ev["src"], when))
            if ev.get("excerpt"):
                lines.append("   来源原文：%s" % str(ev["excerpt"])[:160])
    summary = (
        "【上一稿经校验发现以下**已确认错误**，请在本节重写时改正】\n"
        + "\n".join(lines)
        + "\n改正要求：只改与上述错误相关的公式/条件/表述，其余结构照常；"
          "不要因为报告里没提到就改动其他内容；不要引用行号或讨论校验过程，"
          "正文里不要出现「报告」「第 N 行」这类字样。")
    return {"summary": summary, "n": len(errs),
            "titles": list((doc.get("notes") or {}).get("sections") or []),
            "notes_sha256": str((doc.get("notes") or {}).get("sha256") or "")}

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
    reasoning_effort = os.environ.get("TIER2_REASONING_EFFORT")
    if reasoning_effort:
        _body.pop("chat_template_kwargs", None)
        _body.pop("thinking", None)
        _body["reasoning_effort"] = reasoning_effort
    body = json.dumps(_body).encode("utf-8")
    req = urllib.request.Request(
        api.rstrip("/") + "/chat/completions", data=body, headers=_headers)

    # ⚠️ 必须对 503 重试。llama-server **在加载模型期间 /health 就返回
    #    HTTP 503 + {"error":{"message":"Loading model"}}**，而加载要 20~60 秒。
    #    原来这里没有重试，于是"刚起服务就跑档2"必然崩在第一段：
    #      urllib.error.HTTPError: HTTP Error 503: Service Unavailable
    #    实测就是这么踩的（netns 断网自检里暴露出来）。
    #    顺带把连接被拒也一起重试 —— 服务还没起来的场景是同一回事。
    def _rec_tex_usage(usage_obj: dict, *, latency_ms: int | None = None,
                       status: str = "ok", http_status: int | None = 200, error: str = "") -> None:
        try:
            ocr_dir = str(ROOT / "steps" / "03_ocr")
            if ocr_dir not in sys.path:
                sys.path.insert(0, ocr_dir)
            from api_base import is_real_api_key, record_api_usage
            record_api_usage(
                api, model, usage_obj, "6/7 JSON→TeX",
                latency_ms=latency_ms, status=status, http_status=http_status, error=error,
                has_api_key=is_real_api_key(api_key),
            )
        except Exception:
            pass

    last = None
    for attempt in range(1, 61):          # 最多等 ~5 分钟
        t0 = time.monotonic()
        try:
            with urllib.request.urlopen(req, timeout=timeout) as r:
                d = json.loads(r.read().decode("utf-8"))
            latency_ms = int((time.monotonic() - t0) * 1000)
            u = d.get("usage") if isinstance(d, dict) and isinstance(d.get("usage"), dict) else {}
            try:
                content = d["choices"][0]["message"]["content"]
            except (KeyError, IndexError, TypeError) as exc:
                _rec_tex_usage(u, latency_ms=latency_ms, status="error", http_status=200,
                               error=f"返回结构异常: {exc}"[:300])
                raise
            if content is None:
                _rec_tex_usage(u, latency_ms=latency_ms, status="error", http_status=200,
                               error="模型返回的 content 是 null")
                raise RuntimeError("模型返回的 content 是 null")
            _rec_tex_usage(u, latency_ms=latency_ms, status="ok", http_status=200)
            return content, u
        except urllib.error.HTTPError as e:
            last = e
            if e.code not in (503, 502, 504, 429):
                _rec_tex_usage({}, latency_ms=int((time.monotonic() - t0) * 1000),
                               status="error", http_status=e.code, error=str(e)[:300])
                raise
            if attempt == 1:
                print("      ⏳ 服务端 %d（多半在加载模型），等待中就绪…" % e.code)
            time.sleep(5)
        except urllib.error.URLError as e:
            last = e
            if attempt == 1:
                print("      ⏳ 连不上服务端（%s），等待中就绪…" % e.reason)
            time.sleep(5)
    _rec_tex_usage({}, status="error", http_status=getattr(last, "code", None),
                   error=f"等了 ~5 分钟服务端仍未就绪：{last}"[:300])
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
    # 正文里的文本命令是合法的（「定义它的\\textbf{部分和}为…」被当碎片丢过）
    outside = re.sub(r"\\(?:textbf|emph|textit|underline|ref|eqref|cite)\{[^{}$\\]*\}",
                     "", outside)
    if "\\" not in outside:
        return False
    return bool(_MATHY.search(outside) or _BARE_LATEX_HINT.search(outside))


_STRAY_DELIM_LINE = re.compile(r"^\s*(?:\$\$|\\\[|\\\])\s*$")


def display_math_mask(lines: list[str]) -> list[bool]:
    r"""逐行标出「属于行间公式」的行（含定界符行本身）。

    认 ``\[ … \]`` 与 ``$$ … $$``，单行或跨多行都认；没配上对的定界符**不算**
    （留给 drop_stray_delims 删）。模型写行间公式最自然的格式就是定界符各占一行：

        \[
        |a_m-a_n|<1.
        \]

    原来的守卫把单独成行的 ``\[``/``\]`` 一律当「悬空定界符」删掉，公式本体
    变成裸行，再被当成「板书 latex 碎片」丢弃或直接编译报错——data/1 用
    DeepSeek-V4.1-Flash 写的「Cauchy 列必有界」证明 5 个行间公式全军覆没
    （2026-10-28 实测，⑦ autoheal 随后还把节标题注释掉了）。
    """
    mask = [False] * len(lines)
    i = 0
    n = len(lines)
    while i < n:
        st = lines[i].strip()
        opener = None
        if st.startswith("\\["):
            opener, closer = "\\[", "\\]"
        elif st.startswith("$$"):
            opener, closer = "$$", "$$"
        if opener is None:
            i += 1
            continue
        rest = st[len(opener):]
        if closer in rest:                       # 单行 \[ … \]
            mask[i] = True
            i += 1
            continue
        j = i + 1
        while j < n and closer not in lines[j]:
            # 中途撞上节标题/证明边界：说明开定界符是悬空的，不是一对
            if lines[j].lstrip().startswith(("\\section", "\\begin{proof}",
                                             "\\end{proof}", "\\paragraph")):
                break
            j += 1
        if j < n and closer in lines[j] and not lines[j].lstrip().startswith(
                ("\\section", "\\paragraph")):
            for k in range(i, j + 1):
                mask[k] = True
            i = j + 1
        else:
            i += 1                               # 悬空的开定界符：不标
    return mask


def drop_stray_delims(t: str) -> str:
    r"""删掉**没配上对**、单独占一行的 `$$` / `\[` / `\]`。

    实测模型会写：`$$` 换行 内容 换行 `$$`；一旦内容被守卫收进 adjustbox，
    那个孤立的 `$$` 就悬空了 → "Missing $ inserted"。配成对的行间公式
    （display_math_mask）原样保留。
    """
    if not t:
        return t
    lines = t.split("\n")
    mask = display_math_mask(lines)
    return "\n".join(ln for ln, m in zip(lines, mask)
                     if m or not _STRAY_DELIM_LINE.match(ln))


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


def split_glued_inline_math(t: str) -> str:
    r"""``$a$$b$``（两个行内公式首尾相接）→ ``$a$ $b$``。

    模型偶尔省掉两段行内公式之间的空格，TeX 把中间的 ``$$`` 读成行间公式的开头，
    后面整篇定界符错位；⑦ 自动修复逐行注释，最后连 ``\end{document}`` 都注释掉
    （data/5 实测：「设 $g(x) = 2x^2$$g$ 是…」整篇编译失败）。
    逐行扫描：行内公式开着时遇到 ``$$`` 才是「关 + 开」；不在行内公式里的 ``$$``
    是真正的行间公式定界符，原样保留。
    """
    out_lines = []
    for line in t.split("\n"):
        if "$$" not in line:
            out_lines.append(line)
            continue
        buf, i, inline, display = [], 0, False, False
        while i < len(line):
            c = line[i]
            if c == "\\" and i + 1 < len(line):
                buf.append(line[i:i + 2]); i += 2
                continue
            if line.startswith("$$", i):
                if inline:
                    buf.append("$ $")            # 关上一个、开下一个
                else:
                    display = not display
                    buf.append("$$")
                i += 2
                continue
            if c == "$" and not display:
                inline = not inline
            buf.append(c); i += 1
        out_lines.append("".join(buf))
    return "\n".join(out_lines)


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
    in_display = display_math_mask(lines)
    out: list[str] = []
    dropped = 0
    math_depth = 0
    box_depth = 0

    def _flush() -> None:
        nonlocal dropped
        if dropped:
            out.append("%% [已省略 %d 行无法排版的板书 latex 碎片]" % dropped)
            dropped = 0

    for ln, disp in zip(lines, in_display):
        st = ln.strip()
        opening = any(st.startswith("\\begin{%s}" % e) for e in _MATH_ENVS)
        closing = any(st.startswith("\\end{%s}" % e) for e in _MATH_ENVS)
        in_box = box_depth > 0 or "\\adjustbox{" in ln
        if (not disp and math_depth == 0 and box_depth == 0 and not opening
                and not closing and not in_box and _looks_bare_latex(ln)):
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

    in_display = display_math_mask(lines)

    counted = {"n": 0}

    def _scan(mark_sentences: bool):
        out: list[str] = []
        depth = 0
        for ln, disp in zip(lines, in_display):
            st = ln.strip()
            countable = not (disp or depth > 0 or not st or st.startswith("$$")
                             or st.startswith(_LINE_SKIP) or _looks_bare_latex(st))
            if countable:
                parts = [x for x in _SENT_SPLIT.split(ln) if x.strip()]
                counted["n"] += len(parts)
            if countable and mark_sentences:
                out.append(" ".join(_mark(p.strip()) for p in parts))
            else:
                out.append(ln)
            for action in re.findall(r"\\(begin|end)\{[^}]+\}", ln):
                depth = max(0, depth + (1 if action == "begin" else -1))
        return out

    # 分母只数会被打标记的句子（原来把公式行、环境内部也数进去，
    # 时间被压到本节前半段：data/1 实测整节标记全是同一个时刻）
    _scan(False)
    total = counted["n"]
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
        # 「也就是说 / 这就是说」是书面语，不是口头禅：只删光秃秃的「就是说」
        # （data/1 实测「也就是说，级数的收敛性…」被删成「也，级数的收敛性…」）
        guard = r"(?<![也这那])" if w == "就是说" else ""
        out = re.sub(r"(?<=[\u4e00-\u9fff，,；;：:])[，,]?\s*" + guard + re.escape(w) +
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


_TEXT_CMD_IN_MATH = frozenset({
    "text", "textrm", "textbf", "textit", "textsf", "texttt", "textup",
    "mbox", "hbox", "operatorname", "tag", "intertext", "shortintertext",
})
_CJK_CHAR_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_CJK_RUN_CHAR_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff\u3000-\u303f\uff00-\uffef]")


def wrap_cjk_in_math(t: str) -> str:
    r"""把数学模式里裸露的中文字符自动包进 ``\text{...}``。

    实测（data/10/1 第 10 节「纠错码」）：模型偶尔写出 ``$\{信息\}$`` 或
    ``\{信息\} \xrightarrow{\ \text{编码}\ } \{码字\}``，XeLaTeX 在数学字体
    ``lmroman10-regular`` 下找不到汉字字形（``Missing character: There is no 信``），
    导致整节排版验证失败退回冗长兜底。已有 ``\text{...}`` / ``\mbox{...}``
    包裹的中文原样不动。
    """
    if not t or not _CJK_CHAR_RE.search(t):
        return t
    out: list[str] = []
    # 栈元素：("text", None) | ("text_brace", brace_depth) | ("math", closer)
    stack: list[list] = [["text", None]]
    i, n = 0, len(t)
    while i < n:
        mode, param = stack[-1]
        ch = t[i]

        # 注释行原样跳过（不破坏 % 后内容）
        if ch == "%":
            nl = t.find("\n", i)
            if nl < 0:
                out.append(t[i:])
                break
            out.append(t[i:nl + 1])
            i = nl + 1
            continue

        if mode in ("text", "text_brace"):
            if ch == "\\" and i + 1 < n:
                nxt = t[i + 1]
                if nxt == "[":
                    stack.append(["math", r"\]"])
                    out.append(r"\[")
                    i += 2
                    continue
                if t.startswith("\\begin{", i):
                    j = t.find("}", i + 7)
                    if j > 0:
                        env = t[i + 7:j]
                        if env in _MATH_ENVS:
                            stack.append(["math", f"\\end{{{env}}}"])
                        out.append(t[i:j + 1])
                        i = j + 1
                        continue
                out.append(t[i:i + 2])
                i += 2
                continue
            if mode == "text_brace":
                if ch == "{":
                    stack[-1][1] += 1
                    out.append(ch)
                    i += 1
                    continue
                if ch == "}":
                    stack[-1][1] -= 1
                    out.append(ch)
                    if stack[-1][1] <= 0:
                        stack.pop()
                    i += 1
                    continue
            if t.startswith("$$", i):
                stack.append(["math", "$$"])
                out.append("$$")
                i += 2
                continue
            if ch == "$":
                stack.append(["math", "$"])
                out.append("$")
                i += 1
                continue
            out.append(ch)
            i += 1
            continue

        # mode == "math"
        if param == "$$" and t.startswith("$$", i):
            stack.pop()
            out.append("$$")
            i += 2
            continue
        if param == "$" and ch == "$":
            stack.pop()
            out.append("$")
            i += 1
            continue
        if isinstance(param, str) and param.startswith("\\") and t.startswith(param, i):
            stack.pop()
            out.append(param)
            i += len(param)
            continue
        if ch == "\\" and i + 1 < n:
            m_cmd = re.match(r"\\([A-Za-z]+)(\*?)\s*\{", t[i:])
            if m_cmd and m_cmd.group(1) in _TEXT_CMD_IN_MATH:
                tok = m_cmd.group(0)
                out.append(tok)
                stack.append(["text_brace", 1])
                i += len(tok)
                continue
            if t.startswith("\\begin{", i):
                j = t.find("}", i + 7)
                if j > 0:
                    env = t[i + 7:j]
                    if env in _MATH_ENVS:
                        stack.append(["math", f"\\end{{{env}}}"])
                    out.append(t[i:j + 1])
                    i = j + 1
                    continue
            out.append(t[i:i + 2])
            i += 2
            continue
        if _CJK_CHAR_RE.match(ch):
            j = i + 1
            while j < n and (_CJK_RUN_CHAR_RE.match(t[j]) or (t[j] == " " and j + 1 < n and _CJK_CHAR_RE.match(t[j + 1]))):
                j += 1
            run = t[i:j]
            prev = out[-1][-1] if out and out[-1] else ""
            if prev in ("_", "^"):
                out.append("{\\text{" + run + "}}")
            else:
                out.append("\\text{" + run + "}")
            i = j
            continue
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


_HEADING_RE = re.compile(r"\\section\*?\{(?:[^{}]|\{[^{}]*\})*\}[^\n]*\n?")


def place_after_heading(body: str, line: str) -> str:
    """把 ``line`` 插到本节第一个 ``\\section{…}`` 之后；没有标题（封面节）就放最前。"""
    m = _HEADING_RE.search(body)
    if not m:
        return line + "\n" + body
    head = body[:m.end()].rstrip("\n")
    return head + "\n" + line + "\n" + body[m.end():].lstrip("\n")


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


#: 结构 / 版式 / 非数学命令：出现在反斜杠后面就是真命令，同样要保留反斜杠。
#: （数学符号命令见 :mod:`tex_commands` 的分族表；这里只放不属于「数学命令」
#:   的那些，避免把 `\section` `\begin` 这类当成伪命令删掉。）
_TEX_STRUCT_COMMANDS = frozenset("""
begin end item label ref eqref cite section subsection subsubsection
paragraph chapter title author date maketitle tableofcontents newpage
clearpage includegraphics caption center itemize enumerate description
equation align aligned cases pmatrix bmatrix vmatrix Vmatrix matrix array
documentclass usepackage geometry fancyhf fancyfoot newtheorem renewcommand
color textcolor fcolorbox hline cline multicolumn
mathbb mathbf mathrm mathsf mathit mathcal mathfrak mathscr mathop mathrel
mathbin mathord text textbf textit textrm operatorname
left right big Big bigg Bigg bigl bigr Bigl Bigr biggl biggr Biggl Biggr bigm Bigm biggm Biggm
quad qquad hspace vspace angle triangle prime backslash square
scriptstyle varlimsup varliminf
""".split())

#: 判据只问一件事：这个命令名在 TeX/amsmath 里**真实存在**吗？
#: 存在 → 保留反斜杠；不存在（`ch`、`xto`）→ 是模型拼出来的伪命令，删。
_TEX_COMMANDS = _TEX_STRUCT_COMMANDS | TC.STANDARD_MATH_COMMANDS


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
        if m.group(1) is None:                 # 一个完整的命令名，原样保留
            return m.group(0)
        word, cmd = m.group(1), m.group(2)
        return word + (("\\" + cmd) if cmd in _TEX_COMMANDS else cmd)

    # 先整段吃掉 \命令名：旧写法只看「反斜杠前是字母」，把 \subseteq\bigcup 里
    # subseteq 的 q 当成普通单词，删成 \subseteqbigcup（data/2 整课实测，⑦ autoheal 掉一行公式）
    return re.sub(r"\\[A-Za-z]+|([A-Za-z]+)\\([A-Za-z]+)", _fix, t)


_CANON_DROP = re.compile(
    r"\\(?:quad|qquad|left|right|limits|displaystyle|textstyle|[,;:!]|big|Big)(?![A-Za-z])")
_CANON_SYN = ((r"\leqslant", r"\le"), (r"\leq", r"\le"), (r"\geqslant", r"\ge"),
              (r"\geq", r"\ge"), (r"\ldots", r"\cdots"), (r"\dots", r"\cdots"),
              (r"\rightarrow", r"\to"), (r"\dfrac", r"\frac"), (r"\tfrac", r"\frac"))


def _canon_tex(s: str) -> str:
    """比较「这条公式模型写了没有」用的骨架。

    只去定界符和空白不够：模型把板书的 ``|a_n| \\leq M, \\forall n\\geq 1`` 写成
    ``|a_n|\\leq M,\\quad \\forall n\\geq 1.``，就被判成「漏了」再补录一遍
    （data/1 实测本节小结后面挂着一行重复公式）。
    """
    # 先换同义命令、去排版命令，再去空白：反过来 `\\leq M` 会粘成 `\\leqM`
    s = _CANON_DROP.sub("", s)
    for a, b in _CANON_SYN:
        s = re.sub(re.escape(a) + r"(?![A-Za-z])", b.replace("\\", "\\\\"), s)
    s = re.sub(r"\s+", "", s)
    for a in (r"\[", r"\]", r"\(", r"\)", "$", "{", "}"):
        s = s.replace(a, "")
    return s.strip(".,;:，。；：")


def _is_prose_block(raw: str) -> bool:
    """整段文字（多行 \\text{…} 或 verbatim 包着的整板转写）不是「公式」，不补录。

    旧格式的整板 OCR 一块就是半块板（data/2：五行 \\text 拼成一个 array），
    补录会把整段原文用小字号贴在节末，跟模型写好的正文重复。
    """
    if "\\begin{verbatim}" in raw:
        return True
    n_text = raw.count("\\text")
    return n_text >= 3 or (n_text >= 2 and raw.count("\n") >= 2)



def wrap_bare_math_environments(text: str) -> str:
    """Supply display delimiters for standalone matrices emitted outside math."""
    lines = text.split("\n")
    displays = display_math_mask(lines)
    environment_depth = 0
    wrapping = False
    output = []
    nested_math = {"matrix", "pmatrix", "bmatrix", "Bmatrix", "vmatrix",
                   "Vmatrix", "smallmatrix", "cases", "aligned", "array"}
    for line, display in zip(lines, displays):
        opening = re.match(r"\s*\\begin\{([^}]+)\}", line)
        if (opening and opening.group(1) in nested_math
                and environment_depth == 0 and not display):
            output.append(r"\[")
            wrapping = True
        output.append(line)
        for action, environment in re.findall(r"\\(begin|end)\{([^}]+)\}", line):
            if environment in _MATH_ENVS:
                environment_depth = max(
                    0, environment_depth + (1 if action == "begin" else -1))
        if wrapping and environment_depth == 0:
            output.append(r"\]")
            wrapping = False
    return "\n".join(output)

def normalize_dollar_displays(text: str) -> str:
    """Use amsmath display delimiters so equation tags remain valid."""
    pattern = r"(?ms)^[ \t]*\$\$(.*?)\$\$[ \t]*$"
    return re.sub(pattern, lambda match: r"\[" + match.group(1) + r"\]", text)


def balance_statement_environments(text: str) -> str:
    """Repair mismatched theorem/proof closings without dropping content."""
    stack: list[str] = []
    pattern = re.compile(
        r"\\(begin|end)\{(proof|example|proposition|theorem|lemma|corollary|definition|remark)\}"
    )

    def replace(match: re.Match) -> str:
        action, name = match.groups()
        if action == "begin":
            stack.append(name)
            return match.group(0)
        if not stack:
            return ""
        if name not in stack:
            return r"\end{" + stack.pop() + "}"
        closing = []
        while stack[-1] != name:
            closing.append(r"\end{" + stack.pop() + "}")
        stack.pop()
        return "".join(closing) + match.group(0)

    text = pattern.sub(replace, text)
    closing = "".join(r"\end{" + name + "}" for name in reversed(stack))
    if closing and r"\end{document}" in text:
        return text.replace(r"\end{document}", closing + "\n" + r"\end{document}")
    return text + closing


_PREFIX_STRIP_RE = re.compile(
    r"^\s*(?:(?:\([ivxIVX0-9]+\)|（[0-9一二三四五六七八九十]+）|[①-⑩]|[0-9]+[\.、])\s*|"
    r"\\(?:long)?(?:right|left)arrow\s*|\\Rightarrow\s*|(?:s\.?\s*t\.?\s+))+",
    re.I,
)
_SUFFIX_STRIP_RE = re.compile(r"(?:\s*\\(?:long)?(?:left|right)arrow|\s*\\Leftarrow)+\s*$")
_MATH_TOKEN_RE = re.compile(
    r"\\mathbb\{[A-Za-z]\}(?:_\{[^}]+\}|_[A-Za-z0-9])?|"
    r"\\[A-Za-z]+|[A-Za-z]_\{[^}]+\}|[A-Za-z]_[A-Za-z0-9]|[A-Za-z0-9]+|[\u4e00-\u9fff]{2,}|[=<>+\-*/]"
)
_NOISE_CMD_SET = {
    "\\quad", "\\qquad", "\\left", "\\right", "\\,", "\\;", "\\:", "\\!",
    "\\displaystyle", "\\text", "\\mathrm", "\\mathbf", "\\mathbb",
    "\\overline", "\\underline", "\\boxed", "\\big", "\\Big", "\\bigg", "\\Bigg",
    "\\leftarrow", "\\longleftarrow",
}
_TOK_NORM = {
    "\\supseteq": "\\subset",
    "\\supset": "\\subset",
    "\\subseteq": "\\subset",
    "\\longrightarrow": "\\to",
    "\\rightarrow": "\\to",
    "\\longmapsto": "\\mapsto",
    "\\leq": "\\le",
    "\\geqslant": "\\ge",
    "\\leqslant": "\\le",
    "\\geq": "\\ge",
}
_ST_ABBR_RE = re.compile(r"(?<![A-Za-z\\])s\.\s*t\.?(?![A-Za-z])", re.I)


def _formula_tokens(s: str) -> set[str]:
    cleaned = _SUFFIX_STRIP_RE.sub("", _PREFIX_STRIP_RE.sub("", str(s or "").strip()))
    cleaned = _ST_ABBR_RE.sub(" ", cleaned)
    out: set[str] = set()
    for t in _MATH_TOKEN_RE.findall(cleaned):
        if t in _NOISE_CMD_SET:
            continue
        tl = t.lower()
        out.add(_TOK_NORM.get(tl, tl))
    return out


_STRONG_RELATION_RE = re.compile(
    r"(?:=|<|>|\\neq|\\ne|\\equiv|\\approx|\\le|\\leq|\\ge|\\geq|"
    r"\\iff|\\Rightarrow|\\Leftarrow|\\mapsto|\\xrightarrow|\\begin\{)"
)
_LEADING_DANGLING_OP_RE = re.compile(
    r"^(?:[=+\-]|\\(?:sim|approx|times|cdot|pm|mp|in|notin|subset|subseteq|to|rightarrow)\b)"
)
_QUANTIFIER_RE = re.compile(r"\\(?:exists|forall)\b")
_EQ_PREDICATE_RE = re.compile(r"(?:=|<|>|\\neq|\\ne|\\equiv|\\le|\\leq|\\ge|\\geq|\\iff|\\Rightarrow)")
_RICH_MATH_RE = re.compile(r"\\(?:d|t)?frac\b|\\(?:int|sum|prod|lim|sqrt|begin)\b")
MAX_BACKFILL_PER_SECTION = 3
_FRAC_ARG = r"(?:[^{}]|\{[^{}]*\})*"
_FRAC_REL = r"(?:=|\\neq|\\ne|\\to|\\rightarrow|\\xrightarrow|\\mapsto|\\longmapsto|\\iff)"
_FRAC_DIVIDER_OCR_RE = re.compile(
    rf"\\(?:d|t)?frac\{{{_FRAC_ARG}{_FRAC_REL}{_FRAC_ARG}\}}"
    rf"|\\(?:d|t)?frac\{{{_FRAC_ARG}\}}\{{{_FRAC_ARG}{_FRAC_REL}{_FRAC_ARG}\}}"
)


_UNDERLINE_CMD_RE = re.compile(r"\\(?:underline|uline|uuline|uwave|underbar)\s*\{")
_BLANK_UNDERLINE_INNER_RE = re.compile(
    r"^(?:\s|\\(?:hspace\*?\{[^{}]*\}|quad|qquad|enspace|thinspace|,|;|!|\s|phantom\{[^{}]*\}))*$"
)
_KEEP_UNDERLINE_INNER = frozenset({r"\lim", r"\int"})


def _extract_brace_arg(text: str, open_brace_idx: int) -> tuple[str, int] | None:
    """从 ``text[open_brace_idx] == '{'`` 读取配平花括号参数，返回 ``(inner, close_idx)``。"""
    if open_brace_idx >= len(text) or text[open_brace_idx] != "{":
        return None
    depth = 0
    i = open_brace_idx
    while i < len(text):
        ch = text[i]
        if ch == "\\" and i + 1 < len(text):
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[open_brace_idx + 1:i], i
        i += 1
    return None


def has_blank_underline(text: str) -> bool:
    """判断文本是否包含空白下划线占位（如 ``\\underline{\\hspace{2cm}}``），多为 OCR 残片。"""
    s = str(text or "")
    for m in _UNDERLINE_CMD_RE.finditer(s):
        res = _extract_brace_arg(s, m.end() - 1)
        if res is not None and _BLANK_UNDERLINE_INNER_RE.fullmatch(res[0].strip()):
            return True
    return False


def strip_emphasis_underlines(text: str) -> str:
    """去掉板书强调性下划线（``\\underline{X}`` → ``X``），保留 ``\\underbrace``、
    下极限/下积分（``\\underline{\\lim}`` / ``\\underline{\\int}``）以及空白占位符（供上游拒收）。"""
    s = str(text or "")
    if not _UNDERLINE_CMD_RE.search(s):
        return s
    # 反复展开直至无嵌套强调下划线
    for _ in range(4):
        out: list[str] = []
        pos = 0
        changed = False
        while pos < len(s):
            m = _UNDERLINE_CMD_RE.search(s, pos)
            if not m:
                out.append(s[pos:])
                break
            res = _extract_brace_arg(s, m.end() - 1)
            if res is None:
                out.append(s[pos:m.end()])
                pos = m.end()
                continue
            inner, close_idx = res
            inner_s = inner.strip()
            if inner_s in _KEEP_UNDERLINE_INNER or _BLANK_UNDERLINE_INNER_RE.fullmatch(inner_s):
                out.append(s[pos:close_idx + 1])
                pos = close_idx + 1
                continue
            out.append(s[pos:m.start()])
            out.append(inner)
            pos = close_idx + 1
            changed = True
        s = "".join(out)
        if not changed:
            break
    return s


def _is_meaningful_formula(raw: str) -> bool:
    """过滤 OCR 噪声碎片、残缺表格行、黑板速记半句与无上下文杂碎，只保留完整独立的高价值公式。"""
    s = str(raw or "").strip()
    if not s:
        return False
    # 含空白下划线占位（如 `\frac{...}{\underline{\hspace{2cm}}}`），属板书空缺/OCR 残片
    if has_blank_underline(s):
        return False
    # 脱离表格/矩阵环境的裸表格碎片（如 `+ & 0 & 1 \\`、`\hline`）
    if r"\hline" in s:
        return False
    if "&" in s and r"\begin{" not in s:
        return False
    # OCR 把黑板横线分隔符误识别成 \frac{等式/映射}{等式/映射}
    if _FRAC_DIVIDER_OCR_RE.search(s):
        return False
    # OCR 明显语法残损（如 `|=`/`\mid=` 乱码、连续无运算符并排的两个 \mathbb 集合如 `\mathbb{Z}_p$ $\mathbb{Z}`）
    if re.search(r"(?:\||\\mid)\s*=", s):
        return False
    if re.search(r"\\mathbb\{[A-Z]\}(?:_\{?[A-Za-z0-9]+\}?)?[\s$]+\\mathbb\{[A-Z]\}", s):
        return False
    # 一行内拼了多段无连接词的 `$...$ $...$` 零散草稿（如 `$(mvb)t$ $Q=It$`、`$pl$ $RIt^2$`、`$v_{10}$ $v_{20}$`）：
    # 只要其中任一段不是完整等式/不等式（或以运算符开头），即判为杂碎草稿丢弃
    if "\n" not in s and "$$" not in s:
        inline_segs = re.findall(r"(?<!\\)\$([^$]+)(?<!\\)\$", s)
        if len(inline_segs) >= 2:
            outside = re.sub(r"(?<!\\)\$[^$]+(?<!\\)\$", " ", s).strip()
            if len(re.findall(r"[\u4e00-\u9fff]", outside)) < 3:
                if any(not _STRONG_RELATION_RE.search(seg)
                       or _LEADING_DANGLING_OP_RE.match(seg.strip())
                       for seg in inline_segs):
                    return False
    stripped = _SUFFIX_STRIP_RE.sub("", _PREFIX_STRIP_RE.sub("", s))
    # 剥离外层定界符后检查首尾悬空运算符（如 `= 8.31\times 10^{-3}`、`$-G\frac{M_e m}{R_e}$`、`$\sim 10^{-6}\text{ m}$`）
    inner_head = re.sub(r"^(?:\$\$|\$|\\\[)\s*", "", stripped).strip()
    if _LEADING_DANGLING_OP_RE.match(inner_head):
        return False
    body = re.sub(r"[\$\s\{\}\(\)\[\]\\.,;:，。；：]", "", stripped)
    if len(body) < 3:
        return False
    # 孤立的单变量赋常数（如 `$E_k=0$`、`$E_p=0$`、`$x=1$`），脱离上下文无意义
    if re.fullmatch(r"\$?\s*(?:\\boxed\{)?[A-Za-z](?:_\{?[A-Za-z0-9]+\}?)?\s*=\s*-?[0-9]+(?:\.[0-9]+)?\}?\s*\$?", stripped):
        return False
    # 含 \exists/\forall 但无等式/不等式谓词的黑板速记（如 `A \exists g(x) \in R[x]`），缺结论不可独立成段
    if _QUANTIFIER_RE.search(stripped) and not _EQ_PREDICATE_RE.search(stripped):
        return False
    # 必须包含强数学断言关系（等式/不等式/蕴含/映射/环境），不再把裸 `\in`/`\subset`/`\sim`/`\to` 单独当公式
    if not _STRONG_RELATION_RE.search(stripped):
        return False
    # 末尾悬空等号、属于号或推导箭头（如 `$0=$`、`$e=1 \implies$`）
    tail_clean = stripped.rstrip("$ ").rstrip()
    if tail_clean.endswith(("=", r"\in", r"\subset", r"\subseteq", "+", "-",
                            r"\to", r"\rightarrow", r"\implies", r"\Rightarrow", r"\iff")):
        return False
    # 明显重复自等 OCR 错认（如 `m = m = 0`、`m = m |= 0`）
    if re.search(r"(?<![A-Za-z])([a-zA-Z])\s*=\s*\1(?:\s*=|\s*\|=)", stripped):
        return False
    # 过短的纯属于声明碎片（如 `m \in \mathbb{Z}^{>0}` / `a \in \mathbb{R}`），正文已用文字表述
    if re.fullmatch(r"\$?\s*[a-zA-Z]\s*\\in\s*\\mathbb\{[A-Z]\}(?:\^\{?[^}\s]+\}?)?\s*\$?", stripped):
        return False
    # 有效符号数门槛：至少 2 个有效 token
    toks = _formula_tokens(stripped)
    if len(toks) < 2:
        return False
    return True


def _alpha_skeleton(s: str) -> str:
    """将公式中独立单字母变量按首次出现顺序归一为 v0,v1,...，用于识别哑元换名（如 b(c+d)=bc+bd vs b(c+f)=bc+bf）。"""
    cleaned = _SUFFIX_STRIP_RE.sub("", _PREFIX_STRIP_RE.sub("", str(s or "").strip()))
    cleaned = _CANON_DROP.sub("", cleaned)
    for a, b in _CANON_SYN:
        cleaned = re.sub(re.escape(a) + r"(?![A-Za-z])", b.replace("\\", "\\\\"), cleaned)
    mapping: dict[str, str] = {}

    def _sub(m: re.Match) -> str:
        tok = m.group(0)
        if tok.startswith("\\"):
            return tok
        if tok not in mapping:
            mapping[tok] = f"v{len(mapping)}"
        return mapping[tok]

    renamed = re.sub(r"\\[A-Za-z]+|[a-zA-Z]", _sub, cleaned)
    return _canon_tex(renamed)


_ENV_BLOCK_RE = re.compile(
    r"\\begin\{(definition|theorem|lemma|proposition|corollary|example|proof|remark)\}.*?\\end\{\1\}",
    re.S,
)
_INLINE_OR_DISP_MATH_RE = re.compile(r"\$\$(.+?)\$\$|\$([^$]+)\$", re.S)


def _formula_already_covered(raw: str, txt: str, canon_body: str) -> bool:
    """判断一条板书公式是否已被模型正文覆盖（含前缀/箭头归一化、哑元换名等价与定义块/段落符号重叠去重）。"""
    stripped = _SUFFIX_STRIP_RE.sub("", _PREFIX_STRIP_RE.sub("", str(raw or "").strip()))
    core = _canon_tex(stripped)
    if not core or core in canon_body:
        return True
    # 去掉外层 `k=` / `R=` 等单字母命名再比对（模型统一记号后右半部完全一致）
    m_eq = re.match(r"^[a-zA-Z]=(.{6,})$", core)
    if m_eq and m_eq.group(1) in canon_body:
        return True
    # 哑元换名等价检查（如 `b(c+d)=bc+bd` 与 `b(c+f)=bc+bf`）
    skel = _alpha_skeleton(stripped)
    if len(skel) >= 8:
        for m in _INLINE_OR_DISP_MATH_RE.finditer(txt):
            piece = m.group(1) or m.group(2) or ""
            if skel == _alpha_skeleton(piece):
                return True
    ftoks = _formula_tokens(stripped)
    if not ftoks:
        return True
    # 若正文任意单段或完整定理/定义环境块覆盖 >=75% 有效符号（且至少 2 个），视为已覆盖
    blocks = [b for b in re.split(r"\n\s*\n", txt) if b.strip()]
    blocks.extend(m.group(0) for m in _ENV_BLOCK_RE.finditer(txt))
    for blk in blocks:
        bt = _formula_tokens(blk)
        hit = len(ftoks & bt)
        if hit >= 2 and hit / len(ftoks) >= 0.75:
            return True
    return False


def _find_safe_insertion_slots(txt: str) -> list[tuple[int, str]]:
    """找出正文中所有安全的段间插入点（不在环境/行间公式内部，且在「本节小结」之前）。"""
    lines = txt.split("\n")
    in_disp = display_math_mask(lines)
    summary_idx = len(lines)
    for idx, ln in enumerate(lines):
        if re.match(r"^\s*\\paragraph\{本节小结\}", ln):
            summary_idx = idx
            break
    slots: list[tuple[int, str]] = []
    depth = 0
    buf: list[str] = []
    for idx in range(summary_idx):
        ln = lines[idx]
        disp = in_disp[idx]
        for action in re.findall(r"\\(begin|end)\{[^}]+\}", ln):
            depth = max(0, depth + (1 if action == "begin" else -1))
        buf.append(ln)
        is_blank = not ln.strip()
        is_last = idx == summary_idx - 1
        if depth == 0 and not disp and (is_blank or is_last):
            para = "\n".join(buf).strip()
            if para and not re.fullmatch(r"\\section\*?\{[^}]*\}", para):
                slots.append((idx, para))
            buf = []
    return slots


def _insert_formulas_in_place(txt: str, items: list[tuple[str, float | None, str]], seg: dict) -> str:
    """将确有遗漏的公式按「符号语义匹配 + 时间轴位置」精准插回对应段落，绝不在节末堆放。"""
    if not items:
        return txt
    slots = _find_safe_insertion_slots(txt)
    if not slots:
        # 极端情况（正文没有普通段落）：插在「本节小结」之前
        m = re.search(r"\n?\\paragraph\{本节小结\}", txt)
        block = "\n\n".join(rend for _, _, rend in items)
        if m:
            return txt[:m.start()].rstrip() + "\n\n" + block + "\n\n" + txt[m.start():].lstrip("\n"), len(items)
        return txt.rstrip() + "\n\n" + block + "\n", len(items)

    t0 = float(seg.get("t_start") or 0.0)
    t1 = float(seg.get("t_end") or t0)
    span = max(1.0, t1 - t0)
    slot_toks = [_formula_tokens(para) for _, para in slots]
    all_sec_toks = _formula_tokens(txt)
    n_slots = len(slots)

    insertions: dict[int, list[str]] = {}
    inserted_n = 0
    for raw, r_t, rendered in items:
        ftoks = _formula_tokens(raw)
        # 仅保留字母/标识符类符号用于判断跨节残留（排除纯运算符如 =, +, -）
        id_toks = {t for t in ftoks if re.search(r"[a-z0-9\u4e00-\u9fff]", t)}
        # 短公式中若含整节正文从未出现过的带下标专用符号（如 `\mathbb{q}_0` / `q_0`），
        # 多为相邻节残留在黑板上的旧记号，跳过不硬插。
        sub_toks = {t for t in id_toks if "_" in t}
        if n_slots >= 2 and len(ftoks) <= 5 and sub_toks and not (sub_toks & all_sec_toks):
            continue
        rel_t = ((float(r_t) - t0) / span) if isinstance(r_t, (int, float)) else 0.5
        rel_t = max(0.0, min(1.0, rel_t))
        best_pos = n_slots - 1
        best_sc = -1e9
        best_id_hit = 0
        best_overlap = 0.0
        for s_i, (line_idx, _para) in enumerate(slots):
            id_hit = len(id_toks & slot_toks[s_i])
            overlap = len(ftoks & slot_toks[s_i]) / max(1, len(ftoks))
            rel_s = (s_i + 0.5) / max(1, n_slots)
            time_prox = 1.0 - abs(rel_t - rel_s)
            sc = 2.5 * overlap + 0.8 * time_prox
            if sc > best_sc:
                best_sc = sc
                best_pos = line_idx
                best_id_hit = id_hit
                best_overlap = overlap
        # 跨节残留/弱相关防护：正文有 >=2 段时，要求至少命中 1 个核心标识符且符号重叠率 >= 0.25，
        # 避免把黑板残留或无关草稿硬塞进不搭边的段落。
        if n_slots >= 2 and len(id_toks) >= 2 and (best_id_hit == 0 or best_overlap < 0.25):
            continue
        insertions.setdefault(best_pos, []).append(rendered)
        inserted_n += 1

    if not insertions:
        return txt, 0
    lines = txt.split("\n")
    out_lines: list[str] = []
    for idx, ln in enumerate(lines):
        out_lines.append(ln)
        if idx in insertions:
            for rend in insertions[idx]:
                out_lines.append("")
                out_lines.append(rend.strip())
                out_lines.append("")
    return re.sub(r"\n{3,}", "\n\n", "\n".join(out_lines)).strip() + "\n", inserted_n


def repair_missing_formulas(seg: dict, txt: str) -> tuple[str, int]:
    """过滤噪声与重复后，将 LLM 确有遗漏的板书公式按语义+时间轴就地插回对应段落，不再堆在节末。"""
    missing: list[tuple[str, float | None]] = []
    seen: set[str] = set()
    body = _canon_tex(txt)
    for r in seg.get("lines", []):
        if not r.get("is_latex"):
            continue
        raw = str(r.get("text") or "").strip()
        if _is_prose_block(raw) or not _is_meaningful_formula(raw):
            continue
        core = _canon_tex(_PREFIX_STRIP_RE.sub("", raw))
        if not core or core in seen:
            continue
        if _formula_already_covered(raw, txt, body):
            continue
        missing.append((raw, r.get("t_first") if r.get("t_first") is not None else r.get("t")))
        seen.add(core)
    if not missing:
        return txt, 0
    # 单节补录数量设上限：按公式信息量（有效符号数）保留最具价值的至多 MAX_BACKFILL_PER_SECTION 条，
    # 再恢复原始出现顺序，防止琐碎板书把一节切得支离破碎。
    if len(missing) > MAX_BACKFILL_PER_SECTION:
        ranked = sorted(range(len(missing)),
                        key=lambda i: len(_formula_tokens(missing[i][0])),
                        reverse=True)[:MAX_BACKFILL_PER_SECTION]
        missing = [missing[i] for i in sorted(ranked)]

    ready_items: list[tuple[str, float | None, str]] = []
    skipped = 0
    for raw, r_t in missing:
        raw = strip_emphasis_underlines(raw)
        try:
            if "$" in raw and not any(x in raw for x in (r"\[", "$$")):
                rows = [ln.rstrip().rstrip("\\\\").rstrip()
                        for ln in raw.splitlines() if ln.strip()]
                if len(rows) > 1 or "\\text{" in raw or "\\begin{" in raw:
                    rows = [re.sub(r"(?<!\\)\$", "", r) for r in rows]
                    raw_wrap = "\\[\n\\begin{array}{l}\n%s\n\\end{array}\n\\]" % (
                        " \\\\\n".join(rows))
                else:
                    # 单行 `$...$`：绝不把裸行内碎片直接当独立段落硬插！
                    # 仅将纯数学公式（含成对并排的完整等式）规范包装为居中行间公式。
                    m_pure = re.fullmatch(r"\$([^$]+)\$", raw.strip())
                    if m_pure:
                        raw_wrap = "\\[\n%s\n\\]" % m_pure.group(1).strip()
                    else:
                        segs_m = re.findall(r"(?<!\\)\$([^$]+)(?<!\\)\$", raw.strip())
                        outside_m = re.sub(r"(?<!\\)\$[^$]+(?<!\\)\$", " ", raw.strip()).strip()
                        if len(segs_m) >= 2 and not re.search(r"[\u4e00-\u9fffA-Za-z0-9]", outside_m):
                            raw_wrap = "\\[\n%s\n\\]" % r" \quad ".join(p.strip() for p in segs_m)
                        else:
                            continue
            else:
                raw_wrap = raw
            complete = any(x in raw_wrap for x in (r"\[", "$$")) or bool(
                re.search(r"\\begin\{(equation|align|gather|multline|displaymath)\*?\}", raw_wrap))
            body_tex = raw_wrap if complete else "\\[\n%s\n\\]" % raw_wrap
            rendered = fit_width(fix_glyphs(
                row_tex({"text": body_tex, "is_latex": True}, verify=True)))
        except Exception:                                    # noqa: BLE001
            rendered = ""
        if not rendered or "原码编译不过" in rendered or "\\begin{quote}" in rendered:
            skipped += 1
            continue
        ready_items.append((raw, r_t, rendered))
    if skipped:
        print(f"  ℹ️ 补录时跳过 {skipped} 个无法编译的板书公式（成品不塞 latex 源码）")
    if not ready_items:
        return txt, 0
    out, inserted_n = _insert_formulas_in_place(txt, ready_items, seg)
    return out, inserted_n


# ═══════════════════════════════════════════════════════════════════════════
# 插图：模型在正文里留 %%FIGk%% 占位，代码换成图（没留的补在本节小结之前）
# ═══════════════════════════════════════════════════════════════════════════
FIG_MARK = re.compile(r"%%FIG(\d+)%%")


def figure_tex(g: dict, base: Path) -> str:
    """一幅板书手绘图 → TeX。优先用 ④c 的矢量重描图（剔掉了正文、统一笔宽），
    其次 ④b 的白底纸面图，最后原裁片；有过了复核的 TikZ 重绘时与原图并排
    （重绘只作参考，永远不替代原图）。"""
    img = g.get("image_vec") or g.get("image_clean") or g["image"]
    tikz = ""
    if g.get("tikz"):
        p = base / str(g["tikz"])
        if p.is_file():
            # 空行在 \resizebox 参数里会变成 \par 报错
            tikz = "\n".join(ln for ln in p.read_text(encoding="utf-8").splitlines()
                             if ln.strip())
    redraw_img = ""
    if not tikz and g.get("image_redraw"):
        rp = base / str(g["image_redraw"])
        if rp.is_file():
            redraw_img = str(g["image_redraw"])
    cap = ocrmix_to_tex(g.get("text") or "")
    t = g.get("t")
    if isinstance(t, (int, float)):
        cap = (cap + " " + tstamp(fmt_clock(t), "图 · %s · %s"
                                  % (fmt_span(t, t), g.get("src") or "figure"))).strip()
    head = "图 %s" % g["_n"] if g.get("_n") else "图"
    out = ["", "\\begin{center}"]
    if tikz:
        if os.environ.get("TIKZ_DISPLAY", "side_by_side").strip().lower() == "replace":
            out += ["\\resizebox{.62\\linewidth}{!}{%s}" % tikz]
        else:
            out += ["\\begin{minipage}[c]{.46\\linewidth}\\centering",
                    "\\includegraphics[width=\\linewidth,height=.28\\textheight,"
                    "keepaspectratio]{%s}\\\\[1pt]{\\footnotesize\\color{gray}板书原图}" % img,
                    "\\end{minipage}\\hfill",
                    "\\begin{minipage}[c]{.46\\linewidth}\\centering",
                    "\\resizebox{\\linewidth}{!}{%s}\\\\[1pt]"
                    "{\\footnotesize\\color{gray}按原图重绘，仅供参考}" % tikz,
                    "\\end{minipage}"]
    elif redraw_img:
        disp = os.environ.get(
            "REDRAW_DISPLAY", os.environ.get("TIKZ_DISPLAY", "side_by_side")
        ).strip().lower()
        if disp == "replace":
            out.append("\\includegraphics[width=.58\\linewidth,height=.26\\textheight,"
                       "keepaspectratio]{%s}" % redraw_img)
        else:
            out += ["\\begin{minipage}[c]{.46\\linewidth}\\centering",
                    "\\includegraphics[width=\\linewidth,height=.28\\textheight,"
                    "keepaspectratio]{%s}\\\\[1pt]{\\footnotesize\\color{gray}板书原图}" % img,
                    "\\end{minipage}\\hfill",
                    "\\begin{minipage}[c]{.46\\linewidth}\\centering",
                    "\\includegraphics[width=\\linewidth,height=.28\\textheight,"
                    "keepaspectratio]{%s}\\\\[1pt]"
                    "{\\footnotesize\\color{gray}按原图出版级重绘，仅供参考}" % redraw_img,
                    "\\end{minipage}"]
    else:
        # 纸面图放大过 4 倍，宽给到 .6 行宽就够清楚；矮胖的数轴图按高度不会撑满页面
        out.append("\\includegraphics[width=.55\\linewidth,height=.22\\textheight,"
                   "keepaspectratio]{%s}" % img)
    out.append("\\\\[2pt]{\\small\\textbf{%s}\\quad %s}" % (head, cap))
    out.append("\\end{center}")
    out.append("")
    return "\n".join(out)


def insert_figures(txt: str, figs: list[dict], base: Path) -> tuple[str, int]:
    """把正文里的 %%FIGk%% 换成图；返回 (正文, 按占位放进去的图数)。

    没留占位（或编号写错）的图补在「本节小结」之前；同一编号写了两次只认第一次。
    """
    if not figs:
        return FIG_MARK.sub("", txt), 0
    used: set[int] = set()

    def _sub(m):
        k = int(m.group(1))
        if 1 <= k <= len(figs) and k not in used:
            used.add(k)
            return figure_tex(figs[k - 1], base)
        return ""

    txt = FIG_MARK.sub(_sub, txt)
    rest = [figure_tex(g, base) for k, g in enumerate(figs, 1) if k not in used]
    if rest:
        tail = ""
        m = re.search(r"\n?\\paragraph\{本节小结\}", txt)
        if m:
            txt, tail = txt[:m.start()], txt[m.start():]
        txt = txt.rstrip() + "\n" + "\n".join(rest) + ("\n" + tail.lstrip("\n") if tail else "")
    return txt, len(used)


# ═══════════════════════════════════════════════════════════════════════════
# 组装
# ═══════════════════════════════════════════════════════════════════════════
PREAMBLE = r"""\documentclass[11pt]{ctexart}
\usepackage{amsmath,amssymb,amsthm,mathtools}
\setcounter{MaxMatrixCols}{32}
\DeclareMathOperator{\rank}{rank}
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
\newtheorem{exercise}{练习}[section]
\newtheorem{problem}{问题}[section]
\newtheorem{claim}{断言}[section]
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
                                "t": b.get("t"), "src": b.get("src", ""),
                                # ④b 精修：白底纸面图 / TikZ 重绘 / 所配板书行
                                "image_clean": b.get("image_clean"),
                                "image_vec": b.get("image_vec"),
                                "tikz": b.get("tikz"),
                                "anchor_text": b.get("anchor_text")})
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
    """⑦ 的正式入口：直接吃 ⑤ 的 fuse.json（不要求先落 tier1.json）。

    ``fuse_path`` 也可以是内存里的 fuse 文档（plan.replan 重新分节后的版本）。
    """
    if isinstance(fuse_path, dict):
        fuse, p = fuse_path, "fuse.json（重新分节）"
    else:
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


def section_compile_error(text: str, base: Path) -> str | None:
    """Validate a section with tectonic; return None if valid, else first TeX error message."""
    import tempfile

    base = base.resolve()
    compiler_dir = str(ROOT / "steps" / "07_tex_to_pdf")
    if compiler_dir not in sys.path:
        sys.path.insert(0, compiler_dir)
    from tex_to_pdf import compile_tex

    header = PREAMBLE % {
        "title": "Section validation",
        "author": "",
        "provenance": "",
        "ts_macros": TS_MACROS,
    }
    packages = r"\usepackage{mathdots}"
    if r"\begin{tikzpicture}" in text:
        packages += "\n" + r"\usepackage{tikz}"
    header = header.replace(r"\begin{document}",
                            packages + "\n" + r"\graphicspath{{../}}"
                            + "\n" + r"\begin{document}", 1)
    text = normalize_dollar_displays(fix_glyphs(text))
    text = re.sub(r"(?:- *){100,}", " - - - ", text)
    with tempfile.TemporaryDirectory(prefix=".tex-check-", dir=base) as temp:
        directory = Path(temp)
        target = directory / "section.tex"
        target.write_text(header + "\n" + text + "\n" + r"\end{document}",
                          encoding="utf-8")
        result, _, information = compile_tex(target, directory / "build",
                                             autoheal=False, timeout=120)
        log_path = directory / "build" / "section.log"
        log = log_path.read_text(errors="replace") if log_path.exists() else information
        valid = result == 0 and "Missing character" not in log
        if not valid:
            import hashlib
            identifier = hashlib.sha256(text.encode("utf-8")).hexdigest()[:16]
            diagnostics = base / "logs" / "tex-validation"
            diagnostics.mkdir(parents=True, exist_ok=True)
            (diagnostics / (identifier + ".log")).write_text(log, encoding="utf-8")
            (diagnostics / (identifier + ".tex")).write_bytes(target.read_bytes())
            errs = [ln.strip() for ln in log.splitlines()
                    if ln.startswith("!") or "Missing character" in ln]
            return "; ".join(errs[:3]) or (information or "tectonic compile failed")[:200]
        return None


def section_compiles(text: str, base: Path) -> bool:
    """Validate a section with the same TeX engine and macros as the final PDF."""
    return section_compile_error(text, base) is None


def _fallback_section_tex(seg: dict, verify: bool = True) -> str:
    """API 失败时的确定性兜底：本节按 fuse 的块原样排出，并对纯语音做口语清理。"""
    sec = seg.get("_section") or {}
    title = str(sec.get("title") or ("第 %s 节" % seg.get("label")))
    parts = [r"\section{%s}" % ocrmix_to_tex(fix_glyphs(title))]
    for b in sec.get("blocks") or []:
        if not isinstance(b, dict):
            continue
        if b.get("kind") == "speech":
            cleaned = strip_fillers(str(b.get("text") or "").strip())
            if len(cleaned) < 4:
                continue
            b = {**b, "text": cleaned}
        body = _fuse_block_tex(b, verify_formulas=verify)
        if body:
            parts.append(body)
    if len(parts) == 1:
        parts.append(r"\textit{\small\color{gray}（本节没有可排的内容）}")
    return "\n\n".join(parts)


def _engine_label(args) -> str:
    """页脚出处里的「谁写的」：模型名 + 本地/云端（只用 ASCII，见 provenance_line）。"""
    host = re.sub(r"^https?://", "", str(args.api or "")).split("/", 1)[0]
    where = "local" if host.startswith(("127.0.0.1", "localhost")) else "cloud " + host
    # 页脚原样进 TeX：只留不会触发 TeX 特殊含义的字符（_ # % & 都会炸）
    name = re.sub(r"[^A-Za-z0-9.:+-]", "-", str(args.model or "?"))
    return "LLM %s (%s)" % (name, where)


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
                    help="OpenAI 兼容接口的基地址；写 shared 则与 ③/⑤ 共用 "
                         "steps/03_ocr/api_config.json（地址、密钥、模型）")
    ap.add_argument("--model", default=None,
                    help="默认：本地 qwen3-8b；--api shared 时取 api_config.json 的模型")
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
    ap.add_argument("--workers", type=int, default=0,
                    help="逐节写稿并发数（默认：云端 6、本地 1）")
    ap.add_argument("--no-plan", action="store_true",
                    help="不重新分节，沿用 ⑤ fuse.json 的分节（一块板页一节）")
    ap.add_argument("--plan-model", default=None,
                    help="重新分节用的模型（默认同 --model）")
    ap.add_argument("--feedback-report", default=None,
                    help="⑥b 内容校验报告（content_review.json）：有确认错误时把"
                         "定位与依据反馈给写稿模型，用于按报告重写")
    ap.add_argument("--mark-mode", choices=("link", "copy"), default="copy",
                    help="句级时间戳形态：copy=点正文整句即把时间戳复制到剪贴板（默认）；"
                         "link=整句内部超链接跳到本节时间行（任何阅读器可用）")
    args = ap.parse_args(argv)
    _api_key = (args.api_key or os.environ.get("TIER2_API_KEY")
                or os.environ.get("OPENAI_API_KEY"))
    if args.api == "shared":
        # 与 ③ OCR、⑤ 互证同一份配置；密钥不走命令行（ps 里看得见）
        sys.path.insert(0, str(ROOT / "steps" / "03_ocr"))
        from api_base import load_api_config
        _cfg = load_api_config()
        if _cfg.get("repair_formulas") is False:
            args.no_repair_formulas = True
        args.api = str(_cfg["base_url"])
        _api_key = args.api_key or str(_cfg.get("api_key") or "")
        args.model = args.model or str(_cfg.get("model") or "")
    args.model = args.model or "qwen3-8b"

    d = Path(args.data_dir)
    cuts = None
    if args.cuts:
        cuts = [float(x) for x in args.cuts.split(",") if x.strip()]

    fuse_doc = None
    tier1_doc = None
    _lecture_title = None          # 通读分节时模型从板书上认出的本讲标题
    if args.tier1:
        tier1_path = Path(args.tier1)
        segs, asr = load_segments_tier1(tier1_path)
        tier1_doc = json.loads(tier1_path.read_text(encoding="utf-8"))
        print("输入   : %s（tier1.json，旧入口）" % tier1_path)
    else:
        fuse_path = Path(args.fuse) if args.fuse else (d / "fuse.json")
        if fuse_path.exists() and not args.boards:
            segs, asr, tier1_doc, fuse_doc = load_segments_fuse(fuse_path)
            print("输入   : %s（⑤ 互证成品）" % fuse_path)
            # 先通读全课、按教学逻辑重新分节（plan.py）；失败则沿用 ⑤ 的分节
            if not (args.no_llm or args.no_plan or args.show_prompt or args.dry_run):
                print("分节   : 通读全课，按教学逻辑重新分节（%s）…"
                      % (args.plan_model or args.model))
                _pm = args.plan_model or args.model

                def _plan_chat(system: str, user: str) -> str:
                    plan_budget = 32768 if os.environ.get("TIER2_REASONING_EFFORT") else 8192
                    plan_budget = int(os.environ.get("TIER2_PLAN_MAX_TOKENS", plan_budget))
                    txt, _u = chat(args.api, _pm, system, user, max_tokens=plan_budget,
                                   temperature=0.0, api_key=_api_key)
                    return txt
                _new, _audit = replan_sections(fuse_doc, _plan_chat)
                (d / "plan.json").write_text(
                    json.dumps(_audit, ensure_ascii=False, indent=2), encoding="utf-8")
                if _new is not fuse_doc:
                    segs, asr, tier1_doc, _ = load_segments_fuse(_new)
                    _lecture_title = (_new.get("meta") or {}).get("lecture_title")
            # 中间快照：07 的调试/评测仍可以看 tier1.json，但**不再是必需输入**
            (d / "tier1.json").write_text(
                json.dumps(tier1_doc, ensure_ascii=False, indent=2), encoding="utf-8")
        elif args.boards:
            segs, asr = load_segments_boards(args.data_dir, cuts=cuts)
            print("输入   : 旧板级路径（boards.json + board_ocr/）")
        else:
            print("  ❌ 找不到 fuse.json：%s（先跑 05_refine）" % fuse_path,
                  file=sys.stderr)
            return 2

    if args.title or _lecture_title:
        title = ocrmix_to_tex(args.title or _lecture_title)
    else:
        # 目录名是纯文本：交给 ocrmix_to_tex 会把 "1_off" 当公式（$1_off$ → 下标 o、
        # 17pt 数学字体 cmr17 —— 断网时 tectonic 缓存里正好没有，整本编译失败）
        title = _esc_text(d.name)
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
    _feedback = load_feedback(args.feedback_report) if args.feedback_report else {}
    if _feedback:
        # 只在**本节确实包含出错位置**时注入，避免让每节都去改别节的内容
        _err_lines = set()
        try:
            _rep = json.loads(Path(args.feedback_report).read_text(encoding="utf-8"))
            _err_lines = {int(e.get("tex_line") or 0)
                          for e in (_rep.get("confirmed_errors") or [])
                          if isinstance(e, dict)}
        except (OSError, ValueError, TypeError):
            _err_lines = set()
        print("反馈   : %s（确认错误 %d 条，按节注入）"
              % (args.feedback_report, _feedback["n"]))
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

    if _feedback:
        _fed, _hit, _global_used = apply_feedback(segs, _feedback, _err_lines)
        if _global_used:
            print("反馈   : 节标题对不上报告（%d 个待改标题）；改为给全部 %d 节附全局反馈"
                  % (len(_hit), len(segs)))
        print("反馈   : 命中 %d 节（共 %d 节）" % (_fed, len(segs)))

    bodies: list[tuple[dict, str]] = []
    empty_segs: list[int] = []
    if args.dry_run:
        for seg in segs:
            prompt = build_prompt(seg, asr["segments"], user_template)
            (raw_dir / ("seg_%02d.prompt.txt" % seg["label"])).write_text(
                prompt, encoding="utf-8")
            print("\n" + "─" * 70)
            print("片段 %d  t=%.0f--%.0fs  (%d 行板书)"
                  % (seg["label"], seg["t0"], seg["t1"], len(seg["lines"])))
            print("─" * 70)
            print(prompt[:1500])
            if len(prompt) > 1500:
                print("…（prompt 共 %d 字，完整版见 %s）"
                      % (len(prompt), raw_dir / ("seg_%02d.prompt.txt" % seg["label"])))
        return 0

    def _postprocess_section(raw_txt: str, seg: dict) -> tuple[str, int]:
        """对 LLM 产出的单节文本执行统一清理与防溢出排版。"""
        s = strip_fences(raw_txt)
        s = sanitize_llm_commands(s)
        s = strip_emphasis_underlines(s)
        s = sanitize_section_titles(s)
        from table_safety import repair_tabular_columns
        s = repair_tabular_columns(s)
        s = balance_statement_environments(s)
        s = wrap_bare_math_environments(normalize_dollar_displays(s))
        # 字形替换 → 数学模式裸中文包 \text{} → 转义游离 & → 删口头禅尾巴 → 裸 latex 行收成公式块
        s = fix_bare_latex(strip_fillers(
            sanitize_stray_ampersands(wrap_cjk_in_math(fix_glyphs(split_glued_inline_math(s))))))
        if not s.strip() or not re.search(r"\w", s) or check_tex(s):
            return "", 0
        s = fit_width(s)
        s, n_fig = insert_figures(s, seg.get("figures") or [], d)
        return s, n_fig

    def _write_one(seg: dict) -> tuple[str, list[str], bool]:
        """写一节：返回 (正文, 日志行, 是否空输出)。日志攒起来按节序打印。"""
        log: list[str] = []
        prompt = build_prompt(seg, asr["segments"], user_template)
        (raw_dir / ("seg_%02d.prompt.txt" % seg["label"])).write_text(
            prompt, encoding="utf-8")
        t0 = time.time()
        log.append("\n片段 %d  t=%.0f--%.0fs  (%d 行板书)"
                   % (seg["label"], seg["t0"], seg["t1"], len(seg["lines"])))
        section_budget = args.max_tokens
        if os.environ.get("TIER2_REASONING_EFFORT"):
            section_budget *= 2
        try:
            txt, usage = chat(args.api, args.model, system, prompt,
                              max_tokens=section_budget,
                              temperature=args.temperature,
                              api_key=_api_key)
        except Exception as exc:                       # noqa: BLE001
            log.append("      ❌ API 失败：%s；本节改用确定性兜底" % exc)
            return _fallback_section_tex(seg), log, False
        # 模型裸输出另存一份：seg_XX.tex 是后处理之后的，守卫删错东西时没法对照
        (raw_dir / ("seg_%02d.raw.tex" % seg["label"])).write_text(txt, encoding="utf-8")
        txt, n_fig = _postprocess_section(txt, seg)
        if not txt:
            log.append("      ❌ 片段 %d 输出为空或结构不完整，"
                       "本节改用确定性兜底" % seg["label"])
            return _fallback_section_tex(seg), log, True
        if seg.get("figures"):
            log.append("     插图 %d 幅（按模型占位 %d 幅，其余补在节末）"
                       % (len(seg["figures"]), n_fig))
        (raw_dir / ("seg_%02d.tex" % seg["label"])).write_text(txt, encoding="utf-8")
        dt = time.time() - t0
        cov = coverage(seg, txt)
        log.append("  ✅ %.1fs  输出 %d 字  (prompt %s tok / completion %s tok)"
                   % (dt, len(txt), usage.get("prompt_tokens"),
                      usage.get("completion_tokens")))
        gp = cov["gram_hit"] / cov["gram_tot"] * 100 if cov["gram_tot"] else 100.0
        log.append("     公式 %d/%d   中文2-gram %.0f%%%s"
                   % (cov["math_hit"], cov["math_tot"], gp,
                      ("   公式漏: " + ", ".join(cov["math_miss"][:6]))
                      if cov["math_miss"] else ""))
        before_repair = txt
        if not args.no_repair_formulas:
            txt, n_rep = repair_missing_formulas(seg, txt)
            if n_rep:
                log.append("     公式补录 %d 条（确定性，防止最终笔记丢公式）" % n_rep)
            # 补录插回的板书原文也可能有裸中文或裸 latex → 再过一遍守卫
            txt = fix_bare_latex(wrap_cjk_in_math(txt))
        if check_tex(txt):
            log.append("      ⚠️ 公式补录结构不完整，保留已校验的模型正文")
            txt = before_repair
        # 一句一个时间戳（默认内部超链接；MARK_MODE=copy 则复制到剪贴板）
        txt = add_sentence_marks(txt, seg, fmt_clock, args.mark_mode)
        err_msg = section_compile_error(txt, d)
        if err_msg is not None:
            original = add_sentence_marks(before_repair, seg, fmt_clock, args.mark_mode)
            err_orig = section_compile_error(original, d)
            if err_orig is None:
                log.append("      ⚠️ 公式补录未通过排版验证，保留模型正文")
                return original, log, False
            # 1 次定向 LaTeX 语法自修，避免因单处矩阵/符号小错就整节退回冗长口语稿
            if args.api:
                try:
                    fix_sys = "你是 LaTeX 排版修复专家。只修复编译错误，保留原有数学内容与段落，不要 markdown 代码围栏或额外说明。"
                    fix_usr = (
                        f"下面这一节 XeLaTeX 正文编译报错：\n{err_orig}\n\n"
                        "请仅修复导致报错的 LaTeX 语法/环境/字符问题（如数学模式中的中文用 \\text{} 包裹、配平括号与环境），"
                        "保持原内容与公式完整，直接输出修复后的本节 LaTeX 正文：\n\n"
                        + before_repair
                    )
                    repaired_raw, _ = chat(
                        args.api, args.model, fix_sys, fix_usr,
                        max_tokens=section_budget, temperature=0.0,
                        api_key=_api_key)
                    repaired, _ = _postprocess_section(repaired_raw, seg)
                    if repaired:
                        repaired_marked = add_sentence_marks(repaired, seg, fmt_clock, args.mark_mode)
                        if section_compile_error(repaired_marked, d) is None:
                            log.append("      ✅ 本节首次排版报错已自动修复（%s）" % err_orig[:80])
                            return repaired_marked, log, False
                except Exception as exc:               # noqa: BLE001
                    log.append("      ⚠️ 自动修复调用异常：%s" % exc)
            log.append("      ⚠️ 本节排版验证失败（%s），保留互证素材的确定性排版" % err_orig[:80])
            return _fallback_section_tex(seg), log, True
        return txt, log, False

    # 云端各节并发写（data/1 实测串行 8 节 ~4 分钟）；本地 llama-server 单槽位、
    # 且前缀缓存会让输出依赖调用历史（见 eval/repeat_tier2.py），保持串行。
    # 图全篇统一编号（各节并发写，编号要先定好，模型才能写「如图 N」）
    _n_fig = 0
    for seg in segs:
        for g in seg.get("figures") or []:
            _n_fig += 1
            g["_n"] = _n_fig
    workers = args.workers
    if not workers:
        workers = int(os.environ.get("TIER2_WORKERS", 6 if _api_key else 1))
    print("写稿   : %d 节，%d 路并发，模型 %s" % (len(segs), workers, args.model),
          flush=True)
    if workers > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=workers) as pool:
            results = list(pool.map(_write_one, segs))
    else:
        results = []
        for seg in segs:
            results.append(_write_one(seg))
            print("\n".join(results[-1][1]), flush=True)
    for seg, (txt, log, empty) in zip(segs, results):
        if workers > 1:
            print("\n".join(log))
        if empty:
            empty_segs.append(seg["label"])
        bodies.append((seg, txt))

    if empty_segs:
        print("\n  ⚠️ 有 %d 个片段输出为空：%s（已用确定性兜底）"
              % (len(empty_segs), empty_segs))

    if args.dry_run:
        return 0

    L = [PREAMBLE % {"title": title,
                     "author": "(7) JSON to TeX：%s 生成" % args.model,   # 圈号字体里无字形
                     "provenance": provenance_line(args.provenance, _engine_label(args)),
                     "ts_macros": TS_MACROS}]
    if any("\\begin{tikzpicture}" in b for _, b in bodies):
        L[0] = L[0].replace("\\usepackage{graphicx}", "\\usepackage{graphicx}\n\\usepackage{tikz}", 1)
    if any(r"\iddots" in body for _, body in bodies):
        L[0] = L[0].replace(
            r"\usepackage{graphicx}",
            r"\usepackage{graphicx}" + "\n" + r"\usepackage{mathdots}", 1
        )
    # 分节按教学逻辑重排后，节标题本身就是一份提纲：放个目录
    if len(bodies) >= 3:
        L.append(r"{\small\tableofcontents}\medskip")
        L.append("")
    L.append(r"\noindent\colorbox{yellow!20}{\parbox{\dimexpr\linewidth-2\fboxsep}{"
             r"\small\textbf{时间戳用法：}点击正文句子或句末蓝色时间戳 "
             r"\textcolor{blue!55!black}{\scriptsize[mm:ss]}，即可精准跳转至对应视频时刻。}}")
    L.append("")
    for seg, body in bodies:
        sec = seg.get("_section") or {}
        if sec and sec.get("id") is not None:
            # 保留不可见 hypertarget，供 --mark-mode=link 内部跳转；不再在节首/节末输出蓝框时间戳
            body = place_after_heading(body, r"\hypertarget{tsline-%s}{}" % sec.get("id"))
        L.append(body)
        L.append("")
    L.append(r"\end{document}")
    src = "\n".join(L) + "\n"
    out.parent.mkdir(parents=True, exist_ok=True)
    # OCR may repeat a dashed separator until it exceeds TeX's dimension limit.
    src = re.sub(r"(?:- *){100,}", " - - - ", src)
    src = normalize_dollar_displays(fix_glyphs(src))
    from figure_numbering import renumber_and_sync_figures
    src = renumber_and_sync_figures(src)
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
