#!/usr/bin/env python3
r"""content_review.py —— ⑥b 讲义评审（写稿之后、编译之前）。

做什么
======
把 ``notes.tex`` 按**真实行号**切成分块，逐块交给 :mod:`proofgrader_lite` 做
多路独立评审，产出 ``content_review.json`` / ``content_review.md``：

* 每块带该块附近的节标题、可用的 fuse 板书/讲解证据、可选参考与评分细则；
* 四种工作流（``single`` / ``decompose-then-judge`` / ``repeat-and-aggregate`` /
  ``reflect-and-revise``）与五种分数聚合（``mean`` / ``middle`` / ``min`` /
  ``max`` / ``consistency``）都在内核里实现；
* **判定不看分数**：只有「同一真实行 + 同一段逐字引文 + 同一问题类别」被 ≥2 条
  独立评审同时指出、都给了具体可复核依据、都是高置信、且类别属于讲义自身可判死
  的三类，才进 ``confirmed_errors``（用户界面叫「共识通过的可重写问题」）；
* 其余一律进 ``pending``（分歧、单票、引文/行号对不上、来源冲突……）；
* 端点没配/连不上/响应解析不了，都如实记进 ``coverage``：**未检查 ≠ 没问题**。

退出码
======
    0  通过；或评审未完成/端点不可用（按既有放行约定：不阻断编译，但报告不是
       ``pass``，不会被当作「已检查」复用）
    1  有共识通过的可重写问题（调用方应停止本次新 PDF 编译）
    2  输入错误（notes.tex 不存在等）
    3  有共识问题，但调用方带了 ``--unblocked``（``CONTENT_REVIEW=0`` 降级）
    4  程序故障（与「端点不可用」区分开；调用方应停下列出来看）
    5  ``--patch``：补丁被拒（越界/引文不符/有一处被拒即整份放弃），原稿未动
    6  ``--patch``：复查没跑完（端点不可用/离线），无法确认改对了，原稿未动

三种只读查询模式（给 run.sh 用，避免 Bash/Python 各存一份版本常量）
====================================================================
    --check-report   报告是否可作为「已通过本次同配置评审」复用（exit 0/1）
    --check-rewrite  当前报告是否允许自动打局部补丁（exit 0/1）
    --status-word    当前报告相对当前稿/配置的状态词（pass/errors/…）
    --describe       打印内核能力清单（JSON）

局部纠错（``--patch``）**不是全文重写**：只改共识错误所在的最小单元，
复查**只覆盖改动行 ± 同节上下文**，报告里会写明「这不是全文复查」。

用法
====
    # 单跑（走共享 api_config.json，默认 decompose-then-judge + 2 次独立评审）
    python steps/06b_content_review/content_review.py data/数学分析/3

    # 离线：不调模型，只出报告（状态 not_reviewed，不阻断编译）
    python steps/06b_content_review/content_review.py data/数学分析/3 --skip-model

    # 换工作流/聚合
    python steps/06b_content_review/content_review.py data/数学分析/3 \
        --workflow repeat-and-aggregate --runs 3 --aggregate consistency

    # 按已有报告打局部补丁（改最小单元 → 只复查改动区域 → 通过才提交）
    python steps/06b_content_review/content_review.py data/数学分析/3 --patch
"""
from __future__ import annotations

import os

import argparse
import datetime as _dt
import hashlib
import json
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))

import local_patch as LPATCH     # noqa: E402
import proofgrader_lite as PGL  # noqa: E402

REPORT_NAME = "content_review.json"
MARKDOWN_NAME = "content_review.md"
#: 报告结构版本与评审语义版本。**任一改动评审语义都要抬 REPORT_VERSION**：
#: run.sh 通过本模块的 verdict() 复用报告，旧报告自然失效，不会出现
#: 「Bash 里记的版本号和 Python 里的对不上」。
#:
#: pgl-3：共识问题改为**局部补丁**（只改错误所在的最小单元，复查只覆盖改动
#: 范围+上下文）。pgl-2 的「通过」报告来自全文评审+全文重写，语义不同，必须
#: 作废重跑；pgl-2 的「有错」报告同样不能直接拿来打补丁（定位与范围规则已变）。
#:
#: pgl-4：严格共识之外**追加一次定点复核**（证据充分但引文长度/类别/相邻句位置
#: 凑不齐严格共识时，把已定位线索交给一次独立复核；来源标 focus_review）。
#: pgl-3 的「通过」报告没有经过这层复核，语义不同，必须作废重跑。
SCHEMA_VERSION = 3
REPORT_VERSION = "pgl-4"

#: 分块预算：块太大容易超上下文，太小会把一段推导切碎。
DEFAULT_BLOCK_LINES = 80
DEFAULT_BLOCK_CHARS = 6000
DEFAULT_REVIEW_MAX_TOKENS = 8192
#: 每块最多附多少条 fuse 证据（防止一块吃掉整个上下文）。
MAX_EVIDENCE = 12
#: pending 上限：真出问题也是同一类，多了只是刷屏（截断条数如实进报告）。
MAX_PENDING = 200

_DISPLAY_OPEN = re.compile(r"\\begin\{(equation\*?|align\*?|gather\*?|flalign\*?|"
                           r"multline\*?|eqnarray\*?|displaymath|math|array|cases|"
                           r"matrix|pmatrix|bmatrix|vmatrix|Vmatrix|smallmatrix|"
                           r"split|aligned|gathered|center)\}")
#: 写稿端 ``fit_width`` 的产物：``\adjustbox{max width=\linewidth}{$\displaystyle
#: …$}``。**独立行开启**、以 ``$}`` 收尾，中间常含 ``\begin{aligned}`` 等环境；
#: 真实讲义里大量出现，必须整块当原子单元，不能按行切开。
_ADJUSTBOX_OPEN = re.compile(r"\\adjustbox\{[^{}]*\}\{\$\\displaystyle\b")
_ADJUSTBOX_CLOSE = "$}"
_HEADING = re.compile(r"\\(section|subsection|subsubsection|paragraph)\*?\s*"
                      r"(?:\[[^\]]*\])?\{")
_NOISE = re.compile(r"^\s*(?:\\hypertarget\{[^}]*\}\{\}|\\label\{[^}]*\}|"
                    r"\\begin\{document\}|\\end\{document\}|\\clearpage|\\newpage|"
                    r"\\maketitle|\\tableofcontents)\s*$")


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _norm(text: str) -> str:
    r"""比对用的归一化：去空白、去 ``\left``/``\right``、去行尾标点。"""
    s = str(text or "")
    s = s.replace("\\left", "").replace("\\right", "")
    s = re.sub(r"[\s{}]", "", s)
    s = re.sub(r"[。，、；;,.\s]+$", "", s)
    return s


# ═══════════════════════════════════════════════════════════════════════
# notes.tex 扫描：行号、标题、原子单元（行间公式不拆开）
# ═══════════════════════════════════════════════════════════════════════
def _brace_arg(text: str, start: int) -> str:
    """从 ``text[start] == '{'`` 起取平衡花括号里的内容。"""
    depth, i = 0, start
    while i < len(text):
        ch = text[i]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[start + 1:i]
        i += 1
    return text[start + 1:]


def scan_notes(path: Path) -> dict:
    """读 notes.tex，返回行号/标题/分块单元；不做 TeX 语法判断。

    标题分两层：

    * ``sections`` —— **只收主 ``\\section``**，供报告 ``notes.sections`` 用。
      写稿端（``json_to_tex.apply_feedback``）就是按这一层把 ``tex_line`` 换成
      「要改哪一节」，混进 subsection 会让同一条错误命中不了任何节的反馈。
    * ``headings`` —— 全部层级（含 subsection 等），只用于给评审提供局部副标题
      与就近上下文；进不了反馈匹配。
    """
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    lines = text.split("\n")
    # 只评审正文：导言区（documentclass/usepackage/宏定义）不参与
    body_start = 0
    for i, line in enumerate(lines):
        if r"\begin{document}" in line:
            body_start = i + 1
            break
    headings = []
    for i in range(body_start, len(lines)):
        m = _HEADING.search(lines[i])
        if not m:
            continue
        arg = _brace_arg(lines[i], m.end() - 1)
        title = re.sub(r"\\[A-Za-z]+", "", arg).strip()
        level = {"section": 1, "subsection": 2, "subsubsection": 3,
                 "paragraph": 4}[m.group(1)]
        headings.append({"title": title, "line": i + 1, "level": level})
    sections = [h for h in headings if h["level"] == 1]
    if not sections:
        # 没有主节（无标题讲义）：整篇算一节，标题留空，反馈走全局兜底
        sections = [{"title": "", "line": body_start + 1, "level": 1}]
    if not headings:
        headings = list(sections)

    def _latest(items: list[dict], line_no: int) -> dict:
        cur = {"title": "", "line": 0, "level": 1}
        for s in items:
            if s["line"] <= line_no:
                cur = s
            else:
                break
        return cur

    def section_at(line_no: int) -> dict:
        """最近的主节（写稿反馈匹配用这个）。"""
        return _latest(sections, line_no)

    def heading_at(line_no: int) -> dict:
        """最近的标题（含副标题，评审显示用）。"""
        return _latest(headings, line_no)

    # 原子单元：行间公式整块不拆；其余按单行。空行/纯结构行直接省略（行号不变）。
    units: list[dict] = []
    i = body_start
    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped == r"\end{document}":
            break
        m = _ADJUSTBOX_OPEN.search(line)
        if m:
            # fit_width 盒子：从本行的 `$\displaystyle` 起到某行的 `$}` 为止
            j = i
            if not line.rstrip().endswith(_ADJUSTBOX_CLOSE):
                j = i + 1
                while j < len(lines) and not lines[j].rstrip().endswith(
                        _ADJUSTBOX_CLOSE):
                    j += 1
                j = min(j, len(lines) - 1)
            units.append({"start": i + 1, "end": j + 1})
            i = j + 1
            continue
        m = _DISPLAY_OPEN.search(line)
        if m:
            env = m.group(1)
            close = r"\end{%s}" % env
            if close in line[m.end():]:
                units.append({"start": i + 1, "end": i + 1})
                i += 1
                continue
            j = i + 1
            while j < len(lines) and close not in lines[j]:
                j += 1
            units.append({"start": i + 1, "end": min(j, len(lines) - 1) + 1
                          if j < len(lines) else len(lines)})
            i = j + 1
            continue
        if stripped.startswith("$$") or stripped.startswith(r"\["):
            closer = "$$" if stripped.startswith("$$") else r"\]"
            if closer in stripped[2:]:
                units.append({"start": i + 1, "end": i + 1})
                i += 1
                continue
            j = i + 1
            while j < len(lines) and closer not in lines[j]:
                j += 1
            units.append({"start": i + 1, "end": min(j, len(lines) - 1) + 1
                          if j < len(lines) else len(lines)})
            i = j + 1
            continue
        if stripped and not _NOISE.match(line):
            units.append({"start": i + 1, "end": i + 1})
        i += 1

    return {"path": str(path), "text": text, "lines": lines,
            "n_lines": len(lines), "body_start": body_start + 1,
            "sections": sections, "headings": headings, "units": units,
            "section_at": section_at, "heading_at": heading_at}


_SEMANTIC_HEAD_ENV_RE = re.compile(
    r"\\begin\{(theorem|lemma|proposition|corollary|example|definition)\*?\}"
)
_SEMANTIC_BODY_ENV_RE = re.compile(r"\\begin\{(proof|solution)\*?\}")
_SEMANTIC_END_ENV_RE = re.compile(
    r"\\end\{(theorem|lemma|proposition|corollary|example|definition|proof|solution)\*?\}"
)


def build_blocks(scan: dict, *, max_lines: int = DEFAULT_BLOCK_LINES,
                 max_chars: int = DEFAULT_BLOCK_CHARS) -> list[dict]:
    """数学语义切块：保持定理+证明、例题+解答的完整性，避免单块堆砌过多命题撑爆推理预算。

    规则：
    1. 保持 100% 行覆盖、0% 重复、不跨主节、不切断行间公式；
    2. 遇到新的定理/引理/命题/推论/例题/定义时，若当前块已含实质数学环境或正文 >=12 行则切块；
    3. 定理/例题后紧跟的 proof/solution 优先与其合并在同一语义块（超长证明按空行/段落边界拆分）；
    4. 普通叙述段落照常合并至 max_lines/max_chars，不逐句拆块。
    """
    lines = scan["lines"]
    heading_lines = {s["line"] for s in scan["sections"]}
    blocks: list[dict] = []
    cur: list[dict] = []
    n_chars = 0
    cur_has_math_env = False
    cur_awaiting_proof = False
    in_env_depth = 0
    # 含数学环境的语义块与普通块均控制单块行数，避免百行大块撑爆推理预算
    sem_max_lines = min(max_lines, 50)
    sem_max_chars = min(max_chars, 3800)
    prose_max_lines = min(max_lines, 52)
    prose_max_chars = min(max_chars, 4000)

    def flush():
        nonlocal cur, n_chars, cur_has_math_env, cur_awaiting_proof
        if not cur:
            return
        sec = scan["section_at"](cur[0]["line"])
        near = [h for h in scan["headings"]
                if cur[0]["line"] <= h["line"] <= cur[-1]["line"] + 3]
        blocks.append({
            "title": sec["title"],
            "section_line": sec["line"],
            # 评审看到的局部副标题（含 subsection）；写稿反馈只认主节标题
            "headings": near,
            "lines": cur,
        })
        cur, n_chars = [], 0
        cur_has_math_env = False
        cur_awaiting_proof = False

    for unit in scan["units"]:
        start, end = unit["start"], unit["end"]
        chunk = [{"line": n, "text": lines[n - 1]} for n in range(start, end + 1)]
        chunk_text = "\n".join(x["text"] for x in chunk)
        add = sum(len(x["text"]) + 8 for x in chunk)

        starts_head_env = bool(_SEMANTIC_HEAD_ENV_RE.search(chunk_text))
        starts_proof_env = bool(_SEMANTIC_BODY_ENV_RE.search(chunk_text))
        ends_sem_env = bool(_SEMANTIC_END_ENV_RE.search(chunk_text))

        # 遇到新的主节就从这里断开
        if cur and start in heading_lines:
            flush()
            in_env_depth = 0

        # 处于顶层（不在环境内部）遇到新的定理/例题/定义：若当前块已有数学环境或较长正文，独立成块
        if cur and in_env_depth == 0 and starts_head_env:
            if cur_has_math_env or len(cur) >= 12:
                flush()

        # 若当前块刚结束了一个定理/例题且紧跟 proof/solution：允许合并到同一语义块（放宽至 max_lines）
        eff_max_lines = max_lines if (cur_awaiting_proof and starts_proof_env) else (
            sem_max_lines if cur_has_math_env else prose_max_lines
        )
        eff_max_chars = max_chars if (cur_awaiting_proof and starts_proof_env) else (
            sem_max_chars if cur_has_math_env else prose_max_chars
        )

        # 超长证明（in_env_depth > 0）只在空行边界且超出上限时才拆分
        if cur and (len(cur) + len(chunk) > eff_max_lines or n_chars + add > eff_max_chars):
            if in_env_depth == 0 or not chunk_text.strip():
                flush()

        cur.extend(chunk)
        n_chars += add

        # 更新数学环境嵌套深度
        for m in re.finditer(r"\\(begin|end)\{(theorem|lemma|proposition|corollary|example|definition|proof|solution)\*?\}", chunk_text):
            if m.group(1) == "begin":
                in_env_depth += 1
                cur_has_math_env = True
            else:
                in_env_depth = max(0, in_env_depth - 1)

        if starts_head_env and not starts_proof_env:
            cur_awaiting_proof = True
        elif starts_proof_env:
            cur_awaiting_proof = False
        elif in_env_depth == 0 and chunk_text.strip() and not ends_sem_env:
            cur_awaiting_proof = False

        if in_env_depth == 0 and (len(cur) >= eff_max_lines or n_chars >= eff_max_chars):
            flush()
    flush()
    return blocks


# ═══════════════════════════════════════════════════════════════════════
# fuse 证据
# ═══════════════════════════════════════════════════════════════════════
_EVIDENCE_KINDS = ("formula", "text", "speech")


def load_fuse(fuse_path: Path) -> dict:
    try:
        doc = json.loads(Path(fuse_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"sections": [], "found": False}
    if not isinstance(doc, dict):
        return {"sections": [], "found": False}
    doc["found"] = True
    return doc


def build_evidence_index(fuse: dict) -> list[dict]:
    """把 fuse 块摊平成可检索的证据条目（带节标题与时间）。"""
    out: list[dict] = []
    for sec in fuse.get("sections") or []:
        if not isinstance(sec, dict):
            continue
        for blk in sec.get("blocks") or []:
            if not isinstance(blk, dict):
                continue
            kind = str(blk.get("kind") or "text")
            if kind not in _EVIDENCE_KINDS:
                continue
            text = str(blk.get("text") or "").strip()
            if not text:
                continue
            out.append({
                "kind": kind,
                "src": str(blk.get("src") or ""),
                "t": blk.get("t"),
                "clock": PGL._fmt_clock(blk.get("t")),
                "text": text,
                "section": str(sec.get("title") or ""),
                "norm": _norm(text),
            })
    return out


def attach_evidence(block: dict, index: list[dict]) -> list[dict]:
    """给一块配证据：先按文本对齐（板书原文=讲义原文），再退回本节讲解。"""
    body = _norm("".join(x["text"] for x in block["lines"]))
    picked: list[dict] = []
    seen = set()
    for ev in index:
        if ev["kind"] == "speech" or len(ev["norm"]) < 6:
            continue
        hay = ev["norm"]
        if hay in body or (len(body) >= 8 and body in hay):
            key = (ev["kind"], ev["norm"])
            if key in seen:
                continue
            seen.add(key)
            picked.append({"kind": ev["kind"], "src": ev["src"], "t": ev["t"],
                           "clock": ev["clock"], "text": ev["text"][:240]})
        if len(picked) >= MAX_EVIDENCE:
            break
    if not picked:
        # 没有逐字对齐的板书：补同一节的讲解原话（只当旁证，不当判据）
        title = block.get("title") or ""
        for ev in index:
            if ev["kind"] != "speech" or (title and ev["section"] != title):
                continue
            picked.append({"kind": "speech", "src": ev["src"], "t": ev["t"],
                           "clock": ev["clock"], "text": ev["text"][:200]})
            if len(picked) >= 3:
                break
    return picked


# ═══════════════════════════════════════════════════════════════════════
# 评审配置与报告
# ═══════════════════════════════════════════════════════════════════════
def _short_sha(text: str) -> str:
    return hashlib.sha256(str(text or "").encode("utf-8")).hexdigest()[:16]


def review_config(*, skip_model: bool, api: str, model: str | None,
                  workflow: str, runs: int, aggregate: str,
                  max_tokens: int, temperature: float,
                  block_lines: int, block_chars: int,
                  reference: str | None = None, rubric: str | None = None,
                  focus_review: bool = True) -> dict:
    """评审配置指纹：配置一变，旧报告就不能复用（``verdict`` 会比对）。

    端点只留 **base_url 的哈希**，不存 URL/密钥（报告可能被下载、被提交）；
    换端点等于换了评审者，报告必须失效。reference/rubric 同理存哈希。
    """
    resolved = ""
    base_url = ""
    endpoint_error = ""
    if not skip_model:
        try:
            ep = PGL.resolve_endpoint(api, model)
            resolved, base_url = ep["model"], ep["base_url"]
        except PGL.Unavailable as exc:
            endpoint_error = str(exc)[:200]
    cfg = {
        "engine": PGL.SCHEMA,
        "report_version": REPORT_VERSION,
        "mode": "offline" if skip_model else "model",
        "workflow": workflow,
        "runs": 1 if workflow in ("single", "reflect-and-revise") else int(runs),
        "aggregate": aggregate,
        "model": "" if skip_model else resolved,
        "endpoint_id": _short_sha(base_url) if base_url else "",
        "max_tokens": int(max_tokens),
        "temperature": round(float(temperature), 3),
        "block_lines": int(block_lines),
        "block_chars": int(block_chars),
        "reference_id": _short_sha(reference) if reference else "",
        "rubric_id": _short_sha(rubric) if rubric else "",
        # 定点复核会改变「什么算问题」，必须进指纹：否则旧的严格报告会被复用
        "focus_review": bool(focus_review),
    }
    blob = json.dumps(cfg, sort_keys=True, ensure_ascii=False).encode("utf-8")
    cfg["id"] = hashlib.sha256(blob).hexdigest()[:16]
    if endpoint_error:
        cfg["endpoint_error"] = endpoint_error
    return cfg


def _local_heading(block: dict, line: int) -> str:
    """块内的局部副标题（评审显示用）；写稿反馈只认 ``section``。"""
    cur = ""
    for h in block.get("headings") or []:
        if int(h.get("line") or 0) <= line:
            cur = str(h.get("title") or "")
    return cur


def _error_entry(item: dict, section: str, block: dict) -> dict:
    """把共识项翻成写稿端认的 ``confirmed_errors`` 条目。"""
    ev = item.get("evidence") or {}
    check = str(item.get("check") or "")
    return {
        "tex_line": item.get("tex_line"),
        "tex_line_end": item.get("tex_line_end"),
        "section": section,
        "subsection": _local_heading(block, int(item.get("tex_line") or 0)),
        "quote": str(item.get("quote") or "")[:300],
        "reason": str(item.get("reason") or ""),
        "category": item.get("category") or "",
        "category_label": item.get("category_label") or "",
        "check": check,
        # 写稿端 load_feedback 会把 counterexample 显示成「复核：」，保持可读
        "counterexample": check,
        "evidence": {
            "src": ev.get("src") or "",
            "t": ev.get("t"),
            "clock": ev.get("clock") or "",
            "excerpt": ev.get("excerpt") or "",
            **({
                "time_corrected": True,
                "model_claimed_t": ev.get("model_claimed_t"),
                "model_claimed_clock": ev.get("model_claimed_clock") or "",
                "time_anomaly": ev.get("time_anomaly") or "",
            } if ev.get("time_corrected") else {}),
        },
        "votes": item.get("votes"),
        "raw_votes": item.get("raw_votes"),
        "cluster_votes": item.get("cluster_votes"),
        "verified_votes": item.get("verified_votes"),
        "independent_votes": item.get("independent_votes"),
        "lanes": item.get("lanes") or [],
        **({k: item[k] for k in (
            "check_type", "verification", "conclusion", "defender_skipped",
            "first_review_suggested_fix", "focus_suggested_fix",
        ) if item.get(k)}),
        # 来源：严格共识 vs 定点复核。**不能**把复核伪装成两轮严格一致，
        # 报告要能一眼分清这条是怎么进来的。
        "provenance": item.get("provenance") or "strict_consensus",
        "agreement": item.get("agreement") or "strict",
        "clue_origins": item.get("clue_origins") or [],
        "clue_tex_line": item.get("clue_tex_line"),
        "attributed_to_root": bool(item.get("attributed_to_root")),
        # 能进这份清单的前提就是每条评审线都给了 high + 可复核依据；
        # 显式记下来，读报告的人不必回推
        "confidence": "high",
        "block": {"line_start": block["lines"][0]["line"],
                  "line_end": block["lines"][-1]["line"]},
        "confirmed": True,
    }


def _pending_entry(item: dict, section: str, block: dict) -> dict:
    ev = item.get("evidence") or {}
    return {
        "tex_line": item.get("tex_line"),
        "section": section,
        "subsection": _local_heading(block, int(item.get("tex_line") or 0)),
        "quote": str(item.get("quote") or "")[:300],
        "reason": str(item.get("reason") or ""),
        "category": item.get("category") or "",
        "category_label": item.get("category_label") or "",
        "check": str(item.get("check") or ""),
        "votes": item.get("votes"),
        "raw_votes": item.get("raw_votes"),
        "cluster_votes": item.get("cluster_votes"),
        "verified_votes": item.get("verified_votes"),
        "independent_votes": item.get("independent_votes"),
        "duplicates_ignored": item.get("duplicates_ignored") or 0,
        "lanes": item.get("lanes") or [],
        "confidence": item.get("confidence") or "low",
        "uncertainty": item.get("uncertainty") or "",
        "evidence": {
            "src": ev.get("src") or "",
            "t": ev.get("t"),
            "clock": ev.get("clock") or "",
            "excerpt": ev.get("excerpt") or "",
            **({
                "time_corrected": True,
                "model_claimed_t": ev.get("model_claimed_t"),
                "model_claimed_clock": ev.get("model_claimed_clock") or "",
                "time_anomaly": ev.get("time_anomaly") or "",
            } if ev.get("time_corrected") else {}),
        },
        "why_pending": item.get("why_pending") or "",
        "invalid": bool(item.get("invalid")),
        "block": {"line_start": block["lines"][0]["line"],
                  "line_end": block["lines"][-1]["line"]},
        "focus_verdict": item.get("focus_verdict") or "",
        "focus_why": item.get("focus_why") or "",
        "confirmed": False,
    }


_UNDERLINE_CMD_RE = re.compile(r"\\(?:underline|uline|uuline|uwave|underbar)\s*\{")
_BLANK_UNDERLINE_INNER_RE = re.compile(
    r"^(?:\s|\\(?:hspace\*?\{[^{}]*\}|quad|qquad|enspace|thinspace|,|;|!|\s|phantom\{[^{}]*\}))*$"
)
_KEEP_UNDERLINE_INNER = frozenset({r"\lim", r"\int"})


def _extract_brace_arg(text: str, open_idx: int) -> tuple[str, int] | None:
    if open_idx >= len(text) or text[open_idx] != "{":
        return None
    depth = 0
    i = open_idx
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
                return text[open_idx + 1:i], i
        i += 1
    return None


def _find_unnecessary_underlines(block: dict) -> list[dict]:
    """确定性扫描块内残留的不必要板书下划线（``\\underline{...}`` / ``\\uline{...}`` 等），
    保留 ``\\underbrace`` 与下极限/下积分（``\\underline{\\lim}`` / ``\\underline{\\int}``）。"""
    out: list[dict] = []
    for row in block.get("lines") or []:
        ln = int(row.get("line") or 0)
        text = str(row.get("text") or "")
        if not ln or text.lstrip().startswith("%") or not _UNDERLINE_CMD_RE.search(text):
            continue
        for m in _UNDERLINE_CMD_RE.finditer(text):
            res = _extract_brace_arg(text, m.end() - 1)
            if res is None:
                continue
            inner, close_idx = res
            inner_s = inner.strip()
            if inner_s in _KEEP_UNDERLINE_INNER:
                continue
            full_cmd = text[m.start():close_idx + 1]
            if _BLANK_UNDERLINE_INNER_RE.fullmatch(inner_s):
                reason = (
                    "公式包含空白下划线占位（%s），属于板书横线/空缺 OCR 残片，影响讲义可读性，"
                    "应结合上下文补全真实表达式或删除该残损公式。" % full_cmd
                )
                check = "将空白占位 %s 替换为真实数学表达式，或移除无法还原的残损公式行。" % full_cmd
            else:
                reason = (
                    "板书强调下划线 %s 在印刷讲义中属于多余装饰，影响公式可读性，"
                    "应去掉下划线命令仅保留内部表达式。" % full_cmd
                )
                check = "应将 %s 改为 %s。" % (full_cmd, inner)
            out.append({
                "tex_line": ln,
                "tex_line_end": ln,
                "quote": full_cmd[:300],
                "category": "formula_error",
                "category_label": PGL.CATEGORY_LABELS.get("formula_error", "公式算错/变形错误"),
                "reason": reason,
                "check": check,
                "votes": 2,
                "independent_votes": 2,
                "lanes": ["deterministic"],
                "provenance": "deterministic_check",
                "agreement": "deterministic",
            })
            break  # 每行报一次即可，避免同行多次重复
    return out


_LEDGER_ENV_RE = re.compile(
    r"\\begin\{(definition|theorem|lemma|proposition|corollary)\*?\}(?:\[([^\]]*)\])?"
)
_LEDGER_PREMISE_RE = re.compile(r"(?:设|记|令|定义|约定|假设)[^。；\n]{2,80}\$[^$\n]{1,60}\$")


def build_symbol_ledger(scan: dict, before_line: int, *,
                        max_entries: int = 12, max_chars: int = 1200) -> str:
    """从全文前序行（``body_start <= line < before_line``）抽取已定义的定理/定义与核心符号前提，
    作为只读跨块上下文注入 ⑥b 评审块，减少跨块引用导致的误报与 pending 噪音。"""
    lines = scan.get("lines") or []
    body_start = int(scan.get("body_start") or 1)
    limit = min(len(lines), max(0, int(before_line) - 1))
    if limit < body_start:
        return ""

    entries: list[str] = []
    seen: set[str] = set()
    i = body_start
    while i <= limit:
        raw = lines[i - 1].strip()
        m = _LEDGER_ENV_RE.search(raw)
        if m:
            env, title = m.group(1), (m.group(2) or "").strip()
            snippet_parts: list[str] = []
            for k in range(i + 1, min(limit + 1, i + 4)):
                nxt = lines[k - 1].strip()
                if not nxt or nxt.startswith(r"\end{"):
                    break
                if nxt.startswith(r"\begin{"):
                    continue
                snippet_parts.append(nxt)
                if len(" ".join(snippet_parts)) >= 90:
                    break
            body = re.sub(r"\\tsmarkcopy\{[^}]*\}\{([^}]*)\}", r"\1", " ".join(snippet_parts))
            body = " ".join(body.split())[:110]
            label = f"{env}·{title}" if title else env
            entry = f"- L{i} [{label}] {body}" if body else f"- L{i} [{label}]"
            if entry not in seen:
                seen.add(entry)
                entries.append(entry)
        else:
            clean = re.sub(r"\\tsmarkcopy\{[^}]*\}\{([^}]*)\}", r"\1", raw)
            mp = _LEDGER_PREMISE_RE.search(clean)
            if mp:
                frag = " ".join(mp.group(0).split())[:100]
                entry = f"- L{i} [记号/前提] {frag}"
                if entry not in seen:
                    seen.add(entry)
                    entries.append(entry)
        i += 1

    if not entries:
        return ""
    # 优先保留最近的 max_entries 条，保证紧邻前文的前提不被挤掉
    picked = entries[-max_entries:]
    out: list[str] = []
    used = 0
    for item in picked:
        if used + len(item) + 1 > max_chars:
            break
        out.append(item)
        used += len(item) + 1
    return "\n".join(out)


_MATH_DENSE_RE = re.compile(
    r"\\begin\{(?:theorem|lemma|proposition|corollary|proof|definition|equation|align|gather|cases|array|pmatrix|bmatrix)\*?\}"
    r"|\\\[|\$\$|\\frac|\\sum|\\int|\\lim|\\sqrt|\\forall|\\exists|\\Rightarrow|\\iff"
)


_DERIVATION_RE = re.compile(r"\\(?:Long)?(?:Rightarrow|Leftrightarrow|iff|implies)\b")
_HIGH_RISK_RE_REVIEW_ENV_RE = re.compile(
    r"\\begin\{(?:theorem|lemma|proposition|corollary|proof|example|solution)\*?\}"
)


def _is_high_risk_block(block: dict, evidence: list[dict] | None = None) -> bool:
    """内容风险分级：
    - 高风险（强制双路精审）：定理/引理/推论/证明/例题/多行公式环境、多步推导（= >= 3 或蕴含箭头）、
      或 OCR×ASR 证据存在冲突标记的块；
    - 普通块（单路快筛 + 疑似升级 + 10% 抽检）：纯叙述、课堂介绍、一般概念解释、简单单行公式。
    """
    txt = "\n".join(str(r.get("text") or "") for r in (block.get("lines") or []))
    if _MATH_DENSE_RE.search(txt) or _DERIVATION_RE.search(txt):
        return True
    if txt.count("=") >= 3:
        return True
    for ev in (evidence or []):
        if isinstance(ev, dict):
            if ev.get("conflict") or "冲突" in str(ev.get("note") or "") or "conflict" in str(ev.get("kind") or "").lower():
                return True
    return False


def _spot_check_ordinary_block(block: dict, rate: float = 0.10) -> bool:
    """对快筛通过的普通块按固定比例（默认 10%）做确定性抽检精审，控制漏检率。"""
    if rate <= 0:
        return False
    lines = block.get("lines") or []
    key = "%s:%s:%s" % (
        block.get("title") or "",
        lines[0].get("line") if lines else 0,
        len(lines),
    )
    bucket = hashlib.sha256(key.encode("utf-8")).digest()[0] / 256.0
    return bucket < rate


def _needs_dual_re_review(focus_blocks: list[dict], applied_patches: list[dict],
                          all_errors: list[dict], repair_round_no: int = 0) -> bool:
    """按修改类型决定复查强度：
    - 整例/小节重写（第 3 轮）、定理条件（missing_condition）、证明缺口（proof_gap）、
      或改动区含定理/证明/例题环境 → 强制双路独立复查；
    - 简单笔误/局部单公式修补 → 允许单路低温定向复查（省 75% 复查 token 并减少随机误拒）。
    """
    if repair_round_no >= 3:
        return True
    for p in (applied_patches or []):
        if p.get("tier") in ("tier2_math_env", "tier3_atomic_joint"):
            return True
        for idx in (p.get("errors") or []):
            if 0 <= idx < len(all_errors):
                cat = str(all_errors[idx].get("category") or "")
                if cat in ("proof_gap", "missing_condition"):
                    return True
    for b in (focus_blocks or []):
        txt = "\n".join(str(r.get("text") or "") for r in (b.get("lines") or []))
        if _HIGH_RISK_RE_REVIEW_ENV_RE.search(txt):
            return True
    return False


def run_review(scan: dict, index: list[dict], *, complete, cfg: dict,
               reference=None, rubric=None, progress=None,
               blocks: list[dict] | None = None) -> dict:
    """逐块评审；返回 ``{blocks, confirmed, pending, failures, status, ...}``。

    ``blocks`` 缺省时按全文切块；局部复查传 :func:`build_focus_blocks` 的结果，
    此时**只评这些行**，报告里的 ``coverage.scope`` 会如实写明不是全文评审。
    """
    if blocks is None:
        blocks = build_blocks(scan, max_lines=cfg["block_lines"],
                              max_chars=cfg["block_chars"])
    confirmed: list[dict] = []
    pending: list[dict] = []
    failures: list[dict] = []
    per_block: list[dict] = []
    scores: list[int] = []
    lanes_ok = 0
    n_lines = 0

    # 对真实远端 HTTP 端点（complete.is_remote_http=True）启用分块并发，把长讲义耗时压缩 ~4×；
    # 测试里的假回调与本地 127.0.0.1 假端点保持严格串行以维持顺序确定性。
    workers = int(cfg.get("workers") or os.environ.get("CONTENT_REVIEW_WORKERS") or 4)
    use_parallel = (
        complete is not None
        and bool(getattr(complete, "is_remote_http", False))
        and len(blocks) > 1
        and workers > 1
    )

    def _eval_one(pair: tuple[int, dict]):
        i, block = pair
        evidence = attach_evidence(block, index)
        ctx_ledger = build_symbol_ledger(scan, block["lines"][0]["line"]) if block.get("lines") else ""
        payload = {"title": block["title"], "lines": block["lines"],
                   "evidence": evidence, "context": ctx_ledger}
        try:
            # 内容风险分级漏斗（仅远端 HTTP 模型启用）：
            # 普通块先走 1 次轻量单路快筛；零疑点则按 10% 抽检精审，其余直接放行；
            # 若快筛报出任何疑点或未成功，立即升级完整双路独立精审。
            if (getattr(complete, "is_remote_http", False)
                    and cfg["workflow"] in ("decompose-then-judge", "repeat-and-aggregate")
                    and not _is_high_risk_block(block, evidence)):
                fast = PGL.review(payload, complete=complete, workflow="single", runs=1,
                                  aggregate=cfg["aggregate"], reference=reference,
                                  rubric=rubric, focus=False)
                if fast["status"] == "ok" and not fast.get("items"):
                    spot_rate = float(os.environ.get("CONTENT_REVIEW_SPOT_CHECK_RATE", "0.10") or 0.10)
                    if not _spot_check_ordinary_block(block, rate=spot_rate):
                        return i, block, evidence, fast, None
            res = PGL.review(payload, complete=complete,
                             workflow=cfg["workflow"], runs=cfg["runs"],
                             aggregate=cfg["aggregate"],
                             reference=reference, rubric=rubric,
                             focus=cfg.get("focus_review", True))
            # 远端单块截断/失败导致非 ok 时：_call_json 已做过单次扩容（8192→16384）重试，
            # 若仍未完成且块行数 >= 20，直接拆分为两半重审；仍未完成则标记 unreviewed，绝不静默放行。
            if getattr(complete, "is_remote_http", False) and res.get("status") != "ok":
                if len(block.get("lines") or []) >= 20:
                    blines = block["lines"]
                    mid = len(blines) // 2
                    sub_ok = True
                    merged_c, merged_p, merged_f, merged_s = [], [], [], []
                    n_valid_tot, n_failed_tot = 0, 0
                    for sub_lines in (blines[:mid], blines[mid:]):
                        sub_blk = dict(block, lines=sub_lines)
                        sub_ev = attach_evidence(sub_blk, index)
                        sub_ctx = build_symbol_ledger(scan, sub_lines[0]["line"]) if sub_lines else ""
                        sub_payload = {"title": sub_blk["title"], "lines": sub_lines,
                                       "evidence": sub_ev, "context": sub_ctx}
                        sr = PGL.review(sub_payload, complete=complete,
                                        workflow=cfg["workflow"], runs=cfg["runs"],
                                        aggregate=cfg["aggregate"],
                                        reference=reference, rubric=rubric,
                                        focus=cfg.get("focus_review", True))
                        merged_c.extend(sr.get("consensus") or [])
                        merged_p.extend(sr.get("pending") or [])
                        merged_f.extend(sr.get("failures") or [])
                        sc = sr.get("score") or {}
                        if sc.get("value") is not None:
                            merged_s.append(sc["value"])
                        n_valid_tot += int(sc.get("n_valid") or 0)
                        n_failed_tot += int(sc.get("n_failed") or 0)
                        if sr.get("status") != "ok":
                            sub_ok = False
                    res = dict(res)
                    res["consensus"] = merged_c
                    res["pending"] = merged_p
                    res["failures"] = merged_f
                    res["status"] = "ok" if sub_ok else "unreviewed"
                    res["score"] = {
                        "aggregate": cfg["aggregate"],
                        "value": (round(sum(merged_s) / len(merged_s), 2) if merged_s else None),
                        "per_run": merged_s,
                        "n_valid": n_valid_tot,
                        "n_failed": n_failed_tot,
                        "advisory": True,
                    }
                else:
                    res = dict(res)
                    res["status"] = "unreviewed"
            return i, block, evidence, res, None
        except Exception as exc:                       # noqa: BLE001
            return i, block, evidence, None, exc

    if use_parallel:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(workers, len(blocks))) as pool:
            evaluated = list(pool.map(_eval_one, list(enumerate(blocks, 1))))
    else:
        evaluated = [_eval_one(pair) for pair in enumerate(blocks, 1)]

    for i, block, evidence, res, exc in evaluated:
        n_lines += len(block["lines"])
        if exc is not None:
            # 内核自身崩了 = 程序故障：不能当成「这块没问题」
            failures.append({"stage": "review", "kind": "program",
                             "reason": "%s: %s" % (type(exc).__name__,
                                                   str(exc)[:300]),
                             "block": {"line_start": block["lines"][0]["line"],
                                       "line_end": block["lines"][-1]["line"]}})
            per_block.append({"index": i, "status": "failed",
                              "line_start": block["lines"][0]["line"],
                              "line_end": block["lines"][-1]["line"],
                              "lines": len(block["lines"]),
                              "title": block["title"],
                              "score": None, "consensus": 0, "pending": 0,
                              "failures": 1})
            continue

        # 主节标题：写稿端按它匹配反馈，必须是 \section 层级
        section = block["title"] or scan["section_at"](
            block["lines"][0]["line"])["title"]
        seen_det: set[int] = set()
        for item in res["consensus"]:
            confirmed.append(_error_entry(item, section, block))
            if item.get("tex_line") is not None:
                seen_det.add(int(item["tex_line"]))
        det_hits = 0
        if res["status"] != "not_run":
            for item in _find_unnecessary_underlines(block):
                if int(item["tex_line"]) not in seen_det:
                    confirmed.append(_error_entry(item, section, block))
                    det_hits += 1
        for item in res["pending"]:
            if len(pending) < MAX_PENDING:
                pending.append(_pending_entry(item, section, block))
        for f in res["failures"]:
            failures.append({**f, "block": {"line_start": block["lines"][0]["line"],
                                            "line_end": block["lines"][-1]["line"]}})
        if res["status"] == "ok":
            lanes_ok += 1
        if isinstance(res["score"]["value"], (int, float)):
            scores.append(res["score"]["value"])
        per_block.append({
            "index": i, "status": res["status"],
            "line_start": block["lines"][0]["line"],
            "line_end": block["lines"][-1]["line"],
            "lines": len(block["lines"]), "title": block["title"],
            "evidence": len(evidence),
            "score": res["score"]["value"], "per_run": res["score"]["per_run"],
            "n_valid": res["score"]["n_valid"], "n_failed": res["score"]["n_failed"],
            "consensus": len(res["consensus"]) + det_hits, "pending": len(res["pending"]),
            "failures": len(res["failures"]),
            # 定点复核的逐块轨迹：候选数/成立数/否定数/是否失败
            "focus": res.get("focus") or {},
        })
        if progress:
            progress(i, len(blocks), per_block[-1])

    total_pending = len(pending)
    status, reason = _review_status(cfg, blocks, per_block, lanes_ok, failures)

    telemetry = complete.get_stats() if callable(getattr(complete, "get_stats", None)) else {}
    return {
        "blocks": blocks, "per_block": per_block, "confirmed": confirmed,
        "pending": pending, "pending_truncated": max(0, total_pending - len(pending)),
        "failures": failures, "review_status": status, "review_status_reason": reason,
        "n_lines": n_lines, "block_scores": scores, "telemetry": telemetry,
    }


#: 失败类型归类：决定「整块没评完」时到底报不可用还是报故障。
_TRANSPORT_KINDS = frozenset({"unavailable", "not_run"})
_PROGRAM_KINDS = frozenset({"program"})


def _review_status(cfg: dict, blocks: list[dict], per_block: list[dict],
                   lanes_ok: int, failures: list[dict]) -> tuple[str, str]:
    """把「逐块结果」归成报告级状态。

    关键区分（绝不能一概算 unavailable，那会让程序 bug 被当成「端点临时故障」
    而按宽松约定放行）：

    * 全部未完成且失败都是**传输/未配置** → ``unavailable``（旧放行约定）；
    * 全部未完成但含**解析失败/程序错误** → ``failed``（不放行、更不自动改稿）；
    * 部分评完 → ``partial``（同样不放行自动改稿）。
    """
    if cfg["mode"] == "offline":
        return "not_reviewed", "CONTENT_REVIEW_NO_MODEL=1（离线）：未做模型评审"
    if not blocks:
        return "not_reviewed", "讲义没有可评审的正文块"

    kinds = {str(f.get("kind") or "") for f in failures}
    # 定点复核失败的块也算「没评完」：候选还没被复核，不能说这块干净
    unfinished = [b for b in per_block
                  if b["status"] != "ok"
                  or ((b.get("focus") or {}).get("status") == "failed")]
    if lanes_ok == 0 or len(unfinished) == len(per_block):
        if kinds and kinds <= _TRANSPORT_KINDS:
            return ("unavailable",
                    "所有分块都没能完成评审（端点未配/连不上或超时）：%s"
                    % _first_failure_reason(failures))
        if kinds & _PROGRAM_KINDS:
            return ("failed", "评审程序出错，结果不可用：%s"
                    % _first_failure_reason(failures))
        return ("failed", "所有分块的模型响应都无法解析：%s"
                % _first_failure_reason(failures))
    if unfinished:
        return ("partial", "有 %d/%d 块评审未完成：未覆盖的部分不代表没有问题"
                % (len(unfinished), len(per_block)))
    return "ok", ""


def _focus_coverage(per_block: list[dict]) -> dict:
    """汇总定点复核的逐块轨迹，写进报告 coverage。

    ``failed_blocks>0`` 时报告读起来必须像「有块没复核完」，不能像「都干净」。
    """
    rows = [b.get("focus") or {} for b in per_block]
    live = [r for r in rows if r.get("enabled")]
    if not live:
        return {"enabled": False, "candidates": 0, "promoted": 0,
                "refused": 0, "failed_blocks": 0,
                "note": "未启用定点复核（严格共识路径）"}
    failed = [r for r in live if r.get("status") == "failed"]
    kinds = sorted({str(r.get("failure_kind")) for r in failed
                    if r.get("failure_kind")})
    return {
        "enabled": True,
        "candidates": sum(int(r.get("candidates") or 0) for r in live),
        "promoted": sum(int(r.get("promoted") or 0) for r in live),
        "refused": sum(int(r.get("refused") or 0) for r in live),
        "upheld": sum(int(r.get("upheld") or 0) for r in live),
        "failed_blocks": len(failed),
        "failure_kinds": kinds,
        "note": ("有 %d 块定点复核未完成（%s）：这些块的候选仍为待复核，"
                 "不代表没有问题" % (len(failed), "、".join(kinds) or "未知")
                 if failed else
                 "定点复核只处理严格共识之外的已定位线索；"
                 "成立项来源标 focus_review，不是两轮严格一致"),
    }


def _first_failure_reason(failures: list[dict]) -> str:
    for f in failures:
        why = str(f.get("reason") or "").strip()
        if why:
            return why[:300]
    return "（没有记录到原因）"


def build_focus_blocks(scan: dict, regions: list[dict]) -> list[dict]:
    """只按**给定区域**建块（局部复查用）：不覆盖全文，块号即区域号。"""
    lines = scan["lines"]
    blocks: list[dict] = []
    for r in regions:
        start = max(1, int(r.get("start") or 1))
        end = min(len(lines), int(r.get("end") or start))
        if end < start:
            continue
        chunk = [{"line": n, "text": lines[n - 1]} for n in range(start, end + 1)]
        sec = scan["section_at"](start)
        near = [h for h in scan["headings"] if start <= h["line"] <= end]
        blocks.append({"title": sec["title"], "section_line": sec["line"],
                       "headings": near, "lines": chunk,
                       "changed": r.get("changed") or {}})
    return blocks


def _proposition_coverage(scan: dict, per_block: list[dict]) -> dict:
    """按数学命题环境与中文命题标题统计审稿覆盖率（含 LaTeX 环境、\\paragraph/\\textbf 及行首中文命题标题，防止漏计分母）。"""
    prop_re = re.compile(
        r"\\begin\{(?:theorem|lemma|proposition|corollary|example|definition|proof|remark)\*?\}"
        r"|\\(?:textbf|paragraph|subsubsection)\{(?:定理|引理|命题|推论|性质|例\s*\d*|定义|证明)\b"
        r"|^\s*(?:\\tsmarkcopy\{[^}]*\}\{)?(?:定理|引理|命题|推论|定义|例)\s*[0-9一二三四五六七八九十]"
    )
    ok_spans = [
        (int(b["line_start"]), int(b["line_end"]))
        for b in per_block
        if b.get("status") == "ok"
    ]
    total = 0
    reviewed = 0
    for idx, line in enumerate(scan.get("lines") or [], 1):
        if idx < int(scan.get("body_start") or 1):
            continue
        if prop_re.search(line):
            total += 1
            if any(s <= idx <= e for s, e in ok_spans):
                reviewed += 1
    pct = round(100.0 * reviewed / total, 2) if total else 100.0
    return {"total": total, "reviewed": reviewed, "unreviewed": total - reviewed, "coverage_pct": pct}


def build_report(*, notes_path: Path, fuse_path: Path | None, scan: dict,
                 cfg: dict, result: dict, attempts: list[dict],
                 rewrite: dict, fuse_found: bool, fuse_sha: str,
                 patch: dict | None = None,
                 scope: dict | None = None) -> dict:
    confirmed = result["confirmed"]
    status = "errors" if confirmed else "pass"
    # 评审没完成时绝不能报 pass（否则 run.sh 会把它当「已检查」）
    if not confirmed and result["review_status"] != "ok":
        status = result["review_status"]
    blocks = result["blocks"]
    failed_blocks = sum(1 for b in result["per_block"] if b["status"] != "ok")
    total_blocks = len(blocks)
    reviewed_blocks = total_blocks - failed_blocks
    unreviewed_ranges = [
        [int(b["line_start"]), int(b["line_end"])]
        for b in result["per_block"]
        if b.get("status") != "ok"
    ]
    reviewed_lines = sum(
        int(b.get("lines") or (int(b["line_end"]) - int(b["line_start"]) + 1))
        for b in result["per_block"]
        if b.get("status") == "ok"
    )
    total_body_lines = max(0, int(result.get("n_lines") or 0))
    block_cov_pct = round(100.0 * reviewed_blocks / total_blocks, 2) if total_blocks else 100.0
    unreviewed_block_pct = round(100.0 * failed_blocks / total_blocks, 2) if total_blocks else 0.0
    line_cov_pct = round(100.0 * reviewed_lines / total_body_lines, 2) if total_body_lines else 100.0
    prop_cov = _proposition_coverage(scan, result["per_block"])
    coverage = {
        "engine": PGL.SCHEMA,
        "report_version": REPORT_VERSION,
        "review": {
            "status": result["review_status"],
            "reason": result["review_status_reason"],
            "mode": cfg["mode"],
            "workflow": cfg["workflow"],
            "runs": cfg["runs"],
            "aggregate": cfg["aggregate"],
            "model": cfg["model"],
            "max_tokens": cfg["max_tokens"],
            "config_id": cfg["id"],
            "endpoint_error": cfg.get("endpoint_error") or "",
            "blind_judges": cfg["workflow"] in ("decompose-then-judge",
                                                "repeat-and-aggregate",
                                                "hybrid")
            and cfg["runs"] >= 2,
            # 定点复核汇总：不开时 candidates=0；失败时 failed_blocks 会 >0
            "focus_review": _focus_coverage(result["per_block"]),
            "telemetry": result.get("telemetry") or {},
        },
        "blocks": {
            "total": total_blocks,
            "reviewed": reviewed_blocks,
            "failed": failed_blocks,
            "block_coverage_pct": block_cov_pct,
            "unreviewed_block_pct": unreviewed_block_pct,
            "unreviewed_ranges": unreviewed_ranges,
            "lines": total_body_lines,
            "reviewed_lines": reviewed_lines,
            "line_coverage_pct": line_cov_pct,
            "propositions": prop_cov,
            "proposition_coverage_pct": prop_cov["coverage_pct"],
            "lecture_lines": scan["n_lines"],
            "chunking": {"max_lines": cfg["block_lines"],
                         "max_chars": cfg["block_chars"],
                         "display_math_kept_whole": True,
                         "preamble_excluded": scan["body_start"] - 1},
            "by_section": [{"title": b["title"],
                            "line_start": b["line_start"],
                            "line_end": b["line_end"],
                            "status": b["status"],
                            "score": b["score"]}
                           for b in result["per_block"]],
        },
        "evidence": {
            "available": fuse_found,
            "sha256": fuse_sha,
            "matched_blocks": sum(1 for b in result["per_block"] if b.get("evidence")),
            "note": "" if fuse_found else
            "没有可用 fuse.json：审阅只能按正文自检，来源一致性未覆盖",
        },
        "failures": result["failures"][:20],
        "scope": scope or {"kind": "full_document",
                           "note": "全文分块评审（每个块都独立评过）"},
        "not_covered": [
            "分数只作参考，判定只看项级证据；分数再低也不会单独产生确认错误",
            "每块独立评审，看不到块外上下文：跨块的推导结构可能被判为跳步，这类只能待复核",
            "分块按行间公式整块切分，但超长公式块可能占满一块的预算",
            "来源冲突一律待复核：必须先对齐板书/语音证据，不自动改稿",
            "共识是多次模型评审的一致意见，不等同于形式化证明",
        ],
    }
    confirmed = confirmed[:max(1, MAX_PENDING)]
    return {
        "schema_version": SCHEMA_VERSION,
        "report_version": REPORT_VERSION,
        "generated_at": _now(),
        "workdir": str(notes_path.parent),
        "review": {"engine": PGL.SCHEMA, "config": cfg},
        "notes": {"path": str(notes_path), "sha256": _sha256(notes_path),
                  "lines": scan["n_lines"],
                  "sections": [{"title": s["title"], "line": s["line"]}
                               for s in scan["sections"]]},
        "fuse": {"path": str(fuse_path) if fuse_path else "", "found": fuse_found,
                 "sha256": fuse_sha},
        "status": status,
        "review_status": result["review_status"],
        "repair_status": "pending" if confirmed else "not_needed",
        "compile_status": (
            "allowed" if status == "pass"
            else ("blocked" if status in ("errors", "partial") else "degraded")
        ),
        "attempt_count": len(attempts),
        "rewrite": rewrite,
        "patch": patch or {"performed": False, "scope": "local_patch"},
        "coverage": coverage,
        "confirmed_errors": confirmed,
        "pending": result["pending"],
        "pending_truncated": result["pending_truncated"],
        "attempts": attempts,
        "rewrite_allowed": bool(confirmed) and result["review_status"] == "ok",
        "next_action": _next_action(status),
    }


def _next_action(status: str) -> str:
    if status == "errors":
        return "停止本次 PDF 编译，只对错误所在的最小单元打补丁后复查（不重写全文）"
    if status == "pass":
        return "可以编译"
    if status == "not_reviewed":
        return "未做模型评审：本次不能作为「已检查」，按既有约定不阻断编译"
    if status == "unavailable":
        return "评审端点不可用：本次不能作为「已检查」，按既有约定不阻断编译"
    return "评审不完整：先修端点/程序问题再重跑，本次结果不能当作通过"


def write_markdown(report: dict, path: Path) -> None:
    cov = report["coverage"]
    rv = cov["review"]
    L: list[str] = ["# 内容校验报告\n"]
    L.append("- 生成：%s" % report["generated_at"])
    L.append("- 讲义：`%s`（%d 行，sha256 %s…）"
             % (report["notes"]["path"], report["notes"]["lines"],
                report["notes"]["sha256"][:12]))
    L.append("- fuse：%s" % ("`%s`" % report["fuse"]["path"] if report["fuse"]["found"]
                             else "**缺失**（来源一致性未覆盖）"))
    L.append("- 评审：%s / %s × %d / 聚合 `%s`%s"
             % (rv["mode"], rv["workflow"], rv["runs"], rv["aggregate"],
                "（模型 %s）" % rv["model"] if rv["model"] else ""))
    L.append("- 分块：%d 块（已评审 %d，失败 %d；覆盖 %d/%d 行；每块 ≤%d 行 / ≤%d 字符）"
             % (cov["blocks"]["total"], cov["blocks"]["reviewed"],
                cov["blocks"]["failed"], cov["blocks"]["lines"],
                cov["blocks"]["lecture_lines"], cov["blocks"]["chunking"]["max_lines"],
                cov["blocks"]["chunking"]["max_chars"]))
    L.append("- 状态：**%s**（%s）" % (report["status"], _status_label(report["status"])))
    rewrote = report.get("rewrite", {}).get("performed")
    patched = (report.get("patch") or {}).get("scope") == "local_patch"
    L.append("- 尝试次数：%d%s\n"
             % (report["attempt_count"],
                ("（已按报告打过局部补丁，未重写全文）" if patched
                 else "（已按报告反馈重写一次）") if rewrote else ""))
    if rv["status"] != "ok":
        L.append("> ⚠️ 评审状态 `%s`：%s\n" % (rv["status"], rv["reason"] or "-"))

    L.append("## 共识通过的可重写问题（%d）\n" % len(report["confirmed_errors"]))
    if not report["confirmed_errors"]:
        L.append("（无）\n")
    for i, e in enumerate(report["confirmed_errors"], 1):
        ev = e.get("evidence") or {}
        L.append("%d. `notes.tex:%s`%s — %s（%s）"
                 % (i, e.get("tex_line"),
                    "（%s）" % e.get("section") if e.get("section") else "",
                    e.get("reason") or "", e.get("category_label") or e.get("category")))
        L.append("   - 原文：`%s`" % (e.get("quote") or "")[:200])
        if e.get("check"):
            L.append("   - 依据：%s" % e["check"])
        L.append("   - 共识：%d 条独立评审同时指出（参与评审 %s）"
                 % (e.get("independent_votes") or 0, ", ".join(e.get("lanes") or [])))
        if ev.get("src"):
            L.append("   - 来源：`%s`%s" % (ev["src"],
                                            " @ %s" % ev["clock"] if ev.get("clock") else ""))
        L.append("")

    L.append("## 待复核（%d）\n" % len(report["pending"]))
    if not report["pending"]:
        L.append("（无）\n")
    for p in report["pending"][:40]:
        L.append("- `notes.tex:%s` [%s] %s — %s"
                 % (p.get("tex_line"), p.get("category_label") or p.get("category") or "-",
                    (p.get("quote") or "")[:100], p.get("why_pending") or p.get("reason") or ""))
    if len(report["pending"]) > 40:
        L.append("- …（其余 %d 条见 JSON）" % (len(report["pending"]) - 40))
    if report.get("pending_truncated"):
        L.append("- 另有 %d 条超出上限未记录" % report["pending_truncated"])
    L.append("")
    patch = report.get("patch") or {}
    if patch.get("scope") == "local_patch":
        L.append("## 局部纠错（不是全文重写）\n")
        L.append("- 结果：%s" % (patch.get("reason") or "-"))
        L.append("- 提交：%s（%s）"
                 % ("是" if patch.get("committed") else "否",
                    patch.get("commit_reason") or "-"))
        if patch.get("before_sha256"):
            L.append("- 改前 sha256：`%s…`" % patch["before_sha256"][:16])
        if patch.get("after_sha256"):
            L.append("- 改后 sha256：`%s…`" % patch["after_sha256"][:16])
        for item in patch.get("applied") or []:
            L.append("- 已改 `%s–%s` 行（%s）" % (item.get("start"), item.get("end"),
                                                 item.get("why") or ""))
        for item in patch.get("refused") or []:
            L.append("- ⚠️ 未改 %s：%s" % (item.get("range") or item.get("tex_line"),
                                          (item.get("reason") or "")[:200]))
        L.append("")
    L.append("## 覆盖与限制\n")
    L.append("- 评审引擎：`%s`（配置指纹 `%s`）" % (cov["engine"], rv["config_id"]))
    scope = cov.get("scope") or {}
    if scope.get("kind") == "changed_regions":
        L.append("> ⚠️ **本次只复查了改动区域，不是全文复查**：%s"
                 % (scope.get("note") or ""))
        for r in scope.get("regions") or []:
            L.append("> - 复查了第 %s–%s 行" % (r.get("start"), r.get("end")))
    if cov["evidence"]["available"]:
        L.append("- 证据：fuse 已用于 %d 块（板书/讲解原文按行对齐）"
                 % cov["evidence"]["matched_blocks"])
    else:
        L.append("- 证据：**未覆盖**（%s）" % cov["evidence"]["note"])
    for line in cov["not_covered"]:
        L.append("- %s" % line)
    L.append("")
    Path(path).write_text("\n".join(L), encoding="utf-8")


def _status_label(status: str) -> str:
    return {
        "pass": "评审完成，未发现共识问题",
        "errors": "有共识通过的可重写问题",
        "not_reviewed": "未做模型评审",
        "unavailable": "评审端点不可用",
        "partial": "评审不完整",
    }.get(status, status)


# ═══════════════════════════════════════════════════════════════════════
# 复用判定（run.sh 只认这里的结论，不再自己记版本号）
# ═══════════════════════════════════════════════════════════════════════
def verdict(doc: dict, *, cfg: dict, notes_sha: str, fuse_sha: str,
            fuse_found: bool) -> dict:
    """判断一份已有报告能否当作「本次同配置评审已通过」复用。

    只有**完整跑完、状态 pass、配置与覆盖都对得上**的报告才算数。
    """
    why: list[str] = []
    if not isinstance(doc, dict):
        return {"reusable": False, "reasons": ["报告不是 JSON 对象"]}
    if doc.get("schema_version") != SCHEMA_VERSION:
        why.append("报告结构版本不是 %s（实际 %r）"
                   % (SCHEMA_VERSION, doc.get("schema_version")))
    if doc.get("report_version") != REPORT_VERSION:
        why.append("评审语义版本不是 %s（实际 %r）"
                   % (REPORT_VERSION, doc.get("report_version")))
    if (doc.get("review") or {}).get("engine") != PGL.SCHEMA:
        why.append("评审引擎版本不匹配")
    scope = ((doc.get("coverage") or {}).get("scope") or {})
    if scope and scope.get("kind") == "changed_regions":
        # 局部复查只覆盖改动范围：不能拿它冒充「全文已检查」去跳过下次评审
        why.append("上次只复查了改动区域（不是全文复查），不能当作已检查复用")
    old_cfg = ((doc.get("review") or {}).get("config") or {})
    if old_cfg.get("id") != cfg["id"]:
        why.append("评审配置变了（workflow/runs/聚合/模型/预算 或 报告版本）")
    if (doc.get("notes") or {}).get("sha256") != notes_sha:
        why.append("notes.tex 已变化")
    # fuse 消失也必须失效：上一份报告是「有证据」时评出来的，现在没证据了
    old_fuse = (doc.get("fuse") or {}).get("sha256")
    if fuse_found and old_fuse != fuse_sha:
        why.append("fuse.json 已变化")
    elif not fuse_found and old_fuse:
        why.append("上次评审依据的 fuse.json 已不存在")
    if doc.get("status") != "pass":
        why.append("报告状态是 %r，不是 pass" % (doc.get("status"),))
    if doc.get("confirmed_errors"):
        why.append("报告里仍有确认错误")
    cov = doc.get("coverage") or {}
    if ((cov.get("review") or {}).get("status")) != "ok":
        why.append("上次评审没有完整跑完（coverage.review.status=%r）"
                   % ((cov.get("review") or {}).get("status"),))
    blocks = cov.get("blocks") or {}
    if blocks.get("failed"):
        why.append("上次有 %s 个分块没评审完" % blocks.get("failed"))
    return {"reusable": not why, "reasons": why}


def rewrite_allowed(doc: dict, *, cfg: dict | None = None, notes_sha: str = "",
                    fuse_sha: str = "", fuse_found: bool = True,
                    allow_partial_blocks: bool = False) -> dict:
    """是否允许按这份报告自动打**局部补丁**：有共识问题 **且** 评审完整跑完
    **且** 报告确实对得上**当前**这份讲义/证据/评审配置。

    当 ``allow_partial_blocks=True`` 时，允许在 ``partial`` 审稿状态下
    仅对已完整审查的块执行局部补丁（未审查区域由 ``prepare_local_patches`` 强制禁止修改或跨越）。
    """
    why: list[str] = []
    if not isinstance(doc, dict):
        return {"allowed": False, "reasons": ["报告不可读"]}
    if doc.get("report_version") != REPORT_VERSION:
        why.append("报告版本不是当前版本")
    if cfg is not None:
        old_cfg = ((doc.get("review") or {}).get("config") or {})
        if old_cfg.get("id") != cfg["id"]:
            why.append("评审配置（工作流/轮数/聚合/模型/端点/温度/预算/"
                       "参考或评分细则）已变化")
        if (doc.get("notes") or {}).get("sha256") != notes_sha:
            why.append("报告不是针对当前 notes.tex 出的（讲义已变）")
        old_fuse = (doc.get("fuse") or {}).get("sha256")
        if fuse_found and old_fuse != fuse_sha:
            why.append("报告依据的 fuse.json 与当前证据不一致")
        elif not fuse_found and old_fuse:
            why.append("报告依据的 fuse.json 已不存在")
    if not doc.get("confirmed_errors"):
        why.append("没有共识通过的可重写问题")
    rv = ((doc.get("coverage") or {}).get("review") or {})
    rv_status = rv.get("status")
    blocks_cov = (doc.get("coverage") or {}).get("blocks") or {}
    partial_ok = (
        allow_partial_blocks
        and rv_status == "partial"
        and int(blocks_cov.get("reviewed") or 0) > 0
    )
    if doc.get("rewrite_allowed") is False and not partial_ok:
        why.append("报告标注 rewrite_allowed=false")
    if rv_status != "ok" and not partial_ok:
        why.append("评审没有完整跑完（status=%r）：失败/不完整期间不得自动重写"
                   % (rv_status,))
    return {"allowed": not why, "reasons": why}


# ═══════════════════════════════════════════════════════════════════════
# 局部纠错：按共识错误打补丁（替代旧的全文重写）
# ═══════════════════════════════════════════════════════════════════════
def _patch_failures(exc) -> str:
    return "%s: %s" % (type(exc).__name__, str(exc)[:240])


def _patch_evidence_for_cand(cand: dict, scan: dict,
                             index: list[dict] | None) -> list[dict]:
    """为局部补丁候选区匹配纯文本证据（fuse.json 中的板书文本 + 同节 ASR 讲解，不读任何图片）。"""
    if not index:
        return []
    lines = [{"line": cand["start"] + i, "text": t}
             for i, t in enumerate(str(cand.get("quote") or "").split("\n"))]
    for item in (cand.get("context_before") or []) + (cand.get("context_after") or []):
        lines.append({"line": item["line"], "text": item["text"]})
    title = cand.get("section") or scan["section_at"](cand["start"])["title"]
    matched = attach_evidence({"title": title, "lines": lines}, index)[:4]
    seen = {(e.get("kind"), e.get("src"), e.get("text")) for e in matched}
    # 始终补入同节 ASR 讲解原话（最多 3 条），帮助模型对照口头讲解修正 OCR 符号/下标笔误
    speech_added = sum(1 for e in matched if e.get("kind") == "speech")
    for ev in index:
        if speech_added >= 3:
            break
        if ev.get("kind") != "speech":
            continue
        if title and ev.get("section") != title:
            continue
        item = {"kind": "speech", "src": ev["src"], "t": ev["t"],
                "clock": ev["clock"], "text": ev["text"][:200]}
        key = (item["kind"], item["src"], item["text"])
        if key in seen:
            continue
        seen.add(key)
        matched.append(item)
        speech_added += 1
    return matched


def prepare_local_patches(*, notes_path: Path, report: dict, scan: dict,
                          complete, allow_partial: bool = False, repair_round_no: int = 0, feedback: str = "",
                          index: list[dict] | None = None) -> dict:
    """把报告里的共识错误变成**暂存**的局部补丁（只写 ``*.patch.tex``）。

    硬规矩：
    * **绝不改正式 TeX**：这里只写 ``notes.patch.tex``，提交由
      :func:`commit_patch` 在「局部复查通过 + 原稿哈希未变」之后做；
    * ``allow_partial=False``（默认）：任一处被拒即整份放弃；
      ``allow_partial=True``（CLI ``--patch`` 默认）：允许对已通过校验的子集打补丁，
      避免单处格式偏差或超额条目连坐作废其余合法补丁；
    * **字节级**：严格解码原字节，替换段之外直接复用原始字节。
    """
    before_text, before_raw = LPATCH.read_strict(notes_path)
    errors = list(report.get("confirmed_errors") or [])
    wide = repair_round_no == 3
    plan = LPATCH.rewrite_ranges(scan, errors) if wide else LPATCH.plan_ranges(scan, errors)
    applied: list[dict] = []
    refused: list[dict] = list(plan["refused"])
    deferred: list[dict] = list(plan.get("deferred") or [])

    # 块级修补硬约束：严禁修改或跨越任何 unreviewed 区域
    blocks_cov = ((report.get("coverage") or {}).get("blocks") or {})
    unreviewed_ranges: list[tuple[int, int]] = []
    for rng in (blocks_cov.get("unreviewed_ranges") or []):
        if isinstance(rng, (list, tuple)) and len(rng) == 2:
            unreviewed_ranges.append((int(rng[0]), int(rng[1])))
    if not unreviewed_ranges:
        for b in (blocks_cov.get("by_section") or []):
            if isinstance(b, dict) and b.get("status") not in (None, "ok"):
                unreviewed_ranges.append((int(b["line_start"]), int(b["line_end"])))
    safe_cands: list[dict] = []
    for cand in plan["candidates"]:
        hit_u = None
        for u_start, u_end in unreviewed_ranges:
            if cand["start"] <= u_end and cand["end"] >= u_start:
                hit_u = (u_start, u_end)
                break
        if hit_u is not None:
            refused.append({
                "range": [cand["start"], cand["end"]],
                "error_lines": cand.get("error_lines") or [],
                "reason": "候选补丁触及或跨越未完成审稿区域（L%d–L%d），禁止修改"
                          % (hit_u[0], hit_u[1]),
            })
        else:
            safe_cands.append(cand)
    plan["candidates"] = safe_cands

    def _patch_one(cand: dict) -> tuple[list[dict] | None, dict | None]:
        ev = _patch_evidence_for_cand(cand, scan, index)
        ledger = build_symbol_ledger(scan, cand["start"])
        is_remote = bool(getattr(complete, "is_remote_http", False))
        tier = "tier1_local_quote"
        targets: list[dict] = []
        if not wide and is_remote:
            tier, targets = LPATCH.extract_patch_targets(scan, cand, errors)
        use_tiered = (not wide) and is_remote and tier in ("tier2_math_env", "tier3_atomic_joint")

        if use_tiered:
            base_msgs = LPATCH.build_tiered_messages(
                cand, targets, errors, evidence=ev, symbol_ledger=ledger, tier=tier)
            if feedback:
                base_msgs[-1]["content"] += "\n\n【上一轮驳回原因】" + feedback
        else:
            builder = LPATCH.rewrite_messages if wide else LPATCH.build_messages
            base_msgs = builder(cand, errors, evidence=ev, symbol_ledger=ledger)
            if feedback:
                base_msgs[-1]["content"] += "\n【上一轮驳回原因】" + feedback
                if not wide:
                    base_msgs[-1]["content"] += (
                        f"\n严格按以下格式输出，保留全部定界行，逐字引用原文：\nSTART_LINE: {cand['start']}"
                        f"\nEND_LINE: {cand['end']}\nWHY: 纠正推导\n<<<QUOTE\n{cand['quote']}\n===\n修正后的完整内容\n>>>END")

        msgs = base_msgs
        patches_out: list[dict] | None = None
        last_exc = None
        base_budget = int(getattr(complete, "max_tokens", 0) or 0)
        widened_once = False
        try:
            for attempt in range(2):
                try:
                    raw = complete(msgs)
                    if use_tiered:
                        parsed_list = LPATCH.parse_targeted_patches(raw, targets)
                        patches_out = LPATCH.validate_targeted_patches(
                            scan, cand, targets, parsed_list,
                            tier=tier, unreviewed_ranges=unreviewed_ranges,
                            tx_group="%s:%d-%d" % (tier, cand["start"], cand["end"]),
                        )
                    else:
                        parsed = LPATCH.parse_rewrite(cand, raw) if wide else LPATCH.parse(raw)
                        one_p = LPATCH.validate(scan, cand, parsed)
                        one_p["tier"] = "tier3_wide_rewrite" if wide else "tier1_local_quote"
                        patches_out = [one_p]
                    break
                except PGL.OutputTruncated as exc:
                    last_exc = exc
                    patches_out = None
                    widen_fn = getattr(complete, "widen_budget", None)
                    if not widened_once and callable(widen_fn):
                        before_b = int(getattr(complete, "max_tokens", 0) or 0)
                        after_b = int(widen_fn() or 0)
                        if after_b > before_b:
                            widened_once = True
                            continue
                    break
                except LPATCH.PatchError as exc:
                    last_exc = exc
                    patches_out = None
                    if attempt == 0 and is_remote and (use_tiered or not repair_round_no):
                        if use_tiered:
                            retry_user = (
                                base_msgs[-1]["content"]
                                + "\n\n【校验驳回原因】%s\n" % str(exc)[:300]
                                + "【强制修正要求】请严格使用 TARGET_ID / WHY / <<<REPLACE ... >>>END 格式输出，"
                                + "不得遗漏定界行、不得截断数学环境、不得抄入只读上下文。"
                            )
                        else:
                            retry_user = (
                                base_msgs[-1]["content"]
                                + "\n\n【待修正的外部草稿（未通过自动校验，请以独立第三方审校视角直接重写）】\n"
                                + raw[:1200]
                                + "\n\n【校验驳回原因】%s\n" % str(exc)[:300]
                                + "【强制修正要求】请务必使用零转义定界块格式输出（不要使用 JSON，不要双写反斜杠），"
                                + "令 START_LINE: %d、END_LINE: %d，并在 <<<QUOTE 与 === 之间逐字原样放入目标原文"
                                + "（或在目标行内唯一出现的完整出错子句），在 === 与 >>>END 之间给出修正后文本：\n%s"
                            ) % (cand["start"], cand["end"], cand["quote"])
                        msgs = [base_msgs[0], {"role": "user", "content": retry_user}]
                        continue
                    break
                except (PGL.CallFailure, PGL.ModelFormatError, PGL.Unavailable) as exc:
                    last_exc = exc
                    break
        finally:
            if base_budget:
                complete.max_tokens = base_budget
        if not patches_out:
            return None, {"range": [cand["start"], cand["end"]],
                          "error_lines": cand["error_lines"],
                          "tier": tier,
                          "reason": _patch_failures(last_exc)}
        return patches_out, None

    cands = plan["candidates"]
    workers = int(os.environ.get("CONTENT_REVIEW_WORKERS") or 4)
    if getattr(complete, "is_remote_http", False) and len(cands) > 1 and workers > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(workers, len(cands))) as pool:
            outcomes = list(pool.map(_patch_one, cands))
    else:
        outcomes = [_patch_one(c) for c in cands]

    for patch_list, err_item in outcomes:
        if patch_list:
            applied.extend(patch_list)
        elif err_item is not None:
            refused.append(err_item)
    applied.sort(key=lambda p: p["start"])

    base = {"scope": "local_patch", "candidates": len(plan["candidates"]),
            "errors": len(errors), "applied": applied, "refused": refused,
            "deferred": deferred,
            "before_sha256": hashlib.sha256(before_raw).hexdigest(),
            "before_text": before_text, "before_raw": before_raw}
    if refused and not allow_partial:
        return {**base, "performed": False, "staged": "",
                "reason": "有 %d 处无法安全打补丁：整份放弃（不做部分提交），原稿未动"
                          % len(refused)}
    if not applied:
        return {**base, "performed": False, "staged": "",
                "reason": "没有一条补丁通过校验：保留原稿（不重写全文）"}
    try:
        new_raw = LPATCH.apply_patches(before_raw, before_text, applied)
    except LPATCH.PatchError as exc:
        return {**base, "performed": False, "staged": "",
                "reason": "补丁无法安全应用：%s" % str(exc)[:200]}
    problems = LPATCH.outside_unchanged(before_raw, new_raw, applied)
    if problems:
        # 绝不落盘：范围外被改动说明补丁本身有问题
        return {**base, "performed": False, "staged": "",
                "reason": "补丁改到了范围之外：%s" % "；".join(problems)[:240]}

    staged = Path(notes_path).with_name(Path(notes_path).stem + ".patch.tex")
    staged.write_bytes(new_raw)                # 暂存副本，正式 notes.tex 未动
    return {**base, "performed": True, "staged": str(staged),
            "after_sha256": hashlib.sha256(new_raw).hexdigest(),
            "regions": LPATCH.shifted_ranges(applied),
            "reason": "已生成局部补丁 %d 处（暂存，待局部复查通过后提交）"
                      % len(applied)}


def _partition_clean_patches(prepared: dict, focus_blocks: list[dict],
                             confirmed_errors: list[dict]) -> tuple[list[dict], list[dict]]:
    """按局部复查结果把已生成的补丁拆成「复查干净」与「复查仍有错需回滚」两组。

    每个补丁对应 ``prepared["regions"][i]`` 在暂存稿中的行段 ``[start, end]``；
    只要覆盖该行段的复查块 ``focus_blocks`` 中没有任何 ``confirmed_errors``，
    该补丁即视为独立复查通过。
    """
    err_lines = {int(e["tex_line"]) for e in (confirmed_errors or [])
                 if isinstance(e, dict) and e.get("tex_line") is not None}
    block_spans = []
    for blk in focus_blocks or []:
        lines = blk.get("lines") or []
        if lines:
            block_spans.append((int(lines[0]["line"]), int(lines[-1]["line"])))

    clean: list[dict] = []
    rolled_back: list[dict] = []
    applied = list(prepared.get("applied") or [])
    regions = list(prepared.get("regions") or [])
    for idx, ap in enumerate(applied):
        reg = regions[idx] if idx < len(regions) else {"start": ap["start"], "end": ap["end"]}
        r_start, r_end = int(reg["start"]), int(reg["end"])
        dirty = False
        matched_span = False
        for b_start, b_end in block_spans:
            if b_start <= r_end and b_end >= r_start:
                matched_span = True
                if any(b_start <= el <= b_end for el in err_lines):
                    dirty = True
                    break
        if not matched_span:
            dirty = any(r_start <= el <= r_end for el in err_lines)
        if dirty:
            rolled_back.append({
                "range": [ap["start"], ap["end"]],
                "errors": list(ap.get("errors") or []),
                "why": ap.get("why") or "",
                "tx_group": ap.get("tx_group") or "",
                "reason": "所在复查区域仍有未消除的确认错误，回滚此补丁",
            })
        else:
            clean.append(ap)
    # Tier 3 原子事务语义：同一 tx_group 内任一目标复查失败，整组原子回滚
    dirty_groups = {rb.get("tx_group") for rb in rolled_back if rb.get("tx_group")}
    if dirty_groups:
        still_clean: list[dict] = []
        for ap in clean:
            tg = ap.get("tx_group") or ""
            if tg and tg in dirty_groups:
                rolled_back.append({
                    "range": [ap["start"], ap["end"]],
                    "errors": list(ap.get("errors") or []),
                    "why": ap.get("why") or "",
                    "tx_group": tg,
                    "reason": "同原子事务组（%s）内存在未通过独立数学复验的目标，整组回滚" % tg,
                })
            else:
                still_clean.append(ap)
        clean = still_clean
    return clean, rolled_back


def commit_partial_patches(prepared: dict, clean_applied: list[dict],
                           notes_path: Path) -> dict:
    """只把复查通过的补丁子集重新应用到原稿并原子提交，未通过的补丁保持原稿不变。"""
    if not clean_applied:
        return {"committed": False, "reason": "没有复查通过的补丁可提交"}
    before_raw = prepared.get("before_raw")
    before_text = prepared.get("before_text")
    if before_raw is None or before_text is None:
        return {"committed": False, "reason": "缺少原稿缓存，无法重建部分补丁"}
    try:
        new_raw = LPATCH.apply_patches(before_raw, before_text, clean_applied)
    except LPATCH.PatchError as exc:
        return {"committed": False,
                "reason": "部分补丁重建失败：%s" % str(exc)[:200]}
    problems = LPATCH.outside_unchanged(before_raw, new_raw, clean_applied)
    if problems:
        return {"committed": False,
                "reason": "部分补丁改到了范围之外：%s" % "；".join(problems)[:200]}
    staged = Path(notes_path).with_name(Path(notes_path).stem + ".patch.tex")
    staged.write_bytes(new_raw)
    sub_prepared = {
        "performed": True,
        "staged": str(staged),
        "before_sha256": prepared.get("before_sha256"),
        "after_sha256": hashlib.sha256(new_raw).hexdigest(),
    }
    res = commit_patch(sub_prepared, notes_path)
    if res["committed"]:
        res["committed_count"] = len(clean_applied)
        res["after_sha256"] = sub_prepared["after_sha256"]
    return res


def _repair_failed_patches(*, prepared: dict, scan: dict, focus_blocks: list[dict],
                           confirmed_errors: list[dict], complete,
                           index: list[dict] | None = None) -> tuple[list[dict], list[dict], list[dict]]:
    """对局部复查未通过的补丁做最多 1 轮带反馈的定向二次修补。

    返回 ``(clean_patches, repaired_patches, still_rolled_back)``：
    * ``clean_patches``：第一轮复查已干净的补丁；
    * ``repaired_patches``：针对复查意见重新生成并通过结构校验的补丁（待二次复查）；
    * ``still_rolled_back``：二次修补本身未通过校验、需回滚的记录。
    """
    err_list = [e for e in (confirmed_errors or [])
                if isinstance(e, dict) and e.get("tex_line") is not None]
    block_spans = []
    for blk in focus_blocks or []:
        lines = blk.get("lines") or []
        if lines:
            block_spans.append((int(lines[0]["line"]), int(lines[-1]["line"])))

    clean: list[dict] = []
    repaired: list[dict] = []
    still_rolled: list[dict] = []
    applied = list(prepared.get("applied") or [])
    regions = list(prepared.get("regions") or [])
    to_repair: list[tuple[dict, list[dict]]] = []

    for idx, ap in enumerate(applied):
        reg = regions[idx] if idx < len(regions) else {"start": ap["start"], "end": ap["end"]}
        r_start, r_end = int(reg["start"]), int(reg["end"])
        local_errs = []
        matched = False
        for b_start, b_end in block_spans:
            if b_start <= r_end and b_end >= r_start:
                matched = True
                for e in err_list:
                    if b_start <= int(e["tex_line"]) <= b_end:
                        local_errs.append(e)
        if not matched:
            local_errs = [e for e in err_list if r_start <= int(e["tex_line"]) <= r_end]
        if not local_errs:
            clean.append(ap)
        else:
            to_repair.append((ap, local_errs))

    def _repair_one(pair: tuple[dict, list[dict]]) -> tuple[dict | None, dict | None]:
        ap, local_errs = pair
        fb_lines = []
        for n, e in enumerate(local_errs, 1):
            fb_lines.append(
                "%d. [%s] 理由：%s" % (n, e.get("category_label") or e.get("category") or "-",
                                      str(e.get("reason") or "")[:300])
            )
            if e.get("check"):
                fb_lines.append("   复核依据：%s" % str(e.get("check") or "")[:300])
        ctx = LPATCH._context(scan, ap["start"], ap["end"])
        cand_stub = {
            "start": ap["start"], "end": ap["end"], "quote": ap["quote"],
            "errors": list(ap.get("errors") or []), "kind": ap.get("kind") or "paragraph",
            "section": ctx.get("section") or "",
            "context_before": ctx["context_before"],
            "context_after": ctx["context_after"],
        }
        ev = _patch_evidence_for_cand(cand_stub, scan, index)
        ledger = build_symbol_ledger(scan, ap["start"])
        parts = [
            "以下是一份外部提交的局部修补草稿，在独立复查中仍被指出以下遗留问题。"
            "请以独立第三方审校专家身份，直接基于【原稿逐字 quote】重新给出正确补丁，"
            "不要迁就这份外部草稿，使本段推导逻辑自洽完整、一次通过复查。",
            "",
            "【原稿范围】start_line=%d, end_line=%d（必须与原稿逐字一致放进 quote）"
            % (ap["start"], ap["end"]),
            "【原稿逐字 quote】",
            ap["quote"],
            "",
            "【待修正的外部补丁草稿（未通过独立复查，仅供参考失败点）】",
            ap["replacement"],
            "",
            "【独立复查指出的遗留问题】",
            "\n".join(fb_lines),
        ]
        if ledger and str(ledger).strip():
            parts.extend(["", "【前文符号与定理账本】（只读）", str(ledger).strip()])
        # 若同节前序补丁已通过独立复查，把其新版内容作为只读参考传入，避免上下步数值/符号脱节
        peer_notes = []
        for cp in clean:
            if cp["start"] < ap["start"] and (ap["start"] - cp["end"]) <= 60:
                peer_notes.append("L%d–L%d 已修正为：\n%s" % (cp["start"], cp["end"], cp["replacement"][:400]))
        if peer_notes:
            parts.extend(["", "【同节已通过复查的前序修补（请保持公式与数值一致，只读）】", "\n---\n".join(peer_notes[:3])])
        if ev:
            ev_lines = [
                "- %s：%s" % (("%s %s" % (e.get("src") or e.get("kind") or "-", e.get("clock") or "")).strip(),
                              LPATCH._ws(e.get("text"))[:240])
                for e in ev
            ]
            parts.extend(["", "【讲课文本证据（语音讲解/板书原文，只读）】", "\n".join(ev_lines)])
        parts.extend([
            "",
            "【输出】只输出一个 JSON 对象：start_line/end_line/quote/replacement/why。",
        ])
        msgs = [{"role": "system", "content": LPATCH.PATCH_SYSTEM},
                {"role": "user", "content": "\n".join(parts)}]
        try:
            raw = complete(msgs)
            fixed = LPATCH.validate(scan, cand_stub, LPATCH.parse(raw))
            if LPATCH._ws(fixed["replacement"]) == LPATCH._ws(ap["replacement"]):
                raise LPATCH.PatchError("二次修补与上一版补丁实质相同，停止重复复查")
            return fixed, None
        except (LPATCH.PatchError, PGL.CallFailure, PGL.ModelFormatError, PGL.Unavailable) as exc:
            return None, {
                "range": [ap["start"], ap["end"]],
                "errors": list(ap.get("errors") or []),
                "why": ap.get("why") or "",
                "reason": "二次修补未通过校验：%s" % _patch_failures(exc),
            }

    workers = int(os.environ.get("CONTENT_REVIEW_WORKERS") or 4)
    if getattr(complete, "is_remote_http", False) and len(to_repair) > 1 and workers > 1:
        from concurrent.futures import ThreadPoolExecutor
        with ThreadPoolExecutor(max_workers=min(workers, len(to_repair))) as pool:
            rep_outcomes = list(pool.map(_repair_one, to_repair))
    else:
        rep_outcomes = [_repair_one(p) for p in to_repair]

    for fixed, rolled in rep_outcomes:
        if fixed is not None:
            repaired.append(fixed)
        elif rolled is not None:
            still_rolled.append(rolled)
    return clean, repaired, still_rolled


def commit_patch(prepared: dict, notes_path: Path) -> dict:
    """局部复查通过后提交：先核对原稿哈希，再原子替换（中断也不会有半份稿）。"""
    if not prepared.get("performed") or not prepared.get("staged"):
        return {"committed": False, "reason": "没有可提交的暂存补丁"}
    staged = Path(prepared["staged"])
    if not staged.is_file():
        return {"committed": False, "reason": "暂存文件已不存在：%s" % staged}
    current = hashlib.sha256(Path(notes_path).read_bytes()).hexdigest()
    if current != prepared.get("before_sha256"):
        # 打补丁期间原稿被别人改了：绝不能把基于旧稿的补丁盖上去
        return {"committed": False,
                "reason": "原稿在打补丁期间发生变化（哈希不符）：放弃提交，保留当前 TeX"}
    want = prepared.get("after_sha256")
    got = hashlib.sha256(staged.read_bytes()).hexdigest()
    if want and got != want:
        return {"committed": False, "reason": "暂存补丁内容被改动（哈希不符）：放弃提交"}
    staged.replace(notes_path)                 # 同目录 rename：原子替换
    return {"committed": True, "reason": "已提交局部补丁（范围之外字节未变）"}


def report_status_word(doc: dict, *, cfg: dict, notes_sha: str, fuse_sha: str,
                       fuse_found: bool) -> str:
    """把一个已有报告翻译成 run.sh 能直接用的一句话状态。

    返回 ``pass`` / ``errors`` / ``not_reviewed`` / ``unavailable`` / ``partial``
    （报告本身有效，但状态不是通过）；``stale``（报告对不上当前稿或当前评审
    配置）；``missing``（没有报告或读不出来）。``run.sh`` 只读这个词，规则全在
    这里，两边不会各写一份。
    """
    if not isinstance(doc, dict) or not doc:
        return "missing"
    if doc.get("report_version") != REPORT_VERSION:
        return "stale"                      # 旧语义的报告：重跑，别复用
    old_cfg = ((doc.get("review") or {}).get("config") or {})
    if old_cfg.get("id") != cfg["id"]:
        return "stale"                      # 换了工作流/模型/预算
    if (doc.get("notes") or {}).get("sha256") != notes_sha:
        return "stale"                      # 讲义改过了
    old_fuse = (doc.get("fuse") or {}).get("sha256")
    if fuse_found and old_fuse != fuse_sha:
        return "stale"                      # 证据换过了
    if not fuse_found and old_fuse:
        return "stale"                      # 证据没了：旧报告的依据不复存在
    status = doc.get("status")
    if status == "pass":
        rv = ((doc.get("coverage") or {}).get("review") or {})
        return "pass" if rv.get("status") == "ok" else "partial"
    if status in ("errors", "not_reviewed", "unavailable", "partial"):
        return status
    return "stale"


# ═══════════════════════════════════════════════════════════════════════
# CLI
# ═══════════════════════════════════════════════════════════════════════
def _add_config_args(ap: argparse.ArgumentParser) -> None:
    ap.add_argument("--workflow", choices=PGL.WORKFLOWS, default=PGL.DEFAULT_WORKFLOW,
                    help="工作流（默认 %s）" % PGL.DEFAULT_WORKFLOW)
    ap.add_argument("--runs", type=int, default=None,
                    help="独立评审轮数（默认 %d；single/reflect 固定 1）"
                    % PGL.DEFAULT_RUNS)
    ap.add_argument("--aggregate", choices=PGL.AGGREGATORS,
                    default=PGL.DEFAULT_AGGREGATE,
                    help="分数聚合方式（默认 %s）" % PGL.DEFAULT_AGGREGATE)
    ap.add_argument("--block-lines", type=int, default=DEFAULT_BLOCK_LINES,
                    help="每块最多行数（默认 %d）" % DEFAULT_BLOCK_LINES)
    ap.add_argument("--block-chars", type=int, default=DEFAULT_BLOCK_CHARS,
                    help="每块最多字符数（默认 %d）" % DEFAULT_BLOCK_CHARS)


def _parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        prog="content_review.py",
        description="⑥b 讲义评审：分块 → 多路独立评审 → 共识报告")
    ap.add_argument("workdir", nargs="?", help="工作目录（含 notes.tex / fuse.json）")
    ap.add_argument("--notes", default=None, help="显式指定 notes.tex")
    ap.add_argument("--fuse", default=None, help="显式指定 fuse.json")
    ap.add_argument("--out", default=None,
                    help="报告路径（默认 <workdir>/content_review.json）")
    ap.add_argument("--attempt", type=int, default=None,
                    help="第几次尝试（默认接着已有报告 +1；1 表示新一轮）")
    ap.add_argument("--skip-model", action="store_true",
                    help="不调模型（离线）：报告记为 not_reviewed，不阻断编译")
    ap.add_argument("--api", default="shared",
                    help="评审端点：shared（默认，读 api_config.json）或 base URL")
    ap.add_argument("--model", default=None, help="评审模型（默认取共享配置）")
    ap.add_argument("--api-key", default=None,
                    help="端点密钥（首选用环境变量/共享配置，命令行会在 ps 里可见）")
    ap.add_argument("--review-timeout", type=float, default=90.0,
                    help="单次评审调用超时秒数（默认 90）")
    ap.add_argument("--review-max-tokens", type=int, default=DEFAULT_REVIEW_MAX_TOKENS,
                    help="单次评审输出上限（默认 %d）" % DEFAULT_REVIEW_MAX_TOKENS)
    ap.add_argument("--review-retries", type=int, default=3,
                    help="端点 5xx/连不上时的重试次数（默认 3；测试可设 0）")
    ap.add_argument("--review-temperature", type=float, default=PGL.DEFAULT_TEMPERATURE,
                    help="采样温度（默认 %.1f；多轮独立评审必须非零，否则各轮会"
                         "复用同一决定）" % PGL.DEFAULT_TEMPERATURE)
    ap.add_argument("--reference", default=None, help="参考解答文件（可选的文字稿）")
    ap.add_argument("--rubric", default=None, help="评分细则文件（可选的文字稿）")
    ap.add_argument("--unblocked", action="store_true",
                    help="有共识问题也返回 0（CONTENT_REVIEW=0 的降级模式）")
    ap.add_argument("--check-report", action="store_true",
                    help="只判断已有报告能否复用（0 可复用 / 1 不可）")
    ap.add_argument("--check-rewrite", action="store_true",
                    help="只判断已有报告是否允许自动重写（0 允许 / 1 不允许）")
    ap.add_argument("--auto-repair", action="store_true", help="最多两轮局部修补和一轮完整例题或小节重写")
    ap.add_argument("--patch", action="store_true",
                    help="按已有报告的共识错误打**局部补丁**（不重写全文）："
                         "先生成 notes.patch.tex，局部复查通过后才提交")
    ap.add_argument("--patch-temperature", type=float, default=0.2,
                    help="局部纠错采样温度（默认 0.2：改错要稳，不需要多样性）")
    ap.add_argument("--status-word", action="store_true",
                    help="只打印已有报告相对当前稿/配置的状态词"
                         "（pass/errors/not_reviewed/unavailable/partial/stale/missing）")
    ap.add_argument("--describe", action="store_true", help="打印能力清单")
    ap.add_argument("--quiet", action="store_true", help="少打印")
    _add_config_args(ap)
    return ap


def _read_text_arg(value: str | None) -> str | None:
    if not value:
        return None
    p = Path(value)
    if not p.is_file():
        raise SystemExit("找不到文件：%s" % p)
    return p.read_text(encoding="utf-8", errors="replace")


def _load_report(path: Path) -> dict:
    try:
        return json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}


def _make_complete(args, cfg, *, stage: str = "6/7 内容校验",
                   temperature: float | None = None,
                   max_tokens: int | None = None) -> tuple:
    """按配置造 ``complete`` 回调；返回 ``(complete, unavailable_reason)``。"""
    if args.skip_model:
        return None, ""
    try:
        ep = PGL.resolve_endpoint(args.api, args.model, args.api_key)
    except PGL.Unavailable as exc:
        return None, str(exc)[:300]
    retries = max(1, int(args.review_retries))
    complete = PGL.openai_complete(
        ep["base_url"], ep["model"], api_key=ep.get("api_key"),
        timeout=args.review_timeout,
        max_tokens=int(max_tokens if max_tokens is not None else args.review_max_tokens),
        temperature=(args.review_temperature if temperature is None else temperature),
        retries=retries, stage=stage)
    return complete, ""


def _report_paths(args) -> tuple[Path, Path, Path, Path]:
    if args.notes:
        notes_path = Path(args.notes)
    elif args.workdir:
        notes_path = Path(args.workdir) / "notes.tex"
    else:
        raise SystemExit("需要 <workdir> 或 --notes")
    workdir = notes_path.parent
    fuse_path = Path(args.fuse) if args.fuse else workdir / "fuse.json"
    out_path = Path(args.out) if args.out else workdir / REPORT_NAME
    return notes_path, fuse_path, out_path, workdir


def _attempt_record(attempt_no: int, *, notes_sha: str, result: dict, cfg: dict,
                    fuse_found: bool) -> dict:
    return {
        "attempt": attempt_no,
        "when": _now(),
        "status": ("errors" if result["confirmed"] else
                   ("pass" if result["review_status"] == "ok"
                    else result["review_status"])),
        "notes_sha256": notes_sha,
        "review_config_id": cfg["id"],
        "workflow": cfg["workflow"],
        "runs": cfg["runs"],
        "aggregate": cfg["aggregate"],
        "blocks": {"total": len(result["blocks"]),
                   "failed": sum(1 for b in result["per_block"] if b["status"] != "ok")},
        "scores": [b["score"] for b in result["per_block"]],
        "failures": len(result["failures"]),
        "fuse_found": fuse_found,
        "confirmed_errors": result["confirmed"],
        "pending": result["pending"][:50],
        "review_status": result["review_status"],
        # 这次尝试评的是全文还是只有改动区域（局部复查会改成 changed_regions）
        "scope": "full_document",
    }


def _patch_meta_path(notes_path: Path) -> Path:
    return Path(notes_path).with_name(Path(notes_path).stem + ".patch.json")


def _write_report(report: dict, out_path: Path, *, markdown: bool = True) -> None:
    """原子落盘 JSON（默认同时重写 MD）：先写 .tmp 再 rename，断电不留半份。

    md 和 json 永远讲同一个故事：报告里写下的结论（包括「补丁被拒」「复查没跑完」）
    都必须出现在 md 里，否则人看 md 会以为这次什么都没发生。
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=1),
                   encoding="utf-8")
    tmp.replace(out_path)
    if markdown:
        write_markdown(report, out_path.parent / MARKDOWN_NAME)


def _write_refusal_markdown(doc: dict, out_path: Path) -> None:
    """最小「本次被拒」摘要：报告字段不全时也能覆盖旧 md。

    调用方只有一个职责——返回 5（原稿保留）。所以这里**不许抛**：宁可少写内容，
    也不能让 md 附件把「补丁被拒」变成未捕获异常。
    """
    patch = doc.get("patch") if isinstance(doc.get("patch"), dict) else {}
    lines = ["# 内容校验报告（局部纠错被拒）", "",
             "- 结果：本次局部纠错**未执行**，正式 notes.tex 未被改动。",
             "- 原因：%s" % (patch.get("commit_reason") or "报告未记录原因"),
             "- 评审状态：%s（沿用上一轮结论，未重新评审）"
             % (doc.get("status") or "未知"),
             "- 完整字段见 content_review.json；本次 md 只记被拒说明。", ""]
    path = Path(out_path).parent / MARKDOWN_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines), encoding="utf-8")


def _write_refusal_report(doc: dict, out_path: Path) -> None:
    """补丁被拒时同步报告：JSON 照旧记账，md 必须一起换新，且绝不向外抛异常。

    报告可能是上一轮留下的旧版/最小 JSON（``rewrite_allowed`` 允许这种），缺
    ``coverage.review.mode`` 之类字段时 ``write_markdown`` 会 KeyError。那种情况
    退化成最小摘要并提示一句：md 仍然被覆盖（不会让人看到上一版正文误以为补丁
    打上了），JSON 里也仍是新补上的拒绝记录。
    """
    try:
        _write_report(doc, out_path)
        return
    except Exception as exc:                       # noqa: BLE001
        print("  ⚠️ 报告 Markdown 渲染失败（%s: %s），改写为最小摘要"
              % (type(exc).__name__, str(exc)[:120]), file=sys.stderr)
    try:
        _write_report(doc, out_path, markdown=False)
    except Exception as exc:                       # noqa: BLE001
        print("  ⚠️ 报告 JSON 也未能更新（%s: %s）"
              % (type(exc).__name__, str(exc)[:120]), file=sys.stderr)
    try:
        _write_refusal_markdown(doc, out_path)
    except OSError as exc:
        print("  ⚠️ 拒绝说明未能写入 Markdown：%s" % exc, file=sys.stderr)


def _patch_paths(notes_path: Path) -> list[Path]:
    """本模块自己创建、也只由本模块清理的暂存文件（run.sh 不要碰它们）。"""
    stem = Path(notes_path).stem
    base = Path(notes_path).parent
    return [base / (stem + ".patch.tex"), base / (stem + ".patch.json")]


def _discard_staged(notes_path: Path) -> None:
    """丢弃暂存补丁与记录；**绝不触碰正式 notes.tex**。"""
    for path in _patch_paths(notes_path):
        try:
            path.unlink(missing_ok=True)
        except OSError:
            pass



def _auto_repair(args, **kwargs):
    """两轮局部纠错，最后一轮重写完整单元。失败始终以正式稿的行号标注。"""
    out = kwargs["out_path"]
    original = _load_report(out)
    if not rewrite_allowed(original, allow_partial_blocks=True, **{k: kwargs[k] for k in
                           ("cfg", "notes_sha", "fuse_sha", "fuse_found")})["allowed"]:
        return 5
    rounds = []
    feedback = ""
    for number in (1, 2, 3):
        if _sha256(kwargs["notes_path"]) != kwargs["notes_sha"]:
            return 5
        mode = "重写完整例题或小节" if number == 3 else "局部纠错"
        print(f"  第 {number}/3 轮：{mode}", flush=True)
        rc = _patch_main(args, **kwargs, repair_round_no=number, feedback=feedback)
        report = _load_report(out)
        patch = report.get("patch") or {}
        reasons = [str(r.get("reason", ""))[:240] for r in patch.get("refused", [])]
        if rc == 1:
            reasons.extend(str(e.get("reason", ""))[:240] for e in report.get("confirmed_errors", []))
        feedback = "；".join(reasons)[:1200] or str(patch.get("commit_reason", ""))[:400]
        rounds.append(dict(round=number, mode=mode, code=rc, detail=feedback))
        if rc == 0:
            report["repair_rounds"] = rounds
            _write_report(report, out)
            return 0
        # 按逻辑单元部分提交后，正式稿已安全合入通过的单元：刷新 notes_sha 与报告，下轮仅重试剩余失败单元
        if rc == 1 and patch.get("partial_commit") and report.get("confirmed_errors"):
            new_sha = _sha256(kwargs["notes_path"])
            kwargs["notes_sha"] = new_sha
            original = report
            original["repair_rounds"] = rounds
            _write_report(original, out)
            continue
        if rc not in (1, 5) or _sha256(kwargs["notes_path"]) != kwargs["notes_sha"]:
            return rc
        # 未通过复查的候选稿不能替换原稿的共识错误和定位。
        original["repair_rounds"] = rounds
        original["patch"] = patch
        _write_report(original, out)
    print("  三轮纠错均未通过，保留原稿，等待用户处理。", flush=True)
    return rc


def _patch_main(args, *, repair_round_no=0, feedback="", notes_path: Path, fuse_path: Path, out_path: Path,
                cfg: dict, notes_sha: str, fuse_sha: str,
                fuse_found: bool) -> int:
    """``--patch``：生成暂存补丁 + 只复查改动区域 + 通过后才提交。

    fuse 必须用 ``main()`` 已解析的**真实**路径/哈希：报告是在「有证据」的前提下
    评出来的，这里若谎报「没有 fuse」，正常流水线会被自己的前置检查判成「证据已
    消失」而拒绝打补丁。

    退出码：0 已提交；1 复查后仍有共识问题（未提交）；2 输入错误；
    3 有共识问题但 ``--unblocked``；4 程序故障；5 补丁被拒（原稿保留）；
    6 复查没跑完（端点不可用/离线），无法确认改对了（原稿保留）。
    """
    doc = _load_report(out_path)
    prev_review_status = (
        ((doc.get("coverage") or {}).get("review") or {}).get("status")
        or doc.get("review_status")
        or "ok"
    )
    prev_unreviewed_ranges = (
        ((doc.get("coverage") or {}).get("blocks") or {}).get("unreviewed_ranges")
        or []
    )
    checks = rewrite_allowed(doc, cfg=cfg, notes_sha=notes_sha,
                             fuse_sha=fuse_sha, fuse_found=fuse_found,
                             allow_partial_blocks=True)
    if not checks["allowed"]:
        for why in checks["reasons"]:
            print("  不打补丁：%s" % why, file=sys.stderr)
        return 1

    try:
        scan = scan_notes(notes_path)
        fuse = load_fuse(fuse_path) if fuse_found else {"sections": []}
        index = build_evidence_index(fuse)
        complete, endpoint_error = _make_complete(args, cfg, stage="6/7 局部纠错",
                                                  temperature=args.patch_temperature)
        if endpoint_error:
            print("  无法打补丁：%s" % endpoint_error, file=sys.stderr)
            return 4
        prepared = prepare_local_patches(
            notes_path=notes_path, report=doc, scan=scan, complete=complete,
            allow_partial=bool(getattr(complete, "is_remote_http", False)) and repair_round_no in (0, 1, 2),
            repair_round_no=repair_round_no, feedback=feedback,
            index=index,
        )
    except LPATCH.PatchError as exc:
        # 原文格式异常（CRLF/非法 UTF-8/含 NUL）：拒绝打补丁，原稿保持不动
        print("  ⚠️ %s：原稿保持不动" % str(exc)[:300], file=sys.stderr)
        return 5
    except Exception as exc:                            # noqa: BLE001
        print("❌ 局部补丁程序故障：%s: %s" % (type(exc).__name__, str(exc)[:300]),
              file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 4

    meta = {k: v for k, v in prepared.items()
            if k not in ("before_text", "before_raw")}
    _patch_meta_path(notes_path).write_text(
        json.dumps(meta, ensure_ascii=False, indent=1), encoding="utf-8")
    for item in prepared["refused"]:
        print("  ⚠️ 未打补丁：%s" % (item.get("reason") or "")[:200], file=sys.stderr)
    if not prepared["performed"]:
        print("  局部纠错未执行：%s" % prepared["reason"])
        # 补丁没生成也要如实记账：报告仍是上一轮全文评审的结论（status 不动），
        # 只补一条「这轮局部纠错被拒、正式 TeX 未动」，免得下次翻报告看不出原因。
        # md 必须一起换新：它是给人看的入口，留上一版正文会让人以为这次没被拒。
        doc["patch"] = {**meta, "committed": False,
                        "commit_reason": prepared["reason"],
                        "re_review": None}
        _discard_staged(notes_path)      # 先清暂存：正式 TeX 未动，也不留 patch.json
        _write_refusal_report(doc, out_path)   # 不许把退出码 5 变成未捕获异常
        return 5

    print("  %s" % prepared["reason"])
    changed = [{"start": r["start"], "end": r["end"],
                "changed": {"old_start": r["old_start"], "old_end": r["old_end"],
                            "errors": r["errors"]}}
               for r in prepared["regions"]]
    # ── 只复查「改动行 + 同节上下文」（不是全文复查，报告会如实标注）──────
    try:
        staged_scan = scan_notes(Path(prepared["staged"]))
        # 复查范围必须**扩到上下文**：只看改动行无法判断是否与前提/相邻推导冲突。
        # 边界（导言区/正文/不跨节）由 local_patch 统一处理，这里不另写一套。
        scope = list(changed)
        if repair_round_no in (1, 2):
            units = LPATCH.rewrite_ranges(staged_scan, [{"tex_line": r["start"]} for r in changed])
            for unit in units["candidates"]:
                if unit["kind"] == "example":
                    for i, r in enumerate(changed):
                        if unit["start"] <= r["start"] <= unit["end"]:
                            scope[i] = dict(r, start=unit["start"], end=max(r["end"], unit["end"]))
        focus = build_focus_blocks(staged_scan, LPATCH.re_review_regions(staged_scan, scope))
        # 按修改风险分级复查：复杂/定理/证明/整例重写保持双路独立复查；简单笔误/孤立公式走单路定向复查
        re_review_cfg = dict(cfg)
        if (getattr(complete, "is_remote_http", False)
                and not _needs_dual_re_review(
                    focus, prepared.get("applied") or [],
                    doc.get("confirmed_errors") or [], repair_round_no)):
            re_review_cfg["workflow"] = "single"
            re_review_cfg["runs"] = 1
            re_review_cfg["focus_review"] = False
        result = run_review(staged_scan, index, complete=complete, cfg=re_review_cfg,
                            blocks=focus)
    except Exception as exc:                            # noqa: BLE001
        print("❌ 局部复查程序故障：%s: %s" % (type(exc).__name__, str(exc)[:300]),
              file=sys.stderr)
        _discard_staged(notes_path)
        return 4

    covered = sum(len(b["lines"]) for b in focus)
    scope = {"kind": "changed_regions",
             "note": "只复查改动范围及同节上下文（%d 行 / 全文 %d 行），不是全文复查"
                     % (covered, staged_scan["n_lines"]),
             "regions": [{"start": b["lines"][0]["line"],
                          "end": b["lines"][-1]["line"]} for b in focus],
             "covered_lines": covered, "lecture_lines": staged_scan["n_lines"]}
    rewrite = {"performed": True, "run": 1,
               "reason": "按共识错误打局部补丁（未重写全文）",
               "report_before": {"attempt": 1,
                                 "confirmed_errors": len(doc.get("confirmed_errors") or []),
                                 "notes_sha256": prepared["before_sha256"]}}
    # 报告里的路径/哈希一律指**正式** notes.tex：复查对象是暂存稿，但对外
    # 说明的必须是磁盘上真实存在的那份（否则 run.sh 查指纹会判成 stale）。
    report = build_report(notes_path=Path(prepared["staged"]),
                          fuse_path=fuse_path if fuse_found else None,
                          scan=staged_scan, cfg=cfg, result=result,
                          attempts=[], rewrite=rewrite, fuse_found=fuse_found,
                          fuse_sha=fuse_sha, patch=meta, scope=scope)

    fresh = report["status"] == "pass"
    commit = {"committed": False, "reason": "局部复查未通过：不提交补丁"}
    rolled_back: list[dict] = []
    partial_commit = False
    repair_round = False
    if fresh:
        commit = commit_patch(prepared, notes_path)
        # 若本轮有被 plan/parse 拒绝的未修补错误（allow_partial=True），
        # 不能因已修子集复查通过就把整篇判 pass，应记为 partial_commit 并把剩余未修错误留给下一轮
        if commit.get("committed") and (prepared.get("refused") or prepared.get("deferred")):
            partial_commit = True
            applied_now = prepared.get("applied") or []
            committed_err_idxs = {
                ei for p in applied_now for ei in (p.get("errors") or [])
            }
            orig_errs = doc.get("confirmed_errors") or []
            remapped: list[dict] = []
            for idx, err in enumerate(orig_errs):
                if idx in committed_err_idxs:
                    continue
                ln = err.get("tex_line")
                shift = 0
                if isinstance(ln, int):
                    for p in applied_now:
                        if p["end"] < ln:
                            shift += len(p["replacement"].split("\n")) - (p["end"] - p["start"] + 1)
                e_copy = dict(err)
                if isinstance(ln, int):
                    e_copy["tex_line"] = ln + shift
                if isinstance(e_copy.get("tex_line_end"), int):
                    e_copy["tex_line_end"] = e_copy["tex_line_end"] + shift
                remapped.append(e_copy)
            if remapped:
                report["confirmed_errors"] = remapped
                commit["reason"] = (
                    "按逻辑单元部分提交：已提交 %d 组复查通过的修补，剩余 %d 处未覆盖错误进入下一轮"
                    % (len(applied_now), len(remapped))
                )
            else:
                partial_commit = False
    elif (repair_round_no in (1, 2) and result.get("review_status") == "ok"
          and report["status"] == "errors" and len(prepared.get("applied") or []) > 1):
        # 在 --auto-repair 第 1/2 轮中，按数学逻辑单元独立验收并提交复查通过的组，
        # 避免 1 个单元未通过连累全部已通过单元回滚（不额外嵌套重试，严格遵守 3 轮上限）。
        clean_applied, dirty_rolled = _partition_clean_patches(
            prepared, focus, result.get("confirmed") or [])
        if clean_applied and dirty_rolled:
            sub = commit_partial_patches(prepared, clean_applied, notes_path)
            if sub.get("committed"):
                partial_commit = True
                rolled_back = dirty_rolled
                commit = {
                    "committed": True,
                    "reason": ("按逻辑单元部分提交：已保存 %d/%d 组复查通过的修补，"
                               "剩余 %d 组进入下一轮重试"
                               % (len(clean_applied), len(prepared["applied"]),
                                  len(dirty_rolled))),
                }
                staged_scan = scan_notes(notes_path)
                # 仅保留未提交组的错误，并按已提交补丁的行号偏移量重算行号
                committed_err_idxs = {
                    ei for p in clean_applied for ei in (p.get("errors") or [])
                }
                orig_errs = doc.get("confirmed_errors") or []
                remapped: list[dict] = []
                for idx, err in enumerate(orig_errs):
                    if idx in committed_err_idxs:
                        continue
                    ln = err.get("tex_line")
                    shift = 0
                    if isinstance(ln, int):
                        for p in clean_applied:
                            if p["end"] < ln:
                                old_n = p["end"] - p["start"] + 1
                                new_n = len(p["replacement"].split("\n"))
                                shift += (new_n - old_n)
                    e_copy = dict(err)
                    if isinstance(ln, int):
                        e_copy["tex_line"] = ln + shift
                    if isinstance(e_copy.get("tex_line_end"), int):
                        e_copy["tex_line_end"] = e_copy["tex_line_end"] + shift
                    remapped.append(e_copy)
                report["confirmed_errors"] = remapped
    elif (not repair_round_no and result.get("review_status") == "ok"
          and report["status"] == "errors"
          and bool(getattr(complete, "is_remote_http", False))):
        # 1) 对未通过复查的区域做最多 1 轮带反馈的定向二次修补 + 二次局部复查
        clean_applied, repaired_patches, still_rolled = _repair_failed_patches(
            prepared=prepared, scan=scan, focus_blocks=focus,
            confirmed_errors=result.get("confirmed") or [], complete=complete,
            index=index,
        )
        if repaired_patches:
            repair_round = True
            merged = sorted(clean_applied + repaired_patches, key=lambda p: p["start"])
            try:
                rep_raw = LPATCH.apply_patches(
                    prepared["before_raw"], prepared["before_text"], merged)
                rep_probs = LPATCH.outside_unchanged(
                    prepared["before_raw"], rep_raw, merged)
            except LPATCH.PatchError:
                rep_raw, rep_probs = None, ["apply_failed"]
            if rep_raw is not None and not rep_probs:
                staged_p = Path(prepared["staged"])
                staged_p.write_bytes(rep_raw)
                rep_scan = scan_notes(staged_p)
                rep_regions = LPATCH.shifted_ranges(merged)
                # 只复查二次修补过的区域
                repaired_starts = {p["start"] for p in repaired_patches}
                rep_changed = [
                    {"start": r["start"], "end": r["end"],
                     "changed": {"old_start": r["old_start"], "old_end": r["old_end"],
                                 "errors": r["errors"]}}
                    for p, r in zip(merged, rep_regions)
                    if p["start"] in repaired_starts
                ]
                rep_focus = build_focus_blocks(
                    rep_scan, LPATCH.re_review_regions(rep_scan, rep_changed))
                rep_res = run_review(rep_scan, index, complete=complete, cfg=cfg,
                                     blocks=rep_focus)
                if rep_res.get("review_status") == "ok":
                    rep_prep_view = {"applied": merged, "regions": rep_regions}
                    clean_after, dirty_after = _partition_clean_patches(
                        rep_prep_view, rep_focus, rep_res.get("confirmed") or [])
                    # 第一轮已干净的补丁不在 rep_focus 中，默认保持干净
                    clean_applied = clean_after
                    rolled_back = still_rolled + dirty_after
                    if not rolled_back and len(clean_applied) == len(prepared["applied"]):
                        sub_prep = {
                            "performed": True,
                            "staged": str(staged_p),
                            "before_sha256": prepared["before_sha256"],
                            "after_sha256": hashlib.sha256(rep_raw).hexdigest(),
                        }
                        commit = commit_patch(sub_prep, notes_path)
                        if commit.get("committed"):
                            commit["reason"] = (
                                "二次定向修补后局部复查全部通过，已提交 %d 处补丁（范围之外字节未变）"
                                % len(clean_applied))
                            staged_scan = rep_scan
                            report["status"] = "pass"
                            report["confirmed_errors"] = []
                            report["next_action"] = _next_action("pass")
                            report["patch"]["applied"] = clean_applied
                            result = rep_res
                    else:
                        result = rep_res
                else:
                    rolled_back = still_rolled + [
                        {"range": [p["start"], p["end"]],
                         "errors": list(p.get("errors") or []),
                         "why": p.get("why") or "",
                         "reason": "二次复查未完成，保守回滚"}
                        for p in repaired_patches
                    ]
            else:
                rolled_back = still_rolled + [
                    {"range": [p["start"], p["end"]],
                     "errors": list(p.get("errors") or []),
                     "why": p.get("why") or "",
                     "reason": "二次修补应用校验未通过，回滚"}
                    for p in repaired_patches
                ]
        else:
            rolled_back = still_rolled

        # 2) 若二次修补后仍有部分区域未通过，则按区局部提交已复查干净的补丁
        if not commit["committed"] and clean_applied and rolled_back:
            sub = commit_partial_patches(prepared, clean_applied, notes_path)
            if sub.get("committed"):
                partial_commit = True
                commit = {
                    "committed": True,
                    "reason": ("按区局部提交：已提交 %d/%d 处复查通过的补丁，"
                               "回滚 %d 处未通过补丁（原稿仍含未消除错误）"
                               % (len(clean_applied), len(prepared["applied"]),
                                  len(rolled_back))),
                }
                staged_scan = scan_notes(notes_path)
    report["patch"].update({"committed": commit["committed"],
                            "partial_commit": partial_commit,
                            "repair_round": repair_round,
                            "committed_count": (
                                len(prepared["applied"]) - len(rolled_back)
                                if commit["committed"] else 0),
                            "rolled_back": rolled_back,
                            "commit_reason": commit["reason"],
                            "re_review": {"status": report["status"],
                                          "scope": scope}})
    if not commit["committed"]:
        _discard_staged(notes_path)
        # 复查没过/提交被拒：报告与 md 仍然落盘（如实记录这次尝试），但原稿/PDF 不动。
        # 关键：**当前** notes.tex 里那些共识错误还在，报告绝不能再报 pass：
        # 复查自己没跑完就照实记（unavailable/partial），复查通过了却没提交才记 errors。
        if report["status"] == "pass":
            report["status"] = "errors"
        report["next_action"] = _next_action(report["status"])
        report["review_status"] = prev_review_status
        report["repair_status"] = "failed"
        report["compile_status"] = "blocked"
    elif partial_commit:
        _discard_staged(notes_path)
        # 按区部分提交：仍有未通过复查的错误留在正式稿中，报告诚实保持 errors
        report["status"] = "errors"
        report["next_action"] = _next_action("errors")
        report["review_status"] = prev_review_status
        report["repair_status"] = "repaired_partial"
        report["compile_status"] = "blocked"
        report["rewrite_allowed"] = bool(report.get("confirmed_errors")) and (prev_review_status == "ok")
        report.setdefault("coverage", {}).setdefault("review", {})["status"] = prev_review_status
        if prev_unreviewed_ranges:
            report.setdefault("coverage", {}).setdefault("blocks", {})[
                "unreviewed_ranges"
            ] = prev_unreviewed_ranges
    else:
        report["review_status"] = prev_review_status
        report["repair_status"] = "repaired_all"
        if prev_review_status == "partial":
            # 严禁将部分审稿成功标记为完整通过
            report["status"] = "partial"
            report["compile_status"] = "partial_review_repaired"
            report["next_action"] = (
                "已完成已审块的局部修补，但仍有未完成审稿区域，不能标记为完整通过"
            )
            if prev_unreviewed_ranges:
                report.setdefault("coverage", {}).setdefault("blocks", {})[
                    "unreviewed_ranges"
                ] = prev_unreviewed_ranges
        else:
            report["compile_status"] = "allowed"
    # 报告的 notes/fuse 永远指向磁盘上真实的那份，免得查指纹时被判成 stale
    report["notes"] = {"path": str(notes_path),
                       "sha256": _sha256(notes_path),
                       "lines": scan["n_lines"] if not commit["committed"]
                                else staged_scan["n_lines"],
                       "sections": [{"title": s["title"], "line": s["line"]}
                                    for s in (scan if not commit["committed"]
                                              else staged_scan)["sections"]]}
    # 尝试历史：第 1 次是「全文评审发现共识问题」，第 2 次是「局部复查」
    history = [a for a in (doc.get("attempts") or [])
               if isinstance(a, dict) and a.get("notes_sha256") == prepared["before_sha256"]]
    if not history:
        history = [{"attempt": 1, "when": doc.get("generated_at") or _now(),
                    "status": "errors", "notes_sha256": prepared["before_sha256"],
                    "review_config_id": cfg["id"], "workflow": cfg["workflow"],
                    "runs": cfg["runs"], "aggregate": cfg["aggregate"],
                    "blocks": {"total": (doc.get("coverage") or {}).get(
                                   "blocks", {}).get("total", 0),
                               "failed": 0},
                    "scores": [], "failures": 0, "fuse_found": fuse_found,
                    "confirmed_errors": doc.get("confirmed_errors") or [],
                    "pending": [], "review_status": "ok",
                    "scope": "full_document"}]
    history.append(_attempt_record(len(history) + 1,
                                   notes_sha=report["notes"]["sha256"],
                                   result=result, cfg=cfg,
                                   fuse_found=fuse_found))
    history[-1]["scope"] = "changed_regions"      # 第 2 次只复查了改动区域
    history[-1]["reviewed_regions"] = scope["regions"]
    report["attempt_count"] = len(history)
    report["attempts"] = history
    _write_report(report, out_path)

    if commit["committed"] and not partial_commit:
        _discard_staged(notes_path)      # 提交成功后清掉自己的暂存/记录
        print("  ✅ %s" % commit["reason"])
        return 0
    if partial_commit:
        print("  ⚠️ %s" % commit["reason"])
        return 3 if args.unblocked else 1
    print("  ⚠️ %s" % commit["reason"])
    if report["status"] in ("unavailable", "not_reviewed", "partial"):
        # 复查没跑完：改稿依据无法验证，原稿保留（run.sh 按降级开关决定是否继续）
        return 6
    if report["status"] == "errors":
        return 3 if args.unblocked else 1
    return 5


def main(argv=None) -> int:
    args = _parser().parse_args(argv)
    runs = args.runs if args.runs is not None else PGL.DEFAULT_RUNS

    if args.describe:
        print(json.dumps({**PGL.describe(), "report_version": REPORT_VERSION,
                          "schema_version": SCHEMA_VERSION,
                          "defaults": {"workflow": PGL.DEFAULT_WORKFLOW,
                                       "runs": PGL.DEFAULT_RUNS,
                                       "aggregate": PGL.DEFAULT_AGGREGATE,
                                       "temperature": PGL.DEFAULT_TEMPERATURE,
                                       "block_lines": DEFAULT_BLOCK_LINES,
                                       "block_chars": DEFAULT_BLOCK_CHARS}},
                         ensure_ascii=False, indent=1))
        return 0

    try:
        notes_path, fuse_path, out_path, _ = _report_paths(args)
    except SystemExit as exc:
        print("❌ %s" % exc, file=sys.stderr)
        return 2
    if not notes_path.is_file():
        print("❌ 找不到讲义：%s" % notes_path, file=sys.stderr)
        return 2

    reference = _read_text_arg(args.reference)
    rubric = _read_text_arg(args.rubric)
    cfg = review_config(skip_model=args.skip_model, api=args.api, model=args.model,
                        workflow=args.workflow, runs=runs, aggregate=args.aggregate,
                        max_tokens=args.review_max_tokens,
                        temperature=args.review_temperature,
                        block_lines=args.block_lines, block_chars=args.block_chars,
                        reference=reference, rubric=rubric)
    notes_sha = _sha256(notes_path)
    fuse_found = fuse_path.is_file()
    fuse_sha = _sha256(fuse_path) if fuse_found else ""

    if args.patch or args.auto_repair:
        repair = _auto_repair if args.auto_repair else _patch_main
        return repair(args, notes_path=notes_path, fuse_path=fuse_path,
                           out_path=out_path, cfg=cfg, notes_sha=notes_sha,
                           fuse_sha=fuse_sha, fuse_found=fuse_found)

    if args.check_report or args.check_rewrite or args.status_word:
        doc = _load_report(out_path)
        if args.status_word:
            print(report_status_word(doc, cfg=cfg, notes_sha=notes_sha,
                                     fuse_sha=fuse_sha, fuse_found=fuse_found))
            return 0
        if args.check_report:
            res = verdict(doc, cfg=cfg, notes_sha=notes_sha, fuse_sha=fuse_sha,
                          fuse_found=fuse_found)
            for why in res["reasons"]:
                print("  不复用校验报告：%s" % why, file=sys.stderr)
            return 0 if res["reusable"] else 1
        res = rewrite_allowed(doc, cfg=cfg, notes_sha=notes_sha,
                              fuse_sha=fuse_sha, fuse_found=fuse_found)
        for why in res["reasons"]:
            print("  不自动重写：%s" % why, file=sys.stderr)
        return 0 if res["allowed"] else 1

    try:
        scan = scan_notes(notes_path)
        fuse = load_fuse(fuse_path) if fuse_found else {"sections": [], "found": False}
        index = build_evidence_index(fuse)
        complete, endpoint_error = _make_complete(args, cfg)
        if endpoint_error:
            cfg["endpoint_error"] = endpoint_error

        if complete is None and not args.skip_model:
            # 端点配不上：不调模型，但报告照出、状态如实记 unavailable
            result = {
                "blocks": build_blocks(scan, max_lines=cfg["block_lines"],
                                       max_chars=cfg["block_chars"]),
                "per_block": [], "confirmed": [], "pending": [],
                "pending_truncated": 0,
                "failures": [{"stage": "endpoint", "kind": "unavailable",
                              "reason": endpoint_error}],
                "review_status": "unavailable",
                "review_status_reason": "审阅端点不可用：%s" % endpoint_error,
                "n_lines": 0, "block_scores": [],
            }
            for i, blk in enumerate(result["blocks"], 1):
                result["per_block"].append({
                    "index": i, "status": "not_run", "title": blk["title"],
                    "line_start": blk["lines"][0]["line"],
                    "line_end": blk["lines"][-1]["line"],
                    "lines": len(blk["lines"]), "evidence": 0,
                    "score": None, "per_run": [], "n_valid": 0, "n_failed": 0,
                    "consensus": 0, "pending": 0, "failures": 0})
        else:
            def _progress(i, n, rec):
                if not args.quiet:
                    print("  块 %d/%d：L%d–L%d %s（%s）"
                          % (i, n, rec["line_start"], rec["line_end"],
                             rec["title"] or "-", rec["status"]), file=sys.stderr)
            result = run_review(scan, index, complete=complete, cfg=cfg,
                                reference=reference, rubric=rubric,
                                progress=_progress)
    except Exception as exc:                            # noqa: BLE001
        print("❌ 内容校验程序故障：%s: %s" % (type(exc).__name__, str(exc)[:300]),
              file=sys.stderr)
        import traceback
        traceback.print_exc()
        return 4

    # ── 尝试历史 ────────────────────────────────────────────────────
    attempts: list[dict] = []
    prev: dict = {}
    if out_path.is_file():
        prev = _load_report(out_path)
        old = prev.get("attempts")
        if isinstance(old, list):
            attempts = [a for a in old if isinstance(a, dict)]
    # 旧版本/旧配置的报告不能当成「上一轮」续写：它没跑过这套评审
    if prev and (prev.get("report_version") != REPORT_VERSION
                 or (prev.get("review") or {}).get("engine") != PGL.SCHEMA):
        prev, attempts = {}, []
    prev_rewrite = prev.get("rewrite") or {}

    attempt_no = args.attempt
    if attempt_no is None:
        attempt_no = (max((a.get("attempt") or 0) for a in attempts) if attempts else 0) + 1
    if attempt_no <= 1:
        attempts, prev_rewrite = [], {}
    round_run = prev_rewrite.get("run")
    if not isinstance(round_run, int):
        round_run = attempt_no
    if attempt_no <= 1:
        round_run = 1
    attempts = [a for a in attempts if (a.get("attempt") or 0) < attempt_no]
    attempts.append(_attempt_record(attempt_no, notes_sha=notes_sha, result=result,
                                    cfg=cfg, fuse_found=fuse_found))
    attempts.sort(key=lambda a: a.get("attempt") or 0)

    rewrite = dict(prev_rewrite) if attempt_no > 1 else {"performed": False}
    rewrite.setdefault("performed", False)
    rewrite["run"] = round_run
    if attempt_no > 1 and not rewrite.get("performed"):
        rewrite["performed"] = True
        rewrite.setdefault("reason", "第 1 次校验发现共识问题，已带报告反馈重写")
        rewrite.setdefault("report_before", {
            "attempt": 1,
            "confirmed_errors": len(attempts[0].get("confirmed_errors") or []),
            "notes_sha256": attempts[0].get("notes_sha256") if attempts else "",
        })

    report = build_report(notes_path=notes_path,
                          fuse_path=fuse_path if fuse_found else None,
                          scan=scan, cfg=cfg, result=result, attempts=attempts,
                          rewrite=rewrite, fuse_found=fuse_found, fuse_sha=fuse_sha)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(report, ensure_ascii=False, indent=1), encoding="utf-8")
    tmp.replace(out_path)
    write_markdown(report, out_path.parent / MARKDOWN_NAME)

    if not args.quiet:
        print("⑥b 内容校验：%s（第 %d 次；评审 %s，%d 块，配置 %s）"
              % (_status_label(report["status"]), attempt_no,
                 report["coverage"]["review"]["status"],
                 report["coverage"]["blocks"]["total"], cfg["id"]))
        print("  报告：%s" % out_path)
        print("  评审：%s × %d / 聚合 %s%s"
              % (cfg["workflow"], cfg["runs"], cfg["aggregate"],
                 "（模型 %s）" % cfg["model"] if cfg["model"] else ""))
        for e in report["confirmed_errors"][:8]:
            print("  ❌ notes.tex:%s  %s" % (e.get("tex_line"),
                                            (e.get("reason") or "")[:90]))
        if report["pending"]:
            print("  ⚠️ 待复核 %d 条（不阻断，见报告）" % len(report["pending"]))
        if report["status"] in ("not_reviewed", "unavailable", "partial"):
            print("  ⚠️ 本次不能算「已检查」：%s"
                  % report["coverage"]["review"]["reason"],
                  file=sys.stderr)

    if report["status"] == "errors":
        return 3 if args.unblocked else 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
