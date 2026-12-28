#!/usr/bin/env python3
r"""local_patch.py —— ⑥b 共识错误的**局部**改正（不做全文重写）。

为什么需要这一层
================
旧流程一旦评审出「共识通过的可重写问题」，就把整份 ``content_review.json``
丢回 ⑥ 写稿模型，让它**重写整篇讲义**。代价很实际：

* 写稿是全文生成，没被指出问题的段落也会被顺手改写（用户改动、公式编号、
  图片位置都可能漂移），评审只证明了「那几行有错」，没授权改别处；
* 重写稿还要再走一遍全文评审，慢且贵，而真正变动的往往只有一行公式。

这里改成：**只在错误所在的最小可改单位上打补丁**（行间公式整块 / 段落），
同节的前提与相邻推导只作为**只读上下文**送给模型，不进替换范围。

模块边界
========
只做纯逻辑（切范围、拼提示、校验补丁、应用到文本），**不碰网络、不写报告**；
端点调用、报告落盘、staging 与原子替换都在 ``content_review.py`` 的
``--patch`` 流程里，便于单独测试。

安全底线（任何一条不满足就整个补丁作废，原稿保持不动）
======================================================
* 范围必须落在正文内、不跨主节标题、不超 :data:`MAX_PATCH_LINES` 行；
* 模型给的 ``quote`` 必须与原文**逐字一致**（空白归一后比较），
  且 ``start_line``/``end_line`` 必须落在允许范围内、按完整单元对齐；
* 替换文本不得含导言区/文档结构/宏包/``\\input``/``\\section`` 之类越权内容，
  括号、环境、``$``/``\\[`` 必须自平衡（不能把环境改断在边界上）；
* 补丁之间不得重叠；应用后**范围之外的字节必须与原文完全一致**（会逐字校验）。
"""
from __future__ import annotations

import json
import os
import re
from pathlib import Path

import proofgrader_lite as PGL
import review_policy as policy

#: 一个补丁最多覆盖多少行（含多步推导/证明环境，段落一般远小于此）。
MAX_PATCH_LINES = 40
#: 每侧附带多少行只读上下文（同节、不进替换范围）。
CONTEXT_LINES = 8
#: 一次最多打几个补丁；``None`` 表示不截断（由逐区校验与局部复查兜底）。
MAX_PATCHES: int | None = None
#: 替换文本长度上限（相对原文的倍数 + 固定余量）。
MAX_GROWTH = 4.0

#: 出现即拒绝：这些是「越权改全文」的典型标记，不是局部纠错该碰的东西。
_FORBIDDEN = (
    r"\documentclass", r"\usepackage", r"\begin{document}", r"\end{document}",
    r"\input", r"\include", r"\write", r"\catcode", r"\makeatletter",
    r"\section", r"\subsection", r"\subsubsection", r"\paragraph",
    r"\tableofcontents", r"\bibliography",
)
_ENV = re.compile(r"\\(begin|end)\{([A-Za-z*]+)\}")
_LINENO_PREFIX = re.compile(r"^\s*L\d+\s*\|")
_STRUCT_ONLY_RE = re.compile(
    r"^(?:\\(?:begin|end)\{[A-Za-z*]+\}(?:\[[^\]]*\])?|\\\[|\\\]|\$\$|\\item)\s*$"
)


def _is_trivial_ctx_line(s: str) -> bool:
    """短通用行或纯结构定界行（如 `\\[`、`\\end{itemize}`、`因此，`）不应触发只读上下文误杀。"""
    return len(s) < 8 or bool(_STRUCT_ONLY_RE.match(s))


class PatchError(Exception):
    """补丁本身不合法（不是程序故障）：调用方据此保留原稿。"""


def _ws(text) -> str:
    r"""空白归一：只压缩空白，**不动** ``\left``/花括号等 TeX 记号。

    引文核对要「逐字」，所以不能像评审归一化那样把 ``{}`` 也去掉。
    """
    return " ".join(str(text or "").split())


def _split_lines(text: str) -> list[str]:
    return str(text).split("\n")


# ═══════════════════════════════════════════════════════════════════════
# 一、把「确认错误」变成可改范围
# ═══════════════════════════════════════════════════════════════════════
def _as_int(value):
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value


def _unit_of(units: list[dict], line: int) -> dict | None:
    for u in units:
        if u["start"] <= line <= u["end"]:
            return u
    return None


def _is_plain(units: list[dict], line: int) -> bool:
    return any(u["start"] == line and u["end"] == line for u in units)


def _blank(text: str) -> bool:
    return not str(text).strip()


def _grow_paragraph(scan: dict, start: int, end: int, *, max_lines: int) -> tuple:
    """单行单元向上下扩成完整段落（连续非空、同一个主节、不碰标题/公式块）。"""
    units, lines = scan["units"], scan["lines"]
    section = scan["section_at"](start)["line"]
    heading_lines = {h["line"] for h in scan["headings"]}

    def _ok(n: int) -> bool:
        if n < scan["body_start"] or n > len(lines):
            return False
        if n in heading_lines or _blank(lines[n - 1]):
            return False
        if not _is_plain(units, n):
            return False                 # 行间公式/盒子整块自成一个单元，别并进来
        return scan["section_at"](n)["line"] == section

    while end - start + 1 < max_lines and _ok(start - 1):
        start -= 1
    while end - start + 1 < max_lines and _ok(end + 1):
        end += 1
    return start, end


_THEOREM_ENV_RE = re.compile(
    r"\\begin\{(theorem|lemma|proposition|corollary|definition|claim|fact|remark|example)\*?\}"
)
_LINE_REF_RE = re.compile(r"(?:(?<![A-Za-z0-9])L|第\s*)([0-9]{1,5})(?:\s*行)?")


def _expand_premise_or_env(scan: dict, start: int, end: int, err: dict, *,
                           max_lines: int) -> tuple[int, int]:
    """把错误所在的定理/命题环境前提行（或报错理由中显式点到的同节前提行）纳入可改范围。

    典型场景：定理前提在 L634、结论列表在 L636–637，两者之间隔了空行或 ``\\begin{enumerate}``，
    仅按单段扩展会把 L634 锁在只读上下文里，导致 ``missing_condition`` 无法修补前提而反复回滚。
    """
    lines = scan["lines"]
    units = scan["units"]
    section = scan["section_at"](start)["line"]
    heading_lines = {h["line"] for h in scan["headings"]}
    body_start = scan["body_start"]

    def _safe_span(lo: int, hi: int) -> bool:
        if lo < body_start or hi > len(lines) or lo > hi:
            return False
        if hi - lo + 1 > max_lines:
            return False
        if any(lo <= h <= hi for h in heading_lines):
            return False
        return (scan["section_at"](lo)["line"] == section
                and scan["section_at"](hi)["line"] == section)

    # 1) 若落在同节定理类环境内且整体不超限，向上收到 \begin{theorem/...}、向下收到 \end{...}
    search_lo = max(body_start, start - max_lines)
    for ln in range(start, search_lo - 1, -1):
        if ln in heading_lines or scan["section_at"](ln)["line"] != section:
            break
        m = _THEOREM_ENV_RE.search(lines[ln - 1])
        if m:
            env_name = m.group(1)
            end_pat = re.compile(r"\\end\{" + re.escape(env_name) + r"\*?\}")
            # 确认这个环境在 start 之前尚未闭合
            closed_before = any(end_pat.search(lines[k - 1]) for k in range(ln, start))
            if not closed_before:
                env_end = end
                for k in range(end, min(len(lines), ln + max_lines - 1) + 1):
                    if end_pat.search(lines[k - 1]):
                        env_end = k
                        break
                if _safe_span(ln, env_end):
                    start, end = ln, env_end
                elif _safe_span(ln, end):
                    start = ln
            break

    # 2) 若报错理由/复核依据明确点了同节前几行的前提行（如 L634 / 第634行），向前纳入
    text = "%s %s" % (err.get("reason") or "", err.get("check") or "")
    for m in _LINE_REF_RE.finditer(text):
        ref = int(m.group(1))
        if 0 < start - ref <= 15:
            u = _unit_of(units, ref)
            cand_start = min(ref, u["start"]) if u else ref
            if _safe_span(cand_start, end):
                start = cand_start
    return start, end


def _clamp_body(scan: dict, start: int, end: int) -> tuple:
    body_end = len(scan["lines"])
    for i, raw in enumerate(scan["lines"], 1):
        if raw.strip() == r"\end{document}":
            body_end = i - 1
            break
    start = max(start, scan["body_start"])
    end = min(end, body_end)
    return start, end


def _snap_to_units(scan: dict, start: int, end: int) -> tuple[int, int]:
    """若起止行落在某个多行单元内部，向外吸附到该完整单元的起止行，避免半切公式块。"""
    changed = True
    while changed:
        changed = False
        for u in scan["units"]:
            if u["start"] <= end and u["end"] >= start:
                if u["start"] < start:
                    start = u["start"]
                    changed = True
                if u["end"] > end:
                    end = u["end"]
                    changed = True
    return start, end


_CASCADE_CONNECTOR_RE = re.compile(
    r"^\s*(?:由此|从而|因此|故|于是|进而|代入|将上式|由上式|结合上式|进而可得|即得|可得)"
)
_MATH_SYM_RE = re.compile(r"\\[A-Za-z]{2,}|(?<![A-Za-z\\])[A-Za-z](?:_\{?[A-Za-z0-9]+\}?)?(?![A-Za-z])")
_MATH_STOP = frozenset({
    r"\begin", r"\end", r"\left", r"\right",
    r"\frac", r"\dfrac", r"\text", r"\mathrm", r"\mathbf", r"\cdot",
})


def _math_symbols(text: str) -> set[str]:
    cleaned = _ENV.sub(" ", text)
    return {m for m in _MATH_SYM_RE.findall(cleaned) if m not in _MATH_STOP}


_LOGICAL_ENV_RE = re.compile(
    r"\\begin\{(proof|example|solution|theorem|lemma|proposition|corollary)\*?\}"
)
_LOGICAL_ENV_END_RE = re.compile(
    r"\\end\{(proof|example|solution|theorem|lemma|proposition|corollary)\*?\}"
)


def _enclosing_logical_env(scan: dict, line: int) -> tuple[str, int, int] | None:
    """若 ``line`` 位于同一个 proof/example/theorem 等逻辑环境内，返回 (env_name, start, end)。"""
    lines = scan["lines"]
    stack: list[tuple[str, int]] = []
    for idx, text in enumerate(lines, 1):
        m_open = _LOGICAL_ENV_RE.search(text)
        if m_open:
            stack.append((m_open.group(1), idx))
        m_close = _LOGICAL_ENV_END_RE.search(text)
        if m_close and stack:
            env_name, start_ln = stack.pop()
            if start_ln <= line <= idx:
                return (env_name, start_ln, idx)
    return None


def _paired_formula(scan, start, end, line, max_lines):
    """同一个被指控的公式在命题和紧跟的证明里重复出现时，两处必须一起核对。"""
    env = _enclosing_logical_env(scan, line)
    claims = {"theorem", "lemma", "proposition", "corollary"}
    if not env or env[0] not in claims | {"proof"}:
        return start, end
    lines = scan["lines"]
    formula = re.sub(r"\s+", "", lines[line-1]).rstrip(".。,，;；")
    if len(formula) < 10 or not re.search(r"[=<>]|\\(?:le|ge|in|ne)", formula):
        return start, end
    proof = env[0] == "proof"
    pos = env[1]-1 if proof else env[2]+1
    while 1 <= pos <= len(lines) and not lines[pos-1].strip():
        pos += -1 if proof else 1
    if pos < 1 or pos > len(lines):
        return start, end
    other = _enclosing_logical_env(scan, pos)
    if not other or (other[0] not in claims if proof else other[0] != "proof"):
        return start, end
    lo, hi = min(start,env[1],other[1]), max(end,env[2],other[2])
    if (hi-lo+1 > max_lines or lo < scan["body_start"]
            or any(lo <= h["line"] <= hi for h in scan["headings"])):
        return start, end
    if not any(formula == re.sub(r"\s+", "", s).rstrip(".。,，;；") for s in lines[other[1]-1:other[2]]):
        return start, end
    return lo, hi


def _should_cascade_merge(scan: dict, last: dict, cand: dict, *,
                          max_lines: int, max_gap: int = 3) -> bool:
    """判断相邻候选区是否应合并为同一逻辑单元/推导链补丁（防止级联错误各自孤立修补而冲突）。

    合并条件：
    1. 重叠区间一律合并；
    2. 同主节、中间无节标题、合并后不超 ``max_lines``，且满足以下任一：
       - 位于同一个 ``proof``/``example``/``theorem`` 等逻辑环境内（即使行号相隔较远，如同一道积分例题多步推导）；
       - 紧邻无间隔（``cand["start"] <= last["end"] + 1``）；
       - 间距 ``<= max_gap``、至少一侧为行间公式块（``display``），且后段显式承接上式或共享数学符号；
       - 同一小节内间距 ``<= 18``、两段均含数学公式且共享数学符号（同一道无环境包裹的例题推导链）。
    """
    if cand["start"] <= last["end"]:
        return True
    combined_end = max(last["end"], cand["end"])
    if combined_end - last["start"] + 1 > max_lines:
        return False
    if scan["section_at"](last["end"])["line"] != scan["section_at"](cand["start"])["line"]:
        return False
    if any(last["end"] < h["line"] < cand["start"] for h in scan["headings"]):
        return False
    # 同一逻辑环境（如同一 proof/example/theorem）内多个错误强制同组修补与验收
    env_prev = _enclosing_logical_env(scan, last["end"])
    env_next = _enclosing_logical_env(scan, cand["start"])
    if env_prev is not None and env_prev == env_next:
        return True
    gap = cand["start"] - last["end"] - 1
    if gap == 0:
        return True
    t_prev = "\n".join(scan["lines"][last["start"] - 1:last["end"]])
    t_next = "\n".join(scan["lines"][cand["start"] - 1:cand["end"]])
    shared_syms = _math_symbols(t_prev) & _math_symbols(t_next)
    if gap <= max_gap and (last.get("has_display", False) or cand.get("has_display", False)):
        if _CASCADE_CONNECTOR_RE.search(t_next) or shared_syms:
            return True
    # 同一小节内共享多个数学符号的多步推导（如无 \begin{example} 包裹的例题）
    if gap <= 18 and len(shared_syms) >= 2 and (last.get("has_display", False) and cand.get("has_display", False)):
        return True
    return False


def _linked_conversion(scan, unit, issue):
    """紧邻显示式且只作同量换算的一行。中间至多留一个空行，结构行一律不跳过。"""
    lines = scan["lines"]
    lo, hi = unit["start"], unit["end"] + 1
    if issue.get("category") != "formula_error" or not lines[lo-1].lstrip().startswith(r"\["):
        return
    if hi <= len(lines) and not lines[hi-1].strip():
        hi += 1
    if (hi > len(lines) or not _is_plain(scan["units"], hi)
            or scan["section_at"](lo)["line"] != scan["section_at"](hi)["line"]
            or any(lo <= h["line"] <= hi for h in scan["headings"])):
        return
    text = "\n".join(lines[lo-1:hi])
    if policy.linked_conversion(text, str(issue.get("quote") or "")):
        return lo, hi


def _linked_premise(scan, unit, issue):
    """只扩到本次审稿已逐字定位、紧邻显示式的条件引导句。题设和其他段落仍只读。"""
    lo, hi = unit["start"] - 1, unit["end"]
    refs = issue.get("review_refs") or []
    line = _as_int(issue.get("tex_line"))
    if (not refs or lo < scan["body_start"] or not policy.hypothesis_gap(issue)
            or not _is_plain(scan["units"], lo) or scan["lines"][lo].strip() != r"\["
            or scan["lines"][hi-1].strip() != r"\]" or not line or not lo < line <= hi
            or any(lo <= h["line"] <= hi for h in scan["headings"])):
        return
    row = scan["lines"][lo-1]
    if (re.search(r"\\(?:begin|end|item|includegraphics|label|[a-z]*section)|[%？?]", row)
            or not re.search(r"(?:若|当|假设|只要|如果)[^。；\n]{1,100}(?:则|那么|可得)[：:]?\}?\s*$", row)):
        return
    digest = policy._reference_hash(scan, lo, line)
    if digest and any(isinstance(ref, dict) and ref.get("line") == lo and ref.get("sha256") == digest
                      for ref in refs):
        return lo, hi


def _limit_parts(line):
    """只读完整单行公式的极限下标。限制语法，不把后面的函数或等号并入下标。"""
    m = re.match(r"\s*\\lim_\{", line)
    if not m or len(line) > 400 or line.count(r"\lim") != 1 or "%" in line:
        return
    depth = 1
    for i in range(m.end(), len(line)):
        if line[i] in "{}":
            if line[i-1] == "\\":
                return
            depth += 1 if line[i] == "{" else -1
            if not depth:
                subscript = line[m.end():i]
                if (r"\to" in subscript and "=" in line[i+1:]
                        and not re.search(r"\\(?:begin|end|label|tag|tsmark)|[$#]", subscript)):
                    return m[0], subscript, line[i:]
                return


def _linked_limits(scan, line, issue, errors, max_lines):
    """定义句与同段中已有审校引用的重复极限下标，绑定为一个受限目标。"""
    rows = scan["lines"]
    quote = issue.get("quote") or ""
    if (os.getenv("L2T_GPU_ECONOMY") != "1" or issue.get("category") != "missing_condition"
            or not issue.get("review_refs") or not quote or rows[line-1].count(quote) != 1
            or not re.search("极限|趋于", quote) or (issue.get("tex_line_end") or line) != line):
        return
    ends = []
    for k in range(line+1, min(line+min(max_lines, 18)-1, len(rows))):
        row = rows[k-1]
        if re.search(r"\\(?:begin|end|item|includegraphics|label|[a-z]*section|paragraph)|"
                     r"[%？?]|反例|另设|另取|换言之，若|下(?:一)?例|例题", row):
            break
        if row.strip() != r"\[":
            if row.strip() and not _is_plain(scan["units"], k) and not any(k in (x, x+1) for x in ends):
                break
            continue
        if k+2 > len(rows) or rows[k+1].strip() != r"\]":
            break
        display = _limit_parts(rows[k])
        digest = policy._reference_hash(scan, k+1, line)
        if (not display or not digest or not any(ref.get("line") == k+1 and ref.get("sha256") == digest
                for ref in issue["review_refs"] if isinstance(ref, dict))):
            break
        if ends and display[1] != _limit_parts(rows[ends[0]-1])[1]:
            break
        ends.append(k+1)
    if len(ends) < 2 or ends[-1]+2-line > max_lines:
        return
    if any(e is not issue and line <= (e.get("tex_line") or 0) <= ends[-1]+1 for e in errors):
        return
    return dict(start=line, end=ends[-1]+1, displays=ends, quote=quote)


def _joint_claim(scan, issue, max_lines, retry_links=()):
    """被同一票明确指错的关联句和原单元一起返回，中间论证只读。"""
    links = policy.linked_faults(issue, scan) + list(retry_links)
    if not links:
        return
    unit = _unit_of(scan["units"], issue["tex_line"])
    if not unit:
        return
    edits = [link for link in links if link["editable"]]
    lo = min([unit["start"]] + [x["line"] for x in edits])
    hi = max([unit["end"]] + [x["line"] for x in edits])
    if hi-lo+1 > max_lines:
        return
    return dict(start=lo, end=hi, target=issue["tex_line"], unit=(unit["start"],unit["end"]), links=links)


def derivation_issue(issue):
    """只为有实证的代数变形、量纲或消元诊断提供额外的推导上下文。"""
    if (os.getenv("L2T_GPU_ECONOMY") != "1" or not issue.get("confirmed")
            or issue.get("severity") not in ("A","B") or issue.get("review_conflict")
            or issue.get("category") not in ("formula_error","calculation_error","proof_gap")):
        return False
    diagnosis = " ".join(str(issue.get(k) or "") for k in ("reason","check","verification","conclusion"))
    return bool(re.search(r"消元|消去|换元|代换|幂次|量纲|判别式|多项式|[一二三四]次(?:项|式|方程)", diagnosis))


def retry_derivation(scan, cand, issue, prior):
    """两路均指向下游同一推理时，第二轮才锁定原诊断窗口内的整条短推导。"""
    if (not derivation_issue(issue) or not issue.get("issue_id") or not issue.get("review_refs")
            or issue["issue_id"] != prior.get("issue_id") or policy.tag(issue) != policy.tag(prior)
            or any(issue.get(k) != prior.get(k) for k in ("reason","tex_line","source_window","review_refs"))
            or len(cand["errors"]) != 1 or cand["kind"] != "display"
            or any(cand.get(k) for k in ("conversions","premises","limit_groups","joint_claims"))):
        return
    verdict = prior.get("acceptance") or {}
    votes = verdict.get("votes") or []
    if (verdict.get("accepted") is not False or not verdict.get("candidate_sha256")
            or len(votes)!=2 or any(v.get("decision")!="open" for v in votes)):
        return
    # 旧候选行号可能已变，不能拿它直接授权。必须在当前原文重新找到相同的依赖关系。
    terms = re.compile(r"判别式|[一二三四]次(?:方程|多项式)|极值|驻点|根的|通解|特征值|特征方程|量纲|单位换算")
    common = set(terms.findall(votes[0].get("proof") or "")) & set(terms.findall(votes[1].get("proof") or ""))
    n = issue["tex_line"]
    rows = scan["lines"]
    lo,hi = issue.get("source_window") or (n,n)
    if (not common or not scan["body_start"] <= lo < cand["start"] <= n <= cand["end"] < hi <= len(rows)
            or (issue.get("tex_line_end") or n) != n or not issue.get("quote")
            or rows[n-1].count(issue["quote"]) != 1 or hi-lo+1 > MAX_PATCH_LINES):
        return
    refs = [ref["line"] for ref in issue["review_refs"] if lo <= ref["line"] < n
            and ref.get("sha256") and ref["sha256"] == policy._reference_hash(scan,ref["line"],n)]
    if not refs or not any(_unit_of(scan["units"],k) and not _is_plain(scan["units"],k) for k in refs):
        return
    later = [k for k in range(cand["end"]+1,hi+1) if any(term in rows[k-1] for term in common)]
    if not later:
        return
    hi = max(later)
    if hi < len(rows) and rows[hi].strip() == r"\[":
        hi += 1
    start,end = _snap_to_units(scan,lo,hi)
    quote = "\n".join(rows[start-1:end])
    if (start < lo or end > issue["source_window"][1] or end-start+1 > MAX_PATCH_LINES
            or (start,end) != _clamp_body(scan,start,end)
            or scan["heading_at"](start) != scan["heading_at"](end) or len(quote)>3600
            or quote.count(r"\[") < 3 or _balanced(quote)
            or re.search(r"\\(?:begin|end|item|includegraphics|label|[a-z]*section|paragraph)|"
                         r"[%？?]|反例|另设|另取|下(?:一)?例|例题|习题|题目[：:]|已知",quote)):
        return
    return dict(cand,start=start,end=end,quote=quote,derivation_chain=True,**_context(scan,start,end))


def _linked_definition(scan, issue, line, end):
    """Include the cited symbol definition immediately after a display, never a new claim."""
    rows = scan["lines"]
    if end >= len(rows) or not re.search("文字|定义|量纲|释义|符号",str(issue.get("reason"))):
        return False
    lhs = re.fullmatch(r"\s*([a-zA-Z](?:_\{?\w\}?)?)\s*=\s*.+",rows[line-1])
    if not lhs or not issue.get("quote") or issue["quote"] not in rows[line-1]:
        return False
    bounds = issue.get("source_window")
    if not bounds or len(bounds)!=2 or not bounds[0]<=line<=end<bounds[1]:
        return False
    definition = rows[end].strip()
    if not re.match(r"(?:\\tsmarkcopy\{[0-9:]+\}\{)?(?:这里|其中|式中)",definition):
        return False
    if (len(definition)>360 or re.search(r"\\(?:begin|end|item|label|section|includegraphics)|[?？%]|反例|下面|另设",definition)
            or not re.search(r"\\\(\s*"+re.escape(lhs[1])+r"\s*\\\)\s*(?:是|为|表示|代表)",definition)):
        return False
    digest = policy._reference_hash(scan,end+1,line)
    return bool(digest and any(isinstance(ref,dict) and ref.get("line")==end+1 and ref.get("sha256")==digest
                               for ref in issue.get("review_refs") or []))


def _sum_key(formula):
    """忽略排版空格和单字符下标括号，保留求和指标、乘数、微分对象。"""
    text = re.sub(r"\\(?:mathrm|text)\{d\}|\\mathrm\s+d\b", "d", formula)
    text = re.sub(r"\s+|\\[,!;:]|\\(?:cdot|times|quad)\b", "", text)
    return re.sub(r"_\{([a-zA-Z])\}", r"_\1", text).rstrip("，。,.")


def _sum_product(rows, i):
    """仅识别前后两个独立公式和显式微分提示，i 为上式的零基行号。"""
    if not 1 <= i < len(rows)-5 or r"\sum" not in rows[i]:
        return None
    if [rows[i+k].strip() for k in (-1,1,3,5)] != [r"\[",r"\]",r"\[",r"\]"]:
        return None
    bridge = rows[i+2]
    if (len(bridge)>360 or not re.search("求微分|取微分|作微分|全微分", bridge)
            or re.search(r"若|假设|反例|不成立|错误|忽略|另设|下例|[?？%]|\\(?:begin|end|item|label|[a-z]*section|paragraph)", bridge)):
        return None
    # U = [Σ_j x_j y_j =] Σ_j x_j f_j . 允许分布名下标在下式中简写。
    key = _sum_key(rows[i])
    match = re.fullmatch(
        r"(?P<lhs>[A-Za-z])=(?P<sum>\\sum_(?P<index>[a-zA-Z]))"
        r"(?P<x>(?:[a-zA-Z]|\\[a-zA-Z]+)_(?P=index))"
        r"(?:(?P<alias>(?:[a-zA-Z]|\\(?:bar|overline)\{[a-zA-Z]\})_(?P=index))=(?P=sum)(?P=x))?"
        r"(?P<f>[a-zA-Z](?:_(?P=index)|_\{[A-Z]+(?:/[A-Z]+)+\})?)", key)
    if not match:
        return None
    total, summation, x, f = match["lhs"], match["sum"], match["x"], match["f"]
    if "/" in f:
        f = f[0]
    derivative = f"d{total}={summation}{x}d{f}+{summation}{f}d{x}"
    if _sum_key(rows[i+4]) == derivative:
        return match


def _sync_sum_product(scan, start, end, replacement):
    """防止在求和式引入权重后仍沿用无权重的导数。只在获准的范围内修复。"""
    lines = scan["lines"]
    proposed = replacement.splitlines()
    for i in range(start-1, end):
        match = _sum_product(lines, i)
        if not match:
            continue
        # 只拦截在相同位置增加一个同指标因子的明确改动，不推断新变量是否常量。
        summation, x, f = match["sum"], match["x"], match["f"]
        prefix = match[0][:match.start("f")-len(x)]
        factor = r"[a-zA-Z]_" + match["index"]
        x_key, f_key = re.escape(x), re.escape(f)
        if len(f) == 1 or "/" in f:
            f_key = rf"(?:{f_key}|{f[0]}_{match['index']})"
        weighted = re.compile(re.escape(prefix) + rf"(?:{x_key}{factor}{f_key}|{factor}{x_key}{f_key}|{x_key}{f_key}{factor})")
        hits = [k for k, line in enumerate(proposed) if weighted.fullmatch(_sum_key(line))]
        if not hits:
            continue
        if end < i+6:
            raise PatchError(f"L{i+1} 引入权重，须同时核对 L{i+5} 的乘积微分，不能仅改上式")
        if (start == i and end == i+6 and len(proposed)==3 and hits==[1]
                and proposed[0] == lines[i-1] and proposed[2] == lines[i+1]):
            # 旧式响应只回了上式。下式也必须在已授权、有哈希的目标内，才可补齐。
            proposed.extend(lines[i+2:i+6])
        old = _sum_key(lines[i+4])
        for k in hits:
            if start == i and end == i+6:
                if (k != 1 or len(proposed) != 7
                        or _ANCHORS.findall(lines[i+2]) != _ANCHORS.findall(proposed[3])
                        or any(proposed[j].strip() != lines[i-1+j].strip() for j in (0,2,4,6))
                        or not proposed[5].strip()):
                    raise PatchError("请整段返回求和式、原释义和微分式，保持时间戳和公式环境")
            if k+4 >= len(proposed) or _sum_key(proposed[k+4]) != old:
                # 改动了微分式时，若任一整项仍原样保留，不能只给另一项乘权重。
                lhs, rhs = old.split("=")
                for line in proposed[k+1:k+7]:
                    key = _sum_key(line)
                    if key.startswith(lhs+"=") and set(key[len(lhs)+1:].split("+")) & set(rhs.split("+")):
                        raise PatchError("求和式新增权重后，微分式仍沿用原来的无权重项，请逐项复算")
                continue
            alias = match["alias"]
            if not alias or proposed[k+1:k+4] != lines[i+1:i+4]:
                raise PatchError("求和式新增权重后未同步修改乘积微分，请按同一组变量重算")
            # 两个版本都明示同一个未改变的中间等式，直接对它用乘积法则。
            # 不假设权重恒定，也不改动对「第一项、第二项」的文字说明。
            punct = re.search(r"[，。,.]?\s*$", proposed[k+4])[0]
            proposed[k+4] = (rf"\mathrm{{d}}{match['lhs']}={summation} {x}\,\mathrm{{d}}{alias}"
                             rf"+{summation} {alias}\,\mathrm{{d}}{x}" + punct)
            replacement = "\n".join(proposed)
    return replacement


def plan_ranges(scan: dict, errors: list[dict], *, retry_links=None,
                max_lines: int = MAX_PATCH_LINES,
                max_patches: int | None = MAX_PATCHES) -> dict:
    """按确认错误切出**互不重叠**的补丁范围；返回 ``{candidates, refused}``。

    每个 candidate 都带：真实行号范围、该范围原文、同节只读上下文、
    以及触发它的错误条目下标（报告里要能对上 ``confirmed_errors`` 的行号）。
    """
    units = scan["units"]
    candidates: list[dict] = []
    refused: list[dict] = []
    conversions = {}
    premises = {}
    limits = {}
    claims = {}
    products = {}

    for idx, err in enumerate(errors):
        line = _as_int(err.get("tex_line"))
        end_line = _as_int(err.get("tex_line_end")) or line
        if line is None or not (1 <= line <= len(scan["lines"])):
            refused.append({"error_index": idx, "tex_line": err.get("tex_line"),
                            "reason": "错误行号不是当前讲义里的真实行号"})
            continue
        unit = _unit_of(units, line)
        if unit is None:
            refused.append({"error_index": idx, "tex_line": line,
                            "reason": "该行不属于任何可改单元（正文之外/纯结构行）"})
            continue
        start, end = min(line, unit["start"]), max(end_line, unit["end"])
        kind = "display" if unit["end"] > unit["start"] else "paragraph"
        if kind == "paragraph":
            start, end = _grow_paragraph(scan, start, end, max_lines=max_lines)
        start, end = _expand_premise_or_env(scan, start, end, err, max_lines=max_lines)
        start, end = _paired_formula(scan, start, end, line, max_lines)
        start, end = _clamp_body(scan, start, end)
        start, end = _snap_to_units(scan, start, end)
        start, end = _clamp_body(scan, start, end)
        if (_sum_product(scan["lines"], line-1) and line+5-start+1 <= max_lines
                and _unit_of(units, line+4) == {"start": line+3, "end": line+5}):
            products[idx] = (line-1, line+5)
            end = max(end, line+5)
        if (kind == "display" and end == unit["end"] and end-start+2 <= max_lines
                and _linked_definition(scan,err,line,end)):
            end += 1
        linked = _linked_conversion(scan, unit, err)
        if linked and start <= linked[0] and linked[1] - start + 1 <= max_lines:
            conversions[idx] = linked
            end = max(end, linked[1])
        premise = _linked_premise(scan, unit, err)
        if premise and end - premise[0] + 1 <= max_lines:
            premises[idx] = premise
            start = min(start, premise[0])
        if start == line == end:
            group = _linked_limits(scan, line, err, errors, max_lines)
            if group:
                limits[idx] = group
                end = group["end"]
        claim = _joint_claim(scan, err, max_lines, (retry_links or {}).get(idx, ()))
        if claim and min(start, claim["start"]) >= scan["body_start"]:
            claims[idx] = claim
            start, end = min(start, claim["start"]), max(end, claim["end"])
        if end - start + 1 > max_lines:
            refused.append({"error_index": idx, "tex_line": line,
                            "reason": "所在单元超过 %d 行，局部补丁不安全" % max_lines})
            continue
        heading_inside = [h for h in scan["headings"] if start <= h["line"] <= end]
        if heading_inside:
            # 节标题本身不进补丁范围：那是结构改动，不属于局部纠错
            refused.append({"error_index": idx, "tex_line": line,
                            "reason": "范围包含节标题（第 %d 行），属结构改动，"
                                      "不在局部纠错范围" % heading_inside[0]["line"]})
            continue
        candidates.append({"start": start, "end": end, "kind": kind,
                           "has_display": (kind == "display"),
                           "error_index": idx, "tex_line": line})

    # 重叠范围或同推导链近邻级联错误合并成一个：避免互不知情的独立补丁在复查时互相冲突
    candidates.sort(key=lambda c: (c["start"], c["end"]))
    merged: list[dict] = []
    for cand in candidates:
        if merged and _should_cascade_merge(scan, merged[-1], cand, max_lines=max_lines):
            last = merged[-1]
            new_start, new_end = _snap_to_units(scan, last["start"], max(last["end"], cand["end"]))
            new_start, new_end = _clamp_body(scan, new_start, new_end)
            # 非重叠级联吸附单元后若超出 max_lines，则放弃合并各自独立修补，避免合并后双双被拒
            if (new_end - new_start + 1) <= max_lines or cand["start"] <= last["end"]:
                last["start"] = new_start
                last["end"] = new_end
                last["kind"] = "merged"
                last["has_display"] = bool(last.get("has_display") or cand.get("has_display"))
                prev_idxs = last["error_index"] if isinstance(last["error_index"], list) else [last["error_index"]]
                cur_idxs = cand["error_index"] if isinstance(cand["error_index"], list) else [cand["error_index"]]
                last["error_index"] = sorted(set(prev_idxs) | set(cur_idxs))
                continue
        merged.append(dict(cand, error_index=[cand["error_index"]])
                      if isinstance(cand["error_index"], int) else cand)

    out: list[dict] = []
    for cand in merged:
        idxs = cand["error_index"]
        if isinstance(idxs, int):
            idxs = [idxs]
        span = cand["end"] - cand["start"] + 1
        if span > max_lines:
            for i in idxs:
                refused.append({"error_index": i,
                                "tex_line": errors[i].get("tex_line"),
                                "reason": "与相邻错误合并后范围达 %d 行，超过 %d 行上限"
                                          % (span, max_lines)})
            continue
        text = "\n".join(scan["lines"][cand["start"] - 1:cand["end"]])
        cand = {"start": cand["start"], "end": cand["end"], "kind": cand["kind"],
                "errors": idxs, "quote": text,
                "error_lines": [errors[i].get("tex_line") for i in idxs]}
        linked = sorted({conversions[i] for i in idxs if i in conversions})
        if linked:
            cand["conversions"] = linked
        related = sorted({premises[i] for i in idxs if i in premises})
        if related:
            cand["premises"] = related
        if any(i in limits for i in idxs):
            cand["limit_groups"] = [limits[i] for i in idxs if i in limits]
        if any(i in claims for i in idxs):
            cand["joint_claims"] = [claims[i] for i in idxs if i in claims]
        if any(i in products for i in idxs):
            cand["sum_products"] = sorted({products[i] for i in idxs if i in products})
        out.append(cand)

    deferred: list[dict] = []
    if max_patches is not None and max_patches > 0 and len(out) > max_patches:
        for cand in out[max_patches:]:
            for i in cand["errors"]:
                deferred.append({"error_index": i,
                                 "tex_line": errors[i].get("tex_line"),
                                 "reason": "本轮已达单次上限 %d 处，顺延至下一轮"
                                           % max_patches})
        out = out[:max_patches]

    for cand in out:
        cand.update(_context(scan, cand["start"], cand["end"]))
    return {"candidates": out, "refused": refused, "deferred": deferred}


def _context(scan: dict, start: int, end: int, *,
             n: int = CONTEXT_LINES) -> dict:
    """同节只读上下文：给模型看前提与相邻推导，但**不在可改范围内**。"""
    lines = scan["lines"]
    section = scan["section_at"](start)["line"]
    headings = {h["line"] for h in scan["headings"]}
    lo, hi = max(scan["body_start"], start - n), min(len(lines), end + n)
    while lo < start and (headings and lo in headings):
        lo += 1
    while hi > end and (hi in headings or scan["section_at"](hi)["line"] != section):
        hi -= 1
    before = [{"line": i, "text": lines[i - 1]}
              for i in range(lo, start) if not _blank(lines[i - 1])]
    after = [{"line": i, "text": lines[i - 1]}
             for i in range(end + 1, hi + 1)
             if not _blank(lines[i - 1])
             and scan["section_at"](i)["line"] == section]
    return {"context_before": before, "context_after": after,
            "section": scan["section_at"](start)["title"]}


# ═══════════════════════════════════════════════════════════════════════
# 二、提示词（结构化替换，不是自由改写）
# ═══════════════════════════════════════════════════════════════════════
PATCH_SYSTEM = """你是 TeX 讲义的局部纠错器。评审已经在下面这段原文里确认了错误，\
你只负责**把这一段改对**。

硬性要求：
1. 按如下**零转义定界块**格式输出（不要 Markdown 围栏，不要把 LaTeX 反斜杠双写）：
START_LINE: 82
END_LINE: 84
WHY: 一句话说明修正理由
<<<QUOTE
原文逐字（整段，或对超长单行仅摘出在【待改区域】内唯一出现的完整出错子句）
===
替换后的对应文本
>>>END
2. `START_LINE`/`END_LINE` 必须落在【待改区域】内，并且按完整单元（整个公式环境或整段）对齐；
3. `<<<QUOTE` 与 `===` 之间的文本必须与【待改区域】原文**逐字完全一致**（空格、反斜杠、标点均不可增删）；若是超长单行，可只引出在【待改区域】内**唯一出现**的完整出错子句，代码会自动无损拼接回整行；
4. `===` 与 `>>>END` 之间是替换文本，可多行；**不得**包含导言区、
   `\\documentclass`/`\\usepackage`/`\\begin{document}`/`\\input`/`\\section`，
   也不得把【只读上下文】抄进来；
5. 括号、`\\begin{…}`/`\\end{…}`、`$`/`\\[` 必须自平衡，不能把环境改断；
6. 修改前必须独立验证数学正确性：**严禁为了迁就上下文中的另一处错误而把原本正确的公式、维度或前提改错**（例如不能为迁就错误的 5 位展开而把原本正确的 $4\\times 15$ 改成 $5\\times 15$）；
6. 只修评审指出的问题，不要顺手润色、不要改公式编号与图片引用；
7. 修补 `proof_gap`（证明跳步）或 `missing_condition`（缺条件）时，补入的论证必须**逻辑自洽完整**（例如明确写出区间长度趋于 $0$、分母非零等关键过渡条件），避免补完后又留下新的次级小跳步；
8. 修补 `formula_error`（公式错误）时，若提示中提供了【前文符号与定理账本】或【讲课文本证据（语音讲解/板书）】，请结合其中的记号约定与老师讲解核对下标、系数与符号，确保修正后的等式数学上成立且与全篇记号一致；
9. 若【待改区域】包含多步连续推导或相邻级联错误，请先定位**首个分歧点**，再把修正同步传播到本区域内受影响的下游推导行，确保整块内部首尾自洽。

如果这段其实不需要改（例如评审结论不成立），输出：
START_LINE: 0
END_LINE: 0
WHY: 不改的理由
<<<QUOTE
===
>>>END"""


def _category_repair_guidance(cand: dict, errors: list[dict]) -> list[str]:
    """按候选区命中的错误类别生成专属修补指令（LEMMA Error-Type Grounded Repair）。"""
    cats = {
        str(errors[i].get("category") or "")
        for i in (cand.get("errors") or [])
        if 0 <= i < len(errors)
    }
    tips: list[str] = []
    if "formula_error" in cats:
        tips.append(
            "- [formula_error 专修] 对照【讲课文本证据】与【前文符号账本】核对符号、下标、正负号与系数；"
            "在 why 中用一句话给出修正后的特例代入或量纲验算依据；若含连续推导，同步传播修正到本块下游行。"
        )
    if "missing_condition" in cats:
        tips.append(
            "- [missing_condition 专修] 仅做最小化前提补齐（如分母非零、次数/定义域/收敛/可导条件），"
            "在原结论前紧邻写明适用条件。若原题允许多种情形，须一并给出其余情形的正确结果，"
            "不能仅限制题设来排除反例。不要改动原本正确的结论表述。"
        )
    if "proof_gap" in cats:
        tips.append(
            "- [proof_gap 专修] 补入缺失的关键过渡步骤或过渡等式，使上下两步严格衔接，避免留出新的次级跳步。"
        )
    return tips


def _repair_context(cand):
    instructions = [
        f"【联动换算】L{lo}–L{hi} 是同一量的公式和紧邻换算句，须整段返回。"
        "从修正后的结果复算后句的每个换算值（如有周期也要重算），只改后句中的数值，保留原符号、单位和时间戳。"
        for lo, hi in cand.get("conversions", ())]
    instructions.extend(
        f"【乘积微分】L{lo}–L{hi} 的求和、释义与微分须完整逐行保留。新增因子须同步核对两项，"
        "注明新因子含义，优先直接对原式中已定义的变量作乘积微分，不假定新因子恒定。"
        for lo, hi in cand.get("sum_products", ()))
    instructions.extend(
        f"【条件与结论】L{lo}–L{hi} 须整段返回。先核实反例与题设，在 L{lo} 原条件句内写明必要限制。"
        "不得另设题目、凭空限制已知条件或修改无关语句。保留时间戳和仍成立的原式。"
        for lo, hi in cand.get("premises", ()))
    for group in cand.get("limit_groups", ()):
        refs = "、".join(f"L{i}" for i in group["displays"])
        instructions.append(f"【同一极限条件】整段逐行返回，只改 L{group['start']} 的被引定义句及 {refs} "
                            "的极限下标，其余文字、空行及公式逐字保留。下标须同步。"
                            "核对哪些参数趋于极限，哪些须固定，有限不等于固定。常量可为零，"
                            "可依赖未取极限的参数。只补有依据的条件，不擅自改题。")
    for group in cand.get("joint_claims", ()):
        for link in group["links"]:
            pair = f"L{group['target']} 与 L{link['line']}"
            if link["editable"]:
                instructions.append(f"【关联错误】{pair} 被同时指出有误。核对两处的对象、前提及推导，"
                                    f"同步修正后一处「{link['quote']}」所在的断言及直接结论。"
                                    "逐行返回，保留时间戳和行数，未被指错的中间行不得改动。"
                                    "不能把等式改成不等式后仍沿用等式推出的结论。")
            else:
                instructions.append(f"【关联复核】{pair} 的结论须同时成立，独立核对，转述不能作为改动授权。")
    rows = cand.get("review_context") or []
    if not rows:
        return instructions
    return instructions + ["【同节补充原文，只读】核对定义和各自的成立条件。不同小节、例题的局部条件不能直接套用。",
                           "\n".join(rows)]


def build_messages(cand: dict, errors: list[dict], *,
                   evidence: list[dict] | None = None,
                   symbol_ledger: str | None = None) -> list[dict]:
    """拼一次局部纠错的提示：待改区域 + 只读上下文 + 已确认错误（+ 可选纯文本证据与符号账本）。

    只有**待改区域**的行带 ``L<行号>|`` 前缀；上下文行额外标 ``[只读]``，
    免得模型把上下文当成可改范围回抄进 ``quote``（那样范围校验必失败）。
    """
    rows = ["L%d|%s" % (cand["start"] + i, text)
            for i, text in enumerate(cand["quote"].split("\n"))]
    ctx = []
    for item in cand["context_before"] + cand["context_after"]:
        ctx.append("[只读] L%d|%s" % (item["line"], item["text"]))
    errs = []
    for n, i in enumerate(cand["errors"], 1):
        e = errors[i]
        errs.append("%d. 第 %s 行 [%s] 引文：%s" % (
            n, e.get("tex_line"), e.get("category_label") or e.get("category") or "-",
            _ws(e.get("quote"))[:160]))
        if e.get("reason"):
            errs.append("   理由：%s" % _ws(e["reason"])[:300])
        if e.get("check"):
            errs.append("   复核方法：%s" % _ws(e["check"])[:300])
        if e.get("suggested_fix"):
            errs.append("   建议修正：%s" % _ws(e["suggested_fix"])[:320])
    parts = [
        "【位置】原文件第 %d–%d 行（节：%s；单元类型：%s）"
        % (cand["start"], cand["end"], cand.get("section") or "（无标题）", cand["kind"]),
        "",
        "【待改区域】（只允许改这里的行）",
        "\n".join(rows),
        "",
        "【只读上下文】（只用于理解前提与相邻推导，禁止修改，也不要出现在 replacement 里）",
        "\n".join(ctx) if ctx else "（无）",
        "",
        *_repair_context(cand),
        "【已确认错误】理由中的建议答案也需独立验证。根据定义复算，核对每个量的含义、单位及适用条件。",
        "\n".join(errs) if errs else "（无）",
    ]
    cat_tips = _category_repair_guidance(cand, errors)
    if cat_tips:
        parts.extend([
            "",
            "【按错误类型的专项修补要求】",
            "\n".join(cat_tips),
        ])
    if symbol_ledger and str(symbol_ledger).strip():
        parts.extend([
            "",
            "【前文符号与定理账本】（只读，保持记号与约定一致）",
            str(symbol_ledger).strip(),
        ])
    if evidence:
        ev_lines = []
        for ev in evidence:
            src = ev.get("src") or ev.get("kind") or "-"
            clock = ev.get("clock") or ""
            tag = ("%s %s" % (src, clock)).strip()
            ev_lines.append("- %s：%s" % (tag, _ws(ev.get("text"))[:240]))
        if ev_lines:
            parts.extend([
                "",
                "【讲课文本证据（语音讲解/板书原文，只读，供核对公式符号与下标）】",
                "\n".join(ev_lines),
            ])
    parts.extend([
        "",
        "【输出】按零转义定界块输出：START_LINE / END_LINE / WHY / <<<QUOTE ... === ... >>>END（不要 Markdown 围栏）。",
    ])
    user = "\n".join(parts)
    return [{"role": "system", "content": PATCH_SYSTEM},
            {"role": "user", "content": user}]


# ═══════════════════════════════════════════════════════════════════════
# 三、校验
# ═══════════════════════════════════════════════════════════════════════

def rewrite_ranges(scan: dict, errors: list[dict]) -> dict:
    """在同一节内重写完整例题（含题后解答），没有例题时取当前小节正文。"""
    lines = scan["lines"]
    lo, hi = _clamp_body(scan, 1, len(lines))
    headings = {h["line"] for h in scan["headings"]}
    headings.update(i for i, s in enumerate(lines, 1)
                    if re.match(r"^\s*\\(?:paragraph|subparagraph)\*?\{", s))
    examples = {i for i, s in enumerate(lines, 1)
                if re.match(r"^\s*\\begin\{example\*?\}", s)}
    groups, refused = {}, []
    for idx, err in enumerate(errors):
        line = _as_int(err.get("tex_line"))
        if not line or not lo <= line <= hi or line in headings:
            refused.append({"error_index": idx, "reason": "无法安全定位例题或小节"})
            continue
        start = max([lo] + [h + 1 for h in headings if h < line])
        end = min([hi] + [h - 1 for h in headings if h > line])
        prev = [i for i in examples if start <= i <= line]
        if prev:
            start = max(prev)
        end = min([end] + [i - 1 for i in examples if i > line])
        while start < line and not lines[start-1].strip():
            start += 1
        while end > line and not lines[end-1].strip():
            end -= 1
        quote = "\n".join(lines[start-1:end])
        if (end - start >= 160 or len(quote) > 10000 or _split_multi_unit(scan, start, end)
                or (not prev and not headings) or _balanced(quote)):
            refused.append({"error_index": idx, "reason": "完整重写范围过大或结构不完整"})
            continue
        cand = groups.setdefault((start, end), dict(start=start, end=end, quote=quote,
            kind="example" if prev else "subsection", errors=[], error_lines=[],
            **_context(scan, start, end)))
        cand["errors"].append(idx)
        cand["error_lines"].append(line)
        claim = _joint_claim(scan, err, end-start+1)
        if claim and start <= claim["start"] and claim["end"] <= end:
            cand.setdefault("joint_claims", []).append(claim)
    return {"candidates": list(groups.values()), "refused": refused}


_ANCHORS = re.compile(r"\\(?:tsmarkcopy|tsmark|hypertarget|label|includegraphics\*?(?:\[[^\]]*\])?)\{[^{}]*\}|\\(?:begin|end)\{example\*?\}")


_KEEP_LINE = re.compile(r"@@KEEP L([1-9]\d{0,6})-L([1-9]\d{0,6})@@")
_KEEP_HINT = re.compile(r"@@\s*KEEP|@\s*KEEP\s+L?\d", re.IGNORECASE)


def _allow_keep(cand):
    """仅压缩大段重写的回传，不改变原稿、评审窗口和最终验收对象。"""
    return (os.getenv("L2T_GPU_ECONOMY") == "1" and len(cand["quote"]) >= 500
            and not _KEEP_HINT.search(cand["quote"])
            and cand["quote"].count("\n") == cand["end"] - cand["start"])


def _restore_kept_rows(cand, rows):
    """在任何结构校验和复审前，从同一份锁定原文取连续整行。禁止递归、跨区或重复。"""
    if not any(_KEEP_HINT.search(row) for row in rows):
        return rows
    if not _allow_keep(cand):
        raise PatchError("当前单元不支持 @@KEEP，须逐字写出完整正文")
    original = cand["quote"].split("\n")
    restored = []
    previous = cand["start"] - 1
    for row in rows:
        if not _KEEP_HINT.search(row):
            restored.append(row)
            continue
        match = _KEEP_LINE.fullmatch(row.strip())
        if not match:
            raise PatchError("保留指令必须单独成行，格式为 @@KEEP L起行-L止行@@")
        lo, hi = map(int, match.groups())
        if not previous < lo <= hi <= cand["end"]:
            raise PatchError("保留行必须来自待改区域，按原序且不得重叠")
        restored.extend(original[lo-cand["start"]:hi-cand["start"]+1])
        previous = hi
    return restored


def rewrite_messages(cand, errors, **context):
    user = build_messages(cand, errors, **context)[1]["content"].split("【输出】")[0]
    anchors = _ANCHORS.findall(cand["quote"])
    if anchors:
        user += ("\n【必须逐一保留的 LaTeX 标记，顺序及出现次数不可变化】\n"
                 + "\n".join(f"{i}. {s}" for i, s in enumerate(anchors, 1))
                 + "\n每个时间戳后面仍要用花括号包住对应的新正文。")
    if _allow_keep(cand):
        user += ("\n【原样保留】完整复算全段。核实无需改动的连续整行，优先在正文中用单独一行 "
                 "@@KEEP L起行-L止行@@ 代替抄写（填原行号，两端包含，可同号）。"
                 "只能引用待改区域，按原序、无重叠。需改动的行及受影响的推导写出修正后全文。"
                 "展开后须是完整正文，不得省略未改行。")
    user += "\n验算最终答案，积分题请对结果求导核对。输出示例格式：\n<<<TEX\n完整正文\n>>>END"
    return [{"role": "system", "content":
             "你是数学讲义校订者。前两轮局部纠错均失败，请重新推导并重写完整例题或小节，"
             "同时修正依赖错误的中间步骤和最终答案。保留题意、其他知识点、环境、标签、图片及时间戳。"
             "只输出待改区域的完整 LaTeX，首尾分别独占一行 <<<TEX 和 >>>END，"
             "禁止行号前缀、Markdown、解释、节标题、导言区或抄入只读上下文。"},
            {"role": "user", "content": user}]


def parse_rewrite(cand, raw):
    lines = raw.strip().splitlines()
    if len(lines) < 3 or lines[0] != "<<<TEX" or lines[-1] != ">>>END" or (
            lines.count("<<<TEX") != 1 or lines.count(">>>END") != 1):
        raise PatchError("重写结果缺少唯一的完整 TeX 定界块")
    replacement = "\n".join(_restore_kept_rows(cand, lines[1:-1]))
    def anchors(text):
        # 多个相邻讲解句可以重组成一句，但每个不同的时间定位都必须保留。
        ordered = []
        for token in _ANCHORS.findall(text):
            if token.startswith(r"\tsmark") and ordered and token == ordered[-1]:
                continue
            ordered.append(token)
        return ordered
    if anchors(cand["quote"]) != anchors(replacement):
        before, after = anchors(cand["quote"]), anchors(replacement)
        pos = next((i for i, (a, b) in enumerate(zip(before, after)) if a != b),
                   min(len(before), len(after)))
        raise PatchError("重写改变了时间戳、引用、图片或例题边界。第 %d 个标记应为 %s，实际为 %s" %
                         (pos + 1, (before + ["结束"])[pos], (after + ["缺失"])[pos]))
    if _ws(replacement) == _ws(cand["quote"]) or len(replacement) < len(cand["quote"]) // 3:
        raise PatchError("重写未修改原文或丢失过多正文")
    return dict(start_line=cand["start"], end_line=cand["end"], quote=cand["quote"],
                replacement=replacement, why="完整例题或小节重写")


def _balanced(text: str) -> list[str]:
    """括号 / 环境 / 数学定界符自平衡检查；返回问题列表（空 = 通过）。"""
    why = []
    depth, i, n = 0, 0, len(text)
    while i < n:
        ch = text[i]
        if ch == "\\" and i + 1 < n:
            i += 2
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth < 0:
                why.append("右花括号多于左花括号")
                break
        i += 1
    if depth > 0:
        why.append("花括号没有闭合（多出 %d 个左括号）" % depth)

    stack: list[str] = []
    for kind, name in _ENV.findall(text):
        if kind == "begin":
            stack.append(name)
        elif not stack or stack.pop() != name:
            why.append("环境不成对：\\end{%s}" % name)
            break
    if stack:
        why.append("环境没有闭合：%s" % "、".join(stack))

    if len(re.findall(r"(?<!\\)\$", text)) % 2:
        why.append("行内数学 $ 个数为奇数")
    if len(re.findall(r"(?<!\\)\\\[", text)) != len(re.findall(r"(?<!\\)\\\]", text)):
        why.append(r"\[ 与 \] 不成对")
    return why


def _split_multi_unit(scan: dict, start: int, end: int) -> dict | None:
    """若 [start, end] 把某个多行单元（如行间公式块）切成了两半，返回该单元；否则 None。"""
    for u in scan["units"]:
        if u["start"] <= end and u["end"] >= start:
            if u["start"] < start or u["end"] > end:
                return u
    return None


def _aligned(scan: dict, cand: dict, start: int, end: int) -> bool:
    """模型给的范围必须在允许范围内、包含至少一个单元且不截断任何多行单元。

    允许范围内部自然夹带空行或注释/格式行（``scan["units"]`` 省略了它们），
    不再因此误拒与 ``cand`` 起止行一致的合法补丁。
    """
    if start < cand["start"] or end > cand["end"] or start > end:
        return False
    if not any(u["start"] >= start and u["end"] <= end for u in scan["units"]):
        return False
    return _split_multi_unit(scan, start, end) is None


_BAD_CTRL_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\r]")
_DELIM_HEADER_RE = re.compile(r"^(START_LINE|END_LINE|WHY)\s*:\s*(.*)$")


def _check_control_chars(label: str, text: str, original: str, *, inline_only: bool = False) -> None:
    """拦截非法控制字符（如 JSON 中 LaTeX 反斜杠未双写导致的 \\t/\\f/\\b/\\r/\\n 污染）。"""
    m = _BAD_CTRL_RE.search(text)
    if m:
        ch = m.group(0)
        raise PatchError(
            "%s 含非法控制字符 %r (U+%04X)，疑似 JSON 中 LaTeX 反斜杠未双写；请改用零转义定界块重新输出"
            % (label, ch, ord(ch))
        )
    if "\t" in text and "\t" not in original:
        raise PatchError(
            "%s 含原文不存在的制表符 '\\t' (U+0009)，疑似 JSON 中 \\t 未双写；请改用零转义定界块重新输出"
            % label
        )
    if inline_only and "\n" in text and "\n" not in original:
        raise PatchError(
            "%s 在单行内引入了意外换行 '\\n' (U+000A)，疑似 JSON 中 \\neq 等命令未双写；请改用零转义定界块重新输出"
            % label
        )


def _diagnose_quote_mismatch(quote: str, original: str, start: int, end: int) -> str:
    """生成首处字符差异诊断（仅用于报错提示，绝不参与放行决策）。"""
    limit = min(len(quote), len(original))
    diff_pos = limit
    for idx in range(limit):
        if quote[idx] != original[idx]:
            diff_pos = idx
            break
    orig_ch = repr(original[diff_pos]) + (" (U+%04X)" % ord(original[diff_pos])) if diff_pos < len(original) else "<EOF>"
    quote_ch = repr(quote[diff_pos]) + (" (U+%04X)" % ord(quote[diff_pos])) if diff_pos < len(quote) else "<EOF>"
    hint = ""
    if diff_pos < len(quote) and quote[diff_pos] in ("\t", "\n", "\r", "\x08", "\x0c"):
        hint = "；可能原因: JSON 中 LaTeX 反斜杠未双写"
    return (
        "引文与原文不逐字一致（拒绝按漂移后的位置改稿） | "
        "目标范围: %d-%d | 匹配次数: 0 | 首处差异位置: %d | "
        "原文字符: %s | 引文字符: %s%s；请使用零转义定界块重新输出补丁。"
        % (start, end, diff_pos, orig_ch, quote_ch, hint)
    )


def _effective_replacement(original: str, quote: str, replacement: str,
                           start: int, end: int) -> tuple[str, bool]:
    """严格逐字定位并构造完整替换段；返回 (effective_replacement, is_substring_mode)。"""
    if not quote:
        raise PatchError("quote 不能为空")
    if quote == original:
        return replacement, False
    if len(quote.strip()) < 8:
        raise PatchError("子串引文过短（少于 8 个有效字符），请增加原文上下文")
    pos = original.find(quote)
    if pos == -1:
        raise PatchError(_diagnose_quote_mismatch(quote, original, start, end))
    if original.find(quote, pos + 1) != -1:
        raise PatchError("引文在目标范围内出现多次（含重叠匹配），无法唯一定位，请扩大引文上下文")
    return original[:pos] + replacement + original[pos + len(quote):], True


def check_digit_example(line: str) -> str:
    """仅在十进制对角线给出显式取值限制时，穷举原数字 0..9 核算模数。"""
    if "\n" in line:
        return "\n".join(check_digit_example(row) for row in line.split("\n"))
    if line.count(r"\bmod") != 1 or "十进制" not in line or "对角" not in line and "位小数" not in line:
        return line
    compact = re.sub(r"\s", "", line)
    for m in re.finditer(r"([a-z]_[a-z])\s*=\s*\(([a-z]_[a-z]\^\{\([a-z]\)\})\s*\+\s*(\d)\)"
                         r"\s*\\bmod\s*(\d{1,2})\s*\+\s*1(?=\s*(?:\\\)|\$|[，。]|$))", line):
        out, digit, add, modulus = m.groups()
        if out[-1] != digit[2] or digit[-3] != out[-1]:
            continue
        if (out+r"\in\{1,2,\dots,8\}" not in compact or
                out+r"\neq"+digit not in compact or line.count(m[0]) != 1):
            continue

        def valid(n):
            return n and all(1 <= (d + int(add)) % n + 1 <= 8 and
                             (d + int(add)) % n + 1 != d for d in range(10))

        if not valid(int(modulus)):
            if not valid(8):
                raise PatchError("逐位代入时示例违反数字限制，请去掉该示例或重新构造")
            return line[:m.start(4)] + "8" + line[m.end(4):]
    return line



def _protect_exchange_direction(lines, start, end, replacement):
    """不允许单独倒转有独立推导支持的热量交换方向。允许显式定义新的正向。"""
    if "frac" not in replacement or r"\Delta" not in replacement:
        return
    def compact(s):
        s = re.sub(r"\s|\\(?:left|right|[,;!])|&", "", s)
        s = re.sub(r"\\[dt]frac", r"\\frac", s)
        return re.sub(r"_\{([A-Za-z0-9])\}", r"_\1", s)
    before = compact("".join(lines[start-1:end]))
    after = compact(replacement)
    term = re.compile(r"=\(\\frac\{1\}\{T_([A-Za-z0-9])\}-\\frac\{1\}\{T_([A-Za-z0-9])\}\)\\Delta([EUQ])(?![A-Za-z_])")
    for recv, send, var in term.findall(before):
        if recv == send:
            continue
        amount = r"\Delta" + var
        gain = rf"\frac{{1}}{{T_{recv}}}"
        loss = rf"\frac{{1}}{{T_{send}}}"
        if f"=({loss}-{gain}){amount}" not in after:
            continue
        scope = compact("".join(lines[max(0,start-20):start-1]))
        if r"\DeltaS" not in scope+before or re.search(r"反例|错误|误写|反设|反证|假设下式", scope):
            continue
        # Explicit convention change in this derivation takes precedence.
        if any(s in scope+after for s in (f"{amount}=dE_{send}", f"{amount}=dU_{send}",
                                         f"{recv}转移到系统{send}", f"{recv}流向{send}")):
            continue
        prior = compact("".join(lines[max(0,start-280):start-1]))
        proof = f"=({gain}-{loss}){amount}"
        pos = prior.rfind(proof)
        if pos < 0:
            continue
        derivation = prior[max(0,pos-480):pos]
        if (r"\DeltaS" in derivation and f"-{loss}{amount}" in derivation
                and f"({gain}{amount}" in derivation and not re.search(r"反例|错误|误写|反证",derivation)):
            raise PatchError("换热项与前文分系统熵变求和的推导相反，请先核实并明确交换量正方向")


def _check_linked_scope(scan, cand, start, end, replacement):
    """紧邻条件或换算与公式整体复查，禁止截断、删改锚点或改坏换算。"""
    _protect_exchange_direction(scan["lines"], start, end, replacement)
    linked = [(lo, hi) for lo, hi in cand.get("conversions", ()) if start <= hi and end >= lo]
    premises = [(lo, hi) for lo, hi in cand.get("premises", ()) if start <= hi and end >= lo]
    groups = [g for g in cand.get("limit_groups", ()) if start <= g["end"] and end >= g["start"]]
    claims = [g for g in cand.get("joint_claims", ()) if start <= g["end"] and end >= g["start"]
              and any(link["editable"] for link in g["links"])]
    if not linked and not premises and not groups and not claims:
        return
    original = "\n".join(scan["lines"][start-1:end])
    structure = re.compile(r"\\(?:begin|end)\{[^{}]*\}|\\[\[\]]")
    if (_ANCHORS.findall(original) != _ANCHORS.findall(replacement)
            or structure.findall(original) != structure.findall(replacement)):
        raise PatchError("联动修改须按原序保留时间戳、插图和公式环境边界")
    for g in claims:
        if start > g["start"] or end < g["end"] or len(replacement.splitlines()) != end-start+1:
            raise PatchError("请保持行数，完整返回被同时指错的原句和关联判断")
        updated = replacement.splitlines()
        editable = set(range(g["unit"][0],g["unit"][1]+1))
        for link in g["links"]:
            if not link["editable"]:
                continue
            n = link["line"]
            editable.add(n)
            row = updated[n-start]
            if (not _ANCHORS.sub("",row).strip().strip("{}") or policy.compact(link["quote"]) in policy.compact(row)
                    or _ANCHORS.findall(row) != _ANCHORS.findall(scan["lines"][n-1])):
                raise PatchError(f"L{n} 关联错误必须同步修正且保留原定位，不可删行或只修改前文")
        for n in range(g["start"],g["end"]+1):
            if n not in editable and n not in cand["error_lines"] and updated[n-start] != scan["lines"][n-1]:
                raise PatchError(f"L{n} 仅供复核，请保留两处关联判断之间的原文")
    for g in groups:
        before = original.splitlines()
        after = replacement.splitlines()
        if start != g["start"] or end != g["end"] or len(after) != len(before):
            raise PatchError("请逐行返回定义及所有关联公式，勿合并、删减或增加行")
        head, _, tail = before[0].partition(g["quote"])
        if (before[0] == after[0] or not after[0].startswith(head) or not after[0].endswith(tail)
                or len(after[0]) <= len(head)+len(tail)):
            raise PatchError("首行只可补齐被引定义句内的必要条件")
        shared = None
        for i in range(1, len(before)):
            if start+i not in g["displays"]:
                if before[i] != after[i]:
                    raise PatchError(f"L{start+i} 未被指控，请逐字保留")
                continue
            old, new = _limit_parts(before[i]), _limit_parts(after[i])
            if (not old or not new or old[::2] != new[::2] or old[1] == new[1]
                    or shared is not None and new[1] != shared):
                raise PatchError("只允许同步补齐极限下标，保留其余原式及结论")
            shared = new[1]
    for lo, hi in premises:
        if start > lo or end < hi:
            raise PatchError(f"必须完整返回 L{lo}–L{hi} 的条件句和显示式")
        # 同一物理行可能含多段时间戳。前面的定义、计算等均未获修改授权。
        prefix = scan["lines"][lo-1].rpartition(r"\tsmarkcopy{")[0]
        if prefix and prefix + r"\tsmarkcopy{" not in replacement:
            raise PatchError(f"请保留 L{lo} 同行中条件句之前的原文")
    if not linked:
        return
    def template(line):
        # 允许把「两秒」改成小数。时间戳由上面的逐字锚点检查保护。
        return re.sub(r"\d+(?:\.\d+)?|(?<=每)[一二两三四五六七八九十](?=秒)", "#", line.strip())
    updated = policy.conversion_checks(replacement)
    sentences = [template(line) for line in replacement.splitlines()]
    for lo, hi in linked:
        if start > lo or end < hi:
            raise PatchError(f"必须完整返回 L{lo}–L{hi} 的公式和紧邻换算句")
        expected = policy.conversion_checks("\n".join(scan["lines"][lo-1:hi]))
        if template(scan["lines"][hi-1]) not in sentences or not expected:
            raise PatchError(f"L{hi} 只允许同步更正换算数值，请保留原句及所有单位")
        for key in expected:
            check = updated.get(key)
            if not check:
                raise PatchError(f"L{lo}–L{hi} 请保留原符号、单位及紧邻的完整换算关系")
            if not check[0]:
                raise PatchError(check[1] + "。请同步复算并修正换算结果")


def validate(scan: dict, cand: dict, patch: dict) -> dict:
    """校验一条模型补丁；不合法抛 :class:`PatchError`（调用方保留原稿）。"""
    if not isinstance(patch, dict):
        raise PatchError("模型返回的不是结构化补丁对象")
    start = _as_int(patch.get("start_line"))
    end = _as_int(patch.get("end_line"))
    if start == 0 and end == 0:
        raise PatchError("模型判定该范围不需要改：%s"
                         % (_ws(patch.get("why"))[:200] or "（没给理由）"))
    if start is None or end is None:
        raise PatchError("start_line/end_line 缺失或不是整数")
    if start < cand["start"] or end > cand["end"] or start > end:
        raise PatchError("范围 %s–%s 不在允许的 %s–%s 内"
                         % (start, end, cand["start"], cand["end"]))
    cut = _split_multi_unit(scan, start, end)
    if cut is not None:
        raise PatchError("范围 %s–%s 截断了多行单元 L%d–L%d，没有按完整单元对齐"
                         % (start, end, cut["start"], cut["end"]))
    if not any(u["start"] >= start and u["end"] <= end for u in scan["units"]):
        raise PatchError("范围 %s–%s 不包含可改正文单元" % (start, end))
    original = "\n".join(scan["lines"][start - 1:end])
    quote = patch.get("quote")
    replacement = patch.get("replacement")
    if not isinstance(quote, str):
        raise PatchError("quote 必须是字符串")
    if not isinstance(replacement, str) or not replacement.strip():
        raise PatchError("replacement 为空")
    single_line_orig = "\n" not in original
    _check_control_chars("quote", quote, original, inline_only=single_line_orig)
    _check_control_chars("replacement", replacement, original, inline_only=False)
    effective, is_sub = _effective_replacement(original, quote, replacement, start, end)
    if is_sub and single_line_orig:
        _check_control_chars("replacement", replacement, original, inline_only=True)
    replacement = _sync_sum_product(scan, start, end, check_digit_example(effective))
    _check_linked_scope(scan, cand, start, end, replacement)
    if replacement.rstrip("\n") == original:
        raise PatchError("替换内容与原文完全相同，未做实质修改")
    for rep_line in replacement.split("\n"):
        if _LINENO_PREFIX.match(rep_line):
            raise PatchError("replacement 里带了提示词行号前缀（模型在回抄输入）")
    low = replacement
    for token in _FORBIDDEN:
        # 完整命令名边界匹配，避免把合法插图 \includegraphics 误杀成越权 \include
        if re.search(re.escape(token) + r"(?![A-Za-z])", low):
            raise PatchError("replacement 含越权改动标记 %s" % token)
    if len(replacement) > MAX_GROWTH * len(original) + 400:
        raise PatchError("replacement 长度异常（%d 字符，原文 %d）"
                         % (len(replacement), len(original)))
    bal_rep = _balanced(replacement)
    bal_orig = _balanced(original)
    if bal_rep or bal_orig:
        # 若切窗贴在外层环境边界（如 enumerate / center），无论局部是否自配平，
        # 都必须校验拼接后的整篇文档配平，防止局部自补 \end{...} 导致整篇出现重复闭合。
        patched_lines = (
            list(scan["lines"][:start - 1])
            + replacement.rstrip("\n").split("\n")
            + list(scan["lines"][end:])
        )
        full_after = _balanced("\n".join(patched_lines))
        full_before = _balanced("\n".join(scan["lines"]))
        new_full_errs = [w for w in full_after if w not in set(full_before)]
        if new_full_errs:
            raise PatchError("replacement 结构不完整（整篇配平失败）：%s" % new_full_errs[0])
        if bal_rep and not (bal_orig and set(bal_rep) <= set(bal_orig)):
            raise PatchError("replacement 结构不完整：%s" % bal_rep[0])
    # 替换文本不能把只读上下文**搬进来**（否则等于悄悄扩大改动范围）。
    # 只查「范围原文里没有、且具有语义内容」的上下文行，跳过短通用行与纯结构定界行。
    own = {_ws(x) for x in original.split("\n")}
    ctx = {_ws(x["text"]) for x in cand["context_before"] + cand["context_after"]}
    ctx = {x for x in (ctx - own) if x and not _is_trivial_ctx_line(x)}
    for line in replacement.split("\n"):
        if _ws(line) in ctx:
            raise PatchError("replacement 抄进了只读上下文：%s" % _ws(line)[:80])
    return {"start": start, "end": end, "quote": original,
            "replacement": replacement.rstrip("\n"),
            "why": _ws(patch.get("why"))[:400],
            "errors": cand["errors"], "kind": cand["kind"]}


def _parse_delimited_patch(text: str) -> dict:
    """严格解析零转义定界块协议；任一结构异常直接抛 PatchError（不回退 JSON）。"""
    raw = text.replace("\r\n", "\n")
    lines = raw.split("\n")
    # 仅对定界符行容忍首尾空白；正文内容 lines[qi+1:si] / lines[si+1:ei] 严格原样保留
    q_idxs = [i for i, ln in enumerate(lines) if ln.strip() == "<<<QUOTE"]
    sep_idxs = [i for i, ln in enumerate(lines) if ln.strip() == "==="]
    end_idxs = [i for i, ln in enumerate(lines) if ln.strip() == ">>>END"]
    if len(q_idxs) != 1 or len(sep_idxs) != 1 or len(end_idxs) != 1:
        raise PatchError(
            "定界块格式非法（要求 <<<QUOTE / === / >>>END 各独占一行且仅出现一次；"
            "实际出现 %d / %d / %d 次）" % (len(q_idxs), len(sep_idxs), len(end_idxs))
        )
    qi, si, ei = q_idxs[0], sep_idxs[0], end_idxs[0]
    if not (qi < si < ei):
        raise PatchError("定界块顺序非法（必须满足 <<<QUOTE 在 === 之前、=== 在 >>>END 之前）")
    tail = [ln for ln in lines[ei + 1:] if ln.strip() and not ln.strip().startswith("```")]
    if tail:
        raise PatchError("定界块 >>>END 之后存在多余内容（拒绝包含多个未授权补丁）")
    headers: dict[str, str] = {}
    for ln in lines[:qi]:
        s = ln.strip()
        if not s or s.startswith("```"):
            continue
        m = _DELIM_HEADER_RE.match(s)
        if not m:
            raise PatchError("定界块头部出现无法识别的行：%s" % s[:80])
        key, val = m.group(1), m.group(2).strip()
        if key in headers:
            raise PatchError("定界块头部重复字段：%s" % key)
        headers[key] = val
    if "START_LINE" not in headers or "END_LINE" not in headers:
        raise PatchError("定界块缺少 START_LINE 或 END_LINE 头字段")
    if not (re.fullmatch(r"\d+", headers["START_LINE"])
            and re.fullmatch(r"\d+", headers["END_LINE"])):
        raise PatchError("定界块 START_LINE/END_LINE 必须为非负整数")
    return {
        "start_line": int(headers["START_LINE"]),
        "end_line": int(headers["END_LINE"]),
        "why": headers.get("WHY", ""),
        # 严格保留首尾空白与内部换行，不做 .strip()
        "quote": "\n".join(lines[qi + 1:si]),
        "replacement": "\n".join(lines[si + 1:ei]),
    }


def parse(text: str) -> dict:
    """从模型响应里取结构化补丁；优先零转义定界块（失败即拒绝），旧 JSON 协议向下兼容。"""
    if not isinstance(text, str):
        raise PatchError("模型响应不是字符串")
    if ("<<<QUOTE" in text or ">>>END" in text
            or re.search(r"(?m)^\s*START_LINE\s*:", text)):
        return _parse_delimited_patch(text)
    try:
        return PGL.parse_model_json(text)
    except PGL.ModelFormatError as exc:
        raise PatchError("模型响应不是可解析的 JSON：%s" % str(exc)[:200]) from exc


# ═══════════════════════════════════════════════════════════════════════
# 四、应用与自检（**字节级**：范围之外一个字节都不许变）
# ═══════════════════════════════════════════════════════════════════════
def read_strict(path) -> tuple[str, bytes]:
    """严格读原文：UTF-8 严格解码 + 只接受 ``\\n`` 换行。

    不用 ``errors="replace"``：那会把非法字节/CRLF 悄悄换成别的字符，
    于是「补丁只改这几行」就不再成立（范围外的字节被隐式改写了）。
    格式异常直接拒绝（原文保持不动），而不是猜着改。
    """
    raw = Path(path).read_bytes()
    if b"\x00" in raw:
        raise PatchError("原文含 NUL 字节，不是可安全打补丁的文本")
    if b"\r" in raw:
        raise PatchError("原文使用 CRLF/CR 换行：不做隐式换行转换，拒绝打补丁")
    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise PatchError("原文不是合法 UTF-8（%s），拒绝打补丁" % exc) from exc
    if text.encode("utf-8") != raw:
        raise PatchError("原文解码后无法字节还原，拒绝打补丁")
    return text, raw


def apply_patches(raw: bytes, text: str, patches: list[dict]) -> bytes:
    """按补丁拼**新字节**：未涉及的行直接复用原始字节，只编码替换段。

    这样「范围之外字节不变」是构造出来的，不是事后比对出来的。
    """
    ordered = sorted(patches, key=lambda p: p["start"])
    for a, b in zip(ordered, ordered[1:]):
        if a["end"] >= b["start"]:
            raise PatchError("补丁范围重叠：%s–%s 与 %s–%s"
                             % (a["start"], a["end"], b["start"], b["end"]))
    raw_lines = raw.split(b"\n")
    if len(raw_lines) != len(text.split("\n")):
        raise PatchError("行数与原文不一致（换行格式异常），拒绝打补丁")
    out: list[bytes] = []
    cursor = 0                                   # 0-based，指向下一段未处理的原始行
    for p in ordered:
        start, end = p["start"] - 1, p["end"]      # [start, end) 0-based
        out.extend(raw_lines[cursor:start])
        out.extend(p["replacement"].encode("utf-8").split(b"\n"))
        cursor = end
    out.extend(raw_lines[cursor:])
    return b"\n".join(out)


def outside_unchanged(raw: bytes, new_raw: bytes, patches: list[dict]) -> list[str]:
    """字节级校验：范围之外的原始字节必须原样出现（顺序与内容都不变）。"""
    raw_lines = raw.split(b"\n")
    new_lines = new_raw.split(b"\n")
    why, si, di = [], 0, 0
    for p in sorted(patches, key=lambda x: x["start"]):
        head = p["start"] - 1 - si
        if raw_lines[si:si + head] != new_lines[di:di + head]:
            why.append("范围 %s–%s 之前的字节被改动" % (p["start"], p["end"]))
            return why
        si += head + (p["end"] - p["start"] + 1)
        di += head + len(p["replacement"].encode("utf-8").split(b"\n"))
    if raw_lines[si:] != new_lines[di:]:
        why.append("最后一个补丁之后的字节被改动")
    return why


def shifted_ranges(patches: list[dict]) -> list[dict]:
    """把**原文件**行号范围换算成应用后的新行号范围（报告与复查都用它）。"""
    out, delta = [], 0
    for p in sorted(patches, key=lambda x: x["start"]):
        new_len = len(p["replacement"].split("\n"))
        out.append({"start": p["start"] + delta,
                    "end": p["start"] + delta + new_len - 1,
                    "old_start": p["start"], "old_end": p["end"],
                    "errors": p["errors"]})
        delta += new_len - (p["end"] - p["start"] + 1)
    return out


def re_review_regions(scan: dict, ranges: list[dict], *,
                      context: int = CONTEXT_LINES, linked_lines=()) -> list[dict]:
    """复查范围：改动行 **± context 行同节上下文**（含未改动的邻近文字）。

    边界规则与 :func:`_context` 一致：不越过导言区、不越出正文、不跨节，
    也不把节标题本身包进来（那是结构行，不是要复查的推导）。

    只覆盖这些行 —— 报告里会写明「这不是全文复查」。
    """
    lines = scan["lines"]
    last = len(lines)
    headings = {h["line"] for h in scan["headings"]}
    out = []
    for r in ranges:
        start, end = int(r["start"]), int(r["end"])
        section = scan["section_at"](start)["line"]
        radius = max(context, 20) if any(start <= n <= end for n in linked_lines) else context
        lo = max(scan["body_start"], start - radius)
        hi = min(last, end + radius)
        lo = max(lo, section)                 # 不跨节：本节标题之前的内容不归这段
        while lo < start and lo in headings:
            lo += 1
        while hi > end and (hi in headings
                            or scan["section_at"](hi)["line"] != section):
            hi -= 1
        lo = max(scan["body_start"], min(lo, start))
        hi = min(last, max(hi, end))
        out.append({"start": lo, "end": hi, "changed": r,
                    "changed_start": start, "changed_end": end})
    # 相邻区域重叠就合并，免得同一段文字被评两次、共识票数被灌水
    out.sort(key=lambda x: x["start"])
    merged: list[dict] = []
    for r in out:
        if merged and r["start"] <= merged[-1]["end"] + 1:
            last_r = merged[-1]
            last_r["end"] = max(last_r["end"], r["end"])
            last_r["changed"] = ([last_r["changed"], r["changed"]]
                                 if isinstance(last_r["changed"], list)
                                 else [last_r["changed"], r["changed"]])
            continue
        merged.append(dict(r))
    return merged


def describe() -> dict:
    return {"module": "local_patch", "max_patch_lines": MAX_PATCH_LINES,
            "context_lines": CONTEXT_LINES, "max_patches": MAX_PATCHES,
            "re_review_scope": "changed_regions",
            "tiers": ["tier1_local_quote", "tier2_math_env", "tier3_atomic_joint"],
            "immutable": ["preamble", "outside_patch_ranges", "readonly_context"]}


# ═══════════════════════════════════════════════════════════════════════
# 分级修补协议（Tier 2：完整数学环境 target_id；Tier 3：多目标原子联合事务）
# ═══════════════════════════════════════════════════════════════════════
_MATH_ENV_HINT_RE = re.compile(
    r"\\begin\{(?:center|align\*?|aligned|equation\*?|gather\*?|array|pmatrix|bmatrix|vmatrix|cases|split)\}"
    r"|\\\[|\$\$"
)
_TARGET_HEADER_RE = re.compile(r"^(TARGET_ID|WHY)\s*:\s*(.*)$")


def extract_patch_targets(scan: dict, cand: dict, errors: list[dict]) -> tuple[str, list[dict]]:
    """从候选区精确提取每个出错点对应的完整单元，分配唯一 target_id 并计算原文 SHA-256。

    返回 ``(tier, targets)``：
    * ``tier1_local_quote``：单个非多行数学环境单元（沿用现有 <<<QUOTE 精确局部补丁）；
    * ``tier2_math_env``：单个跨行数学环境/矩阵/align 完整单元（程序定位 + target_id 替换）；
    * ``tier3_atomic_joint``：多个离散精确定位目标组成的原子联合补丁（全过才提交，任一失败整组回滚）。
    """
    import hashlib

    units = scan.get("units") or []
    cand_err_idxs = list(cand.get("errors") or [])
    if len(cand_err_idxs)==1 and 0 <= cand_err_idxs[0] < len(errors):
        issue = errors[cand_err_idxs[0]]
        line = _as_int(issue.get("tex_line"))
        unit = _unit_of(units,line) if line else None
        if (unit and unit["start"]==cand["start"] and unit["end"]+1==cand["end"]
                and _linked_definition(scan,issue,line,unit["end"])):
            src = "\n".join(scan["lines"][cand["start"]-1:cand["end"]])
            return "tier1_locked", [dict(target_id="T1", start=cand["start"], end=cand["end"],
                    original=src, sha256=hashlib.sha256(src.encode("utf8")).hexdigest(),
                    is_math_env=False, errors=cand_err_idxs, linked_definition=True)]
    if cand.get("derivation_chain"):
        # 重试时已按同一条依赖链和双路否决范围校验过，不能再缩回被指控的孤立公式。
        src = "\n".join(scan["lines"][cand["start"]-1:cand["end"]])
        return "tier1_locked", [dict(target_id="T1", start=cand["start"], end=cand["end"],
                 original=src, sha256=hashlib.sha256(src.encode("utf8")).hexdigest(),
                 is_math_env=False, errors=cand_err_idxs)]
    # plan_ranges 已锁定重复公式所在的命题与证明。再次按报错行缩窄会遗漏另一处。
    for ei in cand_err_idxs:
        if not 0 <= ei < len(errors):
            continue
        ln = _as_int(errors[ei].get("tex_line"))
        if not ln or not cand["start"] <= ln <= cand["end"]:
            continue
        lo, hi = _paired_formula(scan, ln, ln, ln, MAX_PATCH_LINES)
        if cand["start"] <= lo < hi <= cand["end"]:
            src = "\n".join(scan["lines"][cand["start"]-1:cand["end"]])
            return "tier1_locked", [dict(target_id="T1", start=cand["start"], end=cand["end"],
                    original=src, sha256=hashlib.sha256(src.encode("utf8")).hexdigest(),
                    is_math_env=False, errors=cand_err_idxs)]
    matched_spans: dict[tuple[int, int], list[int]] = {}
    for ei in cand_err_idxs:
        if not (0 <= ei < len(errors)):
            continue
        e = errors[ei]
        ln = _as_int(e.get("tex_line"))
        if ln is None:
            continue
        ln_end = _as_int(e.get("tex_line_end")) or ln
        # 找覆盖 [ln, ln_end] 的所有完整单元（多行公式块已被 scan["units"] 聚为整块）
        hits = [u for u in units if u["start"] <= ln_end and u["end"] >= ln]
        if not hits:
            u_span = (max(cand["start"], ln), min(cand["end"], ln_end))
            matched_spans.setdefault(u_span, []).append(ei)
        else:
            for u in hits:
                u_span = (int(u["start"]), int(u["end"]))
                matched_spans.setdefault(u_span, []).append(ei)

    # 分级路径按报错行重新缩窗。把紧邻条件、换算句和显示式合为一个带哈希的目标，
    # 两行独立报错时也只替换一次，验收和局部复查均按同一完整范围执行。
    limits = [(g["start"], g["end"]) for g in cand.get("limit_groups", ())]
    claims = [(g["start"], g["end"]) for g in cand.get("joint_claims", ())
              if any(link["editable"] for link in g["links"])]
    products = cand.get("sum_products", ())
    for lo, hi in (*cand.get("conversions", ()), *cand.get("premises", ()), *limits, *claims, *products):
        hits = [span for span in matched_spans if lo <= span[1] and span[0] <= hi]
        if hits:
            key = min(lo, min(s for s, _ in hits)), max(hi, max(e for _, e in hits))
            matched_spans[key] = [ei for span in hits for ei in matched_spans.pop(span)]

    # 若未命中任何离散单元，退回整块 cand 作为单一目标
    if not matched_spans:
        matched_spans[(int(cand["start"]), int(cand["end"]))] = cand_err_idxs

    targets: list[dict] = []
    for idx, ((s, e), e_idxs) in enumerate(sorted(matched_spans.items()), 1):
        orig = "\n".join(scan["lines"][s - 1:e])
        is_math_env = (e > s and bool(_MATH_ENV_HINT_RE.search(orig))) or (
            bool(_MATH_ENV_HINT_RE.search(orig)) and ("\\begin{array}" in orig or "\\begin{align" in orig or "\\begin{center}" in orig)
        )
        targets.append({
            "target_id": "T%d" % idx,
            "start": s,
            "end": e,
            "original": orig,
            "sha256": hashlib.sha256(orig.encode("utf-8")).hexdigest(),
            "is_math_env": is_math_env,
            "errors": sorted(set(e_idxs)),
        })

    if len(targets) >= 2:
        return "tier3_atomic_joint", targets
    if cand.get("conversions") or cand.get("premises") or limits or claims or products:
        return "tier1_locked", targets
    if len(targets) == 1 and targets[0]["is_math_env"]:
        return "tier2_math_env", targets
    return "tier1_local_quote", targets


TIERED_SYSTEM = """你是讲义的精确局部纠错助手（分级定位模式）。程序已经精确锁定待修补目标并分配唯一 TARGET_ID，你只负责输出每个需要修改目标的**修正后完整内容**，无需抄写原文引文或行号。

硬性要求：
1. 只修改存在共识数学错误的语句或公式，保留该目标内其他所有正确公式、文字与 \\tsmarkcopy{...}{...} 时间戳标记。
2. 若目标是多行数学环境（\\begin{center}/\\adjustbox/\\begin{array}/\\begin{align}/\\begin{pmatrix} 等），必须保留完整的外层定界符与配平括号，不可截断。
3. 严禁把「只读上下文」里的行搬进输出，严禁加入 \\documentclass/\\section 等越权命令。
4. 若某目标与其他目标存在数学联动（如前提条件、矩阵定义与后续推导），必须保证联动一致。
5. 严格使用如下零转义定界块格式输出（只输出定界块文本，不要在 >>>END 外添加多余解释；LaTeX 反斜杠单写如 \\alpha、\\frac）：

TARGET_ID: T1
WHY: 一句话说明修正要点
<<<REPLACE
（这里放入修正后的完整 T1 内容）
>>>END

（若为多目标联合修改，依次输出每个修改目标的 TARGET_ID / WHY / <<<REPLACE ... >>>END 块。）"""


def build_tiered_messages(cand: dict, targets: list[dict], errors: list[dict], *,
                          evidence: list[dict] | None = None,
                          symbol_ledger: str = "",
                          tier: str = "tier2_math_env") -> list[dict]:
    """为 Tier 2（完整数学环境）与 Tier 3（多目标原子联合补丁）构造提示词。"""
    parts: list[str] = []
    mode_label = "Tier 2（完整数学环境目标替换）" if tier == "tier2_math_env" else "Tier 3（多目标原子联合修补）"
    if tier == "tier1_locked":
        mode_label = "单段定位，按原顺序逐个保留所有时间戳、插图和引用，只修正错误语句"
    if any(t.get("linked_definition") for t in targets):
        mode_label = ("公式及紧随其后的符号定义是同一目标，须一起返回。"
                      "逐项检查量纲。等号左边如有改名，释义必须同步说明新符号的物理含义，"
                      "不要留下孤立的旧符号释义。保留原时间戳。")
    if cand.get("derivation_chain"):
        mode_label = ("同一推导的关联复算。原顺序保留全部时间戳和环境，核验上游等式、"
                      "换元依据和下游结论，整段返回，只修改确有推导依赖的错处。")
    parts.append("【修补模式】%s" % mode_label)
    if symbol_ledger:
        parts.append("【前文符号与定理账本（只读，用于保持记号一致）】\n%s" % symbol_ledger)
    if cand.get("context_before"):
        parts.append("【前文只读上下文（严禁抄入输出）】\n" + "\n".join(
            "L%d: %s" % (x["line"], x["text"]) for x in cand["context_before"]))
    # 分级目标常比规划范围小。前后文以规划边界截取，二者之间的条件与推导不得丢失。
    interior = [f"L{n}: {s}" for n,s in enumerate((cand.get("quote") or "").split("\n"),cand.get("start",1))
                if s.strip() and not any(t["start"] <= n <= t["end"] for t in targets)]
    if interior:
        parts.append("【目标之间及紧邻的只读原文，不得改动或抄入目标】\n" + "\n".join(interior))
    parts.append("【待修补目标列表（由程序精确锁定并做哈希校验）】")
    for t in targets:
        parts.append(
            "=== TARGET_ID: %s (L%d–L%d, sha256=%s) ===\n%s"
            % (t["target_id"], t["start"], t["end"], t["sha256"][:12], t["original"])
        )
    if cand.get("context_after"):
        parts.append("【后文只读上下文（严禁抄入输出）】\n" + "\n".join(
            "L%d: %s" % (x["line"], x["text"]) for x in cand["context_after"]))
    parts.extend(_repair_context(cand))
    parts.append("【本组共识错误与参考建议】理由中的建议答案也需独立验证。"
                 "根据定义复算，并核对各项含义、单位和适用条件。量纲相同不能推出相等。")
    for ei in cand.get("errors") or []:
        if not (0 <= ei < len(errors)):
            continue
        e = errors[ei]
        tid = next((t["target_id"] for t in targets if ei in t["errors"]), "T1")
        line_str = "- [%s] L%s (%s): %s" % (tid, e.get("tex_line"), e.get("category"), e.get("reason") or "")
        if e.get("quote"):
            line_str += "\n  原稿引文：" + _ws(e["quote"])[:180]
        if e.get("check"):
            line_str += "\n  待独立复算：" + _ws(e["check"])[:300]
        sfix = e.get("focus_suggested_fix") or e.get("suggested_fix") or e.get("first_review_suggested_fix") or ""
        if sfix:
            line_str += "\n  参考修改方向：%s" % str(sfix)[:400]
        parts.append(line_str)
    if evidence:
        parts.append("【原始板书/语音纯文本证据（只读，供核实记号）】\n" + "\n".join(
            "- [%s %s] %s" % (ev.get("kind"), ev.get("clock") or "", ev.get("text") or "")
            for ev in evidence[:6]))
    parts.append(
        "请按协议输出修正后的完整目标内容（仅输出需要修改的 TARGET_ID 块，每个块以 TARGET_ID / WHY / <<<REPLACE ... >>>END 严格闭合）。"
    )
    return [
        {"role": "system", "content": TIERED_SYSTEM},
        {"role": "user", "content": "\n\n".join(parts)},
    ]


def parse_targeted_patches(text: str, targets: list[dict]) -> list[dict]:
    """严格解析一个或多个 TARGET_ID / WHY / <<<REPLACE ... >>>END 定界块。"""
    if not isinstance(text, str) or not text.strip():
        raise PatchError("分级补丁模型返回为空")
    raw = text.replace("\r\n", "\n").strip()
    # 容忍最外层单个 ``` 围栏
    if raw.startswith("```"):
        raw_lines = raw.split("\n")
        if len(raw_lines) >= 2 and raw_lines[-1].strip().startswith("```"):
            raw = "\n".join(raw_lines[1:-1])
    lines = raw.split("\n")
    valid_ids = {t["target_id"] for t in targets}
    blocks: list[dict] = []
    seen_ids: set[str] = set()
    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i].strip()
        if not ln or ln.startswith("```"):
            i += 1
            continue
        headers: dict[str, str] = {}
        while i < n and lines[i].strip() != "<<<REPLACE":
            s = lines[i].strip()
            if s and not s.startswith("```"):
                m = _TARGET_HEADER_RE.match(s)
                if m:
                    headers[m.group(1)] = m.group(2).strip()
                elif not blocks:
                    raise PatchError("分级补丁头部含非法行：%s" % s[:120])
            i += 1
        if i >= n or lines[i].strip() != "<<<REPLACE":
            if blocks and not headers:
                break
            raise PatchError("分级补丁缺少 <<<REPLACE 定界行")
        tid = (headers.get("TARGET_ID") or "").strip()
        if tid not in valid_ids:
            raise PatchError("分级补丁 TARGET_ID=%r 不在允许列表 %s 内" % (tid, sorted(valid_ids)))
        if tid in seen_ids:
            raise PatchError("分级补丁重复输出了同一个 TARGET_ID=%s" % tid)
        seen_ids.add(tid)
        i += 1
        rep_start = i
        while i < n and lines[i].strip() != ">>>END":
            i += 1
        if i >= n or lines[i].strip() != ">>>END":
            raise PatchError("分级补丁 %s 缺少 >>>END 闭合行" % tid)
        replacement = "\n".join(lines[rep_start:i])
        if not replacement.strip():
            raise PatchError("分级补丁 %s 的替换内容为空" % tid)
        blocks.append({
            "target_id": tid,
            "why": headers.get("WHY") or "",
            "replacement": replacement,
        })
        i += 1
    if not blocks:
        raise PatchError("未能解析出任何有效的 TARGET_ID 修补块")
    return blocks


def validate_targeted_patches(scan: dict, cand: dict, targets: list[dict],
                              parsed_list: list[dict], *,
                              tier: str = "tier2_math_env",
                              unreviewed_ranges: list[tuple[int, int]] | None = None,
                              tx_group: str = "") -> list[dict]:
    """对 Tier 2 / Tier 3 补丁执行原子级校验（哈希防漂移 + 未审区保护 + 数学环境配平 + 禁止越权/抄上下文）。"""
    import hashlib

    by_id = {t["target_id"]: t for t in targets}
    unrev = list(unreviewed_ranges or [])
    validated: list[dict] = []
    # 先校验每一个独立目标
    for item in parsed_list:
        t = by_id[item["target_id"]]
        start, end = int(t["start"]), int(t["end"])
        for u_s, u_e in unrev:
            if start <= u_e and end >= u_s:
                raise PatchError(
                    "目标 %s (L%d–L%d) 触及或跨越未完成审稿区域（L%d–L%d），禁止修改"
                    % (t["target_id"], start, end, u_s, u_e)
                )
        cut = _split_multi_unit(scan, start, end)
        if cut is not None:
            raise PatchError(
                "目标 %s (L%d–L%d) 截断了多行单元 L%d–L%d"
                % (t["target_id"], start, end, cut["start"], cut["end"])
            )
        cur_orig = "\n".join(scan["lines"][start - 1:end])
        cur_sha = hashlib.sha256(cur_orig.encode("utf-8")).hexdigest()
        if cur_sha != t["sha256"]:
            raise PatchError(
                "目标 %s (L%d–L%d) 原文哈希校验失败（版本已漂移，拒绝提交）"
                % (t["target_id"], start, end)
            )
        replacement = _sync_sum_product(scan, start, end, check_digit_example(item["replacement"].rstrip("\n")))
        _check_linked_scope(scan, cand, start, end, replacement)
        if replacement == cur_orig:
            raise PatchError("目标 %s 替换内容与原文完全相同，未做实质修改" % t["target_id"])
        _check_control_chars("replacement", replacement, cur_orig, inline_only=False)
        for rep_line in replacement.split("\n"):
            if _LINENO_PREFIX.match(rep_line):
                raise PatchError("目标 %s replacement 带了行号前缀" % t["target_id"])
        for token in _FORBIDDEN:
            if re.search(re.escape(token) + r"(?![A-Za-z])", replacement):
                raise PatchError("目标 %s replacement 含越权标记 %s" % (t["target_id"], token))
        if len(replacement) > MAX_GROWTH * len(cur_orig) + 500:
            raise PatchError(
                "目标 %s replacement 长度异常（%d 字符，原文 %d）"
                % (t["target_id"], len(replacement), len(cur_orig))
            )
        # 禁止把只读上下文搬进替换内容
        own = {_ws(x) for x in cur_orig.split("\n")}
        ctx = {_ws(x["text"]) for x in (cand.get("context_before") or []) + (cand.get("context_after") or [])}
        ctx.update(_ws(s) for n,s in enumerate((cand.get("quote") or "").split("\n"),cand.get("start",1))
                   if not any(t["start"] <= n <= t["end"] for t in targets))
        ctx = {x for x in (ctx - own) if x and not _is_trivial_ctx_line(x)}
        for rep_line in replacement.split("\n"):
            if _ws(rep_line) in ctx:
                raise PatchError("目标 %s 抄进了只读上下文：%s" % (t["target_id"], _ws(rep_line)[:80]))
        validated.append({
            "start": start,
            "end": end,
            "quote": cur_orig,
            "replacement": replacement,
            "why": _ws(item.get("why"))[:400],
            "errors": list(t["errors"]),
            "kind": cand.get("kind") or "block",
            "tier": tier,
            "target_id": t["target_id"],
            "target_sha256": cur_sha,
            "tx_group": tx_group or ("%s:%d-%d" % (tier, cand["start"], cand["end"])),
        })

    # 原子拼接整篇文档校验：确保所有目标联合应用后整篇 LaTeX 括号与环境完全配平
    validated.sort(key=lambda p: p["start"])
    full_before = _balanced("\n".join(scan["lines"]))
    patched_lines = list(scan["lines"])
    for p in reversed(validated):
        patched_lines[p["start"] - 1:p["end"]] = p["replacement"].split("\n")
    full_after = _balanced("\n".join(patched_lines))
    new_full_errs = [w for w in full_after if w not in set(full_before)]
    if new_full_errs:
        raise PatchError("分级补丁整篇数学环境/括号配平失败：%s" % new_full_errs[0])

    return validated


def dumps(obj) -> str:
    return json.dumps(obj, ensure_ascii=False, indent=1)
