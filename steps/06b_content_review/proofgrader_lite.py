#!/usr/bin/env python3
r"""proofgrader_lite.py —— 讲义分块评审的轻量内核（只用标准库，可注入回调）。

定位
====
一份「带真实行号的讲义片段」进，一份**结构化评审结论**出：

    import proofgrader_lite as pgl
    result = pgl.review(block, complete=my_llm)

``block`` 是 ``{"title": ..., "lines": [{"line": 12, "text": "..."}], "evidence": [...]}``，
``complete`` 是 ``messages -> str`` 的回调（OpenAI 兼容 messages 形状）。内核不认识
任何具体端点、不读任何项目配置、不 import 写稿模块——适配器在文件末尾按需给。

为什么不用「打分阈值直接报警」
==============================
分数只用于报告里给人看的总体印象（0–7，7 最好）。**判定永远只看项级证据**：
同一条真实行 + 同一段逐字引文 + 同一问题类别，被两条以上**独立**评审同时指出、
都给了可复核依据、都是高置信，才算「共识通过的可重写问题」。分数再低也不会
凭空造出一条错误。

四种工作流
==========
``single``
    一次评审。快，但没有第二条意见，任何结论都只能待复核。
``decompose-then-judge``（默认）
    先把原文拆成**可追溯的推导步骤**（只摘录、不改写、不补前提），再由 ``runs``
    个互不可见的评审各自对着**原文**判定。拆解只做一次，评审之间不共享结果。
``repeat-and-aggregate``
    不做拆解，``runs`` 次独立评审。适合怀疑单次响应不稳定时。
``reflect-and-revise``
    初审 → 质疑 → 终审。终审看得到初审和质疑，属于**同一条评审线**，因此
    永远不参与「独立共识」——不拿它凑第二条意见。

五种聚合
========
``mean`` / ``middle``（偶数取低中位数）/ ``min`` / ``max`` / ``consistency``
（0–7 整数投票；票数大于 2 才取众数，平票取较低值，否则取均值）。

失败即失败
==========
模型响应不是合法 JSON、行号对不上、引文在那一行里找不到、类别不在四类之内——
一律记为失败或「待复核」，**绝不**变成「没有发现问题」。端点不可用与程序故障
分开记（``unavailable`` / ``program``），调用方据此决定是「重试」还是「修 bug」。
"""
from __future__ import annotations

import datetime as _dt
import hashlib
import json
import os
import re
import threading
import time
import urllib.error
import urllib.parse
import urllib.request

__all__ = [
    "CATEGORIES", "CATEGORY_LABELS", "REWRITABLE_CATEGORIES", "WORKFLOWS",
    "AGGREGATORS", "DEFAULT_WORKFLOW", "DEFAULT_RUNS", "DEFAULT_AGGREGATE",
    "DEFAULT_TEMPERATURE", "validate_verdict", "reduce_scores", "aggregate_items",
    "ModelFormatError", "CallFailure", "Unavailable",
    "review", "reduce_scores", "aggregate_items", "parse_model_json",
    "locate_quote", "openai_complete", "resolve_endpoint", "describe",
]

SCHEMA = "proofgrader_lite/1"

#: 四类问题。旧实现里的「伪命令」「反斜杠被剥」不在其中：那属于写稿清理。
CATEGORIES = ("formula_error", "proof_gap", "missing_condition", "source_conflict")
CATEGORY_LABELS = {
    "formula_error": "公式算错/变形错误",
    "proof_gap": "证明跳步",
    "missing_condition": "缺条件",
    "source_conflict": "来源冲突",
}
#: 只有「讲义自身就能判死」的三类可以进重写清单；来源冲突要先对齐板书/语音，
#: 交给人复核，不能自动改稿。
REWRITABLE_CATEGORIES = frozenset(
    {"formula_error", "proof_gap", "missing_condition"})

WORKFLOWS = ("single", "decompose-then-judge", "repeat-and-aggregate",
             "reflect-and-revise")
AGGREGATORS = ("mean", "middle", "min", "max", "consistency")
DEFAULT_WORKFLOW = "decompose-then-judge"
DEFAULT_RUNS = 2
DEFAULT_AGGREGATE = "mean"
#: 重复判题必须**非零**采样温度，否则同一模型同一提示会逐字复用同一决定，
#: 「多路独立评审」退化成一次评审投两票。0.6 沿用上游 proofgrader 的默认值。
#: 注意：这只是同模型多次采样，不是多个独立模型，报告里如实说明。
DEFAULT_TEMPERATURE = 0.6

#: 定点复核只在**多轮盲评**工作流里启用。``single`` / ``reflect-and-revise``
#: 是诊断用单线评审（``reflect`` 的终审与初审同源），加复核会破坏其语义边界。
FOCUS_WORKFLOWS = frozenset({"decompose-then-judge", "repeat-and-aggregate"})

#: 拆解/评审/质疑三段的输出上限（字符）。只用于报告里的截断说明，不做静默裁剪。
_MAX_RAW_ECHO = 600


# ═══════════════════════════════════════════════════════════════════════
# 异常
# ═══════════════════════════════════════════════════════════════════════
class ModelFormatError(ValueError):
    """模型响应不是可用的 JSON / 结构不对（算失败，不算「没问题」）。"""


class CallFailure(RuntimeError):
    """调用 ``complete`` 失败。``kind`` 区分「端点不可用」与「程序故障」。"""

    def __init__(self, message: str, *, kind: str = "program"):
        super().__init__(message)
        self.kind = kind


class Unavailable(CallFailure):
    """端点连不上 / 超时 / 5xx：调用方可以重试，不该当成代码 bug。"""

    def __init__(self, message: str):
        super().__init__(message, kind="unavailable")


class OutputTruncated(ModelFormatError):
    """响应在 JSON 中途被截断（``finish_reason=length`` 或括号未配平）。

    单独成一个异常类，是因为它和「模型答非所问」的处置不同：截断说明**预算不够**，
    再问一次同样的提示只会再截断一次。调用方据此在**同一阶段**用更大的预算做一次
    有界纠正重试；仍然截断就老实记失败，绝不把半截对象当结论。

    关键：截断的响应里往往有**完整的内层对象**（如 ``steps`` 数组里的一个元素）。
    旧解析器会从内部花括号捞出第一个能解析的对象，于是顶层的 ``steps``/``score``
    集体消失，表现为「缺少 steps 列表」「score 收到 None」——错误被伪装成另一种
    格式错误。这里带上 ``salvaged``，明确记录「本来会捞到哪个内层对象」，供测试与
    报告核对；解析器一律不再返回它。
    """

    def __init__(self, message: str, *, finish_reason: str = "",
                 salvaged: str = ""):
        super().__init__(message)
        self.finish_reason = finish_reason
        self.salvaged = salvaged


# ═══════════════════════════════════════════════════════════════════════
# 输入规整
# ═══════════════════════════════════════════════════════════════════════
def _as_int(value):
    if isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and value.is_integer():
        return int(value)
    if isinstance(value, str) and re.fullmatch(r"\s*[0-9]{1,6}\s*", value):
        return int(value)
    return None


def _parse_time_sec(value) -> int | None:
    """把秒数或 ``MM:SS`` / ``H:MM:SS`` 字符串统一解析为非负整数秒。"""
    iv = _as_int(value)
    if iv is not None:
        return iv if iv >= 0 else None
    if isinstance(value, (int, float)) and not isinstance(value, bool) and value >= 0:
        return int(round(value))
    if isinstance(value, str):
        s = value.strip()
        m = re.fullmatch(r"([0-9]{1,2}):([0-9]{2})(?::([0-9]{2}))?", s)
        if m:
            if m.group(3) is not None:
                return int(m.group(1)) * 3600 + int(m.group(2)) * 60 + int(m.group(3))
            return int(m.group(1)) * 60 + int(m.group(2))
    return None


def _fmt_clock(t):
    try:
        sec = int(float(t))
    except (TypeError, ValueError):
        return ""
    if sec < 0:
        return ""
    return "%02d:%02d" % (sec // 60, sec % 60)


def normalize_block(block) -> dict:
    """把调用方给的分块规整成内核内部形状；行号重复/非法直接报错。

    ``block`` 可以是 ``{"title","lines","evidence","context"}``，也可以直接是
    ``[{"line": 12, "text": "..."}]``。行文本原样保留（不做 TeX 解析）。
    """
    if isinstance(block, (list, tuple)):
        block = {"lines": list(block)}
    if not isinstance(block, dict):
        raise TypeError("block 必须是 dict 或 [{'line': n, 'text': '...'}] 列表")
    raw_lines = block.get("lines")
    if not isinstance(raw_lines, (list, tuple)) or not raw_lines:
        raise ValueError("block['lines'] 不能为空：需要逐行带真实行号的原文")

    lines, seen = [], set()
    for item in raw_lines:
        if isinstance(item, str):
            raise ValueError("block['lines'] 的每一项都要带行号：{'line': n, 'text': ...}")
        if not isinstance(item, dict):
            raise TypeError("block['lines'] 的每一项必须是 dict")
        line = _as_int(item.get("line"))
        text = item.get("text")
        if line is None or line < 1:
            raise ValueError("行号必须是正整数：%r" % (item.get("line"),))
        if not isinstance(text, str):
            raise ValueError("第 %s 行的 text 不是字符串" % line)
        if line in seen:
            raise ValueError("行号重复：%s（分块必须逐行、不可重复）" % line)
        seen.add(line)
        lines.append({"line": line, "text": text})
    lines.sort(key=lambda x: x["line"])

    evidence = []
    for ev in block.get("evidence") or []:
        if not isinstance(ev, dict):
            continue
        ev = dict(ev)
        ev["src"] = str(ev.get("src") or "")
        ev["text"] = str(ev.get("text") or "")
        ev["clock"] = ev.get("clock") or _fmt_clock(ev.get("t"))
        evidence.append(ev)

    return {
        "title": str(block.get("title") or "").strip(),
        "lines": lines,
        "evidence": evidence,
        "context": str(block.get("context") or "").strip(),
    }


# ═══════════════════════════════════════════════════════════════════════
# 模型响应解析与核验
# ═══════════════════════════════════════════════════════════════════════
def _strip_fence(text: str) -> str:
    s = text.strip()
    m = re.match(r"```[A-Za-z0-9_+-]*\s*\n(.*?)\n?```\s*$", s, re.S)
    return m.group(1) if m else s


def _scan_braces(body: str) -> tuple[int, list[int]]:
    """扫一遍字符串，返回 ``(结尾括号深度, 顶层对象起点列表)``。

    字符串字面量里的花括号不算（``"}$"`` 这种 TeX 片段很常见）。
    """
    depth, starts, in_str, esc = 0, [], False, False
    for i, ch in enumerate(body):
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if depth == 0:
                starts.append(i)
            depth += 1
        elif ch == "}":
            depth -= 1
    return depth, starts


def _matching_brace(body: str, start: int) -> int | None:
    """从 ``body[start] == '{'`` 找配平的收尾 ``}`` 下标；找不到返回 ``None``。"""
    depth, in_str, esc = 0, False, False
    for i in range(start, len(body)):
        ch = body[i]
        if in_str:
            if esc:
                esc = False
            elif ch == "\\":
                esc = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i
    return None


def _first_nested_object(body: str) -> str:
    """截断的响应里**本来会被旧解析器捞走**的那个内层对象（只用于报错说明）。"""
    for start in [i for i, ch in enumerate(body) if ch == "{"][:40]:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(body)):
            ch = body[i]
            if in_str:
                if esc:
                    esc = False
                elif ch == "\\":
                    esc = True
                elif ch == '"':
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        obj = json.loads(body[start:i + 1])
                    except ValueError:
                        return ""
                    if isinstance(obj, dict):
                        return json.dumps(obj, ensure_ascii=False)[:200]
                    return ""
    return ""


def parse_model_json(text, *, finish_reason: str = "") -> dict:
    """从严解析模型输出里的 JSON 对象；解析不出就抛 :class:`ModelFormatError`。

    容忍 ``` 围栏和前后多余说明，但**不容忍**「干脆没有 JSON」——那种情况必须
    记失败，不能悄悄当成「没有发现问题」。

    两条硬规矩（2026-12 真实讲义失败样本暴露的问题）：

    * ``finish_reason=length`` 或括号未配平 = **截断**，抛
      :class:`OutputTruncated`。截断意味着预算不够，不是格式错误；
    * 顶层对象不完整时**绝不**退而从内部花括号里捞一个能解析的对象。旧行为会把
      ``steps`` 数组里的一个元素当成整份结论，于是顶层的 ``steps`` / ``score``
      凭空消失，报错变成「缺少 steps 列表」「score 收到 None」——真正的原因
      （截断）被掩盖，还会让人误以为是模型不听话。
    """
    if not isinstance(text, str):
        raise ModelFormatError("模型响应不是字符串（%s）" % type(text).__name__)
    body = _strip_fence(text)
    if not body:
        raise ModelFormatError("模型响应为空")
    try:
        obj = json.loads(body)
    except ValueError:
        obj = None
        depth, starts = _scan_braces(body)
        salvaged = _first_nested_object(body)
        if depth != 0 or finish_reason == "length" or not starts:
            raise OutputTruncated(
                "响应被截断（finish_reason=%r，结尾括号深度 %d）："
                "顶层 JSON 不完整，不能当成结论%s"
                % (finish_reason or "-", depth,
                   "；截断处内部有一个完整的内层对象，已拒绝把它当顶层结果"
                   if salvaged else ""),
                finish_reason=finish_reason, salvaged=salvaged) from None
        # 括号是配平的：只认**顶层**（深度 0）起点，按配平取到自己的收尾括号。
        # 允许前后有说明文字（「好的，结论如下：{…} 以上。」），但绝不把内层对象
        # 当成整份结论——列表元素那种 ``{"line": 12, ...}`` 就是这么被误吞的。
        last_error = None
        for start in starts[:40]:
            end = _matching_brace(body, start)
            if end is None:
                continue
            try:
                obj = json.loads(body[start:end + 1])
            except ValueError as exc:
                obj = None
                last_error = exc
                continue
            if isinstance(obj, dict):
                break
            obj = None
        if obj is None and last_error is not None and finish_reason == "length":
            # 括号配平、但 JSON 语法就是坏的，且端点说被长度截断：仍按截断处置。
            # 半截的字符串/超长条目也可能凑出配平的括号。
            raise OutputTruncated(
                "响应被截断（finish_reason=length），顶层 JSON 语法不完整：%s"
                % str(last_error)[:160],
                finish_reason=finish_reason, salvaged=_first_nested_object(body))
    if not isinstance(obj, dict):
        depth, _ = _scan_braces(body)
        if depth != 0 or finish_reason == "length":
            raise OutputTruncated(
                "响应被截断（finish_reason=%r，结尾括号深度 %d）"
                % (finish_reason or "-", depth),
                finish_reason=finish_reason,
                salvaged=_first_nested_object(body))
        raise ModelFormatError(
            "响应里找不到合法 JSON 对象（前 %d 字：%s）"
            % (min(len(body), 200), body[:200].replace("\n", " ")))
    return obj


_CTRL_WORD = re.compile(r"(\\[A-Za-z]+)(?=\s)")
#: 控制词与后续字母之间的空格是有意义的（``\alpha x`` ≠ ``\alphax``）。比对 TeX
#: 时把这个空格换成哨兵保住它；其余空白一律删掉（TeX 换行不改变文字）。
_CTRL_GAP = "\x01"


def _norm_ws(text: str) -> str:
    return re.sub(r"\s+", "", str(text or ""))


def _norm_tex(text: str) -> str:
    """TeX 比对归一化：删空白，但保留「控制词 → 字母」之间那个有意义的空格。"""
    s = str(text or "")
    s = _CTRL_WORD.sub(lambda m: m.group(1) + _CTRL_GAP, s)
    return re.sub(r"\s+", "", s)


def locate_quote(lines: list[dict], line: int, quote: str, *, max_span: int = 3):
    """在 ``lines`` 里定位引文：必须**从报告的首行开始**，最多跨 ``max_span`` 行。

    返回 ``(line, line_end)`` 或 ``None``。匹配忽略空白但**逐字**：改写过的引文
    不算；引文若整段落在下一行、却被报告成第 N 行，也不算——那是行号编错了。
    """
    want = _norm_tex(quote)
    if not want:
        return None
    by_line = {int(x["line"]): x["text"] for x in lines}
    if line not in by_line:
        return None
    head_len = len(_norm_tex(by_line[line]))
    if head_len == 0:
        return None
    for end in range(line, line + max(1, max_span)):
        if end != line and end not in by_line:
            break
        buf = _norm_tex("\n".join(by_line[n] for n in range(line, end + 1)))
        idx = buf.find(want)
        # 命中必须**始于首行**：从第 N+1 行才开始的匹配是行号错误，不能算
        if 0 <= idx < head_len:
            return line, end
    return None


def _valid_categories() -> str:
    return "、".join("%s(%s)" % (k, CATEGORY_LABELS[k]) for k in CATEGORIES)


def _match_evidence(ev: dict, evidence: list[dict]) -> tuple[dict | None, str]:
    """核验条目声称的来源：必须**在本块证据里出现**，且 excerpt/t/clock 不得编造。

    返回 ``(命中的证据条目, "")`` 或 ``(None, 驳回原因)``。没给 ``src`` 也允许，
    但那就没有来源依据（是否够格由 :func:`_basis_is_concrete` 只看 check 判）。
    """
    src = str(ev.get("src") or "").strip()
    if not src:
        return {}, ""
    hit = next((e for e in evidence if str(e.get("src") or "") == src), None)
    if hit is None:
        if not evidence:
            return None, "声称的来源 %r 不在本块证据里（本块没有可用 fuse 证据）" % src
        return None, "声称的来源 %r 不在本块 fuse 证据里" % src

    excerpt = str(ev.get("excerpt") or "").strip()
    if excerpt:
        hay = _norm_ws(hit.get("text") or "")
        needle = _norm_ws(excerpt)
        if not hay or needle not in hay:
            return None, ("引用的证据摘录在 %s 的原文里找不到（逐字比对）" % src)

    claimed_t = ev.get("t")
    real_t = hit.get("t")
    if claimed_t is not None:
        ct = _parse_time_sec(claimed_t)
        rt = _parse_time_sec(real_t)
        if ct is None or rt is None or abs(ct - rt) > 1:
            return None, "声称的时间 t=%r 与证据 %s 的实际时间 %r 不符" % (
                claimed_t, src, real_t)
    claimed_clock = str(ev.get("clock") or "").strip()
    if claimed_clock and claimed_clock != (hit.get("clock") or _fmt_clock(real_t)):
        return None, "声称的时间 %r 与证据 %s 的实际时间 %r 不符" % (
            claimed_clock, src, hit.get("clock") or _fmt_clock(real_t))
    return hit, ""


def validate_verdict(obj: dict, block: dict) -> dict:
    """核验一次评审的结构；不合格的条目进 ``rejected``，不影响其它条目。

    返回 ``{"score", "findings", "rejected", "summary"}``。``score`` 或
    ``findings`` 缺失/非法时整条评审判失败（抛 :class:`ModelFormatError`）——
    模型没按格式回答就是没回答，不能当「没有发现问题」。
    """
    score = _as_int(obj.get("score"))
    if score is None or not 0 <= score <= 7:
        raise ModelFormatError(
            "score 必须是 0–7 的整数，收到 %r" % (obj.get("score"),))
    raw_findings = obj.get("findings")
    if raw_findings is None:
        raise ModelFormatError("响应缺少 findings 列表（不能当作「没有问题」）")
    if not isinstance(raw_findings, list):
        raise ModelFormatError("findings 必须是列表，收到 %s"
                               % type(raw_findings).__name__)

    findings, rejected = [], []
    for idx, raw in enumerate(raw_findings, 1):
        if not isinstance(raw, dict):
            rejected.append({"index": idx, "reason": "条目不是 JSON 对象"})
            continue
        line = _as_int(raw.get("line", raw.get("tex_line")))
        quote = raw.get("quote")
        category = str(raw.get("category") or raw.get("kind") or "").strip()
        reason = str(raw.get("reason") or raw.get("summary") or "").strip()
        check = str(raw.get("check") or raw.get("counterexample") or "").strip()
        confidence = str(raw.get("confidence") or "").strip().lower() or "medium"

        bad = None
        if line is None:
            bad = "缺少行号 line"
        elif category not in CATEGORIES:
            bad = "类别不在四类之内：%r（只认 %s）" % (category, _valid_categories())
        elif not isinstance(quote, str) or not quote.strip():
            bad = "缺少引文 quote"
        elif not reason:
            bad = "缺少理由 reason"
        elif confidence not in ("high", "medium", "low"):
            bad = "confidence 只能是 high/medium/low，收到 %r" % confidence
        if bad:
            rejected.append({"index": idx, "reason": bad,
                             "quote": str(quote or "")[:120],
                             "line": line, "category": category})
            continue

        span = locate_quote(block["lines"], line, quote)
        if span is None:
            rejected.append({
                "index": idx, "line": line, "category": category,
                "quote": quote[:120], "reason":
                "引文在第 %d 行找不到（逐字比对，忽略空白）：要么行号编错，要么引文被改写"
                % line,
            })
            continue

        ev = raw.get("evidence") if isinstance(raw.get("evidence"), dict) else {}
        hit, why = _match_evidence(ev, block["evidence"])
        if hit is None:
            src_raw = str(ev.get("src") or "").strip()
            # 模型常把讲义行号/通用词（如 "讲义原文 L297" / "board_ocr" / "等比数列求和公式"）
            # 误填进 evidence.src；对非 source_conflict 的纯数学错误，只要并非伪造 fuse 证据 ID
            # （ocr:/asr:/fig:）且已有 check 依据，清空该非证据 src 即可，避免误杀真错
            is_fuse_id = bool(re.match(r"^(ocr|asr|fig|figure|board):", src_raw, re.I))
            if (
                category != "source_conflict"
                and check
                and not is_fuse_id
                and not ev.get("excerpt")
                and ev.get("t") is None
                and not ev.get("clock")
            ):
                hit, why, ev = {}, "", {}
        if hit is None:
            # 编造来源 = 编造依据：该条目不算证据，留待复核
            rejected.append({"index": idx, "line": line, "category": category,
                             "quote": quote[:120], "reason": why})
            continue
        real_t = hit.get("t")
        findings.append({
            "tex_line": line,
            "tex_line_end": span[1],
            "quote": quote.strip(),
            "category": category,
            "reason": reason,
            "check": check,
            "confidence": confidence,
            # 不确定性的机器可读映射：报告里要有这一项，不能只有 confidence 一个词
            "uncertain": confidence != "high",
            "uncertainty": ("" if confidence == "high" else
                            "评审自评置信度 %s：依据未达可复核强度" % confidence),
            "evidence": {
                # 一律回填**实际证据**的 src/t/clock，不采信模型自报的时间
                "src": str(hit.get("src") or ""),
                "t": real_t,
                "clock": hit.get("clock") or _fmt_clock(real_t),
                "excerpt": str(ev.get("excerpt")
                               or hit.get("text") or "")[:240],
            },
        })

    return {"score": score, "findings": findings, "rejected": rejected,
            "summary": str(obj.get("summary") or "")[:600]}


# ═══════════════════════════════════════════════════════════════════════
# 中文模板（独立编写；槽位用 ``{name}``，只用 str.replace 填充）
# ═══════════════════════════════════════════════════════════════════════
JUDGE_SYSTEM = r"""你是一位严谨的数学讲义审稿人。你会读到一份 LaTeX 讲义的**一个片段**，每一行前面标着它在原文件里的真实行号；可能还附上课堂板书/讲解的原始证据、参考解答或评分细则。

你的任务是找出**数学上确实站不住**的地方，而不是提改进建议。只报告这四类：
- formula_error：公式算错、代数变形错误、等式本身不成立；
- proof_gap：证明跳步——结论用到了一步没有写出来的推导；
- missing_condition：缺少前提或条件（分母非零、收敛、定义域、可导等）；
- source_conflict：讲义与板书/讲解证据互相矛盾。

审稿方法（先推演验算，再下结论；禁止因行文流畅而脑补跳步）：
- 对代数/分析公式：优先做**特例反向检验**（如代 $n=1,2$、$x=0,1$ 或二阶矩阵）核对正负号、系数与下标；
- 对物理/工程公式：优先做**量纲一致性与极限情形检验**（如 $\theta\to 0$、低速/弱场极限）。

不要报告：文风、排版、措辞、术语偏好、可有可无的中间步骤、你没有把握的猜测。
不要把**教材常规四舍五入/有效数字近似**（如 $g\approx 9.8$、$c\approx 3\times 10^8$、$1\,\text{ly}\approx 9.46\times 10^{15}\,\text{m}$、$\pi\approx 3.14$）判为 `formula_error`；只在数量级错误、单位换算错误或超出舍入误差的算术错误时才报错。
报错前请先核实是否存在**公因子约去**（如分子分母同含 $\sin\theta$ 抵消）或**参考点/坐标系/符号约定不同**使原文其实成立，绝不要把正确的结论判错。
讲义里明确写着「待核对」「原片不清」的地方不算问题。

每一条结论都必须给全：
- line：真实行号，只能从给你的行号里挑，绝不编造；
- quote：那一行里的原文片段，**逐字复制**，不改写、不翻译、不补全；
- reason：为什么这是问题（一两句话，说清哪一步推不出、缺哪个条件）；
- check：可复核的依据——代入哪个值会反例、哪一步变形不等价、哪个前提没出现；
- confidence：只有在你给出了可复核依据时才写 high，否则写 medium 或 low。

如果参考解答与讲义写法不同但都正确，**不算问题**。不要臆造一个「标准答案」去要求讲义。

只输出一个 JSON 对象，不要 markdown 围栏，不要任何解释文字：
{"score": 0到7的整数, "findings": [{"line": 12, "quote": "...", "category": "formula_error", "reason": "...", "check": "...", "confidence": "high", "evidence": {"src": "", "t": null}}], "summary": "一句话结论"}

score 只表示整体印象：7 = 这段推导找不到可确认的问题；4 = 有小瑕疵但主线成立；0 = 核心结论是错的。score 不参与判定，判定只看 findings。"""

_LANE_PERSPECTIVES = (
    "\n\n【本路重点视角】优先严格逐项核查公式变形、正负号、下标、系数、量纲与特例数值代入，同时不遗漏明显逻辑漏洞。",
    "\n\n【本路重点视角】优先严格核查定理前提、定义域/分母非零/收敛条件与相邻推导步之间的逻辑衔接，同时不遗漏明显公式算错。",
)


def _lane_system(base_system: str, lane_idx: int, total_runs: int) -> str:
    """多路独立评审时附加轻度互补审计侧重点，降低同源盲区但不改变统一判定标准。"""
    if total_runs < 2 or base_system != JUDGE_SYSTEM:
        return base_system
    return base_system + _LANE_PERSPECTIVES[(lane_idx - 1) % len(_LANE_PERSPECTIVES)]

JUDGE_USER = """【片段位置】{where}
【就近标题】{title}
{context}
【讲义原文（每行前的数字是原文件真实行号）】
{body}
{evidence}
{reference}
{steps}
请按系统提示的 JSON 格式作答。"""

DECOMPOSE_SYSTEM = """你负责把一段数学讲义拆成**可追溯的推导步骤**，供后面的审稿人对照。

规则（必须严格遵守）：
1. 只做摘录和排序，**不补前提、不改公式、不做等价变形**。原文写的是 a^2-b^2 就写 a^2-b^2。
2. 每一步都要能指回原文的真实行号（可以是一段行号范围）。
3. 如果原文在两步之间跳过了推理，把这一步标成 "gap": true，并在 "note" 里写清「从哪到哪没有交代」，但**不要替它补上**。
4. 原文里明确写着「待核对」「原片不清」的地方标 "uncertain": true。
5. 不要评价对错，不要给分。

只输出一个 JSON 对象：
{"steps": [{"line": 12, "line_end": 13, "claim": "原文这一步在说什么", "gap": false, "uncertain": false, "note": ""}], "summary": "这段在证什么"}"""

DECOMPOSE_USER = """【片段位置】{where}
【就近标题】{title}

【讲义原文】
{body}
{evidence}
请按系统提示的 JSON 格式拆解。"""

CRITIQUE_SYSTEM = """你是审稿流程里的质疑者。前面有一位审稿人给出了初审结论（分数 + 若干条问题），你要逐条质疑它：

- 这条结论引用的原文，真的支持这个判断吗？会不会是把「没写出来的显然步骤」当成了跳步？
- 依据（check）是可复核的，还是只是换了种说法？
- 有没有漏掉原文里更严重的问题？

不要为了反对而反对：站得住的就写 "uphold"，站不住就写 "drop" 并说明理由，说不清的写 "unsure"。
不要直接改讲义，也不要重写初审没有提到的东西。

只输出一个 JSON 对象：
{"judgements": [{"index": 1, "verdict": "uphold|drop|unsure", "why": "..."}], "missed": [{"line": 12, "why": "..."}], "summary": "..."}"""

CRITIQUE_USER = """【片段位置】{where}

【讲义原文】
{body}

【初审结论】
{initial}
{evidence}
请按系统提示的 JSON 格式质疑这份初审。"""

FINAL_SYSTEM = JUDGE_SYSTEM + """

这一次你还会看到「初审」和「质疑意见」。请重新独立判断，然后给出**终审**：
- 质疑说得对的，改正（降级、删除或补上依据）；
- 质疑说不通的，维持原判并说明为什么；
- 终审的 findings 必须是你自己重新核对过原文的结论，不是照抄初审。
仍然只输出那个 JSON 对象。"""

FINAL_USER = """【片段位置】{where}
【就近标题】{title}

【讲义原文（每行前的数字是原文件真实行号）】
{body}
{evidence}
{reference}

【初审结论】
{initial}

【质疑意见】
{critique}

请给出终审，格式同系统提示的 JSON。"""


FOCUS_SYSTEM = """你是一位严谨的数学讲义审稿人，现在做一次**定点复核**。

前面有评审对下面这段讲义提了几条**线索**，但它们的引文长度/类别标注/相邻句位置
没能凑成严格一致，所以还不能直接改稿。你的任务是：**回到正文重新判断每一条线索
是否真的成立**。

规则（必须严格遵守）：

1. **以正文为准**，不要迁就线索。线索可能是错的：把「没写出来的显然步骤」
   当成跳步、把措辞偏好当成漏洞、类别标错、引文截断——这些都常见。
   站不住就写 `verdict: "reject"` 并说明为什么。
2. **必须逐条回答**：候选有几条，就给几条结论，每条用 `id` 指回候选编号。
   **不要**用空的 `judgements` 表示「全部否定」——每条都要明确写
   `verdict: "uphold"` 或 `verdict: "reject"`。漏掉任何一条，整份回答都会被判
   格式不完整并退回重答。
3. 认定成立时，把同一个问题的不同说法**归并到同一个根因**：类别可以改
   （例如首审标 `proof_gap`，你觉得是 `missing_condition`，就按你的判断写），
   但必须指出**真正出错的那一行**及其原文。
   允许把根因指到**邻近的因果行**（候选行上下两三行内）：比如候选说
   「证明里非法地约去了某因子」，你可以归因到上一句「缺少非退化前提」，
   这时 `line` 写那一句的行号，`quote` 必须是**那一行**的原文。
4. 成立时**必须**给全：
   - `line`：你归因的那一行（必须是本片段真实行号，且是候选行或其紧邻行）；
   - `category`：formula_error / proof_gap / missing_condition（**不要** source_conflict）；
   - `quote`：**那一行**的原文片段，逐字复制（不改写、不翻译、不补全）；
   - `reason`：为什么是问题，一两句话说清哪一步推不出、缺哪个条件；
   - `check`：**可验证的数学依据**——具体反例（给出取值与两边结果）、
     明确的运算步骤、或缺失的逻辑环节。不能只换一种说法。
5. 以下**不要**认定为问题：
   - 所需前提已在同一节写出后，做的标准一步可逆运算（两边同乘可逆量、同加同减、
     按定义改写）——即使没解释「为什么这一步合法」；
   - 明显展开、化简易见的恒等式；
   - 措辞、断句、排版偏好。
6. 否定一条候选时写 `{"id": 2, "verdict": "reject", "why": "..."}`。
   若两条候选其实是同一个问题，可以都 reject 其中一条并说明「与候选#N 同根因」。
7. **反证自查（防把对的改成错的）**：决定 `uphold` 前，必须先替原文辩护一次——
   检查原文在**约去公因子**（如分子分母同含 $\\sin\\theta$ 等，像陀螺进动 $\\omega_p=\\frac{mgr\\sin\\theta}{J\\omega\\sin\\theta}=\\frac{mgr}{J\\omega}$ 与 $\\theta$ 无关）、
   **换取参考点/坐标系/符号约定**（如支点 vs 质心取力矩）、或**沿用课堂总结纲要/标准近似**时是否其实成立。
   只要存在合理的物理解释或数学等价变形使原文成立，一律 `reject`——**宁可漏过，绝不把对的改成错的**。

只输出一个 JSON 对象，不要 markdown 围栏，不要解释文字：
{"judgements": [{"id": 1, "verdict": "uphold", "line": 22, "quote": "...", "category": "formula_error", "reason": "...", "check": "..."}, {"id": 2, "verdict": "reject", "why": "..."}], "summary": "一句话结论"}"""

FOCUS_DEFEND_SYSTEM = """你是一位严谨的理工科课程讲义作者辩护人。

前面有复核员指控讲义中存在以下若干条错误。你的唯一任务是：**站在讲义作者立场逐条独立重新验算**，专门排查复核员是否犯了「错改对」的误判。

重点排查以下常见误判：
1. **公因子约去**：分子分母同含某因子（例如陀螺进动重力矩 $mgr\\sin\\theta$ 与水平角动量分量 $J\\omega\\sin\\theta$ 的 $\\sin\\theta$ 约去，故 $\\omega_p = mgr/(J\\omega)$ 确实与 $\\theta$ 无关）；
2. **参考点 / 坐标系 / 符号约定不同**：例如力矩取支点/着地点而非质心、坐标系朝向不同；
3. **课堂总结性陈述或标准物理近似**：章节结尾的等价性纲要、前文已隐含的常规近似。

规则：
- 对每条指控给出 `verdict`: `"defend"`（原文其实成立或存在合理解释，否决报错）或 `"confirm"`（经你独立完整验算，原文确凿无疑有错，无法辩护）；
- 必须逐条回答全部 `id`，不要漏项；
- **宁可漏过，绝不把对的改成错的**；只要你算出来原文其实是对的，或指控本身推导有误，必须写 `"defend"`。

只输出一个 JSON 对象，不要 markdown 围栏，不要解释文字：
{"verdicts": [{"id": 1, "verdict": "confirm|defend", "why": "独立验算结论"}]}"""


def _body_text(block: dict) -> str:
    return "\n".join("L%d| %s" % (x["line"], x["text"]) for x in block["lines"])


def _evidence_text(block: dict) -> str:
    if not block["evidence"]:
        return ""
    rows = []
    for ev in block["evidence"][:40]:
        head = " ".join(x for x in (ev.get("src") or "",
                                    ev.get("clock") or "",
                                    str(ev.get("kind") or "")) if x)
        rows.append("- %s：%s" % (head or "证据", str(ev.get("text") or "")[:240]))
    return "\n【板书/讲解证据】\n" + "\n".join(rows)


def _context_text(block: dict) -> str:
    ctx = str(block.get("context") or "").strip()
    if not ctx:
        return ""
    return ("\n【前文已定义符号与定理摘要（只读上下文，不在此处报错，用于核对跨块前提与记号）】\n"
            + ctx[:1500] + "\n")


def _reference_text(reference, rubric) -> str:
    out = []
    if reference:
        out.append("\n【参考解答（可能只是另一种写法，不是唯一正确答案）】\n%s"
                   % str(reference)[:4000])
    if rubric:
        out.append("\n【评分细则】\n%s" % str(rubric)[:2000])
    return "".join(out)


def _where(block: dict) -> str:
    lines = [x["line"] for x in block["lines"]]
    return "原文件第 %d–%d 行，共 %d 行" % (lines[0], lines[-1], len(lines))


def _messages(system: str, user: str) -> list[dict]:
    return [{"role": "system", "content": system},
            {"role": "user", "content": user}]


def _fill(template: str, **slots) -> str:
    out = template
    for key, val in slots.items():
        out = out.replace("{%s}" % key, str(val))
    return out


# ═══════════════════════════════════════════════════════════════════════
# 聚合
# ═══════════════════════════════════════════════════════════════════════
def reduce_scores(scores, aggregate: str = DEFAULT_AGGREGATE):
    """把各轮分数合成一个数；没有有效分数时返回 ``None``。

    ``consistency``：0–7 整数投票。**某个分值出现超过 2 次**才取该众数（并列取
    较低值），否则取均值——不是「总轮数超过 2」。所以 ``[1,2,3]→2``、
    ``[2,2,5]→3``、``[2,2,2,5]→2``。
    """
    if aggregate not in AGGREGATORS:
        raise ValueError("未知聚合方式 %r（可选：%s）" % (aggregate, "、".join(AGGREGATORS)))
    vals = [v for v in scores if isinstance(v, int) and not isinstance(v, bool)
            and 0 <= v <= 7]
    if not vals:
        return None
    if aggregate == "mean":
        return round(sum(vals) / len(vals), 2)
    if aggregate == "middle":
        s = sorted(vals)
        return s[(len(s) - 1) // 2]           # 偶数个取较低的中位数
    if aggregate == "min":
        return min(vals)
    if aggregate == "max":
        return max(vals)
    # consistency：单值出现 >2 次才算众数
    counts: dict[int, int] = {}
    for v in vals:
        counts[v] = counts.get(v, 0) + 1
    repeated = {v: c for v, c in counts.items() if c > 2}
    if repeated:
        best = max(repeated.values())
        return min(v for v, c in repeated.items() if c == best)
    return round(sum(vals) / len(vals), 2)


def _basis_is_concrete(item: dict) -> bool:
    """「具体可复核依据」的最低门槛：理由不是空话，且给了 check 或**已核验的**来源。

    ``evidence.src`` 只有通过 :func:`_match_evidence` 核验后才会留在条目里，
    所以这里读到非空 src 就意味着来源确实在本块证据中出现过。
    """
    reason = _norm_ws(item.get("reason"))
    check = _norm_ws(item.get("check"))
    src = str((item.get("evidence") or {}).get("src") or "")
    if len(reason) < 12:
        return False
    return len(check) >= 6 or bool(src)


def _finding_key(f: dict) -> tuple:
    """归并键：真实行号 + 逐字引文（忽略空白）+ 问题类别。"""
    line = _as_int(f.get("tex_line", f.get("line")))
    return (line, _norm_ws(f.get("quote")), str(f.get("category") or ""))


def _finding_line(f: dict):
    return _as_int(f.get("tex_line", f.get("line")))


def aggregate_items(votes: list[dict], *, valid_lanes: int) -> tuple[list, list]:
    """项级判定：把各条评审结论按「行号 + 引文 + 类别」归并。

    ``votes`` 每项形如 ``{"lane","independent","finding": {...}}``。返回
    ``(consensus, pending)``：前者是共识通过的可重写问题，后者留待复核。

    决议规则（宁可漏，不可错）：
      * 每条评审线对同一 key 只算一票（重复输出刷不了票）；
      * 需要 ≥2 条**独立**评审线同意，且同意票数严格过半；
      * 每票都必须是 high 置信、且给出具体可复核依据；
      * 类别必须属于「讲义自身可判死」的三类（来源冲突留待复核）；
      * 任一条件不满足 → 待复核，并写清原因。
    """
    groups: dict[tuple, dict] = {}
    for vote in votes:
        f = vote["finding"]
        key = _finding_key(f)
        g = groups.setdefault(key, {"votes": {}, "finding": f})
        lane = vote["lane"]
        if lane in g["votes"]:
            # 同一条评审线重复输出同一条问题：只算一票（防刷票）
            g["votes"][lane]["duplicates"] += 1
            continue
        g["votes"][lane] = {
            "finding": f,
            "independent": bool(vote.get("independent")),
            "duplicates": 0,
        }

    consensus, pending = [], []
    for key, g in sorted(groups.items(), key=lambda kv: ((kv[0][0] or 0), kv[0][2])):
        lanes = list(g["votes"])
        independent = [ln for ln, v in g["votes"].items() if v["independent"]]
        all_high = all(v["finding"].get("confidence") == "high"
                       for v in g["votes"].values())
        concrete = all(_basis_is_concrete(v["finding"]) for v in g["votes"].values())
        dup = sum(v["duplicates"] for v in g["votes"].values())
        category = key[2]

        item = dict(g["finding"])
        item.pop("confidence", None)
        item["tex_line"] = key[0]
        item.update({
            "category_label": CATEGORY_LABELS.get(category, category),
            "votes": len(lanes),
            "independent_votes": len(independent),
            "valid_lanes": valid_lanes,
            "lanes": lanes,
            "duplicates_ignored": dup,
            "confirmed": False,
        })
        if dup:
            item["note"] = ("同一评审线重复输出同一条问题 %d 次，已按一票计" % dup)
        if not all_high:
            levels = "、".join(sorted({str(v["finding"].get("confidence") or "?")
                                       for v in g["votes"].values()}))
            item["uncertainty"] = ("并非每条评审都给出 high 置信（实际：%s）" % levels)

        why = None
        if category not in REWRITABLE_CATEGORIES:
            why = "来源冲突需要先对齐板书/语音证据，交给人复核，不自动改稿"
        elif not independent:
            why = ("只有 %d 票且没有独立评审（%s 工作流只有一条评审线）："
                   "无法形成独立共识" % (len(lanes), "single/reflect"))
        elif len(independent) < 2:
            why = ("只有 %d 条独立评审指出（共 %d 票；需要 ≥2 条独立评审）"
                   % (len(independent), len(lanes)))
        elif len(independent) * 2 <= valid_lanes:
            why = "同意票 %d / 有效评审 %d，没有严格过半" % (len(independent), valid_lanes)
        elif not all_high:
            why = "有评审不是 high 置信"
        elif not concrete:
            why = "缺少具体可复核依据（check 或来源）"
        if why:
            item["status"] = "pending"
            item["why_pending"] = why
            pending.append(item)
        else:
            item["status"] = "consensus"
            item["confirmed"] = True
            consensus.append(item)
    return consensus, pending


# ═══════════════════════════════════════════════════════════════════════
# 定点复核：把「有线索但凑不齐严格共识」的条目交给一次独立复核
# ═══════════════════════════════════════════════════════════════════════
#: 一条首审线索至少要「已定位」才算候选：真实行号 + 在该行逐字命中的引文。
#: 只有行号没有引文的猜测不进候选——那和「模型觉得这里有问题」没区别。
def _clue_index(clues: list[dict], clue: dict) -> int:
    """候选在列表里的 1-based 编号（找不到返回 0）。"""
    for i, c in enumerate(clues, 1):
        if c is clue or (c.get("tex_line") == clue.get("tex_line")
                         and _norm_ws(c.get("quote")) == _norm_ws(clue.get("quote"))):
            return i
    return 0


def collect_clues(block: dict, *, consensus: list, pending: list,
                  rejected: list) -> list[dict]:
    """把本块**已经定位**的首审线索收成候选，供定点复核使用。

    只收「行号真实 + 引文逐字命中」的条目：

    * ``pending`` 里的条目（单票、类别分歧、非 high、依据偏弱）——正是要救的对象；
    * ``rejected``（来源/证据字段没过核验，但引文本身定位成功）——按任务约定
      「作为提示保留原理由/可核验 check，不使用虚假来源作为支持」，
      所以这里**丢掉 evidence**，只留行号/引文/理由/check。

    明确不收：来源冲突（``source_conflict`` 永远只待复核，不自动改稿）、
    没有引文的猜测、引文对不上原文的条目。
    """
    real = {int(x["line"]) for x in block["lines"]}
    out: dict[tuple, dict] = {}

    def _add(raw: dict, *, origin: str) -> None:
        line = _as_int(raw.get("tex_line", raw.get("line")))
        quote = str(raw.get("quote") or "").strip()
        category = str(raw.get("category") or "").strip()
        if line is None or line not in real or not quote:
            return
        if category == "source_conflict":
            return                      # 来源冲突只待复核，绝不进自动改稿链路
        span = locate_quote(block["lines"], line, quote)
        if span is None:
            return                      # 引文对不上原文：不算「已定位」
        item = out.setdefault((line, _norm_ws(quote)), {
            "tex_line": line, "tex_line_end": span[1], "quote": quote,
            "categories": [], "reasons": [], "checks": [],
            "origins": [], "located": True,
        })
        if category and category not in item["categories"]:
            item["categories"].append(category)
        reason = str(raw.get("reason") or "").strip()
        check = str(raw.get("check") or "").strip()
        if reason and reason not in item["reasons"]:
            item["reasons"].append(reason)
        if check and check not in item["checks"]:
            item["checks"].append(check)
        if origin not in item["origins"]:
            item["origins"].append(origin)
        if (raw.get("evidence") or {}).get("src"):
            item["had_unverified_evidence"] = True

    for it in pending:
        _add(it, origin="首审待复核")
    for it in rejected:
        _add(it, origin="首审未通过核验")
    return sorted(out.values(), key=lambda c: (c["tex_line"], c["quote"]))


def build_focus_messages(block: dict, clues: list[dict], *,
                         evidence_text: str = "") -> list[dict]:
    """拼一次定点复核的提示：原文 + **本块全部候选**（一次问完，不逐条问）。"""
    rows = "\n".join("L%d| %s" % (x["line"], x["text"]) for x in block["lines"])
    lines = []
    for n, c in enumerate(clues, 1):
        head = "%d. [候选#%d] 第 %s 行" % (n, n, c["tex_line"])
        if c.get("tex_line_end") and c["tex_line_end"] != c["tex_line"]:
            head += "–%s" % c["tex_line_end"]
        lines.append(head)
        lines.append("   引文：%s" % c["quote"])
        if c["categories"]:
            lines.append("   首审给的类别：%s" % "、".join(c["categories"]))
        for r in c["reasons"][:2]:
            lines.append("   首审理由：%s" % r[:300])
        for k in c["checks"][:2]:
            lines.append("   首审复核方法：%s" % k[:300])
        if c.get("had_unverified_evidence"):
            lines.append("   （首审给过来源字段，但没过证据核验，已丢弃，不算依据）")
    user = "\n".join([
        "【片段位置】原文件第 %d–%d 行（共 %d 行）"
        % (block["lines"][0]["line"], block["lines"][-1]["line"], len(block["lines"])),
        "【就近标题】%s" % (block.get("title") or "（无）"),
        _context_text(block).strip(),
        "",
        "【讲义原文（每行前的数字是原文件真实行号）】",
        rows,
        evidence_text or "",
        "",
        "【首审线索（只是线索，可能有错，需要你独立重新判断）】",
        "\n".join(lines) if lines else "（无）",
        "",
        "请按系统提示的 JSON 格式作答。",
    ])
    return _messages(FOCUS_SYSTEM, user)


def _meaningful_lines(block: dict) -> list[int]:
    """块内**有实际内容**的行号（空行/纯空白不算），按出现顺序。"""
    return [int(x["line"]) for x in block["lines"] if _norm_ws(x.get("text"))]


def _adjacent_targets(block: dict, line: int, *, window: int = 2) -> set[int]:
    """``line`` 自身及其上下各 ``window`` 个**有意义行**的集合。

    用于允许「归因到邻近因果根因行」：例如第 38 行的非法消去，根因是第 36 行
    缺前提。中间隔着空行时不该把窗口算满，所以按有意义行计数，不是按行号加减。
    """
    rows = _meaningful_lines(block)
    if line not in rows:
        return {line}
    pos = rows.index(line)
    lo, hi = max(0, pos - window), min(len(rows), pos + window + 1)
    return set(rows[lo:hi])


def validate_focus(obj: dict, block: dict, clues: list[dict]) -> dict:
    """校验一次定点复核的结果。

    与 :func:`validate_verdict` 的区别：这里的判据是「候选是否成立」，
    所以结果必须**逐条对应候选**，不允许凭空新增原文/线索之外的问题。

    完整性要求（不满足即抛 :class:`ModelFormatError`，交给 ``_call_json``
    做一次有界纠正重试；仍不满足则该块记 ``partial``，绝不静默漏错）：

    * 每个候选 ``id`` 都要有**明确**的 ``uphold`` 或 ``reject``——**没有**
      「空列表 = 全部否定」这种协议，漏 ID / 重复 ID / 未知 ID / 缺 verdict
      都算格式不完整；
    * ``uphold`` 必须给全 category（不含 source_conflict）、reason、可验证的
      check，以及**归因行**上逐字命中的引文；
    * 归因行可以是候选自身行，也可以是**邻近有意义行**（上下各 2 行内，
      见 :func:`_adjacent_targets`）——用于指向真正的因果根因；
    * 两个候选归因到同一根因（同 行+引文+类别）**不算矛盾**，按重复合并，
      并在 reject 记录里写明是同一根因的重复；
    * 同一 ``id`` 给出互相矛盾的结论（uphold 与 reject 并存，或两次 uphold
      指向不同根因）算格式不完整。

    返回 ``{"judgements": [...], "rejected": [...], "summary": str}``。
    ``judgements`` 里 ``reject`` 条目用于说明「这条线索为什么不成立」，
    ``uphold`` 条目用于进补丁计划。
    """
    raw = obj.get("judgements")
    if raw is None:
        raise ModelFormatError(
            "定点复核缺少 judgements 列表：必须对每个候选给出 uphold/reject")
    if not isinstance(raw, list):
        raise ModelFormatError("judgements 必须是列表，收到 %s" % type(raw).__name__)
    if not raw:
        # 没有候选时可空；有候选时「空列表 = 全部否定」不是合法协议
        if clues:
            raise ModelFormatError(
                "judgements 为空：%d 个候选必须逐条给出 uphold 或 reject，"
                "不能用一个空列表表示全部否定" % len(clues))
        return {"judgements": [], "rejected": [],
                "summary": str(obj.get("summary") or "")[:600]}

    by_id = {i: c for i, c in enumerate(clues, 1)}
    problems: list[str] = []
    seen: dict[int, dict] = {}          # id -> 已解析的结论
    root_seen: dict[tuple, int] = {}    # (line, quote_norm, category) -> 首个 id

    for idx, it in enumerate(raw, 1):
        if not isinstance(it, dict):
            problems.append("第 %d 条不是 JSON 对象" % idx)
            continue
        cid = _as_int(it.get("id"))
        if cid is None or cid not in by_id:
            problems.append("第 %d 条的 id=%r 不对应任何候选（应为 1–%d）"
                            % (idx, it.get("id"), len(clues)))
            continue
        clue = by_id[cid]
        verdict = str(it.get("verdict") or "").strip().lower()
        if not verdict:
            problems.append("候选#%d 缺少 verdict（必须明确写 uphold 或 reject）" % cid)
            continue
        if verdict in ("reject", "否定", "drop"):
            verdict = "reject"
        elif verdict in ("uphold", "维持", "confirm"):
            verdict = "uphold"
        else:
            problems.append("候选#%d 的 verdict=%r 只能是 uphold/reject"
                            % (cid, it.get("verdict")))
            continue

        if verdict == "reject":
            entry = {"id": cid, "verdict": "reject", "tex_line": clue["tex_line"],
                     "why": str(it.get("why") or it.get("reason") or "")[:300]}
            prev = seen.get(cid)
            if prev and prev["verdict"] != "reject":
                problems.append("候选#%d 同时给出 uphold 与 reject，互相矛盾" % cid)
                continue
            seen[cid] = entry
            continue

        # ── uphold：确定归因行，并在**该行**上逐字核验引文 ──────────────
        category = str(it.get("category") or "").strip()
        if category not in CATEGORIES:
            problems.append("候选#%d 的类别 %r 不在四类之内（只认 %s）"
                            % (cid, category, _valid_categories()))
            continue
        if category == "source_conflict":
            problems.append("候选#%d 报 source_conflict：来源冲突不纳入自动改稿，"
                            "应写 reject 并说明留待人工对齐证据" % cid)
            continue

        target = _as_int(it.get("line", it.get("tex_line")))
        if target is None:
            target = clue["tex_line"]
        allowed = _adjacent_targets(block, clue["tex_line"])
        if target not in allowed:
            problems.append(
                "候选#%d 归因到第 %d 行，但候选在第 %d 行；只能归因到候选行或"
                "其邻近有意义行（%s）"
                % (cid, target, clue["tex_line"],
                   "、".join(str(n) for n in sorted(allowed))))
            continue

        # 引文优先用模型给的（必须在该归因行逐字命中），否则沿用首审引文
        quote = str(it.get("quote") or "").strip()
        if quote:
            span = locate_quote(block["lines"], target, quote)
            if span is None:
                problems.append(
                    "候选#%d 的引文在第 %d 行找不到（逐字比对）：引文被改写或行号对不上"
                    % (cid, target))
                continue
        else:
            quote = clue["quote"]
            span = locate_quote(block["lines"], clue["tex_line"], quote)
            if span is None:      # 首审引文已定位过，理论上不会发生
                problems.append("候选#%d 缺少可定位的引文" % cid)
                continue
            target, span = clue["tex_line"], (clue["tex_line"], span[1])

        reason = str(it.get("reason") or "").strip()
        check = str(it.get("check") or "").strip()
        if not reason:
            problems.append("候选#%d 缺少理由 reason" % cid)
            continue
        if len(_norm_ws(check)) < 6:
            problems.append("候选#%d 缺少可验证的数学依据 check"
                            "（要写清反例／明确运算／缺失的逻辑步骤）" % cid)
            continue

        root = (target, _norm_ws(quote), category)
        prev = seen.get(cid)
        if prev and prev["verdict"] == "reject":
            problems.append("候选#%d 同时给出 uphold 与 reject，互相矛盾" % cid)
            continue
        if prev and (prev["tex_line"], _norm_ws(prev["quote"]),
                     prev["category"]) != root:
            problems.append("候选#%d 两次 uphold 指向不同根因，互相矛盾" % cid)
            continue

        entry = {
            "id": cid, "verdict": "uphold",
            "tex_line": target, "tex_line_end": span[1],
            "quote": quote, "category": category,
            "reason": reason[:600], "check": check[:600],
            "clue_tex_line": clue["tex_line"],
            "attributed_to_root": target != clue["tex_line"],
            "clue_categories": list(clue["categories"]),
            "clue_origins": list(clue["origins"]),
        }
        if root in root_seen and root_seen[root] != cid:
            entry["same_root_as"] = root_seen[root]
            entry["note"] = ("与候选#%d 归因到同一根因（第 %d 行），按重复合并"
                             % (root_seen[root], target))
        else:
            root_seen.setdefault(root, cid)
        seen[cid] = entry

    missing = [i for i in sorted(by_id) if i not in seen]
    if missing:
        problems.append("有 %d 个候选没有给出结论：%s（每个候选都必须明确 "
                        "uphold 或 reject）"
                        % (len(missing), "、".join("#%d" % i for i in missing)))
    if problems:
        raise ModelFormatError("定点复核结果不完整：%s"
                               % "；".join(problems[:6]))

    judgements = [seen[i] for i in sorted(seen)]
    return {"judgements": judgements, "rejected": [],
            "summary": str(obj.get("summary") or "")[:600]}


# ═══════════════════════════════════════════════════════════════════════
# 调用
# ═══════════════════════════════════════════════════════════════════════
def _classify(exc: BaseException) -> str:
    if isinstance(exc, CallFailure):
        return exc.kind
    if isinstance(exc, (TimeoutError, ConnectionError, OSError,
                        urllib.error.URLError)):
        return "unavailable"
    return "program"


def _call(complete, messages, *, stage: str) -> str:
    if complete is None:
        raise CallFailure("%s：没有提供 complete 回调" % stage, kind="not_run")
    try:
        raw = complete(messages)
    except BaseException as exc:                        # noqa: BLE001
        if isinstance(exc, (KeyboardInterrupt, SystemExit)):
            raise
        raise CallFailure("%s 调用失败：%s: %s"
                          % (stage, type(exc).__name__, str(exc)[:300]),
                          kind=_classify(exc)) from exc
    if not isinstance(raw, str):
        raise CallFailure("%s 回调返回了 %s，需要 str"
                          % (stage, type(raw).__name__), kind="program")
    return raw


def _call_json(complete, messages, *, stage: str, validate=None) -> dict:
    """调一次并解析成 JSON 对象，**同一阶段**最多做一次有界纠正重试。

    重试条件（其余一律不重试，避免拿预算换运气）：

    * 响应被截断（:class:`OutputTruncated`）——预算不够，放宽 ``max_tokens`` 再试
      一次；放宽有上限（``budget_cap``），不会越滚越大；
    * 结构/格式不合格（缺 ``steps``、``score`` 非整数、括号配平但 JSON 语法坏）——
      给一次「只补格式」的纠正提示。

    无论第一次是哪一种，**第二次抛什么就以什么为准**，并且一定带上「已经纠正重试
    过一次」的说明。旧写法把两种异常分开捕获，导致「第一次截断、第二次语法坏」时
    第二次的异常会**裸着**冒出去，报告里看不出重试过——2026-12-04 四轮实测里
    L305 那一块就是这么来的。

    ``validate`` 是调用方给的结构校验（拿到解析后的 dict，不合格抛
    :class:`ModelFormatError`），与解析失败共用**同一次**重试，不叠加。

    端点不可用（``Unavailable``）**不在这里**重试：那是 ``openai_complete`` 的
    传输重试职责，混在一起会让「端点挂了」看起来像「模型不会答题」。

    放宽的预算在本次调用结束后**一定还原**，不影响后续块。
    """
    base_budget = int(getattr(complete, "max_tokens", 0) or 0)

    def _check(obj):
        if validate is not None:
            validate(obj)
        return obj

    def _once(msgs):
        raw = _call(complete, msgs, stage=stage)
        finish = str(getattr(complete, "last_finish_reason", "") or "")
        return _check(parse_model_json(raw, finish_reason=finish))

    try:
        first = None
        try:
            return _once(messages)
        except OutputTruncated as exc:
            first = exc                     # except 块结束时 exc 会被解绑，先留一份
            widened = _widen_budget(complete)
            if widened is None:
                raise
            hint = ("\n\n【格式提醒】上一次回答被长度上限截断了。"
                    "这次直接给出**完整且闭合**的 JSON 对象：不要解释、不要 Markdown"
                    " 围栏、不要重复原文；条目可以写得更短，但 JSON 必须完整。")
            note = "已把输出预算放宽到 %d token 纠正重试一次" % widened
        except ModelFormatError as exc:
            first = exc
            hint = ("\n\n【格式提醒】上一次回答不符合要求（%s）。"
                    "请严格按系统提示的 JSON 结构重答一次：只输出一个 JSON 对象，"
                    "不要解释、不要 Markdown 围栏。" % str(exc)[:160])
            note = "已纠正重试一次"
        try:
            return _once(_retry_messages(messages, hint))
        except ModelFormatError as second:
            # 第二次照原始类型抛（截断仍是截断），但消息里必须留下重试痕迹
            if isinstance(second, OutputTruncated):
                raise OutputTruncated(
                    "%s（%s，仍截断）" % (second, note),
                    finish_reason=second.finish_reason,
                    salvaged=second.salvaged) from None
            raise ModelFormatError(
                "%s（%s；第二次：%s）"
                % (first, note, str(second)[:200])) from None
    finally:
        if base_budget:
            complete.max_tokens = base_budget


def _retry_messages(messages, hint: str) -> list[dict]:
    """在最后一条消息后追加格式提醒；不改动系统提示（免得多一个变量）。"""
    out = [dict(m) for m in messages]
    if out:
        out[-1]["content"] = str(out[-1].get("content") or "") + hint
    return out


def _widen_budget(complete):
    """只放宽「本次调用」的输出预算；没有该钩子就返回 ``None``（不重试）。"""
    widen = getattr(complete, "widen_budget", None)
    if not callable(widen):
        return None
    before = int(getattr(complete, "max_tokens", 0) or 0)
    after = int(widen() or 0)
    return after if after > before else None


def _failure(lane: str, stage: str, exc: BaseException) -> dict:
    kind = "not_run" if isinstance(exc, CallFailure) and exc.kind == "not_run" else _classify(exc)
    reason = str(exc)[:400]
    if isinstance(exc, ModelFormatError):
        kind = "format"
        reason = str(exc)[:400]
    return {"lane": lane, "stage": stage, "kind": kind, "reason": reason}


def _run_judge(complete, block, *, lane: str, system: str = JUDGE_SYSTEM,
               user: str, independent: bool, stage: str = "judge") -> dict:
    # validate 交给 _call_json：解析失败与「score/findings 不合格」共用同一次纠正重试
    holder: dict = {}

    def validate(obj):
        holder["verdict"] = validate_verdict(obj, block)

    _call_json(complete, _messages(system, user), stage=stage, validate=validate)
    verdict = holder["verdict"]
    return {
        "id": lane, "kind": "judge", "independent": independent,
        "status": "ok", "score": verdict["score"],
        "findings": verdict["findings"], "rejected": verdict["rejected"],
        "summary": verdict["summary"],
    }


def _focus_item(judgement: dict, clue: dict) -> dict:
    """把一条**复核成立**的结论翻成共识条目。

    关键：**不伪装成两轮严格一致**。``votes=1``、``independent_votes=1``、
    ``agreement="focus"``、``provenance="focus_review"``，并保留首审线索出处
    ``clue_origins``。读报告的人一眼能看出这条是从"待复核"提升上来的。

    归因到邻近根因时（``attributed_to_root``），``tex_line``/``quote`` 用根因行，
    另用 ``clue_tex_line`` 记录首审线索原本指的行——补丁要改的是根因行。
    """
    category = judgement.get("category") or (clue["categories"] or ["proof_gap"])[0]
    return {
        "tex_line": judgement.get("tex_line") or clue["tex_line"],
        "tex_line_end": judgement.get("tex_line_end") or clue.get("tex_line_end"),
        "quote": judgement.get("quote") or clue["quote"],
        "category": category,
        "category_label": CATEGORY_LABELS.get(category, category),
        "reason": judgement.get("reason") or (clue["reasons"] or [""])[0],
        "check": judgement.get("check") or (clue["checks"] or [""])[0],
        "confidence": "high",
        "uncertain": False,
        "uncertainty": "",
        "evidence": {"src": "", "t": None, "clock": "", "excerpt": ""},
        "votes": 1,
        "independent_votes": 1,
        "valid_lanes": 1,
        "lanes": ["focus"],
        "duplicates_ignored": 0,
        "status": "consensus",
        "confirmed": True,
        "agreement": "focus",
        "provenance": "focus_review",
        "clue_origins": list(clue.get("origins") or []),
        "clue_categories": list(clue.get("categories") or []),
        "clue_tex_line": clue["tex_line"],
        "attributed_to_root": bool(judgement.get("attributed_to_root")),
        "note": ("由定点复核确认（首审线索未达严格共识）：不是两轮严格一致"
                 + ("；归因到邻近根因行 L%s（首审线索在 L%s）"
                    % (judgement.get("tex_line"), clue["tex_line"])
                    if judgement.get("attributed_to_root") else "")),
    }


def _defend_focus_upheld(complete, block: dict, judgements: list[dict], *,
                         evidence_text: str = "", stage: str = "focus_defend") -> list[dict]:
    """对定点复核 `uphold` 的条目跑一轮反证复核（扮演作者辩护人），拦截「错改对」。

    只审本块内被 `uphold` 的条目；若辩护人给出 `defend`，则把该条降级为 `reject`
    （留回 pending 供人工确认，不自动改稿）。若本轮调用偶发失败，保守保留原判，
    不让网络抖动导致整块失败。
    """
    upheld = [j for j in judgements if j.get("verdict") == "uphold"]
    if not upheld:
        return judgements
    rows = "\n".join("L%d| %s" % (x["line"], x["text"]) for x in block["lines"])
    claims = []
    for j in upheld:
        claims.append(
            f"[指控#{j['id']}] 第 {j.get('tex_line')} 行 ({j.get('category')})\n"
            f"  引文：{j.get('quote')}\n"
            f"  复核员理由：{j.get('reason')}\n"
            f"  复核员验算：{j.get('check')}"
        )
    user = "\n".join([
        "【片段位置】原文件第 %d–%d 行" % (block["lines"][0]["line"], block["lines"][-1]["line"]),
        "【就近标题】%s" % (block.get("title") or "（无）"),
        "",
        "【讲义原文】",
        rows,
        evidence_text or "",
        "",
        "【待辩护的指控（请逐条独立重算）】",
        "\n".join(claims),
        "",
        "请按系统提示输出 JSON。",
    ])
    want_ids = {j["id"] for j in upheld}
    parsed: dict[int, dict] = {}

    def _val(obj):
        vs = obj.get("verdicts")
        if not isinstance(vs, list) or not vs:
            raise ModelFormatError("反证复核缺少 verdicts 列表")
        parsed.clear()
        for it in vs:
            if not isinstance(it, dict):
                continue
            cid = _as_int(it.get("id"))
            vd = str(it.get("verdict") or "").strip().lower()
            if cid in want_ids and vd in ("confirm", "defend"):
                parsed[cid] = {"verdict": vd, "why": str(it.get("why") or "")[:400]}
        missing = sorted(want_ids - set(parsed))
        if missing:
            raise ModelFormatError("反证复核漏了指控：%s" % missing)

    try:
        _call_json(complete, _messages(FOCUS_DEFEND_SYSTEM, user),
                   stage=stage, validate=_val)
    except (CallFailure, ModelFormatError):
        return judgements

    out = []
    for j in judgements:
        if j.get("verdict") == "uphold":
            d = parsed.get(j["id"])
            if d and d["verdict"] == "defend":
                out.append({
                    "id": j["id"],
                    "verdict": "reject",
                    "why": "[反证复核否决，防错改对] " + (d["why"] or "原文经独立验算成立"),
                })
                continue
        out.append(j)
    return out


def focus_review(complete, block, clues: list[dict], *,
                 evidence_text: str = "", stage: str = "focus",
                 verify_upheld: bool | None = None) -> dict:
    """对一块里的**全部**候选跑一次定点复核。

    返回 ``{"status", "judgements", "rejected", "summary", "failure", "attempts"}``：

    * ``status="ok"``：复核跑完，且**每个候选都有明确 uphold/reject**；
    * ``status="failed"``：端点数/格式失败。**绝不能**当成「已检查且无问题」，
      调用方必须保留原始线索与失败状态；``failure["kind"]`` 保留原始失败类型
      （``unavailable``／``timeout``／``format``…），便于报告区分「网络挂了」
      和「模型不会答」。
    """
    if not clues:
        return {"status": "ok", "judgements": [], "rejected": [],
                "summary": "没有可复核的候选", "failure": None, "attempts": 0}
    holder: dict = {"attempts": 0}

    def validate(obj):
        # 计数放在 validate 里：_call_json 每次拿到可用结构都会调它
        holder["attempts"] = holder.get("attempts", 0) + 1
        holder["result"] = validate_focus(obj, block, clues)

    try:
        _call_json(complete, build_focus_messages(block, clues,
                                                  evidence_text=evidence_text),
                   stage=stage, validate=validate)
    except (CallFailure, ModelFormatError) as exc:
        return {"status": "failed", "judgements": [], "rejected": [],
                "summary": "", "failure": _failure("focus", stage, exc),
                "attempts": max(1, holder.get("attempts", 0))}
    res = holder["result"]
    do_verify = (verify_upheld if verify_upheld is not None
                 else bool(getattr(complete, "is_remote_http", False)))
    if do_verify and any(j.get("verdict") == "uphold" for j in res["judgements"]):
        res["judgements"] = _defend_focus_upheld(
            complete, block, res["judgements"], evidence_text=evidence_text)
    res["status"] = "ok"
    res["failure"] = None
    res["attempts"] = max(1, holder.get("attempts", 1))
    return res


# ═══════════════════════════════════════════════════════════════════════
# 主入口
# ═══════════════════════════════════════════════════════════════════════
def review(block, *, complete=None, workflow: str = DEFAULT_WORKFLOW,
           runs: int | None = None, aggregate: str = DEFAULT_AGGREGATE,
           reference=None, rubric=None, focus: bool = False) -> dict:
    """评审一个分块，返回可直接 JSON 序列化的结论。

    参数
    ----
    block
        ``{"title": str, "lines": [{"line": int, "text": str}], "evidence": [..]}``；
        行号必须是原文件里的真实行号（分块不要重编号）。
    complete
        ``messages -> str``。``None`` 表示只做结构检查、不调用模型（结果
        ``status="not_run"``，绝不冒充「检查过」）。
    workflow
        ``single`` / ``decompose-then-judge``（默认）/ ``repeat-and-aggregate``
        / ``reflect-and-revise``。
    runs
        独立评审轮数。``single`` 与 ``reflect-and-revise`` 固定为 1；其余默认 2。
    aggregate
        ``mean`` / ``middle`` / ``min`` / ``max`` / ``consistency``（只作用于分数）。
    reference, rubric
        可选的参考解答与评分细则；只作为「另一种可能正确的写法」提供给评审，
        不当作标准答案。
    focus
        ``True`` 时在严格共识之外**追加一次定点复核**（默认 ``False`` 保持原语义，
        供既有 Python API 严格模式使用）。见 :func:`focus_review`。

        追加规则（只有严格共识之外的候选才走复核）：

        * 候选 = 本块**已定位**（真实行号 + 逐字引文）的首审线索，去掉已进共识的；
        * 一次处理本块全部候选，模型可以否定任何一条；
        * 复核成立的条目来源标 ``provenance="focus_review"``，并在
          ``clue_origins`` 里保留首审线索出处；**不伪装成两轮严格一致**
          （``votes=1``、``independent_votes=1``、``agreement="focus"``）；
        * 复核失败（端点/格式）→ 记 failure，候选原样留在 ``pending``，
          ``status`` 降为 ``partial``（绝不报「已检查无错误」）。
    """
    if workflow not in WORKFLOWS:
        raise ValueError("未知工作流 %r（可选：%s）" % (workflow, "、".join(WORKFLOWS)))
    if aggregate not in AGGREGATORS:
        raise ValueError("未知聚合方式 %r（可选：%s）" % (aggregate, "、".join(AGGREGATORS)))
    if runs is None:
        runs = DEFAULT_RUNS
    if isinstance(runs, bool) or not isinstance(runs, int) or not 1 <= runs <= 9:
        raise ValueError("runs 必须是 1–9 的整数，收到 %r" % (runs,))
    if workflow in ("single", "reflect-and-revise"):
        runs = 1

    blk = normalize_block(block)
    body = _body_text(blk)
    ctx_text = _context_text(blk)
    ev_text = _evidence_text(blk)
    ref_text = _reference_text(reference, rubric)
    where, title = _where(blk), blk["title"] or "（无）"

    lanes, failures, trace = [], [], {}
    status = "ok"
    notes = []

    if complete is None:
        status = "not_run"
        notes.append("没有 complete 回调：本块未做任何模型评审")

    def _judge(lane_id, *, system=JUDGE_SYSTEM, user, independent, stage,
               official: bool = True):
        """跑一条评审线。``official=False`` 的线（reflect 初审）只留 trace，
        既不进项级投票，也不参与分数聚合。"""
        try:
            res = _run_judge(complete, blk, lane=lane_id, system=system,
                             user=user, independent=independent, stage=stage)
        except (CallFailure, ModelFormatError) as exc:
            f = _failure(lane_id, stage, exc)
            failures.append(f)
            lanes.append({"id": lane_id, "kind": "judge", "independent": independent,
                          "official": official, "status": "failed",
                          "score": None, "findings": [],
                          "rejected": [], "error": f})
            return None
        res["official"] = official
        lanes.append(res)
        return res

    def _eval_judge_lane(spec: tuple):
        lane_id, system, user, independent, stage, official = spec
        try:
            res = _run_judge(complete, blk, lane=lane_id, system=system,
                             user=user, independent=independent, stage=stage)
            res["official"] = official
            return res, None
        except (CallFailure, ModelFormatError) as exc:
            f = _failure(lane_id, stage, exc)
            err_lane = {"id": lane_id, "kind": "judge", "independent": independent,
                        "official": official, "status": "failed",
                        "score": None, "findings": [],
                        "rejected": [], "error": f}
            return err_lane, f

    def _run_judges_batch(specs: list[tuple]):
        """远端 HTTP 多路 judge 并发执行（按原 lane 顺序写回）；本地/测试保持串行确定性。"""
        if getattr(complete, "is_remote_http", False) and len(specs) > 1:
            from concurrent.futures import ThreadPoolExecutor
            max_w = min(4, len(specs))
            with ThreadPoolExecutor(max_workers=max_w) as pool:
                results = list(pool.map(_eval_judge_lane, specs))
        else:
            results = [_eval_judge_lane(sp) for sp in specs]
        for lane_obj, fail_obj in results:
            if fail_obj is not None:
                failures.append(fail_obj)
            lanes.append(lane_obj)

    if status != "not_run":
        if workflow == "single":
            _judge("judge-1", user=_fill(
                JUDGE_USER, where=where, title=title, context=ctx_text, body=body,
                evidence=ev_text, reference=ref_text, steps=""), independent=False,
                stage="judge")

        elif workflow == "repeat-and-aggregate":
            specs = [
                ("judge-%d" % i, _lane_system(JUDGE_SYSTEM, i, runs),
                 _fill(JUDGE_USER, where=where, title=title, context=ctx_text, body=body,
                       evidence=ev_text, reference=ref_text, steps=""),
                 True, "judge", True)
                for i in range(1, runs + 1)
            ]
            _run_judges_batch(specs)

        elif workflow == "decompose-then-judge":
            steps_text = ""
            try:
                def validate_steps(obj):
                    """拆解的结构校验：只认 ``steps`` 是非空列表。

                    行号**不做硬校验**：拆解只用于给评审做对照（原文才是判据），
                    行号偶尔写偏不影响判定；为它整块记失败，等于让一个辅助阶段
                    卡住主流程。行号偏移改为下方 ``trace`` 里的提示。
                    """
                    steps = obj.get("steps")
                    if not isinstance(steps, list):
                        raise ModelFormatError(
                            "拆解结果缺少 steps 列表（顶层键：%s）"
                            % ("、".join(sorted(obj)[:8]) or "无"))
                    if not steps:
                        raise ModelFormatError("拆解结果 steps 是空列表")

                obj = _call_json(complete, _messages(
                    DECOMPOSE_SYSTEM,
                    _fill(DECOMPOSE_USER, where=where, title=title, body=body,
                          evidence=ev_text)), stage="decompose",
                    validate=validate_steps)
                steps = obj["steps"]
                steps_text = ("\n【推导步骤分解（只用于对照，不是判据；"
                              "原文才是判据）】\n"
                              + json.dumps(steps, ensure_ascii=False, indent=1)[:4000])
                trace["decompose"] = {"status": "ok", "steps": len(steps)}
                real = {x["line"] for x in blk["lines"]}
                off = [i for i, st in enumerate(steps, 1)
                       if not isinstance(st, dict)
                       or _as_int(st.get("line")) not in real]
                if off:
                    trace["decompose"]["lines_outside_block"] = off[:10]
                    notes.append("拆解有 %d 步的行号落在本块之外（只作对照，不影响判定）"
                                 % len(off))
            except (CallFailure, ModelFormatError) as exc:
                f = _failure("decompose", "decompose", exc)
                failures.append(f)
                trace["decompose"] = {"status": "failed", "error": f}
                notes.append("推导步骤分解失败：评审仍按原文进行，但少了一层对照")
            specs = [
                ("judge-%d" % i, _lane_system(JUDGE_SYSTEM, i, runs),
                 _fill(JUDGE_USER, where=where, title=title, context=ctx_text, body=body,
                       evidence=ev_text, reference=ref_text, steps=steps_text),
                 True, "judge", True)
                for i in range(1, runs + 1)
            ]
            _run_judges_batch(specs)

        else:  # reflect-and-revise：终审（FINAL）是唯一正式判定，初审只留 trace
            initial = _judge("initial", user=_fill(
                JUDGE_USER, where=where, title=title, context=ctx_text, body=body,
                evidence=ev_text, reference=ref_text, steps=""),
                independent=False, stage="judge", official=False)
            if initial is not None:
                initial_json = json.dumps(
                    {"score": initial["score"],
                     "findings": [{k: f[k] for k in
                                   ("tex_line", "quote", "category", "reason",
                                    "check", "confidence")}
                                  for f in initial["findings"]],
                     "summary": initial["summary"]}, ensure_ascii=False, indent=1)
                try:
                    def validate_critique(obj):
                        if "judgements" not in obj:
                            raise ModelFormatError(
                                "质疑结果缺少 judgements 列表（顶层键：%s）"
                                % ("、".join(sorted(obj)[:8]) or "无"))
                        if not isinstance(obj["judgements"], list):
                            raise ModelFormatError(
                                "judgements 必须是列表，收到 %s"
                                % type(obj["judgements"]).__name__)

                    obj = _call_json(complete, _messages(
                        CRITIQUE_SYSTEM,
                        _fill(CRITIQUE_USER, where=where, body=body,
                              initial=initial_json, evidence=ev_text)),
                        stage="critique", validate=validate_critique)
                    critique_text = json.dumps(obj, ensure_ascii=False,
                                               indent=1)[:3000]
                    trace["critique"] = {"status": "ok",
                                         "judgements": len(obj["judgements"])}
                except (CallFailure, ModelFormatError) as exc:
                    f = _failure("critique", "critique", exc)
                    failures.append(f)
                    trace["critique"] = {"status": "failed", "error": f}
                    notes.append("质疑阶段失败：终审只按初审与原文复核")
                    critique_text = "（质疑阶段不可用）"
                final = _judge(
                    "reflect", system=FINAL_SYSTEM,
                    user=_fill(FINAL_USER, where=where, title=title, body=body,
                               evidence=ev_text, reference=ref_text,
                               initial=initial_json, critique=critique_text),
                    independent=False, stage="final")
                trace["initial_score"] = initial["score"]
                trace["initial_findings"] = len(initial["findings"])
                if final is not None:
                    trace["final_score"] = final["score"]
                    notes.append("reflect：正式评分与发现只取终审（FINAL），"
                                 "初审仅作 trace，不参与判定")

    # ── 项级判定（只用正式评审线；reflect 初审只留 trace）──────────────
    official_lanes = [ln for ln in lanes if ln.get("official", True)]
    votes = []
    for lane in official_lanes:
        if lane.get("status") != "ok":
            continue
        for f in lane["findings"]:
            votes.append({"lane": lane["id"], "independent": lane["independent"],
                          "finding": f})
    valid_lanes = sum(1 for ln in official_lanes
                      if ln.get("status") == "ok" and ln.get("independent"))
    consensus, pending = aggregate_items(votes, valid_lanes=valid_lanes)

    # 待复核条目也只看正式线：初审被终审推翻的条目不该拿来解释「为什么没通过」
    for lane in official_lanes:
        for rej in lane.get("rejected") or []:
            pending.append({
                "tex_line": rej.get("line"),
                "quote": rej.get("quote") or "",
                "category": rej.get("category") or "",
                "category_label": CATEGORY_LABELS.get(rej.get("category") or "", ""),
                "reason": rej.get("reason") or "",
                "confidence": "low",
                "uncertainty": "条目没有通过结构/引文核验，不能作为依据",
                "votes": 1,
                "independent_votes": 0,
                "lanes": [lane["id"]],
                "status": "pending",
                "confirmed": False,
                "invalid": True,
                "why_pending": "结论没有通过核验，不算证据：%s"
                               % (rej.get("reason") or "结构不合格"),
            })

    ok_lanes = [ln for ln in official_lanes if ln.get("status") == "ok"]

    # ── 定点复核（可选；只处理严格共识之外的已定位线索）────────────────
    # 只在**多轮盲评**工作流里启用：`single` / `reflect-and-revise` 的用途是
    # 诊断「单条评审线能/不能确认什么」，给它们加一层复核会把诊断语义搅浑
    # （既有测试正是这么断言的），也会让「单轮就能确认」的边界失效。
    focus_on = bool(focus) and workflow in FOCUS_WORKFLOWS
    focus_trace = {"enabled": focus_on, "candidates": 0,
                   "upheld": 0, "refused": 0, "promoted": 0,
                   "requested": bool(focus), "workflow": workflow}
    if focus and not focus_on:
        focus_trace["skip_reason"] = (
            "工作流 %s 是诊断用单线评审，不启用定点复核（避免混淆单轮语义）"
            % workflow)
    if focus_on and status != "not_run":
        rejected_all = []
        for lane in official_lanes:
            for rej in lane.get("rejected") or []:
                rejected_all.append({**rej, "lane": lane["id"]})
        clues = collect_clues(blk, consensus=consensus, pending=pending,
                              rejected=rejected_all)
        # 已进共识的条目不需要复核：严格路径已经赢了
        done = {(_as_int(c.get("tex_line")), _norm_ws(c.get("quote")))
                for c in consensus}
        clues = [c for c in clues
                 if (c["tex_line"], _norm_ws(c["quote"])) not in done]
        focus_trace["candidates"] = len(clues)
        if clues:
            res = focus_review(complete, blk, clues, evidence_text=ev_text)
            focus_trace["attempts"] = res.get("attempts", 1)
            focus_trace["summary"] = res.get("summary") or ""
            if res["status"] != "ok":
                # 复核没跑完：保留线索与**原始失败类型**，绝不宣称「已检查无错误」
                fail = dict(res.get("failure") or {})
                fail["stage"] = "focus"
                # 保留原 kind（unavailable/timeout/format/…），否则报告分不清
                # 「网络挂了」和「模型不会答」；只补一个 focus 阶段标记
                fail.setdefault("kind", "focus")
                fail["focus_stage"] = True
                failures.append(fail)
                focus_trace["status"] = "failed"
                focus_trace["failure_kind"] = fail.get("kind")
                notes.append(
                    "定点复核未完成（%s）：%d 条候选仍为待复核，"
                    "本次不能视为已检查" % (fail.get("kind") or "失败", len(clues)))
            else:
                focus_trace["status"] = "ok"
                by_id = {j["id"]: j for j in res["judgements"]}
                upheld = {i: j for i, j in by_id.items()
                          if j.get("verdict") == "uphold"}
                focus_trace["upheld"] = len(upheld)
                focus_trace["refused"] = sum(
                    1 for j in by_id.values() if j.get("verdict") == "reject")
                focus_trace["notes"] = res["summary"]
                survived = []
                for n, clue in enumerate(clues, 1):
                    j = upheld.get(n)
                    if j is None:
                        # 被否定：保留为待复核（附复核给出的否定理由），绝不「洗白」
                        refuse = by_id.get(n) or {}
                        for p in pending:
                            if (_as_int(p.get("tex_line")) == clue["tex_line"]
                                    and _norm_ws(p.get("quote"))
                                    == _norm_ws(clue["quote"])):
                                p["focus_verdict"] = "reject"
                                p["focus_why"] = refuse.get("why") or ""
                                break
                        continue
                    survived.append(_focus_item(j, clue))
                    focus_trace["promoted"] += 1
                # 复核成立的条目从 pending 移出（同键），避免同一问题重复出现
                moved = {(it["tex_line"], _norm_ws(it.get("quote")))
                         for it in survived}
                # 归因到邻近根因时，pending 里可能留着另一行的旧条目
                for it in survived:
                    moved.add((it.get("clue_tex_line"), _norm_ws(it.get("quote"))))
                pending = [p for p in pending
                           if (_as_int(p.get("tex_line")),
                               _norm_ws(p.get("quote"))) not in moved]
                consensus.extend(survived)
                if survived:
                    notes.append("定点复核追加 %d 条问题（来源标 focus_review，"
                                 "不是两轮严格一致）" % len(survived))

    if status != "not_run":
        if not ok_lanes:
            status = "failed"
        elif failures:
            status = "partial"
        else:
            status = "ok"
    if workflow == "reflect-and-revise":
        notes.append("reflect 工作流只有一条评审线：终审与初审同源，不构成独立共识")

    per_run = [ln.get("score") for ln in ok_lanes]
    value = reduce_scores(per_run, aggregate) if status != "not_run" else None

    return {
        "schema": SCHEMA,
        "workflow": workflow,
        "runs": runs,
        "aggregate": aggregate,
        "status": status,
        "checked": status == "ok",
        "block": {"title": blk["title"],
                  "line_start": blk["lines"][0]["line"],
                  "line_end": blk["lines"][-1]["line"],
                  "lines": len(blk["lines"]),
                  "evidence": len(blk["evidence"])},
        "score": {"aggregate": aggregate, "value": value,
                  "per_run": per_run, "n_valid": len(ok_lanes),
                  "n_failed": len(failures),
                  "advisory": True},
        "lanes": lanes,
        "items": consensus + pending,
        "consensus": consensus,
        "pending": pending,
        "failures": failures,
        "trace": trace,
        "focus": focus_trace,
        "coverage": {
            "independent_lanes": valid_lanes,
            "blind_judges": workflow in ("decompose-then-judge",
                                         "repeat-and-aggregate") and runs >= 2,
            "decomposed": "decompose" in trace,
            "score_is_advisory": True,
            "notes": notes,
        },
    }


# ═══════════════════════════════════════════════════════════════════════
# OpenAI 兼容适配器（可选；核心不依赖它）
# ═══════════════════════════════════════════════════════════════════════
def resolve_endpoint(api: str = "shared", model: str | None = None,
                     api_key: str | None = None) -> dict:
    """解析端点：``shared`` 读 ``steps/03_ocr/api_config.json``（含环境变量覆盖）。

    密钥来源优先级：``api_key`` 参数 → 共享配置 → ``TIER2_API_KEY`` 环境变量。
    环境变量这条路是给 ``run.sh`` 用的：它不把密钥放命令行（``ps`` 可见），
    ``--api-key`` 只留给直接调 CLI 的场景。

    返回 ``{"base_url","model","api_key"}``。**不打印密钥**；配不上时抛
    :class:`Unavailable`，调用方据此报「审阅不可用」而不是崩溃。
    """
    from pathlib import Path
    base, key = api, api_key
    mdl = model
    if api in ("", None, "shared"):
        ocr = Path(__file__).resolve().parents[1] / "03_ocr"
        import sys
        if str(ocr) not in sys.path:
            sys.path.insert(0, str(ocr))
        try:
            from api_base import load_api_config
            cfg = load_api_config(require_key=False)
        except Exception as exc:                        # noqa: BLE001
            raise Unavailable("读不到共享 API 配置：%s: %s"
                              % (type(exc).__name__, str(exc)[:200])) from exc
        base = str(cfg.get("base_url") or "")
        key = key or str(cfg.get("api_key") or "")
        mdl = mdl or str(cfg.get("model") or "")
    if not key:
        # run.sh 不把密钥写进 argv；显式端点这里补一次环境变量
        key = os.environ.get("TIER2_API_KEY") or ""
    if not base:
        raise Unavailable("没有可用的审阅端点（--api shared 无配置且未显式指定）")
    if not mdl:
        raise Unavailable("没有可用的审阅模型（--model 未指定，共享配置里也没有）")
    return {"base_url": str(base).rstrip("/"), "model": str(mdl),
            "api_key": key or None, "has_key": bool(key)}


def openai_complete(base_url: str, model: str, *, api_key: str | None = None,
                    timeout: float = 90.0, max_tokens: int = 2400,
                    temperature: float = DEFAULT_TEMPERATURE,
                    stage: str = "6/7 内容校验",
                    retries: int = 3, retry_wait: float = 2.0,
                    recorder=None, json_mode: str = "auto"):
    """做一个 ``complete`` 回调：OpenAI 兼容 ``/chat/completions``。

    * 只用标准库 ``urllib``，不引第三方依赖；
    * 限定 ``timeout`` 与 ``max_tokens``，响应体也限长；
    * 503（本地模型加载中）与连接被拒**有限次**重试，其余错误直接报；
    * 任何时候都不打印/不抛出密钥；
    * 用量记账复用 ``steps/03_ocr/api_base.record_api_usage``（有就记，没有就算）。

    ``json_mode``：``auto``（提示里出现 json 就带 ``response_format=json_object``，
    端点回 400 说它不支持就自动退回）／``off``／``unsupported``（不发）。

    返回的回调带三个给「有界纠正重试」用的属性：``last_finish_reason``（最近一次
    调用的结束原因）、``max_tokens`` / ``widen_budget()``（单次调用期间临时放宽
    预算，用完由调用方还原）。
    """
    url = str(base_url).rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key

    def _record(usage: dict, *, latency_ms: int, status: str,
                http_status: int | None, error: str) -> None:
        nonlocal recorder
        if recorder is None:
            recorder = _default_recorder()
        if recorder is None:
            return
        try:
            recorder(base_url=base_url, model=model, usage=usage, stage=stage,
                     latency_ms=latency_ms, status=status,
                     http_status=http_status, error=error,
                     has_api_key=bool(api_key))
        except Exception:                                # noqa: BLE001
            pass

    #: 端点是否认 ``response_format``：``auto`` 先试，回 400 就降为 ``unsupported``
    #: 并整轮不再发。用可变容器而不是 nonlocal，是为了让 ``complete`` 能写回。
    json_state = {"mode": json_mode}
    _tls = threading.local()
    _base_max_tokens = int(max_tokens)

    def complete(messages) -> str:
        if not isinstance(messages, (list, tuple)) or not messages:
            raise CallFailure("messages 必须是非空列表", kind="program")
        payload = {
            "model": model,
            "messages": [dict(m) for m in messages],
            "max_tokens": int(getattr(_tls, "max_tokens", _base_max_tokens)),
            "temperature": float(temperature),
            "stream": False,
        }
        if api_key:
            # 云端推理模型：关思考，否则 completion 预算会被思维链吃光
            payload["thinking"] = {"type": "disabled"}
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        # JSON 模式：只在本条提示确实要求 JSON 时开，端点不认就记下来不再重试
        want_json = (json_state["mode"] != "off"
                     and any("json" in str(m.get("content") or "").lower()
                             for m in payload["messages"]))
        if want_json and json_state["mode"] != "unsupported":
            payload["response_format"] = {"type": "json_object"}
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        last_error = ""
        for attempt in range(1, max(1, retries) + 1):
            req = urllib.request.Request(url, data=body, headers=headers)
            t0 = time.monotonic()
            try:
                host = (urllib.parse.urlparse(url).hostname or "").lower()
                if host in ("127.0.0.1", "localhost", "::1"):
                    _open = urllib.request.build_opener(urllib.request.ProxyHandler({})).open
                else:
                    _open = urllib.request.urlopen
                with _open(req, timeout=timeout) as resp:
                    raw = resp.read(4 << 20).decode("utf-8", "replace")
                latency = int((time.monotonic() - t0) * 1000)
            except urllib.error.HTTPError as exc:
                latency = int((time.monotonic() - t0) * 1000)
                text = ""
                try:
                    text = exc.read(2000).decode("utf-8", "replace")
                except Exception:                        # noqa: BLE001
                    pass
                _record({}, latency_ms=latency, status="error",
                        http_status=exc.code, error="HTTP %s" % exc.code)
                if (exc.code == 400 and "response_format" in payload
                        and "response_format" in text.lower()):
                    # 端点不支持 JSON 模式：去掉再试一次，之后整轮都不再发
                    json_state["mode"] = "unsupported"
                    payload.pop("response_format", None)
                    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                    last_error = "端点不支持 response_format"
                    continue
                if exc.code in (429, 500, 502, 503, 504) and attempt < retries:
                    time.sleep(retry_wait * attempt)
                    last_error = "HTTP %s" % exc.code
                    continue
                raise Unavailable("审阅端点返回 HTTP %s：%s"
                                  % (exc.code, text[:200])) from exc
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
                latency = int((time.monotonic() - t0) * 1000)
                _record({}, latency_ms=latency, status="error",
                        http_status=None, error=type(exc).__name__)
                if attempt < retries:
                    time.sleep(retry_wait * attempt)
                    last_error = "%s: %s" % (type(exc).__name__, str(exc)[:160])
                    continue
                raise Unavailable("审阅端点连不上：%s" % last_error) from exc
            try:
                doc = json.loads(raw)
            except ValueError as exc:
                raise ModelFormatError("端点返回的不是 JSON：%s" % raw[:200]) from exc
            choices = doc.get("choices") if isinstance(doc, dict) else None
            if not isinstance(choices, list) or not choices:
                raise ModelFormatError("响应缺少 choices：%s" % raw[:200])
            message = choices[0].get("message") or {}
            text = message.get("content")
            # 适配器如实报告结束原因：``length`` 就是被预算截断，内核据此纠正重试
            _tls.last_finish_reason = str(
                choices[0].get("finish_reason") or "")
            if not isinstance(text, str) or not text.strip():
                raise ModelFormatError("响应正文为空（finish_reason=%r）"
                                       % (choices[0].get("finish_reason"),))
            usage = doc.get("usage") if isinstance(doc.get("usage"), dict) else {}
            _record(usage, latency_ms=latency, status="ok",
                    http_status=200, error="")
            return text
        raise Unavailable("审阅端点重试 %d 次仍失败：%s" % (retries, last_error))

    # 内核做「有界纠正重试」时用这两个钩子：只在单次调用期间放宽预算，之后还原。
    # 用 thread-local 保存每线程的 max_tokens / last_finish_reason，避免并发块互相覆盖。
    _budget_cap = max(_base_max_tokens * 3, 4096)
    _host = (urllib.parse.urlparse(url).hostname or "").lower()
    _is_remote = _host not in ("", "127.0.0.1", "localhost", "::1")

    class _OpenAIComplete:
        budget_cap = _budget_cap
        is_remote_http = _is_remote

        @property
        def max_tokens(self) -> int:
            return int(getattr(_tls, "max_tokens", _base_max_tokens))

        @max_tokens.setter
        def max_tokens(self, val: int) -> None:
            _tls.max_tokens = int(val)

        @property
        def last_finish_reason(self) -> str:
            return str(getattr(_tls, "last_finish_reason", ""))

        @last_finish_reason.setter
        def last_finish_reason(self, val: str) -> None:
            _tls.last_finish_reason = str(val)

        def widen_budget(self, factor: float = 1.8) -> int:
            cur = self.max_tokens
            nxt = min(self.budget_cap, max(cur + 400, int(cur * factor)))
            self.max_tokens = nxt
            return nxt

        def __call__(self, messages) -> str:
            return complete(messages)

    return _OpenAIComplete()


def _default_recorder():
    """复用 03_ocr 的用量记账；拿不到就返回 ``None``（不影响评审）。"""
    import sys
    from pathlib import Path
    ocr = Path(__file__).resolve().parents[1] / "03_ocr"
    if str(ocr) not in sys.path:
        sys.path.insert(0, str(ocr))
    try:
        from api_base import record_api_usage
    except Exception:                                    # noqa: BLE001
        return None
    return record_api_usage


def describe() -> dict:
    """一行自检用的能力清单（CLI ``--describe`` 与文档共用）。"""
    return {
        "schema": SCHEMA,
        "workflows": list(WORKFLOWS),
        "aggregators": list(AGGREGATORS),
        "categories": list(CATEGORIES),
        "rewritable_categories": sorted(REWRITABLE_CATEGORIES),
        "defaults": {"workflow": DEFAULT_WORKFLOW, "runs": DEFAULT_RUNS,
                     "aggregate": DEFAULT_AGGREGATE,
                     "temperature": DEFAULT_TEMPERATURE},
        "generated_at": _dt.datetime.now().astimezone().isoformat(timespec="seconds"),
    }


def block_digest(block) -> str:
    """分块内容指纹（缓存/报告里标明「评审的是哪段原文」）。"""
    blk = normalize_block(block)
    h = hashlib.sha256()
    for item in blk["lines"]:
        h.update(("%d\t%s\n" % (item["line"], item["text"])).encode("utf-8"))
    return h.hexdigest()
