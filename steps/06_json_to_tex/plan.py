r"""plan.py —— ⑥ 写稿前先「通读全课、重新分节」。

为什么要有这一步
================
⑤ 的分节是「一块板页 = 一节」，按板页开写时间排序。真实课堂有两块黑板
交替写（data/1：左板 b00、右板 b01），于是：

- 一个证明被拆成好几节：data/1 的「Cauchy 准则」证明落在 b00e00_s01、
  b01e01_s01、b01e01_s02 三块板上，成了第 8、7、10 节（7、10 两节标题是
  「即 m a m a n +」「由 的任意性 n a n」这种碎片）；
- 节的时间窗大面积重叠（第 5 节 1356–2458s 横跨 6 节）；
- ⑥ 逐节独立写，同一个定义写两三遍，标题重复（旧稿 10 节里「Cauchy 准则」×3）。

这一步让模型**通读整课**（全部板书行 + 全部讲话），按教学逻辑给出提纲：
每节一个标题、从哪句讲话开始、包含哪些板书行。代码负责全部校验与时间：

- **讲话按时间线性切分**：讲课是线性的，一节 = 一段连续的讲话
  （本节 start_unit 到下一节 start_unit 之前），模型只挑切点；
- **板书行按逻辑归节**：两块板来回写，板书不线性，由模型指派；
  每行恰好进一节，模型漏掉的按时间归到讲话覆盖它的那一节；
- 模型只给 id，不写秒数（与 ⑤ 同一条原则）；
- 任何一步不合格（调用失败、JSON 坏、id 全不认识）→ 原样退回 ⑤ 的分节。

产物是一份**同构的 fuse 文档**（sections 换掉，块原样搬），所以下游
enrich_tier1 / 逐节写稿 / 时间戳装配一行都不用改。
"""
from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
from typing import Any, Callable

PLAN_SYSTEM = (
    "你是大学数学课的讲义编辑。你会拿到一整节课的板书（按黑板分组、每行带编号）"
    "和老师讲话的逐句转写（每句带编号与时间）。你的任务是**按教学逻辑重新分节**，"
    "只输出 JSON，不要任何解释。")

PLAN_USER = """下面是一整节课的材料。板书由 OCR 得到、讲话由语音识别得到，都可能有错字。
老师在两块（或多块）黑板之间来回写，所以**板书的顺序不等于讲课顺序**：
同一个证明可能前半在一块板、后半在另一块板；一块板上也可能先后写了两个不相关的内容。

请按**讲课的逻辑顺序**把这节课分成若干节（通常 4~10 节，每节是一个完整的知识点：
一个定义、一个定理连同它的证明、一组例子……），给出：

- `title`：节标题，≤14 个字，概括数学内容（如「Cauchy 列的定义」「Cauchy 收敛准则的证明」），
  不要用板书碎片当标题；
- `start_unit`：这一节从哪句讲话开始（讲话编号，如 "u0042"）。各节按讲课先后排列，
  `start_unit` 严格递增；第一节从第一句讲话开始。开场闲聊、点名、课间等**并入相邻的节**，不单独成节；
- `lines`：属于这一节的板书行编号（如 "B003L002"），按这一节内容的逻辑顺序排列。

硬性要求：
1. **每一行板书恰好出现在一节里**，不能遗漏、不能重复。
2. 同一个定理/命题的陈述和证明放在同一节，哪怕写在不同的黑板上；
   证明的续写（「由 ε 的任意性……」「即……」这类接续行）跟它所属的证明放一起。
3. 板书行放进**讲话里正在讲它的那一节**。
4. 不要为了凑数切太碎：一个知识点只占一节。
5. 黑板擦了一半时，旧字会在下一块板上再出现一次。**与另一行内容重复**的行放进 `drop`，
   不要分进任何一节（只限重复行；内容独一无二的行一律要分进某一节）。

另给 `lecture_title`：本讲的标题，优先用板书上写的（如「Lecture 8 Cauchy 准则」），≤20 字。

只输出如下 JSON：
{"lecture_title": "...",
 "sections": [{"title": "...", "start_unit": "u0001", "lines": ["B001L001", "..."]}, ...],
 "drop": ["B004L007"]}

【板书】（共 {n_lines} 行，{n_boards} 块板）
{board}

【讲话】（共 {n_units} 句）
{speech}
"""

_UNIT_RE = re.compile(r"u\d+")


def _fmt_clock(t: Any) -> str:
    if not isinstance(t, (int, float)):
        return "--:--"
    s = int(round(float(t)))
    return "%02d:%02d" % divmod(s, 60)


def _line_id(src: str) -> str:
    return src.split(":", 1)[1] if src.startswith("ocr:") else src


def _unit_id(src: str) -> str:
    return src.split(":", 1)[1] if src.startswith("asr:") else src


def collect(fuse: dict) -> tuple[list[dict], list[dict], list[dict]]:
    """把 fuse 的块拆成 (板书块, 讲话块, 图块)，各自带上排序键。

    板书块的 id 取 ``src``（``ocr:B001L001`` → ``B001L001``）；⑤ 的 LLM 偶尔
    把几行合成一块（``sources`` 多个），仍以 ``src`` 为这一块的 id。
    """
    board: list[dict] = []
    speech: list[dict] = []
    figures: list[dict] = []
    seen: set[str] = set()
    for sec in fuse.get("sections") or []:
        for b in sec.get("blocks") or []:
            if not isinstance(b, dict):
                continue
            kind = str(b.get("kind") or "")
            src = str(b.get("src") or "")
            if b.get("reference_only") or src.startswith("math:"):
                continue
            if kind == "figure":
                figures.append(b)
                continue
            if kind == "speech" or src.startswith("asr:"):
                speech.append(b)
                continue
            key = src or "blk%d" % len(board)
            if key in seen:            # 同一来源被两节各搬一份时只留一份
                continue
            seen.add(key)
            board.append(b)
    speech.sort(key=lambda b: (b.get("t") if isinstance(b.get("t"), (int, float))
                               else float("inf")))
    return board, speech, figures


_MATH_SIG_RE = re.compile(
    r"(?:\\(?:neq|ne|leq|le|geq|ge|subset|subseteq|supset|supseteq|in|notin|"
    r"to|rightarrow|Rightarrow|Leftarrow|iff|equiv|approx|sim|pm|mp|mid|nmid|times|cdot)\b"
    r"|[+\-=<>]|_\{[^}]*\}|_[A-Za-z0-9]|\^\{[^}]*\}|\^[A-Za-z0-9]|\d+(?:\.\d+)?)"
)


def _exact_norm(text: Any) -> str:
    """保留全部数学符号与正负号/上下标/关系符，只规整空白。"""
    return re.sub(r"\s+", " ", str(text or "").strip())


def _math_signature(text: Any) -> tuple[str, ...]:
    """抽取对数学等价性敏感的符号签名：正负号、关系符、上下标、指数与数字系数。

    两行只要签名不同（例如仅差一个负号、指数、下标或关系符），一律不得判为近似重复。
    """
    toks = _MATH_SIG_RE.findall(str(text or ""))
    out: list[str] = []
    for tok in toks:
        if tok.startswith(("_{", "^{")) and tok.endswith("}") and len(tok) == 4:
            tok = tok[0] + tok[2]
        out.append(tok)
    return tuple(out)


def _board_group(board_name: Any) -> str:
    stem = str(board_name or "").rsplit("/", 1)[-1].rsplit(".", 1)[0]
    return re.sub(r"_s\d+$", "", stem)


def _is_new_writing(block: dict) -> bool:
    return any(
        isinstance(h, dict) and h.get("writing") == "new"
        for h in (block.get("teaching") or {}).values()
    )


def _within_dedup_window(a: dict, b: dict, window_sec: float = 180.0) -> bool:
    ga, gb = _board_group(a.get("board")), _board_group(b.get("board"))
    if ga and gb and ga == gb:
        return True
    ta, tb = a.get("t"), b.get("t")
    if isinstance(ta, (int, float)) and isinstance(tb, (int, float)):
        return abs(ta - tb) <= window_sec
    return False


def _is_safe_duplicate(cand: dict, kept: dict, *, window_sec: float = 180.0) -> bool:
    """判断 cand 是否是 kept 的安全重复行（不误删仅差负号/指数/下标/关系符的公式，
    不误删教师后续新写/更正的板书）。"""
    if _is_new_writing(cand):
        return False
    c_exact = _exact_norm(cand.get("text"))
    k_exact = _exact_norm(kept.get("text"))
    if not c_exact or not k_exact:
        return False
    if c_exact == k_exact:
        return _within_dedup_window(cand, kept, window_sec=window_sec) or len(c_exact) >= DUP_MIN_CHARS
    if not _within_dedup_window(cand, kept, window_sec=window_sec):
        return False
    if _math_signature(c_exact) != _math_signature(k_exact):
        return False
    return _similar(_fingerprint(c_exact), _fingerprint(k_exact))


def build_prompt(board: list[dict], speech: list[dict], *, legacy_dedup: bool = False) -> str:
    groups: dict[str, list[dict]] = {}
    seen_exact_large: set[str] = set()
    large = (not legacy_dedup) and len(board) > 500
    for b in board:
        if large:
            ex = _exact_norm(b.get("text"))
            if ex and ex in seen_exact_large and not _is_new_writing(b):
                continue
            if ex:
                seen_exact_large.add(ex)
        groups.setdefault(str(b.get("board") or "（未知板）"), []).append(b)
    rows: list[str] = []
    for name, bl in groups.items():
        ts = [b["t"] for b in bl if isinstance(b.get("t"), (int, float))]
        span = ("，约 %s–%s" % (_fmt_clock(min(ts)), _fmt_clock(max(ts)))) if ts else ""
        stem = name.rsplit("/", 1)[-1].rsplit(".", 1)[0]
        rows.append("板 %s%s" % (stem, span))
        for b in bl:
            text = re.sub(r"\s*\n\s*", " / ", str(b.get("text") or "").strip())
            slides = {h["slide"] for h in (b.get("teaching") or {}).values() if h.get("slide")}
            if slides:
                text = "〔关联课件，优先与该页合讲：" + "、".join(sorted(slides)) + "〕" + text
            elif any(h.get("mode") == "ppt" for h in (b.get("teaching") or {}).values()):
                text = "〔课件 " + str(b.get("board") or "") + "〕" + text
            rows.append("  %s  %s" % (_line_id(str(b.get("src") or "")), text))
    sp = []
    for b in speech:
        sp.append("%s [%s] %s" % (_unit_id(str(b.get("src") or "")),
                                  _fmt_clock(b.get("t")),
                                  str(b.get("text") or "").strip()))
    prompt = (PLAN_USER.replace("{n_lines}", str(len(board)))
            .replace("{n_boards}", str(len(groups)))
            .replace("{board}", "\n".join(rows))
            .replace("{n_units}", str(len(speech)))
            .replace("{speech}", "\n".join(sp)))
    if len(board) > 500:
        prompt += (
            "\n本次材料较长，每节 lines 只列 1~8 条最具代表性的板书行编号。"
            "其余板书由代码按时间补齐并做安全去重，不会丢弃有效内容。请不要逐行枚举所有编号，"
            "不要输出 drop 列表。重点给出完整的 lecture_title、sections、title 和 start_unit。"
        )
    return prompt


def _fingerprint(text: Any) -> str:
    """比较用的骨架：去掉 TeX 命令、定界符、空白与标点，只留字与字母数字。"""
    t = re.sub(r"\\[a-zA-Z]+", "", str(text or ""))
    return re.sub(r"[^0-9A-Za-z\u4e00-\u9fff]", "", t)


DUP_SIMILARITY = 0.6     # data/1 的两行擦除残留与原行分别是 0.9x / 0.7x
DUP_MIN_CHARS = 6        # 太短的行（「证：」「Lecture 8」）不算重复，宁可保留


def _similar(a: str, b: str) -> bool:
    if len(a) < DUP_MIN_CHARS or len(b) < DUP_MIN_CHARS:
        return False
    return SequenceMatcher(None, a, b).ratio() >= DUP_SIMILARITY


def parse_json(text: str) -> Any:
    text = (text or "").strip()
    text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text)
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return None
        try:
            return json.loads(m.group(0))
        except json.JSONDecodeError:
            return None


def validate(raw: Any, board: list[dict], speech: list[dict],
             *, legacy_dedup: bool = False
             ) -> tuple[list[dict] | None, list[dict]]:
    """模型提纲 → 规范化的节表 [{title, start_idx, lines:[board idx]}]。

    返回 (None, warnings) 表示提纲不可用，调用方应退回 ⑤ 的分节。
    """
    warnings: list[dict] = []
    secs = (raw or {}).get("sections") if isinstance(raw, dict) else None
    if not isinstance(secs, list) or not secs:
        return None, [{"level": "warn", "code": "plan_unparsable",
                       "detail": "模型没有给出 sections 列表"}]
    line_idx = {_line_id(str(b.get("src") or "")): i for i, b in enumerate(board)}
    unit_idx = {_unit_id(str(b.get("src") or "")): i for i, b in enumerate(speech)}

    # 小模型（本地 Qwen3-8B）会把提示里的例子/第一节的行表原样抄给每一节：
    # 两节以上行表完全相同 → 行分配不可信，全部作废，按时间补（见下方 missing）
    lists = [tuple(str(x).strip() for x in (s.get("lines") or []))
             for s in secs if isinstance(s, dict)]
    copied = any(lst and lists.count(lst) >= 2 for lst in lists)
    if copied:
        warnings.append({"level": "warn", "code": "plan_copied_lines",
                         "detail": "多节给了完全相同的板书行表（模型在抄），改按时间分配"})
    plan: list[dict] = []
    used: set[int] = set()
    for k, s in enumerate(secs, 1):
        if not isinstance(s, dict):
            continue
        title = re.sub(r"\s+", " ", str(s.get("title") or "")).strip()[:24]
        su = str(s.get("start_unit") or "").strip()
        m = _UNIT_RE.search(su)
        start = unit_idx.get(m.group(0)) if m else None
        if start is None and speech:
            warnings.append({"level": "warn", "code": "plan_bad_start_unit",
                             "detail": "第 %d 节 start_unit=%r 不认识" % (k, su)})
        lines: list[int] = []
        for lid in ([] if copied else (s.get("lines") or [])):
            i = line_idx.get(str(lid).strip())
            if i is None:
                warnings.append({"level": "warn", "code": "plan_unknown_line",
                                 "detail": "第 %d 节引用了不存在的板书行 %r" % (k, lid)})
                continue
            if i in used:
                warnings.append({"level": "info", "code": "plan_duplicate_line",
                                 "detail": "板书行 %s 被分进多节，只留第一次" % lid})
                continue
            used.add(i)
            lines.append(i)
        plan.append({"title": title, "start_idx": start, "lines": lines})

    if speech:
        # 起点不认识的节：并进前一节（它的板书行跟着走）
        merged: list[dict] = []
        for p in plan:
            if p["start_idx"] is None:
                if merged:
                    merged[-1]["lines"].extend(p["lines"])
                    continue
                p["start_idx"] = 0
            merged.append(p)
        plan = merged
        plan.sort(key=lambda p: p["start_idx"])
        # 同一起点的节合并（模型偶尔给两节同一个 start_unit）
        dedup: list[dict] = []
        for p in plan:
            if dedup and dedup[-1]["start_idx"] == p["start_idx"]:
                dedup[-1]["lines"].extend(p["lines"])
                warnings.append({"level": "info", "code": "plan_same_start",
                                 "detail": "「%s」与「%s」起点相同，已合并"
                                           % (dedup[-1]["title"], p["title"])})
                continue
            dedup.append(p)
        n_raw = len(plan)
        plan = dedup
        plan[0]["start_idx"] = 0
        # 塌缩：一半以上的节起点相同被并掉，或一节吃掉六成以上的讲话 → 不如 ⑤ 的分节。
        # data/1 断网实测：4 节里 3 节 start_unit 都是 u0042，并完只剩 2 节，
        # 第 2 节 40 分钟、0 行板书，成稿 2 页。
        if len(plan) >= 1 and len(speech) >= 50:
            bounds = [p["start_idx"] for p in plan] + [len(speech)]
            biggest = max(b - a for a, b in zip(bounds, bounds[1:])) / len(speech)
            if (n_raw >= 3 and n_raw - len(plan) >= n_raw / 2) or (
                    len(plan) >= 1 and biggest > 0.6 and n_raw >= 2):
                return None, warnings + [{
                    "level": "warn", "code": "plan_collapsed",
                    "detail": "提纲塌缩（%d 节 → %d 节，最大一节占讲话 %.0f%%）"
                              % (n_raw, len(plan), 100 * biggest)}]
    if not plan:
        return None, warnings + [{"level": "warn", "code": "plan_empty",
                                  "detail": "提纲校验后为空"}]
    if not used and not copied:
        return None, warnings + [{"level": "warn", "code": "plan_no_lines",
                                  "detail": "提纲没有引用任何认得的板书行"}]

    # 模型没分进任何一节的行（包括大讲次只列代表行时的其余板书）：
    # 1. 绝不在 len(board) > 500 时关闭去重（曾导致 11-26 1244 行板书无去重回灌）；
    # 2. 使用 O(N) 精确指纹哈希 + 同板/时间窗（180s）内数学签名一致的近似去重；
    # 3. 严禁误删仅差负号、指数、下标、关系符的公式，且始终保留教师后续新写/更正的板书。
    if legacy_dedup:
        kept_fp = [] if len(board) > 500 else [
            (_fingerprint(board[i].get("text")), i) for i in used
        ]
        missing = []
        dropped = []
        for i in range(len(board)):
            if i in used:
                continue
            fp = _fingerprint(board[i].get("text"))
            twin = next((j for f, j in kept_fp if _similar(fp, f)), None)
            if twin is not None and not _is_new_writing(board[i]):
                dropped.append({"line": board[i].get("src"), "twin": board[twin].get("src")})
            else:
                missing.append(i)
    else:
        kept_exact: dict[str, int] = {}
        kept_by_group: dict[str, list[int]] = {}
        kept_recent: list[int] = []

        def _register_kept(idx: int) -> None:
            blk = board[idx]
            ex = _exact_norm(blk.get("text"))
            if ex and ex not in kept_exact:
                kept_exact[ex] = idx
            grp = _board_group(blk.get("board"))
            if grp:
                kept_by_group.setdefault(grp, []).append(idx)
            kept_recent.append(idx)

        for i in sorted(used):
            _register_kept(i)

        def _find_twin(idx: int) -> int | None:
            cand = board[idx]
            if _is_new_writing(cand):
                return None
            ex = _exact_norm(cand.get("text"))
            if ex and ex in kept_exact:
                j = kept_exact[ex]
                if _is_safe_duplicate(cand, board[j]):
                    return j
            grp = _board_group(cand.get("board"))
            cands_to_check: list[int] = []
            if grp and grp in kept_by_group:
                cands_to_check.extend(kept_by_group[grp][-40:])
            t_c = cand.get("t")
            if isinstance(t_c, (int, float)):
                for j in reversed(kept_recent[-80:]):
                    t_j = board[j].get("t")
                    if isinstance(t_j, (int, float)) and abs(t_c - t_j) <= 180.0:
                        cands_to_check.append(j)
            else:
                cands_to_check.extend(kept_recent[-40:])
            seen_j: set[int] = set()
            for j in cands_to_check:
                if j in seen_j:
                    continue
                seen_j.add(j)
                if _is_safe_duplicate(cand, board[j]):
                    return j
            return None

        missing = []
        dropped = []
        for i in range(len(board)):
            if i in used:
                continue
            twin = _find_twin(i)
            if twin is not None:
                dropped.append({"line": board[i].get("src"), "twin": board[twin].get("src")})
            else:
                missing.append(i)
                _register_kept(i)
    if dropped:
        warnings.append({"level": "info", "code": "plan_dropped_duplicates",
                         "detail": "丢掉 %d 行重复板书（与已收录的行几乎相同）" % len(dropped),
                         "lines": dropped})
    if missing:
        warnings.append({"level": "warn", "code": "plan_missing_lines",
                         "detail": "模型漏了 %d 行板书，按时间补进对应的节" % len(missing)})
        starts = [(speech[p["start_idx"]].get("t") if speech else None) for p in plan]
        owner_of: dict[int, int] = {}
        for p_i, p in enumerate(plan):
            for i in p["lines"]:
                owner_of[i] = p_i
        for i in missing:
            t = board[i].get("t")
            p_i = None
            if isinstance(t, (int, float)):
                p_i = 0
                for j, st in enumerate(starts):
                    if isinstance(st, (int, float)) and st <= t:
                        p_i = j
            if p_i is None:
                prev = [owner_of[j] for j in range(i - 1, -1, -1)
                        if j in owner_of and board[j].get("board") == board[i].get("board")]
                p_i = prev[0] if prev else len(plan) - 1
            plan[p_i]["lines"].append(i)
            owner_of[i] = p_i
    return plan, warnings


def apply(fuse: dict, plan: list[dict], board: list[dict], speech: list[dict],
          figures: list[dict]) -> dict:
    """按提纲重排出一份同构的 fuse 文档（块原样搬，不改文本、不改时间）。"""
    out_secs: list[dict] = []
    n = len(plan)
    for k, p in enumerate(plan):
        lo = p["start_idx"] if speech else 0
        hi = plan[k + 1]["start_idx"] if (speech and k + 1 < n) else len(speech)
        sp = speech[lo:hi] if speech else []
        blocks = [board[i] for i in p["lines"]] + sp
        ts: list[float] = []
        for b in sp or blocks:
            span = b.get("t_span") or [b.get("t"), b.get("t")]
            ts += [x for x in span if isinstance(x, (int, float))]
        out_secs.append({
            "id": k + 1,
            "title": p["title"] or "第 %d 节" % (k + 1),
            "title_evidence": {"sources": ["plan"]},
            "t_start": min(ts) if ts else None,
            "t_end": max(ts) if ts else None,
            "boards": sorted({str(b.get("board")) for b in blocks if b.get("board")}),
            "blocks": blocks,
            "planned": True,
        })
    # 图：④b 找到了所配板书行（⑤ 记成 anchor_src）→ 跟着那一行走，紧排在它后面；
    # 否则放进时间覆盖它的那一节（⑤ 已按 ASR 证据定了时间）
    for g in figures:
        anchor = g.get("anchor_src")
        placed = False
        for s in out_secs if anchor else []:
            for j, b in enumerate(s["blocks"]):
                if b.get("kind") != "speech" and b.get("src") == anchor:
                    s["blocks"].insert(j + 1, g)
                    placed = True
                    break
            if placed:
                break
        if placed:
            continue
        t = g.get("t")
        idx = len(out_secs) - 1
        if isinstance(t, (int, float)):
            for j, s in enumerate(out_secs):
                if isinstance(s["t_start"], (int, float)) and s["t_start"] <= t:
                    idx = j
        out_secs[idx]["blocks"].append(g)
    # 复核过的公式始终跟着原图，不进入模型的分节提示。
    verified = {}
    for sec in fuse["sections"]:
        for b in sec.get("blocks", []):
            if str(b.get("src")).startswith("math:"):
                verified.setdefault(b.get("board"), []).append(b)
    for sec in out_secs:
        blocks = []
        for b in sec["blocks"]:
            if b.get("kind") == "figure":
                blocks.extend(verified.pop(b.get("image"), []))
            blocks.append(b)
        sec["blocks"] = blocks
    doc = dict(fuse)
    doc["sections"] = out_secs
    meta = dict(fuse.get("meta") or {})
    meta["planned_from"] = len(fuse.get("sections") or [])
    doc["meta"] = meta
    return doc


def _drop_ocr_counting_loops(board: list[dict], *, min_run: int = 10) -> tuple[list[dict], int]:
    """过滤单块板上连续 >=min_run 行纯递增值整数的 OCR 计数死循环幻觉（如 11-26 b11e00_s13 的 17..740）。

    绝不触碰任何含公式、文字或短列表的行。
    """
    n = len(board)
    drop_idx: set[int] = set()
    i = 0
    while i < n:
        txt = str(board[i].get("text") or "").strip()
        if not txt.isdigit():
            i += 1
            continue
        brd = board[i].get("board")
        j = i + 1
        prev_val = int(txt)
        while j < n and board[j].get("board") == brd:
            t_j = str(board[j].get("text") or "").strip()
            if t_j.isdigit() and int(t_j) == prev_val + 1:
                prev_val = int(t_j)
                j += 1
            else:
                break
        if j - i >= min_run:
            drop_idx.update(range(i, j))
        i = j
    if not drop_idx:
        return board, 0
    return [b for k, b in enumerate(board) if k not in drop_idx], len(drop_idx)


def replan(fuse: dict, chat: Callable[[str, str], str], log: Callable[[str], None] = print,
           *, legacy_dedup: bool = False
           ) -> tuple[dict, dict]:
    """主入口。``chat(system, user) -> str``。返回 (新 fuse, 审计记录)。

    任何失败都退回原 fuse（审计里写明原因），绝不让写稿因为分节失败而中断。
    """
    board, speech, figures = collect(fuse)
    raw_n_board = len(board)
    dropped_loops = 0
    if not legacy_dedup:
        board, dropped_loops = _drop_ocr_counting_loops(board)
    audit: dict = {"n_board": raw_n_board, "n_board_after_loop_filter": len(board),
                   "dropped_counting_loop": dropped_loops,
                   "n_speech": len(speech),
                   "n_sections_before": len(fuse.get("sections") or [])}
    if not board:
        audit["fallback"] = "没有板书块，不重排"
        return fuse, audit
    prompt = build_prompt(board, speech, legacy_dedup=legacy_dedup)
    audit["prompt_chars"] = len(prompt)
    try:
        text = chat(PLAN_SYSTEM, prompt)
    except Exception as exc:                           # noqa: BLE001
        audit["fallback"] = "调用失败：%s" % exc
        log("  ⚠️ 分节提纲调用失败（%s），沿用 ⑤ 的分节" % exc)
        return fuse, audit
    audit["response"] = text
    plan, warnings = validate(parse_json(text), board, speech, legacy_dedup=legacy_dedup)
    audit["warnings"] = warnings
    raw = parse_json(text)
    lt = re.sub(r"\s+", " ", str((raw or {}).get("lecture_title") or "")
                ).strip()[:30] if isinstance(raw, dict) else ""
    if plan is None:
        audit["fallback"] = "提纲不可用"
        log("  ⚠️ 分节提纲不可用（%s），沿用 ⑤ 的分节"
            % "; ".join(w["detail"] for w in warnings[-2:]))
        if lt:          # 分节塌了，板书上认出的课题通常还是对的
            fuse = {**fuse, "meta": {**(fuse.get("meta") or {}), "lecture_title": lt}}
            audit["lecture_title"] = lt
        return fuse, audit
    new = apply(fuse, plan, board, speech, figures)
    if lt:
        new["meta"]["lecture_title"] = lt
        audit["lecture_title"] = lt
    def _sec_board_stats(sec: dict) -> dict:
        b_texts = [_exact_norm(b.get("text")) for b in sec["blocks"]
                   if b.get("kind") not in ("speech", "figure")]
        n_b = len(b_texts)
        n_uniq = len(set(t for t in b_texts if t))
        return {
            "n_board": n_b,
            "n_unique": n_uniq,
            "dup_rate": round((1.0 - n_uniq / n_b), 4) if n_b else 0.0,
            "board_chars": sum(len(t) for t in b_texts),
        }

    audit["sections"] = [{"id": s["id"], "title": s["title"],
                          "t": [s["t_start"], s["t_end"]],
                          "lines": [b.get("src") for b in s["blocks"]
                                    if str(b.get("src") or "").startswith("ocr:")],
                          "n_speech": sum(1 for b in s["blocks"]
                                          if str(b.get("kind")) == "speech"),
                          **_sec_board_stats(s)}
                         for s in new["sections"]]
    total_final_board = sum(s["n_board"] for s in audit["sections"])
    total_final_uniq = sum(s["n_unique"] for s in audit["sections"])
    audit["board_stats"] = {
        "raw_board_lines": len(board),
        "final_board_lines": total_final_board,
        "dropped_duplicates": len(board) - total_final_board,
        "section_avg_dup_rate": round(1.0 - total_final_uniq / max(1, total_final_board), 4),
    }
    log("  ✅ 重新分节：%d 节 → %d 节" % (audit["n_sections_before"], len(new["sections"])))
    for s in audit["sections"]:
        log("     %2d. %-16s %s–%s  板书 %d 行 / 讲话 %d 句"
            % (s["id"], s["title"], _fmt_clock(s["t"][0]), _fmt_clock(s["t"][1]),
               len(s["lines"]), s["n_speech"]))
    for w in warnings:
        if w["level"] == "warn":
            log("     ⚠️ %s" % w["detail"])
    return new, audit
