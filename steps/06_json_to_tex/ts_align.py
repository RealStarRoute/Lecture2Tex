"""正文句子 ↔ ASR 两阶段单调 DP 对齐模块。

设计要点：
1. 完整语义单元提取（``AlignUnit``）：散文句（``emit_timestamp=True``）与数学环境
   （theorem/definition/proof/example 等，``emit_timestamp=False``）共同参与统一时间对齐；
2. 复用 ``steps/common/text_match.py`` 的数学口语归一化、IDF 加权 2-gram、闲聊降权与多尺度滑窗；
3. 阶段 1：以高分 + 覆盖率 + 独立非重叠次佳候选分差筛可靠锚点，求最大权重非递减子序列（MWLNDS，
   允许 j_a <= j_b）；对疑似重排的异常高分锚点不强行扭曲；
4. 阶段 2：按可靠锚点构造分段线性先验，执行带「跳过状态」（隔离纯总结句）与「固定共享惩罚 β + 跳跃惩罚」
   的单调 DP，并对异常聚集（>=4 连续单元扎堆同一 ASR）做平滑分散；
5. 严格按 ``(source_offset, source_end)`` 从后向前插入时间戳，确保移除标记后原始 LaTeX 逐字节一致。
"""
from __future__ import annotations

import re
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

_COMMON_DIR = str(Path(__file__).resolve().parent.parent / "common")
if _COMMON_DIR not in sys.path:
    sys.path.insert(0, _COMMON_DIR)

from text_match import ASRWindowIndex, is_chitchat  # noqa: E402

_ENV_TOKEN_RE = re.compile(r"\\(begin|end)\{([^}]+)\}")
_SKIP_ENVS_FOR_ALIGN = frozenset({"figure", "table", "tabular", "tikzpicture", "center"})
# 纯 LaTeX 结构/版面命令（例如 \maketitle、\tableofcontents、\vspace{1em}、\label{...}），严禁包裹时间戳
_PURE_CMD_LINE_RE = re.compile(
    r"^(?:\\[A-Za-z@]+\*?(?:\[[^\]]*\])?(?:\{[^{}]*\})*\s*)+$"
)
_CJK_OR_WORD_RE = re.compile(r"[\u4e00-\u9fff]")


def _is_pure_structure_command_line(st: str) -> bool:
    """判断整行是否为纯 LaTeX 结构/排版控制命令（不含任何中文散文正文）。"""
    if not st or not st.startswith("\\"):
        return False
    if _CJK_OR_WORD_RE.search(st):
        return False
    return bool(_PURE_CMD_LINE_RE.match(st))


@dataclass
class AlignUnit:
    text: str
    kind: str               # "prose" | "theorem" | "definition" | "proof" | ...
    source_offset: int
    source_end: int
    emit_timestamp: bool


@dataclass
class AlignmentResult:
    t: float
    source: str             # "asr_match" | "asr_interpolation" | "fallback"
    confidence: float       # 启发式质量分 [0, 1]（High >= 0.70 / Medium >= 0.40 / Low < 0.40）
    score: float | None
    asr_span: tuple[int, int] | None


def _consume_balanced_group(text: str, pos: int) -> int:
    """从 ``pos``（必须是 ``{``）开始匹配平衡花括号组，返回闭括号后的偏移；失败返回 -1。"""
    n = len(text)
    if pos >= n or text[pos] != "{":
        return -1
    depth = 0
    i = pos
    escaped = False
    while i < n:
        ch = text[i]
        if escaped:
            escaped = False
            i += 1
            continue
        if ch == "\\":
            escaped = True
            i += 1
            continue
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return i + 1
        i += 1
    return -1


def _find_tsmark_spans(tex: str) -> list[tuple[int, int]]:
    """用平衡括号解析找出正文里所有已存在的 ``\\tsmarkcopy{...}{...}`` / ``\\tsmark{...}{...}{...}`` 区间。"""
    spans: list[tuple[int, int]] = []
    n = len(tex)
    i = 0
    while i < n:
        if tex.startswith("\\tsmarkcopy{", i):
            p1 = _consume_balanced_group(tex, i + len("\\tsmarkcopy"))
            p2 = _consume_balanced_group(tex, p1) if p1 > 0 else -1
            if p2 > 0:
                spans.append((i, p2))
                i = p2
                continue
        elif tex.startswith("\\tsmark{", i):
            p1 = _consume_balanced_group(tex, i + len("\\tsmark"))
            p2 = _consume_balanced_group(tex, p1) if p1 > 0 else -1
            p3 = _consume_balanced_group(tex, p2) if p2 > 0 else -1
            if p3 > 0:
                spans.append((i, p3))
                i = p3
                continue
        i += 1
    return spans


def _overlaps_any(s0: int, s1: int, spans: Sequence[tuple[int, int]]) -> bool:
    for a, b in spans:
        if s0 < b and a < s1:
            return True
    return False


_TEX_TOKEN = re.compile(r"\\.|%|\$\$|\$")


def _prose_ranges(line: str, closer: str) -> tuple[list[tuple[int, int]], str]:
    r"""按原行偏移保留行间公式以外的正文，跨行传递闭符。整行掩码识别不到「说明。\[」。"""
    if not closer and r"\[" not in line and "$$" not in line and "%" not in line:
        return [(0, len(line))], ""
    spans = []
    start, end = 0, len(line)
    inline = False
    for token in _TEX_TOKEN.finditer(line):
        value = token.group()
        if value == "%":
            end = token.start()
            break
        if closer:
            if value == closer:
                start = token.end()
                closer = ""
        elif value == "$":
            inline = not inline
        elif not inline and value in (r"\[", "$$"):
            if token.start() > start:
                spans.append((start, token.start()))
            closer = r"\]" if value == r"\[" else "$$"
    if not closer and start < end:
        spans.append((start, end))
    return spans, closer


def _split_line_sentences_balanced(
    ln: str,
    sent_split: re.Pattern[str],
) -> list[tuple[int, int]]:
    r"""在单行内按句末标点切分，保留花括号组与行内数学 $...$、\(...\)。"""
    n = len(ln)
    cut_points: list[int] = []
    depth = 0
    math_close = ""
    escaped = False
    split_ends = {m.end() for m in sent_split.finditer(ln)}
    for i, ch in enumerate(ln):
        if escaped:
            if ch == "(" and not math_close:
                math_close = ")"
            elif ch == ")" and math_close == ")":
                math_close = ""
            escaped = False
        elif ch == "\\":
            escaped = True
        elif ch == "$" and math_close in ("", "$"):
            math_close = "" if math_close else "$"
        elif not math_close:
            if ch == "{":
                depth += 1
            elif ch == "}":
                if not depth:
                    return []  # 分组从上一行或行间公式之前开始，不可在中间插入链接。
                depth -= 1
        pos_after = i + 1
        if pos_after in split_ends and depth == 0 and not math_close:
            cut_points.append(pos_after)

    spans: list[tuple[int, int]] = []
    cursor = 0
    for cp in cut_points:
        seg = ln[cursor:cp]
        if seg.strip():
            lpad = len(seg) - len(seg.lstrip())
            rpad = len(seg) - len(seg.rstrip())
            spans.append((cursor + lpad, cp - rpad))
        cursor = cp
    tail = ln[cursor:]
    if tail.strip() and not depth and not math_close:
        lpad = len(tail) - len(tail.lstrip())
        rpad = len(tail) - len(tail.rstrip())
        spans.append((cursor + lpad, n - rpad))
    return spans


def extract_align_units(
    tex: str,
    *,
    display_mask: Sequence[bool],
    line_skip: tuple[str, ...],
    looks_bare_latex: Callable[[str], bool],
    sent_split: re.Pattern[str],
) -> list[AlignUnit]:
    """从单节 LaTeX 正文中提取完整对齐单元（带精确原始字节偏移，绝不改写原文）。"""
    units: list[AlignUnit] = []
    existing_marks = _find_tsmark_spans(tex)
    lines = tex.split("\n")
    env_stack: list[str] = []
    display_closer = ""
    pos = 0

    for idx, ln in enumerate(lines):
        line_start = pos
        pos += len(ln) + 1  # +1 for '\n'
        disp = display_mask[idx] if idx < len(display_mask) else False
        st = ln.strip()
        depth = len(env_stack)
        if display_closer and st.startswith((r"\section", r"\subsection", r"\paragraph")):
            display_closer = ""  # 悬空的行间公式不能吞掉下一节。
        ranges, display_closer = _prose_ranges(ln, display_closer)

        if depth == 0:
            if disp or (st.startswith(line_skip) and not st.startswith(r"\]")):
                ranges = []
            for start, end in ranges:
                fragment = ln[start:end]
                text = fragment.strip()
                if (not text or text.startswith(line_skip) or looks_bare_latex(text)
                        or _is_pure_structure_command_line(text)):
                    continue
                # 平衡括号切句：绝不在 \textbf{...。} 等花括号或数学式内部切开，且跳过已有 \tsmarkcopy
                for rel0, rel1 in _split_line_sentences_balanced(fragment, sent_split):
                    s0 = line_start + start + rel0
                    s1 = line_start + start + rel1
                    if s0 >= s1 or _overlaps_any(s0, s1, existing_marks):
                        continue
                    units.append(AlignUnit(
                        text=tex[s0:s1],
                        kind="prose",
                        source_offset=s0,
                        source_end=s1,
                        emit_timestamp=True,
                    ))
        else:
            # 数学环境内部（theorem/definition/proof/example 等）作为上下文对齐单元参与对齐
            cur_env = env_stack[-1]
            if (
                cur_env not in _SKIP_ENVS_FOR_ALIGN
                and not disp
                and st
                and not st.startswith(("%", "$$", "\\begin{", "\\end{", "\\label{", "\\includegraphics"))
                and not looks_bare_latex(st)
            ):
                lpad = len(ln) - len(ln.lstrip())
                rpad = len(ln) - len(ln.rstrip())
                s0 = line_start + lpad
                s1 = line_start + len(ln) - rpad
                units.append(AlignUnit(
                    text=tex[s0:s1],
                    kind=cur_env,
                    source_offset=s0,
                    source_end=s1,
                    emit_timestamp=False,
                ))

        for act, ename in _ENV_TOKEN_RE.findall(ln):
            if act == "begin":
                env_stack.append(ename)
            elif env_stack:
                env_stack.pop()

    return units


def _mwlnds(anchors: list[tuple[int, int, float]]) -> list[tuple[int, int, float]]:
    """最大权重非递减子序列（MWLNDS）：允许 j_a <= j_b，输入按 unit 索引 k 升序。"""
    n = len(anchors)
    if n <= 1:
        return list(anchors)
    dp = [w for _, _, w in anchors]
    prev = [-1] * n
    for i in range(n):
        _, ji, wi = anchors[i]
        for p in range(i):
            _, jp, _ = anchors[p]
            if jp <= ji and dp[p] + wi > dp[i]:
                dp[i] = dp[p] + wi
                prev[i] = p
    best_i = max(range(n), key=lambda i: dp[i])
    out: list[tuple[int, int, float]] = []
    cur = best_i
    while cur >= 0:
        out.append(anchors[cur])
        cur = prev[cur]
    out.reverse()
    return out


def _effective_asr_bounds(rows: Sequence[dict[str, Any]]) -> tuple[int, int]:
    """返回跳过首尾纯闲聊后的有效 ASR 下标区间 [j_first, j_last]。"""
    n = len(rows)
    if n == 0:
        return 0, 0
    non_chit = [j for j, r in enumerate(rows) if not is_chitchat(str(r.get("text") or ""))]
    if not non_chit:
        return 0, n - 1
    return non_chit[0], non_chit[-1]


def _piecewise_prior(
    k: int,
    m: int,
    anchors: list[tuple[int, int]],
    j_first: int,
    j_last: int,
    offsets: Sequence[int],
) -> float:
    """根据可靠锚点骨架和字符偏移构造分段线性位置先验 j_hat(k)。"""
    if not anchors:
        if m <= 1:
            return float(j_first)
        span_off = max(1, offsets[-1] - offsets[0])
        frac = (offsets[k] - offsets[0]) / float(span_off)
        return j_first + frac * (j_last - j_first)

    # 在锚点序列中定位 k 所在区间
    if k <= anchors[0][0]:
        a_k, a_j = anchors[0]
        if a_k == 0 or offsets[a_k] == offsets[0]:
            return float(a_j)
        frac = (offsets[k] - offsets[0]) / float(max(1, offsets[a_k] - offsets[0]))
        return j_first + frac * (a_j - j_first)
    if k >= anchors[-1][0]:
        a_k, a_j = anchors[-1]
        if a_k >= m - 1 or offsets[-1] == offsets[a_k]:
            return float(a_j)
        frac = (offsets[k] - offsets[a_k]) / float(max(1, offsets[-1] - offsets[a_k]))
        return a_j + frac * (j_last - a_j)
    for idx in range(len(anchors) - 1):
        k0, j0 = anchors[idx]
        k1, j1 = anchors[idx + 1]
        if k0 <= k <= k1:
            if k1 == k0 or offsets[k1] == offsets[k0]:
                return float(j0)
            frac = (offsets[k] - offsets[k0]) / float(max(1, offsets[k1] - offsets[k0]))
            return j0 + frac * (j1 - j0)
    return float(j_first)


def align_units_to_speech(
    units: Sequence[AlignUnit],
    rows: Sequence[dict[str, Any]],
    *,
    anchor_score_thr: float = 0.30,
    anchor_cov_thr: float = 0.25,
    anchor_margin_thr: float = 0.08,
    match_min_score: float = 0.16,
    share_penalty: float = 0.06,
    skip_cost: float = 0.18,
    prior_weight: float = 0.12,
    max_cluster: int = 3,
) -> list[AlignmentResult]:
    """两阶段单调 DP 对齐：可靠锚点 MWLNDS + 分段线性先验 + 带跳过状态的单调 DP。"""
    m = len(units)
    if m == 0:
        return []
    n = len(rows)
    if n == 0:
        return [AlignmentResult(0.0, "fallback", 0.0, None, None) for _ in range(m)]

    asr_idx = ASRWindowIndex(rows, max_win=5, max_span_s=30.0)
    j_first, j_last = _effective_asr_bounds(rows)
    offsets = [u.source_offset for u in units]

    # 预计算每个单元对所有 ASR 起点的多尺度窗口分数
    score_mat: list[list[tuple[float, float, int]]] = [
        asr_idx.score_query_all_starts(u.text) for u in units
    ]

    # ── 阶段 1：筛选高置信度可靠锚点（含独立非重叠次佳分差）+ MWLNDS ──
    raw_anchors: list[tuple[int, int, float]] = []
    reordered_units: set[int] = set()
    for k, row_scores in enumerate(score_mat):
        cands = [(sc, cov, j, end_j) for j, (sc, cov, end_j) in enumerate(row_scores) if sc > 0.0]
        if not cands:
            continue
        cands.sort(key=lambda x: (-x[0], x[2]))
        s1, cov1, j1, e1 = cands[0]
        t0_1, t1_1 = asr_idx.starts[j1], asr_idx.ends[e1 - 1]
        s2 = 0.0
        for sc, _cov, j, ej in cands[1:]:
            if asr_idx.ends[ej - 1] + 20.0 <= t0_1 or asr_idx.starts[j] >= t1_1 + 20.0:
                s2 = sc
                break
        margin = s1 - s2
        if (s1 >= anchor_score_thr and cov1 >= anchor_cov_thr and margin >= anchor_margin_thr) or (
            s1 >= 0.55 and cov1 >= 0.40
        ):
            raw_anchors.append((k, j1, s1 * (1.0 + margin)))

    kept_anchors = _mwlnds(raw_anchors)
    kept_k = {k for k, _, _ in kept_anchors}
    for k, _, _ in raw_anchors:
        if k not in kept_k:
            # 高分但与主时间轴顺序冲突（疑似 LLM 局部重排）：标记避免强行扭曲
            reordered_units.add(k)

    anchor_pairs = [(k, j) for k, j, _ in kept_anchors]
    anchor_map = dict(anchor_pairs)

    # ── 阶段 2：基于可靠锚点构分段线性先验 + 带跳过状态的单调 DP ──
    priors = [_piecewise_prior(k, m, anchor_pairs, j_first, j_last, offsets) for k in range(m)]
    span_n = float(max(1, n - 1))

    NEG_INF = -1e18
    # dp[k][j]：处理到第 k 个单元且当前单调前沿在 ASR 位置 j 的最大总分
    dp = [[NEG_INF] * n for _ in range(m)]
    # bt[k][j] = (prev_j, matched_bool)
    bt: list[list[tuple[int, bool]]] = [[(-1, False)] * n for _ in range(m)]

    for j in range(n):
        sc0 = score_mat[0][j][0]
        prior_pen = prior_weight * abs(j - priors[0]) / span_n
        if 0 in anchor_map:
            if j == anchor_map[0]:
                dp[0][j] = sc0 + 1.0
                bt[0][j] = (-1, True)
        else:
            # 可匹配或跳过（首单元跳过默认从非闲聊起点 j_first 开始）
            m_val = sc0 - prior_pen if (0 not in reordered_units and sc0 >= match_min_score) else NEG_INF
            s_val = -skip_cost - 0.5 * prior_pen
            if m_val >= s_val:
                dp[0][j] = m_val
                bt[0][j] = (-1, True)
            else:
                dp[0][j] = s_val
                bt[0][j] = (-1, False)

    for k in range(1, m):
        is_anchor = k in anchor_map
        anchor_j = anchor_map.get(k, -1)
        is_reordered = k in reordered_units
        exp_step = max(0.0, priors[k] - priors[k - 1])

        for j in range(n):
            if is_anchor and j != anchor_j:
                continue
            sc = score_mat[k][j][0]
            prior_pen = prior_weight * abs(j - priors[k]) / span_n

            # 1) 跳过状态：D[k, j] >= D[k-1, j] - gamma（隔离纯总结句/重排句，不干扰邻居）
            best_val = NEG_INF
            best_prev = -1
            best_matched = False
            if not is_anchor and dp[k - 1][j] > NEG_INF / 2:
                best_val = dp[k - 1][j] - skip_cost
                best_prev = j
                best_matched = False

            # 2) 匹配状态（允许固定共享惩罚 beta 与跳跃惩罚 P_jump）
            can_match = is_anchor or (not is_reordered and sc >= match_min_score)
            if can_match:
                match_bonus = (sc + 1.0) if is_anchor else (sc - prior_pen)
                for i in range(j + 1):
                    prev_v = dp[k - 1][i]
                    if prev_v <= NEG_INF / 2:
                        continue
                    if i == j:
                        trans_pen = share_penalty
                    else:
                        step = float(j - i)
                        # 只惩罚明显超出分段先验预期的过大跳跃
                        excess = max(0.0, step - max(3.0, 2.2 * exp_step))
                        trans_pen = 0.015 * (excess / span_n) * min(20.0, span_n)
                    cand_v = prev_v + match_bonus - trans_pen
                    if cand_v > best_val:
                        best_val = cand_v
                        best_prev = i
                        best_matched = True

            dp[k][j] = best_val
            bt[k][j] = (best_prev, best_matched)

    # 回溯最优路径
    end_j = max(range(n), key=lambda j: dp[m - 1][j])
    matched_j: list[int | None] = [None] * m
    cur_j = end_j
    for k in range(m - 1, -1, -1):
        prev_j, is_m = bt[k][cur_j]
        if is_m:
            matched_j[k] = cur_j
        if prev_j >= 0:
            cur_j = prev_j

    # 异常聚集后处理：若连续 > max_cluster 个非锚点单元都挤在同一条 ASR，仅保留最高分前 max_cluster 个，其余转插值
    run_start = 0
    while run_start < m:
        j_val = matched_j[run_start]
        if j_val is None:
            run_start += 1
            continue
        run_end = run_start + 1
        while run_end < m and matched_j[run_end] == j_val:
            run_end += 1
        if run_end - run_start > max_cluster:
            idxs = list(range(run_start, run_end))
            # 锚点优先保留，其余按匹配分保留前 max_cluster 个
            idxs.sort(key=lambda idx: (idx in anchor_map, score_mat[idx][j_val][0]), reverse=True)
            keep_set = set(idxs[:max_cluster])
            for idx in range(run_start, run_end):
                if idx not in keep_set and idx not in anchor_map:
                    matched_j[idx] = None
        run_start = run_end

    # 构造结构化 AlignmentResult：高置信直接锚定，跳过/低置信平滑插值，无锚点非闲聊兜底
    results: list[AlignmentResult] = []
    matched_positions = [k for k, jv in enumerate(matched_j) if jv is not None]

    for k in range(m):
        jv = matched_j[k]
        if jv is not None:
            sc, cov, ej = score_mat[k][jv]
            t_val = asr_idx.starts[jv]
            if k in anchor_map:
                conf = min(0.98, 0.72 + 0.26 * sc)
            else:
                conf = min(0.85, 0.45 + 0.40 * sc)
            results.append(AlignmentResult(
                t=round(t_val, 2),
                source="asr_match",
                confidence=round(conf, 3),
                score=round(sc, 4),
                asr_span=(jv, ej),
            ))
            continue

        # 未直接匹配：寻找左右相邻已匹配单元做平滑插值
        left_k = max((mk for mk in matched_positions if mk < k), default=None)
        right_k = min((mk for mk in matched_positions if mk > k), default=None)
        if left_k is not None and right_k is not None:
            t_l = asr_idx.starts[matched_j[left_k]]  # type: ignore[index]
            t_r = asr_idx.starts[matched_j[right_k]]  # type: ignore[index]
            denom = max(1, offsets[right_k] - offsets[left_k])
            frac = max(0.0, min(1.0, (offsets[k] - offsets[left_k]) / float(denom)))
            t_interp = t_l + frac * (t_r - t_l)
            conf = 0.35 if k in reordered_units else 0.52
            results.append(AlignmentResult(
                t=round(t_interp, 2),
                source="asr_interpolation",
                confidence=conf,
                score=None,
                asr_span=None,
            ))
        elif left_k is not None:
            t_l = asr_idx.starts[matched_j[left_k]]  # type: ignore[index]
            t_end = asr_idx.starts[j_last]
            denom = max(1, offsets[-1] - offsets[left_k])
            frac = max(0.0, min(1.0, (offsets[k] - offsets[left_k]) / float(denom)))
            t_interp = t_l + frac * max(0.0, t_end - t_l)
            results.append(AlignmentResult(
                t=round(t_interp, 2),
                source="asr_interpolation",
                confidence=0.38,
                score=None,
                asr_span=None,
            ))
        elif right_k is not None:
            t_start = asr_idx.starts[j_first]
            t_r = asr_idx.starts[matched_j[right_k]]  # type: ignore[index]
            denom = max(1, offsets[right_k] - offsets[0])
            frac = max(0.0, min(1.0, (offsets[k] - offsets[0]) / float(denom)))
            t_interp = t_start + frac * max(0.0, t_r - t_start)
            results.append(AlignmentResult(
                t=round(t_interp, 2),
                source="asr_interpolation",
                confidence=0.38,
                score=None,
                asr_span=None,
            ))
        else:
            # 整节无任何匹配：按非闲聊区间比例兜底
            t_a, t_b = asr_idx.starts[j_first], asr_idx.starts[j_last]
            denom = max(1, offsets[-1] - offsets[0])
            frac = max(0.0, min(1.0, (offsets[k] - offsets[0]) / float(denom))) if m > 1 else 0.0
            results.append(AlignmentResult(
                t=round(t_a + frac * max(0.0, t_b - t_a), 2),
                source="fallback",
                confidence=0.20,
                score=None,
                asr_span=None,
            ))

    return results


def inject_timestamps_back_to_front(
    tex: str,
    units: Sequence[AlignUnit],
    results: Sequence[AlignmentResult],
    *,
    clock: Callable[[float], str] | None = None,
    mode: str = "copy",
    anchor: str = "tsline-0",
) -> str:
    """按原始字符偏移从后向前插入时间戳，确保不改动原始 LaTeX 的任意一个字节。"""
    mode = "copy" if str(mode).lower() == "copy" else "link"
    existing_marks = _find_tsmark_spans(tex)
    edits = [
        (u.source_offset, u.source_end, res.t)
        for u, res in zip(units, results)
        if (
            u.emit_timestamp
            and 0 <= u.source_offset < u.source_end <= len(tex)
            and not _overlaps_any(u.source_offset, u.source_end, existing_marks)
        )
    ]
    edits.sort(key=lambda x: x[0], reverse=True)
    out = tex
    for s0, s1, t_val in edits:
        label = clock(t_val) if clock else ("%.0f" % t_val)
        orig_slice = out[s0:s1]
        if not orig_slice.strip():
            continue
        if mode == "copy":
            wrapped = "\\tsmarkcopy{%s}{%s}" % (label, orig_slice)
        else:
            wrapped = "\\tsmark{%s}{%s}{%s}" % (anchor, label, orig_slice)
        out = out[:s0] + wrapped + out[s1:]
    return out
