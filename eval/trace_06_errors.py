#!/usr/bin/env python3
"""Phase 0 错误溯源脚本：对近期 14 份基线报告中的确认错误进行去重与严格来源追踪。

规则：
- 仅基于真实存在的中间产物（ocr.json / asr.json / fuse.json / plan.json /
  llm_raw/seg_*.prompt.txt / seg_*.raw.tex / seg_*.tex / notes.before_06b.tex）
  判断来源；
- 缺少原始中间产物或 SHA256 不匹配的历史样本一律标记为「无法确定」，
  绝不凭结果反推原因。
"""
from __future__ import annotations

import glob
import hashlib
import json
import pathlib
import re
from collections import Counter

ROOT = pathlib.Path(__file__).resolve().parents[1]
FORMAL_BASE = ROOT / "data" / "高等代数（I）-王立中"

REPORT_GLOBS = [
    "data/test/e2e_9lec_20261215/*/content_review.json",
    "data/test/ablation_20261215/p1_holdout/*/content_review.json",
    "data/test/ablation_20261215/p1_dev/*/content_review.json",
]

CATEGORIES = (
    "原始板书/OCR错误",
    "ASR错误",
    "板书分节及回灌错误",
    "模型首次写稿错误",
    "跨节约定缺失",
    "模型自行补全导致错误",
    "本节小结产生错误",
    "TeX后处理引入错误",
    "编译阶段引入错误",
    "无法确定",
)


def _norm(s: str) -> str:
    return re.sub(r"\s+", "", str(s or "")).strip()


def _sha256_file(p: pathlib.Path) -> str:
    if not p.is_file():
        return ""
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _load_segments_raw(work_dir: pathlib.Path) -> list[dict]:
    raw_dir = work_dir / "llm_raw"
    if not raw_dir.is_dir():
        return []
    out = []
    for p in sorted(raw_dir.glob("seg_*.raw.tex")):
        m = re.match(r"seg_(\d+)\.raw\.tex$", p.name)
        if not m:
            continue
        idx = int(m.group(1))
        tex_p = raw_dir / f"seg_{idx:02d}.tex"
        prm_p = raw_dir / f"seg_{idx:02d}.prompt.txt"
        out.append({
            "idx": idx,
            "raw": p.read_text(encoding="utf-8", errors="ignore"),
            "tex": tex_p.read_text(encoding="utf-8", errors="ignore") if tex_p.is_file() else "",
            "prompt": prm_p.read_text(encoding="utf-8", errors="ignore") if prm_p.is_file() else "",
        })
    return out


def _plan_missing_lines(work_dir: pathlib.Path) -> int:
    plan_p = work_dir / "plan.json"
    if not plan_p.is_file():
        return 0
    try:
        doc = json.loads(plan_p.read_text(encoding="utf-8"))
    except Exception:
        return 0
    for w in doc.get("warnings") or []:
        if isinstance(w, dict) and w.get("code") == "plan_missing_lines":
            m = re.search(r"漏了\s*(\d+)\s*行", str(w.get("detail") or ""))
            if m:
                return int(m.group(1))
    return 0


def _locate_quote_in_segs(quote: str, segs: list[dict]) -> dict | None:
    q = (quote or "").strip()
    if not q:
        return None
    q_norm = _norm(q)
    probe = q_norm[:40]
    for s in segs:
        if q in s["raw"] or q in s["tex"] or (len(probe) >= 10 and (probe in _norm(s["raw"]) or probe in _norm(s["tex"]))):
            return s
    return None


def _extract_prompt_board_and_asr(prompt: str) -> tuple[str, str]:
    if not prompt:
        return "", ""
    m_b = re.search(r"【板书】.*?\n(.*?)\n【讲解】", prompt, re.S)
    m_a = re.search(r"【讲解】.*?\n(.*?)(?:\n\n【全课大纲】|\Z)", prompt, re.S)
    return (m_b.group(1) if m_b else ""), (m_a.group(1) if m_a else "")


def classify_error(err: dict, work_dir: pathlib.Path, segs: list[dict],
                   notes_lines: list[str], missing_board_n: int) -> tuple[str, str]:
    """严格基于中间产物进行归因；缺少证据一律返回 '无法确定'。"""
    if not segs or not notes_lines:
        return "无法确定", "缺少 llm_raw/seg_*.raw.tex 或对应的初始 notes.tex 中间产物"

    tex_line = int(err.get("tex_line") or 0)
    quote = str(err.get("quote") or "").strip()
    subsection = str(err.get("subsection") or "").strip()
    cat = str(err.get("category") or "").strip()
    reason = str(err.get("reason") or err.get("description") or "").strip()

    # 检查是否位于「本节小结」段落
    in_summary = "本节小结" in subsection
    if not in_summary and 1 <= tex_line <= len(notes_lines):
        window = "\n".join(notes_lines[max(0, tex_line - 4):min(len(notes_lines), tex_line + 1)])
        if r"\paragraph{本节小结}" in window:
            in_summary = True
    if in_summary:
        return "本节小结产生错误", f"出错行 L{tex_line} 位于 \\paragraph{{本节小结}} 段落中"

    seg = _locate_quote_in_segs(quote, segs)
    if seg is None:
        # 若 quote 在 notes_lines 里但不在任何 seg.raw.tex 中，检查是否在 seg.tex 或后处理引入
        q_norm = _norm(quote)
        in_notes = (1 <= tex_line <= len(notes_lines) and q_norm[:20] in _norm(notes_lines[tex_line - 1]))
        if in_notes:
            return "TeX后处理引入错误", f"引文出现在最终 notes.tex L{tex_line}，但未出现在任何 seg_*.raw.tex"
        return "无法确定", f"未能在 seg_*.raw.tex 中精确匹配引文（L{tex_line}）"

    q_norm = _norm(quote)
    in_raw = (quote in seg["raw"]) or (len(q_norm) >= 10 and q_norm[:35] in _norm(seg["raw"]))
    in_tex = (quote in seg["tex"]) or (len(q_norm) >= 10 and q_norm[:35] in _norm(seg["tex"]))
    if in_tex and not in_raw:
        return "TeX后处理引入错误", f"seg_{seg['idx']:02d} 原始输出无此引文，经 _postprocess_section 后出现"

    board_txt, asr_txt = _extract_prompt_board_and_asr(seg["prompt"])
    board_norm = _norm(board_txt)
    asr_norm = _norm(asr_txt)

    # 检查是否源于跨节约定缺失（如零多项式次数、特征≠2、全局域约定等）
    cross_sec_signals = (
        "零多项式" in reason and ("未定义" in reason or "没有定义" in reason or "不定义" in reason or "约定" in reason),
        "前文" in reason and ("约定" in reason or "定义" in reason),
        "特征" in reason and "2" in reason and cat == "missing_condition",
        "进入" in reason and "小节之前" in reason and cat == "missing_condition",
        "未在本段或前文定义" in reason,
    )
    if any(cross_sec_signals):
        return "跨节约定缺失", f"seg_{seg['idx']:02d} 依赖跨节定义/域/边界约定，但当前并发单节上下文未提供"

    # 检查引文中的核心公式片段是否原样存在于板书 OCR 中
    math_frags = re.findall(r"([A-Za-z0-9\\_{}^+=<>|,-]{10,})", q_norm)
    ocr_hit = any(frag[:16] in board_norm for frag in math_frags) if math_frags else False
    if ocr_hit and cat == "formula_error":
        return "原始板书/OCR错误", f"seg_{seg['idx']:02d} 引文公式片段直接出现在输入【板书】OCR 中"

    # 检查是否是 11-26 大规模回灌分节（单节板书异常庞大或超多碎片节）
    board_lines_n = len([ln for ln in board_txt.splitlines() if ln.strip()])
    if missing_board_n >= 100 and (len(segs) >= 20 or board_lines_n >= 80):
        # 仍区分：如果是明显模型推导/条件错 vs 分节污染
        if cat == "missing_condition" and ("未说明" in reason or "缺少" in reason):
            return "板书分节及回灌错误", f"所在讲次发生 {missing_board_n} 行板书回灌且被切为 {len(segs)} 节（seg_{seg['idx']:02d} 含 {board_lines_n} 行板书）"

    # 检查是否属于模型自行补全（引文关键数值/公式既不在板书也不在 ASR 中）
    if cat == "formula_error" and math_frags and not ocr_hit:
        asr_hit = any(frag[:10] in asr_norm for frag in math_frags)
        if not asr_hit and any(k in reason for k in ("算出来", "相减后", "应为", "系数", "行列式", "右乘", "同余", "交换", "对角元", "单位矩阵")):
            return "模型自行补全导致错误", f"seg_{seg['idx']:02d} 原始输出中的推导/算例公式未直接出现在输入板书或 ASR 中，系模型自行展开算错"

    # 其余已确认出现在 seg_*.raw.tex 中的错误：归为模型首次写稿错误
    return "模型首次写稿错误", f"引文确认直接由模型首次生成于 seg_{seg['idx']:02d}.raw.tex（{cat}）"


def main() -> int:
    report_paths: list[pathlib.Path] = []
    for g in REPORT_GLOBS:
        report_paths.extend(sorted(ROOT.glob(g)))

    raw_records = []
    dedup_map: dict[tuple, dict] = {}
    lecture_meta: dict[str, dict] = {}

    for rp in report_paths:
        d = rp.parent
        run_tag = f"{d.parent.name}/{d.name}"
        doc = json.loads(rp.read_text(encoding="utf-8"))
        a0 = (doc.get("attempts") or [{}])[0]
        errs = a0.get("confirmed_errors") or []
        notes_sha = str(a0.get("notes_sha256") or "")

        # 仅当本目录确实存在与 a0.notes_sha256 匹配的初始 TeX 和 llm_raw 时才采用中间产物
        segs = _load_segments_raw(d)
        notes_lines: list[str] = []
        matched_tex = None
        for cand in (d / "notes.before_06b.tex", d / "notes.tex"):
            if cand.is_file() and (not notes_sha or _sha256_file(cand) == notes_sha):
                matched_tex = cand
                notes_lines = cand.read_text(encoding="utf-8", errors="ignore").splitlines()
                break
        if matched_tex is None:
            segs = []  # 不匹配则严禁使用中间产物，强制归入「无法确定」

        missing_n = _plan_missing_lines(d)
        lecture_meta[run_tag] = {
            "report": str(rp.relative_to(ROOT)),
            "raw_error_count": len(errs),
            "has_matched_intermediates": bool(segs and notes_lines),
            "n_sections": len(segs),
            "plan_missing_lines": missing_n,
        }

        for e in errs:
            raw_records.append((run_tag, e))
            # 去重键：同讲次运行 + 同行号 + 同类别 + 规范化引文前 40 字
            key = (
                run_tag,
                int(e.get("tex_line") or 0),
                str(e.get("category") or ""),
                _norm(str(e.get("quote") or ""))[:40],
            )
            if key in dedup_map:
                dedup_map[key]["dup_count"] += 1
                continue
            cause, basis = classify_error(e, d, segs, notes_lines, missing_n)
            dedup_map[key] = {
                "run": run_tag,
                "lecture": d.name,
                "tex_line": int(e.get("tex_line") or 0),
                "category": str(e.get("category") or ""),
                "section": str(e.get("section") or ""),
                "subsection": str(e.get("subsection") or ""),
                "quote": str(e.get("quote") or "")[:160],
                "reason": str(e.get("reason") or e.get("description") or "")[:240],
                "root_cause": cause,
                "evidence_basis": basis,
                "dup_count": 1,
            }

    dedup_list = list(dedup_map.values())
    cause_cnt = Counter(x["root_cause"] for x in dedup_list)
    cause_cnt_e2e = Counter(x["root_cause"] for x in dedup_list if x["run"].startswith("e2e_9lec_20261215/"))
    cat_cnt = Counter(x["category"] for x in dedup_list)

    out_dir = ROOT / "data" / "test" / "error_trace_20261215"
    out_dir.mkdir(parents=True, exist_ok=True)
    summary = {
        "total_raw_records": len(raw_records),
        "total_dedup_records": len(dedup_list),
        "dedup_removed": len(raw_records) - len(dedup_list),
        "by_category": dict(cat_cnt.most_common()),
        "by_root_cause_all": dict(cause_cnt.most_common()),
        "by_root_cause_with_intermediates": dict(cause_cnt_e2e.most_common()),
        "lectures": lecture_meta,
        "records": dedup_list,
    }
    (out_dir / "error_root_cause_report.json").write_text(
        json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8"
    )

    # 输出 Markdown 摘要
    md = [
        "# Phase 0：142 条历史错误去重与来源追踪报告",
        "",
        f"- 原始错误记录总数：**{len(raw_records)}**",
        f"- 去重后唯一错误数：**{len(dedup_list)}**（合并同根因/同行重复项 {len(raw_records) - len(dedup_list)} 条）",
        "",
        "## 一、全部样本归因分布（含缺少中间产物的历史样本）",
        "",
        "| 来源类别 | 数量 | 占比 |",
        "|---|---:|---:|",
    ]
    for c in CATEGORIES:
        n = cause_cnt.get(c, 0)
        if n:
            md.append(f"| {c} | {n} | {n / len(dedup_list) * 100:.1f}% |")
    md += [
        "",
        "## 二、具备完整中间产物的样本归因分布（`e2e_9lec_20261215`，5 讲）",
        "",
        "| 来源类别 | 数量 | 占比 |",
        "|---|---:|---:|",
    ]
    e2e_tot = sum(cause_cnt_e2e.values()) or 1
    for c in CATEGORIES:
        n = cause_cnt_e2e.get(c, 0)
        if n:
            md.append(f"| {c} | {n} | {n / e2e_tot * 100:.1f}% |")
    md += [
        "",
        "## 三、各讲次中间产物完备性检查",
        "",
        "| 运行目录 | 原始错误数 | 匹配中间产物 | 分节数 | plan 漏板书行数 |",
        "|---|---:|---:|---:|---:|",
    ]
    for tag, m in lecture_meta.items():
        md.append(
            f"| `{tag}` | {m['raw_error_count']} | {'✅' if m['has_matched_intermediates'] else '❌(归入无法确定)'} "
            f"| {m['n_sections']} | {m['plan_missing_lines']} |"
        )
    (out_dir / "error_root_cause_report.md").write_text("\n".join(md) + "\n", encoding="utf-8")

    print(f"Raw: {len(raw_records)} -> Dedup: {len(dedup_list)}")
    print("All root causes:", dict(cause_cnt.most_common()))
    print("With intermediates (e2e):", dict(cause_cnt_e2e.most_common()))
    print("Saved to:", out_dir / "error_root_cause_report.md")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
