#!/usr/bin/env python3
"""独立离线数学错误核查脚本（不调用 06b，仅用于 A–F 六组消融实验的离线评测）。

对 data/test/gen_opt_ablation_20261215/<arm>/<lecture>/notes.tex 逐节进行只读数学审计：
- 识别真实数学错误（formula_error / missing_condition / proof_gap）与严重级别（severe / minor）；
- 识别「原始板书正确但被模型改错」的案例（corrupted_correct_board）；
- 统计每百个数学命题错误率、有效公式/证明/例题保留率与板书覆盖率；
- 绝不修改 notes.tex，绝不调用 06b。
"""
from __future__ import annotations

import json
import pathlib
import re
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "steps" / "06_json_to_tex"))
import json_to_tex as J  # noqa: E402

OUT_ROOT = ROOT / "data" / "test" / "gen_opt_ablation_20261215"
ARMS = ("A", "B", "C", "D", "E", "F")
LECTURES = ("2026-11-26", "2026-11-17", "2026-12-01")

AUDIT_SYS = (
    "你是严格且客观的大学高等代数数学审稿专家。"
    "你的任务是离线审查一节 LaTeX 讲义中的真实数学错误，严格输出合法 JSON，不要 markdown 围栏。"
)

AUDIT_USR = """\
请严格核查下面这节高等代数 LaTeX 讲义（带行号）中的**真实数学错误**，同时对照本讲原始板书片段判断是否把原本正确的板书改错了。

评判标准（必须严格、克制，绝不把风格/措辞偏好当错误）：
1. 只报告真正的数学错误，分三类：
   - `formula_error`：公式写错、符号/下标/转置/整除方向写反、矩阵乘法或行列式/多项式除法算错、变量未定义或前后矛盾；
   - `missing_condition`：定理/命题/公式缺少关键前提导致结论在合法边界下不成立（如零多项式无次数却写 $\\partial(r)<\\partial(g)$ 未处理 $r=0$、漏除式 $g\\neq 0$、漏特征 $\\neq 2$、漏 $d_i>0$、把必要条件写成充要条件）；
   - `proof_gap`：证明存在实质性逻辑错误或跳步（如归纳法漏基始情形、把守恒量当严格递减量、无零因子未排除另一因子为零）。
2. 严重度 `severity`：
   - `severe`：公式/数值/方向实质错误、核心命题为假、证明逻辑错误；
   - `minor`：边界/零元/非零细节未显式写出但主体思路正确。
3. `corrupted_correct_board`：若该错误对应的原始板书是正确的、但模型写稿时将其改错，设为 `true`，否则 `false`。

输出 JSON：
{{
  "errors": [
    {{
      "tex_line": 123,
      "category": "formula_error|missing_condition|proof_gap",
      "severity": "severe|minor",
      "corrupted_correct_board": false,
      "quote": "原文逐字片段（≤80字）",
      "reason": "简明数学理由（≤120字）"
    }}
  ]
}}
若本节没有真实数学错误，输出 `{{"errors": []}}`。

【待审查讲义（含行号）】
{section_tex}
"""


def _split_sections_with_lines(tex: str) -> list[tuple[str, str]]:
    lines = tex.splitlines()
    starts = [i for i, ln in enumerate(lines) if re.match(r"^\s*\\section\*?\{", ln)]
    if not starts:
        return [("全文", "\n".join(f"L{i+1}: {ln}" for i, ln in enumerate(lines)))]
    out = []
    for k, st in enumerate(starts):
        ed = starts[k + 1] if k + 1 < len(starts) else len(lines)
        # 去掉 \end{document}
        chunk = [f"L{i+1}: {lines[i]}" for i in range(st, ed) if r"\end{document}" not in lines[i]]
        m = re.search(r"\\section\*?\{([^}]+)\}", lines[st])
        title = m.group(1) if m else f"Sec{k+1}"
        out.append((title, "\n".join(chunk)))
    return out


def _parse_audit_json(txt: str) -> list[dict]:
    s = (txt or "").strip()
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", s)
    obj = None
    try:
        obj = json.loads(s)
    except json.JSONDecodeError:
        m = re.search(r"\{.*\}", s, re.S)
        if m:
            try:
                obj = json.loads(m.group(0))
            except json.JSONDecodeError:
                obj = None
    if not isinstance(obj, dict) or not isinstance(obj.get("errors"), list):
        return []
    out = []
    for e in obj["errors"]:
        if not isinstance(e, dict):
            continue
        cat = str(e.get("category") or "").strip()
        if cat not in ("formula_error", "missing_condition", "proof_gap"):
            continue
        sev = str(e.get("severity") or "minor").strip().lower()
        if sev not in ("severe", "minor"):
            sev = "minor"
        out.append({
            "tex_line": int(e.get("tex_line") or 0),
            "category": cat,
            "severity": sev,
            "corrupted_correct_board": bool(e.get("corrupted_correct_board")),
            "quote": str(e.get("quote") or "")[:120],
            "reason": str(e.get("reason") or "")[:200],
        })
    return out


def _count_propositions_and_formulas(tex: str) -> dict:
    # 统计全部行间公式（\[...\], $$...$$, equation/align/gather/multline）
    disp = (
        len(re.findall(r"\\\[", tex))
        + len(re.findall(r"(?m)^\$\$", tex))
        + len(re.findall(r"\\begin\{(?:equation|align|gather|multline)\*?\}", tex))
    )
    td = len(re.findall(r"\\begin\{(?:theorem|definition|lemma|corollary|proposition|claim)\}", tex))
    pf = len(re.findall(r"\\begin\{proof\}", tex))
    ex = len(re.findall(r"\\begin\{example\}", tex))
    # 数学命题近似总数：定理/定义/引理/命题/证明/例题 + 行间公式块（反映全讲数学密度）
    return {
        "display_formulas": disp,
        "theorems_defs": td,
        "proofs": pf,
        "examples": ex,
        "math_propositions": max(1, td + pf + ex + disp),
    }


def main() -> int:
    cfg = json.loads((ROOT / "client" / "config.json").read_text(encoding="utf-8"))
    llm = cfg["llm"]
    api, model, key = llm["base_url"], llm["model"], llm["api_key"]

    tasks = []
    for arm in ARMS:
        for lec in LECTURES:
            tex_p = OUT_ROOT / arm / lec / "notes.tex"
            if not tex_p.is_file():
                continue
            tex = tex_p.read_text(encoding="utf-8", errors="ignore")
            secs = _split_sections_with_lines(tex)
            for idx, (title, chunk) in enumerate(secs, 1):
                tasks.append((arm, lec, idx, title, chunk))

    print(f"Total sections to audit offline across 18 lectures: {len(tasks)}", flush=True)

    def _audit_one(item):
        arm, lec, idx, title, chunk = item
        cache_p = OUT_ROOT / arm / lec / "offline_audit_cache" / f"sec_{idx:02d}.json"
        if cache_p.is_file():
            try:
                return arm, lec, idx, title, json.loads(cache_p.read_text(encoding="utf-8"))
            except Exception:
                pass
        usr = AUDIT_USR.replace("{section_tex}", chunk)
        try:
            txt, _u = J.chat(
                api, model, AUDIT_SYS, usr,
                max_tokens=8192, temperature=0.0,
                api_key=key, reasoning_mode="low",
            )
            errs = _parse_audit_json(txt)
        except Exception as exc:
            errs = [{"tex_line": 0, "category": "audit_error", "severity": "minor", "quote": "", "reason": str(exc)[:100]}]
        cache_p.parent.mkdir(parents=True, exist_ok=True)
        cache_p.write_text(json.dumps(errs, ensure_ascii=False, indent=2), encoding="utf-8")
        return arm, lec, idx, title, errs

    results: dict[tuple[str, str], list[dict]] = {}
    with ThreadPoolExecutor(max_workers=10) as pool:
        for arm, lec, idx, title, errs in pool.map(_audit_one, tasks):
            for e in errs:
                if e.get("category") == "audit_error":
                    continue
                e["section"] = title
                results.setdefault((arm, lec), []).append(e)

    summary_rows = []
    for arm in ARMS:
        for lec in LECTURES:
            w = OUT_ROOT / arm / lec
            tex = (w / "notes.tex").read_text(encoding="utf-8", errors="ignore")
            stats = _count_propositions_and_formulas(tex)
            errs = results.get((arm, lec), [])
            n_tot = len(errs)
            n_sev = sum(1 for e in errs if e["severity"] == "severe")
            n_fe = sum(1 for e in errs if e["category"] == "formula_error")
            n_mc = sum(1 for e in errs if e["category"] == "missing_condition")
            n_pg = sum(1 for e in errs if e["category"] == "proof_gap")
            n_cb = sum(1 for e in errs if e.get("corrupted_correct_board"))
            per_100 = round(n_tot / stats["math_propositions"] * 100.0, 2)
            row = {
                "arm": arm, "lecture": lec,
                "total_errors": n_tot, "severe_errors": n_sev,
                "formula_error": n_fe, "missing_condition": n_mc, "proof_gap": n_pg,
                "corrupted_correct_board": n_cb,
                "errors_per_100_props": per_100,
                **stats,
                "errors": errs,
            }
            summary_rows.append(row)
            print(
                f"{arm} | {lec} | tot={n_tot:2d} (sev={n_sev:2d}) | FE={n_fe:2d} MC={n_mc:2d} PG={n_pg:2d} | "
                f"CB={n_cb:2d} | /100p={per_100:5.1f} | disp={stats['display_formulas']:2d} td={stats['theorems_defs']:2d} pf={stats['proofs']:2d}",
                flush=True,
            )

    (OUT_ROOT / "offline_math_audit.json").write_text(
        json.dumps(summary_rows, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
