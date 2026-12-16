#!/usr/bin/env python3
"""Stage 3 困难章节配对 3 次独立重复实验（J vs K / L / M / P / R，严禁缓存复用）。

选取两个代表性困难章节（冻结同一份 fuse.json + plan.json）：
1. 2026-11-17 seg_01（二次型的矩阵表示与合同：J 组唯一严重错误「除环推广」所在节）
2. 2026-11-26 seg_11（辗转相除法与存在性：最密集证明与多项式带余除法算例节）

分别记账：生成成本、审计成本、重试成本，并记录真实模型调用次数。
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import re
import statistics
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "steps" / "06_json_to_tex"))

import content_inventory as CI  # noqa: E402
import course_ledger as CL  # noqa: E402
import json_to_tex as J  # noqa: E402
import plan as P  # noqa: E402
import section_complexity as SC  # noqa: E402
import structured_writer as SW  # noqa: E402
sys.path.insert(0, str(ROOT / "eval"))
import audit_grounded as AG  # noqa: E402

OUT = ROOT / "data/test/stage3_paired_20261216"
FROZEN_PLANS = ROOT / "data/test/paired_cejghi_20261216/frozen_plans"

AUDIT_SYS = (
    "你是严格且客观的大学高等代数数学审稿专家。"
    "请离线审查一节 LaTeX 讲义中的真实数学错误，严格输出合法 JSON（反斜杠双写），不要 markdown 围栏。"
)
AUDIT_USR = """\
请严格核查下面这节高等代数 LaTeX 讲义中的**真实数学错误**（只报告真正的数学错误；底域为数域默认特征为 0，勿误报正特征反例）：
- 分类：formula_error / missing_condition / proof_gap
- 严重度：severe（实质数学/公式/逻辑/推广到不成立的代数结构如非交换除环）或 minor（轻微边界未明说）
- 输出 JSON: {{"errors": [{{"category": "...", "severity": "severe|minor", "quote": "...", "reason": "..."}}]}}

【待审查讲义】
{tex}
"""


def _parse_errs(txt: str) -> list[dict]:
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", (txt or "").strip())
    for cand in (s, (re.search(r"\{.*\}", s, re.S) or [None])[0] if re.search(r"\{.*\}", s, re.S) else ""):
        if not cand:
            continue
        for c in (cand, re.sub(r'(?<!\\)\\(?![\\/"bfnrtu])', r"\\\\", cand)):
            try:
                obj = json.loads(c)
                return [
                    e for e in (obj.get("errors") or [])
                    if isinstance(e, dict) and e.get("category") in ("formula_error", "missing_condition", "proof_gap")
                ]
            except Exception:
                pass
    return []


def _load_frozen_section(lec: str, target_label: int):
    fuse_p = ROOT / "data/高等代数（I）-王立中" / lec / "fuse.json"
    plan_p = FROZEN_PLANS / f"{lec}.plan.json"
    fuse = json.loads(fuse_p.read_text(encoding="utf-8"))
    fp_doc = json.loads(plan_p.read_text(encoding="utf-8"))
    board, speech, figs = P.collect(fuse)
    board, _ = P._drop_ocr_counting_loops(board)
    raw_fp = P.parse_json(fp_doc.get("response") or "")
    plan_f, _ = P.validate(raw_fp, board, speech, legacy_dedup=False)
    new_fuse = P.apply(fuse, plan_f, board, speech, figs)
    segs, asr, _, _ = J.load_segments_fuse(new_fuse)
    seg = next(s for s in segs if int(s["label"]) == target_label)
    led_p = ROOT / "data/test/frozen_regression_20261216/J" / lec / "llm_raw/course_conventions.json"
    ledger = json.loads(led_p.read_text(encoding="utf-8"))
    sel_conv = CL.select_conventions_for_section(ledger, seg)
    conv_blk = CL.format_conventions_block(sel_conv)
    inv_items, _ = CI.build_section_inventory(seg)
    return {
        "lec": lec,
        "label": target_label,
        "title": (seg.get("_section") or {}).get("title"),
        "fuse_sha": hashlib.sha256(fuse_p.read_bytes()).hexdigest()[:12],
        "plan_sha": hashlib.sha256(plan_p.read_bytes()).hexdigest()[:12],
        "seg": seg,
        "asr": asr,
        "conv_blk": conv_blk,
        "inv_items": inv_items,
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ROOT / "client/config.json").read_text(encoding="utf-8"))
    llm = cfg["llm"]
    api, model, key = llm["base_url"], llm["model"], llm["api_key"]
    sys_p, usr_t = J.load_prompt(ROOT / "steps/06_json_to_tex/prompts/notes.zh.txt")

    targets = [
        _load_frozen_section("2026-11-17", 1),
        _load_frozen_section("2026-11-26", 11),
    ]
    for t in targets:
        comp = SC.score_section_complexity(t["seg"], n_conventions=len(t["conv_blk"].splitlines()))
        print(f"Target {t['lec']} seg_{t['label']:02d} ({t['title']}): complexity={comp}", flush=True)

    GROUPS = ("J", "K", "L", "M", "P", "R")
    tasks = [(g, t, rep) for g in GROUPS for t in targets for rep in (1, 2, 3)]

    def _run_one(item):
        g, t, rep = item
        seg = dict(t["seg"])
        seg["_conventions_block"] = t["conv_blk"]
        seg["_with_section_summary"] = True
        if g == "P":
            seg["_with_section_summary"] = J._should_generate_summary(seg, "adaptive")
        if g in ("L", "M"):
            seg["_inventory_items"] = t["inv_items"]
            seg["_inventory_block"] = CI.format_compact_inventory(t["inv_items"], enable_formula_macro=(g == "M"))

        mode, budget = "high", 32768
        if g == "K":
            sc = SC.score_section_complexity(seg, n_conventions=len(t["conv_blk"].splitlines()))
            mode, budget = sc["recommended_mode"], sc["recommended_budget"]

        json_ok = True
        json_err = ""
        if g == "R":
            prompt = J.build_prompt(seg, t["asr"]["segments"], usr_t) + "\n" + SW.STRUCTURED_USER_SUFFIX
            raw_txt, u = J.chat(api, model, SW.STRUCTURED_SYSTEM, prompt, max_tokens=budget, temperature=0.2, api_key=key, reasoning_mode=mode)
            doc, json_err = SW.parse_structured_json(raw_txt)
            if doc is None:
                json_ok = False
                clean = raw_txt
            else:
                clean = SW.render_structured_to_tex(doc)
        else:
            prompt = J.build_prompt(seg, t["asr"]["segments"], usr_t)
            raw_txt, u = J.chat(api, model, sys_p, prompt, max_tokens=budget, temperature=0.2, api_key=key, reasoning_mode=mode)
            clean = J.strip_fences(raw_txt)
            if g == "M":
                clean, _ = CI.resolve_formula_macros(clean, t["inv_items"])
            clean = J.fix_bare_latex(J.strip_fillers(J.sanitize_stray_ampersands(J.wrap_cjk_in_math(J.fix_glyphs(J.split_glued_inline_math(clean))))))

        (OUT / f"{g}_{t['lec']}_s{t['label']:02d}_r{rep}.tex").write_text(clean, encoding="utf-8")
        m = u.get("_meta") or {}
        in_tok = int(m.get("prompt_tokens") or 0)
        comp_tok = int(m.get("completion_tokens") or 0)
        reas_tok = int(m.get("reasoning_tokens") or 0)
        gen_cost = round((in_tok * 1.0 + comp_tok * 4.0) / 1e6, 5)

        brd_txt = "\n".join(f"[{r.get('src')}] {r.get('text')}" for r in (t["seg"].get("lines") or []))
        asr_txt = "\n".join(f"[{int(s.get('start') or 0)}s] {s.get('text')}" for s in (t["seg"].get("speech") or []))
        aud_res = AG.run_grounded_audit(
            tex=clean,
            board=brd_txt,
            asr=asr_txt,
            conventions=t["conv_blk"],
            chat_fn=lambda s_p, u_p: J.chat(api, model, s_p, u_p, max_tokens=8192, temperature=0.0, api_key=key, reasoning_mode="low"),
        )
        audit_cost = float(aud_res.get("audit_cost") or 0.0)
        errs = aud_res.get("errors") or []
        audit_ok = aud_res.get("audit_status") == "ok"

        row = {
            "group": g, "lec": t["lec"], "label": t["label"], "rep": rep,
            "mode": mode, "json_ok": json_ok, "json_err": json_err,
            "audit_status": aud_res.get("audit_status"),
            "parse_success": aud_res.get("parse_success"),
            "audit_attempts": aud_res.get("audit_attempts"),
            "tot_err": len(errs) if audit_ok else None,
            "sev_err": sum(1 for e in errs if e.get("severity") == "severe") if audit_ok else None,
            "fe": sum(1 for e in errs if e.get("category") == "formula_error") if audit_ok else None,
            "mc": sum(1 for e in errs if e.get("category") == "missing_condition") if audit_ok else None,
            "pg": sum(1 for e in errs if e.get("category") == "proof_gap") if audit_ok else None,
            "reas_tok": reas_tok, "body_tok": max(0, comp_tok - reas_tok),
            "chars": len(clean), "latency_s": round((m.get("latency_ms") or 0) / 1000.0, 1),
            "gen_cost": gen_cost, "audit_cost": audit_cost,
            "errors": errs,
        }
        print(
            f"  {g} {t['lec']} r{rep}: err={row['tot_err']} (sev={row['sev_err']}) | mode={mode} json_ok={json_ok} "
            f"| reas={reas_tok} body={row['body_tok']} chars={row['chars']} t={row['latency_s']}s gen=¥{gen_cost:.4f}",
            flush=True,
        )
        return row

    with ThreadPoolExecutor(max_workers=8) as pool:
        results = list(pool.map(_run_one, tasks))

    (OUT / "stage3_results.json").write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")

    gen_tot = sum(r["gen_cost"] for r in results)
    aud_tot = sum(r["audit_cost"] for r in results)
    print(f"\n=== Stage 3 Summary (36 gen calls ¥{gen_tot:.3f} + 36 audit calls ¥{aud_tot:.3f} = ¥{gen_tot+aud_tot:.3f}) ===")
    print(f"{'Grp':>3} | {'AudOK':>5} | {'TotErr(Mean±Std)':>16} | {'SevErr':>8} | {'JSON_OK':>7} | {'ReasTok':>7} | {'BodyTok':>7} | {'Lat(s)':>6} | {'GenCost':>8}")
    for g in GROUPS:
        rs = [r for r in results if r["group"] == g]
        ok_rs = [r for r in rs if r.get("audit_status") == "ok" and r["tot_err"] is not None]
        aok = f"{len(ok_rs)}/{len(rs)}"
        if ok_rs:
            tm = statistics.mean(r["tot_err"] for r in ok_rs)
            ts = statistics.stdev(r["tot_err"] for r in ok_rs) if len(ok_rs) >= 2 else 0.0
            sm = statistics.mean(r["sev_err"] for r in ok_rs)
            err_s = f"{tm:6.2f} ± {ts:6.2f}"
            sev_s = f"{sm:8.2f}"
        else:
            err_s = f"{'N/A':>16}"
            sev_s = f"{'N/A':>8}"
        jok = f"{sum(1 for r in rs if r['json_ok'])}/{len(rs)}"
        rk = int(statistics.mean(r["reas_tok"] for r in rs))
        bk = int(statistics.mean(r["body_tok"] for r in rs))
        lt = statistics.mean(r["latency_s"] for r in rs)
        gc = sum(r["gen_cost"] for r in rs)
        print(f"{g:>3} | {aok:>5} | {err_s} | {sev_s} | {jok:>7} | {rk:7d} | {bk:7d} | {lt:6.1f} | ¥{gc:7.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
