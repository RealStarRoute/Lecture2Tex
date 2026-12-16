#!/usr/bin/env python3
"""第四阶段：6 个困难章节严格控制变量对照实验（J / L / O / S，仅 06，不调用 06b）。

控制变量：
- 6 个困难章节全部冻结同一份 seg（板书、ASR、时间范围、章节标题完全一致）：
  1. 高代 2026-11-17 s01（对角矩阵与合同变换，冻结 plan.json）
  2. 高代 2026-11-26 s11（多项式与带余除法/辗转相除，冻结 plan.json）
  3. 高代 2026-12-01 s04（唯一分解定理的唯一性归纳证明，冻结 plan.json）
  4. 数分 2026-12-02 s09（凸性与导函数单调性/严格不等号取极限，Stage 4 tier1）
  5. 数分 2026-12-09 不定积分与第一换元法（合并 fuse.json s28-s37）
  6. 高代 2026-12-10 s04（循环群生成元的证明/元素阶与次数，Stage 4 tier1）
- 4 个实验组（每次独立 API 调用，绝不复用缓存）：
  - J: high + 原账本 + 新 Prompt + always 小结
  - L: J + 修复后紧凑内容清单 (content_inventory v2)
  - O: L + 新版分层恢复作用域账本 (course_ledger v2)
  - S: O + 针对性数学写稿规则 (_domain_math_rules)
- 全部使用 audit_grounded.py（含原始板书 OCR + ASR + 数学约定 + 严格 audit_status + max_tokens=16384 + off 兜底）。
"""
from __future__ import annotations

import hashlib
import json
import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "steps" / "06_json_to_tex"))
sys.path.insert(0, str(ROOT / "eval"))

import audit_grounded as AG  # noqa: E402
import content_inventory as CI  # noqa: E402
import course_ledger as CL  # noqa: E402
import json_to_tex as J  # noqa: E402
import plan as P  # noqa: E402

OUT = ROOT / "data/test/hard_sections_v2_20261216"
FROZEN_PLANS = ROOT / "data/test/paired_cejghi_20261216/frozen_plans"
STAGE4_DIR = ROOT / "data/test/stage4_candidate_Q_20261216"
FROZEN_J_DIR = ROOT / "data/test/frozen_regression_20261216/J"


def _sha12(path: pathlib.Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()[:12] if path.is_file() else "none"


def _load_ledger_doc(path: pathlib.Path | None) -> dict:
    if not path or not path.is_file():
        return {"conventions": []}
    d = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(d, dict):
        return {"conventions": list(d.get("conventions") or [])}
    if isinstance(d, list):
        return {"conventions": d}
    return {"conventions": []}


def _load_frozen_plan_seg(lec: str, label: int, old_ledger_path: pathlib.Path | None):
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
    seg = next(s for s in segs if int(s["label"]) == label)
    old_led = _load_ledger_doc(old_ledger_path)
    return {
        "id": f"gaodai_{lec.replace('2026-', '').replace('-', '')}_s{label:02d}",
        "course": "高等代数",
        "lec": lec,
        "label": label,
        "title": (seg.get("_section") or {}).get("title") or f"s{label:02d}",
        "fuse_sha": _sha12(fuse_p),
        "plan_sha": _sha12(plan_p),
        "seg": seg,
        "all_segs": segs,
        "asr": asr,
        "old_ledger": old_led,
    }


def _load_tier1_seg(tag: str, course: str, lec: str, tier1_path: pathlib.Path, fuse_path: pathlib.Path, label: int, old_ledger_path: pathlib.Path | None):
    segs, asr = J.load_segments_tier1(tier1_path)
    seg = next(s for s in segs if int(s["label"]) == label)
    t1_doc = json.loads(tier1_path.read_text(encoding="utf-8"))
    sec_title = t1_doc["sections"][label - 1].get("title") or f"s{label:02d}"
    seg.setdefault("_section", {})["title"] = sec_title
    old_led = _load_ledger_doc(old_ledger_path)
    return {
        "id": f"{tag}_s{label:02d}",
        "course": course,
        "lec": lec,
        "label": label,
        "title": sec_title,
        "fuse_sha": _sha12(fuse_path),
        "plan_sha": _sha12(tier1_path),
        "seg": seg,
        "all_segs": segs,
        "asr": asr,
        "old_ledger": old_led,
    }


def _load_shufen_1209_integral_seg():
    fuse_p = ROOT / "data/数学分析（I）-王振富/2026-12-09/fuse.json"
    segs, asr, _, _ = J.load_segments_fuse(fuse_p)
    # 合并 label 28..37（不定积分计算与第一换元法）为一个完整困难节
    chosen = [s for s in segs if 28 <= int(s["label"]) <= 37]
    merged_lines = []
    merged_speech = []
    merged_figs = []
    for s in chosen:
        merged_lines.extend(s.get("lines") or [])
        merged_speech.extend(s.get("speech") or [])
        merged_figs.extend(s.get("figures") or [])
    seg = {
        "label": 28,
        "t0": chosen[0]["t0"],
        "t1": chosen[-1]["t1"],
        "lines": merged_lines,
        "speech": merged_speech,
        "figures": merged_figs,
        "prev_title": "不定积分的概念与原函数",
        "next_title": "第二换元法",
        "_section": {"title": "不定积分计算与第一换元法"},
    }
    return {
        "id": "shufen_1209_s28",
        "course": "数学分析",
        "lec": "2026-12-09",
        "label": 28,
        "title": "不定积分计算与第一换元法",
        "fuse_sha": _sha12(fuse_p),
        "plan_sha": "merged_28_37",
        "seg": seg,
        "all_segs": segs,
        "asr": asr,
        "old_ledger": {"conventions": []},
    }


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ROOT / "client/config.json").read_text(encoding="utf-8"))
    llm = cfg["llm"]
    api, model, key = llm["base_url"], llm["model"], llm["api_key"]
    sys_p, usr_t = J.load_prompt(ROOT / "steps/06_json_to_tex/prompts/notes.zh.txt")

    targets = [
        _load_frozen_plan_seg("2026-11-17", 1, FROZEN_J_DIR / "2026-11-17/llm_raw/course_conventions.json"),
        _load_frozen_plan_seg("2026-11-26", 11, FROZEN_J_DIR / "2026-11-26/llm_raw/course_conventions.json"),
        _load_frozen_plan_seg("2026-12-01", 4, FROZEN_J_DIR / "2026-12-01/llm_raw/course_conventions.json"),
        _load_tier1_seg(
            "shufen_1202", "数学分析", "2026-12-02",
            STAGE4_DIR / "gen_shufen_1202_15figs/tier1.json",
            ROOT / "data/数学分析（I）-王振富/2026-12-02/fuse.json",
            9,
            STAGE4_DIR / "gen_shufen_1202_15figs/llm_raw/course_conventions.json",
        ),
        _load_shufen_1209_integral_seg(),
        _load_tier1_seg(
            "gaodai_1210", "高等代数", "2026-12-10",
            STAGE4_DIR / "gen_gaodai_1210_finitefield/tier1.json",
            ROOT / "data/高等代数（I）-王立中/2026-12-10/fuse.json",
            4,
            STAGE4_DIR / "gen_gaodai_1210_finitefield/llm_raw/course_conventions.json",
        ),
    ]

    # Step 1: 为新版作用域账本（O/S 组）构建 course_ledger v2（有缓存则复用，含分层恢复统计）
    ledger_cost = 0.0
    ledger_stats_map = {}
    for t in targets:
        led_dir = OUT / "ledgers_v2" / t["id"]
        led_dir.mkdir(parents=True, exist_ok=True)
        # 若 Stage 4 已有非空账本且已恢复，或 11-26 有缓存的 raw fallback 可零成本恢复，优先走 extract_course_ledger
        cached_led = led_dir / "course_conventions.json"
        if cached_led.is_file():
            doc_c = _load_ledger_doc(cached_led)
            if doc_c["conventions"]:
                t["new_ledger"] = doc_c
                st_p = led_dir / "ledger_stats.json"
                ledger_stats_map[t["id"]] = json.loads(st_p.read_text(encoding="utf-8")) if st_p.is_file() else {"status": "cached"}
                print(f"Ledger v2 [{t['id']}]: cached -> {len(doc_c['conventions'])} items, ¥0.0000", flush=True)
                continue
        if t["id"] == "gaodai_1126_s11":
            raw_fb = STAGE4_DIR / "dev_gaodai_1126/llm_raw/course_ledger_fallback.raw.txt"
            if raw_fb.is_file():
                parsed = CL.parse_ledger_json(raw_fb.read_text(encoding="utf-8"))
                items = parsed.get("conventions") or []
                st = parsed.get("stats") or {}
                t["new_ledger"] = {"conventions": items}
                ledger_stats_map[t["id"]] = st
                (led_dir / "course_conventions.json").write_text(json.dumps(t["new_ledger"], ensure_ascii=False, indent=2), encoding="utf-8")
                (led_dir / "ledger_stats.json").write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")
                print(f"Ledger v2 [{t['id']}]: recovered from cached raw -> {len(items)} items ({st.get('status')}), ¥0.0000", flush=True)
                continue
        old_items = (t["old_ledger"] or {}).get("conventions") or []
        if len(old_items) >= 10:
            t["new_ledger"] = t["old_ledger"]
            ledger_stats_map[t["id"]] = {"status": "reused_valid", "accepted_count": len(old_items)}
            print(f"Ledger v2 [{t['id']}]: reused valid ledger -> {len(old_items)} items, ¥0.0000", flush=True)
            continue
        lc_box = [0.0]
        def _led_chat(s_p: str, u_p: str) -> str:
            txt, u = J.chat(api, model, s_p, u_p, max_tokens=8192, temperature=0.0, api_key=key, reasoning_mode="off")
            um = (u or {}).get("_meta") or {}
            lc_box[0] += (int(um.get("prompt_tokens") or 0) * 1.0 + int(um.get("completion_tokens") or 0) * 4.0) / 1e6
            return txt

        doc = CL.extract_course_ledger(t["all_segs"], chat_fn=_led_chat)
        items = doc.get("conventions") or []
        st = doc.get("stats") or {}
        t["new_ledger"] = {"conventions": items}
        (led_dir / "course_conventions.json").write_text(json.dumps(t["new_ledger"], ensure_ascii=False, indent=2), encoding="utf-8")
        (led_dir / "ledger_stats.json").write_text(json.dumps(st, ensure_ascii=False, indent=2), encoding="utf-8")
        ledger_cost += lc_box[0]
        ledger_stats_map[t["id"]] = st
        print(f"Ledger v2 [{t['id']}]: extracted -> {len(items)} items ({st.get('status')}, fallback={st.get('fallback_used')}), ¥{lc_box[0]:.4f}", flush=True)

    # 预计算每节内容清单 v2 和领域规则
    for t in targets:
        inv_items, _ = CI.build_section_inventory(t["seg"])
        t["inv_items"] = inv_items
        t["inv_block"] = CI.format_compact_inventory(inv_items, enable_formula_macro=False)
        t["domain_rules"] = J._domain_math_rules(t["seg"])
        print(
            f"Target {t['id']:16s} | lines={len(t['seg'].get('lines') or []):2d} "
            f"| inv_v2={len(inv_items):2d} | old_led={len((t['old_ledger'] or {}).get('conventions') or []):2d} "
            f"new_led={len((t['new_ledger'] or {}).get('conventions') or []):2d} "
            f"| dom_rules={'YES' if t['domain_rules'] else 'NO'}",
            flush=True,
        )

    GROUPS = ("J", "L", "O", "S")
    tasks = [(g, t) for g in GROUPS for t in targets]

    def _run_one(item):
        g, t = item
        seg = dict(t["seg"])
        use_new_led = g in ("O", "S")
        led = t["new_ledger"] if use_new_led else t["old_ledger"]
        sel = CL.select_conventions_for_section(led, seg) if led else []
        conv_blk = CL.format_conventions_block(sel)
        seg["_conventions_block"] = conv_blk
        seg["_inventory_block"] = t["inv_block"] if g in ("L", "O", "S") else ""
        seg["_with_section_summary"] = True
        seg["_domain_rules"] = t["domain_rules"] if g == "S" else ""

        asr_segs = t["asr"]["segments"] if isinstance(t["asr"], dict) and "segments" in t["asr"] else (t["asr"] or [])
        usr_p = J.build_prompt(seg, asr_segs, usr_t)
        if seg["_domain_rules"] and seg["_domain_rules"] not in usr_p:
            usr_p = usr_p + "\n\n" + seg["_domain_rules"]
        prompt_sha = hashlib.sha256(usr_p.encode("utf-8")).hexdigest()[:12]

        raw_tex, u = J.chat(
            api, model, sys_p, usr_p,
            max_tokens=32768, temperature=0.2, api_key=key, reasoning_mode="high",
        )
        m = u.get("_meta") or {}
        in_tok = int(m.get("prompt_tokens") or 0)
        comp_tok = int(m.get("completion_tokens") or 0)
        reas_tok = int(m.get("reasoning_tokens") or 0)
        gen_cost = round((in_tok * 1.0 + comp_tok * 4.0) / 1e6, 5)
        clean_tex = J.fix_bare_latex(
            J.strip_fillers(
                J.sanitize_stray_ampersands(
                    J.wrap_cjk_in_math(
                        J.fix_glyphs(
                            J.split_glued_inline_math(J.strip_fences(raw_tex))
                        )
                    )
                )
            )
        )
        out_tex = OUT / f"{g}_{t['id']}.tex"
        out_tex.write_text(clean_tex, encoding="utf-8")

        cov = CI.score_inventory_coverage(clean_tex, t["inv_items"])
        cov_tot = sum(v["total"] for v in cov.values())
        cov_hit = sum(v["hit"] for v in cov.values())
        cov_rate = round(cov_hit / cov_tot, 3) if cov_tot else 1.0

        brd = "\n".join(f"[{ln.get('src') or ''}] {ln.get('text') or ''}" for ln in seg.get("lines") or [])
        asr_txt = "\n".join(str(x.get("text") or "") if isinstance(x, dict) else str(x) for x in (seg.get("speech") or []))
        aud_res = AG.run_grounded_audit(
            tex=clean_tex, board=brd, asr=asr_txt, conventions=conv_blk,
            chat_fn=lambda s_p, u_p: J.chat(api, model, s_p, u_p, max_tokens=16384, temperature=0.0, api_key=key, reasoning_mode="low"),
            fallback_chat_fn=lambda s_p, u_p: J.chat(api, model, s_p, u_p, max_tokens=8192, temperature=0.0, api_key=key, reasoning_mode="off"),
        )
        errs = aud_res.get("errors") or []
        ok = aud_res.get("audit_status") == "ok"
        cb_errs = [e for e in errs if e.get("error_source") == "模型误改正确板书"]
        row = {
            "group": g, "target": t["id"], "course": t["course"], "title": t["title"],
            "fuse_sha": t["fuse_sha"], "plan_sha": t["plan_sha"], "prompt_sha": prompt_sha,
            "finish_reason": m.get("finish_reason"),
            "in_tok": in_tok, "reas_tok": reas_tok, "body_tok": max(0, comp_tok - reas_tok),
            "chars": len(clean_tex), "latency_s": round((m.get("latency_ms") or 0) / 1000.0, 1),
            "gen_cost": gen_cost, "audit_cost": float(aud_res.get("audit_cost") or 0.0),
            "inv_hit": cov_hit, "inv_total": cov_tot, "inv_rate": cov_rate,
            "audit_status": aud_res.get("audit_status"),
            "parse_success": aud_res.get("parse_success"),
            "audit_attempts": aud_res.get("audit_attempts"),
            "tot_err": len(errs) if ok else None,
            "sev_err": sum(1 for e in errs if e.get("severity") == "severe") if ok else None,
            "cb_err": len(cb_errs) if ok else None,
            "errors": errs,
        }
        print(
            f"  {g} {t['id']:16s} | aud={row['audit_status']:9s} err={row['tot_err']}(sev={row['sev_err']}) CB={row['cb_err']} "
            f"| inv={cov_hit}/{cov_tot}({cov_rate*100:4.1f}%) | chars={row['chars']:4d} t={row['latency_s']:4.1f}s "
            f"| gen=¥{gen_cost:.4f} aud=¥{row['audit_cost']:.4f}",
            flush=True,
        )
        return row

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(_run_one, tasks))

    gen_tot = sum(r["gen_cost"] for r in results)
    aud_tot = sum(r["audit_cost"] for r in results)
    summary = {
        "ledger_cost": round(ledger_cost, 5),
        "gen_cost": round(gen_tot, 5),
        "audit_cost": round(aud_tot, 5),
        "total_cost": round(ledger_cost + gen_tot + aud_tot, 5),
        "ledger_stats": ledger_stats_map,
        "results": results,
    }
    (OUT / "hard_sections_v2_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n=== Hard Sections v2 Summary (ledger=¥{ledger_cost:.4f} + gen=¥{gen_tot:.4f} + aud=¥{aud_tot:.4f} = ¥{summary['total_cost']:.4f}) ===")
    print(f"{'Grp':>3} | {'AudOK':>5} | {'ZeroErr':>7} | {'TotErr':>6} | {'SevErr':>6} | {'CB':>3} | {'InvCov':>7} | {'Chars':>6} | {'Lat(s)':>6} | {'GenCost':>8}")
    for g in GROUPS:
        rs = [r for r in results if r["group"] == g]
        oks = [r for r in rs if r["audit_status"] == "ok"]
        zeros = sum(1 for r in oks if r["tot_err"] == 0)
        te = sum(r["tot_err"] for r in oks)
        se = sum(r["sev_err"] for r in oks)
        cb = sum(r["cb_err"] for r in oks)
        ih = sum(r["inv_hit"] for r in rs)
        it = sum(r["inv_total"] for r in rs)
        ch = int(sum(r["chars"] for r in rs) / len(rs))
        lt = sum(r["latency_s"] for r in rs) / len(rs)
        gc = sum(r["gen_cost"] for r in rs)
        print(f"{g:>3} | {len(oks)}/{len(rs):<3} | {zeros}/{len(oks):<5} | {te:6d} | {se:6d} | {cb:3d} | {ih/it*100 if it else 100:6.1f}% | {ch:6d} | {lt:6.1f} | ¥{gc:7.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
