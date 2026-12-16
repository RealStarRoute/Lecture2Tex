#!/usr/bin/env python3
"""对 Stage 3 已保存的 J、L 组 12 份 .tex 执行有依据离线重审（不重新生成，不调用 06b）。"""
from __future__ import annotations

import json
import pathlib
import sys
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "steps" / "06_json_to_tex"))
sys.path.insert(0, str(ROOT / "eval"))

import json_to_tex as J  # noqa: E402
import audit_grounded as AG  # noqa: E402
import run_stage3_paired as S3  # noqa: E402

STAGE3_DIR = ROOT / "data/test/stage3_paired_20261216"


def main() -> int:
    cfg = json.loads((ROOT / "client/config.json").read_text(encoding="utf-8"))
    llm = cfg["llm"]
    api, model, key = llm["base_url"], llm["model"], llm["api_key"]

    targets = {
        ("2026-11-17", 1): S3._load_frozen_section("2026-11-17", 1),
        ("2026-11-26", 11): S3._load_frozen_section("2026-11-26", 11),
    }

    jobs = []
    for grp in ("J", "L"):
        for (lec, lbl) in (("2026-11-17", 1), ("2026-11-26", 11)):
            for rep in (1, 2, 3):
                tp = STAGE3_DIR / f"{grp}_{lec}_s{lbl:02d}_r{rep}.tex"
                if tp.is_file():
                    jobs.append((grp, lec, lbl, rep, tp))

    def _run(job):
        grp, lec, lbl, rep, tp = job
        tex = tp.read_text(encoding="utf-8")
        t = targets[(lec, lbl)]
        seg = t["seg"]
        brd = "\n".join(f"[{ln.get('src') or ''}] {ln.get('text') or ''}" for ln in seg.get("lines") or [])
        asr = "\n".join(
            str(u.get("text") or "") if isinstance(u, dict) else str(u)
            for u in (seg.get("speech") or [])
        )
        res = AG.run_grounded_audit(
            tex=tex, board=brd, asr=asr, conventions=t["conv_blk"],
            chat_fn=lambda s_p, u_p: J.chat(
                api, model, s_p, u_p, max_tokens=8192, temperature=0.0, api_key=key, reasoning_mode="low"
            ),
        )
        errs = res.get("errors") or []
        ok = res.get("audit_status") == "ok"
        print(
            f"  {grp} {lec} s{lbl:02d} r{rep} | status={res.get('audit_status'):12s} att={res.get('audit_attempts')} "
            f"| err={len(errs) if ok else 'N/A'} sev={sum(1 for e in errs if e.get('severity')=='severe') if ok else 'N/A'} "
            f"| cost=¥{res.get('audit_cost', 0):.4f}",
            flush=True,
        )
        return {
            "group": grp, "lec": lec, "label": lbl, "rep": rep, "tex_file": str(tp),
            "audit_status": res.get("audit_status"),
            "parse_success": res.get("parse_success"),
            "finish_reason": res.get("finish_reason"),
            "audit_attempts": res.get("audit_attempts"),
            "audit_cost": res.get("audit_cost"),
            "tot_err": len(errs) if ok else None,
            "sev_err": sum(1 for e in errs if e.get("severity") == "severe") if ok else None,
            "errors": errs,
        }

    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = list(pool.map(_run, jobs))

    out_p = STAGE3_DIR / "stage3_grounded_reaudit_JL.json"
    out_p.write_text(json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8")
    tot_cost = sum(float(r.get("audit_cost") or 0) for r in rows)
    print(f"\nSaved {out_p} | total_audit_cost=¥{tot_cost:.4f}")
    for grp in ("J", "L"):
        rs = [r for r in rows if r["group"] == grp]
        oks = [r for r in rs if r["audit_status"] == "ok"]
        te = sum(r["tot_err"] for r in oks)
        se = sum(r["sev_err"] for r in oks)
        zeros = sum(1 for r in oks if r["tot_err"] == 0)
        cb = sum(1 for r in oks for e in r["errors"] if e.get("error_source") == "模型误改正确板书")
        print(f"  Group {grp}: audit_ok={len(oks)}/{len(rs)}, zero_err={zeros}/{len(oks)}, tot_err={te}, sev_err={se}, corrupted_board={cb}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
