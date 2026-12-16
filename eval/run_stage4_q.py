#!/usr/bin/env python3
"""Stage 4：最终候选配置 Q 的冻结三讲回归 + 多图/跨学科泛化回归（仅 06→07，不调用 06b）。

Q 配置（基于 Stage 3 实证筛选）：
  - adaptive 四维动态推理（default/high 预算均为 32768 防截断，低复杂度节走 low 降耗）
  - 紧凑数学内容清单（--content-inventory，Stage 3 6/6 全 0 错冠军）
  - 证据分级作用域账本（course_ledger v2，仅注入 explicit/derived）
  - 新版严谨 Prompt（含跨代数结构推广核验）
  - adaptive 小结（--section-summary adaptive）
  - Stage 1 无损后处理 stage_guard

测试集：
  1. 三讲冻结开发集（复用与 J 完全相同的 fuse.json + frozen plan.json）：高代 11-26、11-17、12-01
  2. 两讲独立泛化集（未参与优化）：数学分析 2026-12-02（15 图多图样本）、高等代数 2026-12-10（有限域与元素阶）
"""
from __future__ import annotations

import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "steps" / "06_json_to_tex"))
sys.path.insert(0, str(ROOT / "eval"))
import json_to_tex as J  # noqa: E402
import audit_grounded as AG  # noqa: E402

OUT_ROOT = ROOT / "data/test/stage4_candidate_Q_20261216"
FROZEN_PLANS = ROOT / "data/test/paired_cejghi_20261216/frozen_plans"

LECTURES = [
    ("dev_gaodai_1126", ROOT / "data/高等代数（I）-王立中/2026-11-26", FROZEN_PLANS / "2026-11-26.plan.json"),
    ("dev_gaodai_1117", ROOT / "data/高等代数（I）-王立中/2026-11-17", FROZEN_PLANS / "2026-11-17.plan.json"),
    ("dev_gaodai_1201", ROOT / "data/高等代数（I）-王立中/2026-12-01", FROZEN_PLANS / "2026-12-01.plan.json"),
    ("gen_shufen_1202_15figs", ROOT / "data/数学分析（I）-王振富/2026-12-02", None),
    ("gen_gaodai_1210_finitefield", ROOT / "data/高等代数（I）-王立中/2026-12-10", None),
]

def _extract_section_evidence(work: pathlib.Path, sec_idx: int) -> tuple[str, str, str]:
    """从 llm_raw/seg_XX.prompt.txt 提取该节实际收到的板书、ASR 与数学约定。"""
    p = work / "llm_raw" / f"seg_{sec_idx:02d}.prompt.txt"
    if not p.is_file():
        return "", "", ""
    txt = p.read_text(encoding="utf-8", errors="ignore")
    def _grab(marker: str, stops: tuple[str, ...]) -> str:
        i = txt.find(marker)
        if i < 0:
            return ""
        rest = txt[i + len(marker):]
        end = len(rest)
        for st in stops:
            j = rest.find(st)
            if j >= 0 and j < end:
                end = j
        return rest[:end].strip()
    conv = _grab("【全讲数学约定与前文前置结论", ("\n【",))
    brd = _grab("【板书（整洁顺序", ("\n【",))
    asr = _grab("【讲授转写", ("\n【",))
    return brd, asr, conv


def _split_secs(tex: str):
    lines = tex.splitlines()
    starts = [i for i, ln in enumerate(lines) if re.match(r"^\s*\\section\*?\{", ln)]
    out = []
    for k, st in enumerate(starts):
        ed = starts[k + 1] if k + 1 < len(starts) else len(lines)
        chunk = "\n".join(f"L{i+1}: {lines[i]}" for i in range(st, ed) if r"\end{document}" not in lines[i])
        m = re.search(r"\\section\*?\{([^}]+)\}", lines[st])
        out.append((m.group(1) if m else f"S{k+1}", chunk))
    return out


def main() -> int:
    OUT_ROOT.mkdir(parents=True, exist_ok=True)
    cfg = json.loads((ROOT / "client/config.json").read_text(encoding="utf-8"))
    llm = cfg["llm"]
    api, model, key = llm["base_url"], llm["model"], llm["api_key"]
    env = os.environ.copy()
    env["TIER2_API_KEY"] = key
    env["TECTONIC"] = "/home/tichec/bin/tectonic"
    env.pop("TIER2_REASONING_MODE", None)
    env.pop("TIER2_REASONING_EFFORT", None)

    summary = []
    for tag, src_dir, frozen_plan in LECTURES:
        work = OUT_ROOT / tag
        work.mkdir(parents=True, exist_ok=True)
        shutil.copy2(src_dir / "fuse.json", work / "fuse.json")
        if (src_dir / "pictures").is_dir() and not (work / "pictures").exists():
            shutil.copytree(src_dir / "pictures", work / "pictures")

        cmd06 = [
            sys.executable, "-u", str(ROOT / "steps/06_json_to_tex/json_to_tex.py"),
            str(work), "--api", api, "--model", model,
            "--mark-mode", "copy", "--out", str(work / "notes.tex"),
            "--max-tokens", "8192", "--workers", "6",
            "--reasoning-mode", "adaptive",
            "--course-ledger",
            "--content-inventory",
            "--section-summary", "adaptive",
        ]
        if frozen_plan and frozen_plan.is_file():
            cmd06 += ["--frozen-plan", str(frozen_plan)]

        t0 = time.monotonic()
        r06 = subprocess.run(cmd06, capture_output=True, text=True, cwd=str(ROOT), env=env)
        dt06 = round(time.monotonic() - t0, 1)
        (work / "06.log").write_text((r06.stdout or "") + "\n" + (r06.stderr or ""), encoding="utf-8")

        rc07 = -1
        pdf_ok = False
        if r06.returncode == 0 and (work / "notes.tex").is_file():
            r07 = subprocess.run(
                [sys.executable, "-u", str(ROOT / "steps/07_tex_to_pdf/tex_to_pdf.py"),
                 str(work / "notes.tex"), "--outdir", str(work / "build"), "--engine", "/home/tichec/bin/tectonic"],
                capture_output=True, text=True, cwd=str(ROOT), env=env,
            )
            rc07 = r07.returncode
            (work / "07.log").write_text((r07.stdout or "") + "\n" + (r07.stderr or ""), encoding="utf-8")
            pdf_ok = any((work / "build").glob("*.pdf"))

        tele = json.loads((work / "llm_raw/run_telemetry.json").read_text(encoding="utf-8")) if (work / "llm_raw/run_telemetry.json").is_file() else {}
        sdiff = json.loads((work / "llm_raw/stages/stage_diff_report.json").read_text(encoding="utf-8")) if (work / "llm_raw/stages/stage_diff_report.json").is_file() else {}
        totals = tele.get("totals") or {}
        in_t, out_t, reas_t = int(totals.get("prompt_tokens") or 0), int(totals.get("completion_tokens") or 0), int(totals.get("reasoning_tokens") or 0)
        gen_cost = round((in_t * 1.0 + out_t * 4.0) / 1e6, 4)

        tex = (work / "notes.tex").read_text(encoding="utf-8") if (work / "notes.tex").is_file() else ""
        n_figs = len(re.findall(r"\\includegraphics", tex))
        n_tbd = len(re.findall(r"待核对", tex))

        # Offline independent grounded math audit (passes original board OCR + ASR + conventions)
        errs_all = []
        audit_sections = []
        audit_cost = 0.0
        if tex:
            secs = _split_secs(tex)
            def _aud(item):
                idx, (title, chunk) = item
                brd, asr, conv = _extract_section_evidence(work, idx + 1)
                res = AG.run_grounded_audit(
                    tex=chunk,
                    board=brd,
                    asr=asr,
                    conventions=conv,
                    chat_fn=lambda s_p, u_p: J.chat(api, model, s_p, u_p, max_tokens=8192, temperature=0.0, api_key=key, reasoning_mode="low"),
                )
                es = res.get("errors") or []
                for e in es:
                    e["section"] = title
                return {
                    "section": title,
                    "audit_status": res.get("audit_status"),
                    "parse_success": res.get("parse_success"),
                    "finish_reason": res.get("finish_reason"),
                    "audit_attempts": res.get("audit_attempts"),
                    "error_count": len(es) if res.get("audit_status") == "ok" else None,
                }, es, float(res.get("audit_cost") or 0.0)
            with ThreadPoolExecutor(max_workers=8) as pool:
                for sec_meta, es, c in pool.map(_aud, enumerate(secs)):
                    audit_sections.append(sec_meta)
                    if sec_meta["audit_status"] == "ok":
                        errs_all.extend(es)
                    audit_cost += c

        audit_ok_cnt = sum(1 for s in audit_sections if s.get("audit_status") == "ok")
        audit_all_ok = bool(audit_sections) and (audit_ok_cnt == len(audit_sections))
        row = {
            "tag": tag, "rc06": r06.returncode, "rc07": rc07, "pdf_ok": pdf_ok,
            "elapsed_06_s": dt06, "chars": len(tex), "figs_in_tex": n_figs, "tbd": n_tbd,
            "ledger_count": tele.get("ledger_count", 0),
            "first_compile_ok": totals.get("first_compile_ok"),
            "section_writes": totals.get("section_writes"),
            "thinking_status": tele.get("thinking_status_counts") or {},
            "stage_diff_summary": sdiff.get("summary") or {},
            "in_tok": in_t, "out_tok": out_t, "reas_tok": reas_t,
            "gen_cost": gen_cost, "audit_cost": round(audit_cost, 4),
            "audit_ok_sections": f"{audit_ok_cnt}/{len(audit_sections)}",
            "audit_all_ok": audit_all_ok,
            "audit_sections": audit_sections,
            "tot_err": len(errs_all) if audit_all_ok else None,
            "sev_err": sum(1 for e in errs_all if e.get("severity") == "severe") if audit_all_ok else None,
            "cb": sum(1 for e in errs_all if e.get("error_source") == "模型误改正确板书") if audit_all_ok else None,
            "errors": errs_all,
        }
        summary.append(row)
        print(
            f"Q | {tag:28s} | PDF={pdf_ok} 1st={row['first_compile_ok']}/{row['section_writes']} | "
            f"AudOK={row['audit_ok_sections']} | t={dt06:5.1f}s | err={row['tot_err']}(sev={row['sev_err']}) CB={row['cb']} | "
            f"chars={len(tex):5d} figs={n_figs:2d} | gen=¥{gen_cost:.3f} aud=¥{audit_cost:.3f}",
            flush=True,
        )

    (OUT_ROOT / "stage4_Q_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
