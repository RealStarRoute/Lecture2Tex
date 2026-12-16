#!/usr/bin/env python3
"""开发集 A–F 六组严格可控消融实验脚本（仅运行 06 → 07，绝不调用 06b）。

开发集：高等代数（I）-王立中 的 2026-11-26、2026-11-17、2026-12-01。
每讲复用完全相同的基线 fuse.json（校验 SHA256），各组缓存完全隔离：
  A: 完整原生产配置（原版 Prompt + --legacy-plan-dedup + off + 无约定 + 强制小结）
  B: 仅新版板书去重（原版 Prompt + 新版 plan.py 去重/计数死循环过滤 + off + 无约定 + 强制小结）
  C: B + 数学推理（原版 Prompt + 新版 plan.py + --reasoning-mode <mode> + 无约定 + 强制小结）
  D: C + 全讲数学约定（原版 Prompt + 新版 plan.py + 推理 + 全讲约定 + 强制小结）
  E: D + 新版数学写稿 Prompt（新版 Prompt + 新版 plan.py + 推理 + 全讲约定 + 强制小结）
  F: E + 取消强制本节小结（新版 Prompt + 新版 plan.py + 推理 + 全讲约定 + 取消强制小结）

注意：
- API 密钥从 client/config.json 读取并通过子进程环境变量 TIER2_API_KEY 传递，绝不上命令行也不打印；
- 不调用 06b，不使用任何已有错误答案指导生成。
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FORMAL_DIR = ROOT / "data" / "高等代数（I）-王立中"
DEV_LECTURES = ("2026-11-26", "2026-11-17", "2026-12-01")
NEW_PROMPT = ROOT / "steps" / "06_json_to_tex" / "prompts" / "notes.zh.txt"


def _sha256_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _ensure_orig_prompt(out_root: Path) -> Path:
    orig_p = out_root / "notes.orig.zh.txt"
    if not orig_p.is_file():
        r = subprocess.run(
            ["git", "show", "HEAD:steps/06_json_to_tex/prompts/notes.zh.txt"],
            capture_output=True, text=True, check=True, cwd=str(ROOT),
        )
        orig_p.write_text(r.stdout, encoding="utf-8")
    return orig_p


def _load_llm_config() -> tuple[str, str, str]:
    cfg = json.loads((ROOT / "client" / "config.json").read_text(encoding="utf-8"))
    llm = cfg.get("llm") or {}
    return str(llm.get("base_url") or ""), str(llm.get("model") or ""), str(llm.get("api_key") or "")


def _count_tex_metrics(tex_path: Path) -> dict:
    if not tex_path.is_file():
        return {}
    s = tex_path.read_text(encoding="utf-8", errors="ignore")
    theorems_defs = len(re.findall(r"\\begin\{(?:theorem|definition|lemma|corollary|proposition|claim)\}", s))
    proofs = len(re.findall(r"\\begin\{proof\}", s))
    examples = len(re.findall(r"\\begin\{example\}", s))
    display_f = len(re.findall(r"\\\[|\\begin\{(?:equation|align|gather)\*?\}", s))
    inline_f = len(re.findall(r"(?<!\\)\$[^$\n]+(?<!\\)\$", s))
    return {
        "chars": len(s),
        "lines": len(s.splitlines()),
        "sections": len(re.findall(r"\\section\*?\{", s)),
        "theorems_defs": theorems_defs,
        "proofs": proofs,
        "examples": examples,
        "propositions_est": theorems_defs + proofs + examples + display_f,
        "display_formulas": display_f,
        "inline_formulas": inline_f,
        "section_summaries": len(re.findall(r"\\paragraph\{本节小结\}", s)),
        "tbd_placeholders": len(re.findall(r"待核对", s)),
    }


def run_arm(arm: str, out_root: Path, api: str, model: str, api_key: str,
            reasoning_c: str, python_bin: str, tectonic_bin: str | None,
            lectures: tuple[str, ...], frozen_plan_dir: Path | None = None) -> list[dict]:
    orig_prompt = _ensure_orig_prompt(out_root)
    use_new_prompt = arm in ("E", "F")
    prompt_file = NEW_PROMPT if use_new_prompt else orig_prompt
    prompt_sha = _sha256_file(prompt_file)

    rows = []
    for lec in lectures:
        src_dir = FORMAL_DIR / lec
        work = out_root / arm / lec
        work.mkdir(parents=True, exist_ok=True)

        fuse_src = src_dir / "fuse.json"
        fuse_dst = work / "fuse.json"
        shutil.copy2(fuse_src, fuse_dst)
        fuse_sha = _sha256_file(fuse_dst)
        pic_dst = work / "pictures"
        if (src_dir / "pictures").is_dir():
            if pic_dst.is_symlink():
                pic_dst.unlink()
            if not pic_dst.exists():
                shutil.copytree(src_dir / "pictures", pic_dst)

        eff_reasoning = "off" if arm in ("A", "B") else ("high" if arm in ("I", "J") else reasoning_c)
        use_legacy_plan = (arm == "A")
        use_ledger = arm in ("D", "E", "F", "J")
        use_summary = arm in ("A", "B", "C", "D", "E", "G", "I", "J")
        use_new_prompt = arm in ("E", "F", "G", "H", "I", "J")
        prompt_file = NEW_PROMPT if use_new_prompt else orig_prompt
        prompt_sha = _sha256_file(prompt_file)

        cmd06 = [
            python_bin, "-u", str(ROOT / "steps" / "06_json_to_tex" / "json_to_tex.py"),
            str(work), "--api", api, "--model", model,
            "--prompt-file", str(prompt_file),
            "--mark-mode", "copy", "--out", str(work / "notes.tex"),
            "--max-tokens", "8192", "--workers", "6",
            "--reasoning-mode", eff_reasoning,
        ]
        if use_legacy_plan:
            cmd06.append("--legacy-plan-dedup")
        if not use_ledger:
            cmd06.append("--no-course-ledger")
        if use_summary:
            cmd06.append("--with-section-summary")
        frozen_plan_sha = ""
        if frozen_plan_dir:
            fp = frozen_plan_dir / f"{lec}.plan.json"
            if fp.is_file():
                cmd06 += ["--frozen-plan", str(fp)]
                frozen_plan_sha = _sha256_file(fp)

        arm_cfg = {
            "arm": arm,
            "lecture": lec,
            "api": api,
            "model": model,
            "fuse_sha256": fuse_sha,
            "frozen_plan_sha256": frozen_plan_sha,
            "prompt_file": str(prompt_file),
            "prompt_sha256": prompt_sha,
            "reasoning_mode": eff_reasoning,
            "legacy_plan_dedup": use_legacy_plan,
            "course_ledger": use_ledger,
            "with_section_summary": use_summary,
        }
        (work / "arm_config.json").write_text(json.dumps(arm_cfg, ensure_ascii=False, indent=2), encoding="utf-8")

        env = os.environ.copy()
        env["TIER2_API_KEY"] = api_key
        env.pop("TIER2_REASONING_MODE", None)
        env.pop("TIER2_REASONING_EFFORT", None)
        if tectonic_bin:
            env["TECTONIC"] = tectonic_bin

        t0 = time.monotonic()
        r06 = subprocess.run(cmd06, capture_output=True, text=True, cwd=str(ROOT), env=env)
        dt06 = round(time.monotonic() - t0, 1)
        (work / "06.log").write_text((r06.stdout or "") + "\n" + (r06.stderr or ""), encoding="utf-8")

        rc07 = -1
        dt07 = 0.0
        pdf_exists = False
        if r06.returncode == 0 and (work / "notes.tex").is_file():
            cmd07 = [
                python_bin, "-u", str(ROOT / "steps" / "07_tex_to_pdf" / "tex_to_pdf.py"),
                str(work / "notes.tex"), "--outdir", str(work / "build"),
            ]
            if tectonic_bin:
                cmd07 += ["--engine", tectonic_bin]
            t1 = time.monotonic()
            r07 = subprocess.run(cmd07, capture_output=True, text=True, cwd=str(ROOT), env=env)
            dt07 = round(time.monotonic() - t1, 1)
            rc07 = r07.returncode
            (work / "07.log").write_text((r07.stdout or "") + "\n" + (r07.stderr or ""), encoding="utf-8")
            pdf_exists = any((work / "build").glob("*.pdf"))

        tele_p = work / "llm_raw" / "run_telemetry.json"
        tele = json.loads(tele_p.read_text(encoding="utf-8")) if tele_p.is_file() else {}
        totals = tele.get("totals") or {}
        in_tok = int(totals.get("prompt_tokens") or 0)
        out_tok = int(totals.get("completion_tokens") or 0)
        reas_tok = int(totals.get("reasoning_tokens") or 0)
        est_cost = round((in_tok * 1.0 + out_tok * 4.0) / 1e6, 4)

        plan_p = work / "plan.json"
        plan_doc = json.loads(plan_p.read_text(encoding="utf-8")) if plan_p.is_file() else {}

        row = {
            "arm": arm,
            "lecture": lec,
            "fuse_sha256": fuse_sha[:12],
            "prompt_sha256": prompt_sha[:12],
            "reasoning_mode": eff_reasoning,
            "rc06": r06.returncode,
            "rc07": rc07,
            "pdf_exists": pdf_exists,
            "elapsed_06_s": dt06,
            "elapsed_07_s": dt07,
            "prompt_tokens": in_tok,
            "completion_tokens": out_tok,
            "reasoning_tokens": reas_tok,
            "body_tokens": max(0, out_tok - reas_tok),
            "truncated_calls": int(totals.get("truncated_calls") or 0),
            "first_compile_ok": totals.get("first_compile_ok"),
            "section_writes": totals.get("section_writes"),
            "est_cost_cny": est_cost,
            "board_stats": plan_doc.get("board_stats") or {},
            "dropped_counting_loop": plan_doc.get("dropped_counting_loop", 0),
            "tex_metrics": _count_tex_metrics(work / "notes.tex"),
        }
        rows.append(row)
        print(json.dumps(row, ensure_ascii=False), flush=True)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser(description="高代开发集 A–F 六组严格可控消融实验（仅 06→07）")
    ap.add_argument("--arms", default="A,B,C,D,E,F")
    ap.add_argument("--lectures", default=",".join(DEV_LECTURES))
    ap.add_argument("--out-root", default=str(ROOT / "data" / "test" / "gen_opt_ablation_20261215"))
    ap.add_argument("--reasoning-mode", default="high", choices=("low", "default", "high"))
    ap.add_argument("--python", default=sys.executable)
    ap.add_argument("--tectonic", default="/home/tichec/bin/tectonic")
    ap.add_argument("--frozen-plan-dir", default=None, help="冻结 plan.json 所在目录（含 <lecture>.plan.json）")
    args = ap.parse_args()

    api, model, api_key = _load_llm_config()
    if not api or not api_key:
        raise SystemExit("❌ 未能从 client/config.json 读取有效端点与密钥")

    out_root = Path(args.out_root)
    out_root.mkdir(parents=True, exist_ok=True)
    frozen_dir = Path(args.frozen_plan_dir) if args.frozen_plan_dir else None
    lectures = tuple(x.strip() for x in args.lectures.split(",") if x.strip())
    all_rows = []
    for arm in [a.strip().upper() for a in args.arms.split(",") if a.strip()]:
        all_rows.extend(run_arm(
            arm, out_root, api, model, api_key,
            args.reasoning_mode, args.python, args.tectonic, lectures,
            frozen_plan_dir=frozen_dir,
        ))
    summary_p = out_root / "ablation_summary.json"
    existing = []
    if summary_p.is_file():
        try:
            existing = json.loads(summary_p.read_text(encoding="utf-8"))
        except Exception:
            existing = []
    merged = {(r["arm"], r["lecture"]): r for r in existing}
    for r in all_rows:
        merged[(r["arm"], r["lecture"])] = r
    summary_p.write_text(
        json.dumps(list(merged.values()), ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
