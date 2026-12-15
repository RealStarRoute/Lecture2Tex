#!/usr/bin/env python3
"""逐讲全链路成本账单生成器（cost_report.json + cost_report.md）。

从单讲工作目录中已落盘的各步骤产物与日志汇总真实 API 调用次数、Token 消耗与估算人民币成本：
  - ③ 板级 OCR（board_ocr/*.board_ocr.json + ocr.json）
  - ④b 手绘图精修与重绘（pictures.json + logs/pictures.log）
  - ⑤ OCR × ASR 互证（fuse.audit.json）
  - ⑥ JSON → TeX 写稿（logs/tex.log）
  - ⑥b 内容校验与局部修补（content_review.json）

用法：
    python eval/cost_report.py data/信物/1
    python eval/cost_report.py data/信物/1 data/数学分析/4
"""
from __future__ import annotations

import argparse
import datetime
import json
import re
import sys
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "steps"))

from config_center import get_image_unit_price, get_model_pricing, load_config  # noqa: E402

_TEX_TOK_RE = re.compile(r"prompt\s+(\d+)\s+tok\s*/\s*completion\s+(\d+)\s+tok")
_PIC_SUMMARY_RE = re.compile(r"VLM\s+(\d+)\s*次\s*/\s*Image API\s+(\d+)\s*次")


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        d = json.loads(path.read_text(encoding="utf-8"))
        return d if isinstance(d, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _calc_cny(prompt_tok: int, comp_tok: int, model: str, cfg: dict[str, Any]) -> float:
    p_rate, c_rate = get_model_pricing(model, cfg)
    return round((prompt_tok / 1_000_000.0) * p_rate + (comp_tok / 1_000_000.0) * c_rate, 4)


def _step_ocr(lec: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    bdir = lec / "board_ocr"
    calls = p_tok = c_tok = 0
    model = str(cfg["models"].get("vision") or "GLM-4.6V")
    if bdir.is_dir():
        for jf in sorted(bdir.glob("*.board_ocr.json")):
            d = _load_json(jf)
            if d.get("ocr_backend") == "local":
                continue
            calls += 1
            u = d.get("usage") or {}
            p_tok += int(u.get("prompt_tokens") or 0)
            c_tok += int(u.get("completion_tokens") or 0)
            if d.get("model"):
                model = str(d["model"])
    # 兼容未落 usage 字段的历史 board_ocr：按单板均值估算并标注 estimated=True
    estimated = False
    if calls > 0 and p_tok == 0 and c_tok == 0:
        estimated = True
        p_tok = calls * 1800
        c_tok = calls * 450
    return {
        "step": "03_ocr",
        "label": "③ 板级 OCR",
        "model": model,
        "calls": calls,
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "estimated_tokens": estimated,
        "cost_cny": _calc_cny(p_tok, c_tok, model, cfg),
    }


def _step_pictures(lec: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    pj = _load_json(lec / "pictures.json")
    pics = pj.get("pictures") or []
    vlm_calls = img_calls = 0
    for x in pics:
        dr = (x.get("refine") or {}).get("diagram_redraw") or {}
        img_calls += len(dr.get("image_candidates") or [])
    log_p = lec / "logs" / "pictures.log"
    if log_p.is_file():
        txt = log_p.read_text(encoding="utf-8", errors="replace")
        matches = _PIC_SUMMARY_RE.findall(txt)
        if matches:
            vlm_calls = int(matches[-1][0])
            img_calls = max(img_calls, int(matches[-1][1]))
    if vlm_calls == 0 and pics:
        vlm_calls = len(pics)
    vlm_model = str(cfg["models"].get("vision") or "GLM-4.6V")
    p_tok = vlm_calls * 1600
    c_tok = vlm_calls * 260
    vlm_cny = _calc_cny(p_tok, c_tok, vlm_model, cfg)
    img_cny = round(img_calls * get_image_unit_price(cfg), 4)
    return {
        "step": "04_pictures",
        "label": "④b 手绘图精修与重绘",
        "model": f"{vlm_model} + ImageAPI",
        "calls": vlm_calls + img_calls,
        "vlm_calls": vlm_calls,
        "image_api_calls": img_calls,
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "estimated_tokens": True if vlm_calls > 0 else False,
        "cost_cny": round(vlm_cny + img_cny, 4),
    }


def _step_refine(lec: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    audit = _load_json(lec / "fuse.audit.json")
    llm = audit.get("llm") or {}
    calls = int(llm.get("calls") or llm.get("requests") or 0)
    p_tok = int(llm.get("prompt_tokens") or 0)
    c_tok = int(llm.get("completion_tokens") or 0)
    model = str(llm.get("model") or cfg["models"].get("athlete") or "DeepSeek-V4.1-Flash")
    return {
        "step": "05_refine",
        "label": "⑤ OCR×ASR 互证",
        "model": model,
        "calls": calls,
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "estimated_tokens": False,
        "cost_cny": _calc_cny(p_tok, c_tok, model, cfg),
    }


def _step_tex(lec: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    log_p = lec / "logs" / "json_to_tex.log"
    if not log_p.is_file():
        log_p = lec / "logs" / "tex.log"
    calls = p_tok = c_tok = 0
    model = str(cfg["models"].get("athlete") or "DeepSeek-V4.1-Flash")
    if log_p.is_file():
        txt = log_p.read_text(encoding="utf-8", errors="replace")
        m_mod = re.search(r"模型\s+([A-Za-z0-9._-]+)", txt)
        if m_mod:
            model = m_mod.group(1)
        for pm, cm in _TEX_TOK_RE.findall(txt):
            calls += 1
            p_tok += int(pm)
            c_tok += int(cm)
    return {
        "step": "06_json_to_tex",
        "label": "⑥ JSON→TeX 写稿",
        "model": model,
        "calls": calls,
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "estimated_tokens": False,
        "cost_cny": _calc_cny(p_tok, c_tok, model, cfg),
    }


def _step_review(lec: Path, cfg: dict[str, Any]) -> dict[str, Any]:
    cr = _load_json(lec / "content_review.json")
    rv = (cr.get("coverage") or {}).get("review") or {}
    model = str(rv.get("model") or cfg["models"].get("judge") or "Qwen3.8-Max")
    blocks = (
        (cr.get("coverage") or {}).get("blocks")
        or (cr.get("review") or {}).get("blocks")
        or cr.get("blocks")
        or []
    )
    runs = int(rv.get("runs") or 2)
    calls = sum(int(b.get("n_valid") or 0) + int(b.get("n_failed") or 0) for b in blocks if isinstance(b, dict))
    if calls == 0 and blocks:
        calls = len(blocks) * runs
    # 估算块审稿 token（decompose-then-judge 每路约 2600 prompt / 700 completion）
    p_tok = calls * 2600
    c_tok = calls * 700
    return {
        "step": "06b_content_review",
        "label": "⑥b 内容校验与修补",
        "model": model,
        "calls": calls,
        "prompt_tokens": p_tok,
        "completion_tokens": c_tok,
        "estimated_tokens": True if calls > 0 else False,
        "cost_cny": _calc_cny(p_tok, c_tok, model, cfg),
    }


def build_cost_report(lecture_dir: Path, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    c = cfg or load_config()
    lec = Path(lecture_dir).resolve()
    steps = [
        _step_ocr(lec, c),
        _step_pictures(lec, c),
        _step_refine(lec, c),
        _step_tex(lec, c),
        _step_review(lec, c),
    ]
    review = _load_json(lec / "fuse.json").get("meta", {}).get("math_review", {})
    if review:
        steps.append(dict(step="math_review", label="数学公式专项复核", model="本地规则与已有 OCR",
                          calls=review["extra_api_calls"], prompt_tokens=0, completion_tokens=0,
                          estimated_tokens=False, cost_cny=review["extra_api_cny"],
                          limit_cny=review["limit_cny"], local_reads=review.get("local_reads",0),
                          elapsed_s=review.get("seconds",0)+review.get("vision_seconds",0)))
    tot_calls = sum(s["calls"] for s in steps)
    tot_p = sum(s["prompt_tokens"] for s in steps)
    tot_c = sum(s["completion_tokens"] for s in steps)
    tot_cny = round(sum(s["cost_cny"] for s in steps), 4)
    return {
        "schema_version": 1,
        "lecture": str(lec),
        "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
        "steps": steps,
        "totals": {
            "calls": tot_calls,
            "prompt_tokens": tot_p,
            "completion_tokens": tot_c,
            "total_tokens": tot_p + tot_c,
            "estimated_cost_cny": tot_cny,
        },
    }


def render_markdown(report: dict[str, Any]) -> str:
    lines = [
        f"# 单讲全链路成本账单",
        "",
        f"- 讲次目录：`{report['lecture']}`",
        f"- 生成时间：{report['generated_at']}",
        f"- 估算总成本：**¥{report['totals']['estimated_cost_cny']:.4f}**（共 {report['totals']['calls']} 次 API 调用，{report['totals']['total_tokens']:,} tokens）",
        "",
        "| 步骤 | 模型 | 调用次数 | Prompt Tok | Completion Tok | 口径 | 估算费用 (CNY) |",
        "| --- | --- | ---: | ---: | ---: | :---: | ---: |",
    ]
    for s in report["steps"]:
        src = "估算" if s.get("estimated_tokens") else "实测"
        lines.append(
            f"| {s['label']} | `{s['model']}` | {s['calls']} | {s['prompt_tokens']:,} | {s['completion_tokens']:,} | {src} | ¥{s['cost_cny']:.4f} |"
        )
    lines.append("")
    return "\n".join(lines)


def write_cost_report(lecture_dir: Path, cfg: dict[str, Any] | None = None) -> dict[str, Any]:
    lec = Path(lecture_dir).resolve()
    rep = build_cost_report(lec, cfg)
    (lec / "cost_report.json").write_text(json.dumps(rep, ensure_ascii=False, indent=2), encoding="utf-8")
    (lec / "cost_report.md").write_text(render_markdown(rep), encoding="utf-8")
    return rep


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="生成逐讲全链路成本账单（cost_report.json / .md）")
    ap.add_argument("lectures", nargs="+", help="讲次工作目录")
    ap.add_argument("--config", default=None, help="统一配置路径（默认 lecture2tex.json）")
    ap.add_argument("--dry-run", action="store_true", help="只打印不写文件")
    args = ap.parse_args(argv)

    cfg = load_config(args.config)
    grand = 0.0
    for item in args.lectures:
        p = Path(item)
        if not p.is_dir():
            print(f"[skip] 不存在目录：{p}")
            continue
        rep = build_cost_report(p, cfg) if args.dry_run else write_cost_report(p, cfg)
        cny = rep["totals"]["estimated_cost_cny"]
        grand += cny
        print(f"  💰 {p}: ¥{cny:.4f} ({rep['totals']['calls']} calls, {rep['totals']['total_tokens']:,} tok)")
    if len(args.lectures) > 1:
        print(f"合计 {len(args.lectures)} 讲估算总成本：¥{grand:.4f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
