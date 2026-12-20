"""显卡整讲验收。固定分块，独立复核无结果或缺账单均不放行。

用法：python eval/lecture_acceptance.py 讲次目录
外部测量文件 events.jsonl 为各次尝试的开始/结束记录（秒），billing.jsonl
按上游调用记录 t、stage、status、cny、peak。复核文件 inspection.json
应绑定 notes_sha256，并逐块记录 start、end、verdict、reason。
"""
from __future__ import annotations

import hashlib
import json
import math
import re
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"steps/06b_content_review"))
import content_review as cr


def read(path):
    return json.loads(path.read_text("utf8"))


def rows(path):
    return [json.loads(line) for line in path.read_text("utf8").splitlines() if line.strip()]


def snapshot(work):
    notes = work / "notes.tex"
    scan = cr.scan_notes(notes)
    blocks = cr.build_blocks(scan, max_lines=80, max_chars=6000)
    # 相邻章节之间的分包标识可能单独成块，不能充当正确样本。
    blocks = [b for b in blocks if any(x["text"].strip() and not x["text"].lstrip().startswith("%")
                                       for x in b["lines"])]
    return dict(notes_sha256=hashlib.sha256(notes.read_bytes()).hexdigest(),
                blocks=[dict(start=b["lines"][0]["line"], end=b["lines"][-1]["line"],
                             title=b["title"], verdict="unknown", reason="") for b in blocks])


def score(inspection, fixed):
    if inspection.get("notes_sha256") != fixed["notes_sha256"]:
        raise ValueError("复核稿件版本不一致")
    observed = inspection["blocks"]
    if not observed or [(b["start"], b["end"]) for b in observed] != [
            (b["start"], b["end"]) for b in fixed["blocks"]]:
        raise ValueError("复核分块与固定分块不一致")
    wrong = missing = 0
    for b in observed:
        if not b.get("reason", "").strip() or b["verdict"] not in ("ok", "error"):
            missing += 1
        elif b["verdict"] == "error":
            wrong += 1
    return dict(total=len(observed), errors=wrong, unverified=missing,
                error_pct=round(100*wrong/len(observed), 3) if not missing else None,
                quality_ok=not missing and wrong*20 < len(observed))


def measure(events, bills):
    if not events or not bills:
        raise ValueError("缺测量数据")
    starts = [a for a in events if "finish" not in a]
    ends = [a for a in events if "finish" in a]
    if not starts or not ends or starts[0].get("skip") or ends[-1].get("rc") != 0:
        raise ValueError("必须从视频完整运行到成功退出")
    t, end = starts[0]["start"], ends[-1]["finish"]
    if (not math.isfinite(end-t) or not 0 < end-t or len(starts) != len(ends)
            or starts != events[::2] or ends != events[1::2]
            or any(a.get("video") != starts[0].get("video") for a in events)
            or any(not math.isfinite(a["start"]) or not math.isfinite(a["finish"]) for a in ends)
            or any(a["start"] < b["finish"] for a,b in zip(starts[1:],ends)) or
            any(a["start"] != b["start"] or b["finish"] < b["start"] for a,b in zip(starts,ends))):
        raise ValueError("计时记录不完整")
    totals = {}
    unknown = 0
    for row in bills:
        val = row.get("cny")
        if not any(a["start"] <= row["t"] <= a["finish"] for a in ends):
            raise ValueError("账单时间与运行窗口不一致")
        if (not isinstance(val,(float,int)) or not math.isfinite(val) or val < 0
                or not isinstance(row.get("peak"),(float,int)) or not math.isfinite(row["peak"]) or row["peak"]<0):
            unknown += 1
            continue
        key = row["stage"]
        rec = totals.setdefault(key, dict(calls=0,cny=0,peak=0))
        rec["calls"] += 1
        rec["cny"] += val
        rec["peak"] += row["peak"]
    price = math.fsum(r["cny"] for r in bills if isinstance(r.get("cny"), (float,int))
                      and math.isfinite(r["cny"]) and r["cny"] >= 0)
    peak = math.fsum(r["peak"] for r in bills if isinstance(r.get("peak"), (float,int))
                     and math.isfinite(r["peak"]) and r["peak"] >= 0)
    return dict(seconds=round(end-t,3), time_ok=end-t<2400, attempts=len(starts),
                billed=len(bills)-unknown, unpriced=unknown, estimated_cny=round(price,6),
                estimated_peak_cny=round(peak,6), cost_ok=not unknown and price<1.5,
                peak_ok=not unknown and peak<1.5, stages=totals)


def both_judges_logged(review, usage):
    """仅以审校/纠错阶段可对账的实际调用为准。写稿和 OCR 不能充当裁判。"""
    expected = {review.get("model"), review.get("second_judge")}
    used = {row.get("model") for row in usage
            if re.search(r"内容校验|局部纠错|^review$|^content_review$", str(row.get("stage", "")))
            and (row.get("usage") or {}).get("prompt_tokens", 0)}
    return len(expected) == 2 and all(expected) and expected <= used


def assess(work):
    fixed = snapshot(work)
    inspection = work/"inspection.json"
    check = read(inspection) if inspection.exists() else fixed
    result = {**measure(rows(work/"events.jsonl"), rows(work/"billing.jsonl")), **score(check, fixed)}
    report = read(work/"content_review.json")
    review = report["coverage"]["review"]
    coverage = report["coverage"]["blocks"]
    result["notes_sha256"] = fixed["notes_sha256"]
    result["review_ok"] = (review.get("second_judge") and review.get("second_judge") != review.get("model")
                            and report["status"]=="pass" and review["status"]=="ok"
                            and review["runs"]>=2 and coverage["failed"]==0
                            and coverage["reviewed"]==coverage["total"]>0
                            and coverage["reviewed_lines"]==coverage["lines"]>0
                            and report["compile_status"]=="allowed"
                            and report["notes"]["sha256"]==fixed["notes_sha256"]
                            and not report["confirmed_errors"])
    meta = read(work/"dsh_work/dsh_telemetry.json")
    covered = [i for c in meta["chapters"] if not c["failure"] for i in range(c["first"],c["last"]+1)]
    usage = rows(work/"usage.jsonl")
    from collections import Counter
    # 两份日志按实际 token 数核对，异步请求结束顺序可不同。
    calls = rows(work/"billing.jsonl")
    billed = Counter((r["model"], r["prompt"], r["completion"]) for r in calls if r["status"] == 200)
    logged = Counter((row.get("model"), u.get("prompt_tokens"), u.get("completion_tokens"))
                     for row in usage if (u := row.get("usage")) and u.get("prompt_tokens"))
    result["billing_ok"] = (bool(billed) and billed == logged and
                            both_judges_logged(review, usage))
    result["packets"] = len(read(work/"fuse.json")["sections"])
    verified = work/"fuse.verified.json"
    request = work/"chapter_request.json"
    result["evidence_ok"] = (verified.is_file() and request.is_file()
                             and read(request)["fuse_sha"] == hashlib.sha256((work/"fuse.json").read_bytes()).hexdigest()
                             and report["fuse"]["sha256"] == hashlib.sha256(verified.read_bytes()).hexdigest())
    result["packet_coverage_ok"] = (covered==list(range(1,result["packets"]+1))
                                    and check.get("content_coverage_verified") is True and result["packets"]>0)
    outputs = [p for p in (work/"build").glob("*.pdf")
               if p.name == "notes.pdf" or re.fullmatch(r"\d{4}-\d\d-\d\d(?:[-_].*)?\.pdf", p.name)]
    audit = work/"build/pdf_check.json"
    result["pdf_ok"] = bool(len(outputs)==1 and outputs[0].read_bytes().startswith(b"%PDF-")
                            and outputs[0].stat().st_mtime >= (work/"notes.tex").stat().st_mtime
                            and audit.is_file() and read(audit).get("ok") is True)
    if result["pdf_ok"]:
        result["pdf_sha256"] = hashlib.sha256(outputs[0].read_bytes()).hexdigest()
    result["accepted"] = all(result[k] for k in ("review_ok","time_ok","quality_ok","cost_ok","evidence_ok",
                                                 "packet_coverage_ok","pdf_ok","billing_ok"))
    return result


if __name__ == "__main__":
    directory = Path(sys.argv[1])
    if "--template" in sys.argv:
        print(json.dumps(snapshot(directory), ensure_ascii=False,indent=2))
    else:
        verdict = assess(directory)
        print(json.dumps(verdict, ensure_ascii=False,indent=2))
        sys.exit(0 if verdict["accepted"] else 1)
