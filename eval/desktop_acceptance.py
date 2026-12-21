"""离线核对一次学生客户端生成。只读任务库和成品，不导出用户、视频路径、密钥或讲义内容。

python eval/desktop_acceptance.py 讲次目录 --click-ms 真实点击毫秒 --inspection 独立分块复核.json
未提供点击时间时仅显示后端受理以来耗时，不宣称点击到成品达标。
"""
import argparse
from collections import Counter
from contextlib import closing
from hashlib import sha256
import json
import math
from pathlib import Path
import sqlite3

import lecture_acceptance as la


def read_db(path):
    con = sqlite3.connect(path.resolve().as_uri() + "?mode=ro", uri=True)
    con.row_factory = sqlite3.Row
    return con


def reconcile(receipt, job_id, bills):
    """账单库可能包含同名任务。按组核对流水线收据，包含失败和重试。"""
    calls, cost = Counter(), Counter()
    missing = 0
    for row in bills:
        n, value, key = row["call_count"], row["cost_cny"], row["stage"]
        if not isinstance(n, int) or n <= 0:
            raise ValueError("无效调用次数")
        calls[key] += n
        if value is None or not math.isfinite(value) or value < 0 or row["price_source"] in ("", "unknown"):
            missing += n
        else:
            cost[key] += value
    total = math.fsum(cost.values())
    recorded = receipt.get("stages", {})
    match = bool(calls and not missing and receipt.get("job_id") == job_id
                 and receipt.get("calls") == sum(calls.values()) and receipt.get("unpriced") == 0
                 and abs(receipt["estimated_cny"] - total) < 1e-6 and set(calls) == set(recorded)
                 and all(recorded[k]["calls"] == count and recorded[k]["unpriced"] == 0
                         and abs(recorded[k]["estimated_cny"] - cost[k]) < 1e-6 for k,count in calls.items()))
    return dict(receipt_ok=match, calls=sum(calls.values()), unpriced=missing,
                estimated_cny=round(total,6), cost_ok=match and round(total,6)<1.5,
                stage_cny={k:round(v,6) for k,v in cost.items()})


def timing(job, click_ms, first_stage=None):
    requested = json.loads(job["params_json"])["requested_at"]
    clicked = click_ms/1000 if click_ms is not None else requested
    end = job["finished_at"]
    if not (0 < clicked <= requested <= job["created_at"] <= job["started_at"] < end < math.inf):
        raise ValueError("点击、受理、排队或结束时间不一致")
    initial = job["started_at"] if first_stage is None else min(first_stage, job["started_at"])
    if initial < job["created_at"]:
        raise ValueError("阶段时间早于任务创建")
    return dict(seconds=round(end-clicked,3), from_click=click_ms is not None,
                time_ok=click_ms is not None and end-clicked < 2400,
                download_and_queue_s=round(initial-clicked,3), attempts=job["attempt"])


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def assess(work, click_ms=None, inspection=None):
    work = work.resolve()
    receipt = la.read(work/"logs/generation_usage.json")
    db = next(p/".lecture2tex" for p in work.parents if (p/".lecture2tex/queue.sqlite3").is_file())
    with closing(read_db(db/"queue.sqlite3")) as c:
        job = c.execute("SELECT * FROM jobs WHERE id=?", (receipt["job_id"],)).fetchone()
        if not job or job["status"]!="succeeded" or Path(job["media_path"]).resolve().parent!=work:
            raise ValueError("收据与成功生成的任务不匹配")
        stages = c.execute("SELECT * FROM job_stages WHERE job_id=? ORDER BY started_at",(job["id"],)).fetchall()
        result = timing(job, click_ms, min((r["started_at"] for r in stages if r["started_at"]),default=None))
    start = json.loads(job["params_json"])["requested_at"]
    end = job["finished_at"]
    with closing(read_db(db/"usage.sqlite3")) as c:
        bills = [dict(row) for row in c.execute(
            "SELECT stage,model,status,price_source,prompt_tokens,call_count,cost_cny FROM api_usage "
            "WHERE job=? AND created_at BETWEEN ? AND ?",(job["title"][:120],start,end))]
        extras = c.execute(
            "SELECT cost_cny,call_count FROM api_usage WHERE stage='讲义重点导读' "
            "AND job='（未标注视频）' AND created_at BETWEEN ? AND ?",(start,end)).fetchall()
    result.update(reconcile(receipt,job["id"],bills))
    # 老客户端的导读没有任务名。保守计入同时段全部未标注导读，避免漏计。
    result["extra_focus_calls"] = sum(r["call_count"] for r in extras)
    result["e2e_cny"] = round(result["estimated_cny"] + sum(r["cost_cny"] or 0 for r in extras),6)
    result["cost_ok"] &= result["e2e_cny"] < 1.5 and all(r["cost_cny"] is not None and r["cost_cny"] >= 0 for r in extras)
    done = " ".join(r["stage_key"] for r in stages if r["status"]=="ok")
    result["stages_ok"] = (all(f"{i}/7" in done for i in range(1,8)) and "6b/7" in done)
    report = la.read(work/"content_review.json")
    cfg = report["coverage"]["review"]
    blocks = report["coverage"]["blocks"]
    fixed = la.snapshot(work)
    manual = la.read(inspection) if inspection else fixed
    result.update(la.score(manual,fixed))
    result["notes_sha256"] = fixed["notes_sha256"]
    result["review_ok"] = bool(report["status"]=="pass" and cfg["status"]=="ok" and cfg["runs"]>=2
        and blocks["failed"]==0 and blocks["reviewed"]==blocks["total"]>0
        and blocks["reviewed_lines"]==blocks["lines"]>0 and report["compile_status"]=="allowed"
        and not report["confirmed_errors"] and report["notes"]["sha256"]==fixed["notes_sha256"]
        and la.both_judges_logged(cfg,[dict(r,usage=r) for r in bills if r["status"]=="ok"]))
    transcript = la.read(work/"asr.json")
    cloud = next((r["model"] for r in bills if "filetrans" in r["model"].lower()
                  and r["status"]=="ok"), None)
    result["asr_model"] = transcript.get("asr",{}).get("model") or cloud
    result["asr_ok"] = bool(result["asr_model"] and transcript.get("segments"))
    meta = la.read(work/"dsh_work/dsh_telemetry.json")
    covered = [i for ch in meta["chapters"] if not ch["failure"] for i in range(ch["first"],ch["last"]+1)]
    packets = len(la.read(work/"fuse.json")["sections"])
    result["packet_coverage_ok"] = (packets>0 and covered==list(range(1,packets+1))
                                    and manual.get("content_coverage_verified") is True)
    result["evidence_ok"] = (la.read(work/"chapter_request.json")["fuse_sha"]==digest(work/"fuse.json")
                             and report["fuse"]["sha256"]==digest(work/"fuse.verified.json"))
    pdf = work/"build"/(Path(job["media_path"]).stem+".pdf")
    check = la.read(work/"build/pdf_check.json")
    result["pages"] = check["page_count"]
    result["pdf_ok"] = bool(check["ok"] and not check.get("blocked") and result["pages"]>0
        and pdf.exists() and start <= (work/"notes.tex").stat().st_mtime <= pdf.stat().st_mtime <= end+1
        and pdf.read_bytes().startswith(b"%PDF-"))
    if result["pdf_ok"]:
        result["pdf_sha256"] = digest(pdf)
    result["accepted"] = all(result[k] for k in ("time_ok","cost_ok","quality_ok","stages_ok","review_ok","asr_ok",
                                                "packet_coverage_ok","evidence_ok","pdf_ok"))
    return result


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work",type=Path)
    ap.add_argument("--click-ms",type=int)
    ap.add_argument("--inspection",type=Path)
    args = ap.parse_args()
    out = assess(args.work,args.click_ms,args.inspection)
    print(json.dumps(out,ensure_ascii=False,indent=2))
    raise SystemExit(0 if out["accepted"] else 1)
