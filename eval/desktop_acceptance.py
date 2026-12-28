"""离线核对一次学生客户端生成。只读任务库和成品，不导出用户、视频路径、密钥或讲义内容。

python eval/desktop_acceptance.py 讲次目录 --click-ms 真实点击毫秒 --inspection 独立分块复核.json --reading-review 阅读版复核.json
未提供点击时间时仅显示后端受理以来耗时，不宣称点击到成品达标。
--gpu-local 核对已下载视频的学生端任务，含安装自检和重试，要求低于 720 秒、峰时低于 1.3 元、阅读影响低于 3%。
选了个人版的任务还须提供 --personal-pdf，按本轮导出日志和实际文件验收。
"""
import argparse
from collections import Counter
from contextlib import closing
from decimal import Decimal
from hashlib import sha256
import json
import math
import os
from pathlib import Path
import re
import sqlite3
import sys

import lecture_acceptance as la

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
try:
    from client.app import usage
finally:
    sys.path.pop(0)


def _priced(row):
    amount = row["cost_cny"]
    return (type(amount) in (int, float) and math.isfinite(amount) and amount >= 0
            and row["price_source"] not in (None, "", "unknown"))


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
        if not _priced(row):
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


def _peak_charge(row):
    """峰时按实际命中缓存计价。批次的 token 数与账单金额已经是合计。"""
    if not _priced(row) or not row["model"]:
        return None
    model = row["model"]
    if model == "kling-v2-1":  # 按图计费
        return Decimal(str(row["cost_cny"])) if row["cost_cny"] > 0 else None
    p, h, o = (row.get(k) for k in ("prompt_tokens", "cached_tokens", "completion_tokens"))
    if not (all(type(n) is int and n >= 0 for n in (p,h,o)) and h <= p and p + o):
        return None
    _, prices = usage.resolve_builtin_model(model, cfg={})
    if prices and "peak" in prices:
        rates = prices["peak"]
        return sum(Decimal(str(rates[k])) * n for k, n in (
            ("prompt", p-h), ("cached_prompt", h), ("completion", o))) / 1_000_000
    # 无峰谷价的模型保留逐次实付或参考价。不要对聚合的 Qwen 请求重新套长度档位。
    if not (prices and "flat" in prices) and usage.gateway_estimate(
            model, {"prompt_tokens": p, "completion_tokens": o}) is None:
        return None
    return Decimal(str(row["cost_cny"]))


def costs(receipt, job_id, bills, extras, *, gpu_local=False):
    result = reconcile(receipt, job_id, bills)
    result["extra_focus_calls"] = sum(r["call_count"] for r in extras)
    result["e2e_cny"] = round(result["estimated_cny"] + math.fsum(
        r["cost_cny"] for r in extras if _priced(r)), 6)
    result["cost_limit_cny"] = 1.3 if gpu_local else 1.5
    result["cost_ok"] &= all(_priced(r) and r["call_count"] > 0 for r in extras)
    if not gpu_local:
        result["cost_ok"] &= result["e2e_cny"] < result["cost_limit_cny"]
        return result
    peak, missing = Counter(), 0
    for row in [*bills, *extras]:
        charge = _peak_charge(row)
        if charge is None:
            missing += row["call_count"]
        else:
            peak[row["stage"]] += charge
    # 有明细的收据还要逐项核对 token，防止金额相同但缓存数错位。
    def tokens(row, key):
        if key == "missing_token_calls":
            return 0 if row.get("prompt_tokens") or row.get("completion_tokens") else row["call_count"]
        return row.get(key) or 0
    token_match = all(
        unit[k] == sum(tokens(r,k) for r in bills if stage is None or r["stage"] == stage)
        for stage, unit in [(None, receipt), *receipt["stages"].items()]
        for k in ("prompt_tokens", "cached_tokens", "completion_tokens", "missing_token_calls") if k in unit)
    total = sum(peak.values(), Decimal(0))
    complete = result["receipt_ok"] and token_match and not missing
    result.update(peak_cny=float(total) if complete else None, peak_unpriced=missing,
                  peak_stage_cny={k: float(v) for k,v in peak.items()},
                  receipt_tokens_ok=token_match)
    result["cost_ok"] &= complete and total < Decimal(str(result["cost_limit_cny"]))
    return result


def gpu_coverage(work, bills, done):
    """收据和账本可能同时漏掉整个阶段。仅要求实际用到的付费步骤有成功调用。"""
    paid = {r["stage"] for r in bills if r["status"] == "ok" and _priced(r)
            and r["prompt_tokens"] and r["stage"]}
    missing = []
    if not any(re.search(r"分章写稿|DSH.*讲义生成|JSON to TeX|^writer$", s) for s in paid):
        missing.append("writer")
    if not any(re.search(r"内容校验|^review$|^content_review$", s) for s in paid):
        missing.append("review")
    board_file = work/"boards.json"
    boards = la.read(board_file).get("boards") if board_file.is_file() else None
    # 零板实录由流水线显式切换为语音分节，既无终稿 OCR 也无提图。
    no_boards = boards == [] and "5/7 语音分节" in done
    if not no_boards:
        if not boards or not (work/"ocr.json").is_file():
            missing.append("board_evidence")
        for first, filename in ((True, "ocr.pass1.json"), (False, "ocr.json")):
            source = work/filename
            if not source.is_file():
                if first and "首轮" in done:
                    missing.append("ocr_pass1_evidence")
                continue
            summary = la.read(source)
            if str(summary.get("model") or "").startswith("PaddleOCR"):
                continue
            # 提图和 ASR 可以并行，不能据此合并两次 OCR 账单或强求提图本身计费。
            if not any("OCR" in s and ("3/7" in s or "板级" in s)
                       and ("首轮" in s) == first for s in paid):
                missing.append("ocr_pass1" if first else "ocr_final")
    required = (1, 2, 5, 6, 7) if no_boards else range(1,8)
    stages_ok = all(f"{i}/7" in done for i in required) and "6b/7" in done
    return dict(stages_ok=stages_ok, missing_billing_stages=missing, billing_coverage_ok=not missing)


def timing(job, click_ms, first_stage=None, *, gpu_local=False):
    params = json.loads(job["params_json"])
    requested = params.get("requested_at", job["created_at"]) if gpu_local else params["requested_at"]
    clicked = click_ms/1000 if click_ms is not None else requested
    end = job["finished_at"]
    if not (0 < clicked <= requested <= job["created_at"] <= job["started_at"] < end < math.inf):
        raise ValueError("点击、受理、排队或结束时间不一致")
    initial = job["started_at"] if first_stage is None else min(first_stage, job["started_at"])
    if initial < job["created_at"]:
        raise ValueError("阶段时间早于任务创建")
    return dict(seconds=round(end-clicked,3), from_click=click_ms is not None,
                first_attempt=job["attempt"] == 1,
                time_ok=(end-clicked < 720 if gpu_local else click_ms is not None and end-clicked < 2400),
                start_time=clicked, scope="gpu-local" if gpu_local else "desktop",
                download_and_queue_s=round(initial-clicked,3), attempts=job["attempt"])


def review_chain_ok(report, final_sha):
    """局部复查只证明改动区域。检查其依赖的同配置全文初审和后续各轮。"""
    cfg = report["coverage"]["review"].get("config_id")
    attempts = report.get("attempts") or []
    # Only the final, committed, byte-identical full review can stand on its own.
    if attempts and attempts[-1].get("scope") == "candidate_full_document":
        last = attempts[-1]
        patch = report.get("patch") or {}
        if not (final_sha and patch.get("committed") is True
                and patch.get("after_sha256") == (report.get("notes") or {}).get("sha256") == final_sha
                and report["coverage"].get("scope", {}).get("kind") == "full_document"
                and last.get("status") == "pass" and last.get("confirmed_errors") == []
                and report.get("status") == "pass" and report.get("confirmed_errors") == []):
            return False
        attempts = [dict(last, scope="full_document")]
    first = next((i for i in reversed(range(len(attempts)))
                  if attempts[i].get("scope") == "full_document"), None)
    if first is None or not cfg or attempts[-1].get("notes_sha256") != final_sha:
        return False
    chain = attempts[first:]
    for i, a in enumerate(chain):
        blocks = a.get("blocks") or {}
        if (a.get("review_config_id") != cfg or a.get("review_status") != "ok"
                or (i and a.get("scope") != "changed_regions") or not a.get("notes_sha256")
                or a.get("runs", 0) < 2 or a.get("failures") != 0
                or blocks.get("total", 0) <= 0 or blocks.get("failed") != 0):
            return False
    return True


def digest(p):
    return sha256(p.read_bytes()).hexdigest()


def _compact(text):
    return "".join(text.split()).replace("∙", "·").replace("⋅", "·")


def _dense_header(book, official, accent):
    """新版没有色名。用每页实际的页眉颜色、下载链接和首页课次身份验证。"""
    url = "http://59.110.126.113/"
    if len(book) < 2:
        return False
    for page in book:
        spans = [s for block in page.get_text("dict", flags=0)["blocks"]
                 for line in block.get("lines", []) for s in line["spans"]]
        header = [s for s in spans if s["bbox"][1] < 40]
        colored = _compact("".join(s["text"] for s in header if s["color"] == accent))
        if (colored != f"记学{page.number+1}"
                or "下载记学" + url not in _compact("".join(s["text"] for s in header))
                or not any(link.get("uri") == url and link["from"].y0 < 40
                           and link["from"].x0 < page.rect.width/2 < link["from"].x1
                           for link in page.get_links())):
            return False
        if page.number == 0:
            body = _compact("".join(s["text"] for s in spans if s["bbox"][1] >= 40))
            front, toc, entries = body.partition("目录")
            if not (front and toc and entries):
                return False
    work = official.parent.parent
    meta_file = work / "pku_meta.json"
    meta = json.loads(meta_file.read_text(encoding="utf-8-sig")) if meta_file.is_file() else {}
    if not isinstance(meta, dict):
        return False
    course = meta.get("course_name") or meta.get("course")
    if course and not front.startswith(_compact(str(course))):
        return False
    when = str(meta.get("date") or meta.get("lecture_date") or work.name)
    match = re.match(r"(\d{4})-(\d\d)-(\d\d)(?:[ T](\d\d:\d\d))?", when)
    if match:
        year, month, day, hour = match.groups()
        date = f"{year}年{int(month)}月{int(day)}日" + (hour or "")
        if date not in front or front.startswith(date):
            return False
    return True


def check_personal_pdf(path, official, edition, events, start, end):
    """只打开验收人指定的路径。时间边界由当前尝试开始导出和成功保存两条记录给出。"""
    import pymupdf
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    try:
        from client.app.editions import EDITIONS, PALETTES, normalize_edition
    finally:
        sys.path.pop(0)
    label = EDITIONS.get(normalize_edition(edition))
    def reject(reason):
        return dict(personal_pdf_ok=False, personal_pdf_reason=reason)
    if any("个人副本生成失败" in msg for msg in events):
        return reject("export_failed")
    if not label:
        return reject("edition_mismatch")
    if not path:
        return reject("personal_path_required")
    path = Path(path)
    saved = [Path(msg.split(" ", 1)[1]) for msg in events if msg.startswith("个人副本已保存至 ")]
    # 不跟随日志提供的路径读文件，也不从下载目录选一个同名旧文件。
    if saved != [path.absolute()]:
        return reject("saved_path_mismatch")
    mode, color = edition.split("-")
    legacy = {"full": "完整讲义·", "brief": "精简讲义·", "sheet": "考前速查卡·"}[mode] + PALETTES[color][0]
    old = legacy in path.name
    expected = legacy if old else label
    if any(msg != "正在生成个人副本：" + expected for msg in events if msg.startswith("正在生成个人副本：")):
        return reject("edition_mismatch")
    try:
        if (not path.is_file() or path.is_symlink() or path.samefile(official)
                or path.suffix.lower() != ".pdf" or expected not in path.name):
            return reject("invalid_personal_file")
        info = path.stat()
        # 客户端独占创建目标文件。Windows 的旧版 Python 用 st_ctime 提供创建时间。
        created = getattr(info, "st_birthtime", info.st_ctime if os.name == "nt" else None)
        if (not start <= info.st_mtime <= end or info.st_mtime < official.stat().st_mtime
                or (created is not None and not start <= created <= end)):
            return reject("outside_export_window")
        with pymupdf.open(path) as book:
            if not (book.is_pdf and book.page_count and not book.needs_pass):
                return reject("invalid_personal_header")
            if old:
                valid = _compact(expected) in _compact(book[0].get_text()[:100])
            else:
                valid = _dense_header(book, official, int(PALETTES[color][1], 16))
            if not valid:
                return reject("invalid_personal_header")
            for page in book:
                if not page.get_text().strip() and not page.get_images():
                    return reject("blank_personal_page")
            pages, sha = book.page_count, digest(path)
        if sha == digest(official):
            return reject("same_as_official")
        return dict(personal_pdf_ok=True, personal_pages=pages, personal_sha256=sha)
    except (OSError, ValueError, RuntimeError):
        return reject("unreadable_personal_pdf")


def personal_delivery(conn, job, official, path):
    """正式稿成功时个人版仍可能失败。只接受最后一次任务尝试中唯一完整的导出。"""
    edition = json.loads(job["params_json"]).get("edition")
    if not edition and path is None:
        return {"personal_pdf_required": False}
    result = dict(personal_pdf_required=True, personal_pdf_ok=False)
    records = []
    for stamp, payload in conn.execute(
            "SELECT created_at, payload_json FROM job_events "
            "WHERE job_id=? AND attempt=? AND kind='log' ORDER BY id", (job["id"], job["attempt"])):
        msg = json.loads(payload).get("msg", "")
        if "个人副本生成失败" in msg:
            return dict(result, personal_pdf_reason="export_failed")
        if msg.startswith(("正在生成个人副本：", "个人副本已保存至 ")):
            records.append((stamp, msg))
    if (len(records) != 2 or not records[0][1].startswith("正在生成个人副本：")
            or not records[1][1].startswith("个人副本已保存至 ")):
        return dict(result, personal_pdf_reason="missing_or_ambiguous_export")
    (start, begin), (end, saved) = records
    if not job["started_at"] <= start <= end <= job["finished_at"]:
        return dict(result, personal_pdf_reason="invalid_export_times")
    result.update(check_personal_pdf(path, official, edition, [begin, saved], start, end))
    return result


def assess(work, click_ms=None, inspection=None, *, gpu_local=False, personal_pdf=None, reading_review=None):
    work = work.resolve()
    receipt = la.read(work/"logs/generation_usage.json")
    db = next(p/".lecture2tex" for p in work.parents if (p/".lecture2tex/queue.sqlite3").is_file())
    with closing(read_db(db/"queue.sqlite3")) as c:
        job = c.execute("SELECT * FROM jobs WHERE id=?", (receipt["job_id"],)).fetchone()
        if not job or job["status"]!="succeeded" or Path(job["media_path"]).resolve().parent!=work:
            raise ValueError("收据与成功生成的任务不匹配")
        stages = c.execute("SELECT * FROM job_stages WHERE job_id=? ORDER BY started_at",(job["id"],)).fetchall()
        result = timing(job, click_ms, min((r["started_at"] for r in stages if r["started_at"]), default=None),
                        gpu_local=gpu_local)
        pdf = work/"build"/(Path(job["media_path"]).stem+".pdf")
        result.update(personal_delivery(c, job, pdf, personal_pdf))
    start = result.pop("start_time")
    end = job["finished_at"]
    params = json.loads(job["params_json"])
    title = str(params.get("title") or job["title"] or Path(job["media_path"]).stem).strip()
    if params.get("audio_only") and title and "语音" not in title:
        title += "（仅语音）"
    columns = ("stage,model,status,price_source,prompt_tokens,completion_tokens,cached_tokens,"
               "call_count,cost_cny")
    with closing(read_db(db/"usage.sqlite3")) as c:
        bills = [dict(row) for row in c.execute(
            f"SELECT {columns} FROM api_usage "
            "WHERE job=? AND created_at BETWEEN ? AND ?",(title[:120],start,end))]
        # 老客户端导读缺少任务名，保守计入。其他未标注调用无法归属，不认证整讲峰时成本。
        unassigned = [dict(row) for row in c.execute(
            f"SELECT {columns} FROM api_usage WHERE COALESCE(job,'') IN ('（未标注视频）','') "
            "AND created_at BETWEEN ? AND ?",(start,end))]
    extras = [r for r in unassigned if r["stage"] in ("讲义重点导读", "精简讲义")]
    result.update(costs(receipt,job["id"],bills,extras,gpu_local=gpu_local))
    if gpu_local and len(unassigned) != len(extras):
        result.update(cost_ok=False, peak_cny=None, ambiguous_usage_rows=len(unassigned)-len(extras))
    done = " ".join(r["stage_key"] for r in stages if r["status"]=="ok")
    if gpu_local:
        result.update(gpu_coverage(work,bills,done))
        if not result["billing_coverage_ok"]:
            result.update(cost_ok=False, peak_cny=None)
    else:
        result["stages_ok"] = (all(f"{i}/7" in done for i in range(1,8)) and "6b/7" in done)
    report = la.read(work/"content_review.json")
    cfg = report["coverage"]["review"]
    blocks = report["coverage"]["blocks"]
    fixed = la.snapshot(work)
    manual = la.read(inspection) if inspection else fixed
    result.update(la.score(manual,fixed))
    # Block scoring is diagnostic only. Without a reader audit we cannot
    # certify the delivered document even if every source block passed.
    result["block_quality_ok"] = result["quality_ok"]
    result.update(reading_reviewed=False, reading_ok=False, quality_ok=False)
    if reading_review is not None:
        from reading_impact import measure
        document = personal_pdf if result["personal_pdf_required"] else pdf
        if not document or not Path(document).is_file():
            raise ValueError("需要实际阅读的 PDF")
        result.update(measure(Path(document), la.read(reading_review), gpu_local=gpu_local))
        result["reading_reviewed"] = True
        result["quality_ok"] = result["reading_ok"] and result["unverified"] == 0
    result["notes_sha256"] = fixed["notes_sha256"]
    result["review_chain_ok"] = review_chain_ok(report, fixed["notes_sha256"])
    result["review_ok"] = bool(result["review_chain_ok"] and report["status"]=="pass" and cfg["status"]=="ok" and cfg["runs"]>=2
        and blocks["failed"]==0 and blocks["reviewed"]==blocks["total"]>0
        and blocks["reviewed_lines"]==blocks["lines"]>0 and report["compile_status"]=="allowed"
        and not report["confirmed_errors"] and report["notes"]["sha256"]==fixed["notes_sha256"]
        and la.both_judges_logged(cfg,[dict(r,usage=r) for r in bills if r["status"]=="ok"]))
    transcript = la.read(work/"asr.json")
    cloud = next((r["model"] for r in bills if "filetrans" in r["model"].lower()
                  and r["status"]=="ok"), None)
    result["asr_model"] = transcript.get("asr",{}).get("model") or cloud
    result["asr_ok"] = bool(result["asr_model"] and transcript.get("segments"))
    if gpu_local:
        result["asr_ok"] &= transcript.get("asr", {}).get("backend") == "qwen3-asr" and not cloud
    meta = la.read(work/"dsh_work/dsh_telemetry.json")
    covered = [i for ch in meta["chapters"] if not ch["failure"] for i in range(ch["first"],ch["last"]+1)]
    packets = len(la.read(work/"fuse.json")["sections"])
    result["packet_coverage_ok"] = (packets>0 and covered==list(range(1,packets+1))
                                    and manual.get("content_coverage_verified") is True)
    result["evidence_ok"] = (la.read(work/"chapter_request.json")["fuse_sha"]==digest(work/"fuse.json")
                             and report["fuse"]["sha256"]==digest(work/"fuse.verified.json"))
    check = la.read(work/"build/pdf_check.json")
    result["pages"] = check["page_count"]
    result["pdf_ok"] = bool(check["ok"] and not check.get("blocked") and result["pages"]>0
        and pdf.exists() and start <= (work/"notes.tex").stat().st_mtime <= pdf.stat().st_mtime <= end+1
        and pdf.read_bytes().startswith(b"%PDF-"))
    if result["pdf_ok"]:
        result["pdf_sha256"] = digest(pdf)
    result["accepted"] = all(result[k] for k in ("time_ok","cost_ok","quality_ok","stages_ok","review_ok","asr_ok",
                                                "packet_coverage_ok","evidence_ok","pdf_ok"))
    if result["personal_pdf_required"]:
        result["accepted"] &= result["personal_pdf_ok"]
    # Service retries inside one task stay in its time/cost. A second queue attempt
    # is useful recovery evidence but cannot prove first-attempt or UI delivery.
    result["first_attempt_accepted"] = bool(result["accepted"] and result["first_attempt"])
    result["click_verified"] = bool(result["first_attempt_accepted"] and result["from_click"])
    return result


if __name__=="__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("work",type=Path)
    ap.add_argument("--click-ms",type=int)
    ap.add_argument("--inspection",type=Path)
    ap.add_argument("--reading-review",type=Path,help="按实际阅读版受影响段落验收，同时报告分块结果")
    ap.add_argument("--personal-pdf", type=Path, help="选了个人版时必填，指定本次实际导出的 PDF")
    ap.add_argument("--gpu-local", action="store_true", help="本地原视频任务，低于 720 秒、峰时 1.3 元和阅读影响 3%%")
    args = ap.parse_args()
    out = assess(args.work,args.click_ms,args.inspection,gpu_local=args.gpu_local, personal_pdf=args.personal_pdf, reading_review=args.reading_review)
    print(json.dumps(out,ensure_ascii=False,indent=2))
    raise SystemExit(0 if out["accepted"] else 1)
