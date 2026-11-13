# -*- coding: utf-8 -*-
"""作业批改：本地确定性评分、置信度、 rubric、班级统计与申诉。

不调用 OCR/大模型：演示数据直接带已抽取文本；真实接入时把 OCR 结果写进 answers[].text 即可。
"""
from __future__ import annotations

import csv
import io
import json
import re
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DATA_EXAMPLE = ROOT / "data.example"
FILE = DATA / "submissions.json"


def _read_raw() -> dict:
    for path in (FILE, DATA_EXAMPLE / "submissions.json"):
        if not path.is_file():
            continue
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(doc, dict):
            doc.setdefault("source", "demo" if path != FILE else "file")
            return doc
    return {"source": "empty", "assignments": [], "submissions": []}


def _save(doc: dict) -> None:
    FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps({**doc, "source": "file"}, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(FILE)


def _norm(text) -> str:
    return re.sub(r"\s+", "", str(text or "")).lower()


def _clamp(value, lo, hi):
    return max(lo, min(hi, value))


def _assignment(doc: dict, aid: str) -> dict | None:
    return next((a for a in doc.get("assignments", []) if a.get("id") == aid), None)


def _submission(doc: dict, sid: str) -> dict | None:
    return next((s for s in doc.get("submissions", []) if s.get("id") == sid), None)


def _shingles(text, n: int = 3) -> set:
    s = re.sub(r'\s+', '', str(text or '')).lower()
    if len(s) < n:
        return {s} if s else set()
    return {s[i:i + n] for i in range(len(s) - n + 1)}


def _submission_text(sub: dict) -> str:
    parts = [str(sub.get('text') or '')]
    parts.extend(str(a.get('text') or '') for a in sub.get('answers') or [])
    return chr(10).join(p for p in parts if p.strip())


def similarity(aid: str, threshold: float = 0.6) -> dict:
    doc = _read_raw()
    a = _assignment(doc, aid)
    if not a:
        raise ValueError('作业不存在')
    threshold = _clamp(float(threshold or 0.6), 0.0, 1.0)
    subs = [s for s in doc.get('submissions', []) if s.get('assignment_id') == aid]
    texts = []
    for s in subs:
        text = _submission_text(s)
        if text:
            texts.append((s, text, _shingles(text)))
    pairs = []
    for i, (s1, t1, sh1) in enumerate(texts):
        for s2, t2, sh2 in texts[i + 1:]:
            union = sh1 | sh2
            score = len(sh1 & sh2) / len(union) if union else 0.0
            if score >= threshold:
                pairs.append({
                    'left_id': s1.get('id'), 'left_student': s1.get('student'),
                    'right_id': s2.get('id'), 'right_student': s2.get('student'),
                    'score': round(score, 3),
                    'left_excerpt': t1[:80], 'right_excerpt': t2[:80],
                })
    pairs.sort(key=lambda x: x['score'], reverse=True)
    return {'assignment_id': aid, 'threshold': threshold, 'pairs': pairs[:20],
            'flagged': len(pairs), 'max_score': pairs[0]['score'] if pairs else 0}


def _keyword_hit(answer: dict) -> tuple[float, list[str]]:
    text = _norm(answer.get("text"))
    keywords = [str(k) for k in answer.get("keywords") or []]
    if not keywords:
        return 0.6, []
    hits = [k for k in keywords if _norm(k) in text]
    return len(hits) / len(keywords), hits


def _score_answer(answer: dict) -> dict:
    text = str(answer.get("text") or "").strip()
    points = float(answer.get("points") or 10)
    expected = max(20, int(answer.get("expected_len") or 60))
    keyword_ratio, hits = _keyword_hit(answer)
    length_ratio = _clamp(len(_norm(text)) / expected, 0, 1)
    blank = (not text) or text in ("不会", "不会。", "空白") or len(_norm(text)) < 4
    correctness = 0.0 if blank else _clamp(0.35 + 0.45 * keyword_ratio + 0.2 * length_ratio, 0, 1)
    steps = 0.0 if blank else _clamp(0.3 + 0.5 * keyword_ratio + 0.2 * min(1, len(re.findall(r"[。；;]", text)) / 3), 0, 1)
    expression = 0.0 if blank else _clamp(0.45 + 0.3 * length_ratio + 0.25 * min(1, len(text) / expected), 0, 1)
    earned = round(points * (0.55 * correctness + 0.3 * steps + 0.15 * expression), 1)
    confidence = 0.94 if blank else _clamp(0.52 + 0.28 * keyword_ratio + 0.18 * length_ratio, 0.45, 0.94)
    issues = []
    if blank:
        issues.append("答案为空或明显未作答")
    if not hits and not blank:
        issues.append("未命中评分关键词")
    if length_ratio < 0.35 and not blank:
        issues.append("作答过短，步骤不完整")
    return {
        "no": answer.get("no"), "points": points, "earned": earned,
        "correctness": round(correctness, 2), "steps": round(steps, 2),
        "expression": round(expression, 2), "confidence": round(confidence, 2),
        "hits": hits, "issues": issues, "text": text,
    }


def _grade_submission(sub: dict, assignment: dict) -> dict:
    rows = [_score_answer(a) for a in sub.get("answers", [])]
    earned = round(sum(r["earned"] for r in rows), 1)
    full = float(assignment.get("full_score") or 100)
    possible = sum(r["points"] for r in rows) or full
    score = round(earned / possible * full, 1)
    confidence = round(sum(r["confidence"] for r in rows) / max(1, len(rows)), 2)
    rubric = []
    for item in assignment.get("rubric", []):
        name, weight = item.get("name"), float(item.get("weight") or 0)
        if name == "正确性":
            ratio = sum(r["correctness"] for r in rows) / max(1, len(rows))
        elif name in ("步骤", "复杂度分析"):
            ratio = sum(r["steps"] for r in rows) / max(1, len(rows))
        else:
            ratio = sum(r["expression"] for r in rows) / max(1, len(rows))
        rubric.append({"name": name, "weight": weight, "earned": round(weight * ratio, 1)})
    feedback = []
    weak = [r for r in rows if r["earned"] < r["points"] * 0.6]
    for r in weak:
        feedback.append(f"第 {r['no']} 题得分偏低：" + ("；".join(r["issues"]) or "关键步骤缺失。"))
    if not feedback:
        feedback.append("整体作答完整，关键步骤与结论均已覆盖。")
    if confidence < 0.7:
        feedback.append("置信度偏低，建议教师复核后确认。")
    return {
        "score": score, "suggested_score": score, "confidence": confidence,
        "rubric": rubric, "rows": rows, "feedback": feedback,
        "common_errors": assignment.get("common_errors", [])[:3],
        "status": "graded" if confidence >= 0.7 else "review",
        "graded_at": time.strftime("%Y-%m-%d %H:%M"),
    }


def overview() -> dict:
    doc = _read_raw()
    assignments = []
    for a in doc.get("assignments", []):
        subs = [s for s in doc.get("submissions", []) if s.get("assignment_id") == a.get("id")]
        graded = [s for s in subs if s.get("status") in ("graded", "confirmed", "appealed")]
        scores = [float(s.get("score")) for s in graded if s.get("score") is not None]
        assignments.append({
            **a, "submission_count": len(subs), "graded_count": len(graded),
            "pending_count": sum(1 for s in subs if s.get("status") == "pending"),
            "review_count": sum(1 for s in subs if s.get("status") == "review"),
            "average": round(sum(scores) / len(scores), 1) if scores else None,
        })
    return {"source": doc.get("source", "file"), "assignments": assignments}


def assignment(aid: str) -> dict | None:
    doc = _read_raw()
    a = _assignment(doc, aid)
    if not a:
        return None
    subs = [s for s in doc.get("submissions", []) if s.get("assignment_id") == aid]
    clean = []
    for s in subs:
        clean.append({k: v for k, v in s.items() if k != "answers"} | {
            "answer_count": len(s.get("answers") or [])
        })
    return {"source": doc.get("source", "file"), "assignment": a,
            "submissions": clean, "stats": stats_for(doc, aid)}


def get_submission(sid: str) -> dict | None:
    doc = _read_raw()
    sub = _submission(doc, sid)
    if not sub:
        return None
    a = _assignment(doc, sub.get("assignment_id")) or {}
    return {"source": doc.get("source", "file"), "assignment": a, "submission": sub}


def grade(sid: str) -> dict | None:
    doc = _read_raw()
    sub = _submission(doc, sid)
    if not sub:
        return None
    a = _assignment(doc, sub.get("assignment_id")) or {}
    result = _grade_submission(sub, a)
    sub.update(result)
    _save(doc)
    return {"submission": sub, "assignment": a}


def batch_grade(aid: str) -> dict:
    doc = _read_raw()
    a = _assignment(doc, aid)
    if not a:
        raise ValueError("作业不存在")
    count = 0
    for sub in doc.get("submissions", []):
        if sub.get("assignment_id") != aid:
            continue
        if sub.get("status") in ("confirmed",):
            continue
        sub.update(_grade_submission(sub, a))
        count += 1
    _save(doc)
    return {"graded": count, "assignment": a, "stats": stats_for(doc, aid)}


def accept(sid: str, payload: dict) -> dict | None:
    doc = _read_raw()
    sub = _submission(doc, sid)
    if not sub:
        return None
    if payload.get("score") is not None:
        sub["score"] = round(_clamp(float(payload["score"]), 0, 100), 1)
        sub["suggested_score"] = sub.get("suggested_score", sub["score"])
    if isinstance(payload.get("feedback"), list):
        sub["feedback"] = payload["feedback"]
    elif payload.get("feedback"):
        sub["feedback"] = [str(payload["feedback"])]
    sub["status"] = "confirmed"
    sub["confirmed_at"] = time.strftime("%Y-%m-%d %H:%M")
    _save(doc)
    return sub


def appeal(sid: str, reason: str) -> dict | None:
    doc = _read_raw()
    sub = _submission(doc, sid)
    if not sub:
        return None
    sub["status"] = "appealed"
    sub.setdefault("appeals", []).append({"reason": reason, "at": time.strftime("%Y-%m-%d %H:%M")})
    _save(doc)
    return sub


def stats_for(doc: dict, aid: str) -> dict:
    subs = [s for s in doc.get("submissions", []) if s.get("assignment_id") == aid]
    graded = [s for s in subs if s.get("score") is not None and s.get("status") in ("graded", "confirmed")]
    scores = [float(s.get("score")) for s in graded]
    buckets = {"90-100": 0, "80-89": 0, "70-79": 0, "60-69": 0, "<60": 0}
    for s in scores:
        key = "90-100" if s >= 90 else ("80-89" if s >= 80 else ("70-79" if s >= 70 else ("60-69" if s >= 60 else "<60")))
        buckets[key] += 1
    errors = []
    a = _assignment(doc, aid) or {}
    for e in a.get("common_errors", []):
        errors.append({"error": e, "count": sum(1 for s in graded if e[:4] in str(s.get("text") or ""))})
    return {
        "count": len(subs), "graded": len(graded),
        "average": round(sum(scores) / len(scores), 1) if scores else None,
        "highest": max(scores) if scores else None, "lowest": min(scores) if scores else None,
        "buckets": buckets, "common_errors": errors,
        "pending": sum(1 for s in subs if s.get("status") == "pending"),
        "review": sum(1 for s in subs if s.get("status") == "review"),
    }


def export_csv(aid: str | None = None) -> str:
    doc = _read_raw()
    subs = doc.get("submissions", [])
    if aid:
        subs = [s for s in subs if s.get("assignment_id") == aid]
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["作业", "学号", "姓名", "状态", "分数", "置信度", "反馈", "申诉"])
    for s in subs:
        a = _assignment(doc, s.get("assignment_id")) or {}
        writer.writerow([a.get("title", s.get("assignment_id")), s.get("student_id"), s.get("student"),
                         s.get("status"), s.get("score", ""), s.get("confidence", ""),
                         "；".join(s.get("feedback") or []),
                         "；".join(x.get("reason", "") for x in s.get("appeals") or [])])
    return "\ufeff" + buf.getvalue()
