# -*- coding: utf-8 -*-
"""练习与测验：确定性出题、六项质量检测、组卷、闪卡与错题本。

不调用大模型；所有题目由考点模板生成，结果保存在 data/ 下。
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import time
import uuid
from datetime import date, timedelta
from pathlib import Path

from urllib.parse import quote as _quote

from . import readonly, vault

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
QUESTIONS_FILE = DATA / "questions.json"
QUIZZES_FILE = DATA / "quizzes.json"
FLASHCARDS_FILE = DATA / "flashcards.json"
WRONG_FILE = DATA / "wrongbook.json"

TYPES = {"choice": "选择", "fill": "填空", "short": "简答", "proof": "证明"}
DIFFICULTY = {"easy": "易", "medium": "中", "hard": "难"}


def _read(path: Path, default):
    try:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return default


def _write(path: Path, doc) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _vault_points(course_id: str | None = None, vault_id: str | None = None) -> list[dict]:
    """从本地 Vault 讲义（fuse.json）提炼可出题/可制卡的知识点，全部自带视频与 PDF 跳转链接。"""
    vk = vault.extract_course_knowledge(course_id=course_id or None, vault_id=vault_id or None)
    pts: list[dict] = []
    for lec in vk.get("lectures") or []:
        lid = lec["id"]
        ldir = vault.resolve_lecture_dir(lid)
        fuse = vault._load_json(ldir / "fuse.json") if ldir else {}
        for idx, sec in enumerate(fuse.get("sections") or []):
            title = str(sec.get("title") or "").strip()
            blocks = sec.get("blocks") or []
            texts = [str(b.get("text") or "").strip() for b in blocks if str(b.get("text") or "").strip()]
            if not title or not texts:
                continue
            summary = " ".join(texts)[:220]
            t0 = sec.get("t_start")
            if t0 is None and blocks:
                t0 = blocks[0].get("t")
            rurl = f"/reader.html?vault={_quote(lid)}&tab=pdf" + (f"&t={int(t0)}" if t0 is not None else "")
            pts.append({
                "id": f"vpt_{lid}_{idx}",
                "course_id": lec.get("course_id") or "",
                "course": lec.get("course") or "",
                "title": title,
                "summary": summary,
                "source_text": "\n".join(texts[:4])[:480],
                "importance": 0.72,
                "frequency": 1,
                "lecture_no": lec.get("no"),
                "lecture_title": lec.get("title"),
                "vault_id": lid,
                "start": t0,
                "reader_url": rurl,
                "tags": [lec.get("course") or "本地讲义"],
            })
            if len(pts) >= 40:
                return pts
    return pts


def _points(course_id: str | None, vault_id: str | None = None) -> list[dict]:
    pts = readonly.exam_points(course=course_id or None).get("points", [])
    if vault_id:
        matched = [p for p in pts if p.get("vault_id") == vault_id]
        if matched:
            return matched
        return _vault_points(course_id=course_id, vault_id=vault_id)
    if pts:
        return pts
    return _vault_points(course_id=course_id)


def _clamp(value, lo, hi):
    return max(lo, min(hi, value))


def _norm(text) -> str:
    return re.sub(r"\s+", "", str(text or "")).lower()


def _tokens(text) -> set:
    return set(re.findall(r"[0-9A-Za-z_\u4e00-\u9fff]{2,}", str(text or "").lower()))


def _jaccard(a: str, b: str) -> float:
    sa, sb = _tokens(a), _tokens(b)
    return len(sa & sb) / max(1, len(sa | sb))


def _seed(point_id: str, kind: str, index: int) -> int:
    raw = f"{point_id}|{kind}|{index}".encode("utf-8")
    return int(hashlib.md5(raw).hexdigest()[:8], 16)


def _choice(point: dict, points: list[dict], index: int) -> dict:
    rng = random.Random(_seed(point.get("id", ""), "choice", index))
    correct = point.get("summary") or point.get("title") or ""
    others = [p.get("summary") or p.get("title") or "" for p in points
              if p.get("id") != point.get("id") and (p.get("summary") or p.get("title"))]
    rng.shuffle(others)
    options = [correct] + others[:3]
    while len(options) < 4:
        options.append("以上说法都不完整")
    rng.shuffle(options)
    answer_index = options.index(correct)
    return {
        "type": "choice", "stem": f"关于「{point.get('title')}」，下列说法正确的是？",
        "options": options, "answer": "ABCD"[answer_index], "answer_index": answer_index,
        "answer_text": correct,
    }


def _fill(point: dict) -> dict:
    return {
        "type": "fill", "options": [],
        "stem": f"「{point.get('title')}」的核心结论是：______。",
        "answer": point.get("summary") or point.get("source_text") or point.get("title") or "",
        "answer_text": point.get("summary") or point.get("source_text") or "",
    }


def _short(point: dict, proof: bool = False) -> dict:
    stem = (f"请证明或说明「{point.get('title')}」的关键结论、适用条件与常见错误。"
            if proof else f"简述「{point.get('title')}」的关键步骤、适用条件与常见错误。")
    return {
        "type": "proof" if proof else "short", "options": [], "stem": stem,
        "answer": point.get("source_text") or point.get("summary") or "",
        "answer_text": point.get("source_text") or point.get("summary") or "",
    }


def _quality(q: dict, previous: list[dict], point: dict, target: str) -> dict:
    answer = q.get("answer_text") or q.get("answer") or ""
    stem = q.get("stem") or ""
    importance = float(point.get("importance") or 0)
    coverage = round(_clamp(0.55 + 0.4 * importance + 0.05 * min(3, int(point.get("frequency") or 0)) / 3, 0, 1), 2)
    answerability = round(_clamp(0.4 + len(answer) / 180, 0, 1), 2)
    if q.get("type") == "choice":
        opts = [str(x) for x in q.get("options") or []]
        distinct = len(set(_norm(x) for x in opts)) / max(1, len(opts))
        ambiguity = round(_clamp(0.05 + (1 - distinct) * 0.7, 0, 1), 2)
    elif q.get("type") == "fill":
        ambiguity = 0.18 if len(answer) >= 8 else 0.45
    else:
        ambiguity = 0.12
    duplicate = round(max([_jaccard(stem, p.get("stem") or "") for p in previous] or [0]), 2)
    leakage = 0.7 if (q.get("type") != "choice" and _norm(answer) and _norm(answer) in _norm(stem)) else 0.02
    target_score = {"easy": 0.35, "medium": 0.6, "hard": 0.85}.get(target, 0.6)
    actual = {"easy": 0.35, "medium": 0.6, "hard": 0.85}.get(q.get("difficulty", "medium"), 0.6)
    difficulty_fit = round(1 - abs(actual - target_score), 2)
    overall = round(_clamp(0.24 * coverage + 0.18 * answerability + 0.18 * (1 - ambiguity)
                           + 0.14 * (1 - duplicate) + 0.12 * (1 - leakage)
                           + 0.14 * difficulty_fit, 0, 1), 2)
    passed = overall >= 0.62 and ambiguity <= 0.4 and duplicate <= 0.5 and leakage <= 0.3
    return {
        "coverage": coverage, "answerability": answerability, "ambiguity": ambiguity,
        "duplicate": duplicate, "leakage": leakage, "difficulty_fit": difficulty_fit,
        "overall": overall, "passed": passed,
    }


def generate_questions(payload: dict, save: bool = True) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("请求体必须是 JSON 对象")
    course_id = str(payload.get("course_id") or "").strip()
    vault_id = str(payload.get("vault_id") or "").strip()
    points = _points(course_id, vault_id=vault_id or None)
    wanted = [str(x) for x in payload.get("point_ids") or [] if x]
    if wanted:
        points = [p for p in points if p.get("id") in wanted]
    if not points:
        raise ValueError("没有可选考点或本地讲义，请先在「课程讲义」或「知识中心」准备数据")
    count = _clamp(int(payload.get("count") or 10), 1, 60)
    types = [t for t in (payload.get("types") or ["choice", "fill", "short"])
             if t in TYPES] or ["choice"]
    target = str(payload.get("difficulty") or "medium")
    existing = _read(QUESTIONS_FILE, {"source": "file", "questions": []}).get("questions", [])
    previous = list(existing)
    generated = []
    now = time.time()
    for i in range(count):
        point = points[i % len(points)]
        kind = types[i % len(types)]
        if kind == "choice":
            body = _choice(point, points, i)
        elif kind == "fill":
            body = _fill(point)
        elif kind == "proof":
            body = _short(point, proof=True)
        else:
            body = _short(point)
        imp = float(point.get("importance") or 0)
        diff = "hard" if imp >= 0.8 else ("medium" if imp >= 0.5 else "easy")
        q = {
            "id": "q_" + uuid.uuid4().hex[:10], "course_id": course_id or point.get("course_id") or "",
            "course": point.get("course") or "", "point_id": point.get("id"),
            "point_title": point.get("title"), "lecture_no": point.get("lecture_no"),
            "vault_id": point.get("vault_id") or vault_id,
            "t_start": point.get("start"),
            "reader_url": point.get("reader_url") or "",
            "type": kind, "type_label": TYPES[kind], "difficulty": diff,
            "difficulty_label": DIFFICULTY[diff], "score": 10 if kind in ("choice", "fill") else 15,
            "created": now, **body,
        }
        q["quality"] = _quality(q, previous, point, target)
        previous.append(q)
        generated.append(q)
    if save:
        existing.extend(generated)
        _write(QUESTIONS_FILE, {"source": "file", "updated": date.today().isoformat(),
                                "questions": existing[-800:]})
    return {"source": "generated", "total": len(generated), "questions": generated}


def list_questions(course: str | None = None, point_id: str | None = None) -> dict:
    doc = _read(QUESTIONS_FILE, {"source": "empty", "questions": []})
    items = doc.get("questions", [])
    if course:
        items = [q for q in items if q.get("course_id") == course]
    if point_id:
        items = [q for q in items if q.get("point_id") == point_id]
    return {"source": doc.get("source", "empty"), "total": len(items),
            "questions": list(reversed(items))}


def delete_question(qid: str) -> bool:
    doc = _read(QUESTIONS_FILE, {"source": "file", "questions": []})
    before = len(doc.get("questions", []))
    doc["questions"] = [q for q in doc.get("questions", []) if q.get("id") != qid]
    if len(doc["questions"]) == before:
        return False
    _write(QUESTIONS_FILE, doc)
    return True


def check_questions(payload: dict) -> dict:
    ids = [str(x) for x in payload.get("question_ids") or [] if x]
    doc = _read(QUESTIONS_FILE, {"source": "file", "questions": []})
    items = doc.get("questions", [])
    if ids:
        items = [q for q in items if q.get("id") in ids]
    by_point: dict[str, dict] = {}
    issues = []
    for q in items:
        quality = q.get("quality") or {}
        point = q.get("point_id") or "unknown"
        row = by_point.setdefault(point, {"point_id": point, "point_title": q.get("point_title"),
                                          "count": 0, "passed": 0, "sum": 0.0})
        row["count"] += 1
        row["sum"] += float(quality.get("overall") or 0)
        row["passed"] += 1 if quality.get("passed") else 0
        for key in ("ambiguity", "duplicate", "leakage"):
            if float(quality.get(key) or 0) > (0.4 if key == "ambiguity" else 0.5):
                issues.append({"question_id": q.get("id"), "kind": key,
                               "value": quality.get(key), "stem": q.get("stem")})
    rows = []
    for row in by_point.values():
        row["average"] = round(row["sum"] / max(1, row["count"]), 2)
        row.pop("sum", None)
        rows.append(row)
    passed = sum(1 for q in items if (q.get("quality") or {}).get("passed"))
    overall = round(sum(float((q.get("quality") or {}).get("overall") or 0) for q in items)
                    / max(1, len(items)), 2)
    return {
        "source": "generated", "total": len(items), "passed": passed,
        "failed": len(items) - passed, "overall": overall,
        "coverage": round(sum(float((q.get("quality") or {}).get("coverage") or 0) for q in items)
                           / max(1, len(items)), 2),
        "issues": issues[:50], "by_point": sorted(rows, key=lambda x: -x["average"]),
        "dimensions": ["覆盖度", "可答性", "歧义", "重复", "泄题", "难度校准"],
    }


def build_quiz(payload: dict) -> dict:
    ids = [str(x) for x in payload.get("question_ids") or [] if x]
    doc = _read(QUESTIONS_FILE, {"source": "file", "questions": []})
    bank = {q.get("id"): q for q in doc.get("questions", [])}
    if ids:
        questions = [bank[x] for x in ids if x in bank]
    else:
        questions = list(bank.values())
    if not questions:
        raise ValueError("题库为空，请先生成题目")
    candidates = questions
    questions = [q for q in candidates if (q.get("quality") or {}).get("passed", True)]
    quality_fallback = not questions
    if quality_fallback:
        # 全部被质量检测标为“需复核”时仍允许组卷，避免二次生成后无法出卷的死路；
        # 前端会继续显示每题的质量徽章，可自行取舍。
        questions = candidates
    quiz_id = "quiz_" + uuid.uuid4().hex[:8]
    total = sum(int(q.get("score") or 10) for q in questions)
    quiz = {
        "id": quiz_id, "title": str(payload.get("title") or "限时测验").strip(),
        "course_id": payload.get("course_id") or questions[0].get("course_id"),
        "question_ids": [q.get("id") for q in questions],
        "time_limit": _clamp(int(payload.get("time_limit") or 30), 5, 240),
        "total_score": total, "created": time.time(),
        "blueprint": {t: sum(1 for q in questions if q.get("type") == t) for t in TYPES},
        "quality_fallback": quality_fallback,
        "quality_excluded": len(candidates) - len(questions),
    }
    docq = _read(QUIZZES_FILE, {"source": "file", "quizzes": []})
    docq.setdefault("quizzes", []).append(quiz)
    _write(QUIZZES_FILE, docq)
    return quiz


def list_quizzes(course: str | None = None) -> dict:
    doc = _read(QUIZZES_FILE, {"source": "empty", "quizzes": []})
    items = doc.get("quizzes", [])
    if course:
        items = [q for q in items if q.get("course_id") == course]
    return {"source": doc.get("source", "empty"), "total": len(items),
            "quizzes": list(reversed(items))}


def get_quiz(quiz_id: str, with_answers: bool = False) -> dict | None:
    doc = _read(QUIZZES_FILE, {"source": "file", "quizzes": []})
    quiz = next((q for q in doc.get("quizzes", []) if q.get("id") == quiz_id), None)
    if not quiz:
        return None
    bank = {q.get("id"): q for q in _read(QUESTIONS_FILE, {"questions": []}).get("questions", [])}
    questions = []
    for qid in quiz.get("question_ids", []):
        q = bank.get(qid)
        if not q:
            continue
        item = {k: v for k, v in q.items() if with_answers or k not in ("answer", "answer_text", "answer_index")}
        questions.append(item)
    return {**quiz, "questions": questions}


def _answer_correct(q: dict, answer) -> bool:
    if answer is None:
        return False
    if q.get("type") == "choice":
        return str(answer).strip().upper()[:1] == str(q.get("answer") or "").upper()[:1]
    expected = _norm(q.get("answer_text") or q.get("answer"))
    got = _norm(answer)
    if not got:
        return False
    if expected in got or got in expected:
        return True
    a, b = _tokens(expected), _tokens(got)
    return len(a & b) / max(1, len(a)) >= 0.35


def submit_quiz(quiz_id: str, answers: dict) -> dict:
    quiz = get_quiz(quiz_id, with_answers=True)
    if not quiz:
        raise ValueError("试卷不存在")
    answers = answers or {}
    rows = []
    score = 0
    for q in quiz.get("questions", []):
        got = answers.get(q.get("id"))
        ok = _answer_correct(q, got)
        if ok:
            score += int(q.get("score") or 10)
        else:
            add_wrong({"course_id": q.get("course_id"), "point_id": q.get("point_id"),
                       "point_title": q.get("point_title"), "question_id": q.get("id"),
                       "vault_id": q.get("vault_id") or "", "t_start": q.get("t_start"),
                       "reader_url": q.get("reader_url") or "",
                       "stem": q.get("stem"), "user_answer": got or "",
                       "answer": q.get("answer_text") or q.get("answer") or "",
                       "explanation": q.get("answer_text") or q.get("answer") or ""})
        rows.append({"question_id": q.get("id"), "stem": q.get("stem"), "type": q.get("type"),
                     "point_id": q.get("point_id"), "vault_id": q.get("vault_id") or "",
                     "reader_url": q.get("reader_url") or "",
                     "user_answer": got or "", "correct": ok,
                     "answer": q.get("answer_text") or q.get("answer") or "",
                     "score": int(q.get("score") or 10) if ok else 0})
    result = {"quiz_id": quiz_id, "score": score, "total_score": quiz.get("total_score", 0),
              "correct": sum(1 for r in rows if r["correct"]), "total": len(rows),
              "rows": rows, "submitted": time.time()}
    doc = _read(QUIZZES_FILE, {"source": "file", "quizzes": []})
    for q in doc.get("quizzes", []):
        if q.get("id") == quiz_id:
            q["last_result"] = result
    _write(QUIZZES_FILE, doc)
    return result


def flashcards(course: str | None = None, vault_id: str | None = None) -> dict:
    points = _points(course, vault_id=vault_id or None)
    doc = _read(FLASHCARDS_FILE, {"source": "file", "cards": {}, "custom": []})
    states = doc.get("cards", {})
    today = date.today().isoformat()
    cards = []
    for c in doc.get("custom", []):
        if course and c.get("course_id") and c.get("course_id") != course:
            continue
        if vault_id and c.get("vault_id") and c.get("vault_id") != vault_id:
            continue
        st = states.get(c["id"], {})
        cards.append({
            **c,
            "ease": st.get("ease", 2.5), "interval": st.get("interval", 0),
            "reviews": st.get("reviews", 0), "due": st.get("due", today),
            "due_now": st.get("due", today) <= today,
        })
    for p in points:
        cid = "fc_" + str(p.get("id"))
        st = states.get(cid, {})
        cards.append({
            "id": cid, "course_id": p.get("course_id"), "point_id": p.get("id"),
            "vault_id": p.get("vault_id") or "", "t_start": p.get("start"),
            "reader_url": p.get("reader_url") or "",
            "front": p.get("title"), "back": p.get("summary") or p.get("source_text") or "",
            "tags": p.get("tags") or [], "importance": p.get("importance"),
            "ease": st.get("ease", 2.5), "interval": st.get("interval", 0),
            "reviews": st.get("reviews", 0), "due": st.get("due", today),
            "due_now": st.get("due", today) <= today,
        })
    cards.sort(key=lambda c: (not c["due_now"], c["due"]))
    return {"source": "generated", "total": len(cards),
            "due": sum(1 for c in cards if c["due_now"]), "cards": cards}


def add_custom_flashcard(front: str, back: str, *, course_id: str = "", vault_id: str = "",
                         point_id: str = "", reader_url: str = "") -> dict:
    f = (front or "").strip()
    b = (back or "").strip()
    if not f or not b:
        raise ValueError("卡片正面与背面均不能为空")
    doc = _read(FLASHCARDS_FILE, {"source": "file", "cards": {}, "custom": []})
    card = {
        "id": "fc_qa_" + uuid.uuid4().hex[:8],
        "course_id": course_id,
        "point_id": point_id,
        "vault_id": vault_id,
        "reader_url": reader_url,
        "front": f[:240],
        "back": b[:1200],
        "tags": ["有问必答"],
        "importance": 0.8,
    }
    doc.setdefault("custom", []).append(card)
    _write(FLASHCARDS_FILE, doc)
    return card


def review_card(card_id: str, grade: str) -> dict:
    grade = grade if grade in ("again", "hard", "good", "easy") else "good"
    doc = _read(FLASHCARDS_FILE, {"source": "file", "cards": {}})
    card = doc.setdefault("cards", {}).setdefault(card_id, {})
    ease = float(card.get("ease", 2.5))
    interval = int(card.get("interval", 0))
    if grade == "again":
        interval, ease = 1, max(1.3, ease - 0.2)
    elif grade == "hard":
        interval, ease = max(1, int(interval * 1.2) or 1), max(1.3, ease - 0.1)
    elif grade == "easy":
        interval, ease = max(3, int(interval * 2.5) or 7), min(3.2, ease + 0.15)
    else:
        interval, ease = max(1, int(interval * 1.8) or 4), ease
    due = (date.today() + timedelta(days=interval)).isoformat()
    card.update({"ease": round(ease, 2), "interval": interval, "due": due,
                 "reviews": int(card.get("reviews", 0)) + 1,
                 "last_grade": grade, "last_review": date.today().isoformat()})
    _write(FLASHCARDS_FILE, doc)
    return {"id": card_id, **card}


def list_wrong(course: str | None = None, include_resolved: bool = False) -> dict:
    doc = _read(WRONG_FILE, {"source": "file", "items": []})
    items = doc.get("items", [])
    if course:
        items = [x for x in items if x.get("course_id") == course]
    if not include_resolved:
        items = [x for x in items if not x.get("resolved")]
    return {"source": doc.get("source", "file"), "total": len(items),
            "items": list(reversed(items))}


def add_wrong(entry: dict) -> dict:
    doc = _read(WRONG_FILE, {"source": "file", "items": []})
    item = {"id": "w_" + uuid.uuid4().hex[:8], "created": time.time(),
            "resolved": False, **entry}
    doc.setdefault("items", []).append(item)
    _write(WRONG_FILE, doc)
    return item


def update_wrong(wid: str, resolved: bool) -> bool:
    doc = _read(WRONG_FILE, {"source": "file", "items": []})
    item = next((x for x in doc.get("items", []) if x.get("id") == wid), None)
    if not item:
        return False
    item["resolved"] = bool(resolved)
    _write(WRONG_FILE, doc)
    return True


def delete_wrong(wid: str) -> bool:
    doc = _read(WRONG_FILE, {"source": "file", "items": []})
    before = len(doc.get("items", []))
    doc["items"] = [x for x in doc.get("items", []) if x.get("id") != wid]
    if len(doc["items"]) == before:
        return False
    _write(WRONG_FILE, doc)
    return True
