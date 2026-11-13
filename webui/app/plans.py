# -*- coding: utf-8 -*-
"""复习计划：把考点按考试日期排进每天可用时长，存 data/plans.json。

只做确定性排期，不调用大模型。前端 #/plan 使用。
"""
from __future__ import annotations

import json
import re
from datetime import date, datetime, timedelta
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DATA_EXAMPLE = ROOT / "data.example"

KIND_ORDER = {"study": 0, "practice": 1, "review": 2, "final": 3}


def _clamp(v, lo, hi):
    return max(lo, min(hi, v))


def _int(v, default, lo, hi):
    try:
        return _clamp(int(float(v)), lo, hi)
    except (TypeError, ValueError):
        return default


def _date(v, field):
    try:
        return date.fromisoformat(str(v))
    except (TypeError, ValueError):
        raise ValueError(f"{field}格式应为 YYYY-MM-DD")


def _safe_id(s: str) -> str:
    s = re.sub(r"[^0-9A-Za-z_-]+", "-", str(s or "")).strip("-")
    return s or "course"


def _task(p: dict, kind: str, minutes: int, weight: float) -> dict:
    return {
        "kind": kind, "title": str(p.get("title") or "考点"),
        "minutes": minutes, "weight": weight,
        "point_id": p.get("id"), "point_title": p.get("title"),
        "lecture_no": p.get("lecture_no"), "importance": p.get("importance"),
        "mastery": p.get("mastery"),
    }
def generate(payload: dict, points_doc: dict) -> dict:
    """按考点生成排期；纯函数，不读写文件。"""
    if not isinstance(payload, dict):
        raise ValueError("请求体必须是 JSON 对象")
    course_id = str(payload.get("course_id") or "").strip()
    if not course_id:
        raise ValueError("请选择课程")
    exam = _date(payload.get("exam_date"), "考试日期")
    start = _date(payload.get("start_date") or date.today().isoformat(), "开始日期")
    if exam <= start:
        raise ValueError("考试日期必须晚于开始日期")
    daily = _int(payload.get("daily_minutes"), 120, 30, 720)
    buffer_days = _int(payload.get("buffer_days"), 1, 0, 14)
    importance = str(payload.get("importance") or "all")
    low_only = bool(payload.get("low_mastery_only"))
    ids = payload.get("point_ids")
    ids = set(str(x) for x in ids) if isinstance(ids, list) and ids else None

    points = [p for p in (points_doc or {}).get("points", [])
              if p.get("course_id") == course_id]
    if ids:
        points = [p for p in points if p.get("id") in ids]
    if importance == "high":
        points = [p for p in points if float(p.get("importance") or 0) >= 0.8]
    elif importance == "mid":
        points = [p for p in points if float(p.get("importance") or 0) >= 0.5]
    if low_only:
        points = [p for p in points if float(p.get("mastery") or 0) < 0.4]
    if not points:
        raise ValueError("该课程没有符合条件的考点，请调整筛选条件")

    last_study = exam - timedelta(days=buffer_days)
    if last_study < start:
        last_study = start
    groups, finals = [], [{
        "kind": "final", "title": "考前速查：公式、错题与易忘点",
        "minutes": 30, "weight": 99, "point_id": None, "point_title": "",
        "lecture_no": None, "importance": None, "mastery": None,
    }]
    for p in points:
        imp = _clamp(float(p.get("importance") or 0), 0, 1)
        mas = _clamp(float(p.get("mastery") or 0), 0, 1)
        freq = _int(p.get("frequency"), 1, 1, 99)
        base = 20 + round(imp * 20) + round((1 - mas) * 15) + min(freq, 5) * 2
        minutes = _clamp(int(round(base / 5.0) * 5), 20, 60)
        weight = imp * 2 + (1 - mas) * 1.5 + min(freq, 5) * 0.1
        g = [_task(p, "study", minutes, weight)]
        if mas < 0.6:
            g.append(_task(p, "review", 15 if mas >= 0.3 else 20, weight - 0.2))
        if imp >= 0.8:
            g.append(_task(p, "practice", 20, weight - 0.1))
        g.sort(key=lambda t: KIND_ORDER.get(t["kind"], 9))
        groups.append((weight, g))
    groups.sort(key=lambda x: -x[0])

    day_list, d = [], start
    while d <= last_study:
        day_list.append(d)
        d += timedelta(days=1)
    loads = {x.isoformat(): 0 for x in day_list}
    out, unscheduled = [], []
    index = {x.isoformat(): i for i, x in enumerate(day_list)}
    for _, g in groups:
        min_idx = 0
        for t in g:
            fit = [x for x in day_list
                   if index[x.isoformat()] >= min_idx
                   and loads[x.isoformat()] + t["minutes"] <= daily]
            if not fit:
                fit = [x for x in day_list
                       if loads[x.isoformat()] + t["minutes"] <= daily]
            if not fit:
                unscheduled.append(t)
                continue
            x = min(fit, key=lambda d: (loads[d.isoformat()], index[d.isoformat()]))
            key = x.isoformat()
            loads[key] += t["minutes"]
            min_idx = index[key]
            out.append({**t, "date": key, "done": False})
    for t in finals:
        cand = [x for x in reversed(day_list)
                if loads[x.isoformat()] + t["minutes"] <= daily]
        if not cand:
            unscheduled.append(t)
            continue
        key = cand[0].isoformat()
        loads[key] += t["minutes"]
        out.append({**t, "date": key, "done": False})
    for i, t in enumerate(out):
        t["id"] = f"t{i + 1:03d}"
    out.sort(key=lambda t: (t["date"], KIND_ORDER.get(t["kind"], 9), t["id"]))
    return {
        "id": f"plan-{_safe_id(course_id)}-{exam.isoformat()}",
        "course_id": course_id,
        "course": str(payload.get("course") or "").strip(),
        "exam_name": str(payload.get("exam_name") or "期中").strip() or "期中",
        "exam_date": exam.isoformat(),
        "start_date": start.isoformat(),
        "daily_minutes": daily,
        "buffer_days": buffer_days,
        "importance": importance,
        "low_mastery_only": low_only,
        "created": datetime.now().isoformat(timespec="seconds"),
        "tasks": out,
        "unscheduled": unscheduled,
    }


def decorate(plan: dict) -> dict:
    """补上按天分组、负载和进度；不修改传入对象。"""
    p = json.loads(json.dumps(plan, ensure_ascii=False))
    tasks = [t for t in p.get("tasks", []) if isinstance(t, dict)]
    daily = int(p.get("daily_minutes") or 120)
    try:
        start = date.fromisoformat(p["start_date"])
        exam = date.fromisoformat(p["exam_date"])
    except Exception:
        start = exam = date.today()
    last_study = exam - timedelta(days=int(p.get("buffer_days") or 0))
    by_day = {}
    for t in tasks:
        by_day.setdefault(str(t.get("date") or ""), []).append(t)
    days, d = [], start
    while d <= exam:
        key = d.isoformat()
        ts = sorted(by_day.get(key, []),
                    key=lambda t: (KIND_ORDER.get(t.get("kind"), 9), t.get("id", "")))
        days.append({
            "date": key, "weekday": d.isoweekday(),
            "minutes": sum(int(t.get("minutes") or 0) for t in ts),
            "capacity": daily, "tasks": ts,
            "buffer": last_study < d < exam, "exam": d == exam,
        })
        d += timedelta(days=1)
    total = sum(int(t.get("minutes") or 0) for t in tasks)
    done = [t for t in tasks if t.get("done")]
    p["summary"] = {
        "task_count": len(tasks), "done_count": len(done),
        "total_minutes": total,
        "done_minutes": sum(int(t.get("minutes") or 0) for t in done),
        "study_days": len([x for x in days if x["minutes"] > 0]),
        "days": days,
        "unscheduled_count": len(p.get("unscheduled") or []),
        "days_left": max(0, (exam - date.today()).days),
        "overloaded_days": len([x for x in days if x["minutes"] > daily]),
        "progress": round(len(done) / len(tasks), 4) if tasks else 0.0,
    }
    return p


def _read_raw() -> dict:
    for base in (DATA, DATA_EXAMPLE):
        f = base / "plans.json"
        if not f.exists():
            continue
        try:
            doc = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        if isinstance(doc, dict) and isinstance(doc.get("plans"), list):
            doc.setdefault("source", "demo" if base == DATA_EXAMPLE else "file")
            return doc
    return {"source": "empty", "plans": []}


def load() -> dict:
    doc = _read_raw()
    doc["plans"] = [decorate(p) for p in doc["plans"] if isinstance(p, dict)]
    return doc


def _save_raw(doc: dict) -> None:
    DATA.mkdir(parents=True, exist_ok=True)
    clean = {
        "source": "file", "updated": date.today().isoformat(),
        "plans": [{k: v for k, v in p.items() if k not in ("summary", "days")}
                  for p in doc.get("plans", [])],
    }
    f = DATA / "plans.json"
    tmp = f.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(clean, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(f)


def upsert(plan: dict) -> dict:
    doc = _read_raw()
    plans = [p for p in doc["plans"] if p.get("id") != plan.get("id")]
    plans.append({k: v for k, v in plan.items() if k not in ("summary", "days")})
    doc["plans"] = plans
    _save_raw(doc)
    return decorate(plan)


def delete(plan_id: str) -> bool:
    doc = _read_raw()
    before = len(doc["plans"])
    doc["plans"] = [p for p in doc["plans"] if p.get("id") != plan_id]
    if len(doc["plans"]) == before:
        return False
    _save_raw(doc)
    return True


def set_done(plan_id: str, done_ids) -> dict | None:
    doc = _read_raw()
    plan = next((p for p in doc["plans"] if p.get("id") == plan_id), None)
    if not plan:
        return None
    done = set(str(x) for x in (done_ids or []))
    for t in plan.get("tasks", []):
        t["done"] = str(t.get("id")) in done
    _save_raw(doc)
    return decorate(plan)