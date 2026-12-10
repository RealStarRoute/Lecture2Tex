# -*- coding: utf-8 -*-
"""北大教学网（PKU Blackboard）课程元数据同步、存储与本地讲义对齐。

同步数据统一存放在 `data/_pku_sync/`（被 .gitignore 忽略，绝不入库）。
"""
from __future__ import annotations

import hashlib
import json
import re
import time
from pathlib import Path
from typing import Any

from . import lecture_alerts, vault


def sync_root() -> Path:
    root = vault.vault_root() / "_pku_sync"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _safe_id(raw: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", (raw or "").strip())
    return s or hashlib.sha1((raw or "x").encode("utf-8")).hexdigest()[:12]


def clean_course_name(raw_name: str) -> str:
    """将教学网课程全名归一化为简洁目录名（去掉学期后缀、多余空格与非法路径字符）。"""
    s = (raw_name or "").strip()
    # 去掉 (26-27学年第1学期) / （2025-2026学年第2学期） 等后缀
    s = re.sub(r"[（(]\s*\d{2,4}\s*[-–—]\s*\d{2,4}\s*学年[^)）]*[)）]", "", s)
    s = re.sub(r"[（(]\s*\d{4}\s*[-–—]\s*\d{4}[^)）]*[)）]", "", s)
    s = re.sub(r"^\s*\d{6,10}\s*[-_.\s]+", "", s)
    s = re.sub(r'[\\/:*?"<>|]+', " ", s)
    s = re.sub(r"\s+", " ", s).strip(" .-_")
    return s or "北大课程"


_COURSE_ALIASES = {
    "信物": "信息科学中的物理学",
    "高代": "高等代数",
    "数分": "数学分析",
    "高数": "高等数学",
}


def _match_local_course_dir(clean_name: str) -> tuple[str, str]:
    """若本地 data/ 已有同名、别名或前缀匹配课程目录，优先复用其 course_id 与目录名。"""
    norm_target = re.sub(r"[\s()（）【】\[\]IⅠⅡⅢ上下123]+", "", clean_name).lower()
    existing = vault.list_course_dirs()
    # 1. 精确匹配
    for c in existing:
        if c["name"] == clean_name:
            return c["name"], c["name"]
    # 2. 常见课程简称别名匹配（如 data/信物 ↔ 信息科学中的物理学（上））
    for c in existing:
        alias_full = _COURSE_ALIASES.get(c["name"])
        if alias_full and alias_full in clean_name:
            return c["name"], c["name"]
    # 3. 去括号/罗马数字后匹配（如「数学分析 (I)」匹配已有「数学分析」）
    for c in existing:
        norm_c = re.sub(r"[\s()（）【】\[\]IⅠⅡⅢ上下123]+", "", c["name"]).lower()
        if norm_c and norm_target and (norm_c == norm_target or norm_c in norm_target or norm_target in norm_c):
            return c["name"], c["name"]
    return clean_name, clean_name


def _index_path() -> Path:
    return sync_root() / "index.json"


def _course_path(pku_course_id: str) -> Path:
    d = sync_root() / "courses"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{_safe_id(pku_course_id)}.json"


def load_index() -> dict[str, Any]:
    p = _index_path()
    if not p.is_file():
        return {"updated_at": 0, "courses": {}}
    try:
        doc = json.loads(p.read_text(encoding="utf-8", errors="replace"))
        if isinstance(doc, dict) and isinstance(doc.get("courses"), dict):
            return doc
    except Exception:
        pass
    return {"updated_at": 0, "courses": {}}


def _save_index(idx: dict[str, Any]) -> None:
    idx["updated_at"] = round(time.time(), 1)
    _index_path().write_text(json.dumps(idx, ensure_ascii=False, indent=2), encoding="utf-8")


def load_course_record(pku_course_id: str) -> dict[str, Any]:
    p = _course_path(pku_course_id)
    if p.is_file():
        try:
            doc = json.loads(p.read_text(encoding="utf-8", errors="replace"))
            if isinstance(doc, dict):
                return doc
        except Exception:
            pass
    return {
        "pku_course_id": pku_course_id,
        "raw_name": "",
        "clean_name": "",
        "local_course": "",
        "term": "",
        "url": "",
        "updated_at": 0,
        "videos": [],
        "announcements": [],
        "assignments": [],
        "materials": [],
        "nav_links": [],
    }


def save_course_record(rec: dict[str, Any]) -> dict[str, Any]:
    cid = str(rec.get("pku_course_id") or "").strip()
    if not cid:
        raise ValueError("缺少 pku_course_id")
    rec["updated_at"] = round(time.time(), 1)
    if rec.get("raw_name") and not rec.get("clean_name"):
        rec["clean_name"] = clean_course_name(rec["raw_name"])
    if rec.get("clean_name") and not rec.get("local_course"):
        local_name, _ = _match_local_course_dir(rec["clean_name"])
        rec["local_course"] = local_name

    _course_path(cid).write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")

    idx = load_index()
    idx["courses"][cid] = {
        "pku_course_id": cid,
        "raw_name": rec.get("raw_name") or "",
        "clean_name": rec.get("clean_name") or "",
        "local_course": rec.get("local_course") or "",
        "term": rec.get("term") or "",
        "url": rec.get("url") or "",
        "updated_at": rec["updated_at"],
        "video_count": len(rec.get("videos") or []),
        "announcement_count": len(rec.get("announcements") or []),
        "assignment_count": len(rec.get("assignments") or []),
        "material_count": len(rec.get("materials") or []),
    }
    _save_index(idx)
    return rec


def upsert_course_list(courses: list[dict[str, Any]]) -> dict[str, Any]:
    """合并教学网首页爬到的课程清单。"""
    idx = load_index()
    count = 0
    for c in courses:
        cid = str(c.get("pku_course_id") or c.get("course_id") or "").strip()
        if not cid:
            continue
        rec = load_course_record(cid)
        raw_name = str(c.get("raw_name") or c.get("name") or rec.get("raw_name") or "").strip()
        if raw_name:
            rec["raw_name"] = raw_name
            rec["clean_name"] = clean_course_name(raw_name)
            local_name, _ = _match_local_course_dir(rec["clean_name"])
            rec["local_course"] = local_name
        if c.get("term"):
            rec["term"] = str(c["term"]).strip()
        if c.get("url"):
            rec["url"] = str(c["url"]).strip()
        save_course_record(rec)
        count += 1
    idx = load_index()
    return {"ok": True, "synced": count, "total_courses": len(idx["courses"])}


def _video_key(v: dict[str, Any]) -> str:
    vid = str(v.get("video_id") or v.get("id") or "").strip()
    if vid:
        return vid
    play = str(v.get("play_url") or "").strip()
    title = str(v.get("title") or "").strip()
    return hashlib.sha1(f"{play}|{title}".encode("utf-8")).hexdigest()[:12]


def merge_course_payload(pku_course_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """增量合并单门课的实录列表、公告、作业、课件与导航链接。"""
    rec = load_course_record(pku_course_id)
    if payload.get("raw_name"):
        rec["raw_name"] = str(payload["raw_name"]).strip()
        rec["clean_name"] = clean_course_name(rec["raw_name"])
        local_name, _ = _match_local_course_dir(rec["clean_name"])
        rec["local_course"] = local_name
    if payload.get("url"):
        rec["url"] = str(payload["url"]).strip()
    if isinstance(payload.get("nav_links"), list):
        rec["nav_links"] = payload["nav_links"][:40]

    # 合并课堂实录列表（保留既有本地绑定字段，即使教学网新增实录导致 row_N 索引偏移也不脱钩）
    if isinstance(payload.get("videos"), list):
        old_list = rec.get("videos") or []
        old_by_key = {_video_key(v): v for v in old_list}
        old_by_title = {str(v.get("title") or "").strip(): v for v in old_list if str(v.get("title") or "").strip()}
        old_by_date = {str(v.get("date") or "").strip(): v for v in old_list if str(v.get("date") or "").strip()}
        merged_videos: list[dict[str, Any]] = []
        seen: set[str] = set()
        for raw_v in payload["videos"]:
            if not isinstance(raw_v, dict):
                continue
            vk = _video_key(raw_v)
            if vk in seen:
                continue
            seen.add(vk)
            raw_title = str(raw_v.get("title") or "").strip()
            raw_date = str(raw_v.get("date") or "").strip()
            prev = (
                old_by_key.get(vk)
                or (old_by_title.get(raw_title) if raw_title else None)
                or (old_by_date.get(raw_date) if raw_date else None)
                or {}
            )
            merged_videos.append({
                "video_id": vk,
                "title": raw_title or str(prev.get("title") or "").strip(),
                "date": raw_date or str(prev.get("date") or "").strip(),
                "teacher": str(raw_v.get("teacher") or prev.get("teacher") or "").strip(),
                "play_url": str(raw_v.get("play_url") or prev.get("play_url") or "").strip(),
                "vault_lecture_id": prev.get("vault_lecture_id") or "",
                "job_id": prev.get("job_id") or "",
            })
        if merged_videos:
            rec["videos"] = merged_videos

    for field in ("announcements", "assignments", "materials"):
        if isinstance(payload.get(field), list) and payload[field]:
            rec[field] = payload[field][:120]

    return save_course_record(rec)


def bind_video_to_lecture(
    pku_course_id: str,
    video_id: str,
    vault_lecture_id: str,
    job_id: str = "",
) -> None:
    """将教学网实录条与本地讲次目录、流水线任务 ID 持久化绑定。"""
    rec = load_course_record(pku_course_id)
    changed = False
    for v in rec.get("videos") or []:
        if _video_key(v) == video_id:
            if vault_lecture_id:
                v["vault_lecture_id"] = vault_lecture_id
            if job_id:
                v["job_id"] = job_id
            changed = True
            break
    if changed:
        save_course_record(rec)


def _scan_local_pku_bindings(
    course_name: str,
    local_lecs: list[dict[str, Any]] | None = None,
) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    """扫描本地 data/<课程名>/*/pku_meta.json 及日期目录名，建立 (by_vid, by_title, by_date) 稳定映射。"""
    by_vid: dict[str, dict[str, Any]] = {}
    by_title: dict[str, dict[str, Any]] = {}
    by_date: dict[str, dict[str, Any]] = {}
    lecs = local_lecs if local_lecs is not None else vault.list_lectures(course_name=course_name)
    for lec in lecs:
        ldir = vault.resolve_lecture_dir(lec["id"])
        if ldir is None:
            continue
        dir_date = vault.extract_date_from_name(ldir.name)
        if dir_date and dir_date not in by_date:
            by_date[dir_date] = lec
        meta_p = ldir / "pku_meta.json"
        if meta_p.is_file():
            try:
                m = json.loads(meta_p.read_text(encoding="utf-8", errors="replace"))
                vid = str(m.get("video_id") or "").strip()
                if vid:
                    by_vid[vid] = lec
                title = str(m.get("title") or "").strip()
                if title and title not in by_title:
                    by_title[title] = lec
                mdate = vault.extract_date_from_name(
                    str(m.get("lecture_date") or m.get("date") or m.get("title") or "")
                )
                if mdate and mdate not in by_date:
                    by_date[mdate] = lec
            except Exception:
                pass
    return by_vid, by_title, by_date


def _video_sort_key(v: dict[str, Any], orig_idx: int) -> tuple[int, str, int]:
    """按时间倒序排序键（新课在前）：配合 reverse=True，有日期的按 YYYY-MM-DD HH:MM:SS 降序排在前。"""
    raw_date = str(v.get("date") or "").strip()
    if re.match(r"^\d{4}-\d{2}-\d{2}", raw_date):
        return (1, raw_date, -orig_idx)
    extracted = vault.extract_date_from_name(str(v.get("title") or raw_date))
    if extracted:
        return (1, extracted, -orig_idx)
    return (0, str(v.get("title") or ""), -orig_idx)


def build_course_view(
    pku_course_id: str,
    *,
    jobs_by_id: dict[str, dict[str, Any]] | None = None,
    downloads_by_key: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """构建课堂实录右侧面板完整数据：融合教学网实录 + 本地讲义 + 实时任务/下载进度 + 公告作业课件。"""
    rec = load_course_record(pku_course_id)
    local_course = rec.get("local_course") or clean_course_name(rec.get("raw_name") or pku_course_id)
    local_lecs = vault.list_lectures(course_name=local_course)
    local_by_id = {x["id"]: x for x in local_lecs}
    by_vid, by_title, by_date = _scan_local_pku_bindings(local_course, local_lecs)

    jobs_map = jobs_by_id or {}
    dl_map = downloads_by_key or {}

    raw_videos = list(rec.get("videos") or [])
    indexed_videos = sorted(
        enumerate(raw_videos),
        key=lambda pair: _video_sort_key(pair[1], pair[0]),
        reverse=True,
    )

    matched_local_ids: set[str] = set()
    video_cards: list[dict[str, Any]] = []

    for _, v in indexed_videos:
        vk = _video_key(v)
        v_title = str(v.get("title") or "").strip()
        v_date = vault.extract_date_from_name(str(v.get("date") or v_title))
        lec = by_vid.get(vk) or local_by_id.get(v.get("vault_lecture_id") or "")
        if lec is None and v_title:
            cand = by_title.get(v_title)
            if cand is not None and cand["id"] not in matched_local_ids:
                lec = cand
        if lec is None and v_date:
            cand = by_date.get(v_date)
            if cand is not None and cand["id"] not in matched_local_ids:
                lec = cand
        if lec is None and v_date:
            for cand in local_lecs:
                if cand["id"] not in matched_local_ids and v_date in (cand.get("title") or ""):
                    lec = cand
                    break
        if lec is not None:
            matched_local_ids.add(lec["id"])

        dl_state = dl_map.get(f"{pku_course_id}:{vk}")
        jid = (dl_state or {}).get("job_id") or v.get("job_id") or ""
        job = jobs_map.get(jid) if jid else None

        video_cards.append({
            "video_id": vk,
            "title": v_title or (lec["title"] if lec else "未命名实录"),
            "date": v.get("date") or "",
            "teacher": v.get("teacher") or "",
            "play_url": v.get("play_url") or "",
            "local_lecture": lec,
            "download": dl_state,
            "job": job,
        })

    # 保留未匹配讲次供后端/API 使用（课堂实录界面不再重复展示底部本地区块）
    extra_local = [x for x in local_lecs if x["id"] not in matched_local_ids]

    # 仅读取本课相关讲次的已精炼课堂提醒缓存，省去前端二次 HTTP 请求与全盘扫描
    course_alerts: dict[str, list[dict[str, Any]]] = {}
    for lec in local_lecs:
        ldir = vault.resolve_lecture_dir(lec["id"])
        if ldir is not None:
            cached = lecture_alerts.get_cached_alerts(ldir)
            if cached:
                course_alerts[lec["id"]] = cached

    return {
        "pku_course_id": pku_course_id,
        "raw_name": rec.get("raw_name") or local_course,
        "clean_name": rec.get("clean_name") or local_course,
        "local_course": local_course,
        "local_course_id": local_lecs[0]["course_id"] if local_lecs else local_course,
        "updated_at": rec.get("updated_at") or 0,
        "videos": video_cards,
        "extra_local_lectures": extra_local,
        "alerts": course_alerts,
        "announcements": rec.get("announcements") or [],
        "assignments": rec.get("assignments") or [],
        "materials": rec.get("materials") or [],
        "stats": {
            "video_count": len(video_cards),
            "generated_count": sum(1 for c in video_cards if c["local_lecture"] and c["local_lecture"].get("has_pdf")),
            "announcement_count": len(rec.get("announcements") or []),
            "assignment_count": len(rec.get("assignments") or []),
            "material_count": len(rec.get("materials") or []),
        },
    }
