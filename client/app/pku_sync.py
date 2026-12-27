# -*- coding: utf-8 -*-
"""北大教学网（PKU Blackboard）课程元数据同步、存储与本地讲义对齐。

同步数据统一存放在 `data/_pku_sync/`（被 .gitignore 忽略，绝不入库）。
"""
from __future__ import annotations

import hashlib
import json
import threading
import re
import time
import urllib.parse
import uuid
from collections import Counter
from pathlib import Path
from typing import Any

from . import cloud_sync, lecture_alerts, vault


def sync_root() -> Path:
    root = vault.vault_root() / "_pku_sync"
    root.mkdir(parents=True, exist_ok=True)
    return root


def _safe_id(raw: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", (raw or "").strip())
    return s or hashlib.sha1((raw or "x").encode("utf-8")).hexdigest()[:12]


def clean_course_name(raw_name: str) -> str:
    """将教学网课程全名归一化为简洁目录名（去掉课程序号前缀、学期后缀、多余空格与非法路径字符）。"""
    s = (raw_name or "").strip()
    # 去掉北大教学网课程序号前缀（如 26271-00001-00132301-200****100-00-1: 或 26271-s-00607-...-11: ）
    s = re.sub(r"^\s*[A-Za-z0-9*._]+(?:-[A-Za-z0-9*._]+)+\s*[:：]\s*", "", s)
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

_SUBCOURSE_MARKERS = ("习题", "上机", "实习", "实验课")


def clean_teacher_name(raw_teacher: str) -> str:
    """清洗教师姓名用于目录后缀与展示（去掉非法路径字符与多余空白）。"""
    s = str(raw_teacher or "").strip()
    if not s:
        return ""
    s = re.sub(r'[\\/:*?"<>|]+', "", s)
    s = re.sub(r"\s+", " ", s).strip(" .-_")
    return s


def extract_course_teacher(rec: dict[str, Any]) -> str:
    """从课程记录或其视频列表中提取主讲教师名（多位老师时取主讲并加「等」）。"""
    explicit = clean_teacher_name(str(rec.get("teacher") or ""))
    counts: dict[str, int] = {}
    for v in (rec.get("videos") or []):
        if not isinstance(v, dict):
            continue
        t = clean_teacher_name(str(v.get("teacher") or ""))
        if t:
            counts[t] = counts.get(t, 0) + 1
    if counts:
        # 按出现次数降序、姓名升序确定主讲
        ordered = sorted(counts.items(), key=lambda kv: (-kv[1], kv[0]))
        if len(ordered) == 1:
            return ordered[0][0]
        return f"{ordered[0][0]}等"
    return explicit


def format_local_course_name(clean_name: str, teacher: str = "") -> str:
    """生成带任课老师的本地标准课程目录名：<课程名>-<老师>（无老师信息时保持 <课程名>）。"""
    cn = clean_course_name(clean_name)
    t = clean_teacher_name(teacher)
    if not t:
        return cn
    if cn.endswith(f"-{t}"):
        return cn
    return f"{cn}-{t}"


def _norm_course_key(name: str) -> str:
    """用于比较课程名（忽略空格、全半角括号与罗马数字 I/Ⅰ 差异，但保留「习题/上机」等区分词）。"""
    s = (name or "").strip()
    # 统一全半角括号与常见罗马数字
    s = s.replace("（", "(").replace("）", ")").replace("Ⅰ", "I").replace("Ⅱ", "II").replace("Ⅲ", "III")
    s = re.sub(r"[\s()【】\[\]\-–—_]+", "", s)
    return s.lower()


def _has_subcourse_marker(name: str) -> bool:
    return any(m in (name or "") for m in _SUBCOURSE_MARKERS)


def parse_media_filename(name_or_path: str) -> dict[str, str]:
    """解析教学网回放或规范命名的视频文件名。

    典型格式：
      `高等代数（I） - 2026-11-12第1-2节 - 王立中.mp4`
      `数学分析 (I) - 2026-12-07第3-4节 - 王振富.mp4`
      `高等代数（I） - 2026-11-12.mp4`
    """
    stem = Path(str(name_or_path or "").replace("\\", "/")).stem.strip()
    if not stem:
        return {}
    # 按 ` - `（两侧至少有一侧带空格的连字符）切分，避免把 `2026-11-12` 或 `第1-2节` 切碎
    parts = [p.strip() for p in re.split(r"\s+[-–—]\s+", stem) if p.strip()]
    if len(parts) >= 2:
        date_idx = -1
        extracted_date = ""
        for i in range(1, len(parts)):
            d = vault.extract_date_from_name(parts[i])
            if d:
                date_idx = i
                extracted_date = d
                break
        if date_idx >= 1:
            course_raw = " - ".join(parts[:date_idx]).strip()
            lecture_title = parts[date_idx].strip()
            teacher = " - ".join(parts[date_idx + 1:]).strip() if date_idx + 1 < len(parts) else ""
            if course_raw and not re.fullmatch(r"\d{1,4}", course_raw):
                return {
                    "course_raw": course_raw,
                    "date": extracted_date,
                    "lecture_title": lecture_title,
                    "teacher": teacher,
                }
    return {}


def infer_course_from_text(
    name_or_path: str,
    *,
    pku_courses: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any] | None:
    """从视频文件名或路径中自动提取并归一到对应的教学网标准课程名。"""
    raw = str(name_or_path or "").strip()
    if not raw:
        return None
    courses_map = pku_courses if pku_courses is not None else (load_index().get("courses") or {})
    # 整理教学网已同步课程（保留不同老师的平行班，按标准名长度降序优先匹配更具体课名如「习题」）
    pku_list: list[tuple[str, str, str, str]] = []  # (cid, clean_name, teacher, local_course)
    seen_key: set[tuple[str, str]] = set()
    for cid, meta in courses_map.items():
        cn = clean_course_name(str(meta.get("clean_name") or meta.get("raw_name") or ""))
        teacher = clean_teacher_name(str(meta.get("teacher") or ""))
        lc = str(meta.get("local_course") or "").strip() or format_local_course_name(cn, teacher)
        if cn and (cn, teacher) not in seen_key:
            seen_key.add((cn, teacher))
            pku_list.append((cid, cn, teacher, lc))
    pku_list.sort(key=lambda item: (len(item[1]), len(item[2])), reverse=True)

    def _align_to_pku(candidate: str, file_teacher: str = "") -> tuple[str, str, str]:
        cleaned = clean_course_name(candidate)
        ft = clean_teacher_name(file_teacher)
        if not cleaned:
            return "", "", ""
        # 1. 精确同名（若提供老师名，优先匹配老师一致的平行班）
        exact_hits = [item for item in pku_list if item[1] == cleaned]
        if exact_hits:
            if ft:
                for cid, cn, t, lc in exact_hits:
                    if t and (t == ft or t.rstrip("等") == ft):
                        return cid, cn, format_local_course_name(cn, t)
                # 教学网同步记录暂无该老师班，但课程名标准，按 <标准名>-<文件老师> 建目录
                return "", cleaned, format_local_course_name(cleaned, ft)
            if len(exact_hits) == 1:
                cid, cn, t, lc = exact_hits[0]
                return cid, cn, lc
        # 2. 归一化同名（解决全/半角括号、`高等代数 Ⅰ` vs `高等代数（I）`）
        nk = _norm_course_key(cleaned)
        cand_sub = _has_subcourse_marker(cleaned)
        norm_hits = [
            item for item in pku_list
            if _norm_course_key(item[1]) == nk and _has_subcourse_marker(item[1]) == cand_sub
        ]
        if norm_hits:
            if ft:
                for cid, cn, t, lc in norm_hits:
                    if t and (t == ft or t.rstrip("等") == ft):
                        return cid, cn, format_local_course_name(cn, t)
                return "", norm_hits[0][1], format_local_course_name(norm_hits[0][1], ft)
            if len(norm_hits) == 1:
                cid, cn, t, lc = norm_hits[0]
                return cid, cn, lc
        return "", cleaned, format_local_course_name(cleaned, ft)

    # 1. 优先解析结构化回放文件名 `<课程名> - <YYYY-MM-DD...> - <教师>.mp4`
    parsed = parse_media_filename(raw)
    if parsed.get("course_raw"):
        ft = parsed.get("teacher") or ""
        cid, aligned_clean, local_dir_name = _align_to_pku(parsed["course_raw"], ft)
        if local_dir_name:
            return {
                "matched": True,
                "course": local_dir_name,
                "clean_name": aligned_clean,
                "pku_course_id": cid,
                "reason": "filename_pattern_pku" if cid else "filename_pattern",
                "date": parsed.get("date") or "",
                "lecture_title": parsed.get("lecture_title") or "",
                "teacher": ft,
            }

    # 2. 从文件名及直接上级目录名匹配教学网已同步课程
    p = Path(raw.replace("\\", "/"))
    haystacks = [p.stem]
    if p.parent and p.parent.name and p.parent.name not in (".", "/", "data"):
        haystacks.append(p.parent.name)
    combined = " ".join(h for h in haystacks if h)
    combined_norm = _norm_course_key(combined)
    has_sub = _has_subcourse_marker(combined)

    # 2a. 精确包含教学网标准名（按长度降序；若同时含老师名优先命中对应班）
    exact_cands = [item for item in pku_list if item[3] in combined or item[1] in combined]
    if exact_cands:
        for cid, cn, t, lc in exact_cands:
            if t and t.rstrip("等") in combined:
                return {
                    "matched": True,
                    "course": lc,
                    "clean_name": cn,
                    "pku_course_id": cid,
                    "reason": "exact_contains",
                    "date": vault.extract_date_from_name(p.stem) or "",
                    "teacher": t,
                }
        cid, cn, t, lc = exact_cands[0]
        return {
            "matched": True,
            "course": lc,
            "clean_name": cn,
            "pku_course_id": cid,
            "reason": "exact_contains",
            "date": vault.extract_date_from_name(p.stem) or "",
            "teacher": t,
        }

    # 2b. 归一化包含匹配（区分主课与习题/上机课，仅唯一命中时返回）
    norm_hits: list[tuple[str, str, str, str]] = []
    for item in pku_list:
        cid, cn, t, lc = item
        if _has_subcourse_marker(cn) != has_sub:
            continue
        nk = _norm_course_key(cn)
        if nk and len(nk) >= 2 and nk in combined_norm:
            norm_hits.append(item)
    if len(norm_hits) == 1:
        cid, cn, t, lc = norm_hits[0]
        return {
            "matched": True,
            "course": lc,
            "clean_name": cn,
            "pku_course_id": cid,
            "reason": "normalized_contains",
            "date": vault.extract_date_from_name(p.stem) or "",
            "teacher": t,
        }

    # 2c. 常见简称兜底（仅映射到唯一对应的教学网主课）
    for short, full_prefix in _COURSE_ALIASES.items():
        if short in combined:
            alias_hits = [
                item for item in pku_list
                if full_prefix in item[1] and _has_subcourse_marker(item[1]) == has_sub
            ]
            if len(alias_hits) == 1:
                cid, cn, t, lc = alias_hits[0]
                return {
                    "matched": True,
                    "course": lc,
                    "clean_name": cn,
                    "pku_course_id": cid,
                    "reason": "alias",
                    "date": vault.extract_date_from_name(p.stem) or "",
                    "teacher": t,
                }

    return None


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
                videos = doc.get("videos") or []
                if any(_legacy_row(v.get("video_id")) for v in videos):
                    doc["videos"] = _recording_ids(pku_course_id, videos, legacy=True)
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
    teacher = extract_course_teacher(rec)
    if teacher:
        rec["teacher"] = teacher
    if rec.get("clean_name"):
        rec["local_course"] = format_local_course_name(rec["clean_name"], rec.get("teacher") or "")

    _course_path(cid).write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")

    idx = load_index()
    idx["courses"][cid] = {
        "pku_course_id": cid,
        "raw_name": rec.get("raw_name") or "",
        "clean_name": rec.get("clean_name") or "",
        "teacher": rec.get("teacher") or "",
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
        if c.get("teacher"):
            rec["teacher"] = clean_teacher_name(str(c["teacher"]))
        if rec.get("clean_name"):
            rec["local_course"] = format_local_course_name(rec["clean_name"], extract_course_teacher(rec))
        if c.get("term"):
            rec["term"] = str(c["term"]).strip()
        if c.get("url"):
            rec["url"] = str(c["url"]).strip()
        save_course_record(rec)
        count += 1
    idx = load_index()
    return {"ok": True, "synced": count, "total_courses": len(idx["courses"])}


def _legacy_row(value: str | None) -> bool:
    return bool(re.match(r"^row_\d+_", str(value or "")))


def _source_id(v: dict) -> str:
    value = str(v.get("video_id") or v.get("id") or "").strip()
    if value and not _legacy_row(value):
        return value
    try:
        query = urllib.parse.urlsplit(v.get("play_url") or "").query
    except ValueError:
        return ""
    # 只读明确的参数名，不能把 course_id 的后缀或临时 token 当成视频 ID。
    params = {k.lower(): val.strip() for k, val in urllib.parse.parse_qsl(query)}
    for key in ("coursevideoid", "course_video_id", "videoid", "video_id", "sub_id", "subid", "id"):
        candidate = params.get(key)
        if candidate and candidate not in (params.get("course_id"), params.get("courseid")):
            return candidate
    return ""


def _digest(*fields) -> str:
    serialized = json.dumps(fields, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(serialized.encode("utf-8")).hexdigest()


def recording_identity(url):
    """只把教学网链接中的课次信息用于交叉比对，不将其视为授权。"""
    import base64
    import urllib.parse
    try:
        parsed = urllib.parse.urlsplit(str(url))
        token = urllib.parse.parse_qs(parsed.query)["token"][0].split(".")[1]
        data = json.loads(base64.urlsafe_b64decode(token + "==="))
        return tuple(str(data.get(k) or "") for k in ("hqyCourseId", "hqySubId", "recordTime"))
    except (ValueError, IndexError, KeyError, TypeError, AttributeError):
        return "", "", ""


def verify_player(row, source):
    course, sub, when = recording_identity(row.get("play_url"))
    expected = str(row.get("date") or row.get("title") or "")[:10]
    if sub and (str(source.get("sub_id") or "") != sub or
                course and str(source.get("course_id") or "") != course):
        raise ValueError("播放器返回了其他实录，已阻止下载，请重新打开本讲")
    title = str(source.get("sub_title") or "")
    if re.fullmatch(r"\d{4}-\d\d-\d\d", expected):
        if any(x and x != expected for x in (when[:10], vault.extract_date_from_name(title))):
            raise ValueError("播放器日期与所选课次不一致")
    a, b = _period(title), _period(str(row.get("title") or ""))
    if a and b and a != b:
        raise ValueError("播放器节次与所选课次不一致")


def _slot_id(cid: str, v: dict) -> str:
    date = _lecture_date(v)
    period = _period(str(v.get("title") or "")) or _period(str(v.get("date") or ""))
    if not date or not period:
        return ""
    teacher = re.sub(r"\s+", "", clean_teacher_name(v.get("teacher") or ""))
    return "slot_" + _digest(cid, date, period, teacher)


def _recording_ids(cid: str, rows: list, *, legacy: bool = False) -> list[dict]:
    rows = [v for v in rows if isinstance(v, dict)]
    slots = Counter(_slot_id(cid, v) for v in rows)
    def label(v):
        return _digest(cid, v.get("title"), v.get("date"), v.get("teacher"))
    labels = Counter(label(v) for v in rows)
    result, seen = [], set()
    for position, v in enumerate(rows, 1):
        old = v.get("video_id")
        slot = _slot_id(cid, v)
        vid = _source_id(v)
        if not vid and slot and slots[slot] == 1:
            vid = slot
        if not vid:
            # 不把无法区分的两段实录合并，也不跨刷新复用冲突的绑定。
            suffix = label(v)
            if labels[suffix] > 1:
                suffix = _digest(cid, old) if legacy else uuid.uuid4().hex
            vid = "confirm_" + suffix
        if vid in seen:
            continue
        seen.add(vid)
        row = {**v, "video_id": vid, "source_position": position}
        if legacy and _legacy_row(old):
            row["previous_ids"] = [old]
        result.append(row)
    return result


def canonical_video_id(videos: list, vid: str) -> str:
    for v in videos:
        if vid and vid in (v.get("previous_ids") or []):
            return _video_key(v)
    return vid


def _video_key(v: dict[str, Any]) -> str:
    vid = str(v.get("video_id") or v.get("id") or "").strip()
    if vid:
        return vid
    return _source_id(v) or "confirm_" + _digest(v.get("title"), v.get("date"), v.get("teacher"))


def merge_course_payload(pku_course_id: str, payload: dict[str, Any]) -> dict[str, Any]:
    """增量合并单门课的实录列表、公告、作业、课件与导航链接。"""
    rec = load_course_record(pku_course_id)
    if payload.get("raw_name"):
        rec["raw_name"] = str(payload["raw_name"]).strip()
        rec["clean_name"] = clean_course_name(rec["raw_name"])
    if payload.get("teacher"):
        rec["teacher"] = clean_teacher_name(str(payload["teacher"]))
    if payload.get("url"):
        rec["url"] = str(payload["url"]).strip()
    if isinstance(payload.get("nav_links"), list):
        rec["nav_links"] = payload["nav_links"][:40]

    # 合并课堂实录列表（保留既有本地绑定字段，即使教学网新增实录导致 row_N 索引偏移也不脱钩）
    if isinstance(payload.get("videos"), list):
        old_list = rec.get("videos") or []
        old_by_key = {_video_key(v): v for v in old_list}
        merged_videos: list[dict[str, Any]] = []
        incoming = _recording_ids(pku_course_id, payload["videos"])
        slot_counts = Counter(_slot_id(pku_course_id, v) for v in incoming)
        urls = Counter(v.get("play_url") for v in incoming)
        for raw_v in incoming:
            vk = _video_key(raw_v)
            raw_title = str(raw_v.get("title") or "").strip()
            raw_date = str(raw_v.get("date") or "").strip()
            prev = old_by_key.get(vk) or {}
            # 同名同节的实录仅在原链接仍唯一且不变时复用上次确认。
            url = raw_v.get("play_url")
            if not prev and vk.startswith("confirm_") and url and urls[url] == 1:
                same_url = [v for v in old_list if v.get("play_url") == url
                            and _video_key(v).startswith("confirm_")
                            and _slot_id(pku_course_id, v) == _slot_id(pku_course_id, raw_v)]
                if len(same_url) == 1:
                    prev = same_url[0]
                    vk = _video_key(prev)
            slot = _slot_id(pku_course_id, raw_v)
            # 首次拿到真实 ID 时，仅继承同节唯一的合成 ID，绝不串到另一真实 ID。
            if not prev and slot and slot_counts[slot] == 1 and not vk.startswith("confirm_"):
                same = [v for v in old_list if _slot_id(pku_course_id, v) == slot]
                if len(same) == 1 and not _video_key(same[0]).startswith("confirm_"):
                    if _video_key(same[0]) == slot:
                        prev = same[0]
                    elif vk == slot:
                        prev = same[0]
                        vk = _video_key(prev)
            aliases = list(prev.get("previous_ids") or [])
            if prev and _video_key(prev) != vk:
                aliases.append(_video_key(prev))
            merged_videos.append({
                "video_id": vk,
                "previous_ids": aliases,
                "source_position": raw_v["source_position"],
                "title": raw_title or str(prev.get("title") or "").strip(),
                "date": raw_date or str(prev.get("date") or "").strip(),
                "teacher": str(raw_v.get("teacher") or prev.get("teacher") or "").strip(),
                "play_url": str(raw_v.get("play_url") or prev.get("play_url") or "").strip(),
                "vault_lecture_id": prev.get("vault_lecture_id") or "",
                "job_id": prev.get("job_id") or "",
            })
        if merged_videos:
            # 教学网也可能只返回尾页，并且不带可识别的分页标记。
            if payload.get("videos_partial") is True or len(merged_videos) < len(old_list):
                seen = {_video_key(v) for v in merged_videos}
                replaced = {vid for v in merged_videos for vid in v["previous_ids"]}
                merged_videos.extend(v for v in old_list if _video_key(v) not in seen | replaced)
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


def _period(text: str) -> tuple[int, int] | None:
    m = re.search(r"第\s*(\d+)\s*(?:[-~至—–－]\s*(\d+))?\s*节", text)
    return (int(m[1]), int(m[2] or m[1])) if m else None


def _lecture_date(item: dict) -> str:
    for key in ("lecture_date", "date", "lecture_key", "title"):
        date = vault.extract_date_from_name(str(item.get(key) or ""))
        if date:
            return date
    return ""


def _candidates(source: dict, videos: list) -> list:
    """只有日期或完整标题吻合才考虑绑定。已知的节次、教师冲突不能降级匹配。"""
    title = str(source.get("title") or "").strip()
    date = _lecture_date(source)
    period = _period(title) or _period(str(source.get("date") or ""))
    teacher = clean_teacher_name(source.get("teacher") or "")
    hits = []
    for v in videos:
        vt = str(v.get("title") or "").strip()
        vd = _lecture_date(v)
        vp = _period(vt) or _period(str(v.get("date") or ""))
        teacher_v = clean_teacher_name(v.get("teacher") or "")
        if teacher and teacher_v and teacher != teacher_v:
            continue
        if period and vp and period != vp:
            continue
        if date and vd:
            if date != vd:
                continue
        elif not title or title != vt:
            continue
        hits.append((bool(period and vp), bool(title and title == vt), v))
    best = max((h[:2] for h in hits), default=None)
    return [v for a, b, v in hits if (a, b) == best]


def _read_meta(folder: Path) -> dict:
    path = folder / "pku_meta.json"
    if not path.is_file():
        return {}
    meta = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(meta, dict):
        raise ValueError("讲次元数据格式错误")
    return meta


def media_fingerprint(path):
    """Bounded reads at three offsets, including the length, for local cache identity."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        size = stream.seek(0, 2)
        digest.update(str(size).encode())
        for position in (0, size // 2, max(0, size - 65536)):
            stream.seek(position)
            digest.update(stream.read(65536))
    return digest.hexdigest()


def reusable_media(path, row, meta):
    if not path or not path.is_file():
        return False
    try:
        recorded = meta.get("player_identity")
        if recorded:
            verify_player(row, recorded)
            return media_fingerprint(path) == meta.get("media_fingerprint")
        old = recording_identity(meta.get("play_url"))
        current = recording_identity(row.get("play_url"))
        if old[1] and current[1] and old[:2] != current[:2]:
            return False
        # Legacy files have no player attestation. Never silently reuse a cross-slot copy.
        if path.stat().st_size >= 1024:
            for other in path.parent.parent.glob("*/*.mp4"):
                if (other.parent != path.parent and other.stat().st_size == path.stat().st_size
                        and media_fingerprint(other) == media_fingerprint(path)):
                    return False
        return True
    except (OSError, ValueError, TypeError, AttributeError):
        return False


def _scan_local_pku_bindings(cid: str, videos: list, lectures: list) -> dict:
    exact, inferred = {}, {}
    video_keys = {_video_key(v) for v in videos}
    links = {}
    for video in videos:
        if lid := video.get("vault_lecture_id"):
            links.setdefault(lid, []).append(_video_key(video))
    for lec in lectures:
        folder = vault.resolve_lecture_dir(lec["id"])
        if folder is None:
            continue
        try:
            meta = _read_meta(folder)
        except (OSError, ValueError):
            continue
        if meta.get("pku_course_id") and meta["pku_course_id"] != cid:
            continue
        if meta.get("video_id"):
            vid = canonical_video_id(videos, meta["video_id"])
            if vid in video_keys:
                # 展示可单向匹配，复用视频必须与 enqueue_bound_video 的双向校验一致。
                if meta.get("pku_course_id") == cid and links.get(lec["id"]) == [vid]:
                    lec["bound_video_id"] = vid
                exact.setdefault(vid, []).append(lec)
                continue
        # 旧 row ID 可能随实录列表变动失效，优先使用课程记录里现存的本地讲次绑定。
        linked = links.get(lec["id"], [])
        if len(linked) == 1:
            exact.setdefault(linked[0], []).append(lec)
            continue
        if linked or (meta.get("video_id") and not _legacy_row(meta["video_id"])):
            continue
        meta.setdefault("title", lec.get("title"))
        if not _lecture_date(meta) and not meta.get("source_filename"):
            meta["date"] = folder.name
        choices = _candidates(meta, videos)
        if len(choices) == 1 and not _video_key(choices[0]).startswith("confirm_"):
            inferred.setdefault(_video_key(choices[0]), []).append(lec)
    return {**{k: group[0] for k, group in inferred.items() if len(group) == 1 and k not in exact},
            **{k: group[0] for k, group in exact.items() if len(group) == 1}}


def remember_source(folder: Path, original: str) -> None:
    path = folder / "pku_meta.json"
    if path.exists():
        return
    parsed = parse_media_filename(original)
    cloud_sync._atomic_write_json(path, {
        "source_filename": original, "title": parsed.get("lecture_title") or Path(original).stem,
        "teacher": parsed.get("teacher") or "", "date": parsed.get("date") or "",
    })


def import_matches(course: str, filename: str, folder: Path | None = None) -> list[dict]:
    """从同步索引查找本地文件对应的实录，保留所有同名班级供确认。"""
    meta = _read_meta(folder) if folder else {}
    if meta.get("video_id") and meta.get("pku_course_id"):
        videos = load_course_record(meta["pku_course_id"]).get("videos") or []
        vid = canonical_video_id(videos, meta["video_id"])
        if any(_video_key(v) == vid for v in videos):
            return [{**meta, "video_id": vid, "needs_confirmation": False}]
    parsed = parse_media_filename(meta.get("source_filename") or filename)
    source = {"title": parsed.get("lecture_title") or meta.get("title") or Path(meta.get("source_filename") or filename).stem,
              "date": parsed.get("date") or meta.get("date"),
              "teacher": parsed.get("teacher") or meta.get("teacher")}
    if not _lecture_date(source) and folder and not meta.get("source_filename"):
        source["date"] = folder.name
    if not course or not (_lecture_date(source) or source["title"]):
        return []
    results = []
    for cid, entry in (load_index().get("courses") or {}).items():
        if course not in (entry.get("local_course"), entry.get("clean_name")):
            continue
        teacher = clean_teacher_name(entry.get("teacher") or "")
        if teacher and source["teacher"] and teacher != clean_teacher_name(source["teacher"]):
            continue
        rec = load_course_record(cid)
        videos = rec.get("videos") or []
        candidates = _candidates(source, videos)
        if not candidates and not _lecture_date(source):
            # 只知道课程时交给用户选择，绝不把文件上传日期当作上课日期。
            candidates = videos
        for v in candidates:
            results.append({"pku_course_id": cid, "video_id": _video_key(v),
                            "source_position": v.get("source_position"),
                            "needs_confirmation": bool(meta.get("video_id")) or
                            _video_key(v).startswith("confirm_") or not _lecture_date(source),
                            "title": v.get("title") or source["title"],
                            "date": v.get("date") or source["date"],
                            "teacher": v.get("teacher") or teacher, "term": rec.get("term") or ""})
    return results


def persist_import(folder: Path, match: dict) -> None:
    meta = _read_meta(folder)
    if meta.get("video_id") == match["video_id"] and meta.get("pku_course_id") == match["pku_course_id"]:
        return
    meta.update(match)
    meta["lecture_date"] = _lecture_date(match)
    cloud_sync._atomic_write_json(folder / "pku_meta.json", meta)
    bind_video_to_lecture(match["pku_course_id"], match["video_id"], f"{folder.parent.name}__{folder.name}")


def verified_legacy_bindings(lectures: list, catalog: dict) -> list[tuple[Path, dict]]:
    """只恢复与同课历史归档逐字节相同、且教学网唯一匹配的讲义。只读。"""
    result = []
    for lec in lectures:
        if not lec.get("has_pdf") or lec.get("cloud_copy"):
            continue
        folder = vault.resolve_lecture_dir(lec["id"])
        if not folder or (folder / "pku_meta.json").exists():
            continue
        if not (folder / (folder.name + ".mp4")).is_file():
            continue
        matches = import_matches(folder.parent.name, folder.name + ".mp4", folder)
        if len(matches) != 1 or matches[0].get("needs_confirmation"):
            continue
        match = matches[0]
        cid, vid = match["pku_course_id"], match["video_id"]
        record = load_course_record(cid)
        if record.get("local_course") != folder.parent.name or _lecture_date(match) != folder.name:
            continue
        videos = [v for v in record.get("videos", []) if _video_key(v) == vid]
        if len(videos) != 1 or videos[0].get("vault_lecture_id") not in ("", None, lec["id"]):
            continue
        pdf = vault._find_pdf(folder) or vault.find_built_pdf(folder)
        if not pdf:
            continue
        digest = cloud_sync._sha256_file(pdf)
        rows = (catalog.get("courses", {}).get(cid) or {}).get("lectures") or {}
        same = [r for r in rows.values() if r.get("sha256") == digest and r.get("file")]
        if len(same) != 1 or _lecture_date(same[0]) != folder.name:
            continue
        if same[0].get("video_id") not in (None, "", vid):
            continue
        result.append((folder, dict(match, binding_source="legacy_pdf_sha256", binding_sha256=digest)))
    counts = Counter((m["pku_course_id"], m["video_id"]) for _, m in result)
    return [(p, m) for p, m in result if counts[m["pku_course_id"], m["video_id"]] == 1]


def publishable_lectures(cid: str, rec: dict, lectures: list) -> dict[str, str]:
    """仅接受同课程的已绑定实录。日期、标题推测结果不作为发布凭据。"""
    if not cid or rec.get("pku_course_id") != cid:
        return {}
    videos = {str(v["video_id"]): v for v in rec.get("videos") or []
              if isinstance(v, dict) and v.get("video_id")}
    confirmed_links = {}
    for vid, video in videos.items():
        if lid := video.get("vault_lecture_id"):
            confirmed_links.setdefault(lid, []).append(vid)
    matches = {}
    for lec in lectures:
        if not lec.get("has_pdf") or lec.get("cloud_copy"):
            continue
        lid = lec["id"]
        folder = vault.resolve_lecture_dir(lid)
        if not folder:
            continue
        try:
            meta = _read_meta(folder)
        except (OSError, ValueError):
            continue
        vid = canonical_video_id(rec.get("videos") or [], str(meta.get("video_id") or "").strip())
        if meta.get("pku_course_id") != cid:
            continue
        if vid not in videos:
            linked_vids = confirmed_links.get(lid, [])
            if len(linked_vids) != 1:
                continue
            vid = linked_vids[0]
        linked = videos[vid].get("vault_lecture_id")
        if linked and linked != lid:
            continue
        matches.setdefault(vid, []).append(lid)
    return {ids[0]: vid for vid, ids in matches.items() if len(ids) == 1}


def _video_sort_key(v: dict[str, Any], orig_idx: int) -> tuple[int, str, int]:
    """按时间倒序排序键（新课在前）：配合 reverse=True，有日期的按 YYYY-MM-DD HH:MM:SS 降序排在前。"""
    raw_date = str(v.get("date") or "").strip()
    if re.match(r"^\d{4}-\d{2}-\d{2}", raw_date):
        return (1, raw_date, -orig_idx)
    extracted = vault.extract_date_from_name(str(v.get("title") or raw_date))
    if extracted:
        return (1, extracted, -orig_idx)
    return (0, str(v.get("title") or ""), -orig_idx)


def _match_cloud_lecture(video: dict, lectures: list, videos: dict) -> dict | None:
    """实录卡片和生成入口共用同一套单讲匹配规则。"""
    vid = str(video.get("video_id") or "").strip()
    candidates = [lec for lec in lectures if isinstance(lec, dict) and lec.get("pdf_url")]
    if vid:
        for lec in candidates:
            if canonical_video_id(videos.values(), str(lec.get("video_id") or "").strip()) == vid:
                return lec
    # 同日可能有多节课。已明确属于另一段实录的 PDF 不参与日期、标题兜底。
    candidates = [lec for lec in candidates if canonical_video_id(
        videos.values(), str(lec.get("video_id") or "").strip()) not in videos
        and (not str(lec.get("video_id") or "").strip() or not vid
             or (_lecture_date(video) and _lecture_date(lec)))]
    matches = _candidates(video, candidates)
    if len(matches) != 1:
        return None
    if vid in videos:
        reverse = _candidates(matches[0], list(videos.values()))
        if len(reverse) != 1 or _video_key(reverse[0]) != vid:
            return None
    return matches[0]


def has_cloud_lecture(cfg: dict, cid: str, vid: str, meta: dict) -> bool:
    """提交前刷新目录，离线时 fetch_catalog 会返回本机缓存。"""
    if not cloud_sync.cloud_settings(cfg)["enabled"]:
        return False
    rec = load_course_record(cid)
    videos = {_video_key(v): v for v in rec.get("videos") or []}
    vid = canonical_video_id(videos.values(), vid)
    video = videos.get(vid, {})
    catalog = cloud_sync.fetch_catalog(cfg, force=True)
    course = cloud_sync.match_course(
        cid, rec.get("clean_name") or clean_course_name(rec.get("raw_name") or cid),
        catalog.get("courses") or {}, term=str(rec.get("term") or ""),
        teacher=extract_course_teacher(rec) or str(meta.get("teacher") or ""),
    )
    hit = course.get("available") and _match_cloud_lecture({
        "video_id": vid,
        "date": video.get("date") or meta.get("date"),
        "title": video.get("title") or meta.get("title"),
        "teacher": video.get("teacher") or meta.get("teacher"),
    }, course.get("lectures") or [], videos)
    return bool(hit and not hit.get("needs_replacement"))


def build_course_view(
    pku_course_id: str,
    *,
    cached_catalog: bool = False,
    jobs_by_id: dict[str, dict[str, Any]] | None = None,
    downloads_by_key: dict[str, dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """构建课堂实录右侧面板完整数据：融合教学网实录 + 本地讲义 + 实时任务/下载进度 + 公告作业课件。"""
    rec = load_course_record(pku_course_id)
    teacher = extract_course_teacher(rec)
    base_clean = rec.get("clean_name") or clean_course_name(rec.get("raw_name") or pku_course_id)
    local_course = format_local_course_name(base_clean, teacher)
    from .cloud_study import download_status
    progress = download_status(pku_course_id)
    local_lecs = vault.list_lectures(course_name=local_course)
    by_vid = _scan_local_pku_bindings(pku_course_id, rec.get("videos") or [], local_lecs)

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

    for index, v in indexed_videos:
        vk = _video_key(v)
        v_title = str(v.get("title") or "").strip()
        lec = by_vid.get(vk)
        if lec is not None:
            matched_local_ids.add(lec["id"])
            if lec.get("has_video"):
                folder = vault.resolve_lecture_dir(lec["id"])
                if folder and not reusable_media(vault._find_video(folder), v, _read_meta(folder)):
                    lec = dict(lec, has_video=False, video_conflict=True)

        dl_state = dl_map.get(f"{pku_course_id}:{vk}")
        jid = (dl_state or {}).get("job_id") or v.get("job_id") or ""
        job = jobs_map.get(jid) if jid else None

        video_cards.append({
            "video_id": vk,
            "source_position": v.get("source_position", index + 1),
            "title": v_title or (lec["title"] if lec else "未命名实录"),
            "date": v.get("date") or "",
            "teacher": v.get("teacher") or "",
            "play_url": v.get("play_url") or "",
            "local_lecture": lec,
            "reuse_video": bool(lec and lec.get("has_video") and lec.get("bound_video_id") == vk),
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

    cloud_note: dict[str, Any] = {"available": False, "match_status": "none"}
    cloud_cfg: dict[str, Any] = {"enabled": False, "admin_token": ""}
    try:
        cloud_cfg = cloud_sync.cloud_settings()
        if cloud_cfg["enabled"]:
            cat = cloud_sync.fetch_catalog(cache_only=cached_catalog)
            cloud_note = cloud_sync.match_course(
                pku_course_id,
                rec.get("clean_name") or base_clean,
                cat.get("courses") or {},
                term=str(rec.get("term") or ""),
                teacher=teacher,
            )
            if cloud_note.get("available"):
                cloud_sync.prefetch_course(None, cat, cloud_note["remote_course_id"])
    except Exception:
        cloud_note["offline"] = True
    else:
        if cloud_cfg["enabled"] and cat.get("online") is False:
            cloud_note["offline"] = True

    cloud_note["download"] = progress
    # 将云端单讲 PDF 精确挂载到对应的教学网视频卡片上（优先 video_id -> 日期 -> lecture_key -> 标题）
    cloud_lecs_list = list(cloud_note.get("lectures") or []) if cloud_note.get("available") else []
    if cloud_lecs_list:
        videos_by_id = {_video_key(v): v for v in raw_videos}
        for vc in video_cards:
            hit = _match_cloud_lecture(vc, cloud_lecs_list, videos_by_id)
            if hit is not None and not hit.get("needs_replacement"):
                vc["cloud_lecture"] = hit

    return {
        "pku_course_id": pku_course_id,
        "raw_name": rec.get("raw_name") or local_course,
        "clean_name": rec.get("clean_name") or base_clean,
        "teacher": teacher,
        "term": rec.get("term") or "",
        "local_course": local_course,
        "local_course_id": local_lecs[0]["course_id"] if local_lecs else local_course,
        "updated_at": rec.get("updated_at") or 0,
        "videos": video_cards,
        "extra_local_lectures": extra_local,
        "alerts": course_alerts,
        "announcements": rec.get("announcements") or [],
        "assignments": rec.get("assignments") or [],
        "materials": rec.get("materials") or [],
        "cloud_note": cloud_note,
        "cloud_hub": {
            "enabled": cloud_cfg["enabled"],
            "can_publish": bool(cloud_cfg["enabled"] and cloud_cfg["admin_token"]),
            "managed": bool(cloud_cfg.get("managed")),
            "publishable_count": len(publishable_lectures(pku_course_id, rec, local_lecs)),
        },
        "stats": {
            "video_count": len(video_cards),
            "generated_count": sum(1 for c in video_cards if c["local_lecture"] and c["local_lecture"].get("has_pdf")),
            "announcement_count": len(rec.get("announcements") or []),
            "assignment_count": len(rec.get("assignments") or []),
            "material_count": len(rec.get("materials") or []),
        },
    }


# ======================== 教学网首页课程分类与回放状态持久化 ========================

DEFAULT_HOME_CATEGORIES: tuple[str, ...] = (
    "专业课",
    "思政课",
    "通识课",
    "体育课",
    "外语课",
    "其他",
)

_CLASSIFY_SYSTEM = (
    "你是北京大学教务与课程分类助手。下面给出一组北大教学网课程名称（每条含 id 和课程名），"
    "请你把每门课归入允许的分类之一。\n"
    "分类参考标准：\n"
    "- 思政课：习近平新时代中国特色社会主义思想概论、马克思主义基本原理、毛泽东思想和中国特色社会主义理论体系概论、"
    "中国近现代史纲要、思想道德与法治、形势与政策、党史、社会主义发展史、四史、军事理论等；\n"
    "- 体育课：体育、太极、游泳、网球、羽毛球、篮球、足球、乒乓球、击剑、健美操、体能、武术、户外、瑜伽、体测等；\n"
    "- 外语课：大学英语、英语听说/读写/学术英语、日语、法语、德语、俄语、西班牙语、韩语、阿拉伯语等外语语言类课程；\n"
    "- 专业课：数学、物理、化学、生物、计算机、信科、电子、微电子、经济、金融、法学、中文、历史、哲学、医学、"
    "工学、社会学、新闻、信管等院系核心与专业选修/实验/研讨课程（含高等代数、数学分析、高等数学、程序设计、数据结构、"
    "信息科学中的物理学、大学物理、线性代数、概率统计、计算概论等）；\n"
    "- 通识课：全校公选课、核心通识课、艺术鉴赏、音乐、电影、心理健康、创新创业、写作与沟通、导论类跨学科通识课等；\n"
    "- 其他：不属于以上类别的课程、科研训练、讲座、新生研讨或教务通知页。\n"
    "请严格只输出一个 JSON 对象，键为课程 id，值为允许分类列表中的确切字符串，不要 Markdown 代码块或任何多余文字。"
)

_HOME_LOCK = threading.RLock()
# 只强制匹配公共必修课，避免把马克思研究、近现代史专题等专业课一并改掉。
_PUBLIC_POLITICS = re.compile(
    r"习近平新时代中国特色社会主义思想|马克思主义基本原理|毛泽东思想和中国特色社会主义"
    r"|中国近现代史纲要|思想道德(?:与法治|修养)|形势[与和]政策|军事理论|军训视频课程"
    r"|国家安全(?:学概论|教育|概论)|大学生思想文化素养|大学生思想政治|思想政治理论课"
    r"|^(?:习概|马原|毛概|思修|史纲|形策|军训|四史)(?:$|[（(ⅠⅡ一二上下实践课])"
)


def _public_politics(name):
    return bool(_PUBLIC_POLITICS.search(re.sub(r"\s+", "", clean_course_name(name))))


_RULE_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("思政课", re.compile(
        r"习近平|马克思|毛泽东|毛概|马原|近现代史|思修|思想道德|法治|形势与政策|社会主义|中国特色社会主义|党史|军事理论|国防教育",
        re.I,
    )),
    ("体育课", re.compile(
        r"体育|游泳|网球|羽毛球|乒乓球|篮球|足球|排球|太极|武术|击剑|健美|瑜伽|体能|跑步|定向越野|滑冰|滑雪|棒垒球|射箭|体测|健身",
        re.I,
    )),
    ("外语课", re.compile(
        r"英语|日语|法语|德语|俄语|西班牙语|韩语|朝鲜语|阿拉伯语|意大利语|葡萄牙语|外语|二外|English|Japanese|French|German",
        re.I,
    )),
    ("通识课", re.compile(
        r"通识|艺术|音乐|电影|戏剧|美术|书法|摄影|心理健康|美学|鉴赏|写作与沟通|创新创业|职业规划|礼仪|导赏",
        re.I,
    )),
)


def _home_layout_path() -> Path:
    return sync_root() / "home_layout.json"


def _normalize_layout(doc: dict[str, Any] | None) -> dict[str, Any]:
    raw = doc if isinstance(doc, dict) else {}
    cats_raw = raw.get("categories") if isinstance(raw.get("categories"), list) else []
    cats: list[str] = []
    # 先放入除「其他」外的默认分类，再保留用户自定义分类，最后放「其他」
    for c in [x for x in DEFAULT_HOME_CATEGORIES if x != "其他"] + [str(x).strip() for x in cats_raw]:
        if c and c != "其他" and c not in cats:
            cats.append(c)
    if "其他" in DEFAULT_HOME_CATEGORIES and "其他" not in cats:
        cats.append("其他")
    cat_set = set(cats)
    cc_raw = raw.get("course_category") if isinstance(raw.get("course_category"), dict) else {}
    course_category = {
        str(k): str(v) for k, v in cc_raw.items()
        if str(k).strip() and str(v).strip() in cat_set
    }
    mo_raw = raw.get("manual_overrides") if isinstance(raw.get("manual_overrides"), list) else []
    manual_overrides = sorted({str(x).strip() for x in mo_raw if str(x).strip() in course_category})
    rp_raw = raw.get("replay_status") if isinstance(raw.get("replay_status"), dict) else {}
    replay_status: dict[str, dict[str, Any]] = {}
    for k, v in rp_raw.items():
        if not str(k).strip() or not isinstance(v, dict):
            continue
        replay_status[str(k)] = {
            "verified": bool(v.get("verified")),
            "confirmed_empty": bool(v.get("confirmed_empty")),
            "has_replay": bool(v.get("has_replay")),
            "video_count": int(v.get("video_count") or 0),
            "checked_at": float(v.get("checked_at") or 0.0),
        }
    return {
        "categories": cats,
        "default_categories": list(DEFAULT_HOME_CATEGORIES),
        "course_category": course_category,
        "manual_overrides": manual_overrides,
        "replay_status": replay_status,
        "updated_at": float(raw.get("updated_at") or 0.0),
    }


def load_home_layout() -> dict[str, Any]:
    p = _home_layout_path()
    if p.is_file():
        try:
            doc = json.loads(p.read_text(encoding="utf-8", errors="replace"))
            return _normalize_layout(doc)
        except Exception:
            pass
    return _normalize_layout(None)


def save_home_layout(layout: dict[str, Any]) -> dict[str, Any]:
    norm = _normalize_layout(layout)
    norm["updated_at"] = round(time.time(), 1)
    _home_layout_path().write_text(
        json.dumps(norm, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return norm


def get_home_layout_view(*, include_cloud: bool = True) -> dict[str, Any]:
    """返回首页布局配置，并自动融合 index.json 中已同步的课堂实录视频计数。"""
    layout = load_home_layout()
    idx = load_index()
    replays = dict(layout["replay_status"])
    for cid, meta in (idx.get("courses") or {}).items():
        vc = int((meta or {}).get("video_count") or 0)
        if vc > 0:
            prev = replays.get(cid) or {}
            if prev.get("verified"):
                continue
            replays[cid] = {
                "has_replay": True,
                "video_count": max(vc, int(prev.get("video_count") or 0)),
                "checked_at": max(float((meta or {}).get("updated_at") or 0.0), float(prev.get("checked_at") or 0.0)),
            }
    layout["replay_status"] = replays
    layout["politics_pattern"] = _PUBLIC_POLITICS.pattern
    if not include_cloud:
        return layout
    cloud_cfg: dict[str, Any] = {"enabled": False, "admin_token": ""}
    cloud_notes: dict[str, dict[str, Any]] = {}
    try:
        cloud_cfg = cloud_sync.cloud_settings()
        if cloud_cfg["enabled"]:
            cat = cloud_sync.fetch_catalog(cache_only=True)
            remote_courses = cat.get("courses") or {}
            for cid, meta in (idx.get("courses") or {}).items():
                meta = meta or {}
                cloud_notes[cid] = cloud_sync.match_course(
                    cid,
                    str(meta.get("clean_name") or meta.get("raw_name") or cid),
                    remote_courses,
                    term=str(meta.get("term") or ""),
                    teacher=str(meta.get("teacher") or ""),
                )
    except Exception:
        pass
    layout["cloud_notes"] = cloud_notes
    layout["cloud_hub"] = {
        "enabled": cloud_cfg["enabled"],
        "can_publish": bool(cloud_cfg["enabled"] and cloud_cfg["admin_token"]),
    }
    return layout


def _rule_classify_course(name: str, allowed: list[str]) -> str:
    clean = clean_course_name(name)
    for cat, pat in _RULE_PATTERNS:
        if cat in allowed and pat.search(clean):
            return cat
    if "专业课" in allowed:
        return "专业课"
    return allowed[-1] if allowed else "其他"


def _parse_json_object(raw: str) -> dict[str, str]:
    s = (raw or "").strip()
    m = re.search(r"\{.*\}", s, re.S)
    if not m:
        return {}
    try:
        parsed = json.loads(m.group(0))
        if isinstance(parsed, dict):
            return {str(k).strip(): str(v).strip() for k, v in parsed.items()}
    except Exception:
        pass
    return {}


def classify_home_courses(
    courses: list[dict[str, Any]],
    *,
    cfg: dict[str, Any] | None = None,
    force: bool = False,
) -> dict[str, Any]:
    """对教学网首页尚未分类的课程调用大模型自动分类并永久缓存，尊重用户手动移动结果。"""
    from . import config as cfgmod
    from . import summarize

    layout = load_home_layout()
    allowed = layout["categories"]
    allowed_set = set(allowed)
    manual_set = set(layout["manual_overrides"])
    cc = dict(layout["course_category"])

    pending: list[tuple[str, str]] = []
    for item in courses or []:
        if not isinstance(item, dict):
            continue
        cid = str(item.get("pku_course_id") or item.get("course_id") or item.get("id") or "").strip()
        name = str(item.get("name") or item.get("raw_name") or "").strip()
        if not cid or not name:
            continue
        if cid in manual_set:
            continue
        if _public_politics(name):
            if cc.get(cid) != "思政课":
                pending.append((cid, clean_course_name(name)))
            continue
        if not force and cid in cc and cc[cid] in allowed_set:
            continue
        pending.append((cid, clean_course_name(name)))

    used_llm = False
    llm_error = ""
    unresolved = [(cid, name) for cid, name in pending if not _public_politics(name)]
    llm_map: dict[str, str] = {}
    if unresolved:
        try:
            llm_cfg = dict(summarize.resolve_summary_llm(cfg or cfgmod.load()))
            llm_cfg["temperature"] = 0.0
            llm_cfg["_usage_job"] = "教学网首页课程分类"
            llm_cfg["_usage_stage"] = "课程自动分类"
            cats_str = "、".join(allowed)
            lines = [f'- id="{cid}" | 课程名="{cname}"' for cid, cname in unresolved]
            user_msg = (
                f"允许的分类列表（必须严格从中选择）：{cats_str}\n"
                f"待分类课程：\n" + "\n".join(lines)
            )
            reply = summarize._chat(
                llm_cfg,
                [
                    {"role": "system", "content": _CLASSIFY_SYSTEM},
                    {"role": "user", "content": user_msg},
                ],
                None,
            )
            llm_map = _parse_json_object(reply)
            if llm_map:
                used_llm = True
        except Exception as exc:
            llm_error = str(exc)

    if pending:
        # 模型请求期间用户可能拖动了课程，探测也可能写入了新回放状态。
        with _HOME_LOCK:
            layout = load_home_layout()
            cc = layout["course_category"]
            for cid, cname in pending:
                if cid in layout["manual_overrides"]:
                    continue
                picked = "思政课" if _public_politics(cname) else llm_map.get(cid, "")
                if picked not in layout["categories"]:
                    picked = _rule_classify_course(cname, layout["categories"])
                cc[cid] = picked
            save_home_layout(layout)

    view = get_home_layout_view()
    view["classified_count"] = len(pending)
    view["used_llm"] = used_llm
    if llm_error:
        view["llm_fallback_reason"] = llm_error[:160]
    return view


def add_home_category(name: str) -> dict[str, Any]:
    clean = re.sub(r"\s+", " ", str(name or "")).strip()
    if not clean:
        raise ValueError("分类名称不能为空")
    if len(clean) > 24:
        raise ValueError("分类名称过长（最多 24 个字符）")
    with _HOME_LOCK:
        layout = load_home_layout()
        if clean not in layout["categories"]:
            # 插在「其他」之前更符合阅读习惯
            cats = list(layout["categories"])
            if "其他" in cats:
                cats.insert(cats.index("其他"), clean)
            else:
                cats.append(clean)
            layout["categories"] = cats
            save_home_layout(layout)
    return get_home_layout_view()


def delete_home_category(name: str) -> dict[str, Any]:
    clean = str(name or "").strip()
    if not clean:
        raise ValueError("缺少分类名称")
    if clean in DEFAULT_HOME_CATEGORIES:
        raise ValueError(f"默认分类「{clean}」不可删除")
    with _HOME_LOCK:
        layout = load_home_layout()
        if clean not in layout["categories"]:
            return get_home_layout_view()
        layout["categories"] = [c for c in layout["categories"] if c != clean]
        fallback = "其他" if "其他" in layout["categories"] else layout["categories"][0]
        for cid, cat in list(layout["course_category"].items()):
            if cat == clean:
                layout["course_category"][cid] = fallback
        save_home_layout(layout)
    return get_home_layout_view()


def move_home_course(pku_course_id: str, category: str) -> dict[str, Any]:
    cid = str(pku_course_id or "").strip()
    cat = str(category or "").strip()
    if not cid or not cat:
        raise ValueError("缺少课程 ID 或目标分类")
    with _HOME_LOCK:
        layout = load_home_layout()
        if cat not in layout["categories"]:
            raise ValueError(f"目标分类「{cat}」不存在")
        layout["course_category"][cid] = cat
        overrides = set(layout["manual_overrides"])
        overrides.add(cid)
        layout["manual_overrides"] = sorted(overrides)
        save_home_layout(layout)
    return get_home_layout_view()


def update_replay_status(replays: dict[str, Any]) -> dict[str, Any]:
    with _HOME_LOCK:
        layout = load_home_layout()
        now = round(time.time(), 1)
        changed = False
        for cid, info in (replays or {}).items():
            k = str(cid or "").strip()
            if not k or not isinstance(info, dict):
                continue
            vc = int(info.get("video_count") or 0)
            has_r = bool(info.get("has_replay", vc > 0))
            layout["replay_status"][k] = {
                "verified": bool(info.get("verified")),
                "confirmed_empty": not has_r and bool(info.get("confirmed_empty")),
                "has_replay": has_r,
                "video_count": vc,
                "checked_at": now,
            }
            changed = True
        if changed:
            save_home_layout(layout)
    return get_home_layout_view()
