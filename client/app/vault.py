# -*- coding: utf-8 -*-
"""Local-First 本地 Vault 课程讲义索引与零复制资源访问层。

直接扫描本地 Vault 目录（默认仓库 `data/`，可用 `LECTURE_VAULT_DIR` 覆盖），
发现所有包含讲义产物（`fuse.json` / `boards.json` / `notes.pdf`）的讲次目录，
对外提供与 `/api/jobs/{id}/reader` 完全同构的联动阅读载荷，实现“本地直读零上传、
云端只放轻数据也能无缝展示”的统一架构。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
import threading
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import quote

from app import reader as readermod

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
VAULT_API_REV = 5
_VIDEO_EXTS = (".mp4", ".mkv", ".mov", ".webm", ".ts", ".m4v")
_REMUX_LOCK = threading.Lock()
_REMUX_CACHE_DIR = Path.home() / ".cache" / "lecture2tex_media"
_DEFAULT_CACHE_MAX_GB = 8.0
_LINK_FILE = "lecture-link.json"
_LINK_GROUP = "已导入"


def _win_to_wsl(p: Path) -> str:
    s = str(p.resolve())
    if len(s) >= 2 and s[1] == ":":
        return f"/mnt/{s[0].lower()}{s[2:].replace(chr(92), '/')}"
    return s.replace("\\", "/")


def _find_ffmpeg() -> str | None:
    """按优先级定位本机 ffmpeg：环境变量 → 客户端便携版 → 系统 PATH → ~/.local/bin。"""
    explicit = os.environ.get("LECTURE_FFMPEG", "").strip()
    if explicit and Path(explicit).is_file():
        return explicit
    portable_names = ("ffmpeg.exe", "ffmpeg") if os.name == "nt" else ("ffmpeg",)
    for name in portable_names:
        for base in (REPO_ROOT / "client" / "bin", REPO_ROOT / "bin"):
            cand = base / name
            if cand.is_file():
                return str(cand)
    found = shutil.which("ffmpeg")
    if found:
        return found
    for p in (Path.home() / ".local" / "bin" / "ffmpeg", Path("/usr/bin/ffmpeg")):
        if p.is_file():
            return str(p)
    return None


def media_cache_max_bytes() -> int:
    raw = os.environ.get("LECTURE_MEDIA_CACHE_GB", "").strip()
    try:
        gb = float(raw) if raw else _DEFAULT_CACHE_MAX_GB
    except ValueError:
        gb = _DEFAULT_CACHE_MAX_GB
    return max(0, int(gb * 1024 * 1024 * 1024))


def media_cache_stats(cache_dir: Path | None = None) -> dict[str, Any]:
    cdir = cache_dir or _REMUX_CACHE_DIR
    files = []
    total = 0
    if cdir.is_dir():
        for p in cdir.glob("*.mp4"):
            try:
                st = p.stat()
                total += st.st_size
                files.append(p)
            except OSError:
                continue
    max_b = media_cache_max_bytes()
    return {
        "cache_dir": str(cdir),
        "count": len(files),
        "total_bytes": total,
        "total_gb": round(total / (1024 ** 3), 2),
        "max_bytes": max_b,
        "max_gb": round(max_b / (1024 ** 3), 2),
    }


def prune_media_cache(
    keep: Path | None = None,
    max_bytes: int | None = None,
    cache_dir: Path | None = None,
) -> dict[str, Any]:
    """按 LRU（最久未访问/修改时间）淘汰超出上限的转封装缓存文件。"""
    cdir = cache_dir or _REMUX_CACHE_DIR
    limit = media_cache_max_bytes() if max_bytes is None else max_bytes
    if limit <= 0 or not cdir.is_dir():
        return {"evicted": 0, "freed_bytes": 0}
    keep_res = keep.resolve() if keep else None
    entries: list[tuple[float, int, Path]] = []
    total = 0
    for p in cdir.glob("*.mp4"):
        try:
            st = p.stat()
            total += st.st_size
            entries.append((st.st_mtime, st.st_size, p))
        except OSError:
            continue
    if total <= limit:
        return {"evicted": 0, "freed_bytes": 0}
    entries.sort(key=lambda x: x[0])
    evicted = 0
    freed = 0
    for _, sz, p in entries:
        if total <= limit:
            break
        if keep_res is not None:
            try:
                if p.resolve() == keep_res:
                    continue
            except OSError:
                pass
        try:
            p.unlink()
            total -= sz
            freed += sz
            evicted += 1
        except OSError:
            continue
    return {"evicted": evicted, "freed_bytes": freed}


def clear_media_cache(cache_dir: Path | None = None) -> dict[str, Any]:
    """手动清理全部转封装缓存（不影响任何原始视频文件）。"""
    cdir = cache_dir or _REMUX_CACHE_DIR
    removed = 0
    freed = 0
    if cdir.is_dir():
        for p in cdir.glob("*.mp4"):
            try:
                sz = p.stat().st_size
                p.unlink()
                removed += 1
                freed += sz
            except OSError:
                continue
    return {
        "removed": removed,
        "freed_bytes": freed,
        "freed_gb": round(freed / (1024 ** 3), 2),
    }


def playable_media_path(src: Path) -> Path | None:
    """返回浏览器原生可播的 MP4 路径；若源为 MPEG-TS 伪 .mp4，按需无损 remux 并缓存。"""
    try:
        st = src.stat()
        with src.open("rb") as f:
            hdr = f.read(16)
    except OSError:
        return None
    if len(hdr) >= 8 and hdr[4:8] == b"ftyp":
        return src
    # MPEG-TS (0x47) 或其他非 ISO BMFF 容器：零重编码 -c copy +faststart 转封装到用户缓存目录
    key = hashlib.sha1(f"{src.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8")).hexdigest()[:20]
    _REMUX_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    cached = _REMUX_CACHE_DIR / f"{key}.mp4"
    if cached.is_file() and cached.stat().st_size > 1024:
        try:
            os.utime(cached, None)
        except OSError:
            pass
        return cached
    with _REMUX_LOCK:
        if cached.is_file() and cached.stat().st_size > 1024:
            try:
                os.utime(cached, None)
            except OSError:
                pass
            return cached
        tmp = _REMUX_CACHE_DIR / f"{key}.tmp.mp4"
        ff = _find_ffmpeg()
        if ff:
            cmd = [ff, "-y", "-hide_banner", "-loglevel", "error",
                   "-i", str(src), "-map", "0:v:0", "-map", "0:a:0?",
                   "-c", "copy", "-movflags", "+faststart", str(tmp)]
            r = subprocess.run(cmd, capture_output=True, timeout=180,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if r.returncode == 0 and tmp.is_file() and tmp.stat().st_size > 1024:
                tmp.replace(cached)
                prune_media_cache(keep=cached)
                return cached
        elif os.name == "nt":
            # 未安装本机 ffmpeg.exe 时回退 WSL 原生 Linux /tmp 完成 +faststart 二次写
            wsl_tmp = f"/tmp/l2t_remux_{key}.mp4"
            wsl_dst = _win_to_wsl(tmp)
            sh = (
                f"FF=$(command -v ffmpeg || echo \"$HOME/.local/bin/ffmpeg\"); "
                f"\"$FF\" -y -hide_banner -loglevel error "
                f"-i '{_win_to_wsl(src)}' -map 0:v:0 -map 0:a:0? "
                f"-c copy -movflags +faststart '{wsl_tmp}' && "
                f"mv -f '{wsl_tmp}' '{wsl_dst}'"
            )
            r = subprocess.run(["wsl", "-e", "bash", "-c", sh], capture_output=True, timeout=180,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if r.returncode == 0 and tmp.is_file() and tmp.stat().st_size > 1024:
                tmp.replace(cached)
                prune_media_cache(keep=cached)
                return cached
        else:
            return src
        if tmp.is_file():
            try:
                tmp.unlink()
            except OSError:
                pass
        return src


def is_media_cached_or_native(src: Path) -> bool:
    """快速判断视频是否可直接秒播（原生 ftyp MP4 或已命中 remux 缓存）。"""
    try:
        st = src.stat()
        with src.open("rb") as f:
            hdr = f.read(16)
    except OSError:
        return False
    if len(hdr) >= 8 and hdr[4:8] == b"ftyp":
        return True
    key = hashlib.sha1(f"{src.resolve()}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8")).hexdigest()[:20]
    cached = _REMUX_CACHE_DIR / f"{key}.mp4"
    return cached.is_file() and cached.stat().st_size > 1024


def vault_root() -> Path:
    raw = os.environ.get("LECTURE_VAULT_DIR", "").strip()
    if raw:
        return Path(raw).expanduser().resolve()
    return (REPO_ROOT / "data").resolve()


def _natural_key(s: str) -> list[Any]:
    return [int(t) if t.isdigit() else t.lower() for t in re.split(r"(\d+)", s)]


def reading_state(key: str, data: dict | None = None) -> dict:
    if not isinstance(key, str) or not 1 <= len(key) <= 500:
        raise ValueError("阅读位置标识无效")
    filename = hashlib.sha256(key.encode("utf-8")).hexdigest() + ".json"
    path = vault_root() / ".lecture2tex" / "reading" / filename
    if data is None:
        return _load_json(path)
    if not isinstance(data, dict):
        raise ValueError("阅读进度格式无效")
    seconds = data.get("seconds", 0)
    marks = data.get("marks", [])
    if type(seconds) is not int or seconds < 0 or not isinstance(marks, list) or len(marks) > 200:
        raise ValueError("阅读进度格式无效")
    for mark in marks:
        if not isinstance(mark, dict) or not isinstance(mark.get("text"), str) or len(mark["text"]) > 500:
            raise ValueError("书签格式无效")
        for field in ("sec", "page"):
            value = mark.get(field)
            if value is not None and (type(value) is not int or value < 0):
                raise ValueError("书签位置无效")
    result = {"seconds": seconds, "marks": marks}
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.stem + "." + uuid.uuid4().hex + ".tmp")
    try:
        tmp.write_text(json.dumps(result, ensure_ascii=False), encoding="utf-8")
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)
    return result


def _source(value: Any, extensions: tuple[str, ...]) -> Path | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        path = Path(value).expanduser()
        if not path.is_absolute() or path.suffix.lower() not in extensions:
            return None
        return path.resolve() if path.is_file() and path.stat().st_size > 0 else None
    except OSError:
        return None


def link_lecture(title: str, pdf: str, video: str | None = None) -> str:
    pdf_path = _source(pdf, (".pdf",))
    if pdf_path is None:
        raise ValueError("请选择可读取的本地 PDF 文件")
    with pdf_path.open("rb") as source:
        if not source.read(5) == b"%PDF-":
            raise ValueError("文件不是有效的 PDF")
    video_path = _source(video, _VIDEO_EXTS)
    if video and video_path is None:
        raise ValueError("请选择可读取的本地视频")
    if title is not None and not isinstance(title, str):
        raise ValueError("讲次名称无效")
    name = (title or "").strip() or pdf_path.stem
    if len(name) > 120:
        raise ValueError("讲次名称过长")
    root = vault_root()
    entry = root / _LINK_GROUP / uuid.uuid4().hex
    entry.mkdir(parents=True)
    manifest = entry / _LINK_FILE
    pending = entry / ".lecture-link.tmp"
    pending.write_text(json.dumps({"title": name, "pdf": str(pdf_path),
                                  "video": str(video_path) if video_path else ""},
                                 ensure_ascii=False), encoding="utf-8")
    pending.replace(manifest)
    return _encode_id(entry.relative_to(root).as_posix())


def unlink_lecture(lid: str) -> None:
    if not isinstance(lid, str) or not re.fullmatch(re.escape(_LINK_GROUP) + r"__[0-9a-f]{32}", lid):
        raise ValueError("只能移除通过本地关联添加的讲义")
    directory = resolve_lecture_dir(lid)
    if directory is None:
        raise ValueError("讲义不存在")
    (directory / _LINK_FILE).replace(directory / ".retired-lecture-link.json")


def _is_lecture_dir(d: Path) -> bool:
    if not d.is_dir() or d.name in ("test", "__pycache__", ".git"):
        return False
    return any((d / name).is_file() for name in (
        "fuse.json", "boards.json", "notes.tex", "notes.pdf", _LINK_FILE,
    )) or (d / "build" / "notes.pdf").is_file()


def _find_video(d: Path) -> Path | None:
    if (d / _LINK_FILE).is_file():
        return _source(_load_json(d / _LINK_FILE).get("video"), _VIDEO_EXTS)
    for ext in _VIDEO_EXTS:
        for cand in sorted(d.glob(f"*{ext}")):
            try:
                if cand.is_file() and cand.stat().st_size > 0:
                    return cand
            except OSError:
                continue
    return None


def _find_pdf(d: Path) -> Path | None:
    if (d / _LINK_FILE).is_file():
        return _source(_load_json(d / _LINK_FILE).get("pdf"), (".pdf",))
    for p in (d / "build" / "notes.pdf", d / "notes.pdf"):
        if p.is_file():
            return p
    return None


def _encode_id(rel_posix: str) -> str:
    return rel_posix.replace("/", "__")


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def list_lectures(root: Path | None = None) -> list[dict[str, Any]]:
    """扫描 Vault 目录下 1–2 层深度的所有讲次目录，返回结构化摘要列表。"""
    base = (root or vault_root()).resolve()
    if not base.is_dir():
        return []

    found: list[Path] = []
    for child in sorted(base.iterdir(), key=lambda p: _natural_key(p.name)):
        if not child.is_dir() or child.name.startswith(".") or child.name == "test":
            continue
        if _is_lecture_dir(child):
            found.append(child)
            continue
        # 二级课程容器（例如 data/3/1..18）
        for sub in sorted(child.iterdir(), key=lambda p: _natural_key(p.name)):
            if _is_lecture_dir(sub):
                found.append(sub)

    items: list[dict[str, Any]] = []
    for d in found:
        rel = d.relative_to(base).as_posix()
        lid = _encode_id(rel)
        parts = rel.split("/")
        if len(parts) > 1:
            course = parts[0] if parts[0] == _LINK_GROUP else f"课程 {parts[0]}"
            course_id = "vault-linked" if parts[0] == _LINK_GROUP else f"vault-{parts[0]}"
        else:
            course = "单讲目录"
            course_id = "vault-single"
        label = f"第 {parts[-1]} 讲" if parts[-1].isdigit() else parts[-1]
        linked = _load_json(d / _LINK_FILE)
        vid = _find_video(d)
        pdf = _find_pdf(d)
        qr = _load_json(d / "quality_report.json")
        boards_doc = _load_json(d / "boards.json")
        n_boards = len(boards_doc.get("boards") or [])
        items.append({
            "id": lid,
            "rel_path": rel,
            "course_id": course_id,
            "course": course,
            "no": int(parts[-1]) if parts[-1].isdigit() else None,
            "title": linked.get("title") or f"{course} · {label}",
            "linked": bool(linked),
            "has_video": vid is not None,
            "video_name": vid.name if vid else "",
            "has_pdf": pdf is not None,
            "pdf_kb": round(pdf.stat().st_size / 1024, 1) if pdf else 0.0,
            "has_fuse": (d / "fuse.json").is_file(),
            "n_boards": n_boards,
            "healthy": qr.get("healthy") if qr else None,
            "reader_url": f"/reader.html?vault={quote(lid)}",
        })
    return items


def list_courses(root: Path | None = None) -> list[dict[str, Any]]:
    """按课程聚合本地 Vault 讲次，供课程讲义、知识中心、有问必答与刷题统一调用。"""
    groups: dict[str, dict[str, Any]] = {}
    for lec in list_lectures(root):
        cid = lec["course_id"]
        g = groups.setdefault(cid, {
            "id": cid,
            "name": lec["course"],
            "source": "vault",
            "lectures": [],
        })
        g["lectures"].append(lec)
    return list(groups.values())


def extract_course_knowledge(
    course_id: str | None = None,
    vault_id: str | None = None,
    root: Path | None = None,
) -> dict[str, Any]:
    """从同一门课的本地讲义 fuse.json 自动归纳章节脉络与公式集合，每条带视频跳转链接。"""
    lectures_out: list[dict[str, Any]] = []
    formulas: list[dict[str, Any]] = []
    seen_formulas: set[str] = set()
    total_sections = 0
    pdf_count = 0
    video_count = 0

    for lec in list_lectures(root):
        lid = lec["id"]
        if vault_id and lid != vault_id:
            continue
        if course_id and not vault_id and lec["course_id"] != course_id and lec["course"] != course_id:
            continue
        if lec["has_pdf"]:
            pdf_count += 1
        if lec["has_video"]:
            video_count += 1
        ldir = resolve_lecture_dir(lid, root)
        fuse = _load_json(ldir / "fuse.json") if ldir else {}
        secs_summary: list[dict[str, Any]] = []
        for sec in fuse.get("sections") or []:
            stitle = str(sec.get("title") or "").strip()
            t_start = sec.get("t_start")
            t_end = sec.get("t_end")
            blocks = sec.get("blocks") or []
            if t_start is None and blocks:
                t_start = blocks[0].get("t")
            rurl = f"/reader.html?vault={quote(lid)}&tab=pdf" + (f"&t={int(t_start)}" if t_start is not None else "")
            if stitle:
                secs_summary.append({
                    "title": stitle,
                    "t_start": t_start,
                    "t_end": t_end,
                    "reader_url": rurl,
                })
                total_sections += 1
            for blk in blocks:
                txt = str(blk.get("text") or "").strip()
                if not txt:
                    continue
                is_formula = (blk.get("kind") == "formula") or ("$$" in txt) or (txt.count("$") >= 2 and len(txt) <= 220)
                if is_formula:
                    norm = re.sub(r"\s+", "", txt)
                    if norm not in seen_formulas and len(formulas) < 120:
                        seen_formulas.add(norm)
                        bt = blk.get("t") if blk.get("t") is not None else t_start
                        burl = f"/reader.html?vault={quote(lid)}&tab=pdf" + (f"&t={int(bt)}" if bt is not None else "")
                        formulas.append({
                            "text": txt[:260],
                            "vault_id": lid,
                            "lecture_title": lec["title"],
                            "section": stitle or lec["title"],
                            "t": bt,
                            "reader_url": burl,
                        })
        lectures_out.append({
            **lec,
            "sections": secs_summary,
        })

    return {
        "stats": {
            "lecture_count": len(lectures_out),
            "pdf_count": pdf_count,
            "video_count": video_count,
            "section_count": total_sections,
            "formula_count": len(formulas),
        },
        "lectures": lectures_out,
        "formulas": formulas,
    }


def search_vault(q: str, course_id: str | None = None, limit: int = 30, root: Path | None = None) -> list[dict[str, Any]]:
    """跨本地 Vault 讲义全文搜索（节标题、讲义正文、公式），命中直接附 reader_url。"""
    needle = (q or "").strip().lower()
    if not needle:
        return []
    hits: list[dict[str, Any]] = []
    for lec in list_lectures(root):
        if course_id and lec["course_id"] != course_id and lec["course"] != course_id:
            continue
        lid = lec["id"]
        ldir = resolve_lecture_dir(lid, root)
        if not ldir:
            continue
        fuse = _load_json(ldir / "fuse.json")
        for sec in fuse.get("sections") or []:
            stitle = str(sec.get("title") or "")
            t0 = sec.get("t_start")
            if needle in stitle.lower():
                hits.append({
                    "kind": "section",
                    "vault_id": lid,
                    "course_id": lec["course_id"],
                    "title": lec["title"],
                    "section": stitle,
                    "t": t0,
                    "snippet": stitle,
                    "reader_url": f"/reader.html?vault={quote(lid)}&tab=pdf" + (f"&t={int(t0)}" if t0 is not None else ""),
                })
                if len(hits) >= limit:
                    return hits
            for blk in sec.get("blocks") or []:
                txt = str(blk.get("text") or "").strip()
                if txt and needle in txt.lower():
                    bt = blk.get("t") if blk.get("t") is not None else t0
                    hits.append({
                        "kind": blk.get("kind") or "text",
                        "vault_id": lid,
                        "course_id": lec["course_id"],
                        "title": lec["title"],
                        "section": stitle or lec["title"],
                        "t": bt,
                        "snippet": txt[:200],
                        "reader_url": f"/reader.html?vault={quote(lid)}&tab=pdf" + (f"&t={int(bt)}" if bt is not None else ""),
                    })
                    if len(hits) >= limit:
                        return hits
    return hits


def resolve_lecture_dir(lid: str, root: Path | None = None) -> Path | None:
    """将 lecture id 安全解析到 Vault 内对应讲次目录，防止目录穿越。"""
    if not lid or ".." in lid or "/" in lid or "\\" in lid:
        return None
    base = (root or vault_root()).resolve()
    rel = lid.replace("__", "/")
    target = (base / rel).resolve()
    try:
        target.relative_to(base)
    except ValueError:
        return None
    return target if _is_lecture_dir(target) else None


def build_vault_reader_payload(lid: str, root: Path | None = None) -> dict[str, Any] | None:
    """返回与 /api/jobs/{id}/reader 完全同构的交互式联动载荷。"""
    d = resolve_lecture_dir(lid, root)
    if d is None:
        return None
    payload = readermod.build_reader_payload(d, lid)
    # 重写资源前缀为 /api/vault/lectures/{lid}/...
    prefix_old = f"/api/jobs/{lid}/asset/"
    prefix_new = f"/api/vault/lectures/{quote(lid)}/asset/"
    for sec in payload.get("sections") or []:
        for it in sec.get("items") or []:
            u = it.get("image_url") or ""
            if u.startswith(prefix_old):
                it["image_url"] = prefix_new + u[len(prefix_old):]
    for b in payload.get("boards") or []:
        u = b.get("image_url") or ""
        if u.startswith(prefix_old):
            b["image_url"] = prefix_new + u[len(prefix_old):]

    vid = _find_video(d)
    pdf = _find_pdf(d)
    rel = lid.replace("__", "/")
    payload["source"] = "vault"
    payload["title"] = _load_json(d / _LINK_FILE).get("title") or f"本地讲义 · {rel}"
    payload["has_video"] = vid is not None
    payload["video_name"] = vid.name if vid else ""
    payload["video_ready"] = is_media_cached_or_native(vid) if vid else False
    payload["media_url"] = f"/api/vault/lectures/{quote(lid)}/media" if vid else ""
    payload["prepare_media_url"] = f"/api/vault/lectures/{quote(lid)}/prepare-media" if vid else ""
    payload["has_pdf"] = pdf is not None
    payload["pdf_url"] = f"/api/vault/lectures/{quote(lid)}/pdf" if pdf else ""
    return payload
