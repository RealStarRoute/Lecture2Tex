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
from pathlib import Path
from typing import Any

from app import reader as readermod

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
VAULT_API_REV = 2
_VIDEO_EXTS = (".mp4", ".mkv", ".mov", ".webm", ".ts", ".m4v")
_REMUX_LOCK = threading.Lock()
_REMUX_CACHE_DIR = Path.home() / ".cache" / "lecture2tex_media"


def _win_to_wsl(p: Path) -> str:
    s = str(p.resolve())
    if len(s) >= 2 and s[1] == ":":
        return f"/mnt/{s[0].lower()}{s[2:].replace(chr(92), '/')}"
    return s.replace("\\", "/")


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
        return cached
    with _REMUX_LOCK:
        if cached.is_file() and cached.stat().st_size > 1024:
            return cached
        tmp = _REMUX_CACHE_DIR / f"{key}.tmp.mp4"
        ff = shutil.which("ffmpeg") or next(
            (str(p) for p in (Path.home() / ".local" / "bin" / "ffmpeg", Path("/usr/bin/ffmpeg")) if p.is_file()),
            None,
        )
        if ff:
            cmd = [ff, "-y", "-hide_banner", "-loglevel", "error",
                   "-i", str(src), "-map", "0:v:0", "-map", "0:a:0?",
                   "-c", "copy", "-movflags", "+faststart", str(tmp)]
            r = subprocess.run(cmd, capture_output=True, timeout=180,
                               creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
            if r.returncode == 0 and tmp.is_file() and tmp.stat().st_size > 1024:
                tmp.replace(cached)
                return cached
        elif os.name == "nt":
            # 在 WSL 原生 Linux /tmp 完成 +faststart 二次写，避免 drvfs 随机写拖慢 5~10 倍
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


def _is_lecture_dir(d: Path) -> bool:
    if not d.is_dir() or d.name in ("test", "__pycache__", ".git"):
        return False
    return any((d / name).is_file() for name in (
        "fuse.json", "boards.json", "notes.tex", "notes.pdf",
    )) or (d / "build" / "notes.pdf").is_file()


def _find_video(d: Path) -> Path | None:
    for ext in _VIDEO_EXTS:
        for cand in sorted(d.glob(f"*{ext}")):
            try:
                if cand.is_file() and cand.stat().st_size > 0:
                    return cand
            except OSError:
                continue
    return None


def _find_pdf(d: Path) -> Path | None:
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
        course = f"课程 {parts[0]}" if len(parts) > 1 else "单讲目录"
        label = f"第 {parts[-1]} 讲" if parts[-1].isdigit() else parts[-1]
        vid = _find_video(d)
        pdf = _find_pdf(d)
        qr = _load_json(d / "quality_report.json")
        boards_doc = _load_json(d / "boards.json")
        n_boards = len(boards_doc.get("boards") or [])
        items.append({
            "id": lid,
            "rel_path": rel,
            "course": course,
            "title": f"{course} · {label}",
            "has_video": vid is not None,
            "video_name": vid.name if vid else "",
            "has_pdf": pdf is not None,
            "pdf_kb": round(pdf.stat().st_size / 1024, 1) if pdf else 0.0,
            "has_fuse": (d / "fuse.json").is_file(),
            "n_boards": n_boards,
            "healthy": qr.get("healthy") if qr else None,
            "reader_url": f"/reader.html?vault={lid}",
        })
    return items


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
    prefix_new = f"/api/vault/lectures/{lid}/asset/"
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
    payload["title"] = f"本地讲义 · {rel}"
    payload["has_video"] = vid is not None
    payload["video_name"] = vid.name if vid else ""
    payload["video_ready"] = is_media_cached_or_native(vid) if vid else False
    payload["media_url"] = f"/api/vault/lectures/{lid}/media" if vid else ""
    payload["prepare_media_url"] = f"/api/vault/lectures/{lid}/prepare-media" if vid else ""
    payload["has_pdf"] = pdf is not None
    payload["pdf_url"] = f"/api/vault/lectures/{lid}/pdf" if pdf else ""
    return payload
