# -*- coding: utf-8 -*-
"""Local-First 本地 Vault 课程讲义索引与零复制资源访问层。

直接扫描本地 Vault 目录（默认仓库 `data/`，可用 `LECTURE_VAULT_DIR` 覆盖），
发现所有包含讲义产物（`fuse.json` / `boards.json` / `notes.pdf`）的讲次目录，
对外提供与 `/api/jobs/{id}/reader` 完全同构的联动阅读载荷，实现“本地直读零上传、
云端只放轻数据也能无缝展示”的统一架构。
"""
from __future__ import annotations

import datetime
import hashlib
import json
import os
import re
import shlex
import shutil
import subprocess
import threading
import uuid
from pathlib import Path
from typing import Any
from urllib.parse import quote

from .config import AUDIO_NOTES_DIR, project_path, project_reference, runtime_dir

from app import reader as readermod

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
VAULT_API_REV = 5
_VIDEO_EXTS = (".mp4", ".mkv", ".mov", ".webm", ".ts", ".m4v")
_REMUX_LOCK = threading.Lock()
_REMUX_CACHE_DIR = runtime_dir() / "cache" / "media"
_DEFAULT_CACHE_MAX_GB = 8.0
_LINK_FILE = "lecture-link.json"
_LINK_GROUP = "已导入"


_WSL_UNC_RE = re.compile(r"^[\\/]{2}(?:wsl\.localhost|wsl\$)[\\/]([^\\/]+)(?:[\\/](.*))?$", re.I)


def _wsl_distro_and_path(p: Path) -> tuple[str | None, str]:
    """将 Windows 盘符路径或 WSL UNC 路径（\\wsl.localhost\\Ubuntu\\...）转为 (distro, linux_path)。"""
    raw = str(p)
    m = _WSL_UNC_RE.match(raw)
    if m:
        distro = m.group(1)
        rest = (m.group(2) or "").replace("\\", "/").lstrip("/")
        return distro, "/" + rest
    if len(raw) >= 2 and raw[1] == ":":
        return None, f"/mnt/{raw[0].lower()}{raw[2:].replace(chr(92), '/')}"
    try:
        raw_res = str(p.resolve())
    except OSError:
        raw_res = raw
    m = _WSL_UNC_RE.match(raw_res)
    if m:
        distro = m.group(1)
        rest = (m.group(2) or "").replace("\\", "/").lstrip("/")
        return distro, "/" + rest
    if len(raw_res) >= 2 and raw_res[1] == ":":
        return None, f"/mnt/{raw_res[0].lower()}{raw_res[2:].replace(chr(92), '/')}"
    return None, raw_res.replace("\\", "/")


def _win_to_wsl(p: Path) -> str:
    return _wsl_distro_and_path(p)[1]


def _find_ffmpeg() -> str | None:
    """按优先级定位本机 ffmpeg：环境变量 → 客户端便携版 → 系统 PATH → ~/.local/bin。"""
    from . import ondemand
    if ondemand.enabled():
        candidate = ondemand.media_bin() / "ffmpeg.exe"
        if candidate.is_file():
            return str(candidate)
    explicit = os.environ.get("LECTURE_FFMPEG", "").strip()
    if explicit:
        for candidate in (project_path(explicit), Path(explicit)):
            if candidate.is_file():
                return str(candidate)
    portable_names = ("ffmpeg.exe", "ffmpeg") if os.name == "nt" else ("ffmpeg",)
    for name in portable_names:
        for base in (REPO_ROOT / "client" / "bin", REPO_ROOT / "tools" / "bin", REPO_ROOT / "bin"):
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


_REMUX_TIMEOUT_S = 600


def prepare_media(src: Path) -> tuple[Path | None, str | None]:
    """准备浏览器原生可播的 MP4 路径，返回 (playable_path, error_msg)。

    永不抛未捕获异常导致 HTTP 500：
    - 原生 ISO BMFF (`ftyp`) 直接秒返 `(src, None)`；
    - MPEG-TS 等非原生封装使用 FFmpeg `-c copy +faststart` 无损转封装并缓存；
    - Windows 下若源视频位于 WSL UNC 路径（`\\wsl.localhost\\<distro>\\...`），
      仅显式选择 WSL 时在对应发行版内转封装。
    """
    try:
        st = src.stat()
        with src.open("rb") as f:
            hdr = f.read(16)
    except OSError as exc:
        return None, f"本地视频不可读：{exc}"
    if len(hdr) >= 8 and hdr[4:8] == b"ftyp":
        return src, None
    try:
        resolved = str(src.resolve())
    except OSError:
        resolved = str(src)
    key = hashlib.sha1(f"{resolved}|{st.st_size}|{st.st_mtime_ns}".encode("utf-8")).hexdigest()[:20]
    try:
        _REMUX_CACHE_DIR.mkdir(parents=True, exist_ok=True)
    except OSError as exc:
        return None, f"无法创建转封装缓存目录：{exc}"
    cached = _REMUX_CACHE_DIR / f"{key}.mp4"
    if cached.is_file() and cached.stat().st_size > 1024:
        try:
            os.utime(cached, None)
        except OSError:
            pass
        return cached, None

    errors: list[str] = []
    with _REMUX_LOCK:
        if cached.is_file() and cached.stat().st_size > 1024:
            try:
                os.utime(cached, None)
            except OSError:
                pass
            return cached, None
        tmp = _REMUX_CACHE_DIR / f"{key}.tmp.mp4"
        ff = _find_ffmpeg()
        distro, wsl_src = _wsl_distro_and_path(src)
        creation = getattr(subprocess, "CREATE_NO_WINDOW", 0) if os.name == "nt" else 0

        def _try_native_ffmpeg() -> Path | None:
            if not ff:
                return None
            cmd = [ff, "-y", "-hide_banner", "-loglevel", "error",
                   "-i", str(src), "-map", "0:v:0", "-map", "0:a:0?",
                   "-c", "copy", "-movflags", "+faststart", str(tmp)]
            try:
                r = subprocess.run(cmd, capture_output=True, timeout=_REMUX_TIMEOUT_S,
                                   creationflags=creation)
            except subprocess.TimeoutExpired:
                errors.append(f"FFmpeg 转封装超时（>{_REMUX_TIMEOUT_S}s）")
                return None
            except OSError as exc:
                errors.append(f"启动 FFmpeg 失败：{exc}")
                return None
            if r.returncode == 0 and tmp.is_file() and tmp.stat().st_size > 1024:
                try:
                    tmp.replace(cached)
                    prune_media_cache(keep=cached)
                    return cached
                except OSError as exc:
                    errors.append(f"写入转封装缓存失败：{exc}")
                    return None
            err_tail = (r.stderr or b"").decode("utf-8", errors="replace").strip().splitlines()
            errors.append(f"FFmpeg 退出码 {r.returncode}" + (f"：{err_tail[-1]}" if err_tail else ""))
            return None

        def _try_wsl_ffmpeg() -> Path | None:
            if os.name != "nt":
                return None
            wsl_tmp = f"/tmp/l2t_remux_{key}.mp4"
            wsl_dst = _win_to_wsl(tmp)
            sh = (
                "FF=$(command -v ffmpeg || { [ -x \"$HOME/.local/bin/ffmpeg\" ] && echo \"$HOME/.local/bin/ffmpeg\"; }); "
                "[ -n \"$FF\" ] || { echo 'WSL 未安装 ffmpeg' >&2; exit 127; }; "
                f"\"$FF\" -y -hide_banner -loglevel error "
                f"-i {shlex.quote(wsl_src)} -map 0:v:0 -map 0:a:0? "
                f"-c copy -movflags +faststart {shlex.quote(wsl_tmp)} && "
                f"mv -f {shlex.quote(wsl_tmp)} {shlex.quote(wsl_dst)} || "
                f"{{ rc=$?; rm -f {shlex.quote(wsl_tmp)}; exit $rc; }}"
            )
            wcmd = ["wsl"]
            if distro:
                wcmd += ["-d", distro]
            wcmd += ["-e", "bash", "-c", sh]
            try:
                r = subprocess.run(wcmd, capture_output=True, timeout=_REMUX_TIMEOUT_S,
                                   creationflags=creation)
            except subprocess.TimeoutExpired:
                errors.append(f"WSL FFmpeg 转封装超时（>{_REMUX_TIMEOUT_S}s）")
                return None
            except OSError as exc:
                errors.append(f"调用 WSL FFmpeg 失败：{exc}")
                return None
            if r.returncode == 0 and tmp.is_file() and tmp.stat().st_size > 1024:
                try:
                    tmp.replace(cached)
                    prune_media_cache(keep=cached)
                    return cached
                except OSError as exc:
                    errors.append(f"写入转封装缓存失败：{exc}")
                    return None
            err_tail = (r.stderr or b"").decode("utf-8", errors="replace").strip().splitlines()
            errors.append(f"WSL FFmpeg 退出码 {r.returncode}" + (f"：{err_tail[-1]}" if err_tail else ""))
            return None

        # Windows 访问 \\wsl.localhost\... 时优先在 WSL 内原生转封装，避免 9P 跨盘慢速拷贝
        attempts = (_try_wsl_ffmpeg, _try_native_ffmpeg) if (os.name == "nt" and distro) else (_try_native_ffmpeg, _try_wsl_ffmpeg)
        if os.environ.get("L2T_RUNTIME", "").strip().lower() != "wsl":
            attempts = (_try_native_ffmpeg,)
        for fn in attempts:
            res = fn()
            if res is not None:
                return res, None
            if tmp.is_file():
                try:
                    tmp.unlink()
                except OSError:
                    pass

        if not ff and os.name != "nt":
            errors.append("未找到 ffmpeg（请安装 ffmpeg 或放入 client/bin/）")
        elif not ff and not errors:
            errors.append("未找到可用的 ffmpeg（请安装 ffmpeg 或放入 client/bin/ffmpeg.exe）")
        return None, "；".join(errors) if errors else "视频转封装失败"


def playable_media_path(src: Path) -> Path | None:
    """返回浏览器原生可播的 MP4 路径；若转封装失败则保守回退原文件，不抛未捕获异常。"""
    if not src.is_file():
        return None
    playable, _ = prepare_media(src)
    return playable if playable is not None else src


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
        return project_path(raw).resolve()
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
        path = project_path(value)
        if path.suffix.lower() not in extensions:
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
    pending.write_text(json.dumps({"title": name, "pdf": project_reference(pdf_path),
                                  "video": project_reference(video_path) if video_path else ""},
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
    )) or _find_pdf(d) is not None or (
        bool(_load_json(d / "pku_meta.json").get("video_id")) and _find_video(d) is not None
    )


_INVALID_COURSE_RE = re.compile(r'[<>:"/\\|?*\x00-\x1f]')
_RESERVED_DIRS = {"test", "__pycache__", ".git", ".lecture2tex", _LINK_GROUP}


def sanitize_course_name(raw: str) -> str:
    """净化自定义课程目录名（支持中文/英文/空格/短横线，禁止路径穿越与非法字符）。"""
    name = re.sub(r"\s+", " ", str(raw or "").strip())
    if not name or name in (".", "..") or name.startswith("."):
        raise ValueError("请输入有效的课程名称（支持中文或英文）")
    if _INVALID_COURSE_RE.search(name) or ".." in name:
        raise ValueError("课程名称不能包含路径分隔符或特殊非法字符")
    if name in _RESERVED_DIRS or name.endswith("_check"):
        raise ValueError(f"课程名称不能使用保留目录名：{name}")
    if len(name) > 60:
        raise ValueError("课程名称不能超过 60 个字符")
    return name


_DATE_DIR_RE = re.compile(r"^\d{4}-\d{2}-\d{2}(?:_\d+)?$")
_DATE_SEP_RE = re.compile(r"(?<!\d)(20\d{2})[-_.](\d{1,2})[-_.](\d{1,2})(?!\d)")
_DATE_COMPACT_RE = re.compile(r"(?<!\d)(20\d{2})(\d{2})(\d{2})(?!\d)")


def is_date_lecture_name(name: str) -> bool:
    return bool(_DATE_DIR_RE.match(str(name or "").strip()))


def extract_date_from_name(name: str | None) -> str | None:
    """从文件名或目录名提取 YYYY-MM-DD 日期（支持 2026-09-14 / 20260914 / 2026_9_4 等）。"""
    text = str(name or "").strip()
    if not text:
        return None
    for pat in (_DATE_SEP_RE, _DATE_COMPACT_RE):
        for m in pat.finditer(text):
            y, mo, d = int(m.group(1)), int(m.group(2)), int(m.group(3))
            try:
                return datetime.date(y, mo, d).strftime("%Y-%m-%d")
            except ValueError:
                continue
    return None


def resolve_lecture_date(source_name: str | None = None, *, date_str: str | None = None) -> str:
    """优先使用显式 date_str，其次从 source_name 提取日期，否则用当天日期 YYYY-MM-DD。"""
    if date_str:
        parsed = extract_date_from_name(date_str)
        if parsed:
            return parsed
    extracted = extract_date_from_name(source_name)
    if extracted:
        return extracted
    return datetime.date.today().strftime("%Y-%m-%d")


def _is_lecture_subdir(p: Path) -> bool:
    return (
        p.is_dir()
        and not p.name.startswith(".")
        and (p.name.isdigit() or is_date_lecture_name(p.name) or _is_lecture_dir(p))
    )


def _next_lecture_no(course_dir: Path) -> int:
    hi = 0
    if course_dir.is_dir():
        for p in course_dir.iterdir():
            if p.is_dir() and p.name.isdigit():
                hi = max(hi, int(p.name))
    return hi + 1


def list_course_dirs(root: Path | None = None) -> list[dict[str, Any]]:
    """列出 data/ 下可用于归档讲次的课程目录（排除单讲平铺目录、test 与临时验证目录）。"""
    base = (root or vault_root()).resolve()
    if not base.is_dir():
        return []
    out: list[dict[str, Any]] = []
    for child in sorted(base.iterdir(), key=lambda p: _natural_key(p.name)):
        if not child.is_dir() or child.name.startswith(".") or child.name in _RESERVED_DIRS:
            continue
        if child.name.endswith("_check"):
            continue
        # 顶层本身就是单讲目录（例如旧数据 data/1..data/9）且下面没有讲次子目录的，不作为课程容器
        sub_dirs = [p for p in child.iterdir() if _is_lecture_subdir(p)]
        if _is_lecture_dir(child) and not sub_dirs:
            continue
        sub_nums = [int(p.name) for p in sub_dirs if p.name.isdigit()]
        next_no = (max(sub_nums) + 1) if sub_nums else (len(sub_dirs) + 1)
        out.append({
            "name": child.name,
            "label": f"课程 {child.name}" if child.name.isdigit() else child.name,
            "lecture_count": len(sub_dirs),
            "next_no": next_no,
            "path": project_reference(child),
        })
    return out


def create_course_dir(course_name: str, root: Path | None = None) -> dict[str, Any]:
    """在 data/ 下新建自定义课程目录（已存在则直接返回信息）。"""
    safe = sanitize_course_name(course_name)
    base = (root or vault_root()).resolve()
    cdir = base / safe
    cdir.mkdir(parents=True, exist_ok=True)
    sub_dirs = [p for p in cdir.iterdir() if _is_lecture_subdir(p)]
    sub_nums = [int(p.name) for p in sub_dirs if p.name.isdigit()]
    return {
        "name": safe,
        "label": f"课程 {safe}" if safe.isdigit() else safe,
        "lecture_count": len(sub_dirs),
        "next_no": (max(sub_nums) + 1) if sub_nums else (len(sub_dirs) + 1),
        "path": project_reference(cdir),
    }


def allocate_lecture_dir(
    course_name: str,
    root: Path | None = None,
    *,
    source_name: str | None = None,
    date_str: str | None = None,
) -> tuple[Path, str, str]:
    """在 data/<课程名>/ 下按日期分配讲次子目录（YYYY-MM-DD，同日冲突自动追加 _2、_3）。

    日期优先从 source_name 提取，无日期则使用当天日期。返回 (目录, 课程名, 目录标签)。
    """
    safe = sanitize_course_name(course_name)
    base = (root or vault_root()).resolve()
    cdir = base / safe
    cdir.mkdir(parents=True, exist_ok=True)
    base_date = resolve_lecture_date(source_name, date_str=date_str)
    seq = 1
    while True:
        tag = base_date if seq == 1 else f"{base_date}_{seq}"
        target = cdir / tag
        try:
            target.mkdir(parents=False, exist_ok=False)
            return target, safe, tag
        except FileExistsError:
            seq += 1


def merge_course_dirs(source_name: str, target_name: str, root: Path | None = None) -> dict[str, Any]:
    """将 data/<source_name>/ 下的所有讲次子目录合并迁移到 data/<target_name>/（按日期命名）。"""
    src_safe = sanitize_course_name(source_name)
    dst_safe = sanitize_course_name(target_name)
    if src_safe == dst_safe:
        raise ValueError("源课程与目标课程不能相同")
    base = (root or vault_root()).resolve()
    src_dir = base / src_safe
    if not src_dir.is_dir():
        raise ValueError(f"源课程目录不存在：{src_safe}")
    dst_dir = base / dst_safe
    dst_dir.mkdir(parents=True, exist_ok=True)

    subs = [p for p in sorted(src_dir.iterdir(), key=lambda p: _natural_key(p.name))
            if p.is_dir() and not p.name.startswith(".")]
    moved: list[dict[str, Any]] = []
    if not subs and _is_lecture_dir(src_dir):
        # 源目录本身是单讲目录，直接整目录移为目标课程的新讲次
        target, _, tag = allocate_lecture_dir(dst_safe, root=base, source_name=src_dir.name)
        target.rmdir()
        shutil.move(str(src_dir), str(target))
        moved.append({"from": src_safe, "to": f"{dst_safe}/{tag}", "lecture_tag": tag})
    else:
        for sub in subs:
            target, _, tag = allocate_lecture_dir(dst_safe, root=base, source_name=sub.name)
            target.rmdir()
            shutil.move(str(sub), str(target))
            moved.append({"from": f"{src_safe}/{sub.name}", "to": f"{dst_safe}/{tag}", "lecture_tag": tag})
        # 若源目录已空，移除空壳目录
        try:
            if src_dir.is_dir() and not any(src_dir.iterdir()):
                src_dir.rmdir()
        except OSError:
            pass
    return {
        "source": src_safe,
        "target": dst_safe,
        "moved_count": len(moved),
        "moved": moved,
        "next_no": _next_lecture_no(dst_dir),
    }


def detect_vault_lecture_dir(media_path: Path, root: Path | None = None) -> tuple[Path, str, int | None] | None:
    """若媒体文件已位于 data/<课程>/<讲次>/ 内，返回 (讲次目录, 课程名, 讲次号) 以原地运行。"""
    try:
        base = (root or vault_root()).resolve()
        mp = media_path.expanduser().resolve()
        rel = mp.parent.relative_to(base)
    except (OSError, ValueError):
        return None
    parts = rel.parts
    if len(parts) == 2 and parts[0] not in _RESERVED_DIRS and not parts[0].startswith("."):
        no = int(parts[1]) if parts[1].isdigit() else None
        return mp.parent, parts[0], no
    if len(parts) == 1 and parts[0] not in _RESERVED_DIRS and not parts[0].startswith("."):
        return mp.parent, parts[0], None
    return None


def _find_video(d: Path) -> Path | None:
    if (d / _LINK_FILE).is_file():
        return _source(_load_json(d / _LINK_FILE).get("video"), _VIDEO_EXTS)
    for ext in _VIDEO_EXTS:
        for cand in sorted(d.glob(f"*{ext}")):
            if cand.name.endswith(".part" + ext):
                continue
            try:
                if cand.is_file() and cand.stat().st_size > 0:
                    return cand
            except OSError:
                continue
    return None


def find_built_pdf(work: Path, *, parent_date_hint: str | None = None) -> Path | None:
    """查找讲义目录内已编译的 PDF：优先按日期命名的 build/YYYY-MM-DD*.pdf，向下兼容 build/notes.pdf 与 notes.pdf。"""
    build_dir = work / "build"
    if build_dir.is_dir():
        hints = [work.name, parent_date_hint or ""]
        for h in hints:
            if h and is_date_lecture_name(h):
                cand = build_dir / f"{h}.pdf"
                if cand.is_file():
                    return cand
        date_pdfs = [
            p for p in build_dir.glob("*.pdf")
            if p.is_file() and is_date_lecture_name(p.stem)
        ]
        if date_pdfs:
            date_pdfs.sort(key=lambda p: p.stat().st_mtime, reverse=True)
            return date_pdfs[0]
        legacy = build_dir / "notes.pdf"
        if legacy.is_file():
            return legacy
    root_legacy = work / "notes.pdf"
    if root_legacy.is_file():
        return root_legacy
    return None


def pdf_download_name(
    course: str | None,
    work_dir: Path | None,
    pdf_path: Path | None = None,
    title: str | None = None,
) -> str:
    """构造按日期命名的 PDF 下载文件名：<课程名>_<日期>.pdf。"""
    date_tag = ""
    if pdf_path is not None and is_date_lecture_name(pdf_path.stem):
        date_tag = pdf_path.stem
    elif work_dir is not None and is_date_lecture_name(work_dir.name):
        date_tag = work_dir.name
    elif work_dir is not None and work_dir.name == AUDIO_NOTES_DIR and is_date_lecture_name(work_dir.parent.name):
        date_tag = work_dir.parent.name
    if not date_tag:
        date_tag = resolve_lecture_date(title)
    c = str(course or "").strip()
    if c:
        return f"{c}_{date_tag}.pdf"
    t = str(title or "").strip()
    if t:
        return f"{t}.pdf" if date_tag in t else f"{t}_{date_tag}.pdf"
    return f"{date_tag}.pdf"


def _full_notes_pdf(d: Path) -> Path | None:
    if (d / _LINK_FILE).is_file():
        return _source(_load_json(d / _LINK_FILE).get("pdf"), (".pdf",))
    built = find_built_pdf(d)
    cloud = d / "cloud.pdf"
    return built or (cloud if cloud.is_file() and not _audio_notes_pdf(d) else None)


def _audio_notes_pdf(d: Path) -> Path | None:
    pdf = find_built_pdf(d / AUDIO_NOTES_DIR, parent_date_hint=d.name)
    if pdf is not None and pdf.resolve().is_relative_to(d.resolve()):
        return pdf
    return None


def writing_failed(d: Path, *, include_layout: bool = True) -> bool:
    if (d / ".writing-incomplete").exists() or (include_layout and (d / "build/.quality-failed").exists()):
        return True
    tex = d / "notes.tex"
    if not tex.is_file():
        return False
    try:
        src = tex.read_text("utf8", errors="replace")
    except OSError:
        return True
    return ("% L2T_SECTION_FALLBACK" in src or "本节没有可排的内容" in src
            or any(part.count(r"\begin{quote}") >= 30 for part in src.split(r"\section{")))


def _find_pdf(d: Path, *, audio_only: bool = False) -> Path | None:
    return _audio_notes_pdf(d) if audio_only else _full_notes_pdf(d) or _audio_notes_pdf(d)


def lecture_content_dir(d: Path, *, audio_only: bool = False) -> Path:
    """优先使用高密度讲义。仅语音是唯一成稿时，用它的结构化内容。"""
    if audio_only or (_full_notes_pdf(d) is None and _audio_notes_pdf(d) is not None):
        return d / AUDIO_NOTES_DIR
    return d


def _encode_id(rel_posix: str) -> str:
    return rel_posix.replace("/", "__")


_JSON_META_CACHE: dict[str, tuple[int, int, Any]] = {}


def _load_json(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, dict) else {}
    except (OSError, json.JSONDecodeError):
        return {}


def _cached_boards_count(path: Path) -> int:
    try:
        st = path.stat()
    except OSError:
        return 0
    key = f"boards:{path}"
    hit = _JSON_META_CACHE.get(key)
    if hit and hit[0] == st.st_mtime_ns and hit[1] == st.st_size:
        return int(hit[2])
    doc = _load_json(path)
    cnt = len(doc.get("boards") or [])
    _JSON_META_CACHE[key] = (st.st_mtime_ns, st.st_size, cnt)
    return cnt


def _cached_healthy(path: Path) -> Any:
    try:
        st = path.stat()
    except OSError:
        return None
    key = f"qr:{path}"
    hit = _JSON_META_CACHE.get(key)
    if hit and hit[0] == st.st_mtime_ns and hit[1] == st.st_size:
        return hit[2]
    doc = _load_json(path)
    val = doc.get("healthy") if doc else None
    _JSON_META_CACHE[key] = (st.st_mtime_ns, st.st_size, val)
    return val


def _cached_review_warnings(path: Path) -> int:
    try:
        st = path.stat()
    except OSError:
        return 0
    key = f"revann:{path}"
    hit = _JSON_META_CACHE.get(key)
    if hit and hit[0] == st.st_mtime_ns and hit[1] == st.st_size:
        return int(hit[2])
    doc = _load_json(path)
    try:
        cnt = int(doc.get("count") or 0) if doc else 0
    except (TypeError, ValueError):
        cnt = 0
    cnt = max(0, cnt)
    _JSON_META_CACHE[key] = (st.st_mtime_ns, st.st_size, cnt)
    return cnt


def list_lectures(root: Path | None = None, *, course_name: str | None = None) -> list[dict[str, Any]]:
    """扫描 Vault 目录下 1–2 层深度的所有讲次目录，返回结构化摘要列表。

    传入 ``course_name`` 时仅扫描该门课程目录（避免重复扫描全部课程的数十个子目录）。
    """
    base = (root or vault_root()).resolve()
    if not base.is_dir():
        return []

    found: list[Path] = []
    if course_name:
        target = base / course_name
        if target.is_dir() and not target.name.startswith(".") and target.name != "test":
            if _is_lecture_dir(target):
                found.append(target)
            else:
                for sub in sorted(target.iterdir(), key=lambda p: _natural_key(p.name)):
                    if _is_lecture_dir(sub):
                        found.append(sub)
    else:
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
            if parts[0] == _LINK_GROUP:
                course = parts[0]
                course_id = "vault-linked"
            else:
                course = f"课程 {parts[0]}" if parts[0].isdigit() else parts[0]
                course_id = f"vault-{parts[0]}"
        else:
            course = "单讲目录"
            course_id = "vault-single"
        label = f"第 {parts[-1]} 讲" if parts[-1].isdigit() else parts[-1]
        linked = _load_json(d / _LINK_FILE)
        vid = _find_video(d)
        full_pdf = _full_notes_pdf(d)
        audio_pdf = _audio_notes_pdf(d)
        pdf = full_pdf or audio_pdf
        content = d / AUDIO_NOTES_DIR if audio_pdf and not full_pdf else d
        n_boards = _cached_boards_count(content / "boards.json")
        healthy = _cached_healthy(content / "quality_report.json")
        review_warnings = _cached_review_warnings(content / ".review_annotated.json") if pdf else 0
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
            "has_tex": (d / "notes.tex").is_file(),
            "cloud_copy": pdf == d / "cloud.pdf",
            "writing_failed": writing_failed(content) or (content / ".publication-pending").exists(),
            "has_full_pdf": full_pdf is not None,
            "has_audio_pdf": audio_pdf is not None,
            "pdf_kb": round(pdf.stat().st_size / 1024, 1) if pdf else 0.0,
            "has_fuse": (content / "fuse.json").is_file(),
            "n_boards": n_boards,
            "healthy": healthy,
            "review_warnings": review_warnings,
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
        fuse = _load_json(lecture_content_dir(ldir) / "fuse.json") if ldir else {}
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
        fuse = _load_json(lecture_content_dir(ldir) / "fuse.json")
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

    def _valid(rel: str) -> Path | None:
        if not rel or rel.startswith("/") or ".." in Path(rel).parts:
            return None
        target = (base / rel).resolve()
        try:
            target.relative_to(base)
        except ValueError:
            return None
        return target if _is_lecture_dir(target) else None

    # 1. 快路径：标准 "__" → "/"（覆盖绝大多数不含双下划线的目录名）
    hit = _valid(lid.replace("__", "/"))
    if hit is not None:
        return hit

    # 2. 兜底：课程名以 "_" 结尾（如 foo_ + "__" + 1 -> foo___1）或含 "__" 时，
    #    左贪婪 replace("__", "/") 会错切，改按右切分及实际目录回退匹配。
    if "__" in lid:
        course_part, lec_part = lid.rsplit("__", 1)
        hit = _valid(f"{course_part}/{lec_part}")
        if hit is not None:
            return hit

    if base.is_dir():
        for child in base.iterdir():
            if not child.is_dir() or child.name.startswith("."):
                continue
            if _encode_id(child.name) == lid and _is_lecture_dir(child):
                return child.resolve()
            if lid.startswith(child.name + "__"):
                rest = lid[len(child.name) + 2:]
                sub = child / rest
                if sub.is_dir() and _is_lecture_dir(sub):
                    return sub.resolve()
    return None


def build_vault_reader_payload(lid: str, root: Path | None = None, *,
                               audio_only: bool = False) -> dict[str, Any] | None:
    """返回与 /api/jobs/{id}/reader 完全同构的交互式联动载荷。"""
    d = resolve_lecture_dir(lid, root)
    if d is None or (audio_only and _audio_notes_pdf(d) is None):
        return None
    base = (root or vault_root()).resolve()
    content = lecture_content_dir(d, audio_only=audio_only)
    payload = readermod.build_reader_payload(content, lid)
    variant = "?variant=audio" if audio_only else ""
    # 重写资源前缀为 /api/vault/lectures/{lid}/...
    prefix_old = f"/api/jobs/{lid}/asset/"
    prefix_new = f"/api/vault/lectures/{quote(lid)}/asset/"
    for sec in payload.get("sections") or []:
        for it in sec.get("items") or []:
            u = it.get("image_url") or ""
            if u.startswith(prefix_old):
                it["image_url"] = prefix_new + u[len(prefix_old):] + variant
    for b in payload.get("boards") or []:
        u = b.get("image_url") or ""
        if u.startswith(prefix_old):
            b["image_url"] = prefix_new + u[len(prefix_old):] + variant

    vid = _find_video(d)
    pdf = _find_pdf(d, audio_only=audio_only)
    try:
        rel = d.relative_to(base).as_posix()
    except ValueError:
        rel = lid.replace("__", "/")
    if pdf == d / "cloud.pdf":
        payload["page_times"] = _load_json(d / "cloud_index.json").get("pages", [])
    payload["source"] = "vault"
    payload["title"] = _load_json(d / _LINK_FILE).get("title") or f"本地讲义 · {rel}"
    payload["has_video"] = vid is not None
    payload["video_name"] = vid.name if vid else ""
    payload["video_ready"] = is_media_cached_or_native(vid) if vid else False
    payload["media_url"] = f"/api/vault/lectures/{quote(lid)}/media" if vid else ""
    payload["prepare_media_url"] = f"/api/vault/lectures/{quote(lid)}/prepare-media" if vid else ""
    payload["has_pdf"] = pdf is not None
    if content != d:
        payload["title"] += "（仅语音讲义）"
    payload["pdf_url"] = f"/api/vault/lectures/{quote(lid)}/pdf{variant}" if pdf else ""
    return payload
