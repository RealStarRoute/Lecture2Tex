# -*- coding: utf-8 -*-
"""北大教学网课堂实录流下载器（MP4 直下 / HLS m3u8 无损转封装）+ 自动入队生成讲义。"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any

import requests

from . import config as cfgmod
from . import pipeline, pku_sync, transcribe, vault

_LOCK = threading.Lock()
# 内存中的下载任务状态：key = f"{pku_course_id}:{video_id}"
_TASKS: dict[str, dict[str, Any]] = {}


def get_downloads_snapshot() -> dict[str, dict[str, Any]]:
    with _LOCK:
        return {k: dict(v) for k, v in _TASKS.items()}


def _update_task(key: str, **fields: Any) -> dict[str, Any]:
    with _LOCK:
        cur = _TASKS.setdefault(key, {"key": key, "status": "queued", "progress": 0.0, "msg": ""})
        cur.update(fields)
        cur["updated_at"] = round(time.time(), 1)
        return dict(cur)


def _allocate_lecture_dir(course_name: str, video_id: str) -> tuple[Path, int]:
    """为课程分配讲次目录：若已绑定过该 video_id 则复用，否则按 1,2,3... 顺延分配。"""
    cdir = vault.vault_root() / course_name
    cdir.mkdir(parents=True, exist_ok=True)
    max_no = 0
    for child in sorted(cdir.iterdir()):
        if not child.is_dir() or not child.name.isdigit():
            continue
        no = int(child.name)
        max_no = max(max_no, no)
        meta_p = child / "pku_meta.json"
        if meta_p.is_file():
            try:
                m = json.loads(meta_p.read_text(encoding="utf-8", errors="replace"))
                if str(m.get("video_id") or "") == video_id:
                    return child, no
            except Exception:
                pass
    next_no = max_no + 1
    ldir = cdir / str(next_no)
    ldir.mkdir(parents=True, exist_ok=True)
    return ldir, next_no


def _download_mp4(url: str, dest: Path, jwt: str, key: str) -> None:
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126.0 Safari/537.36",
        "Referer": "https://onlineroomse.pku.edu.cn/",
    }
    if jwt:
        headers["Authorization"] = f"Bearer {jwt}"
    tmp = dest.with_suffix(".mp4.part")
    with requests.get(url, headers=headers, stream=True, timeout=(20, 60),
                      proxies={"http": None, "https": None}) as resp:
        resp.raise_for_status()
        total = int(resp.headers.get("Content-Length") or "0")
        got = 0
        last_report = 0.0
        with tmp.open("wb") as f:
            for chunk in resp.iter_content(chunk_size=512 * 1024):
                if not chunk:
                    continue
                f.write(chunk)
                got += len(chunk)
                now = time.time()
                if now - last_report >= 0.4:
                    pct = min(0.99, got / total) if total > 0 else 0.35
                    mb = got / (1024 * 1024)
                    tot_mb = total / (1024 * 1024) if total > 0 else 0
                    msg = f"正在下载教学网视频 {mb:.1f} / {tot_mb:.1f} MB" if tot_mb else f"正在下载教学网视频 {mb:.1f} MB"
                    _update_task(key, status="downloading", progress=round(pct, 3), msg=msg)
                    last_report = now
    if dest.exists():
        dest.unlink()
    tmp.replace(dest)


def _parse_hms(s: str) -> float:
    parts = s.strip().split(":")
    if len(parts) != 3:
        return 0.0
    try:
        return int(parts[0]) * 3600 + int(parts[1]) * 60 + float(parts[2])
    except ValueError:
        return 0.0


def _build_ffmpeg_hls_cmd(url: str, dest_tmp: Path, jwt: str) -> tuple[list[str], dict[str, str] | None]:
    """构造 FFmpeg 拉取 HLS (.m3u8) 的命令：
    - 优先本机 ffmpeg，Windows 无本机版则自动走 WSL ffmpeg；
    - 自动清掉校内直连的 http_proxy/https_proxy 环境变量，同时白名单保留 httpproxy/data 以防回退。
    """
    hdr = "Referer: https://onlineroomse.pku.edu.cn/\r\n"
    if jwt:
        hdr += f"Authorization: Bearer {jwt}\r\n"
    common_args = [
        "-nostdin", "-y", "-v", "info", "-stats",
        "-protocol_whitelist", "file,http,https,httpproxy,tcp,tls,crypto,data",
        "-allowed_extensions", "ALL",
        "-headers", hdr,
        "-i", url,
        "-c", "copy", "-bsf:a", "aac_adtstoasc",
    ]
    clean_env = {
        k: v for k, v in os.environ.items()
        if k.lower() not in ("http_proxy", "https_proxy", "all_proxy")
    }
    ffmpeg = transcribe._find_ffmpeg()
    if Path(ffmpeg).is_file() or shutil.which(ffmpeg):
        return [ffmpeg, *common_args, str(dest_tmp)], clean_env

    if os.name == "nt":
        prefix = pipeline._wsl_prefix(cfgmod.ROOT.parent)
        if prefix and not pipeline._wsl_unavailable(prefix):
            wsl_out = pipeline._wsl_path(dest_tmp, prefix)
            import shlex
            args_q = " ".join(shlex.quote(a) for a in [*common_args, wsl_out])
            bash_cmd = (
                'unset http_proxy https_proxy HTTP_PROXY HTTPS_PROXY all_proxy ALL_PROXY; '
                'FF="$(command -v ffmpeg || true)"; '
                '[ -x "$FF" ] || FF="$HOME/.local/bin/ffmpeg"; '
                '[ -x "$FF" ] || FF="$HOME/bin/ffmpeg"; '
                '[ -x "$FF" ] || { echo "NO_WSL_FFMPEG" >&2; exit 127; }; '
                f'exec "$FF" {args_q}'
            )
            return [*prefix, "bash", "-lc", bash_cmd], clean_env

    raise RuntimeError("未找到 ffmpeg（本机及 WSL 均未安装），无法下载 HLS (.m3u8) 课堂实录")


def _download_hls_ffmpeg(url: str, dest: Path, jwt: str, key: str) -> None:
    tmp = dest.with_suffix(".part.mp4")
    cmd, proc_env = _build_ffmpeg_hls_cmd(url, tmp, jwt)
    _update_task(key, status="downloading", progress=0.08, msg="正在用 FFmpeg 无损拉取 HLS 课堂实录…")
    proc = subprocess.Popen(
        cmd,
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=proc_env,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    tail_lines: list[str] = []
    total_dur = 0.0
    last_report = 0.0
    assert proc.stderr is not None
    # FFmpeg 进度用 \r 刷新，逐字符或按行读取更新真实进度条
    buf = ""
    while True:
        ch = proc.stderr.read(256)
        if not ch:
            break
        buf += ch
        parts = re.split(r"[\r\n]+", buf)
        buf = parts.pop()
        for line in parts:
            s = line.strip()
            if not s:
                continue
            tail_lines.append(s)
            if len(tail_lines) > 40:
                del tail_lines[:20]
            if total_dur <= 0:
                dm = re.search(r"Duration:\s*(\d+:\d+:\d+(?:\.\d+)?)", s)
                if dm:
                    total_dur = _parse_hms(dm.group(1))
            tm = re.search(r"time=(\d+:\d+:\d+(?:\.\d+)?)", s)
            if tm:
                now = time.time()
                if now - last_report >= 0.8:
                    cur_t = _parse_hms(tm.group(1))
                    pct = min(0.98, max(0.1, cur_t / total_dur)) if total_dur > 0 else 0.45
                    cur_min = int(cur_t // 60)
                    tot_min = int(total_dur // 60) if total_dur > 0 else 0
                    msg = f"正在拉取课堂实录 {cur_min} / {tot_min} 分钟…" if tot_min else f"正在拉取课堂实录（已下 {cur_min} 分钟）…"
                    _update_task(key, status="downloading", progress=round(pct, 3), msg=msg)
                    last_report = now

    proc.wait(timeout=1800)
    if proc.returncode != 0 or not tmp.is_file() or tmp.stat().st_size < 1024:
        err_tail = "\n".join(tail_lines[-8:])
        raise RuntimeError(f"FFmpeg 拉流失败：{err_tail[-320:]}")
    if dest.exists():
        dest.unlink()
    tmp.replace(dest)


def start_stream_download_and_enqueue(
    *,
    pku_course_id: str,
    video_id: str,
    title: str,
    date: str,
    teacher: str,
    play_url: str,
    stream_url: str,
    jwt: str,
    is_hls: bool,
    enqueue_fn,
) -> dict[str, Any]:
    """后台下载教学网视频流到 data/<课程名>/<讲次>/ 并自动调用 enqueue_fn 入队生成讲义。"""
    key = f"{pku_course_id}:{video_id}"
    with _LOCK:
        prev = _TASKS.get(key)
        if prev and prev.get("status") in ("downloading", "enqueued"):
            return dict(prev)

    rec = pku_sync.load_course_record(pku_course_id)
    course_name = rec.get("local_course") or pku_sync.clean_course_name(rec.get("raw_name") or pku_course_id)
    ldir, lec_no = _allocate_lecture_dir(course_name, video_id)
    video_path = ldir / f"{lec_no}.mp4"
    vault_lid = f"{course_name}__{lec_no}"

    # 写入绑定元数据
    (ldir / "pku_meta.json").write_text(
        json.dumps({
            "pku_course_id": pku_course_id,
            "video_id": video_id,
            "title": title,
            "date": date,
            "teacher": teacher,
            "play_url": play_url,
            "lecture_no": lec_no,
            "synced_at": round(time.time(), 1),
        }, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    pku_sync.bind_video_to_lecture(pku_course_id, video_id, vault_lid)

    state = _update_task(
        key,
        status="downloading",
        progress=0.05,
        msg="准备下载教学网课堂实录…",
        vault_lecture_id=vault_lid,
        video_path=str(video_path),
        job_id="",
        error="",
    )

    def _worker():
        try:
            # 若本地已有完整视频文件（>1MB）直接复用，避免重复下载
            if not (video_path.is_file() and video_path.stat().st_size > 1024 * 1024):
                if is_hls or re.search(r"\.m3u8(?:$|\?)", stream_url, re.I):
                    _download_hls_ffmpeg(stream_url, video_path, jwt, key)
                else:
                    _download_mp4(stream_url, video_path, jwt, key)
            _update_task(key, status="enqueued", progress=1.0, msg="视频已就绪，已加入讲义生成队列")
            job_id = enqueue_fn(
                media_path=cfgmod.project_reference(video_path),
                title=f"{course_name} · 第 {lec_no} 讲" + (f"（{title}）" if title else ""),
                category=course_name,
            )
            pku_sync.bind_video_to_lecture(pku_course_id, video_id, vault_lid, job_id=job_id)
            _update_task(key, status="enqueued", progress=1.0, job_id=job_id, msg="正在生成讲义 PDF…")
        except Exception as exc:
            _update_task(key, status="error", error=str(exc), msg=f"下载失败：{exc}")

    t = threading.Thread(target=_worker, name=f"pku-dl-{video_id[:8]}", daemon=True)
    t.start()
    return state
