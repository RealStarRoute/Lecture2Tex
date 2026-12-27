# -*- coding: utf-8 -*-
"""北大教学网课堂实录流下载器（MP4 直下 / HLS m3u8 无损转封装）+ 自动入队生成讲义。"""
from __future__ import annotations

import base64
import concurrent.futures
import inspect
import json
import os
import re
import shlex
import shutil
import subprocess
import threading
import time
import urllib.parse
from pathlib import Path
from typing import Any

import requests
from requests.adapters import HTTPAdapter

from . import config as cfgmod
from . import pipeline, pku_sync, transcribe, vault

_LOCK = threading.Lock()
_REMUX_LOCK = threading.Lock()
# 内存中的下载任务状态：key = f"{pku_course_id}:{video_id}"
_TASKS: dict[str, dict[str, Any]] = {}


def get_downloads_snapshot() -> dict[str, dict[str, Any]]:
    with _LOCK:
        return {k: dict(v) for k, v in _TASKS.items()}


def clear_stale_enqueued(key: str, active_job_ids: set[str] | None = None) -> None:
    """若上次已入队的后台任务已结束（失败/取消/被删），清理占位状态以允许用户重试。"""
    with _LOCK:
        cur = _TASKS.get(key)
        if not cur or cur.get("status") != "enqueued":
            return
        jid = str(cur.get("job_id") or "")
        if not jid or (active_job_ids is not None and jid not in active_job_ids):
            _TASKS.pop(key, None)


def _update_task(key: str, **fields: Any) -> dict[str, Any]:
    with _LOCK:
        cur = _TASKS.setdefault(key, {"key": key, "status": "queued", "progress": 0.0, "msg": ""})
        cur.update(fields)
        cur["updated_at"] = round(time.time(), 1)
        return dict(cur)


def _allocate_lecture_dir(
    course_name: str,
    video_id: str,
    *,
    date: str = "",
    title: str = "",
    course_id: str = "",
    previous_ids: tuple[str, ...] = (),
) -> tuple[Path, str]:
    """为课程分配讲次目录：
    1. 只复用同课程、同实录 ID 的目录，标题相同不能证明视频相同；
    2. 若实录带日期（YYYY-MM-DD），优先按日期命名目录（同日冲突自动顺延 _2/_3），与磁磁盘日期排序一致；
    3. 否则按 1, 2, 3... 顺延分配。
    """
    cdir = vault.vault_root() / course_name
    cdir.mkdir(parents=True, exist_ok=True)
    max_no = 0
    clean_title = str(title or "").strip()
    date_tag = vault.extract_date_from_name(str(date or "")) or vault.extract_date_from_name(clean_title)

    for child in sorted(cdir.iterdir()):
        if not child.is_dir() or child.name.startswith("."):
            continue
        if child.name.isdigit():
            max_no = max(max_no, int(child.name))
        meta_p = child / "pku_meta.json"
        if meta_p.is_file():
            try:
                m = json.loads(meta_p.read_text(encoding="utf-8", errors="replace"))
                if (
                    video_id and str(m.get("video_id") or "") in (video_id, *previous_ids)
                    and (not course_id or not m.get("pku_course_id") or m["pku_course_id"] == course_id)
                ):
                    return child, child.name
            except Exception:
                pass

    if date_tag:
        seq = 1
        while True:
            tag = date_tag if seq == 1 else f"{date_tag}_{seq}"
            ldir = cdir / tag
            try:
                ldir.mkdir()
                return ldir, tag
            except FileExistsError:
                seq += 1

    next_no = max_no + 1
    while True:
        tag = str(next_no)
        ldir = cdir / tag
        try:
            ldir.mkdir()
            return ldir, tag
        except FileExistsError:
            next_no += 1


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


def _build_local_remux_cmd(local_m3u8: Path, dest_tmp: Path, *, use_aac_bsf: bool = True) -> list[str]:
    """构造纯本地（无网络）FFmpeg AES-128 解密 + MP4 无损封装命令。"""
    common_args = [
        "-nostdin", "-y", "-v", "warning",
        "-protocol_whitelist", "file,crypto,data",
        "-allowed_extensions", "ALL",
    ]
    out_args = ["-c", "copy", "-movflags", "+faststart"]
    if use_aac_bsf:
        out_args = ["-c", "copy", "-bsf:a", "aac_adtstoasc", "-movflags", "+faststart"]

    ffmpeg = transcribe._find_ffmpeg()
    if Path(ffmpeg).is_file() or shutil.which(ffmpeg):
        return [ffmpeg, *common_args, "-i", str(local_m3u8), *out_args, str(dest_tmp)]

    if os.name == "nt" and os.environ.get("L2T_RUNTIME", "").strip().lower() == "wsl":
        prefix = pipeline._wsl_prefix(cfgmod.ROOT.parent)
        if prefix and not pipeline._wsl_unavailable(prefix):
            wsl_in = pipeline._wsl_path(local_m3u8, prefix)
            wsl_out = pipeline._wsl_path(dest_tmp, prefix)
            # 先在 WSL 原生 /tmp（ext4/tmpfs，无 9P 跨盘延迟）完成解密与 faststart 二次重排，
            # 最后一次性搬运回 Windows 盘，将 500MB+ 视频封装耗时从 90–120s 压到 6–10s！
            wsl_tmp = f"/tmp/l2t_hls_remux_{os.getpid()}_{time.time_ns() % 1000000}.mp4"
            args_q = " ".join(shlex.quote(a) for a in [*common_args, "-i", wsl_in, *out_args, wsl_tmp])
            bash_cmd = (
                'FF="$(command -v ffmpeg || true)"; '
                '[ -x "$FF" ] || FF="$HOME/.local/bin/ffmpeg"; '
                '[ -x "$FF" ] || FF="$HOME/bin/ffmpeg"; '
                '[ -x "$FF" ] || { echo "NO_WSL_FFMPEG" >&2; exit 127; }; '
                f'trap \'rm -f {shlex.quote(wsl_tmp)}\' EXIT; '
                f'"$FF" {args_q} && mv -f {shlex.quote(wsl_tmp)} {shlex.quote(wsl_out)}'
            )
            return [*prefix, "bash", "-lc", bash_cmd]

    raise RuntimeError("未找到可用的 ffmpeg，无法封装 MP4")


def _lookup_prefetched_key(aes_keys: dict[str, str] | None, key_url: str, raw_uri: str) -> bytes | None:
    """从浏览器预取的 base64 AES-128 密钥表中匹配并解码。"""
    if not aes_keys:
        return None
    for cand in (key_url, raw_uri):
        b64 = aes_keys.get(cand)
        if isinstance(b64, str) and b64.strip():
            return base64.b64decode(b64)
    # 兜底按 URL path 匹配（兼容 URL 编码微小差异）
    target_path = urllib.parse.urlparse(key_url).path
    if target_path:
        for k, b64 in aes_keys.items():
            if isinstance(b64, str) and b64.strip() and urllib.parse.urlparse(k).path == target_path:
                return base64.b64decode(b64)
    return None


def _run_remux(cmd):
    # Windows 在解压后短时间内可能仍占用新程序。只重试进程启动失败，不重下视频。
    for delay in (0, .3, 1, 2):
        if delay:
            time.sleep(delay)
        try:
            return subprocess.run(
                cmd, capture_output=True, text=True, encoding="utf-8", errors="replace",
                timeout=300, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except PermissionError as exc:
            if delay == 2:
                raise RuntimeError(
                    f"系统拒绝启动视频封装工具 {cmd[0]}。请检查安全软件拦截记录和当前用户的读取、执行权限。"
                ) from exc


def _download_hls_ffmpeg(
    url: str,
    dest: Path,
    jwt: str,
    key: str,
    *,
    aes_keys: dict[str, str] | None = None,
    playlist_text: str = "",
    playlist_base_url: str = "",
    key_prefetch_error: str = "",
) -> None:
    """在宿主机 Python 内 12 线程并发下载 HLS 全部分片（密钥优先复用浏览器预取的 16B AES-128 密钥，
    绕过 harpocrates 401 鉴权与 WSL 校园网不通限制），下载完毕后调用本地/WSL FFmpeg 纯本地离线解密并无损转封装为 MP4。
    """
    headers = {
        "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 Chrome/126.0 Safari/537.36",
        "Referer": "https://onlineroomse.pku.edu.cn/",
    }
    auth_headers = dict(headers)
    if jwt:
        auth_headers["Authorization"] = f"Bearer {jwt}"

    sess = requests.Session()
    sess.trust_env = False  # 校园网直连，彻底忽略系统代理
    adapter = HTTPAdapter(pool_connections=16, pool_maxsize=16)
    sess.mount("http://", adapter)
    sess.mount("https://", adapter)

    _update_task(key, status="downloading", progress=0.03, msg="正在解析课堂实录分片清单…")
    pl_text = (playlist_text or "").strip()
    base_url = (playlist_base_url or url).strip()

    if not pl_text or "#EXT-X-STREAM-INF" in pl_text:
        if not pl_text:
            r_pl = sess.get(url, headers=auth_headers, timeout=(15, 30))
            r_pl.raise_for_status()
            pl_text = r_pl.text
            base_url = r_pl.url
        # 处理 Master Playlist（若包含子播放列表则自动选最高码率/末尾子列表）
        if "#EXT-X-STREAM-INF" in pl_text:
            sub_urls = [
                urllib.parse.urljoin(base_url, ln.strip())
                for ln in pl_text.splitlines()
                if ln.strip() and not ln.strip().startswith("#")
            ]
            if sub_urls:
                r_sub = sess.get(sub_urls[-1], headers=auth_headers, timeout=(15, 30))
                r_sub.raise_for_status()
                pl_text = r_sub.text
                base_url = r_sub.url

    # 创建同盘临时目录存放分片与密钥（方便 WSL 直接通过 /mnt/d/... 零拷贝读取）
    stage_dir = dest.parent / f".hls_tmp_{os.getpid()}_{int(time.time() * 1000) % 100000}"
    stage_dir.mkdir(parents=True, exist_ok=True)
    tmp_mp4 = dest.with_suffix(".part.mp4")

    try:
        # 解析播放列表：优先写入浏览器预取的 AES-128 密钥，收集所有分片 URL
        key_cache: dict[str, str] = {}
        segments: list[tuple[int, str, Path]] = []
        local_lines: list[str] = []

        for raw_ln in pl_text.splitlines():
            ln = raw_ln.strip()
            if not ln:
                continue
            if ln.startswith("#EXT-X-KEY"):
                uri_m = re.search(r'URI="([^"]+)"', ln)
                if uri_m and not re.search(r"METHOD=NONE\b", ln, re.I):
                    raw_uri = uri_m.group(1)
                    key_url = urllib.parse.urljoin(base_url, raw_uri)
                    if key_url not in key_cache:
                        key_bytes = _lookup_prefetched_key(aes_keys, key_url, raw_uri)
                        if key_bytes is None:
                            rk = sess.get(key_url, headers=auth_headers, timeout=(15, 30))
                            if rk.status_code != 200 and jwt:
                                rk = sess.get(key_url, headers=headers, timeout=(15, 30))
                            if rk.status_code in (401, 403):
                                detail = f"（浏览器预取错误：{key_prefetch_error}）" if key_prefetch_error else ""
                                raise RuntimeError(
                                    f"获取加密密钥失败（HTTP {rk.status_code}），请先点击「观看原视频」刷新登录态后重试{detail}"
                                )
                            rk.raise_for_status()
                            key_bytes = rk.content
                        if not key_bytes:
                            raise RuntimeError(f"HLS AES-128 密钥内容为空：{key_url}")
                        kname = f"key_{len(key_cache)}.bin"
                        (stage_dir / kname).write_bytes(key_bytes)
                        key_cache[key_url] = kname
                    ln = ln[:uri_m.start(1)] + key_cache[key_url] + ln[uri_m.end(1):]
                local_lines.append(ln)
            elif ln.startswith("#"):
                local_lines.append(ln)
            else:
                seg_idx = len(segments)
                seg_name = f"seg_{seg_idx:05d}.ts"
                seg_url = urllib.parse.urljoin(base_url, ln)
                segments.append((seg_idx, seg_url, stage_dir / seg_name))
                local_lines.append(seg_name)

        if not segments:
            raise RuntimeError("播放列表中未找到有效视频分片")

        local_m3u8 = stage_dir / "local.m3u8"
        local_m3u8.write_text("\n".join(local_lines) + "\n", encoding="utf-8")

        total = len(segments)
        done_cnt = 0
        done_bytes = 0
        cnt_lock = threading.Lock()
        last_report = 0.0

        def _fetch_seg(item: tuple[int, str, Path]) -> None:
            nonlocal done_cnt, done_bytes, last_report
            _, s_url, s_path = item
            last_err: Exception | None = None
            for attempt in range(3):
                try:
                    rs = sess.get(s_url, headers=headers, timeout=(15, 45))
                    if rs.status_code in (401, 403) and jwt:
                        rs = sess.get(s_url, headers=auth_headers, timeout=(15, 45))
                    rs.raise_for_status()
                    s_path.write_bytes(rs.content)
                    nbytes = len(rs.content)
                    with cnt_lock:
                        done_cnt += 1
                        done_bytes += nbytes
                        now = time.time()
                        if now - last_report >= 0.4 or done_cnt == total:
                            pct = 0.05 + 0.85 * (done_cnt / total)
                            mb = done_bytes / (1024 * 1024)
                            _update_task(
                                key,
                                status="downloading",
                                progress=round(pct, 3),
                                msg=f"高速下载课堂实录 {done_cnt}/{total} 分片（{mb:.1f} MB）",
                            )
                            last_report = now
                    return
                except Exception as exc:
                    last_err = exc
                    time.sleep(0.5 * (attempt + 1))
            raise RuntimeError(f"分片下载失败 ({s_url[:60]}): {last_err}")

        _update_task(key, status="downloading", progress=0.05, msg=f"开始并发下载 {total} 个视频分片…")
        from . import ondemand
        with concurrent.futures.ThreadPoolExecutor(max_workers=1) as tools, \
                concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
            media = tools.submit(ondemand.ensure, "media")
            futs = [pool.submit(_fetch_seg, it) for it in segments]
            for fut in concurrent.futures.as_completed(futs):
                fut.result()
            if not media.done():
                _update_task(key, phase="media", progress=0.93, msg="正在安装视频工具…")
            media.result()

        _update_task(key, phase="remux", progress=0.94, msg="等待本地封装 MP4…")
        last_err_text = ""
        remux_ok = False
        with _REMUX_LOCK:
            _update_task(key, status="downloading", progress=0.95, msg="正在本地解密封装 MP4…")
            for use_bsf in (True, False):
                cmd = _build_local_remux_cmd(local_m3u8, tmp_mp4, use_aac_bsf=use_bsf)
                res = _run_remux(cmd)
                if res.returncode == 0 and tmp_mp4.is_file() and tmp_mp4.stat().st_size >= 1024:
                    remux_ok = True
                    break
                last_err_text = (res.stderr or res.stdout or "封装失败").strip()
                try:
                    tmp_mp4.unlink(missing_ok=True)
                except OSError:
                    pass
        if not remux_ok:
            raise RuntimeError(f"本地封装 MP4 失败：{last_err_text[-300:]}")
        if dest.exists():
            dest.unlink()
        tmp_mp4.replace(dest)
    finally:
        sess.close()
        shutil.rmtree(stage_dir, ignore_errors=True)
        try:
            tmp_mp4.unlink(missing_ok=True)
        except OSError:
            pass


def enqueue_bound_video(cid: str, vid: str, enqueue_fn) -> dict:
    """按服务端保存的双向绑定取视频，不接收前端文件路径。"""
    key = f"{cid}:{vid}"
    rec = pku_sync.load_course_record(cid)
    video = next((v for v in rec.get("videos") or [] if pku_sync._video_key(v) == vid), {})
    lid = video.get("vault_lecture_id") or ""
    folder = vault.resolve_lecture_dir(lid)
    meta = pku_sync._read_meta(folder) if folder else {}
    if not folder or meta.get("pku_course_id") != cid or pku_sync.canonical_video_id(
            [video], meta.get("video_id")) != vid:
        raise ValueError("视频绑定已变化，请刷新课堂实录")
    path = vault._find_video(folder)
    if not path or path.resolve().parent != folder.resolve():
        raise ValueError("已下载的视频不存在，请刷新课堂实录")
    if not pku_sync.reusable_media(path, video, meta):
        raise ValueError("本地视频与实录不一致，请刷新后重新下载")
    with _LOCK:
        prev = _TASKS.get(key)
        if prev and prev.get("status") in ("downloading", "enqueued"):
            return dict(prev)
        _TASKS[key] = {"key": key, "status": "downloading", "msg": "正在复用本地视频"}
    try:
        jid = enqueue_fn(media_path=cfgmod.project_reference(path), title=video.get("title") or folder.name,
                         category=folder.parent.name, work_dir=cfgmod.project_reference(folder))
    except Exception as exc:
        _update_task(key, status="error", error=str(exc))
        raise
    state = _update_task(key, status="enqueued", job_id=jid, vault_lecture_id=lid,
                         progress=1.0, msg="已使用本地视频入队")
    pku_sync.bind_video_to_lecture(cid, vid, lid, job_id=jid)
    return state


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
    player_identity: dict | None = None,
    aes_keys: dict[str, str] | None = None,
    playlist_text: str = "",
    playlist_base_url: str = "",
    key_prefetch_error: str = "",
) -> dict[str, Any]:
    """后台下载教学网视频流到 data/<课程名>/<讲次>/ 并自动调用 enqueue_fn 入队生成讲义。"""
    key = f"{pku_course_id}:{video_id}"
    with _LOCK:
        prev = _TASKS.get(key)
        if prev and prev.get("status") in ("downloading", "enqueued"):
            return dict(prev)

    rec = pku_sync.load_course_record(pku_course_id)
    base_clean = pku_sync.clean_course_name(rec.get("clean_name") or rec.get("raw_name") or pku_course_id)
    course_teacher = pku_sync.extract_course_teacher(rec) or pku_sync.clean_teacher_name(teacher)
    course_name = pku_sync.format_local_course_name(base_clean, course_teacher)
    recording = next((v for v in rec.get("videos") or [] if v.get("video_id") == video_id), {})
    if recording:
        title = recording.get("title") or title
        date = recording.get("date") or date
        play_url = recording.get("play_url") or play_url
    player_identity = player_identity or {}
    if not isinstance(player_identity, dict):
        raise ValueError("播放器标识格式错误")
    pku_sync.verify_player(dict(title=title, date=date, play_url=play_url), player_identity)
    ldir, lec_tag = _allocate_lecture_dir(course_name, video_id, date=date, title=title,
                                          course_id=pku_course_id,
                                          previous_ids=tuple(recording.get("previous_ids") or []))
    video_path = ldir / f"{lec_tag}.mp4"
    vault_lid = f"{course_name}__{lec_tag}"
    lecture_date = vault.extract_date_from_name(str(date or "")) or vault.extract_date_from_name(str(title or "")) or ""

    # Only commit the new binding after a successful transfer.
    old = pku_sync._read_meta(ldir)
    binding = {**old,
            "pku_course_id": pku_course_id,
            "video_id": video_id,
            "title": title,
            "date": date,
            "teacher": teacher,
            "play_url": play_url,
            "lecture_date": lecture_date,
            "lecture_tag": lec_tag,
            "synced_at": round(time.time(), 1),
    }
    can_reuse = (video_path.is_file() and video_path.stat().st_size >= 1024
                 and bool(old.get("player_identity"))
                 and pku_sync.reusable_media(video_path, binding, old)
                 and old["player_identity"].get("sub_id") == player_identity.get("sub_id"))

    state = _update_task(
        key,
        status="downloading",
        phase="transfer",
        progress=0.05,
        msg="准备下载教学网课堂实录…",
        vault_lecture_id=vault_lid,
        video_path=str(video_path),
        job_id="",
        error="",
    )

    def _worker():
        try:
            # 下载完成才会从临时文件原子替换为正式文件，短视频也可以复用。
            if not can_reuse:
                if is_hls or re.search(r"\.m3u8(?:$|\?)", stream_url, re.I):
                    _download_hls_ffmpeg(
                        stream_url,
                        video_path,
                        jwt,
                        key,
                        aes_keys=aes_keys,
                        playlist_text=playlist_text,
                        playlist_base_url=playlist_base_url,
                        key_prefetch_error=key_prefetch_error,
                    )
                else:
                    _download_mp4(stream_url, video_path, jwt, key)
            binding.update(player_identity=player_identity,
                           media_fingerprint=pku_sync.media_fingerprint(video_path))
            pku_sync.cloud_sync._atomic_write_json(ldir / "pku_meta.json", binding)
            pku_sync.bind_video_to_lecture(pku_course_id, video_id, vault_lid)
            if enqueue_fn is None:
                _update_task(key, status="ready", progress=1.0, msg="视频已下载")
                return
            _update_task(key, status="downloading", progress=0.99, msg="视频已就绪，正在加入讲义生成队列…")
            lec_label = lec_tag if vault.is_date_lecture_name(lec_tag) else f"第 {lec_tag} 讲"
            job_title = f"{course_name} · {lec_label}" + (f"（{title}）" if title and lec_label not in title else "")
            enq_kwargs = {
                "media_path": cfgmod.project_reference(video_path),
                "title": job_title,
                "category": course_name,
            }
            try:
                sig = inspect.signature(enqueue_fn)
                if "work_dir" in sig.parameters or any(
                    p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
                ):
                    enq_kwargs["work_dir"] = cfgmod.project_reference(ldir)
            except (TypeError, ValueError):
                enq_kwargs["work_dir"] = cfgmod.project_reference(ldir)
            job_id = enqueue_fn(**enq_kwargs)
            pku_sync.bind_video_to_lecture(pku_course_id, video_id, vault_lid, job_id=job_id)
            _update_task(key, status="enqueued", progress=1.0, job_id=job_id, msg="正在生成讲义 PDF…")
        except Exception as exc:
            _update_task(key, status="error", error=str(exc), msg=f"下载失败：{exc}")

    t = threading.Thread(target=_worker, name=f"pku-dl-{video_id[:8]}", daemon=True)
    t.start()
    return state
