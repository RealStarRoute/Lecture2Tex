# -*- coding: utf-8 -*-
"""multipart/form-data 流式落盘：浏览器把本机视频直接传到服务器。

其余 POST 一律只收 JSON（防 CSRF），/api/upload 是唯一例外（same-origin 检查
在 server._route 里对所有请求照常生效）。请求体可能有几个 GB，不能整读进内存：
按 64 KiB 块从 handler.rfile 读，状态机逐段解析，文件内容直接写临时 .part，
收完整个 part 后原子改名；超时/断连/超限/格式错误都会删掉半截文件。
"""
from __future__ import annotations

import json
import os
import re
import shutil
import time
import socket
import threading
import urllib.parse
from pathlib import Path

from .utils import MEDIA_EXTS
from .storage import cleanup_stale_uploads

CHUNK = 64 * 1024             # 每次从 rfile 读的字节数
_HEADERS_MAX = 16 * 1024      # 单个 part 头部的长度上限
_NAME_MAX = 120               # 净化后文件名的长度上限
_SAFE_RE = re.compile(r"[^\w.\- ()\[\]（）【】\u4e00-\u9fff]+")
_CTYPE_BOUNDARY_RE = re.compile(r'boundary="?([^";,]+)"?', re.I)
_FILENAME_RE = re.compile(
    r"filename\*=(?:utf-8|UTF-8)''(?P<star>[^;\r\n]+)"
    r'|filename="(?P<q>[^"]*)"'
    r"|filename=(?P<bare>[^;\r\n]+)")


class UploadError(Exception):
    """带 HTTP 状态码的上传失败；server 直接映射成 JSON 错误响应。"""

    def __init__(self, msg: str, http_status: int = 400, offset: int | None = None):
        super().__init__(msg)
        self.http_status = http_status
        self.offset = offset


def _sanitize_filename(raw: str) -> str:
    """浏览器报上来的文件名 → 可安全落盘的名字（保留中文，扩展名白名单）。"""
    name = raw.replace("\\", "/").rsplit("/", 1)[-1].strip().strip('"')
    name = _SAFE_RE.sub("_", name).strip(" .")
    stem, ext = os.path.splitext(name)
    if not stem or ext.lower() not in MEDIA_EXTS:
        raise UploadError("不是支持的音视频格式（mp4/mkv/ts/mp3 等）")
    return stem[:_NAME_MAX].rstrip(" .") + ext.lower()


def _parse_filename(part_head: str) -> str | None:
    """从 part 头部取 filename 并净化；普通字段（无 filename）返回 None。"""
    for line in part_head.split("\r\n"):
        if not line.lower().startswith("content-disposition:"):
            continue
        m = _FILENAME_RE.search(line)
        if not m:
            return None
        raw = m.group("star") or m.group("q") or m.group("bare") or ""
        if m.group("star") is not None:
            raw = urllib.parse.unquote(raw)
        raw = raw.strip()
        if not raw:
            return None
        return _sanitize_filename(raw)
    return None


def _unique_name(dest_dir: Path, name: str) -> str:
    if not (dest_dir / name).exists():
        return name
    stem, ext = os.path.splitext(name)
    for i in range(1, 1000):
        cand = f"{stem} ({i}){ext}"
        if not (dest_dir / cand).exists():
            return cand
    raise UploadError("同名文件太多，请先清理上传目录", 409)


def _ensure_space(dest_dir: Path, need: int) -> None:
    try:
        free = shutil.disk_usage(dest_dir.parent).free
    except OSError:
        return
    if free < need + (64 << 20):
        raise UploadError("服务器磁盘空间不足", 507)


def _human(n: int) -> str:
    gb = n / (1 << 30)
    return f"{gb:g} GB" if gb >= 1 else f"{n / (1 << 20):.0f} MB"


def save_stream(handler, dest_dir: Path, max_bytes: int, final_allocator=None) -> dict:
    """解析 handler 上的一次 multipart 上传，把文件字段写进 dest_dir。

    返回 {"path", "name", "size"}；失败抛 UploadError，半截临时文件一律删除。
    调用方（server._dispatch）需已做登录与 same-origin 检查。
    """
    ctype = handler.headers.get("Content-Type") or ""
    if "multipart/form-data" not in ctype.lower():
        raise UploadError("需要 multipart/form-data 请求体", 415)
    bm = _CTYPE_BOUNDARY_RE.search(ctype)
    if not bm:
        raise UploadError("multipart 请求缺少 boundary", 400)
    boundary = bm.group(1).strip().encode("latin-1")
    first = b"--" + boundary          # 体首 boundary 没有前导 CRLF
    delim = b"\r\n--" + boundary      # 后续每个 part 的定界
    try:
        total = int(handler.headers.get("Content-Length") or "")
    except ValueError:
        raise UploadError("缺少 Content-Length（不支持分段上传）", 411)
    if total <= 0:
        raise UploadError("空请求体", 400)
    if total > max_bytes:
        raise UploadError(f"文件超过上传上限 {_human(max_bytes)}", 413)
    _ensure_space(dest_dir, total)

    dest_dir.mkdir(parents=True, exist_ok=True)
    cleanup_stale_uploads(dest_dir)
    tmp = dest_dir / f".upload-{os.getpid()}-{threading.get_ident()}.part"
    out = None
    part_name = ""          # 当前 part 净化后的文件名；空 = 非文件字段，读完丢弃
    written = 0             # 当前 part 已写盘字节数
    saved: tuple[str, int] | None = None

    try:
        buf = bytearray()
        read = 0
        state = "PREAMBLE"  # PREAMBLE → AFTER_B ⇄ HEADERS → BODY → END
        hold = len(delim) + 4   # BODY 态留在缓冲里的尾巴，防止把 boundary 写进文件

        while state != "END" and read < total:
            chunk = handler.rfile.read(min(CHUNK, total - read))
            if not chunk:
                raise UploadError("上传中断：连接提前关闭", 400)
            read += len(chunk)
            buf += chunk

            progress = True
            while progress and state != "END":
                progress = False
                if state == "PREAMBLE":
                    i = buf.find(first)
                    if i >= 0:
                        del buf[:i + len(first)]
                        state = "AFTER_B"
                        progress = True
                    elif len(buf) > len(first) + 64:
                        raise UploadError("multipart 格式错误：找不到起始 boundary", 400)
                elif state == "AFTER_B":
                    if len(buf) >= 2:
                        if buf[:2] == b"--":
                            state = "END"
                        elif buf[:2] == b"\r\n":
                            del buf[:2]
                            state = "HEADERS"
                        else:
                            raise UploadError("multipart 格式错误：boundary 后异常", 400)
                        progress = True
                elif state == "HEADERS":
                    j = buf.find(b"\r\n\r\n")
                    if j >= 0:
                        head = bytes(buf[:j]).decode("utf-8", "replace")
                        del buf[:j + 4]
                        name = _parse_filename(head)
                        if name:
                            if saved is not None:
                                raise UploadError("一次只能上传一个文件", 400)
                            part_name = name
                            out = open(tmp, "wb")   # 空文件也要有临时文件可改名
                        progress = True
                        state = "BODY"
                    elif len(buf) > _HEADERS_MAX:
                        raise UploadError("multipart 头部过长", 400)
                else:  # BODY
                    i = buf.find(delim)
                    if i >= 0 and len(buf) >= i + len(delim) + 2:
                        j = i + len(delim)
                        if buf[j:j + 2] in (b"--", b"\r\n"):
                            # 真 boundary：后面必须紧跟 --（结束）或 \r\n（下一 part）
                            data = bytes(buf[:i])
                            del buf[:j]
                            state = "AFTER_B"
                            progress = True
                        else:
                            # 文件内容里恰好嵌了 boundary 字节串：当数据写掉，继续扫
                            data = bytes(buf[:j])
                            del buf[:j]
                    elif i >= 0:
                        # 候选 boundary 后面的 2 字节还没到：先写前面的，候选留待下一块
                        data = bytes(buf[:i])
                        del buf[:i]
                    else:
                        keep = min(hold, len(buf))
                        data = bytes(buf[:len(buf) - keep])
                        del buf[:len(buf) - keep]
                    if data and part_name:
                        out.write(data)
                        written += len(data)
                        if written > max_bytes:
                            raise UploadError(
                                f"文件超过上传上限 {_human(max_bytes)}", 413)
                    if state == "AFTER_B" and part_name:
                        out.close()
                        out = None
                        saved = (part_name, written)
                        part_name, written = "", 0

        if state != "END":
            raise UploadError("上传中断：请求体不完整", 400)
        if saved is None:
            raise UploadError("没有收到文件（表单字段名需为 file）", 400)
        extra: dict = {}
        if final_allocator is not None:
            final, extra = final_allocator(saved[0])
            final.parent.mkdir(parents=True, exist_ok=True)
            shutil.move(str(tmp), str(final))
        else:
            final = dest_dir / _unique_name(dest_dir, saved[0])
            os.replace(tmp, final)
        return {"path": str(final), "name": final.name, "saved_name": final.name,
                "orig_name": saved[0], "size": saved[1], **extra}
    except (socket.timeout, TimeoutError, ConnectionResetError, BrokenPipeError):
        raise UploadError("上传中断：连接超时或断开", 400)
    finally:
        if out is not None:
            out.close()
        if tmp.exists():
            try:
                tmp.unlink()
            except OSError:
                pass


# ---------------------------------------------------------------- 分块续传 --
_CHUNK_ID_RE = re.compile(r"^[A-Za-z0-9_-]{8,64}$")


def _chunk_paths(dest_dir: Path, upload_id: str) -> tuple[Path, Path]:
    return dest_dir / f".chunk-{upload_id}.part", dest_dir / f".chunk-{upload_id}.json"


def save_chunk(handler, dest_dir: Path, max_bytes: int, owner_id: str, final_allocator=None) -> dict:
    """接收一段原始字节，支持断点续传。

    请求头：X-Upload-Id / X-Upload-Name / X-Upload-Offset / X-Upload-Total。
    第一段 offset=0 创建临时文件；后续 offset 必须等于服务端当前长度；
    收满 total 后原子改名为最终文件并返回 path。
    """
    uid = (handler.headers.get("X-Upload-Id") or "").strip()
    if not _CHUNK_ID_RE.fullmatch(uid):
        raise UploadError("X-Upload-Id 非法", 400)
    name = _sanitize_filename(urllib.parse.unquote(
        handler.headers.get("X-Upload-Name") or ""))
    try:
        offset = int(handler.headers.get("X-Upload-Offset") or "")
        total = int(handler.headers.get("X-Upload-Total") or "")
        length = int(handler.headers.get("Content-Length") or "")
    except ValueError:
        raise UploadError("分块上传缺少合法 Offset/Total/Content-Length", 411)
    if total <= 0 or total > max_bytes:
        raise UploadError(f"文件超过上传上限 {_human(max_bytes)}", 413)
    _ensure_space(dest_dir, total)
    if length < 0 or offset < 0 or offset + length > total:
        raise UploadError("分块范围非法", 400)
    dest_dir.mkdir(parents=True, exist_ok=True)
    cleanup_stale_uploads(dest_dir)
    part, meta_path = _chunk_paths(dest_dir, uid)
    current = part.stat().st_size if part.exists() else 0
    if offset != current:
        raise UploadError(f"offset 不匹配：服务端已有 {current} 字节", 409, current)
    if offset == 0:
        meta_path.write_text(json.dumps({
            "owner": owner_id, "name": name, "total": total,
            "created": time.time(),
        }, ensure_ascii=False), encoding="utf-8")
    else:
        try:
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            raise UploadError("分块会话不存在或已过期", 404)
        if meta.get("owner") != owner_id:
            raise UploadError("无权续传该上传", 403)
        if int(meta.get("total") or -1) != total or meta.get("name") != name:
            raise UploadError("分块参数与首段不一致", 409, current)
    try:
        with part.open("ab") as f:
            remaining = length
            while remaining > 0:
                data = handler.rfile.read(min(CHUNK, remaining))
                if not data:
                    raise UploadError("分块上传中断", 400, part.stat().st_size)
                f.write(data)
                remaining -= len(data)
    except (socket.timeout, TimeoutError, ConnectionResetError, BrokenPipeError):
        raise UploadError("分块上传中断", 400, part.stat().st_size if part.exists() else 0)
    size = part.stat().st_size
    if size < total:
        return {"complete": False, "offset": size, "upload_id": uid}
    if size != total:
        raise UploadError("分块总大小超出声明", 400, size)
    extra: dict = {}
    if final_allocator is not None:
        final, extra = final_allocator(name)
        final.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(part), str(final))
    else:
        final = dest_dir / _unique_name(dest_dir, name)
        os.replace(part, final)
    try:
        meta_path.unlink()
    except OSError:
        pass
    return {"complete": True, "path": str(final), "name": final.name, "saved_name": final.name,
            "orig_name": name, "size": total, "upload_id": uid, **extra}
