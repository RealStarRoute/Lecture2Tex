# -*- coding: utf-8 -*-
"""multipart/form-data 流式落盘：浏览器把本机视频直接传到服务器。

其余 POST 一律只收 JSON（防 CSRF），/api/upload 是唯一例外（same-origin 检查
在 server._route 里对所有请求照常生效）。请求体可能有几个 GB，不能整读进内存：
按 64 KiB 块从 handler.rfile 读，状态机逐段解析，文件内容直接写临时 .part，
收完整个 part 后原子改名；超时/断连/超限/格式错误都会删掉半截文件。
"""
from __future__ import annotations

import os
import re
import socket
import threading
import urllib.parse
from pathlib import Path

from .utils import MEDIA_EXTS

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

    def __init__(self, msg: str, http_status: int = 400):
        super().__init__(msg)
        self.http_status = http_status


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


def _human(n: int) -> str:
    gb = n / (1 << 30)
    return f"{gb:g} GB" if gb >= 1 else f"{n / (1 << 20):.0f} MB"


def save_stream(handler, dest_dir: Path, max_bytes: int) -> dict:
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

    dest_dir.mkdir(parents=True, exist_ok=True)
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
        final = dest_dir / _unique_name(dest_dir, saved[0])
        os.replace(tmp, final)
        return {"path": str(final), "name": final.name, "size": saved[1]}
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
