"""轻量版首次使用时下载固定摘要的组件。调用方持有安装锁，负责清理缓存。"""
from __future__ import annotations

from contextlib import contextmanager
import hashlib
from pathlib import Path
import re
import time
from urllib.parse import urlsplit

import requests


_SLICE_BYTES = 128 << 20


def _check(cancel):
    if cancel is not None and cancel.is_set():
        raise InterruptedError("已取消组件下载，再次生成可续传。")


def _url(raw, campus=None):
    if not isinstance(raw, str) or "\\" in raw or any(ord(c) <= 32 for c in raw):
        raise RuntimeError("组件地址无效。")
    local = raw.startswith("/") and not raw.startswith("//") and campus
    if not local:
        raise RuntimeError("Mac 组件仅允许从校内网关下载。")
    if local:
        origin = urlsplit(campus)
        if origin.path not in ("", "/") or origin.query or origin.fragment or ".." in raw.split("/"):
            raise RuntimeError("校内下载地址无效。")
        raw = campus.rstrip("/") + raw
    parts = urlsplit(raw)
    if (parts.scheme != "https" or not parts.hostname or parts.username is not None
            or parts.fragment or "\\" in parts.netloc
            or parts.query):
        raise RuntimeError("组件地址未通过 HTTPS 来源检查。")
    return raw


@contextmanager
def _response(session, url, headers, cert, cancel):
    # 在请求每一跳之前检查地址，尤其不能让校内请求跟随跳转。
    for _ in range(6):
        _check(cancel)
        with session.get(url, stream=True, timeout=(10, 45), allow_redirects=False,
                         verify=str(cert) if cert is not None else True, headers=headers) as r:
            if r.status_code in (301, 302, 303, 307, 308):
                raise RuntimeError("拒绝组件下载重定向。")
            if r.status_code in (408, 429) or 500 <= r.status_code < 600:
                raise requests.ConnectionError("下载服务暂不可用")
            if r.status_code not in (200, 206):
                raise RuntimeError(f"下载服务返回 HTTP {r.status_code}，请检查组件是否已发布。")
            yield r
            return
    raise RuntimeError("组件下载重定向次数过多。")


def _download(path, url, size, base, total, cert, label, log, cancel):
    sliced = base != 0 or total != size
    failures = 0
    last = -1
    with requests.Session() as session:
        session.trust_env = False
        while (offset := path.stat().st_size) < size:
            _check(cancel)
            end = min(size, offset + _SLICE_BYTES) if sliced else size
            headers = {"Accept-Encoding": "identity"}
            if cert is not None or offset:
                headers["Range"] = f"bytes={base+offset}-{base+end-1}"
            try:
                with _response(session, url, headers, cert, cancel) as r:
                    if r.headers.get("Content-Encoding", "identity").lower() != "identity":
                        raise RuntimeError("下载服务未按原始字节传输组件。")
                    if r.status_code == 206:
                        expected = f"bytes {base+offset}-{base+end-1}/{total}"
                        if r.headers.get("Content-Range") != expected:
                            raise RuntimeError("组件下载分片范围不匹配。")
                    elif sliced or "Content-Range" in r.headers:
                        raise RuntimeError("下载服务未提供指定的模型分片。")
                    else:
                        # 部分公网源不支持 Range，收到整包只能从头写入。
                        offset = 0
                    length = r.headers.get("Content-Length")
                    if length is not None and length != str(end - offset):
                        raise RuntimeError("组件下载长度不匹配。")
                    with path.open("ab" if offset else "wb") as out:
                        for chunk in r.iter_content(1 << 20):
                            _check(cancel)
                            if out.tell() + len(chunk) > end:
                                raise RuntimeError("组件下载超出预期长度。")
                            out.write(chunk)
                            percent = out.tell() * 100 // size
                            if percent // 5 != last:
                                log(f"正在下载{label} {percent}%")
                                last = percent // 5
                        if out.tell() != end:
                            raise requests.ConnectionError("下载中断")
                failures = 0
            except requests.exceptions.SSLError:
                raise RuntimeError("组件下载证书验证失败。") from None
            except requests.RequestException:
                failures += 1
                if failures > 3:
                    raise RuntimeError(f"{label}下载中断，请检查网络后重新生成，可续传。") from None
                _check(cancel)
                delay = 2 ** (failures - 1)
                if cancel is None:
                    time.sleep(delay)
                else:
                    cancel.wait(delay)
                    _check(cancel)


def fetch(spec: dict, cache: Path, log, cancel, *, cert: Path, campus: str) -> Path:
    """校验现有缓存或断点续传，返回字节数和 SHA-256 均匹配的文件。"""
    _check(cancel)
    try:
        raw, size, digest = spec["url"], spec["size"], spec["sha256"]
        label = spec.get("label") or "制稿组件"
        base, total = spec.get("offset", 0), spec.get("total", size)
        url = _url(raw, campus)
        local = raw.startswith("/")
        if (not re.fullmatch(r"[0-9a-f]{64}", digest)
                or any(type(n) is not int for n in (size, base, total))
                or size <= 0 or base < 0 or base + size > total
                or (local and (not campus or not cert))
                or (not local and (base or total != size))):
            raise RuntimeError("组件清单无效。")
        cache.mkdir(parents=True, exist_ok=True, mode=0o700)
        path = cache / (digest + ".part")
        if path.is_symlink():
            raise RuntimeError("组件缓存路径无效。")
        path.touch(mode=0o600)
        if path.stat().st_size > size:
            path.write_bytes(b"")
        if path.stat().st_size < size:
            _download(path, url, size, base, total, cert if local else None, label, log, cancel)
        _check(cancel)
        sha = hashlib.sha256()
        with path.open("rb") as stream:
            while chunk := stream.read(4 << 20):
                _check(cancel)
                sha.update(chunk)
        if path.stat().st_size != size or sha.hexdigest() != digest:
            path.unlink(missing_ok=True)
            raise RuntimeError(f"{label}完整性校验失败，已拒绝安装，请重试。")
        return path
    except (InterruptedError, RuntimeError):
        raise
    except (OSError, ValueError, TypeError, KeyError, AttributeError):
        # 请求异常可能带签名地址，不能将底层消息写到工作台或日志。
        raise RuntimeError("无法读取组件清单或写入下载缓存，请检查可用空间及权限。") from None
