# -*- coding: utf-8 -*-
"""北大统一身份认证（IAAA）本机加密凭据保存模块。

安全设计：
- 仅保存在当前用户的本机私有目录（Windows: `%LOCALAPPDATA%\\lecture2tex-webui\\pku_cred.dpapi`），
  绝不写入仓库或 `data/` 目录，绝不进 git；
- Windows 平台使用系统原生 DPAPI（`crypt32.CryptProtectData`）以当前 Windows 账户密钥加密，
  拷贝到其他电脑或其他系统账户均无法解密；
- macOS 桌面端仅使用系统钥匙串。
"""
from __future__ import annotations

import ctypes
import json
import os
import sys
from pathlib import Path
from typing import Any

_CRYPTPROTECT_UI_FORBIDDEN = 0x1

if os.name == "nt":
    import ctypes.wintypes as _wintypes

    class _DATA_BLOB(ctypes.Structure):
        _fields_ = [
            ("cbData", _wintypes.DWORD),
            ("pbData", ctypes.POINTER(ctypes.c_char)),
        ]


def default_cred_path() -> Path:
    if os.name == "nt":
        base = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "lecture2tex-webui"
    else:
        base = Path.home() / ".local" / "share" / "lecture2tex-webui"
    return base / "pku_cred.dpapi"


def _dpapi_protect(raw: bytes) -> bytes:
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    buf = ctypes.create_string_buffer(raw, len(raw))
    blob_in = _DATA_BLOB(len(raw), buf)
    blob_out = _DATA_BLOB()
    if not crypt32.CryptProtectData(
        ctypes.byref(blob_in),
        "Lecture2TeX PKU IAAA",
        None,
        None,
        None,
        _CRYPTPROTECT_UI_FORBIDDEN,
        ctypes.byref(blob_out),
    ):
        raise OSError("Windows DPAPI 加密失败")
    try:
        return ctypes.string_at(blob_out.pbData, blob_out.cbData)
    finally:
        kernel32.LocalFree(blob_out.pbData)


def _dpapi_unprotect(enc: bytes) -> bytes:
    crypt32 = ctypes.windll.crypt32
    kernel32 = ctypes.windll.kernel32
    buf = ctypes.create_string_buffer(enc, len(enc))
    blob_in = _DATA_BLOB(len(enc), buf)
    blob_out = _DATA_BLOB()
    if not crypt32.CryptUnprotectData(
        ctypes.byref(blob_in),
        None,
        None,
        None,
        None,
        _CRYPTPROTECT_UI_FORBIDDEN,
        ctypes.byref(blob_out),
    ):
        raise OSError("Windows DPAPI 解密失败")
    try:
        return ctypes.string_at(blob_out.pbData, blob_out.cbData)
    finally:
        kernel32.LocalFree(blob_out.pbData)


def _keychain(operation, data=b""):
    """Use Security.framework directly so secrets never appear in argv or files."""
    security = ctypes.CDLL("/System/Library/Frameworks/Security.framework/Security")
    core = ctypes.CDLL("/System/Library/Frameworks/CoreFoundation.framework/CoreFoundation")
    service, account = b"cn.jixue.iaaa", b"campus-login"
    key = (None, len(service), service, len(account), account)
    item, content, length = ctypes.c_void_p(), ctypes.c_void_p(), ctypes.c_uint32()
    rc = security.SecKeychainFindGenericPassword(
        *key, ctypes.byref(length), ctypes.byref(content), ctypes.byref(item))
    try:
        if rc == -25300:  # errSecItemNotFound
            if operation != "save":
                return b""
            rc = security.SecKeychainAddGenericPassword(*key, len(data), data, None)
        elif rc == 0:
            if operation == "load":
                return ctypes.string_at(content, length.value)
            if operation == "delete":
                rc = security.SecKeychainItemDelete(item)
            else:
                rc = security.SecKeychainItemModifyAttributesAndData(item, None, len(data), data)
        if rc:
            raise OSError("钥匙串访问失败", rc)
        return b""
    finally:
        if content.value:
            security.SecKeychainItemFreeContent(None, content)
        if item.value:
            core.CFRelease(item)


def save_cred(username: str, password: str, *, path: Path | None = None) -> dict[str, Any]:
    u = str(username or "").strip()
    p = str(password or "")
    if not u or not p:
        raise ValueError("学号和密码均不能为空")
    raw = json.dumps({"username": u, "password": p}, ensure_ascii=False).encode("utf-8")
    if sys.platform == "darwin" and path is None:
        _keychain("save", raw)
        return {"ok": True, "keychain": True}
    target = path or default_cred_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = _dpapi_protect(raw) if os.name == "nt" else raw
    tmp = target.with_suffix(".tmp")
    tmp.write_bytes(payload)
    if os.name != "nt":
        try:
            os.chmod(tmp, 0o600)
        except OSError:
            pass
    tmp.replace(target)
    return {"ok": True, "dpapi": os.name == "nt"}


def load_cred(*, path: Path | None = None) -> dict[str, Any]:
    target = path or default_cred_path()
    try:
        if sys.platform == "darwin" and path is None:
            raw = _keychain("load")
        else:
            blob = target.read_bytes()
            raw = _dpapi_unprotect(blob) if os.name == "nt" else blob
        doc = json.loads(raw.decode("utf-8"))
        u = str(doc.get("username") or "").strip()
        p = str(doc.get("password") or "")
        if u and p:
            return {"saved": True, "username": u, "password": p, "dpapi": os.name == "nt"}
    except Exception:
        pass
    return {"saved": False, "username": "", "password": ""}


def clear_cred(*, path: Path | None = None) -> dict[str, Any]:
    if sys.platform == "darwin" and path is None:
        _keychain("delete")
        return {"ok": True}
    target = path or default_cred_path()
    try:
        target.unlink(missing_ok=True)
    except OSError:
        pass
    return {"ok": True}
