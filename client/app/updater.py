# -*- coding: utf-8 -*-
"""客户端强制热更新引擎（复用校内 HTTPS 网关 / cloud_hub，支持原子替换与启动失败自动回滚）。

设计要点：
1. 仅拉取 ~1–2 MB 的 client-<version>.zip（.py/.js/.css/.html），不动大体积 runtime/models/media/tex 与用户课程数据；
2. 复用 STUDENT_GATEWAY + GATEWAY_CERT 校内 HTTPS 证书校验（零内网 IP 硬编码），并强制核验 SHA-256 与 ZIP 完整性；
3. 白名单限定只允许更新应用代码目录（client/、steps/、根脚本），严禁触碰 desktop/、python/、tools/、hf/、data/；
4. 替换前将受影响文件打包至 .updates/rollback.zip，启动时写 boot_trial=True；若新版本启动崩溃，下次启动自动回滚到上一稳定版。
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import threading
import time
import urllib.parse
import zipfile
from pathlib import Path
from typing import Any, Callable

LAUNCHER_VERSION = 2
UPDATES_DIR_NAME = ".updates"
STATE_FILE_NAME = "state.json"
ROLLBACK_ZIP_NAME = "rollback.zip"
APP_VERSION_FILE = "app_version.txt"

#: 允许更新包写入的顶层目录/文件白名单（绝不触碰运行库、模型、工具与用户数据）
ALLOWED_TOP_LEVELS = frozenset({
    "client",
    "eval",
    "gateway_access.py",
    "lecture2tex.json",
    "steps",
    "run_pipeline.py",
    "run.sh",
    "pipeline_dag.py",
    "online_start.py",
    "app_version.txt",
    "assets.json",
    "verify.py",
})


class LauncherUpgradeRequired(RuntimeError):
    """服务端要求的最低启动器版本高于当前 记学.exe，需要引导用户下载新版安装器。"""

    def __init__(self, release: dict[str, Any]) -> None:
        self.release = dict(release or {})
        ver = self.release.get("version") or ""
        notes = self.release.get("notes") or ""
        msg = f"检测到新版本 {ver} 需要更新桌面启动器（记学.exe）。"
        if notes:
            msg += f"\n\n更新说明：{notes}"
        super().__init__(msg)


def parse_version(raw: str) -> tuple[tuple[int, Any], ...]:
    """将版本号（如 2026.12.14.1 或 1.2.3-rc1）转为可比较元组。"""
    s = str(raw or "").strip().lstrip("vV")
    if not s:
        return ((0, 0),)
    parts: list[tuple[int, Any]] = []
    for tok in re.split(r"[._-]+", s):
        if not tok:
            continue
        if tok.isdigit():
            parts.append((0, int(tok)))
        else:
            parts.append((1, tok.lower()))
    return tuple(parts) or ((0, 0),)


def _updates_dir(root: Path) -> Path:
    d = Path(root) / UPDATES_DIR_NAME
    d.mkdir(parents=True, exist_ok=True)
    return d


def _state_path(root: Path) -> Path:
    return _updates_dir(root) / STATE_FILE_NAME


def load_state(root: Path) -> dict[str, Any]:
    p = Path(root) / UPDATES_DIR_NAME / STATE_FILE_NAME
    if p.is_file():
        try:
            doc = json.loads(p.read_text(encoding="utf-8", errors="replace"))
            if isinstance(doc, dict):
                return doc
        except Exception:
            pass
    return {}


def save_state(root: Path, state: dict[str, Any]) -> None:
    p = _state_path(root)
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(state, ensure_ascii=False, indent=2), encoding="utf-8")
    os.replace(tmp, p)


def current_version(root: Path) -> str:
    st = load_state(root)
    v = str(st.get("version") or "").strip()
    if v:
        return v
    vf = Path(root) / APP_VERSION_FILE
    if vf.is_file():
        try:
            txt = vf.read_text(encoding="utf-8", errors="replace").strip()
            if txt:
                return txt
        except OSError:
            pass
    return "0"


def _is_safe_member(name: str) -> bool:
    if not name or name.endswith("/") or name.endswith("\\"):
        return False
    norm = name.replace("\\", "/")
    if norm.startswith("/") or ":" in norm:
        return False
    parts = [p for p in norm.split("/") if p]
    if not parts or any(p in (".", "..") for p in parts):
        return False
    return (parts[0] in ALLOWED_TOP_LEVELS and norm == "/".join(parts)
            and (len(parts) == 1 or parts[0] in {"client", "eval", "steps"}))


def _validate_zip(zip_path: Path, expected_sha256: str = "", expected_size: int = 0) -> list[str]:
    if not zip_path.is_file():
        raise ValueError("更新包文件不存在")
    actual_size = zip_path.stat().st_size
    if expected_size and actual_size != expected_size:
        raise ValueError(f"更新包大小不匹配（预期 {expected_size}，实际 {actual_size}）")
    if expected_sha256:
        h = hashlib.sha256()
        with zip_path.open("rb") as fh:
            for chunk in iter(lambda: fh.read(256 * 1024), b""):
                h.update(chunk)
        if h.hexdigest().lower() != expected_sha256.strip().lower():
            raise ValueError("更新包 SHA-256 校验失败，已放弃安装")
    with zipfile.ZipFile(zip_path, "r") as zf:
        bad = zf.testzip()
        if bad is not None:
            raise ValueError(f"更新包已损坏：{bad}")
        files: list[str] = []
        for info in zf.infolist():
            if info.is_dir():
                continue
            norm = info.filename.replace("\\", "/")
            if not _is_safe_member(norm):
                raise ValueError(f"更新包包含非白名单路径：{info.filename}")
            files.append(norm)
        if "client/launch_client.py" not in files:
            raise ValueError("更新包缺少 client/launch_client.py")
        return sorted(set(files))


def _atomic_extract_zip(zip_path: Path, root: Path, files: list[str]) -> None:
    root_res = Path(root).resolve()
    with zipfile.ZipFile(zip_path, "r") as zf:
        for rel in files:
            dst = (root_res / rel).resolve()
            if not str(dst).startswith(str(root_res) + os.sep):
                raise ValueError(f"路径越界：{rel}")
            dst.parent.mkdir(parents=True, exist_ok=True)
            tmp = dst.with_name(dst.name + ".upd.tmp")
            with zf.open(rel, "r") as src, tmp.open("wb") as out:
                while True:
                    chunk = src.read(256 * 1024)
                    if not chunk:
                        break
                    out.write(chunk)
            os.replace(tmp, dst)


def _backup_for_rollback(root: Path, candidate_files: list[str]) -> Path:
    root_res = Path(root).resolve()
    rb = _updates_dir(root_res) / ROLLBACK_ZIP_NAME
    tmp = rb.with_suffix(".zip.tmp")
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED, compresslevel=6) as zf:
        for rel in candidate_files:
            if not _is_safe_member(rel):
                continue
            p = (root_res / rel).resolve()
            if p.is_file() and str(p).startswith(str(root_res) + os.sep):
                zf.write(p, rel)
    os.replace(tmp, rb)
    return rb


def recover_failed_boot(root: Path) -> str | None:
    """若上次更新后的新版本在启动期崩溃（boot_trial 未清除），自动回滚到上一稳定版。"""
    st = load_state(root)
    if not st.get("boot_trial"):
        return None
    bad_ver = str(st.get("version") or "").strip()
    prev_ver = str(st.get("previous_version") or "0").strip()
    rb = Path(root) / UPDATES_DIR_NAME / ROLLBACK_ZIP_NAME
    # 恢复失败必须保留试运行标志和快照，下次启动仍可重试。
    if not rb.is_file():
        raise RuntimeError("回滚快照缺失，请重新安装学生版")
    with zipfile.ZipFile(rb) as zf:
        rb_files = [info.filename for info in zf.infolist() if not info.is_dir()]
        if not all(_is_safe_member(name) for name in rb_files) or zf.testzip():
            raise RuntimeError("回滚快照损坏，请重新安装学生版")
    _atomic_extract_zip(rb, root, rb_files)
    base = Path(root).resolve()
    for rel in set(st.get("installed_files") or []) - set(rb_files):
        path = (base / rel).resolve()
        if _is_safe_member(rel) and base in path.parents:
            path.unlink(missing_ok=True)
    st = st.get("previous_state") or {"installed_files": rb_files}
    st["boot_trial"] = False
    st["version"] = prev_ver
    st["failed_version"] = bad_ver
    st["rolled_back_at"] = round(time.time(), 1)
    save_state(root, st)
    return bad_ver or None


def mark_boot_ok(root: Path | None = None) -> None:
    """在本地服务与窗口成功启动后清除 boot_trial 标记，确认本次更新稳定。"""
    base = Path(root) if root else Path(__file__).resolve().parents[2]
    p = base / UPDATES_DIR_NAME / STATE_FILE_NAME
    if not p.is_file():
        return
    st = load_state(base)
    if st.get("boot_trial"):
        st["boot_trial"] = False
        st.pop("previous_state", None)
        st["boot_ok_at"] = round(time.time(), 1)
        save_state(base, st)


def resolve_update_endpoint() -> tuple[str, str | bool]:
    """返回 (latest_json_url, requests_verify_arg)。优先复用校内 HTTPS 网关与内置证书。"""
    from . import config as cfgmod

    override = os.environ.get("LECTURE_UPDATE_URL", "").strip()
    if override:
        verify: str | bool = True
        if cfgmod.GATEWAY_CERT.is_file() and override.startswith(cfgmod.STUDENT_GATEWAY):
            verify = str(cfgmod.GATEWAY_CERT)
        return override, verify

    base = cfgmod.STUDENT_GATEWAY.rstrip("/")
    url = f"{base}/api/v1/client/latest"
    verify = str(cfgmod.GATEWAY_CERT) if cfgmod.GATEWAY_CERT.is_file() else True
    return url, verify


def check_latest(*, timeout: float = 5.0) -> tuple[dict[str, Any] | None, str, str | bool]:
    """查询服务端最新客户端版本清单；离线或未发布返回 (None, url, verify)。"""
    import requests

    url, verify = resolve_update_endpoint()
    try:
        with requests.Session() as sess:
            sess.trust_env = False
            r = sess.get(url, timeout=timeout, verify=verify, allow_redirects=False)
            if r.status_code == 404:
                return None, url, verify
            r.raise_for_status()
            doc = r.json()
            if isinstance(doc, dict) and doc.get("version") and doc.get("url"):
                return doc, url, verify
    except Exception:
        return None, url, verify
    return None, url, verify


def _download_package(
    pkg_url: str,
    dest: Path,
    *,
    verify: str | bool,
    expected_size: int = 0,
    timeout: float = 45.0,
    progress_cb: Callable[[int, int, int, str], None] | None = None,
) -> Path:
    import requests

    part = dest.with_suffix(".zip.part")
    part.parent.mkdir(parents=True, exist_ok=True)
    if part.is_file() and expected_size and part.stat().st_size >= expected_size:
        part.unlink()

    offset = part.stat().st_size if part.is_file() else 0
    headers = {"Accept-Encoding": "identity"}
    if offset > 0:
        headers["Range"] = f"bytes={offset}-"

    with requests.Session() as sess:
        sess.trust_env = False
        with sess.get(pkg_url, stream=True, timeout=(10, timeout),
                      verify=verify, allow_redirects=False, headers=headers) as r:
            if r.status_code == 416:
                part.unlink(missing_ok=True)
                offset = 0
                r2 = sess.get(pkg_url, stream=True, timeout=(10, timeout),
                              verify=verify, allow_redirects=False)
                r2.raise_for_status()
                resp = r2
            else:
                r.raise_for_status()
                resp = r

            mode = "ab" if (offset > 0 and resp.status_code == 206) else "wb"
            if mode == "wb":
                offset = 0
            total = expected_size or (
                offset + int(resp.headers.get("Content-Length") or 0)
            )
            done = offset
            with part.open(mode) as fh:
                for chunk in resp.iter_content(128 * 1024):
                    if not chunk:
                        continue
                    if expected_size and done + len(chunk) > expected_size:
                        raise ValueError("下载内容超过清单大小")
                    fh.write(chunk)
                    done += len(chunk)
                    if progress_cb and total > 0:
                        pct = min(99, int(done * 100 // total))
                        progress_cb(pct, done, total, f"正在下载更新包 {pct}%（{done / 1e6:.1f}/{total / 1e6:.1f} MB）")
    os.replace(part, dest)
    return dest


def apply_package(
    root: Path,
    zip_path: Path,
    *,
    version: str,
    expected_sha256: str = "",
    expected_size: int = 0,
    notes: str = "",
) -> dict[str, Any]:
    """校验更新包、备份回滚快照、原子覆盖应用代码并更新 state.json。"""
    root_res = Path(root).resolve()
    files = _validate_zip(zip_path, expected_sha256=expected_sha256, expected_size=expected_size)
    old_state = load_state(root_res)
    old_ver = current_version(root_res)
    old_installed = set(old_state.get("installed_files") or [])

    # 备份所有将被覆盖或删除的旧文件，用于新版本崩溃时一键回滚
    backup_targets = sorted(set(files) | old_installed | {APP_VERSION_FILE})
    _backup_for_rollback(root_res, backup_targets)

    # 在首次覆盖前持久化回滚日志。包括版本文件，即便旧版包没有它。
    save_state(root_res, {
        "version": version, "previous_version": old_ver, "previous_state": old_state,
        "installed_files": sorted(set(files) | {APP_VERSION_FILE}), "boot_trial": True,
        "updated_at": round(time.time(), 1), "notes": str(notes or "")[:500],
    })
    try:
        _atomic_extract_zip(zip_path, root_res, files)
        for rel in old_installed - set(files) - {APP_VERSION_FILE}:
            p = (root_res / rel).resolve()
            if _is_safe_member(rel) and root_res in p.parents:
                p.unlink(missing_ok=True)
        # 与发行包内清单约定一致；避免 Windows 文本写入将 LF 改成 CRLF。
        (root_res / APP_VERSION_FILE).write_bytes((version + "\n").encode("utf-8"))
    except Exception:
        recover_failed_boot(root_res)
        raise
    return {
        "updated": True,
        "status": "updated",
        "from_version": old_ver,
        "to_version": str(version).strip(),
        "files_count": len(files),
        "notes": notes,
    }


def enforce_update(
    root: Path,
    *,
    progress_cb: Callable[[int, int, int, str], None] | None = None,
    check_timeout: float = 5.0,
    download_timeout: float = 45.0,
    prefetched: tuple[dict[str, Any] | None, str, str | bool] | None = None,
) -> dict[str, Any]:
    """启动期强制检查并安装最新热更新包。离线或已是最新版直接放行。"""
    root_res = Path(root).resolve()
    rolled_back = recover_failed_boot(root_res)

    if os.environ.get("LECTURE_DISABLE_UPDATE") == "1":
        return {"updated": False, "status": "disabled", "rolled_back": rolled_back}

    latest, latest_url, verify = prefetched if prefetched is not None else check_latest(timeout=check_timeout)
    if not latest:
        return {"updated": False, "status": "offline_or_none", "rolled_back": rolled_back}

    remote_ver = str(latest.get("version") or "").strip()
    local_ver = current_version(root_res)
    if parse_version(remote_ver) <= parse_version(local_ver):
        return {"updated": False, "status": "up_to_date", "version": local_ver, "rolled_back": rolled_back}

    st = load_state(root_res)
    if st.get("failed_version") == remote_ver:
        return {
            "updated": False,
            "status": "skipped_failed_version",
            "version": local_ver,
            "failed_version": remote_ver,
            "rolled_back": rolled_back,
        }

    min_launcher = int(latest.get("min_launcher") or 1)
    if min_launcher > LAUNCHER_VERSION:
        raise LauncherUpgradeRequired(latest)

    pkg_url = urllib.parse.urljoin(latest_url, str(latest["url"]))
    pkg_dest = _updates_dir(root_res) / f"client-{remote_ver}.zip"
    expected_sha = str(latest.get("sha256") or "").strip()
    expected_size = int(latest.get("size") or 0)

    if (not re.fullmatch(r"[0-9A-Za-z][0-9A-Za-z._-]{0,47}", remote_ver)
            or ".." in remote_ver or not re.fullmatch(r"[0-9a-fA-F]{64}", expected_sha)
            or not 0 < expected_size <= 80 * 1024 * 1024
            or urllib.parse.urlsplit(pkg_url)[:2] != urllib.parse.urlsplit(latest_url)[:2]):
        raise ValueError("更新清单中的版本、校验值、大小或下载地址无效")
    if progress_cb:
        progress_cb(2, 0, expected_size, f"发现新版本 {remote_ver}，正在下载…")
    _download_package(
        pkg_url,
        pkg_dest,
        verify=verify,
        expected_size=expected_size,
        timeout=download_timeout,
        progress_cb=progress_cb,
    )
    if progress_cb:
        progress_cb(99, expected_size, expected_size, "校验并应用更新…")
    res = apply_package(
        root_res,
        pkg_dest,
        version=remote_ver,
        expected_sha256=expected_sha,
        expected_size=expected_size,
        notes=str(latest.get("notes") or ""),
    )
    if progress_cb:
        progress_cb(100, expected_size, expected_size, f"已更新至 {remote_ver}，正在重启…")
    res["rolled_back"] = rolled_back
    return res


def run_mandatory_update_ui(root: Path) -> dict[str, Any]:
    """Windows 启动期带轻量 WinForms 进度窗的强制更新入口（已是最新或离线时零弹窗）。"""
    root_res = Path(root).resolve()
    rolled_back = recover_failed_boot(root_res)
    if os.environ.get("LECTURE_DISABLE_UPDATE") == "1":
        return {"updated": False, "status": "disabled", "rolled_back": rolled_back}

    latest, latest_url, verify = check_latest(timeout=5.0)
    if not latest:
        return {"updated": False, "status": "offline_or_none", "rolled_back": rolled_back}

    remote_ver = str(latest.get("version") or "").strip()
    local_ver = current_version(root_res)
    if parse_version(remote_ver) <= parse_version(local_ver):
        return {"updated": False, "status": "up_to_date", "version": local_ver, "rolled_back": rolled_back}

    st = load_state(root_res)
    if st.get("failed_version") == remote_ver:
        return {"updated": False, "status": "skipped_failed_version", "version": local_ver, "rolled_back": rolled_back}

    min_launcher = int(latest.get("min_launcher") or 1)
    if min_launcher > LAUNCHER_VERSION:
        raise LauncherUpgradeRequired(latest)

    # 仅在确实需要下载更新时弹出简洁原生进度窗
    if os.name != "nt":
        return enforce_update(root_res, prefetched=(latest, latest_url, verify))

    try:
        import clr  # type: ignore
        clr.AddReference("System.Windows.Forms")
        clr.AddReference("System.Drawing")
        from System.Windows.Forms import Application, Form, Label, ProgressBar, FormStartPosition, FormBorderStyle  # type: ignore
    except Exception:
        return enforce_update(root_res, prefetched=(latest, latest_url, verify))

    notes = str(latest.get("notes") or "").strip()
    form = Form()
    form.Text = f"记学正在更新至 {remote_ver}"
    form.Width = 460
    form.Height = 175 if notes else 145
    form.StartPosition = FormStartPosition.CenterScreen
    form.FormBorderStyle = FormBorderStyle.FixedDialog
    form.ControlBox = False

    lbl = Label()
    lbl.Text = f"发现新版本 {remote_ver}，正在下载更新…"
    lbl.Left = 24
    lbl.Top = 20
    lbl.Width = 400
    lbl.Height = 24
    form.Controls.Add(lbl)

    if notes:
        nlbl = Label()
        nlbl.Text = notes[:90]
        nlbl.Left = 24
        nlbl.Top = 46
        nlbl.Width = 400
        nlbl.Height = 28
        form.Controls.Add(nlbl)

    bar = ProgressBar()
    bar.Left = 24
    bar.Top = 84 if notes else 58
    bar.Width = 400
    bar.Minimum = 0
    bar.Maximum = 100
    bar.Value = 5
    form.Controls.Add(bar)

    box: dict[str, Any] = {"res": None, "err": None, "done": False, "pct": 5, "msg": lbl.Text}

    def on_progress(pct: int, _done: int, _tot: int, msg: str) -> None:
        box["pct"] = max(0, min(100, int(pct)))
        box["msg"] = msg

    def worker() -> None:
        try:
            box["res"] = enforce_update(
                root_res,
                progress_cb=on_progress,
                prefetched=(latest, latest_url, verify),
            )
        except Exception as exc:
            box["err"] = exc
        finally:
            box["done"] = True

    th = threading.Thread(target=worker, daemon=True)
    th.start()
    form.Show()
    while not box["done"]:
        lbl.Text = box["msg"]
        bar.Value = box["pct"]
        Application.DoEvents()
        time.sleep(0.05)
    form.Close()
    form.Dispose()

    if box["err"] is not None:
        raise box["err"]
    return box["res"] or {"updated": False, "status": "unknown"}
