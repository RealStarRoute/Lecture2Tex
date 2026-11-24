#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lecture2TeX Local-First 桌面客户端启动器。

职责：
1. 在本机回环地址（127.0.0.1:8322）拉起本地 WebUI 服务，启用 `LECTURE_LOCAL_CLIENT=1`
   免密本地单人模式，并将所有数据直接指向本地 Vault 目录（默认仓库 `data/`，不上传云端）；
2. 自动以无地址栏的桌面 App 窗口（Edge/Chrome `--app=...`）打开本地讲义与视频联动客户端；
3. 预留 `--server-url` 参数（后续可一键切换或同步轻数据至云端 Server）。
"""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import time
import urllib.request
import webbrowser
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
WEBUI = REPO / "webui"


def _port_ready(url: str) -> bool:
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(url, timeout=1.5) as r:
            return r.status in (200, 302)
    except Exception:
        return False


def _open_app_window(url: str) -> None:
    """优先用本机 Edge/Chrome 的 --app 模式弹出独立桌面窗口，否则回退默认浏览器。"""
    candidates = [
        r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
        r"C:\Program Files\Google\Chrome\Application\chrome.exe",
        shutil.which("msedge") or "",
        shutil.which("google-chrome") or "",
        shutil.which("chromium") or "",
    ]
    for exe in candidates:
        if exe and Path(exe).is_file():
            subprocess.Popen([exe, f"--app={url}"])
            return
    webbrowser.open(url)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Lecture2TeX Local-First 桌面客户端启动器")
    ap.add_argument("--vault", default=str(REPO / "data"), help="本地课程数据目录（默认仓库 data/）")
    ap.add_argument("--port", type=int, default=8322, help="本地服务端口（默认 8322）")
    ap.add_argument("--page", default="/reader.html", help="启动打开页面（默认 /reader.html，也可 /）")
    ap.add_argument("--no-browser", action="store_true", help="仅启动本地服务，不弹窗")
    args = ap.parse_args(argv)

    base = f"http://127.0.0.1:{args.port}"
    target = base + (args.page if args.page.startswith("/") else "/" + args.page)

    env = dict(os.environ)
    env["LECTURE_LOCAL_CLIENT"] = "1"
    env["LECTURE_VAULT_DIR"] = str(Path(args.vault).expanduser().resolve())
    env["WEBUI_QUEUE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    proc = None
    if not _port_ready(base + "/api/vault/lectures"):
        print(f"[Lecture2TeX Client] 启动本地引擎：{base}（Vault={env['LECTURE_VAULT_DIR']}）")
        proc = subprocess.Popen(
            [sys.executable, str(WEBUI / "server.py")],
            cwd=str(WEBUI),
            env=env,
        )
        for _ in range(40):
            if _port_ready(base + "/api/vault/lectures"):
                break
            if proc.poll() is not None:
                print("[Lecture2TeX Client] 本地服务启动失败", file=sys.stderr)
                return 1
            time.sleep(0.25)

    if not args.no_browser:
        print(f"[Lecture2TeX Client] 打开桌面窗口：{target}")
        _open_app_window(target)

    if proc is not None:
        print("[Lecture2TeX Client] 运行中（按 Ctrl+C 退出本地客户端）…")
        try:
            return proc.wait()
        except KeyboardInterrupt:
            proc.terminate()
            return 0
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
