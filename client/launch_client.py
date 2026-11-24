#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lecture2TeX 本地原生桌面客户端（与云端界面 100% 一致，无浏览器弹窗）。

职责：
1. 在本机回环地址（127.0.0.1:8322）静默拉起与云端完全一致的 Lecture2TeX WebUI 服务，
   自动开启 `LECTURE_LOCAL_CLIENT=1` 免密本地模式并直接读写本地 Vault（默认仓库 `data/`）；
2. 通过 `pywebview`（Windows 原生 WebView2）直接渲染独立桌面窗口，不弹出任何浏览器；
3. 窗口关闭时自动清理本地后台服务，不留僵尸进程。
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent.parent
WEBUI = REPO / "webui"


EXPECTED_API_REV = 2


def _local_client_ready(base: str) -> bool:
    """只有当该端口确实跑着最新版本 LECTURE_LOCAL_CLIENT=1 本机服务且返回 200 时才复用。"""
    import json
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    try:
        with opener.open(base + "/api/vault/lectures", timeout=1.5) as r:
            if r.status != 200:
                return False
            data = json.loads(r.read().decode("utf-8"))
            return bool(data.get("local_client")) and data.get("api_rev") == EXPECTED_API_REV
    except Exception:
        return False


def _port_in_use(port: int) -> bool:
    import socket
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
        s.settimeout(0.3)
        return s.connect_ex(("127.0.0.1", port)) == 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Lecture2TeX 原生桌面客户端")
    ap.add_argument("--vault", default=str(REPO / "data"), help="本地数据目录（默认仓库 data/）")
    ap.add_argument("--port", type=int, default=8322, help="本地回环端口（默认 8322）")
    ap.add_argument("--page", default="/", help="启动首页（默认 /，与云端完全一致的工作台）")
    ap.add_argument("--no-window", action="store_true", help="仅启动本地服务，不创建桌面窗口（调试/测试用）")
    args = ap.parse_args(argv)

    port = args.port
    base = f"http://127.0.0.1:{port}"
    # 若默认端口已被非本地客户端的旧服务占用，自动顺延挑空闲端口，绝不误连旧进程
    if not _local_client_ready(base) and _port_in_use(port):
        for cand in range(port + 1, port + 30):
            if not _port_in_use(cand):
                port = cand
                base = f"http://127.0.0.1:{port}"
                break
    target = base + (args.page if args.page.startswith("/") else "/" + args.page)

    env = dict(os.environ)
    env["LECTURE_LOCAL_CLIENT"] = "1"
    env["LECTURE_VAULT_DIR"] = str(Path(args.vault).expanduser().resolve())
    env["WEBUI_QUEUE"] = "1"
    env["PYTHONUNBUFFERED"] = "1"

    proc = None
    if not _local_client_ready(base):
        proc = subprocess.Popen(
            [sys.executable, str(WEBUI / "server.py"),
             "--host", "127.0.0.1", "--port", str(port)],
            cwd=str(WEBUI),
            env=env,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        for _ in range(40):
            if _local_client_ready(base):
                break
            if proc.poll() is not None:
                print("[Lecture2TeX Client] 本地服务启动失败", file=sys.stderr)
                return 1
            time.sleep(0.25)

    try:
        if args.no_window:
            if proc is not None:
                return proc.wait()
            return 0
        try:
            import webview
        except ImportError:
            print("缺少 pywebview，请先运行: pip install pywebview", file=sys.stderr)
            return 2
        webview.create_window(
            "Lecture2TeX · 学习工作台",
            target,
            width=1360,
            height=860,
            min_size=(960, 640),
        )
        webview.start()
        return 0
    finally:
        if proc is not None and proc.poll() is None:
            proc.terminate()
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()


if __name__ == "__main__":
    raise SystemExit(main())
