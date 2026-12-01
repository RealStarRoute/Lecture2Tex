#!/usr/bin/env python3
"""启动本地工作台和任务 Worker，关闭窗口时停止本次启动的进程。"""
from __future__ import annotations

import argparse
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
import socket
import subprocess
import sys
import time
from urllib.request import ProxyHandler, build_opener

CLIENT = Path(__file__).resolve().parent
REPO = CLIENT.parent
EXPECTED_API_REV = 5
OPENER = build_opener(ProxyHandler({}))


def _local_client_ready(base: str, vault: Path) -> bool:
    try:
        with OPENER.open(base + "/api/vault/lectures", timeout=1.5) as response:
            data = json.load(response)
        return (data.get("local_client") is True
                and data.get("api_rev") == EXPECTED_API_REV
                and Path(data["vault_dir"]).resolve() == vault)
    except (OSError, ValueError, KeyError):
        return False


def _port_in_use(port: int) -> bool:
    with socket.socket() as sock:
        sock.settimeout(.3)
        return sock.connect_ex(("127.0.0.1", port)) == 0


def _stop(process: subprocess.Popen) -> None:
    if process.poll() is not None:
        return
    process.terminate()
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        process.kill()
        process.wait()


def _pick_path(window, folder=False):
    import webview
    mode = webview.FileDialog.FOLDER if folder else webview.FileDialog.OPEN
    paths = window.create_file_dialog(mode, allow_multiple=False)
    return paths[0] if paths else ""


class DesktopActions:
    # pywebview 只应向 JavaScript 暴露两个操作方法。
    _window = None

    def choose_file(self):
        return _pick_path(self._window)

    def open_vault(self):
        directory = _pick_path(self._window, folder=True)
        if not directory:
            return False
        subprocess.Popen([sys.executable, str(Path(__file__).resolve()),
                          "--vault", directory, "--page", "/reader.html"],
                         creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        return True


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Lecture2TeX 原生桌面客户端")
    parser.add_argument("--vault", default=str(REPO / "data"))
    parser.add_argument("--port", type=int, default=8322)
    parser.add_argument("--page", default="/")
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("端口须在 1–65535 之间")
    if not args.no_window:
        try:
            import webview
        except ImportError:
            print("缺少 pywebview，请运行 client/setup_client.bat。", file=sys.stderr)
            return 2

    from app.config import project_path

    vault = project_path(args.vault).resolve()
    env = dict(os.environ, LECTURE_LOCAL_CLIENT="1", LECTURE_VAULT_DIR=str(vault),
               WEBUI_QUEUE="1", PYTHONUNBUFFERED="1", PYTHONUTF8="1")
    runtime = Path(env.get("LOCALAPPDATA") or Path.home()) / "lecture2tex-webui"
    runtime.mkdir(parents=True, exist_ok=True)
    if "WEBUI_QUEUE_DB" not in env and vault != (REPO / "data").resolve():
        digest = hashlib.sha256(os.fsencode(vault)).hexdigest()[:20]
        env["WEBUI_QUEUE_DB"] = str(runtime / "vaults" / digest / "queue.sqlite3")
    ffmpeg = REPO / "client" / "bin" / "ffmpeg.exe"
    if ffmpeg.is_file():
        env["PATH"] = str(ffmpeg.parent) + os.pathsep + env.get("PATH", "")
    creation = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    page = "/" + args.page.lstrip("/")
    with ExitStack() as cleanup:
        for port in range(args.port, min(args.port + 30, 65536)):
            if not _port_in_use(port):
                break
        else:
            parser.error("找不到可用的本地端口")
        base = f"http://127.0.0.1:{port}"
        with (runtime / f"client-{port}.log").open("ab") as log:
            server = subprocess.Popen([sys.executable, str(CLIENT / "server.py"),
                                       "--host", "127.0.0.1", "--port", str(port)],
                                      cwd=CLIENT, env=env, stdout=log, stderr=log,
                                      creationflags=creation)
            cleanup.callback(_stop, server)
            for _ in range(40):
                if server.poll() is not None:
                    break
                if _local_client_ready(base, vault):
                    break
                time.sleep(.25)
            else:
                print(f"本地服务启动超时，日志：{log.name}", file=sys.stderr)
                return 1
            if server.poll() is not None:
                print(f"本地服务启动失败，日志：{log.name}", file=sys.stderr)
                return 1
            worker = subprocess.Popen([sys.executable, str(CLIENT / "worker.py")],
                                      cwd=CLIENT, env=env, stdout=log, stderr=log,
                                      creationflags=creation)
            cleanup.callback(_stop, worker)
            time.sleep(.25)
            if worker.poll() is not None:
                print(f"任务 Worker 启动失败，日志：{log.name}", file=sys.stderr)
                return 1
            if args.no_window:
                print(base + page, flush=True)
                try:
                    while server.poll() is None and worker.poll() is None:
                        time.sleep(.3)
                    return 1
                except KeyboardInterrupt:
                    return 0
            if not shutil.which("ffmpeg", path=env.get("PATH")):
                print("缺少 FFmpeg。阅读原生 MP4/PDF 可用，抽取音频需要安装 FFmpeg。", file=sys.stderr)
            actions = DesktopActions()
            actions._window = webview.create_window(
                "Lecture2TeX · 学习工作台", base + page, js_api=actions,
                width=1360, height=860, min_size=(900, 620),
            )
            webview.start()
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
