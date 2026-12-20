"""Finder 启动入口。启动日志和用户文件一律保存在应用包以外。"""
import os
from pathlib import Path
import subprocess
import sys
import traceback

CLIENT = Path(__file__).resolve().parents[1]
ROOT = CLIENT.parent


def main():
    os.umask(0o077)
    # 内嵌解释器可能把 MacOS/Jixue 当作 sys.executable，子进程必须用普通 Python。
    sys.executable = str(ROOT / "python/bin/python3.11")
    sys.path.insert(0, str(CLIENT))
    logs = Path.home() / "Library/Logs/记学"
    logs.mkdir(parents=True, exist_ok=True)
    log = logs / "startup.log"
    with log.open("a", encoding="utf-8", buffering=1) as output:
        sys.stderr = output
        try:
            import launch_client
            if sys.argv[1:] == ["--self-test"]:
                from macos import desktop
                desktop.configure(ROOT)
                from webview.platforms import cocoa
                if cocoa.renderer != "wkwebview":
                    raise RuntimeError("无法加载 WKWebView")
                for test in ("smoke_vision.py", "smoke_pipeline.py"):
                    subprocess.run([sys.executable, str(CLIENT / "macos" / test)], check=True)
                return 0
            result = launch_client.main()
        except Exception:
            traceback.print_exc()
            result = 1
        finally:
            sys.stderr = sys.__stderr__
    if result and len(sys.argv) == 1:
        from AppKit import NSAlert
        alert = NSAlert.alloc().init()
        alert.setMessageText_("记学未能启动")
        alert.setInformativeText_(f"请检查课程目录和剩余磁盘空间。启动日志在 {log}")
        alert.runModal()
    return result


if __name__ == "__main__":
    raise SystemExit(main())
