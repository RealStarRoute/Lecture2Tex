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
        screen = None
        try:
            if (ROOT / "mac_version").exists() and "--self-test" not in sys.argv:
                import mac_update
                if len(sys.argv) == 1:
                    # Do not import the bundled app package ahead of the selected hot update.
                    import runpy
                    screen = runpy.run_path(str(CLIENT / "app/startup_screen.py"))["connect"](ROOT, False)
                home = Path.home() / "Library/Application Support/记学/热更新"
                try:
                    selected = mac_update.select(ROOT, home, (ROOT / "mac_origin").read_text().strip(), output)
                    sys.path.insert(0, str(selected / "client"))
                except BlockingIOError:
                    return 0
                except Exception:
                    traceback.print_exc()
            import launch_client
            if sys.argv[1:] == ["--self-test"]:
                from macos import desktop
                desktop.configure(ROOT)
                from webview.platforms import cocoa
                if cocoa.renderer != "wkwebview":
                    raise RuntimeError("无法加载 WKWebView")
                if (ROOT / "online.json").is_file():
                    from macos import online
                    online.self_test()
                    return 0
                for test in ("smoke_vision.py", "smoke_pipeline.py"):
                    subprocess.run([sys.executable, str(CLIENT / "macos" / test)], check=True)
                return 0
            if screen and "startup" in launch_client.main.__code__.co_varnames:
                screen.update(29, "正在初始化记学…")
                result = launch_client.main(startup=screen)
            else:
                if screen:
                    screen.finish()
                result = launch_client.main()
        except Exception:
            traceback.print_exc()
            result = 1
        finally:
            if screen:
                screen.finish()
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
