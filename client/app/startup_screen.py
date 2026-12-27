"""Desktop startup window. The fixed recovery launcher survives the exit-42 handoff."""
import atexit
import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time


class Screen:
    handoff = False
    done = False

    def __init__(self, folder):
        self.folder = folder
        self.percent = 0

    def update(self, percent, label):
        if self.done or percent <= self.percent:
            return
        self.percent = percent
        try:
            tmp = self.folder / "progress.tmp"
            tmp.write_text(json.dumps([percent, label]), encoding="utf8")
            tmp.replace(self.folder / "progress")
        except OSError:
            pass  # Progress reporting must not interrupt an atomic update.

    def download(self, percent, *_):
        self.update(6 + int(percent * .2), "正在校验更新…" if percent >= 99
                    else f"正在下载更新 · {percent}%")

    def finish(self):
        if not self.done and not self.handoff:
            self.done = True
            try:
                (self.folder / "done").touch()
            except OSError:
                pass


def connect(root, restarting):
    # Only one update_boot.py owns .boot.lock. Both child processes have the same parent.
    mac = sys.platform == "darwin"
    parent = os.getpid() if mac else os.getppid()
    storage = Path.home() / "Library/Application Support/记学" if mac else root / ".updates"
    folder = storage / f"startup-{parent}"
    folder.mkdir(parents=True, exist_ok=True)
    screen = Screen(folder)
    if not restarting or not (folder / "running").exists():
        for name in ("done", "manual", "closed", "progress", "visible", "running", "geometry"):
            (folder / name).unlink(missing_ok=True)
        screen.update(4, "正在检查更新…")
        proc = subprocess.Popen([sys.executable, "-Es", "-X", "utf8", "-m", "client.app.startup_screen",
                          str(folder), str(parent)], cwd=root, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
        # Do not let an update overwrite modules while the splash imports them.
        until = time.monotonic() + 6
        while not (folder / "visible").exists() and time.monotonic() < until:
            if proc.poll() is not None:
                return None
            time.sleep(.04)
    atexit.register(screen.finish)
    return screen


def run(folder, parent):
    import ctypes
    import webview
    from client.launch_client import _PKU_BOOT_HTML, _PORTAL_SIZE
    mac = sys.platform == "darwin"
    handle = None
    if mac:
        import AppKit
        AppKit.NSApplication.sharedApplication().setActivationPolicy_(AppKit.NSApplicationActivationPolicyAccessory)
    else:
        api = ctypes.windll.kernel32
        api.OpenProcess.restype = ctypes.c_void_p
        handle = ctypes.c_void_p(api.OpenProcess(0x100000, False, parent))
    html = _PKU_BOOT_HTML.replace("正在连接北大教学网…", "正在启动记学…")
    win = webview.create_window("记学 × 北大教学网", html=html, hidden=True,
                                background_color="#fffcf7", **_PORTAL_SIZE)
    visible = False

    def opacity(value):
        if mac:
            from PyObjCTools import AppHelper
            from webview.platforms.cocoa import BrowserView
            AppHelper.callAfter(lambda: BrowserView.instances[win.uid].window.setAlphaValue_(value))
        else:
            from System import Action
            win.native.Invoke(Action(lambda: setattr(win.native, "Opacity", value)))

    def closed():
        if visible and not (folder / "done").exists():
            (folder / "closed").touch()
    win.events.closed += closed
    def watch():
        nonlocal visible
        try:
            if not win.events.loaded.wait(12):
                return
            last = geometry = None
            deadline = time.monotonic() + 240
            while not win.events.closed.is_set() and not (folder / "done").exists() and time.monotonic() < deadline:
                if (mac and os.getppid() != parent) or (handle and api.WaitForSingleObject(handle, 0) == 0):
                    break
                try:
                    progress = (folder / "progress").read_text("utf8")
                    if progress != last:
                        pct, label = json.loads(progress)
                        win.evaluate_js(f"document.getElementById('bar').style.width='{int(pct)}%';"
                                        f"document.getElementById('status').textContent={json.dumps(label)}")
                        last = progress
                    if not visible:
                        # A hidden WebView2 does not paint. Warm the compositor before exposing it.
                        opacity(0.0)
                        try:
                            win.show()
                            win.evaluate_js("requestAnimationFrame(()=>requestAnimationFrame(()=>window.painted=true));true")
                            until = time.monotonic() + 2
                            while time.monotonic() < until and not win.evaluate_js("!!window.painted"):
                                time.sleep(.04)
                            time.sleep(.22)
                        finally:
                            opacity(1.0)
                        visible = True
                        (folder / "visible").touch()
                    if win.evaluate_js("Boolean(window.manual)") and not (folder / "manual").exists():
                        (folder / "manual").touch()
                    bounds = [win.width, win.height, win.x, win.y, not mac and str(win.native.WindowState) == "Maximized"]
                    if geometry != bounds and bounds[0] >= 960 and bounds[1] >= 640:
                        (folder / "geometry").write_text(json.dumps(bounds), "utf8")
                        geometry = bounds
                except (ValueError, OSError):
                    pass
                time.sleep(.12)
        finally:
            if not win.events.closed.is_set():
                visible = False
                win.destroy()
    (folder / "running").touch()
    with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as profile:
        webview.start(watch, gui="cocoa" if mac else "edgechromium", storage_path=profile, private_mode=True)
    if handle:
        api.CloseHandle(handle)
    if (folder / "done").exists():
        for name in ("visible", "running", "done", "manual", "closed", "geometry", "progress", "progress.tmp"):
            (folder / name).unlink(missing_ok=True)
        try:
            folder.rmdir()
        except OSError:
            pass


if __name__ == "__main__":
    run(Path(sys.argv[1]), int(sys.argv[2]))
