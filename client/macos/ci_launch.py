#!/usr/bin/env python3
"""用 macOS 系统 Python 检查已打包应用。用法：python3 ci_launch.py /path/to/记学.app"""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
import runpy
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
import traceback
from urllib.request import ProxyHandler, build_opener

SCRIPT = Path(__file__).resolve()
LOCAL = build_opener(ProxyHandler({}))


class CheckFailed(Exception):
    pass


def check_window(pid):
    """在包内 Python 用 Quartz 读取窗口几何信息，不要求录屏或辅助功能权限。"""
    import Quartz as q

    options = q.kCGWindowListOptionOnScreenOnly | q.kCGWindowListExcludeDesktopElements
    for item in q.CGWindowListCopyWindowInfo(options, q.kCGNullWindowID) or ():
        if item[q.kCGWindowOwnerPID] != pid or item[q.kCGWindowLayer] != 0:
            continue
        bounds = item[q.kCGWindowBounds]
        if bounds["Width"] >= 900 and bounds["Height"] >= 580 and item[q.kCGWindowAlpha] > 0:
            return 0
    return 1


# 在真实工作台渲染后等两帧，并调用一个只返回内存中字符串的桌面方法。
# 不打开选取器、不访问教学网，返回给测试进程的只有固定的检查项名称。
PAGE_CHECK = """
(() => {
  if (document.readyState !== 'complete' || location.href !== EXPECTED_URL ||
      document.title !== '视频加工 · 记学') return 'route';
  for (const id of ['page-workspace', 'btnStart']) {
    const el = document.getElementById(id);
    if (!el || !el.offsetWidth || !el.offsetHeight ||
        getComputedStyle(el).visibility !== 'visible') return 'layout';
  }
  const backend = document.getElementById('backend');
  const status = document.getElementById('notesBackendStatus')?.textContent || '';
  if (!backend?.disabled || backend.value !== 'api' ||
      !status.includes('云端') || !status.includes('Mac')) return 'backend';
  const api = window.pywebview?.api;
  if (typeof api?.choose_file !== 'function' ||
      typeof api?.pku_get_last_videolist !== 'function') return 'bridge';
  if (!window.__jixueProbe) {
    window.__jixueProbe = 'paint';
    requestAnimationFrame(() => requestAnimationFrame(() => {
      window.__jixueProbe = 'bridge';
      api.pku_get_last_videolist().then(value => {
        if (typeof value === 'string' && value.length) window.__jixueProbe = 'ok';
      });
    }));
  }
  return window.__jixueProbe;
})()
"""


def check_page(port, vault):
    """由包内 Python 调用原始入口，只给 webview.start 加一个后台观察者。"""
    import webview
    from PyObjCTools import AppHelper
    from webview.platforms.cocoa import BrowserView

    entry = Path.cwd() / "client/macos/main.py"
    sys.argv = [str(entry), "--port", str(port), "--vault", str(vault)]
    original_start = webview.start
    passed = threading.Event()

    def observe(window):
        visible = threading.Event()

        def inspect_view():
            view = BrowserView.instances[window.uid]
            if (view.window.isVisible() and not view.window.isMiniaturized()
                    and view.window.contentView() == view.webview and not view.webview.isLoading()):
                visible.set()

        try:
            if not window.events.loaded.wait(30):
                return
            # AppKit 对象只能在主线程访问，evaluate_js 则必须在后台线程等待。
            AppHelper.callAfter(inspect_view)
            if not visible.wait(5):
                return
            print("CI:visible", flush=True)
            url = f"http://127.0.0.1:{port}/#/workspace"
            script = PAGE_CHECK.replace("EXPECTED_URL", json.dumps(url))
            deadline = time.monotonic() + 25
            while time.monotonic() < deadline:
                state = window.evaluate_js(script)
                if state == "ok":
                    passed.set()
                    return
                if state in ("route", "layout", "backend", "paint", "bridge"):
                    print("CI:" + state, flush=True)
                time.sleep(.25)
        finally:
            window.destroy()

    def start(**options):
        return original_start(func=observe, args=(webview.windows[0],), **options)

    webview.start = start
    # run_path 不会像 Python 脚本入口一样把脚本所在目录放进 sys.path。
    sys.path.insert(0, str(entry.parent))
    result = runpy.run_path(str(entry))["main"]()
    return result or int(not passed.is_set())


def check_launcher(proc, port, vault):
    base = f"http://127.0.0.1:{port}"
    startup = vault.parent / "Library/Logs/记学/startup.log"

    def get(path):
        with LOCAL.open(base + path, timeout=2) as response:
            return json.load(response)

    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        if proc.poll() is not None:
            raise CheckFailed(f"启动器提前退出，退出码 {proc.returncode}")
        if startup.is_file() and "[pywebview] loaded event fired" in startup.read_text(errors="replace"):
            break
        time.sleep(.25)
    else:
        raise CheckFailed("WKWebView 未完成首次导航和脚本注入")

    status = get("/api/vault/status")
    if (status.get("local_client") is not True or status.get("api_rev") != 5
            or Path(status["vault_dir"]).resolve() != vault):
        raise CheckFailed("本地服务版本或临时课程库不匹配")
    system = get("/api/system")
    if not all(system.get(k) is True for k in ("notes_api_only", "notes_pipeline", "asr_available")):
        raise CheckFailed("Mac 生成组件未就绪")
    if subprocess.run(["/usr/bin/pgrep", "-P", str(proc.pid), "-f", "/client/worker[.]py"],
                      stdout=subprocess.DEVNULL, timeout=5).returncode:
        raise CheckFailed("未找到启动器的 Worker 子进程")


def stop_app(proc):
    """只终止本次启动的应用和两个直属 Python 服务，不向 WebKit 系统进程发信号。"""
    if proc.poll() is not None:
        return
    children = subprocess.run(
        ["/usr/bin/pgrep", "-P", str(proc.pid), "-f", "/client/(server|worker)[.]py"],
        text=True, capture_output=True, timeout=5)
    if children.returncode not in (0, 1):
        raise CheckFailed("无法查询启动器的后台服务")
    services = [int(value) for value in children.stdout.split()]
    for pid in services:
        try:
            if os.getpgid(pid) == proc.pid:
                os.kill(pid, signal.SIGTERM)
        except ProcessLookupError:
            pass
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait(timeout=5)
    # 子进程退出与父进程回收异步完成，检查服务是否仍在运行。
    for _ in range(30):
        if not services:
            return
        info = subprocess.run(
            ["/bin/ps", "-p", ",".join(map(str, services)), "-o", "pgid=,stat="],
            text=True, capture_output=True, timeout=5)
        if info.returncode not in (0, 1):
            raise CheckFailed("无法确认服务已退出")
        if not any(group == str(proc.pid) and not state.startswith("Z")
                   for group, state in (line.split() for line in info.stdout.splitlines() if line.strip())):
            return
        time.sleep(.1)
    raise CheckFailed("本次启动的后台服务仍在运行")


def diagnose(home):
    # 日志可能包含目录、URL 或服务响应。只输出检查项、源码文件名、行号和异常类型。
    for file in [home / "console.log", *(home / "Library").glob("*/记学/*.log")]:
        data = file.read_text(errors="replace")[-20000:]
        stages = re.findall(r"^CI:(visible|route|layout|backend|paint|bridge)$", data, re.M)
        frames = re.findall(r'File "[^"\n]*/([\w.]+\.py)", line (\d+)', data)
        errors = re.findall(r"^([A-Za-z.]+(?:Error|Exception)):", data, re.M)
        if stages:
            print("最后检查项", stages[-1])
        for name, line in frames[-5:]:
            print(f"  {name}:{line}")
        if errors:
            print("异常类型", errors[-1])


def exercise(app, home, probe):
    contents = app / "Contents"
    resources = contents / "Resources"
    python = resources / "python/bin/python3.11"
    vault = home / "courses"
    vault.mkdir()
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    # 不将 CI 的密钥、代理或 Python 环境传给应用。网关指向本机未使用的端口。
    env = dict(HOME=str(home), CFFIXED_USER_HOME=str(home), TMPDIR=str(home) + "/",
               PATH="/usr/bin:/bin:/usr/sbin:/sbin", LANG="en_US.UTF-8",
               PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYWEBVIEW_LOG="DEBUG",
               L2T_GATEWAY_URL="https://127.0.0.1:1")
    if probe:
        cmd = [python, SCRIPT, "--page", str(port), vault]
    else:
        cmd = [contents / "MacOS/Jixue", "--port", str(port), "--vault", vault]
    with (home / "console.log").open("wb") as log:
        proc = subprocess.Popen(cmd, cwd=resources, env=env, stdout=log, stderr=log,
                                start_new_session=True)
        try:
            if probe:
                if proc.wait(timeout=90) != 0:
                    raise CheckFailed(f"工作台页面或桌面桥验证失败，退出码 {proc.returncode}")
            else:
                check_launcher(proc, port, vault)
                print("已确认独立进程下的页面加载、本地 API 和 Worker", flush=True)
                visible = subprocess.run([python, SCRIPT, "--window", str(proc.pid)], env=env,
                                         cwd=resources, stdout=log, stderr=log, timeout=35)
                if visible.returncode or proc.poll() is not None:
                    raise CheckFailed("Quartz 未找到该启动器的在屏主窗口")
                print("Quartz 已确认原始启动器拥有可见主窗口", flush=True)
        finally:
            print("正在回收本次测试进程", flush=True)
            stop_app(proc)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("app", type=Path)
    args = parser.parse_args()
    app = args.app.resolve()
    if sys.platform != "darwin" or not (app / "Contents/MacOS/Jixue").is_file():
        parser.error("请在 macOS 桌面会话中传入解压后的记学.app 路径")
    failed = False
    for probe, label in [(False, "原包启动器、服务、Worker 和主窗口"),
                         (True, "WKWebView、视频加工页面和桌面桥")]:
        with tempfile.TemporaryDirectory(prefix="jixue-ci-") as temp:
            home = Path(temp).resolve()
            try:
                exercise(app, home, probe)
            except Exception as error:
                reason = str(error) if isinstance(error, CheckFailed) else type(error).__name__
                print(f"未通过 · {label} · {reason}", flush=True)
                for frame in traceback.extract_tb(error.__traceback__)[-6:]:
                    print(f"  {Path(frame.filename).name}:{frame.lineno} {frame.name}")
                if isinstance(error, OSError):
                    print("系统错误码", error.errno)
                diagnose(home)
                failed = True
            else:
                print(f"通过 · {label}", flush=True)
    return int(failed)


if __name__ == "__main__":
    if sys.argv[1:2] == ["--window"]:
        raise SystemExit(check_window(int(sys.argv[2])))
    if sys.argv[1:2] == ["--page"]:
        raise SystemExit(check_page(int(sys.argv[2]), sys.argv[3]))
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    raise SystemExit(main())
