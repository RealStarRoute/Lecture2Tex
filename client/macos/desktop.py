"""macOS 桌面环境。应用资源只读，业务脚本仍使用普通 Python 解释器。"""
from __future__ import annotations

import inspect
import os
from pathlib import Path
import shutil
import sys
import tempfile
import urllib.parse
from threading import Event
from types import SimpleNamespace


def configure(repo: Path) -> Path:
    from app import student_storage

    support = Path.home() / "Library/Application Support/记学"
    support.mkdir(mode=0o700, parents=True, exist_ok=True)
    # 在导入配置、队列和课程库模块前确定位置，所有子进程继承相同路径。
    env = os.environ
    # Finder 或终端继承的首轮完成标记不能代表本次任务，尤其不能复用旧板页的 OCR。
    for key in ("L2T_GENERATED_HUB_URL", "L2T_GENERATED_HUB_TOKEN", "OCR_PASS1_READY",
                "L2T_CAPTURE_PREVIEW_DIR", "JIXUE_ASR_OCR_BARRIER"):
        env.pop(key, None)
    import platform
    try:
        ram = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (OSError, ValueError, AttributeError):
        ram = 0
    fast = platform.machine() == "arm64" and ram >= 16 * 1024 ** 3
    env.update(
        JIXUE_CONFIG_DIR=str(support), PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1",
        PY=sys.executable, ASR_PY=sys.executable, ASR_BACKEND="api", ASR_MODE="filetrans",
        L2T_CPU_ONLY="1", BOARDSCAN_NVDEC="0",
        JIXUE_MAC_MPS=env.get("JIXUE_MAC_MPS", "auto"), PYTORCH_ENABLE_MPS_FALLBACK="1", WRITER_BACKEND="dsh_remote",
        WEBUI_WORKER_CONCURRENCY="1", SCAN_WORKERS="1", BOARDSCAN_RENDER_MAX_FRAMES="24" if fast else "16",
        JIXUE_MAC_PREFETCH="1" if fast else "0", JIXUE_MAC_AUDIO_STREAM="1",
        YOLO_CONFIG_DIR=str(support), MPLCONFIGDIR=str(support / "Matplotlib"),
        YOLO_AUTOINSTALL="false", YOLO_OFFLINE="true",
    )
    tools = repo / "tools/bin"
    env["PATH"] = os.pathsep.join([str(tools), "/opt/homebrew/bin", "/usr/local/bin",
                                  env.get("PATH", os.defpath)])
    if (tools / "tectonic").is_file():
        env["TECTONIC"] = str(tools / "tectonic")
    if (repo / "tex-cache").is_dir():
        target = support / "Tectonic-v33"
        if not target.exists():
            # 不让并发启动或拷贝中断留下半套字体和宏包。
            with tempfile.TemporaryDirectory(dir=support) as tmp:
                stage = Path(tmp) / "cache"
                shutil.copytree(repo / "tex-cache", stage)
                try:
                    stage.rename(target)
                except OSError:
                    if not target.is_dir():
                        raise
        env["TECTONIC_CACHE_DIR"] = str(target)
    if (repo / "online.json").is_file():
        from macos import online
        online.configure(support)
    student_storage.configure()
    return support


def allow_bridge(url: str, base: str) -> bool:
    """仅向当前工作台和教学网开放桌面操作。"""
    try:
        page = urllib.parse.urlsplit(url or "")
        return (f"{page.scheme}://{page.netloc}" == base or (
            page.scheme == "https" and page.port in (443, None)
            and page.hostname in {"course.pku.edu.cn", "onlineroomse.pku.edu.cn"}))
    except ValueError:
        return False


def bridge(actions, get_window, *, player=False):
    """在实际调用时检查当前窗口，避免其他网页沿用教学网的桌面权限。"""
    def checked(method):
        def invoke(*args, **kwargs):
            window = get_window()
            if method.__name__.endswith("_cred"):
                if window is actions._window and actions._is_iaaa_page():
                    return method(*args, **kwargs)
                raise PermissionError("仅允许统一认证页面操作钥匙串")
            if not window or not allow_bridge(window.get_current_url(), actions._base):
                raise PermissionError("此页面没有记学桌面权限")
            return method(*args, **kwargs)
        # pywebview 检查方法签名并去掉第一个 self 参数。
        invoke.__signature__ = inspect.signature(method.__func__)
        return invoke

    api = SimpleNamespace()
    for name, method in inspect.getmembers(actions, inspect.ismethod):
        if name.startswith("_"):
            continue
        if player and name != "pku_stream_captured":
            continue
        setattr(api, name, checked(method))
    return api


def install_script(window, source: str) -> bool:
    """pywebview 6.2.1 的 WKWebView 必须在主线程访问。失败时沿用 loaded 回调。"""
    import WebKit
    from PyObjCTools import AppHelper
    from webview.platforms.cocoa import BrowserView

    ready = Event()
    success = False

    def register():
        nonlocal success
        try:
            view = BrowserView.instances[window.uid].webview
            script = WebKit.WKUserScript.alloc().initWithSource_injectionTime_forMainFrameOnly_(
                source, WebKit.WKUserScriptInjectionTimeAtDocumentStart, False)
            view.configuration().userContentController().addUserScript_(script)
            success = True
        except Exception as exc:
            print(f"教学网脚本将改在页面载入后运行：{exc}", file=sys.stderr)
        finally:
            ready.set()

    AppHelper.callAfter(register)
    return ready.wait(3) and success


def menu(actions, base: str, pku_url: str):
    from webview.menu import Menu, MenuAction, MenuSeparator

    def go(title, path):
        return MenuAction(title, lambda: actions._window.load_url(base + path))

    return [Menu("学习", [
        go("视频加工", "/#/workspace"),
        go("课程讲义", "/#/courses"),
        go("联动阅读器", "/reader.html"),
        MenuAction("北大教学网", lambda: actions._window.load_url(pku_url)),
        MenuSeparator(),
        MenuAction("打开课程资料", lambda: actions.pku_storage("open", "vault")),
        MenuAction("打开导出讲义", lambda: actions.pku_storage("open", "exports")),
        MenuAction("选择其他讲义库…", actions.open_vault),
    ])]
