#!/usr/bin/env python3
"""启动本地工作台和任务 Worker，内置系统浏览器浏览 PKU-Art 增强版北大教学网。"""
from __future__ import annotations

import argparse
import atexit
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
import shutil
import signal
import socket
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
from urllib.request import ProxyHandler, Request, build_opener

CLIENT = Path(__file__).resolve().parent
REPO = CLIENT.parent
EXPECTED_API_REV = 5
PKU_HOME_URL = "https://course.pku.edu.cn/webapps/portal/execute/tabs/tabAction?tab_tab_group_id=_1_1"
_PORTAL_SIZE = dict(width=1400, height=880, min_size=(960, 640))
_PKU_BOOT_HTML = """<!DOCTYPE html><html lang="zh-CN"><meta charset="utf-8"><style>
body{margin:0;height:100vh;overflow:hidden;background:linear-gradient(#fffcf7,#f9f4ec);
font:15px -apple-system,'PingFang SC','Microsoft YaHei',sans-serif;color:#736562}
main{position:absolute;left:50%;top:43%;transform:translate(-50%,-50%);width:clamp(340px,34vw,520px);text-align:center}
h1{margin:0;color:#8e1b25;font:700 clamp(80px,11vh,124px)/1.25 'Songti SC','STSong','SimSun',serif;letter-spacing:.18em;text-indent:.18em}
.sub{font-size:16px;letter-spacing:.45em;text-indent:.45em;color:#79484a;margin:18px 0 7vh}
.track{height:4px;overflow:hidden;border-radius:5px;background:#e8dcd5}
#bar{height:100%;width:12%;background:linear-gradient(90deg,#871621,#ca5250);border-radius:inherit;transition:width .35s}
p{margin:20px 0 0;letter-spacing:.08em}
button{position:absolute;right:3vw;bottom:4vh;border:0;background:none;color:#86222b;cursor:pointer;font:inherit}
button:hover{text-decoration:underline}
svg{position:absolute;width:100%;height:54vh;bottom:0;pointer-events:none}
</style><svg viewBox="0 0 1440 480" preserveAspectRatio="none" aria-hidden="true">
<circle cx="1190" cy="164" r="88" fill="#df7d61" opacity=".13"/>
<path fill="#eee5dc" d="M0 228Q100 160 185 222T440 285T780 314Q920 310 1040 251T1220 228Q1320 245 1440 169V334H0Z"/>
<path fill="#e5d8ce" d="M0 258Q62 238 180 275T445 330L0 350M1440 213Q1390 210 1290 255T1060 308L866 344H1440Z"/>
<g fill="#a4645b" opacity=".66" transform="translate(1160 314)">
<path d="M-22 16L-10 -195H10L22 16Z M-16 -195L0 -213L16 -195Z M-2 -205L0 -238L2 -205Z"/>
<path transform="translate(0 -10) scale(1.000 1)" d="M-39 0Q-27 0 -19 -9H19Q27 0 39 0L28 4H-28Z"/><path transform="translate(0 -25) scale(0.967 1)" d="M-39 0Q-27 0 -19 -9H19Q27 0 39 0L28 4H-28Z"/><path transform="translate(0 -40) scale(0.934 1)" d="M-39 0Q-27 0 -19 -9H19Q27 0 39 0L28 4H-28Z"/><path transform="translate(0 -55) scale(0.901 1)" d="M-39 0Q-27 0 -19 -9H19Q27 0 39 0L28 4H-28Z"/><path transform="translate(0 -70) scale(0.868 1)" d="M-39 0Q-27 0 -19 -9H19Q27 0 39 0L28 4H-28Z"/><path transform="translate(0 -85) scale(0.835 1)" d="M-39 0Q-27 0 -19 -9H19Q27 0 39 0L28 4H-28Z"/><path transform="translate(0 -100) scale(0.802 1)" d="M-39 0Q-27 0 -19 -9H19Q27 0 39 0L28 4H-28Z"/><path transform="translate(0 -115) scale(0.769 1)" d="M-39 0Q-27 0 -19 -9H19Q27 0 39 0L28 4H-28Z"/><path transform="translate(0 -130) scale(0.736 1)" d="M-39 0Q-27 0 -19 -9H19Q27 0 39 0L28 4H-28Z"/><path transform="translate(0 -145) scale(0.703 1)" d="M-39 0Q-27 0 -19 -9H19Q27 0 39 0L28 4H-28Z"/><path transform="translate(0 -160) scale(0.670 1)" d="M-39 0Q-27 0 -19 -9H19Q27 0 39 0L28 4H-28Z"/><path transform="translate(0 -175) scale(0.637 1)" d="M-39 0Q-27 0 -19 -9H19Q27 0 39 0L28 4H-28Z"/><path transform="translate(0 -190) scale(0.604 1)" d="M-39 0Q-27 0 -19 -9H19Q27 0 39 0L28 4H-28Z"/>
</g>
<path fill="#c8aaa0" d="M1440 269Q1320 305 1250 300T1110 310T932 334H1440ZM0 289Q72 288 146 312T362 334H0Z"/>
<g stroke="#b28a80" opacity=".46"><path d="M0 334H1440M58 351H325M148 364H410M1030 345H1360M1080 354H1220M1120 365H1190M1100 374H1160M1130 389H1180M1132 402H1152"/></g>
</svg><main><h1>记学</h1><div class="sub">北大教学网</div>
<div class="track"><div id="bar"></div></div>
<p id="status" role="status">正在连接北大教学网…</p></main>
<button hidden onclick="window.manual=true">直接显示教学网 →</button>
<script>setTimeout(()=>document.querySelector('button').hidden=false,4000)</script></html>"""


def _show_portal(win, splash=None, startup=None):
    """Keep redirects in the real, hidden browser. Never proxy the sign-in form."""
    finished = threading.Event()
    lock = threading.Lock()

    maximized = threading.Event()
    if splash:
        splash.events.maximized += maximized.set
        splash.events.restored += maximized.clear

    def opacity(value, target=win):
        # Keep the login surface composited behind the splash before revealing it.
        if os.name == "nt":
            from System import Action
            target.native.Invoke(Action(lambda: setattr(target.native, "Opacity", value)))
        elif sys.platform == "darwin":
            from PyObjCTools import AppHelper
            from webview.platforms.cocoa import BrowserView
            AppHelper.callAfter(lambda: BrowserView.instances[target.uid].window.setAlphaValue_(value))

    def dismiss():
        if startup:
            startup.finish()
        else:
            splash.destroy()

    def reveal():
        with lock:
            if finished.is_set():
                return
            finished.set()
        try:
            try:
                if startup:
                    width, height, x, y, full = json.loads((startup.folder / "geometry").read_text("utf8"))
                    if width < 960 or height < 640:
                        raise ValueError("minimized window")
                    if full:
                        maximized.set()
                else:
                    width, height, x, y = splash.width, splash.height, splash.x, splash.y
                if not maximized.is_set():
                    win.resize(width, height)
                    win.move(x, y)
            except Exception:
                pass  # Some window managers do not expose geometry.
            try:
                opacity(.01)
            except Exception:
                pass
            try:
                win.show()
                if maximized.is_set():
                    win.maximize()
                time.sleep(.65)
            finally:
                opacity(1.0)
                time.sleep(.15)
        finally:
            dismiss()

    def close():
        if not finished.is_set():
            finished.set()
            win.destroy()

    if splash:
        splash.events.closed += close
    win.events.closed += lambda: None if finished.is_set() else dismiss()

    def monitor():
        deadline = time.monotonic() + 90
        last, since, progress = "", time.monotonic(), 12
        while not finished.wait(.18) and time.monotonic() < deadline:
            try:
                if startup and (startup.folder / "closed").exists():
                    close()
                    return
                if ((startup and (startup.folder / "manual").exists()) or
                        (splash and splash.evaluate_js("Boolean(window.manual)"))):
                    break
                if not win.events.loaded.is_set():
                    continue
                url = urllib.parse.urlsplit(win.get_current_url() or "")
                if url.scheme != "https":
                    continue
                if url.path != last:
                    last, since = url.path, time.monotonic()
                state = win.evaluate_js("""(() => {
                    if (document.readyState === 'loading') return 'loading';
                    if (window.__jxManualLogin) return 'manual';
                    if (location.hostname === 'iaaa.pku.edu.cn' &&
                        [...document.querySelectorAll('#valid_code,#sms_code,#otp_code,#captcha,input[autocomplete="one-time-code"]')]
                        .some(e=>e.getClientRects().length && (e.matches('input,img') || e.textContent.trim()))) return 'manual';
                    if (location.hostname === 'iaaa.pku.edu.cn' &&
                        [...document.querySelectorAll('#msg,.error')].some(e=>e.getClientRects().length &&
                        /错误|失败|不正确|已锁定|已过期/.test(e.textContent))) return 'manual';
                    if (location.hostname === 'course.pku.edu.cn' &&
                        location.pathname.includes('/portal/') && document.readyState === 'complete') return 'home';
                    return 'waiting';
                })()""")
                if state == "manual":
                    break
                if state == "home":
                    stage, label = 100, "正在打开我的课程…"
                elif url.hostname == "iaaa.pku.edu.cn":
                    stage, label = 68, "正在验证身份…"
                elif "/portal/" in url.path:
                    stage, label = 88, "正在加载课程…"
                else:
                    stage, label = 36, "正在检查登录状态…"
                if stage > progress:
                    if startup:
                        startup.update(stage, label)
                    else:
                        splash.evaluate_js(f"document.getElementById('bar').style.width='{stage}%';"
                                           f"document.getElementById('status').textContent='{label}'")
                    progress = stage
                if state == "home":
                    finished.wait(.38)
                    break
                if (state == "waiting" and url.path in ("/webapps/login/", "/iaaa/oauth.jsp")
                        and win.events.loaded.is_set() and time.monotonic() - since > 18):
                    break
            except Exception:
                # A navigation may have destroyed the previous JavaScript context.
                continue
        reveal()

    def start():
        watchdog.start()
        if splash:
            splash.events.loaded.wait(8)
            if not finished.is_set():
                try:
                    opacity(0.0, splash)
                    splash.show()
                    time.sleep(.65)
                finally:
                    opacity(1.0, splash)
        threading.Thread(target=monitor, daemon=True).start()

    watchdog = threading.Timer(92, reveal)
    watchdog.daemon = True
    win.events.shown += start


OPENER = build_opener(ProxyHandler({}))
_LOCAL_HTTP_TLS = threading.local()
_REQUESTS_MOD = None


def _local_client_ready(base: str, vault: Path) -> bool:
    try:
        with OPENER.open(base + "/api/vault/status", timeout=1.5) as response:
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
    try:
        process.terminate()
    except OSError:
        return
    try:
        process.wait(timeout=5)
    except subprocess.TimeoutExpired:
        try:
            process.kill()
            process.wait(timeout=5)
        except (OSError, subprocess.TimeoutExpired):
            pass


def _find_orphaned_mac_children(ps_output: str, self_pid: int) -> list[int]:
    """解析 `ps -o pid=,ppid=,command=`，只挑选已成孤儿（ppid=1）的旧版记学 worker/server。"""
    pids: list[int] = []
    for raw in ps_output.splitlines():
        parts = raw.strip().split(None, 2)
        if len(parts) < 3:
            continue
        try:
            pid = int(parts[0])
            ppid = int(parts[1])
        except ValueError:
            continue
        cmd = parts[2]
        if pid <= 1 or pid == self_pid or ppid != 1:
            continue
        if ("记学.app/" not in cmd and "Application Support/记学/" not in cmd):
            continue
        if "client/worker.py" in cmd or "client/server.py" in cmd:
            pids.append(pid)
    return pids


def _reap_orphaned_mac_children() -> list[int]:
    """清理上一次 macOS 退出（如 Cmd+Q）遗留的孤儿 worker/server，防止旧版本 worker 抢占新队列任务。"""
    if sys.platform != "darwin":
        return []
    try:
        uid = str(os.getuid())
        proc = subprocess.run(
            ["ps", "-u", uid, "-o", "pid=,ppid=,command="],
            capture_output=True, text=True, timeout=5,
        )
        if proc.returncode != 0:
            return []
    except (OSError, subprocess.SubprocessError):
        return []
    targets = _find_orphaned_mac_children(proc.stdout or "", os.getpid())
    if not targets:
        return []
    for pid in targets:
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass
    deadline = time.monotonic() + 1.5
    alive = list(targets)
    while alive and time.monotonic() < deadline:
        remaining = []
        for pid in alive:
            try:
                os.kill(pid, 0)
                remaining.append(pid)
            except OSError:
                pass
        alive = remaining
        if alive:
            time.sleep(0.1)
    for pid in alive:
        try:
            os.kill(pid, signal.SIGKILL)
        except OSError:
            pass
    print(f"[launch] 已清理 {len(targets)} 个残留旧版后台进程：{targets}", file=sys.stderr, flush=True)
    return targets


def _pick_path(window, folder=False):
    import webview
    mode = webview.FileDialog.FOLDER if folder else webview.FileDialog.OPEN
    paths = window.create_file_dialog(mode, allow_multiple=False)
    return paths[0] if paths else ""


def _local_session():
    global _REQUESTS_MOD
    if _REQUESTS_MOD is None:
        try:
            import requests
            _REQUESTS_MOD = requests
        except Exception:
            _REQUESTS_MOD = False
    if not _REQUESTS_MOD:
        return None
    sess = getattr(_LOCAL_HTTP_TLS, "sess", None)
    if sess is None:
        sess = _REQUESTS_MOD.Session()
        sess.trust_env = False
        _LOCAL_HTTP_TLS.sess = sess
    return sess


def _extract_http_error(resp_or_exc) -> str:
    try:
        if hasattr(resp_or_exc, "json"):
            data = resp_or_exc.json()
            if isinstance(data, dict) and data.get("error"):
                return str(data["error"])
    except Exception:
        pass
    try:
        if hasattr(resp_or_exc, "read"):
            raw = resp_or_exc.read().decode("utf-8", errors="replace")
            data = json.loads(raw)
            if isinstance(data, dict) and data.get("error"):
                return str(data["error"])
            if raw.strip():
                return raw.strip()[:240]
    except Exception:
        pass
    return ""


def _get_local_json(base: str, path: str, timeout: float = 20) -> dict:
    sess = _local_session()
    if sess is not None:
        r = sess.get(base + path, headers={"Origin": base}, timeout=timeout)
        if r.status_code >= 400:
            msg = _extract_http_error(r)
            if msg:
                raise RuntimeError(msg)
            r.raise_for_status()
        return r.json()
    req = Request(base + path, method="GET", headers={"Origin": base})
    try:
        with OPENER.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as exc:
        msg = _extract_http_error(exc)
        if msg:
            raise RuntimeError(msg) from exc
        raise


def _post_local_json(base: str, path: str, payload: dict, timeout: float = 20) -> dict:
    sess = _local_session()
    if sess is not None:
        r = sess.post(base + path, json=payload, headers={"Origin": base}, timeout=timeout)
        if r.status_code >= 400:
            msg = _extract_http_error(r)
            if msg:
                raise RuntimeError(msg)
            r.raise_for_status()
        return r.json()
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = Request(
        base + path,
        data=data,
        method="POST",
        headers={"Content-Type": "application/json", "Origin": base},
    )
    try:
        with OPENER.open(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8") or "{}")
    except urllib.error.HTTPError as exc:
        msg = _extract_http_error(exc)
        if msg:
            raise RuntimeError(msg) from exc
        raise


def _load_pku_scripts(base: str) -> tuple[str, str]:
    bridge_path = CLIENT / "web" / "js" / "pku_bridge.js"
    art_path = CLIENT / "web" / "vendor" / "pku_art.user.js"
    bridge_js = f"window.__L2T_LOCAL_BASE__ = {json.dumps(base)};\n"
    if sys.platform == "darwin":
        bridge_js += "window.__L2T_MAC__ = true;\n"
    editions_path = bridge_path.parent / "editions.js"
    if editions_path.is_file():
        bridge_js += editions_path.read_text(encoding="utf-8-sig") + "\n"
    if bridge_path.is_file():
        bridge_js += bridge_path.read_text(encoding="utf-8", errors="replace")
    dialogs_path = CLIENT / "web" / "js" / "pku_dialogs.js"
    if dialogs_path.is_file():
        bridge_js += "\n" + dialogs_path.read_text(encoding="utf-8-sig")
    art_js = art_path.read_text(encoding="utf-8", errors="replace") if art_path.is_file() else ""
    if sys.platform == "darwin" and art_js:
        portal = CLIENT / "macos" / "portal.js"
        if portal.is_file():
            import base64
            seal = (CLIENT / "web/img/pku_seal.svg").read_bytes()
            patch = portal.read_text(encoding="utf8").replace("__JX_SEAL__", base64.b64encode(seal).decode("ascii"))
            art_js = patch + "\n" + art_js
    return bridge_js, art_js


def _attach_pku_injector(win, base: str, *, include_art: bool = True) -> dict:
    bridge_js, art_js = _load_pku_scripts(base)
    if include_art:
        try:
            layout = _get_local_json(base, "/api/pku/home/layout/local", timeout=0.5)
        except Exception:
            layout = {}
        if layout.get("categories"):
            bridge_js = (
                "if (location.hostname === 'course.pku.edu.cn' && window === window.top) {\n"
                f"  window.__L2T_PKU_HOME_LAYOUT__ = {json.dumps(layout)};\n"
                "}\n" + bridge_js
            )
    art_wrapped = (
        "function __l2tRunArt(){\n"
        "  if (window.__L2T_PKU_ART_RAN__) return;\n"
        "  if (!document.head && !document.documentElement) return;\n"
        "  window.__L2T_PKU_ART_RAN__ = true;\n"
        "  try {\n" + art_js + "\n  } catch (e) { console.error('[L2T Art]', e); }\n"
        "}\n"
        "if (document.head || document.documentElement) { __l2tRunArt(); }\n"
        "else {\n"
        "  var __o = new MutationObserver(function(){\n"
        "    if (document.head || document.documentElement) { __o.disconnect(); __l2tRunArt(); }\n"
        "  });\n"
        "  __o.observe(document, { childList: true, subtree: true });\n"
        "  document.addEventListener('DOMContentLoaded', function(){ __o.disconnect(); __l2tRunArt(); }, { once: true });\n"
        "}\n"
    ) if (include_art and art_js) else ""

    combined_doc_start = (
        "(function(){\n"
        "  if (location.protocol !== 'https:' || !location.hostname.endsWith('.pku.edu.cn')) return;\n"
        "  try {\n" + bridge_js + "\n  } catch (e) { console.error('[L2T Bridge]', e); }\n"
        + art_wrapped
        + "\n})();"
    )
    registered = {"done": False}

    def _try_register_doc_start() -> bool:
        if sys.platform == "darwin" and not registered["done"]:
            from macos.desktop import install_script
            registered["done"] = install_script(win, combined_doc_start)
        if registered["done"] or os.name != "nt":
            return registered["done"]
        try:
            native = getattr(win, "native", None)
            wv = getattr(native, "webview", None) if native is not None else None
            if wv is None:
                return False
            from System import Action  # type: ignore

            def _do_add():
                try:
                    core = getattr(wv, "CoreWebView2", None)
                    if core is not None and not registered["done"]:
                        core.AddScriptToExecuteOnDocumentCreatedAsync(combined_doc_start)
                        registered["done"] = True
                except Exception:
                    pass

            if getattr(wv, "InvokeRequired", False):
                wv.BeginInvoke(Action(_do_add))
            else:
                _do_add()
            return registered["done"]
        except Exception:
            return False

    def _on_loaded():
        # 一旦 document-start 持久脚本注册成功，WebView2 会在每个新文档自动执行，
        # 这里直接 0ms 返回，彻底消除每次点击/跳转时的 IPC 阻塞延迟！
        if registered["done"]:
            return
        _try_register_doc_start()
        try:
            url = win.get_current_url() or ""
        except Exception:
            return
        host = urllib.parse.urlparse(url).hostname or ""
        if not url.startswith("https://") or not host.endswith(".pku.edu.cn"):
            return
        try:
            has_bridge = win.evaluate_js("Boolean(window.__L2T_PKU_BRIDGE_LOADED__)")
            if not has_bridge:
                win.evaluate_js(bridge_js)
            if include_art and art_js:
                has_art = win.evaluate_js("Boolean(window.__L2T_PKU_ART_RAN__)")
                if not has_art:
                    win.evaluate_js(art_wrapped)
        except Exception:
            pass

    win.events.loaded += _on_loaded
    if sys.platform == "darwin" and not include_art:
        # 子窗口可能在挂上 loaded 回调前已经载入空白页。
        _try_register_doc_start()
    return registered


def _wait_for_player(open_player, player_url, ready):
    """首个隐藏窗口超时后重建播放器，仅在外层提交一次下载。"""
    for attempt in range(2):
        if attempt:
            if ready.is_set():
                return True
            print("[L2T capture] player timeout, opening fresh window", file=sys.stderr, flush=True)
        window = open_player()
        try:
            if attempt and ready.is_set():
                return True
            window.load_url(player_url)
            if ready.wait(timeout=25.0):
                # Allow pywebview to return the bridge response before disposing WebView2.
                if sys.platform == "win32":
                    time.sleep(0.3)
                return True
        finally:
            try:
                window.destroy()
            except Exception:
                pass
    return ready.is_set()


class _PlayerCapture:
    """Each hidden player owns exactly one completion event, even after timeout."""
    def __init__(self, owner, event):
        self._base = owner._base
        self._owner = owner
        self._event = event

    def pku_stream_captured(self, info):
        owner = self._owner
        with owner._cap_lock:
            if (owner._cap_event is not self._event or self._event.is_set()
                    or not isinstance(info, dict) or not info.get("stream_url")):
                return {"ok": False}
            owner._cap_result = dict(info)
            self._event.set()
            return {"ok": True}


class DesktopActions:
    """暴露给 pywebview 前端的本地原生桥接接口。"""
    _window = None
    _base = "http://127.0.0.1:8322"

    def __init__(self, base: str = "http://127.0.0.1:8322"):
        self._base = base
        self._last_videolist_url = PKU_HOME_URL
        self._login_lock = threading.Lock()
        self._login_redirected = self._login_attempted = False
        self._cap_lock = threading.Lock()
        self._cap_serial = threading.Lock()
        self._cap_event: threading.Event | None = None
        self._cap_result: dict | None = None
        self._cap_meta: dict | None = None

    def pku_set_last_videolist(self, url):
        if isinstance(url, str) and url.startswith("https://course.pku.edu.cn/"):
            self._last_videolist_url = url
        return True

    def pku_get_last_videolist(self):
        return self._last_videolist_url or PKU_HOME_URL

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

    def pku_sync_courses(self, courses):
        try:
            return _post_local_json(self._base, "/api/pku/sync/courses", {"courses": courses or []})
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def pku_sync_course(self, course_id, payload):
        try:
            cid = urllib.parse.quote(str(course_id or ""), safe="")
            return _post_local_json(self._base, f"/api/pku/sync/course/{cid}", payload or {})
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def pku_download_status(self, cid, vid):
        query = urllib.parse.urlencode({"cid": cid, "vid": vid})
        return _get_local_json(self._base, "/api/pku/download-status?" + query, timeout=5)

    def pku_get_course_view(self, course_id):
        try:
            cid = urllib.parse.quote(str(course_id or ""), safe="")
            return _get_local_json(self._base, f"/api/pku/course/{cid}")
        except Exception as exc:
            return {"error": str(exc)}

    def pku_get_home_layout(self):
        try:
            return _get_local_json(self._base, "/api/pku/home/layout/local")
        except Exception as exc:
            return {"error": str(exc)}

    def pku_classify_home_courses(self, courses, force=False):
        try:
            return _post_local_json(
                self._base,
                "/api/pku/home/classify",
                {"courses": courses or [], "force": bool(force)},
                timeout=60,
            )
        except Exception as exc:
            return {"error": str(exc)}

    def pku_manage_home_category(self, action, name):
        try:
            return _post_local_json(
                self._base,
                "/api/pku/home/category",
                {"action": str(action or "add"), "name": str(name or "")},
            )
        except Exception as exc:
            return {"error": str(exc)}

    def pku_move_home_course(self, pku_course_id, category):
        try:
            return _post_local_json(
                self._base,
                "/api/pku/home/move",
                {"pku_course_id": str(pku_course_id or ""), "category": str(category or "")},
            )
        except Exception as exc:
            return {"error": str(exc)}

    def pku_update_home_replays(self, replays):
        try:
            return _post_local_json(
                self._base,
                "/api/pku/home/replays",
                {"replays": replays or {}},
            )
        except Exception as exc:
            return {"error": str(exc)}

    def pku_get_alerts(self, course_id=""):
        try:
            qs = f"?course={urllib.parse.quote(str(course_id), safe='')}" if course_id else ""
            return _get_local_json(self._base, f"/api/tools/alerts{qs}")
        except Exception as exc:
            return {"alerts": {}, "error": str(exc)}

    def pku_build_booklet(self, course_id):
        try:
            return _post_local_json(
                self._base, "/api/tools/booklet", {"course_id": course_id, "save": True}, timeout=180,
            )
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def pku_styled_pdf(self, lecture_id, style, edition=""):
        try:
            return _post_local_json(
                self._base,
                "/api/tools/styled-pdf",
                {"lecture_id": lecture_id, "style": style, "edition": edition, "save": True},
                timeout=600,
            )
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def pku_prepare_study(self, cid, vid):
        started = time.monotonic()
        try:
            return _post_local_json(self._base, "/api/pku/prepare-study",
                                    {"pku_course_id": cid, "video_id": vid}, timeout=180)
        except Exception as exc:
            return {"error": str(exc)}
        finally:
            print(f"[L2T capture] prepare={time.monotonic()-started:.2f}s", file=sys.stderr, flush=True)

    def pku_distill_alerts(self, lecture_id, force=False):
        try:
            return _post_local_json(
                self._base,
                "/api/tools/alerts/distill",
                {"lecture_id": lecture_id, "force": force},
                timeout=7200,
            )
        except Exception as exc:
            return {"error": str(exc)}

    def pku_get_review_items(self, lecture_id):
        try:
            qs = urllib.parse.quote(str(lecture_id or ""), safe="")
            return _get_local_json(self._base, f"/api/tools/review-items?lecture_id={qs}")
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def pku_recompile_clean(self, lecture_id, edits=None):
        try:
            payload = {"lecture_id": lecture_id}
            if edits:
                payload["edits"] = edits
            return _post_local_json(
                self._base,
                "/api/tools/recompile-clean",
                payload,
                timeout=180,
            )
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def pku_get_usage(self, days="30"):
        try:
            qs = f"?days={urllib.parse.quote(str(days), safe='')}" if days else ""
            return _get_local_json(self._base, f"/api/usage/overview{qs}")
        except Exception as exc:
            return {"error": str(exc)}

    def pku_storage(self, action="list", kind="vault"):
        if sys.platform != "darwin" and (
                os.environ.get("L2T_ON_DEMAND") != "1" or not (REPO / ".storage-v2").exists()):
            return {}
        from app import student_storage as storage
        try:
            if kind not in storage.NAMES:
                raise ValueError("无效目录")
            current = {k: os.environ[v] for k, v in storage.ENV.items()}
            if action == "open":
                if sys.platform == "darwin":
                    subprocess.run(["/usr/bin/open", current[kind]], check=True)
                else:
                    os.startfile(current[kind])
            elif action == "choose":
                directory = _pick_path(self._window, folder=True)
                if directory:
                    storage.save_choice(kind, directory)
            elif action == "reset" and self._window.create_confirmation_dialog(
                    "恢复默认位置", "重启后使用默认目录，原有文件将保留在原处。"):
                storage.save_choice(kind, None)
            return {"current": current, "selected": storage.selected()}
        except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
            return {"error": str(exc)}

    def pku_get_config(self):
        try:
            return _get_local_json(self._base, "/api/config")
        except Exception as exc:
            return {"error": str(exc)}

    def pku_save_config(self, payload):
        try:
            return _post_local_json(self._base, "/api/config", payload or {})
        except Exception as exc:
            return {"error": str(exc)}

    def pku_test_llm(self):
        try:
            return _post_local_json(self._base, "/api/test-llm", {}, timeout=60)
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def pku_cloud_test(self, payload=None):
        try:
            return _post_local_json(self._base, "/api/cloud/test", payload or {}, timeout=20)
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def pku_cloud_publish(self, payload):
        try:
            return _post_local_json(self._base, "/api/cloud/publish", payload or {}, timeout=300)
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def pku_cloud_pull(self, payload):
        try:
            return _post_local_json(self._base, "/api/cloud/pull", payload or {}, timeout=180)
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def pku_cloud_bind(self, pku_course_id, remote_course_id):
        try:
            return _post_local_json(self._base, "/api/cloud/bind", {
                "pku_course_id": pku_course_id,
                "remote_course_id": remote_course_id,
            }, timeout=15)
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def _is_iaaa_page(self) -> bool:
        try:
            url = self._window.get_current_url() if self._window is not None else ""
            page = urllib.parse.urlparse(url or "")
            return (page.scheme == "https" and page.path == "/iaaa/oauth.jsp"
                    and page.hostname == "iaaa.pku.edu.cn" and page.port in (443, None))
        except Exception:
            return False

    def pku_start_saved_login(self):
        """One SSO redirect per launch. Never send credentials to Blackboard."""
        page = urllib.parse.urlsplit(self._window.get_current_url())
        if (page.scheme != "https" or page.hostname != "course.pku.edu.cn"
                or page.port not in (443, None) or page.path != "/webapps/login/"):
            return False
        with self._login_lock:
            if self._login_redirected or self._login_attempted:
                return False
            self._login_redirected = True
        from app import cred_vault
        return bool(cred_vault.load_cred().get("saved"))

    def pku_load_saved_cred(self):
        """仅在北大 IAAA 登录页返回本机加密保存的学号与密码，其他域名一律拒绝。"""
        if not self._is_iaaa_page():
            return {"saved": False, "username": "", "password": ""}
        try:
            from app import cred_vault
            saved = cred_vault.load_cred()
            with self._login_lock:
                saved["auto_submit"] = bool(saved.get("saved") and not self._login_attempted)
                self._login_attempted = True
            return saved
        except Exception:
            return {"saved": False, "username": "", "password": ""}

    def pku_save_cred(self, username, password):
        if not self._is_iaaa_page():
            return {"ok": False, "error": "仅允许在北大 IAAA 登录页保存凭据"}
        try:
            from app import cred_vault
            return cred_vault.save_cred(username, password)
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def pku_clear_cred(self):
        if not self._is_iaaa_page():
            return {"ok": False, "error": "仅允许在北大 IAAA 登录页清除凭据"}
        try:
            from app import cred_vault
            return cred_vault.clear_cred()
        except Exception as exc:
            return {"ok": False, "error": str(exc)}

    def pku_stream_captured(self, info):
        """接收 onlineroomse 播放器页捕获到的视频流直链与 JWT。"""
        if not isinstance(info, dict):
            return {"ok": False}
        # 若用户在真实播放器页面直接点击了「一键生成讲义 PDF」
        if info.get("trigger_direct") and info.get("stream_url"):
            try:
                cid = info.get("course_name") or "北大课程"
                vid = hashlib.sha1(
                    f"{info.get('course_name')}|{info.get('sub_title')}|{info.get('stream_url')}".encode("utf-8")
                ).hexdigest()[:12]
                return _post_local_json(self._base, "/api/pku/generate", {
                    "pku_course_id": cid,
                    "video_id": vid,
                    "title": info.get("sub_title") or info.get("course_name") or "课堂实录",
                    "date": "",
                    "teacher": info.get("lecturer_name") or "",
                    "play_url": "",
                    "stream_url": info["stream_url"],
                    "jwt": info.get("jwt") or "",
                    "is_hls": bool(info.get("is_hls", False)),
                    "aes_keys": info.get("aes_keys") if isinstance(info.get("aes_keys"), dict) else {},
                    "playlist_text": info.get("playlist_text") or "",
                    "playlist_base_url": info.get("playlist_base_url") or "",
                    "key_prefetch_error": info.get("key_prefetch_error") or "",
                })
            except Exception as exc:
                return {"ok": False, "error": str(exc)}
        return {"ok": True}

    def pku_capture_stream(self, player_url, meta):
        """打开隐藏 WebView2 窗口复用登录态捕获教学网视频流直链，并自动下载入队生成讲义。

        使用 _cap_serial 串行锁：用户连续快速点击多节「一键生成讲义 PDF」时自动按序逐个解析，
        绝不互相覆盖 _cap_event 导致前一条解析超时失败。
        """
        if meta.get("reuse_video"):
            try:
                result = _post_local_json(self._base, "/api/pku/generate", {
                    "pku_course_id": meta["pku_course_id"], "video_id": meta["video_id"],
                    "edition": meta.get("edition", ""),
                    "reuse_video": True,
                })
                return {**result, "msg": "已使用本地视频提交生成任务"}
            except Exception as exc:
                return {"ok": False, "error": str(exc)}

        import webview

        started = time.monotonic()
        with self._cap_serial:
            acquired = time.monotonic()
            ev = threading.Event()
            with self._cap_lock:
                self._cap_event = ev
                self._cap_result = None
                self._cap_meta = dict(meta or {})

            def open_player():
                cap_win = None
                # 子窗口在 create_window() 内即同步触发首次加载，绝不能等 events.loaded 才注册/跳转；
                # 必须立刻轮询 CoreWebView2 用非阻塞 BeginInvoke 注册 document-start 钩子，再直接 load_url。
                cap_api = _PlayerCapture(self, ev)
                if sys.platform == "darwin":
                    from macos.desktop import bridge
                    cap_api = bridge(cap_api, lambda: cap_win, player=True)
                cap_win = webview.create_window(
                    "正在解析教学网视频流…",
                    html="<!doctype html><html><body></body></html>",
                    js_api=cap_api,
                    width=640,
                    height=420,
                    hidden=True,
                )
                try:
                    bridge_js, _ = _load_pku_scripts(self._base)
                    cap_doc_start = (
                        "(function(){\n"
                        "  if (location.protocol !== 'https:' || !location.hostname.endsWith('.pku.edu.cn')) return;\n"
                        "  try {\n" + bridge_js + "\n  } catch (e) { console.error('[L2T Cap]', e); }\n"
                        "\n})();"
                    )
                    reg_ok = {"done": False}
                    if os.name == "nt":
                        try:
                            from System import Action  # type: ignore

                            for _ in range(60):
                                native = getattr(cap_win, "native", None)
                                wv = getattr(native, "webview", None) if native is not None else None
                                if wv is not None:
                                    def _add(w=wv):
                                        try:
                                            core = getattr(w, "CoreWebView2", None)
                                            if core is not None and not reg_ok["done"]:
                                                reg_ok["done"] = core.AddScriptToExecuteOnDocumentCreatedAsync(cap_doc_start)
                                        except Exception:
                                            pass
                                    if getattr(wv, "InvokeRequired", False):
                                        wv.BeginInvoke(Action(_add))
                                    else:
                                        _add()
                                if reg_ok["done"] and reg_ok["done"].IsCompleted:
                                    reg_ok["done"].GetAwaiter().GetResult()
                                    break
                                time.sleep(0.05)
                            else:
                                raise TimeoutError("播放器初始化超时")
                        except Exception as exc:
                            raise RuntimeError("教学网播放器初始化失败") from exc
                    else:
                        reg_ok = _attach_pku_injector(cap_win, self._base, include_art=False)

                    print(f"[L2T capture] reg_ok={bool(reg_ok['done'])} queue={acquired-started:.2f}s setup={time.monotonic()-acquired:.2f}s", file=sys.stderr, flush=True)
                    return cap_win
                except Exception:
                    cap_win.destroy()
                    raise

            try:
                loading = time.monotonic()
                got = _wait_for_player(open_player, str(player_url), ev)
                with self._cap_lock:
                    res = self._cap_result
                    self._cap_event = None
                    self._cap_result = None
                n_keys = len(res.get("aes_keys") or {}) if isinstance(res, dict) else 0
                print(f"[L2T capture] player={time.monotonic()-loading:.2f}s got={got} has_url={bool(res and res.get('stream_url'))} aes_keys={n_keys}", file=sys.stderr, flush=True)
            finally:
                with self._cap_lock:
                    if self._cap_event is ev:
                        self._cap_event = None
                        self._cap_result = None

        if not got or not res or not res.get("stream_url"):
            return {"ok": False, "error": "未能自动解析到视频流地址，请先点击「观看原视频」加载一次"}

        from app.pku_sync import verify_player
        identity = {k: str(res.get(k) or "") for k in ("sub_id", "course_id", "sub_title")}
        try:
            verify_player({**meta, "play_url": player_url}, identity)
        except ValueError as exc:
            return {"ok": False, "error": str(exc)}
        payload = {
            "player_identity": identity,
            "pku_course_id": (meta or {}).get("pku_course_id") or "",
            "video_id": (meta or {}).get("video_id") or "",
            "title": (meta or {}).get("title") or res.get("sub_title") or "",
            "date": (meta or {}).get("date") or "",
            "teacher": (meta or {}).get("teacher") or res.get("lecturer_name") or "",
            "play_url": (meta or {}).get("play_url") or str(player_url),
            "edition": meta.get("edition", ""),
            "download_only": bool(meta.get("download_only")),
            "stream_url": res["stream_url"],
            "jwt": res.get("jwt") or "",
            "is_hls": bool(res.get("is_hls", False)),
            "aes_keys": res.get("aes_keys") if isinstance(res.get("aes_keys"), dict) else {},
            "playlist_text": res.get("playlist_text") or "",
            "playlist_base_url": res.get("playlist_base_url") or "",
            "key_prefetch_error": res.get("key_prefetch_error") or "",
        }
        try:
            out = _post_local_json(self._base, "/api/pku/generate", payload)
            if payload["download_only"]:
                return {"ok": True, "msg": "正在下载原视频", "data": out}
            return {"ok": True, "msg": "已获取视频流，开始后台下载并生成讲义 PDF", "data": out}
        except Exception as exc:
            return {"ok": False, "error": str(exc)}


def main(argv: list[str] | None = None, *, startup=None) -> int:
    mac = sys.platform == "darwin"
    if mac and __name__ == "launch_client" and "mac_update" in sys.modules and REPO.name.isdecimal():
        # 旧 .app 固定从自身加载 mac_update。必须在导入桌面模块前选择团队签发的完整版本。
        import runpy
        bundled = Path(sys.modules["mac_update"].__file__).resolve().parents[2]
        try:
            updater = runpy.run_path(str(CLIENT / "macos/mac_update.py"))
            selected = updater["select_team"](REPO, bundled, sys.stderr)
        except Exception as exc:
            print("沿用入口版本", type(exc).__name__, file=sys.stderr)
            selected = REPO
        if selected != REPO:
            sys.path.insert(0, str(selected / "client"))
            try:
                launch = runpy.run_path(str(selected / "client/launch_client.py"))["main"]
            except (OSError, SyntaxError, ImportError, KeyError) as exc:
                sys.path.pop(0)
                print("团队版启动文件不可用，沿用入口版本", type(exc).__name__, file=sys.stderr)
            else:
                if startup and "startup" in launch.__code__.co_varnames:
                    return launch(argv, startup=startup)
                if startup:
                    startup.finish()
                return launch(argv)
    if mac:
        from macos import desktop
        runtime = desktop.configure(REPO)
    else:
        runtime = Path(os.environ.get("LOCALAPPDATA") or Path.home()) / "lecture2tex-webui"
    parser = argparse.ArgumentParser(description="Lecture2TeX × PKU-Art 原生桌面客户端")
    parser.add_argument("--vault", default=os.environ.get("LECTURE_VAULT_DIR") or str(REPO / "data"))
    parser.add_argument("--port", type=int, default=8322)
    parser.add_argument("--page", default="")
    parser.add_argument("--classic", action="store_true", help="打开经典本地工作台而非北大教学网")
    parser.add_argument("--no-window", action="store_true")
    args = parser.parse_args(argv)
    if not 1 <= args.port <= 65535:
        parser.error("端口须在 1–65535 之间")
    if not args.no_window:
        try:
            import webview
        except ImportError:
            print("缺少 pywebview，请重新安装记学。" if mac else
                  "缺少 pywebview，请运行 client/setup_client.bat。", file=sys.stderr)
            return 2

    from app.config import STUDENT_GATEWAY, project_path

    vault = project_path(args.vault).resolve()
    env = dict(os.environ, LECTURE_LOCAL_CLIENT="1", LECTURE_VAULT_DIR=str(vault),
               WEBUI_QUEUE="1", PYTHONUNBUFFERED="1", PYTHONUTF8="1",
               L2T_PARENT_PID=str(os.getpid()))
    env.setdefault("L2T_GATEWAY_URL", STUDENT_GATEWAY)
    runtime.mkdir(parents=True, exist_ok=True)
    if mac:
        _reap_orphaned_mac_children()
    # 桌面打开目录和本地服务使用同一个 --vault，不覆盖持久偏好。
    os.environ["LECTURE_VAULT_DIR"] = str(vault)
    if "WEBUI_QUEUE_DB" not in env and vault != (REPO / "data").resolve() and env.get("L2T_ON_DEMAND") != "1":
        digest = hashlib.sha256(os.fsencode(vault)).hexdigest()[:20]
        env["WEBUI_QUEUE_DB"] = str(runtime / "vaults" / digest / "queue.sqlite3")
    ffmpeg = REPO / "client" / "bin" / "ffmpeg.exe"
    if ffmpeg.is_file():
        env["PATH"] = str(ffmpeg.parent) + os.pathsep + env.get("PATH", "")
    creation = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    page = "/" + args.page.lstrip("/") if args.page else "/"
    if mac and not args.page and not args.classic:
        page = "/#/workspace"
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
            atexit.register(_stop, server)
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
            atexit.register(_stop, worker)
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
                print("缺少 FFmpeg。阅读原生 MP4/PDF 可用，抽取音频/拉取 HLS 视频流需要安装 FFmpeg。", file=sys.stderr)

            use_classic = bool(args.classic or args.page)
            actions = DesktopActions(base=base)
            if use_classic:
                actions._window = webview.create_window(
                    "记学 · 学习工作台", base + page,
                    js_api=desktop.bridge(actions, lambda: actions._window) if mac else actions,
                    width=1400, height=880, min_size=(960, 640),
                )
                _attach_pku_injector(actions._window, base, include_art=True)
            else:
                # 先用 5ms 本地启动页初始化 CoreWebView2 并注册 document-start 脚本，再立刻直跳已登录课程首页，
                # 彻底跳过旧版登录欢迎页的漫长等待与老界面闪烁。
                actions._window = webview.create_window(
                    "记学 × 北大教学网", html=_PKU_BOOT_HTML, hidden=True,
                    js_api=desktop.bridge(actions, lambda: actions._window) if mac else actions,
                    **_PORTAL_SIZE,
                )
                splash = None
                if startup:
                    startup.update(33, "正在连接北大教学网…")
                else:
                    splash = webview.create_window("记学 × 北大教学网", html=_PKU_BOOT_HTML,
                                                   hidden=True, background_color="#fffcf7", **_PORTAL_SIZE)
                _show_portal(actions._window, splash, startup)
                reg_state = _attach_pku_injector(actions._window, base, include_art=True)
                booted = {"done": False}

                def _boot_to_pku():
                    if booted["done"]:
                        return
                    booted["done"] = True
                    # 等待 CoreWebView2 完成 document-start 持久注册（通常 <50ms，最多 0.8s），确保首屏即零闪烁
                    for _ in range(16):
                        if reg_state["done"]:
                            break
                        time.sleep(0.05)
                    try:
                        actions._window.load_url(PKU_HOME_URL)
                    except Exception:
                        pass

                actions._window.events.loaded += lambda: threading.Thread(target=_boot_to_pku, daemon=True).start()
            profile_dir = runtime / "webview_profile"
            profile_dir.mkdir(parents=True, exist_ok=True)
            def confirm_boot(*_):
                # 初始空白引导页加载不代表课程窗口已经可用。
                if not use_classic and not (actions._window.get_current_url() or "").startswith("https://"):
                    return
                if server.poll() is None and worker.poll() is None:
                    from app import updater
                    if mac and "mac_update" in sys.modules:
                        sys.modules["mac_update"].confirm(REPO)
                    else:
                        updater.mark_boot_ok(REPO)

            actions._window.events.loaded += confirm_boot
            actions._window.events.closed += lambda: (_stop(worker), _stop(server))
            options = {}
            if mac:
                options["menu"] = desktop.menu(actions, base, PKU_HOME_URL)
                options["gui"] = "cocoa"
            webview.start(private_mode=False, storage_path=str(profile_dir), **options)
            return 0


if __name__ == "__main__":
    raise SystemExit(main())
