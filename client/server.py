# -*- coding: utf-8 -*-
"""Lecture2TeX WebUI 本地服务：静态页面 + REST API。仅监听 127.0.0.1。

用法: python server.py [--port 8322] [--host 127.0.0.1]
"""
from __future__ import annotations

import argparse
import ipaddress
import json
import mimetypes
import os
import re
import socket
import sys
import traceback
import urllib.parse
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from app import config as cfgmod
from app import jobs as jobsmod
from app import auth
from app import pipeline
from app import upload as uploadmod
from app import store as storemod
from app import exam_extract
from app import readonly as readonlymod
from app import knowledge as knowledgemod
from app import generate as generatemod
from app import practice as practicemod
from app import usage as usagemod
from app.summarize import LLMAuthError, _chat, resolve_summary_llm
from app import transcribe as transcribemod
from app.utils import is_media_file

ROOT = Path(__file__).resolve().parent
WEB_DIR = ROOT / "web"

MGR: jobsmod.JobManager | None = None


# ------------------------------------------------------------------ api ---
def api_system(cfg: dict) -> dict:
    gpu = ""
    try:
        import ctranslate2
        gpu = f"CUDA x{ctranslate2.get_cuda_device_count()}" if ctranslate2.get_cuda_device_count() else "CPU"
    except Exception as e:
        gpu = f"未知({e})"
    import sys
    notes_ok, notes_why = pipeline.available()
    notes_api_source = cfgmod.notes_api_source(cfg)
    return {
        "notes_pipeline": notes_ok,
        "notes_pipeline_info": notes_why,
        "python": sys.version.split()[0],
        "device": gpu,
        "asr_model": "Qwen3-ASR",
        "asr_available": transcribemod.qwen_asr_available(),
        "llm_provider": cfg["llm"].get("provider", "auto"),
        "llm_provider_effective": cfgmod.effective_provider(cfg),
        "notes_api": notes_api_source is not None,
        "notes_api_source": notes_api_source,
        "default_backend": "api" if notes_api_source else "local",
        "llm_model": cfgmod.llm_settings(cfg).get("model"),
        "llm_base_url": cfgmod.llm_settings(cfg).get("base_url"),
        "has_key": bool(cfg["llm"].get("api_key")),
        "key_masked": cfgmod.mask_key(cfg["llm"].get("api_key", "")),
    }


def _user_dirs() -> list[dict]:
    """读取 XDG 用户目录，生成侧栏"快速位置"。"""
    import os
    home = Path.home()
    places = [("🏠 主目录", str(home))]
    mapping = {"DESKTOP": "🖥 桌面", "DOWNLOAD": "⬇ 下载", "DOCUMENTS": "📄 文档",
               "VIDEOS": "🎬 视频", "MUSIC": "🎵 音乐", "PICTURES": "🖼 图片"}
    parsed: dict[str, str] = {}
    cfg = Path.home() / ".config" / "user-dirs.dirs"
    if cfg.exists():
        try:
            for line in cfg.read_text(encoding="utf-8", errors="replace").splitlines():
                m = re.match(r'\s*XDG_(\w+)_DIR="?([^"]*)"?', line)
                if m and m.group(2):
                    v = m.group(2).replace("$HOME", str(home))
                    parsed[m.group(1)] = v
        except Exception:
            pass
    for key, label in mapping.items():
        p = parsed.get(key)
        if p and Path(p).is_dir() and str(p) != str(home):
            places.append((label, p))
    places.append(("💽 文件系统", "/"))
    seen, out = set(), []
    for label, p in places:
        rp = str(Path(p).resolve())
        if rp not in seen:
            seen.add(rp)
            out.append({"label": label, "path": rp})
    return out


def api_browse(cfg: dict, raw_path: str) -> dict:
    path = cfgmod.project_path(raw_path or Path.home())
    if not path.exists():
        raise FileNotFoundError(f"路径不存在: {path}")
    if path.is_file():
        path = path.parent
    path = path.resolve()
    dirs, files = [], []
    try:
        entries = sorted(path.iterdir(), key=lambda x: (x.is_file(), x.name.lower()))
    except PermissionError:
        raise PermissionError(f"无权限读取目录: {path}")
    for e in entries:
        if e.name.startswith("."):
            continue
        try:
            st = e.stat()
        except OSError:
            continue
        if e.is_dir():
            dirs.append({"name": e.name, "mtime": st.st_mtime})
        else:
            files.append({"name": e.name, "size": st.st_size,
                          "mtime": st.st_mtime, "media": is_media_file(e.name),
                          "path": cfgmod.project_reference(e)})
    return {"path": str(path), "parent": str(path.parent) if path.parent != path else "",
            "home": str(Path.home()), "dirs": dirs, "files": files,
            "special": _user_dirs()}


def api_test_llm(cfg: dict) -> dict:
    llm = resolve_summary_llm(cfgmod.load())
    if pipeline.is_local_url(llm.get("base_url", "")) and not pipeline._llm_healthy(llm["base_url"]):
        return {"ok": False, "error": "本地 llama-server 未运行（任务开始时会自动拉起，测试不拉起）"}
    try:
        call_cfg = dict(llm)
        call_cfg["_usage_job"] = "连接测试"
        call_cfg["_usage_stage"] = "连接测试"
        out = _chat(call_cfg, [{"role": "user",
                                "content": "回复两个字：正常"}], None)
        return {"ok": True, "reply": out[:50], "model": call_cfg.get("_resolved_model") or llm.get("model")}
    except LLMAuthError as e:
        return {"ok": False, "error": str(e)}
    except Exception as e:
        return {"ok": False, "error": f"{e}"}


SAFE_RESULT_FILES = {"summary.md", "summary.tex", "summary.pdf",
                     "transcript.txt", "transcript.srt", "transcript.json", "notes.tex",
                     # ⑥b 内容校验报告：Markdown 默认按纯文本预览（模型正文不得当 HTML
                     # 执行），JSON 原样下载；都只读，成功判定仍看 notes.pdf
                     "content_review.md", "content_review.json"}
#: 报告类文件：只做纯文本预览，绝不走 /result-html 的 Markdown 渲染
REVIEW_TEXT_ONLY = {"content_review.md", "content_review.json"}


def _lan_ip() -> str:
    """本机在 WSL / 局域网里的 IPv4 地址（UDP connect 不发包，离线可用）。"""
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    try:
        sock.connect(("8.8.8.8", 80))
        return sock.getsockname()[0]
    except OSError:
        return ""
    finally:
        sock.close()


def _local_host(host: str) -> bool:
    """回环或私有网段的 IP 字面量；域名只认 localhost。"""
    if host in ("127.0.0.1", "localhost", "::1"):
        return True
    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    return ip.is_loopback or ip.is_private or ip.is_link_local




# ------------------------------------------------------- 持久化任务队列 --
# 默认启用 SQLite 持久化队列 + owner 隔离；仅显式 WEBUI_QUEUE=0 时退回旧内存 JobManager（已废弃）。
def _queue_enabled() -> bool:
    return os.environ.get("WEBUI_QUEUE", "1").strip() != "0"


def _qconn():
    return storemod.connect()


def _queue_params(row: dict) -> dict:
    return storemod.params_of(row)


def _queue_status(row: dict) -> str:
    """DB 状态 → 前端工作台使用的 status/stage。"""
    st = row.get("status") or "queued"
    return {"succeeded": "done", "failed": "error", "interrupted": "error"}.get(st, st)


def _job_dirs(cfg: dict, jid: str, params: dict) -> tuple[Path, Path]:
    """返回任务的 (out_dir, work_dir)；若指定了 data/<课程>/<讲次> 则两者合一原地落盘。"""
    wd = (params.get("work_dir") or "").strip()
    if wd:
        p = cfgmod.project_path(wd)
        return p, p
    base = cfgmod.outputs_dir(cfg) / jid
    return base, base / "work"


def _queue_view(row: dict, full: bool = False) -> dict:
    import time as _t
    cfg = cfgmod.load()
    status = _queue_status(row)
    params = _queue_params(row)
    # 讲义任务统一显示为 pipeline 阶段，前端 weight()/阶段文案才生效
    mode = params.get("mode") or "summary"
    if status == "running" and mode == "notes":
        stage = "pipeline"
    elif status == "running" and row.get("stage") in ("extracting", "transcribing", "summarizing"):
        stage = row["stage"]
    else:
        stage = status if status in ("queued", "done", "error", "cancelled") else "running"
    labels = {"queued": "排队中", "pipeline": "生成讲义", "extracting": "抽取音频",
              "transcribing": "本地转写", "summarizing": "大模型总结",
              "done": "完成", "error": "出错", "cancelled": "已取消"}
    out, work = _job_dirs(cfg, row["id"], params)
    d = {
        "id": row["id"], "title": row.get("title") or params.get("title") or row["id"],
        "category": params.get("category") or "",
        "media_path": cfgmod.project_reference(row.get("media_path") or ""),
        "status": status, "stage": stage, "stage_label": labels.get(stage, stage),
        "progress": round(float(row.get("progress") or 0), 4),
        "eta": round(float(row.get("eta") or 0)) if status == "running" else 0,
        "error": row.get("error") or "",
        "created": row.get("created_at") or 0,
        "started": row.get("started_at") or 0,
        "finished": row.get("finished_at") or 0,
        "params": {k: cfgmod.project_reference(v or "") if k == "work_dir" else v
                   for k, v in params.items() if k != "title"},
        "out_dir": cfgmod.project_reference(out),
        "work_dir": cfgmod.project_reference(work),
        "pipeline_step": row.get("pipeline_step") or "",
        "attempt": row.get("attempt") or 1,
    }
    if full:
        d["files"] = {name: path.is_file()
                      for name, path in _queue_result_paths(out, work, params).items()}
        # ⑥b 报告摘要：只读、不改成功判定；报告不在/坏了也只是缺这几项
        if mode == "notes":
            try:
                d["review"] = pipeline.read_review(work)
            except Exception:       # 任务详情绝不能因为报告畸形而 500
                d["review"] = {"state": "unreadable", "label": "校验报告不可读",
                               "has_json": False, "has_markdown": False,
                               "blocking": False, "errors": 0, "attempts": 0}
    return d


def _queue_events(row: dict, after: int = 0, limit: int = 200):
    conn = _qconn()
    try:
        evs, nxt = storemod.events_after(conn, row["owner_id"], row["id"], after, limit)
    finally:
        conn.close()
    out = []
    for e in evs:
        payload = {k: v for k, v in e.items() if k not in ("id", "kind", "t")}
        msg = payload.get("msg") or payload.get("label") or payload.get("status") or e.get("kind")
        event = {"t": e.get("t"), "type": payload.get("type") or e.get("kind"),
                 "msg": str(msg), "id": e.get("id")}
        if e.get("kind") == "live":
            event.update({key: payload[key] for key in ("pct", "speed", "remain", "text")
                          if key in payload})
        out.append(event)
    return out, nxt


def _queue_result_paths(out: Path, work: Path, params: dict) -> dict[str, Path]:
    if params.get("mode") == "notes" and params.get("input_source") == "audio":
        files = {name: work / rel for name, rel in pipeline.RESULT_FILES.items()}
        files.update({name: work / name for name in ("transcript.txt", "transcript.srt")})
        return files
    files = {name: out / name for name in
             ("summary.md", "summary.tex", "summary.pdf",
              "transcript.txt", "transcript.srt", "transcript.json")}
    if params.get("mode") == "notes":
        files.update({name: work / rel for name, rel in pipeline.RESULT_FILES.items()})
    return files


def _queue_result(row: dict, name: str):
    params = _queue_params(row)
    out, work = _job_dirs(cfgmod.load(), row["id"], params)
    return _queue_result_paths(out, work, params).get(name)


def _queue_route(handler, row: dict, action: str, method: str, q: dict):
    """处理持久化队列任务的详情/取消/重试/下载。返回 None 表示已响应。"""
    jid, owner = row["id"], row["owner_id"]
    full = _queue_view(row, full=True)
    if action == "events" and method == "GET":
        after = int(q.get("after", "0") or 0)
        limit = min(500, max(1, int(q.get("limit", "200") or 200)))
        evs, nxt = _queue_events(row, after, limit)
        handler._json({"events": evs, "next": nxt})
        return True
    if action == "" and method == "GET":
        after = int(q.get("after", "0") or 0)
        evs, nxt = _queue_events(row, after)
        full["events"] = evs
        full["next"] = nxt
        conn = _qconn()
        try:
            full["stages"] = storemod.stages_of(conn, jid, int(row.get("attempt") or 1))
        finally:
            conn.close()
        handler._json(full)
        return True
    if action == "cancel" and method == "POST":
        conn = _qconn()
        try:
            ok = storemod.request_cancel(conn, owner, jid)
        finally:
            conn.close()
        handler._json({"ok": ok})
        return True
    if action in ("retry", "resume") and method == "POST":
        body = handler._body() if int(handler.headers.get("Content-Length") or 0) > 0 else {}
        patch = {k: body[k] for k in ("language", "style", "extra_request") if k in body}
        allow_done = (action == "resume" and row.get("status") == "succeeded")
        params = _queue_params(row)
        if params.get("mode") == "summary":
            patch.update(storemod.audio_notes_params({"work_dir": params.get("work_dir")}))
        elif params.get("input_source") == "audio" and allow_done:
            handler._json({"error": "仅语音讲义已完成"}, 400)
            return True
        elif allow_done:
            # 重新总结：保留 transcript.json，清空旧分块缓存和旧 summary.md
            import shutil
            out_dir, _ = _job_dirs(cfgmod.load(), jid, _queue_params(row))
            blk_dir = out_dir / "blocks"
            if blk_dir.is_dir():
                shutil.rmtree(blk_dir, ignore_errors=True)
            for old_name in ("summary.md", "summary.tex", "summary.pdf"):
                sm = out_dir / old_name
                if sm.is_file():
                    try:
                        sm.unlink()
                    except OSError:
                        pass
        conn = _qconn()
        try:
            attempt = storemod.retry(conn, owner, jid,
                                     allow_succeeded=allow_done,
                                     params_patch=patch or None)
        finally:
            conn.close()
        handler._json({"ok": attempt is not None, "attempt": attempt})
        return True
    if action == "ignore-review" and method == "POST":
        # 用户在 WebUI 确认忽略剩余校验争议，直接继续编译 PDF
        _, work_dir = _job_dirs(cfgmod.load(), jid, _queue_params(row))
        old_pdf = work_dir / "build" / "notes.pdf"
        if old_pdf.is_file():
            try:
                old_pdf.unlink()
            except OSError:
                pass
        conn = _qconn()
        try:
            attempt = storemod.retry(conn, owner, jid,
                                     allow_succeeded=True,
                                     params_patch={"ignore_review_block": True})
        finally:
            conn.close()
        handler._json({"ok": attempt is not None, "attempt": attempt})
        return True
    if action == "edit-tex" and method == "POST":
        # 在线微调 notes.tex 指定行段，可选立即触发重编 PDF
        body = handler._body()
        _, work_dir = _job_dirs(cfgmod.load(), jid, _queue_params(row))
        tex_path = work_dir / "notes.tex"
        if not tex_path.is_file():
            handler._json({"error": "找不到 notes.tex"}, 404)
            return True
        try:
            start_ln = int(body.get("start_line") or body.get("line") or 0)
            end_ln = int(body.get("end_line") or start_ln)
        except (TypeError, ValueError):
            handler._json({"error": "无效的行号参数"}, 400)
            return True
        replacement = body.get("replacement") if "replacement" in body else body.get("text")
        if not isinstance(replacement, str):
            handler._json({"error": "缺少替换文本"}, 400)
            return True
        raw_text = tex_path.read_text(encoding="utf-8")
        lines = raw_text.split("\n")
        if start_ln < 1 or end_ln < start_ln or end_ln > len(lines):
            handler._json({"error": f"行号越界（有效范围 1–{len(lines)}）"}, 400)
            return True
        new_lines = lines[:start_ln - 1] + replacement.replace("\r\n", "\n").split("\n") + lines[end_ln:]
        tmp = tex_path.with_suffix(".tex.edit.tmp")
        tmp.write_text("\n".join(new_lines), encoding="utf-8")
        tmp.replace(tex_path)
        old_pdf = work_dir / "build" / "notes.pdf"
        if old_pdf.is_file():
            try:
                old_pdf.unlink()
            except OSError:
                pass
        attempt = None
        if body.get("recompile", True):
            conn = _qconn()
            try:
                attempt = storemod.retry(conn, owner, jid,
                                         allow_succeeded=True,
                                         params_patch={"ignore_review_block": True})
            finally:
                conn.close()
        handler._json({"ok": True, "lines": len(new_lines), "attempt": attempt})
        return True
    if action == "live-preview" and method == "GET":
        # 渐进式实时预览：ASR 完成后先出转写大纲，⑥ 每写完一节实时吐出 KaTeX 可渲染片段
        _, work_dir = _job_dirs(cfgmod.load(), jid, _queue_params(row))
        pdf_ready = (work_dir / "build" / "notes.pdf").is_file()
        asr_path = work_dir / "asr.json"
        asr_ready = asr_path.is_file()
        transcript_preview = []
        transcript_total = 0
        if asr_ready:
            try:
                adoc = json.loads(asr_path.read_text(encoding="utf-8"))
                segs = adoc.get("segments") if isinstance(adoc, dict) else (adoc if isinstance(adoc, list) else [])
                transcript_total = len(segs)
                for s in segs[:80]:
                    if isinstance(s, dict):
                        transcript_preview.append({
                            "start": s.get("start", 0),
                            "end": s.get("end", 0),
                            "text": str(s.get("text") or "").strip(),
                        })
            except Exception:
                pass
        sections = []
        sections_total = 0
        sections_done = 0
        prev_path = work_dir / "notes.preview.json"
        if prev_path.is_file():
            try:
                pdoc = json.loads(prev_path.read_text(encoding="utf-8"))
                sections = pdoc.get("sections") or []
                sections_total = int(pdoc.get("sections_total") or len(sections))
                sections_done = int(pdoc.get("sections_done") or sum(1 for s in sections if s.get("status") == "done"))
            except Exception:
                pass
        elif (work_dir / "notes.tex").is_file():
            try:
                import re as _re
                ntxt = (work_dir / "notes.tex").read_text(encoding="utf-8", errors="replace")
                m_doc = _re.search(r"\\begin\{document\}(.*)\\end\{document\}", ntxt, _re.S)
                body = m_doc.group(1) if m_doc else ntxt
                chunks = _re.split(r"(?=\\section\*?\{)", body)
                idx_s = 0
                for ch in chunks:
                    m_t = _re.search(r"\\section\*?\{([^}]+)\}", ch)
                    if m_t:
                        idx_s += 1
                        sections.append({
                            "index": idx_s, "title": m_t.group(1).strip(),
                            "status": "done", "tex": ch.strip(),
                        })
                sections_total = len(sections)
                sections_done = len(sections)
            except Exception:
                pass
        handler._json({
            "pdf_ready": pdf_ready,
            "asr_ready": asr_ready,
            "transcript_total": transcript_total,
            "transcript_preview": transcript_preview,
            "sections_total": sections_total,
            "sections_done": sections_done,
            "sections": sections,
        })
        return True
    if action == "delete" and method == "POST":
        conn = _qconn()
        try:
            ok = storemod.delete_job(conn, owner, jid)
        finally:
            conn.close()
        if ok:
            import shutil
            params = _queue_params(row)
            if not (params.get("work_dir") or "").strip():
                out = cfgmod.outputs_dir(cfgmod.load()) / jid
                if out.is_dir():
                    shutil.rmtree(out, ignore_errors=True)
        handler._json({"ok": ok})
        return True
    if action == "meta" and method == "POST":
        body = handler._body()
        conn = _qconn()
        try:
            storemod.set_meta(conn, owner, jid,
                              title=body.get("title"),
                              category=body.get("category"))
            row2 = storemod.get_job(conn, owner, jid)
        finally:
            conn.close()
        handler._json({"job": _queue_view(row2, full=True) if row2 else None})
        return True
    if action == "file" and method == "GET":
        name = q.get("name", "")
        f = _queue_result(row, name)
        if f is None:
            handler._json({"error": "非法文件名"}, 400)
            return True
        if not f.is_file():
            handler._json({"error": "文件尚未生成"}, 404)
            return True
        handler._file(f, download_name=f"{full['title']}_{name}")
        return True
    if action == "result-html" and method == "GET":
        name = q.get("name", "summary.md")
        f = _queue_result(row, name)
        if f is None or not f.is_file():
            handler._json({"error": "文件尚未生成"}, 404)
            return True
        if name in REVIEW_TEXT_ONLY:
            # 校验报告按纯文本给：模型写出来的正文不得当 HTML 执行
            handler._json({"name": name,
                           "content": f.read_text(encoding="utf-8", errors="replace")})
            return True
        from app.mdrender import render_md_to_html
        handler._json({"name": name,
                       "html": render_md_to_html(f.read_text(encoding="utf-8", errors="replace"))})
        return True
    if action == "reader" and method == "GET":
        from app import reader as readermod
        _, work = _job_dirs(cfgmod.load(), jid, _queue_params(row))
        payload = readermod.build_reader_payload(work, jid)
        payload["title"] = full["title"]
        handler._json(payload)
        return True
    if action == "media" and method == "GET":
        mp = cfgmod.project_path(row.get("media_path") or "")
        if not mp.is_file():
            handler._json({"error": "源视频不存在"}, 404)
            return True
        _serve_media_range(handler, mp)
        return True
    if action.startswith("asset/") and method == "GET":
        from app import reader as readermod
        _, work = _job_dirs(cfgmod.load(), jid, _queue_params(row))
        rel = action[len("asset/"):]
        target = readermod.safe_asset_path(work, rel)
        if target is None:
            handler._json({"error": "资源不存在或路径非法"}, 404)
            return True
        handler._file(target)
        return True
    if action == "result" and method == "GET":
        name = q.get("name", "notes.tex")
        f = _queue_result(row, name)
        if f is None or not f.is_file():
            handler._json({"error": "文件尚未生成"}, 404)
            return True
        handler._json({"name": name,
                       "content": f.read_text(encoding="utf-8", errors="replace")})
        return True
    handler._json({"error": "未知任务操作"}, 404)
    return True


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version = "Lecture2TeX/1.0"
    timeout = 120   # socket 空闲超时：卡死的上传/挂死的连接不再永久占用线程（逐次 recv 计时）

    # ---------------------------------------------------------- plumbing --
    def log_message(self, fmt, *args):  # 静默默认访问日志
        pass

    def _json(self, obj, code=200, cookie=None):
        body = json.dumps(obj, ensure_ascii=False).encode("utf-8")
        self.send_response(code)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        if cookie is not None:
            self.send_header("Set-Cookie", auth.cookie(cookie))
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        if self.close_connection:
            self.send_header("Connection", "close")
        self.end_headers()
        self.wfile.write(body)

    def _file(self, path: Path, download_name: str | None = None, cache_control: str = "no-store"):
        data = path.read_bytes()
        ext = path.suffix.lower()
        ctype = {
            ".js": "application/javascript; charset=utf-8",
            ".mjs": "application/javascript; charset=utf-8",
            ".css": "text/css; charset=utf-8",
            ".woff2": "font/woff2",
            ".ttf": "font/ttf",
            ".svg": "image/svg+xml",
            ".bcmap": "application/octet-stream",
            ".pfb": "application/octet-stream",
        }.get(ext) or mimetypes.guess_type(str(path))[0] or "application/octet-stream"
        self.send_response(200)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(data)))
        self.send_header("Cache-Control", cache_control)
        if download_name:
            q = urllib.parse.quote(download_name)
            self.send_header("Content-Disposition", f"attachment; filename*=UTF-8''{q}")
        self.end_headers()
        self.wfile.write(data)

    def _body(self) -> dict:
        n = int(self.headers.get("Content-Length") or 0)
        if n <= 0:
            return {}
        return json.loads(self.rfile.read(n).decode("utf-8") or "{}")

    def _same_origin(self) -> bool:
        """只接受本机页面发来的请求。

        服务虽然只听 127.0.0.1，但用户浏览器里的**任何网页**都能往 127.0.0.1:8322 发请求：
        没有这道检查时，恶意网页可以 POST /api/config 把 llm.base_url 改成自己的服务器，
        下一次总结就把 API Key 连同讲稿一起发过去。浏览器跨站请求一定带 Origin（或至少
        Sec-Fetch-Site），Host 也要是本机名（挡 DNS 重绑定）。
        """
        # WSL2 NAT 下浏览器会用私网 IP 直连；只放行 IP 字面量，域名仍挡 DNS 重绑定。
        host = (self.headers.get("Host") or "").rsplit(":", 1)[0].strip("[]")
        if not _local_host(host):
            return False
        origin = self.headers.get("Origin")
        if origin:
            public_origin = os.environ.get("VIDSUM_PUBLIC_ORIGIN", "").rstrip("/")
            if public_origin and origin == public_origin:
                return True
            o = urllib.parse.urlparse(origin)
            return _local_host(o.hostname or "") and \
                o.port == self.server.server_address[1]
        return self.headers.get("Sec-Fetch-Site", "same-origin") in ("same-origin", "none")

    def _is_upload(self) -> bool:
        """允许媒体和考点资料上传使用相应的二进制请求体。"""
        p = self.path.split("?", 1)[0]
        ctype = (self.headers.get("Content-Type") or "").lower()
        return ((p == "/api/upload" and "multipart/form-data" in ctype)
                or (p == "/api/upload/chunk" and "application/octet-stream" in ctype)
                or (p == "/api/exam-points/import"
                    and ctype.split(";", 1)[0].strip() in ("application/octet-stream", "application/pdf", "application/zip")))

    def _route(self, method: str):
        try:
            if not self._same_origin():
                return self._json({"error": "拒绝跨站请求"}, 403)
            if method == "POST" and self.headers.get("Content-Length", "0") not in ("", "0") \
                    and "application/json" not in (self.headers.get("Content-Type") or "") \
                    and not self._is_upload():
                # text/plain 的跨站 POST 不触发 CORS 预检，这里一并挡掉；
                return self._json({"error": "只接受 application/json"}, 415)
            self._dispatch(method)
        except (BrokenPipeError, ConnectionResetError):
            pass
        except Exception as e:
            traceback.print_exc()
            try:
                self._json({"error": f"{e}"}, 500)
            except Exception:
                pass

    # ----------------------------------------------------------- routing --
    def do_GET(self):
        self._route("GET")

    def do_POST(self):
        self._route("POST")

    def _dispatch(self, method: str):
        u = urllib.parse.urlparse(self.path)
        q = {k: v[0] for k, v in urllib.parse.parse_qs(u.query).items()}
        path = u.path
        cfg = cfgmod.load()

        local_client = (os.environ.get("LECTURE_LOCAL_CLIENT") == "1"
                        and self.client_address[0] in ("127.0.0.1", "::1")
                        and self.server.server_address[0] in ("127.0.0.1", "::1"))
        token = auth.token_from(self.headers.get("Cookie"))
        username = "local" if local_client else auth.user(token)
        if path == "/api/auth/me" and method == "GET":
            return self._json({"username": username, "local_client": local_client}) if username else self._json({"error": "请先登录"}, 401)
        if path in ("/api/auth/login", "/api/auth/register") and method == "POST":
            try:
                body = self._body()
                if not isinstance(body, dict):
                    raise ValueError("请求格式错误")
                name, password = body.get("username"), body.get("password")
                if path.endswith("/register"):
                    auth.register(name, password)
                session = auth.login(name, password)
                if not session:
                    return self._json({"error": "用户名或密码错误"}, 401)
                auth.logout(token)
                return self._json({"username": name}, cookie=session)
            except (ValueError, TypeError) as e:
                return self._json({"error": str(e)}, 400)
        if path == "/api/auth/logout" and method == "POST":
            auth.logout(token)
            return self._json({"ok": True}, cookie="")
        if path == "/login" and method == "GET":
            return self._file(WEB_DIR / "login.html")
        if not username and not path.startswith("/assets/"):
            if path in ("/", "/index.html", "/reader.html") and method == "GET":
                self.send_response(302)
                self.send_header("Location", "/login")
                self.send_header("Content-Length", "0")
                self.end_headers()
                return
            return self._json({"error": "请先登录"}, 401)

        # 用量看板取数保留常规会话与同源校验
        if path.startswith("/api/usage/"):
            return usagemod.dispatch_api(self, method, path, q)

        if method == "GET" and path in ("/", "/index.html"):
            return self._file(WEB_DIR / "index.html")
        if method == "GET" and path == "/reader.html":
            return self._file(WEB_DIR / "reader.html")

        if method == "GET" and path.startswith("/assets/"):
            rel = path[len("/assets/"):]
            root = WEB_DIR.resolve()
            f = (root / rel).resolve()
            if root not in f.parents:
                return self._json({"error": "非法路径"}, 403)
            if not f.is_file():
                return self._json({"error": "not found"}, 404)
            cc = "public, max-age=86400" if rel.startswith("vendor/") else "no-store"
            return self._file(f, cache_control=cc)

        # 临时诊断：绕过前端 JS，直接看服务端渲染产物是否正常
        if method == "GET" and path == "/diag":
            from pathlib import Path as _P
            from app.mdrender import render_md_to_html
            done = sorted(_P("outputs").glob("*/summary.md"),
                          key=lambda p: p.stat().st_mtime, reverse=True)
            if not done:
                return self._json({"error": "暂无已完成的总结"}, 404)
            src = done[0].read_text(encoding="utf-8")
            body = render_md_to_html(src)
            css = ("body{background:#fff;color:#111;font:14px/1.6 -apple-system,'PingFang SC',sans-serif;"
                   "max-width:900px;margin:30px auto;padding:0 20px}"
                   "h1,h2,h3,h4,h5,h6{margin:14px 0 8px}h2{font-size:16px}h3{font-size:14px;color:#0b7ec2}"
                   "h4,h5,h6{font-size:13.5px;color:#5a6472}"
                   "p{margin:6px 0}ul{margin:6px 0 6px 20px}li{margin:3px 0}"
                   ".ts{color:#0ea36b;font-family:monospace;font-size:12px;font-weight:600}"
                   ".mathwrap.inline{display:inline-block;vertical-align:middle;margin:0 1px}"
                   ".mathwrap.inline .eq-inline{vertical-align:middle}"
                   ".mathwrap.block{display:block;text-align:center;margin:10px 0;overflow-x:auto}"
                   ".mathwrap.block .eq-block{max-width:100%;height:auto}"
                   ".mdtable{border-collapse:collapse;margin:10px 0;font-size:13px;width:100%}"
                   ".mdtable th,.mdtable td{border:1px solid #ddd;padding:6px 10px;text-align:left}"
                   ".codeblock{background:#f8fafb;border:1px solid #ddd;border-radius:8px;padding:10px;"
                   "font-family:monospace;font-size:12px;white-space:pre-wrap;color:#41505f}")
            html = (f"<!DOCTYPE html><html><head><meta charset='utf-8'><title>诊断对照页</title>"
                    f"<style>{css}</style></head><body>"
                    f"<p style='background:#e7f6ef;padding:8px;border-radius:8px'>诊断对照页：此页面由服务端直接渲染，"
                    f"不经过任何前端 JS。文件：{done[0]}</p><div class='md'>{body}</div></body></html>")
            data = html.encode("utf-8")
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            return

        if path.startswith("/api/"):
            if method == "GET" and path == "/api/system":
                return self._json(api_system(cfg))
            if method == "GET" and path == "/api/courses":
                return self._json(readonlymod.courses(MGR))
            if method == "GET" and path.startswith("/api/courses/"):
                cid = urllib.parse.unquote(path[len("/api/courses/"):])
                data = readonlymod.courses(MGR)
                course = next((c for c in data.get("courses", []) if c.get("id") == cid), None)
                if not course:
                    return self._json({"error": "课程不存在"}, 404)
                return self._json({"source": data.get("source"), "course": course})
            if method == "POST" and path == "/api/exam-points/import":
                if not self._is_upload():
                    return self._json({"error": "请上传 PDF 或 ZIP 文件"}, 415)
                try:
                    size = int(self.headers.get("Content-Length", "0"))
                except ValueError:
                    return self._json({"error": "文件大小无效"}, 400)
                if size <= 0:
                    return self._json({"error": "文件为空"}, 400)
                if size > exam_extract.MAX_UPLOAD:
                    self.close_connection = True
                    return self._json({"error": "文件不得超过 64 MB"}, 413)
                course = (q.get("course") or "").strip()
                filename = (q.get("filename") or "").strip()
                if not course or len(course) > 120 or not filename or len(filename) > 255:
                    return self._json({"error": "请填写课程名称并选择文件"}, 400)
                course_id = next(
                    (c["id"] for c in readonlymod.courses(MGR)["courses"]
                     if c["name"] == course and not c["id"].startswith("cat-")),
                    exam_extract.new_course_id(course),
                )
                try:
                    body = self.rfile.read(size)
                    if len(body) != size:
                        raise ValueError("文件上传不完整")
                    ai_config = exam_extract.deepseek_settings(cfg) if q.get("ai") == "1" else None
                    result = exam_extract.import_file(
                        readonlymod.DATA, filename=filename, body=body,
                        course_id=course_id, course=course, ai_config=ai_config,
                    )
                except LLMAuthError as exc:
                    return self._json({"error": str(exc)}, 400)
                except ValueError as exc:
                    return self._json({"error": str(exc)}, 400)
                except RuntimeError as exc:
                    return self._json({"error": str(exc)}, 503)
                return self._json(result)
            if method == "GET" and path == "/api/exam-points/page":
                try:
                    page = int(q.get("page", ""))
                except ValueError:
                    return self._json({"error": "页码无效"}, 400)
                image = exam_extract.page_image(readonlymod.DATA, q.get("course", ""), q.get("doc", ""), page)
                if image is None:
                    return self._json({"error": "原页预览不可用"}, 404)
                self.send_response(200)
                self.send_header("Content-Type", "image/jpeg")
                self.send_header("Content-Length", str(len(image)))
                self.send_header("Cache-Control", "private, no-cache")
                self.end_headers()
                self.wfile.write(image)
                return
            if method == "GET" and path == "/api/exam-points":
                return self._json(readonlymod.exam_points(
                    q.get("course") or None,
                    q.get("importance") or None,
                    q.get("mastery") or None,
                    q.get("q") or None,
                ))
            if method == "GET" and path == "/api/library":
                result = readonlymod.library(MGR)
                if _queue_enabled():
                    conn = _qconn()
                    try:
                        rows = storemod.list_jobs(conn, username)
                    finally:
                        conn.close()
                    for row in rows:
                        params = _queue_params(row)
                        if row["status"] != "succeeded" or params.get("mode") != "notes" or params.get("work_dir"):
                            continue
                        job = _queue_view(row, full=True)
                        if not job["files"].get("notes.pdf"):
                            continue
                        result["items"].append(readonlymod.library_item(job))
                return self._json(result)
            if method == "GET" and path == "/api/search":
                return self._json(readonlymod.search(q.get("q", ""), MGR))
            if method == "GET" and path == "/api/health":
                return self._json(readonlymod.health(MGR))
            if method == "GET" and path == "/api/knowledge":
                return self._json(knowledgemod.knowledge(q.get("course") or None))
            if method == "GET" and path == "/api/glossary":
                return self._json(knowledgemod.glossary(q.get("course") or None))
            if method == "GET" and path == "/api/formulas":
                return self._json(knowledgemod.formulas(q.get("course") or None))
            if method == "GET" and path == "/api/past-exams":
                return self._json(knowledgemod.past_exams(q.get("course") or None))
            if method == "GET" and path == "/api/graph":
                return self._json(knowledgemod.graph(q.get("course") or None))
            if method == "GET" and path == "/api/mindmap":
                return self._json(knowledgemod.mindmap(q.get("course") or None))
            if method == "GET" and path == "/api/compare":
                return self._json(knowledgemod.compare(q.get("course") or None))
            if method == "GET" and path == "/api/timeline":
                return self._json(knowledgemod.timeline(q.get("course") or None))
            if method == "GET" and path == "/api/syllabus":
                return self._json(knowledgemod.syllabus(q.get("course") or None))
            if path == "/api/generated":
                if method == "GET":
                    return self._json(generatemod.list_generated(q.get("course") or None))
                if method == "POST":
                    try:
                        return self._json({"item": generatemod.create(self._body(), MGR)})
                    except ValueError as e:
                        return self._json({"error": str(e)}, 400)
            if method == "GET" and path == "/api/generated/diff":
                try:
                    return self._json(generatemod.diff(q.get("left") or "", q.get("right") or ""))
                except ValueError as e:
                    return self._json({"error": str(e)}, 400)
            if path.startswith("/api/generated/"):
                rest = [x for x in path[len("/api/generated/"):].split("/") if x]
                if not rest:
                    return self._json({"error": "未知接口"}, 404)
                gid = urllib.parse.unquote(rest[0])
                if method == "GET" and len(rest) == 1:
                    item = generatemod.get_generated(gid)
                    return self._json(item) if item else self._json({"error": "资料不存在"}, 404)
                if method == "GET" and len(rest) == 2 and rest[1] == "file":
                    name = q.get("name", "")
                    f = generatemod.artifact_path(gid, name)
                    if not f:
                        return self._json({"error": "非法文件名"}, 400)
                    return self._file(f, download_name=f"{gid}-{name}")
                if method == "POST" and len(rest) == 2 and rest[1] == "delete":
                    return self._json({"ok": generatemod.delete(gid)})
                return self._json({"error": "未知接口"}, 404)
            if path == "/api/questions":
                if method == "GET":
                    return self._json(practicemod.list_questions(q.get("course") or None,
                                                               q.get("point") or None))
                if method == "POST":
                    try:
                        return self._json(practicemod.generate_questions(self._body()))
                    except ValueError as e:
                        return self._json({"error": str(e)}, 400)
            if method == "POST" and path == "/api/questions/check":
                return self._json(practicemod.check_questions(self._body()))
            if path.startswith("/api/questions/"):
                rest = [x for x in path[len("/api/questions/"):].split("/") if x]
                if method == "POST" and len(rest) == 2 and rest[1] == "delete":
                    return self._json({"ok": practicemod.delete_question(urllib.parse.unquote(rest[0]))})
                return self._json({"error": "未知接口"}, 404)
            if path == "/api/quizzes":
                if method == "GET":
                    return self._json(practicemod.list_quizzes(q.get("course") or None))
                if method == "POST":
                    try:
                        return self._json({"quiz": practicemod.build_quiz(self._body())})
                    except ValueError as e:
                        return self._json({"error": str(e)}, 400)
            if path.startswith("/api/quizzes/"):
                rest = [x for x in path[len("/api/quizzes/"):].split("/") if x]
                if not rest:
                    return self._json({"error": "未知接口"}, 404)
                qid = urllib.parse.unquote(rest[0])
                if method == "GET" and len(rest) == 1:
                    quiz = practicemod.get_quiz(qid, with_answers=q.get("answers") == "1")
                    return self._json(quiz) if quiz else self._json({"error": "试卷不存在"}, 404)
                if method == "POST" and len(rest) == 2 and rest[1] == "submit":
                    try:
                        return self._json(practicemod.submit_quiz(qid, self._body().get("answers") or {}))
                    except ValueError as e:
                        return self._json({"error": str(e)}, 400)
                return self._json({"error": "未知接口"}, 404)
            if method == "GET" and path == "/api/flashcards":
                return self._json(practicemod.flashcards(q.get("course") or None, vault_id=q.get("vault") or None))
            if path.startswith("/api/flashcards/"):
                rest = [x for x in path[len("/api/flashcards/"):].split("/") if x]
                if method == "POST" and len(rest) == 2 and rest[1] == "review":
                    return self._json(practicemod.review_card(urllib.parse.unquote(rest[0]),
                                                               self._body().get("grade") or "good"))
                return self._json({"error": "未知接口"}, 404)
            if method == "GET" and path == "/api/wrongbook":
                return self._json(practicemod.list_wrong(q.get("course") or None,
                                                          include_resolved=q.get("all") == "1"))
            if path.startswith("/api/wrongbook/"):
                rest = [x for x in path[len("/api/wrongbook/"):].split("/") if x]
                wid = urllib.parse.unquote(rest[0]) if rest else ""
                if method == "POST" and len(rest) == 2 and rest[1] == "resolve":
                    return self._json({"ok": practicemod.update_wrong(wid, True)})
                if method == "POST" and len(rest) == 2 and rest[1] == "delete":
                    return self._json({"ok": practicemod.delete_wrong(wid)})
                return self._json({"error": "未知接口"}, 404)
            if method == "GET" and path == "/api/config":
                safe = json.loads(json.dumps(cfg, ensure_ascii=False))
                safe["llm"]["api_key"] = cfgmod.mask_key(safe["llm"].get("api_key", ""))
                return self._json(safe)
            if method == "POST" and path == "/api/config":
                body = self._body()
                cur = cfgmod.load()
                for section in ("server", "asr", "llm"):
                    if section in body and isinstance(body[section], dict):
                        for k, v in body[section].items():
                            if section == "llm" and k == "api_key":
                                # 空串/掩码值表示不修改
                                if v and "****" not in v:
                                    cur[section][k] = v.strip()
                                continue
                            if section == "llm" and k in ("price_prompt", "price_completion", "price_cached_prompt"):
                                if v is None or v == "":
                                    cur[section][k] = None
                                else:
                                    try:
                                        fv = float(v)
                                        cur[section][k] = fv if fv >= 0 else None
                                    except (TypeError, ValueError):
                                        cur[section][k] = None
                                continue
                            cur[section][k] = v
                cfgmod.save(cur)
                return self._json({"ok": True, "key_masked": cfgmod.mask_key(cur["llm"].get("api_key", ""))})
            if method == "POST" and path == "/api/test-llm":
                return self._json(api_test_llm(cfg))
            if method == "GET" and path == "/api/browse":
                try:
                    return self._json(api_browse(cfg, q.get("path", "")))
                except Exception as e:
                    return self._json({"error": str(e)}, 400)
            if path == "/api/upload/chunk" and method == "POST":
                try:
                    raw_course = urllib.parse.unquote(
                        self.headers.get("X-Upload-Course") or q.get("course") or ""
                    ).strip()
                    allocator = None
                    if raw_course:
                        from app import vault as vaultmod
                        vaultmod.sanitize_course_name(raw_course)

                        def _alloc_chunk(orig_name: str):
                            ldir, cname, no = vaultmod.allocate_lecture_dir(raw_course)
                            ext = Path(orig_name).suffix.lower() or ".mp4"
                            return ldir / f"{no}{ext}", {
                                "course": cname, "lecture_no": no, "work_dir": cfgmod.project_reference(ldir),
                            }
                        allocator = _alloc_chunk
                    info = uploadmod.save_chunk(self, cfgmod.uploads_dir(cfg),
                                                cfgmod.upload_max_bytes(cfg), username,
                                                final_allocator=allocator)
                    if info.get("path"):
                        info["path"] = cfgmod.project_reference(info["path"])
                    return self._json(info)
                except ValueError as e:
                    self.close_connection = True
                    return self._json({"error": str(e)}, 400)
                except uploadmod.UploadError as e:
                    self.close_connection = True
                    body = {"error": str(e)}
                    if e.offset is not None:
                        body["offset"] = e.offset
                    return self._json(body, e.http_status)
            if path == "/api/upload" and method == "POST":
                try:
                    raw_course = urllib.parse.unquote(
                        self.headers.get("X-Upload-Course") or q.get("course") or ""
                    ).strip()
                    allocator = None
                    if raw_course:
                        from app import vault as vaultmod
                        vaultmod.sanitize_course_name(raw_course)

                        def _alloc_stream(orig_name: str):
                            ldir, cname, no = vaultmod.allocate_lecture_dir(raw_course)
                            ext = Path(orig_name).suffix.lower() or ".mp4"
                            return ldir / f"{no}{ext}", {
                                "course": cname, "lecture_no": no, "work_dir": cfgmod.project_reference(ldir),
                            }
                        allocator = _alloc_stream
                    info = uploadmod.save_stream(self, cfgmod.uploads_dir(cfg),
                                                 cfgmod.upload_max_bytes(cfg),
                                                 final_allocator=allocator)
                    if info.get("path"):
                        info["path"] = cfgmod.project_reference(info["path"])
                    return self._json(info)
                except ValueError as e:
                    self.close_connection = True
                    return self._json({"error": str(e)}, 400)
                except uploadmod.UploadError as e:
                    # 请求体可能没读完（413/415 提前拒绝），这条连接不能留着复用
                    self.close_connection = True
                    return self._json({"error": str(e)}, e.http_status)
            if path == "/api/jobs":
                if method == "GET":
                    jobs = MGR.list()
                    if _queue_enabled():
                        conn = _qconn()
                        try:
                            rows = storemod.list_jobs(conn, username)
                        finally:
                            conn.close()
                        jobs += [_queue_view(r, full=False) for r in rows]
                        jobs.sort(key=lambda j: j.get("created") or 0, reverse=True)
                    return self._json({"jobs": jobs})
                if method == "POST":
                    body = self._body()
                    media = (body.get("path") or "").strip()
                    if not media:
                        return self._json({"error": "缺少视频路径"}, 400)
                    media = str(cfgmod.project_path(media))
                    if not Path(media).is_file():
                        return self._json({"error": f"文件不存在: {media}"}, 400)
                    if not is_media_file(media):
                        return self._json({"error": "不是支持的音视频格式"}, 400)
                    mode = body.get("mode") or "summary"
                    if mode not in ("summary", "notes"):
                        return self._json({"error": f"未知任务类型: {mode}"}, 400)
                    audio_only = mode == "summary" or body.get("input_source") == "audio"
                    ok, why = pipeline.available()
                    if not ok:
                        return self._json({"error": why}, 400)
                    backend = body.get("backend") or cfgmod.default_backend(cfg)
                    if backend not in ("local", "api"):
                        return self._json({"error": f"未知后端: {backend}"}, 400)
                    from app import vault as vaultmod
                    req_course = (body.get("course") or "").strip()
                    work_dir = ""
                    detected = vaultmod.detect_vault_lecture_dir(Path(media))
                    if detected is not None:
                        vdir, vcname, _vno = detected
                        work_dir = str(vdir)
                        if not req_course:
                            req_course = vcname
                    elif req_course:
                        try:
                            import shutil
                            ldir, cname, no = vaultmod.allocate_lecture_dir(req_course)
                            ext = Path(media).suffix.lower() or ".mp4"
                            dest_media = ldir / f"{no}{ext}"
                            shutil.copy2(media, dest_media)
                            media = str(dest_media)
                            work_dir = str(ldir)
                            req_course = cname
                        except (OSError, ValueError) as e:
                            return self._json({"error": f"分配课程目录失败: {e}"}, 400)
                    params = {
                        "mode": mode,
                        "backend": backend,
                        "summarize": bool(body.get("summarize")),
                        "language": body.get("language") or "auto",
                        "style": body.get("style") or "course",
                        "title": body.get("title") or (f"{req_course} · 第 {Path(work_dir).name} 讲" if work_dir and Path(work_dir).name.isdigit() and req_course else Path(media).stem),
                        "category": (body.get("category") or req_course).strip(),
                        "course": req_course,
                        "work_dir": cfgmod.project_reference(work_dir),
                        "extra_request": (body.get("extra_request") or "").strip(),
                    }
                    if audio_only:
                        params = storemod.audio_notes_params(params)
                    if _queue_enabled():
                        conn = _qconn()
                        try:
                            media_ref = cfgmod.project_reference(media)
                            up = storemod.register_upload(
                                conn, username, Path(media).name, media_ref,
                                Path(media).stat().st_size)
                            jid, how = storemod.create_job(
                                conn, username, media_ref, params, upload_id=up,
                                idem_key=self.headers.get("Idempotency-Key"),
                                title=params["title"])
                            row = storemod.get_job(conn, username, jid)
                        finally:
                            conn.close()
                        if how == "exists":
                            return self._json({"job": _queue_view(row), "idempotent": True})
                        return self._json({"job": _queue_view(row)}, 202)
                    job = MGR.create(media, params)
                    return self._json({"job": job.to_dict()})
            m = _match_job(path)
            if m:
                jid, action = m
                if _queue_enabled():
                    conn = _qconn()
                    try:
                        qrow = storemod.get_job(conn, username, jid)
                    finally:
                        conn.close()
                    if qrow is not None:
                        return _queue_route(self, qrow, action, method, q)
                    if MGR is None:
                        return self._json({"error": "任务不存在"}, 404)
                job = MGR.get(jid) if MGR is not None else None
                if not job:
                    return self._json({"error": "任务不存在"}, 404)
                if action == "" and method == "GET":
                    after = int(q.get("after", "0") or 0)
                    evs, nxt = job.events_after(after)
                    d = job.to_dict()
                    if job.params.get("mode") == "notes":
                        try:
                            d["review"] = pipeline.read_review(
                                job.lecture_work_dir() if hasattr(job, "lecture_work_dir")
                                else job.out_dir / "work")
                        except Exception:
                            d["review"] = {"state": "unreadable",
                                           "label": "校验报告不可读",
                                           "has_json": False, "has_markdown": False,
                                           "blocking": False, "errors": 0, "attempts": 0}
                    d["events"] = evs
                    d["next"] = nxt
                    return self._json(d)
                if action == "resume" and method == "POST":
                    body = self._body()
                    patch = {k: body[k] for k in ("language", "style", "extra_request") if k in body}
                    ok = MGR.resume(jid, patch or None)
                    return self._json({"ok": ok})
                if method == "POST" and action in ("cancel", "resume", "delete"):
                    ok = getattr(MGR, action)(jid)
                    return self._json({"ok": ok})
                if action == "meta" and method == "POST":
                    body = self._body()
                    j2 = MGR.set_meta(jid, body.get("title"), body.get("category"))
                    if not j2:
                        return self._json({"error": "任务不存在"}, 404)
                    return self._json({"job": j2.to_dict(brief=True)})
                if action == "result" and method == "GET":
                    name = q.get("name", "summary.md")
                    if name not in SAFE_RESULT_FILES:
                        return self._json({"error": "非法文件名"}, 400)
                    f = job.result_path(name)
                    if f is None or not f.is_file():
                        return self._json({"error": "文件尚未生成"}, 404)
                    return self._json({"name": name, "content": f.read_text(encoding="utf-8", errors="replace")})
                if action == "result-html" and method == "GET":
                    name = q.get("name", "summary.md")
                    if name not in SAFE_RESULT_FILES:
                        return self._json({"error": "非法文件名"}, 400)
                    f = job.result_path(name) or (job.out_dir / name)
                    if not f.exists():
                        return self._json({"error": "文件尚未生成"}, 404)
                    if name in REVIEW_TEXT_ONLY:
                        # 校验报告按纯文本给：模型写出来的正文不得当 HTML 执行
                        return self._json({"name": name,
                                           "content": f.read_text(encoding="utf-8",
                                                                  errors="replace")})
                    from app.mdrender import render_md_to_html
                    html = render_md_to_html(f.read_text(encoding="utf-8", errors="replace"))
                    return self._json({"name": name, "html": html})
                if action == "file" and method == "GET":
                    name = q.get("name", "")
                    f = job.result_path(name)          # 白名单：转写/总结 + 讲义 PDF/TeX
                    if f is None:
                        return self._json({"error": "非法文件名"}, 400)
                    if not f.exists():
                        return self._json({"error": "文件尚未生成"}, 404)
                    return self._file(f, download_name=f"{job.title}_{name}")
            if path == "/api/vault/reading-state":
                if not local_client:
                    self.close_connection = True
                    return self._json({"error": "请在本地客户端操作"}, 403)
                from app import vault as vaultmod
                try:
                    if method == "GET":
                        return self._json(vaultmod.reading_state(q.get("key", "")))
                    if not 0 < int(self.headers.get("Content-Length") or "0") <= 512 * 1024:
                        self.close_connection = True
                        return self._json({"error": "阅读状态请求大小无效"}, 400)
                    body = self._body()
                    if not isinstance(body, dict) or not isinstance(body.get("state"), dict):
                        raise ValueError("阅读状态格式无效")
                    return self._json(vaultmod.reading_state(body.get("key"), body["state"]))
                except (OSError, ValueError) as exc:
                    return self._json({"error": str(exc)}, 400)
            if path in ("/api/vault/import", "/api/vault/unlink") and method == "POST":
                if not local_client:
                    self.close_connection = True
                    return self._json({"error": "请在本地客户端操作"}, 403)
                from app import vault as vaultmod
                try:
                    body = self._body()
                    if not isinstance(body, dict):
                        raise ValueError("请求数据格式无效")
                    if path.endswith("/unlink"):
                        vaultmod.unlink_lecture(body.get("id"))
                        return self._json({"ok": True})
                    lid = vaultmod.link_lecture(body.get("title"), body.get("pdf"), body.get("video"))
                    return self._json({"id": lid}, 201)
                except (OSError, ValueError) as exc:
                    return self._json({"error": str(exc)}, 400)
            if path == "/api/vault/cache" and method == "GET":
                from app import vault as vaultmod
                return self._json(vaultmod.media_cache_stats())
            if path == "/api/vault/cache/clear" and method == "POST":
                from app import vault as vaultmod
                return self._json(vaultmod.clear_media_cache())
            if path == "/api/vault/course-dirs" and method == "GET":
                from app import vault as vaultmod
                return self._json({
                    "vault_dir": str(vaultmod.vault_root()),
                    "courses": vaultmod.list_course_dirs(),
                })
            if path == "/api/vault/course-dirs" and method == "POST":
                from app import vault as vaultmod
                body = self._body()
                try:
                    info = vaultmod.create_course_dir(body.get("name") or "")
                    return self._json({"course": info}, 201)
                except ValueError as exc:
                    return self._json({"error": str(exc)}, 400)
            if path == "/api/vault/course-dirs/merge" and method == "POST":
                from app import vault as vaultmod
                body = self._body()
                try:
                    res = vaultmod.merge_course_dirs(
                        body.get("source") or "", body.get("target") or "",
                    )
                    return self._json(res)
                except (OSError, ValueError) as exc:
                    return self._json({"error": str(exc)}, 400)
            if path == "/api/vault/lectures" and method == "GET":
                from app import vault as vaultmod
                return self._json({
                    "vault_dir": str(vaultmod.vault_root()),
                    "local_client": os.environ.get("LECTURE_LOCAL_CLIENT", "").strip() == "1",
                    "api_rev": vaultmod.VAULT_API_REV,
                    "lectures": vaultmod.list_lectures(),
                })
            if path.startswith("/api/vault/lectures/") and method == "GET":
                from app import reader as readermod, vault as vaultmod
                parts = [p for p in path.split("/") if p]
                # /api/vault/lectures/<lid>/<action...>
                if len(parts) >= 5:
                    lid = urllib.parse.unquote(parts[3])
                    vact = "/".join(parts[4:])
                    ldir = vaultmod.resolve_lecture_dir(lid)
                    if ldir is None:
                        return self._json({"error": "讲次不存在"}, 404)
                    audio_only = q.get("variant") == "audio"
                    if vact == "reader":
                        payload = vaultmod.build_vault_reader_payload(lid, audio_only=audio_only)
                        if payload is None:
                            return self._json({"error": "该版本讲义尚未生成"}, 404)
                        return self._json(payload)
                    if vact == "prepare-media":
                        vid = vaultmod._find_video(ldir)
                        if vid is None:
                            return self._json({"ready": False, "error": "该讲次无本地视频"}, 404)
                        playable, err = vaultmod.prepare_media(vid)
                        if playable is None:
                            return self._json({"ready": False, "error": err or "本地视频不可读"}, 502)
                        return self._json({
                            "ready": True,
                            "media_url": f"/api/vault/lectures/{urllib.parse.quote(lid)}/media",
                        })
                    if vact == "media":
                        vid = vaultmod._find_video(ldir)
                        if vid is None:
                            return self._json({"error": "该讲次未附带本地视频"}, 404)
                        playable = vaultmod.playable_media_path(vid)
                        if playable is None:
                            return self._json({"error": "本地视频无法读取（可能是跨系统软链）"}, 404)
                        return _serve_media_range(self, playable)
                    if vact == "pdf":
                        pdf = vaultmod._find_pdf(ldir, audio_only=audio_only)
                        if pdf is None:
                            return self._json({"error": "PDF 尚未生成"}, 404)
                        return self._file(pdf)
                    if vact.startswith("asset/"):
                        rel = vact[len("asset/"):]
                        if audio_only and vaultmod._find_pdf(ldir, audio_only=True) is None:
                            return self._json({"error": "该版本讲义尚未生成"}, 404)
                        work = vaultmod.lecture_content_dir(ldir, audio_only=audio_only)
                        target = readermod.safe_asset_path(work, rel)
                        if target is None:
                            return self._json({"error": "资源不存在或路径非法"}, 404)
                        return self._file(target)
            if method == "GET" and path == "/api/knowledge-hub":
                return self._json(readonlymod.knowledge_hub(q.get("course") or None, MGR))
            if method == "POST" and path == "/api/knowledge-hub/export":
                body = self._body()
                return self._json(readonlymod.export_course_brief(
                    body.get("course_id") or None, MGR, use_llm=bool(body.get("use_llm")),
                ))
            if path == "/api/qa/status" and method == "GET":
                from app import qa as qamod
                return self._json(qamod.status())
            if path == "/api/qa/history" and method == "GET":
                from app import qa as qamod
                return self._json(qamod.get_history())
            if path == "/api/qa/clear" and method == "POST":
                from app import qa as qamod
                return self._json(qamod.clear_history())
            if path == "/api/qa/ask" and method == "POST":
                from app import qa as qamod
                body = self._body()
                try:
                    res = qamod.ask(
                        body.get("question") or "",
                        course_id=str(body.get("course_id") or "").strip(),
                        vault_id=str(body.get("vault_id") or "").strip(),
                        point_id=str(body.get("point_id") or "").strip(),
                        history=body.get("history") if isinstance(body.get("history"), list) else None,
                    )
                    return self._json(res)
                except ValueError as exc:
                    return self._json({"error": str(exc)}, 400)
            if path == "/api/qa/to-flashcard" and method == "POST":
                body = self._body()
                try:
                    card = practicemod.add_custom_flashcard(
                        body.get("front") or "",
                        body.get("back") or "",
                        course_id=str(body.get("course_id") or ""),
                        vault_id=str(body.get("vault_id") or ""),
                        point_id=str(body.get("point_id") or ""),
                        reader_url=str(body.get("reader_url") or ""),
                    )
                    return self._json({"card": card}, 201)
                except ValueError as exc:
                    return self._json({"error": str(exc)}, 400)
            if path.startswith("/api/vault/lectures/") and path.endswith("/extract-exam") and method == "POST":
                from app import exam_extract as exammod, vault as vaultmod
                parts = [p for p in path.split("/") if p]
                if len(parts) == 5:
                    lid = urllib.parse.unquote(parts[3])
                    ldir = vaultmod.resolve_lecture_dir(lid)
                    if ldir is None:
                        return self._json({"error": "讲次不存在"}, 404)
                    pdf = vaultmod._find_pdf(ldir)
                    if pdf is None:
                        return self._json({"error": "该讲次没有可提取考点的 PDF"}, 400)
                    lecs = [x for x in vaultmod.list_lectures() if x["id"] == lid]
                    meta = lecs[0] if lecs else {"course_id": "vault-single", "course": "单讲目录", "title": lid}
                    cid = meta["course_id"]
                    cname = meta["course"]
                    fname = f"{meta.get('no') or lid}.pdf"
                    try:
                        res = exammod.import_file(
                            readonlymod.DATA,
                            filename=fname,
                            body=pdf.read_bytes(),
                            course_id=cid,
                            course=cname,
                            vault_id=lid,
                        )
                        return self._json({**res, "vault_id": lid, "course_name": cname})
                    except ValueError as exc:
                        return self._json({"error": str(exc)}, 400)
            if path.startswith("/api/vault/courses/") and path.endswith("/extract-exam") and method == "POST":
                from app import exam_extract as exammod, vault as vaultmod
                parts = [p for p in path.split("/") if p]
                if len(parts) == 5:
                    cid = urllib.parse.unquote(parts[3])
                    lecs = [x for x in vaultmod.list_lectures()
                            if (x["course_id"] == cid or x["course"] == cid) and x["has_pdf"]]
                    if not lecs:
                        return self._json({"error": "该课程下没有可提取的本地 PDF 讲义"}, 404)
                    cname = lecs[0]["course"]
                    target_cid = lecs[0]["course_id"]
                    total_imp = total_upd = total_dup = total_sel = 0
                    skipped = []
                    for lec in lecs:
                        ldir = vaultmod.resolve_lecture_dir(lec["id"])
                        pdf = vaultmod._find_pdf(ldir) if ldir else None
                        if pdf is None:
                            continue
                        fname = f"{lec.get('no') or lec['id']}.pdf"
                        try:
                            r = exammod.import_file(
                                readonlymod.DATA,
                                filename=fname,
                                body=pdf.read_bytes(),
                                course_id=target_cid,
                                course=cname,
                                vault_id=lec["id"],
                            )
                            total_imp += r.get("imported", 0)
                            total_upd += r.get("updated", 0)
                            total_dup += r.get("duplicates", 0)
                            total_sel += r.get("selected", 0)
                            skipped.extend(r.get("skipped") or [])
                        except ValueError as exc:
                            skipped.append({"file": fname, "reason": str(exc)})
                    return self._json({
                        "course_id": target_cid,
                        "course_name": cname,
                        "lectures_scanned": len(lecs),
                        "imported": total_imp,
                        "updated": total_upd,
                        "duplicates": total_dup,
                        "selected": total_sel,
                        "skipped": skipped,
                    })
            if method == "POST":
                self.close_connection = True  # 请求体尚未读取。
            return self._json({"error": "未知接口"}, 404)

        # 静态资源（无）
        return self._json({"error": "not found"}, 404)


def _serve_media_range(handler, path: Path) -> None:
    """支持 HTTP Range (206 Partial Content) 流式发送音视频，供前端点击时间戳秒级跳转。"""
    import mimetypes
    size = path.stat().st_size
    ctype = mimetypes.guess_type(str(path))[0] or "application/octet-stream"
    rng = (handler.headers.get("Range") or "").strip()
    start, end, status = 0, size - 1, 200
    if rng.startswith("bytes="):
        spec = rng[6:].split(",", 1)[0].strip()
        a, _, b = spec.partition("-")
        try:
            if a:
                start = int(a)
                # 未指定结束字节时限制单次分片为 4MB，防止大视频 Range 拖死连接
                end = int(b) if b else min(start + 4 * 1024 * 1024 - 1, size - 1)
            elif b:
                start = max(0, size - int(b))
                end = size - 1
            if start < 0 or start >= size or end < start:
                handler.send_response(416)
                handler.send_header("Content-Range", f"bytes */{size}")
                handler.end_headers()
                return
            end = min(end, size - 1)
            status = 206
        except ValueError:
            start, end, status = 0, size - 1, 200
    length = max(0, end - start + 1)
    handler.send_response(status)
    handler.send_header("Content-Type", ctype)
    handler.send_header("Accept-Ranges", "bytes")
    handler.send_header("Content-Length", str(length))
    if status == 206:
        handler.send_header("Content-Range", f"bytes {start}-{end}/{size}")
    handler.end_headers()
    try:
        with path.open("rb") as f:
            f.seek(start)
            rem = length
            while rem > 0:
                chunk = f.read(min(65536, rem))
                if not chunk:
                    break
                handler.wfile.write(chunk)
                rem -= len(chunk)
    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
        pass


def _match_job(path: str):
    parts = [p for p in path.split("/") if p]
    if len(parts) >= 3 and parts[0] == "api" and parts[1] == "jobs":
        jid = parts[2]
        action = "/".join(parts[3:]) if len(parts) > 3 else ""
        return jid, action
    return None


class QuietThreadingHTTPServer(ThreadingHTTPServer):
    """浏览器关闭标签页时不要打印无意义的连接重置 traceback。"""

    def handle_error(self, request, client_address):
        exc = sys.exc_info()[1]
        if isinstance(exc, (ConnectionResetError, BrokenPipeError)):
            return
        super().handle_error(request, client_address)


def main():
    global MGR
    ap = argparse.ArgumentParser()
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=None)
    args = ap.parse_args()

    cfg = cfgmod.load()
    host = args.host or cfg["server"].get("host", "127.0.0.1")
    port = args.port or int(cfg["server"].get("port", 8322))

    MGR = jobsmod.JobManager(cfg)
    cfgmod.outputs_dir(cfg).mkdir(parents=True, exist_ok=True)

    srv = QuietThreadingHTTPServer((host, port), Handler)
    print(f"""
  ██╗   ██╗██╗██████╗ ███████╗██╗   ██╗███╗   ███╗
  ╚██╗ ██╔╝██║██╔══██╗██╔════╝██║   ██║████╗ ████║   本地视频语音转写 + GLM 总结
   ╚████╔╝ ██║██║  ██║███████╗██║   ██║██╔████╔██║
    ╚██╔╝  ██║██║  ██║╚════██║██║   ██║██║╚██╔╝██║   ASR: {cfg['asr'].get('model')}
     ██║   ██║██████╔╝███████║╚██████╔╝██║ ╚═╝ ██║   LLM: {cfgmod.llm_settings(cfg).get('model')}
     ╚═╝   ╚═╝╚═════╝ ╚══════╝ ╚═════╝ ╚═╝     ╚═╝
  服务已启动: http://{"127.0.0.1" if host in ("0.0.0.0", "::", "") else host}:{port}   (Ctrl+C 退出)
""", flush=True)
    lan_ip = _lan_ip() if host in ("0.0.0.0", "::", "") else ""
    if lan_ip and not lan_ip.startswith("127."):
        print(f"  WSL / 局域网访问: http://{lan_ip}:{port}", flush=True)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        print("\n正在退出 …（取消在跑的任务）")
        MGR.shutdown()
        srv.server_close()


if __name__ == "__main__":
    main()
