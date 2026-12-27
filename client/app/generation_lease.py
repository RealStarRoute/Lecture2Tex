"""跨设备协调同一教学网实录的首次生成。只交换摘要与本次任务的随机标识。"""
import contextlib
import hashlib
import json
import re
import secrets
import threading
import time
import urllib.error
import urllib.request

TTL = 180


def transition(subject, key, owner, action):
    from .gateway_security import database
    if (not isinstance(key, str) or not re.fullmatch("[a-f0-9]{64}", key)
            or not isinstance(owner, str) or not re.fullmatch("[a-f0-9]{32}", owner)
            or action not in ("acquire", "renew", "release")):
        raise ValueError
    with database() as db:
        db.execute("CREATE TABLE IF NOT EXISTS generation_leases (k TEXT PRIMARY KEY, sid TEXT, owner TEXT, expiry INTEGER)")
        now = int(time.time())
        db.execute("DELETE FROM generation_leases WHERE expiry<=?", (now,))
        args = (key, subject, owner)
        if action == "release":
            return db.execute("DELETE FROM generation_leases WHERE k=? AND sid=? AND owner=?", args).rowcount == 1
        if db.execute("UPDATE generation_leases SET expiry=? WHERE k=? AND sid=? AND owner=?",
                      (now + TTL, *args)).rowcount:
            return True
        if action == "renew":
            return False
        if db.execute("SELECT count(*) FROM generation_leases WHERE sid=?", (subject,)).fetchone()[0] >= 8:
            raise OverflowError
        return db.execute("INSERT OR IGNORE INTO generation_leases VALUES (?,?,?,?)",
                          (*args, now + TTL)).rowcount == 1


def handle(handler):
    length = handler.headers.get("Content-Length", "")
    if not re.fullmatch(r"[0-9]{1,4}", length) or not 0 < int(length) <= 1024:
        handler.close_connection = True
        return handler._json({"error": "请求大小无效"}, 413)
    try:
        body = handler._body()
        ok = transition(handler.gateway_subject, body["key"], body["owner"], body["action"])
    except (ValueError, KeyError, TypeError):
        return handler._json({"error": "任务标识无效"}, 400)
    except OverflowError:
        return handler._json({"error": "正在生成的讲次过多"}, 429)
    return handler._json({"ok": ok})


def request(base, key, owner, action):
    from gateway_access import open_request
    req = urllib.request.Request(base + "/api/model/v1/lecture-lease",
            data=json.dumps(dict(key=key, owner=owner, action=action)).encode(),
            headers={"Content-Type": "application/json"})
    with open_request(req, timeout=12) as resp:
        result = json.load(resp)["ok"]
        if not isinstance(result, bool):
            raise ValueError("讲次协调响应无效")
        return result


def reuse(cfg, work, cid, vid):
    from . import cloud_sync, cloud_study, pku_sync
    from .lecture_pdf import find_notes_pdf
    if find_notes_pdf(work):
        # 排队期间本机已完稿，交给 worker 处理本地缓存、个人版与发布。
        return False
    try:
        cloud_sync.fetch_catalog(cfg, force=True)
        view = pku_sync.build_course_view(cid, cached_catalog=True)
    except (OSError, ValueError, KeyError, RuntimeError):
        return False
    for video in view["videos"]:
        if video["video_id"] == vid and video.get("cloud_lecture"):
            if video["cloud_lecture"].get("needs_replacement"):
                return False
            try:
                cloud_study.prepare(cfg, cid, vid, snapshot=view)
                if find_notes_pdf(work):
                    return False
                pdf = work / "cloud.pdf"
                if pdf.is_file() and cloud_sync._sha256_file(pdf) == video["cloud_lecture"]["sha256"]:
                    return True
            except (OSError, ValueError, RuntimeError):
                pass
            if find_notes_pdf(work):
                return False
            raise RuntimeError("云端已有本讲，但下载或校验失败，请重试下载，已避免重复生成")
    return False


@contextlib.contextmanager
def coordinate(ex, params):
    from . import config, pipeline
    base = config.gateway_url()
    if (params.get("mode") != "notes" or not base or not params.get("work_dir") or params.get("input_source") == "audio"
            or any(params.get(k) for k in ("review_edited", "ignore_review_block", "extra_request", "summarize"))):
        yield False
        return
    work = config.project_path(params["work_dir"])
    try:
        meta = json.loads((work / "pku_meta.json").read_text("utf8"))
        cid, vid = meta["pku_course_id"], meta["video_id"]
    except (OSError, ValueError, KeyError, TypeError):
        yield False
        return
    if (not cid or not vid or (work / "notes.tex").exists()
            or pipeline.resolve_result_file(work, "notes.pdf").exists()):
        yield False
        return
    from . import pku_sync
    slot = pku_sync._slot_id(cid, meta) or vid
    key = hashlib.sha256(json.dumps([cid, slot]).encode()).hexdigest()
    owner = secrets.token_hex(16)
    stop = threading.Event()
    def renew():
        last = time.monotonic()
        while not stop.wait(45):
            try:
                if not request(base, key, owner, "renew"):
                    ex.cancel_event.set()
                    break
                last = time.monotonic()
            except Exception:
                if time.monotonic() - last >= TTL - 45:
                    ex.cancel_event.set()
                    break
    waiting = False
    try:
        while not request(base, key, owner, "acquire"):
            if not waiting:
                ex.log("其他同学正在生成同一讲，等待共享讲义，取消等待不会影响对方")
                waiting = True
            if ex.cancel_event.wait(15):
                yield False
                return
    except urllib.error.HTTPError as err:
        if err.code != 404:
            raise
        ex.log("旧版网关未提供讲次协调，沿用本地生成")
        yield False
        return
    thread = threading.Thread(target=renew, daemon=True)
    thread.start()
    try:
        yield reuse(config.load(), work, cid, vid)
    finally:
        stop.set()
        thread.join(14)
        try:
            request(base, key, owner, "release")
        except Exception:
            ex.log("讲次占用将自动到期")
