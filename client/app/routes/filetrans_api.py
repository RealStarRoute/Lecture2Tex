"""DashScope Filetrans operations. Server only."""
import os
from urllib.parse import urlsplit
import requests


def call(mode, key=""):
    base = os.environ["L2T_ASR_BASE_URL"].split("/compatible-mode")[0] + "/api/v1"
    headers = {"Authorization": "Bearer " + os.environ["L2T_ASR_KEY"]}
    model = "qwen3-asr-flash-filetrans"

    def api(path, payload=None):
        h = headers.copy()
        if payload:
            h.update({"X-DashScope-Async": "enable", "X-DashScope-OssResourceResolve": "enable"})
        r = requests.request("POST" if payload else "GET", base + path, headers=h,
                             json=payload, timeout=60, allow_redirects=False)
        doc = r.json()
        if not r.ok:
            raise RuntimeError((r.status_code, doc.get("code")))
        return doc

    if mode == "policy":
        return api("/uploads?action=getPolicy&model=" + model)["data"]
    if mode == "submit":
        job = api("/services/audio/asr/transcription", {"model": model,
              "input": {"file_url": "oss://" + key},
              "parameters": {"channel_id": [0], "enable_words": True, "language": "zh"}})
        return {"task": job["output"]["task_id"]}
    if mode == "status":
        result = api("/tasks/" + key)
        out = result["output"]
        if out["task_status"] in ("RUNNING", "PENDING"):
            return {"pending": True}
        if out["task_status"] != "SUCCEEDED":
            raise RuntimeError((out["task_status"], out.get("code"), result.get("code")))
        obj = out.get("result") or out.get("results", [{}])[0]
        url = obj.get("transcription_url")
        if url and url.startswith("http://"):
            url = "https://" + url[7:]
        if not url or urlsplit(url).scheme != "https":
            raise RuntimeError(list(obj))
        return dict(url=url, usage=result.get("usage"), model=model)
    raise ValueError(mode)


def handle(handler):
    import re
    import sqlite3
    import time
    from app import gateway_security, config

    limit = int(os.environ.get("L2T_FILETRANS_DAILY_JOBS", "0"))
    if limit <= 0:
        return handler._json({"error": "Filetrans 未启用"}, 503)
    sid = handler.gateway_subject
    body = handler._body()
    mode, key = body.get("mode"), body.get("key", "")
    if mode not in ("policy", "submit", "status") or not isinstance(key, str) or len(key) > 512:
        return handler._json({"error": "参数无效"}, 400)
    db = sqlite3.connect(config.db_dir() / "asr_budget.sqlite3", timeout=10)
    try:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS ft (sid TEXT, kind TEXT, ref TEXT, expiry REAL, PRIMARY KEY(sid,kind,ref))")
            db.execute("DELETE FROM ft WHERE expiry <= ?", (time.time(),))
        if mode == "policy":
            if not gateway_security.consume(sid, "ft-upload", limit=10, period=86400):
                return handler._json({"error": "今日文件额度已用完"}, 429)
            data = call(mode)
            ref = data["upload_dir"]
            kind = "dir"
        else:
            if mode == "submit":
                directory, _, name = key.rpartition("/")
                if not re.fullmatch(r"[0-9a-f]{32}\.mp3", name):
                    return handler._json({"error": "音频文件名无效"}, 400)
                with db:
                    valid = db.execute("DELETE FROM ft WHERE sid=? AND kind='dir' AND ref=?", (sid,directory)).rowcount
                if not valid:
                    return handler._json({"error": "上传已过期"}, 403)
                if not gateway_security.consume("team", "ft-jobs", limit=limit, period=86400):
                    return handler._json({"error": "今日录音任务已用完"}, 429)
                data = call(mode, key)
                ref, kind = data["task"], "task"
            else:
                if not db.execute("SELECT 1 FROM ft WHERE sid=? AND kind='task' AND ref=?", (sid,key)).fetchone():
                    return handler._json({"error": "任务不存在"}, 404)
                return handler._json(call(mode, key))
        with db:
            db.execute("INSERT OR REPLACE INTO ft VALUES (?,?,?,?)", (sid,kind,ref,time.time()+7200))
        return handler._json(data)
    except Exception:
        return handler._json({"error": "Filetrans 请求失败"}, 502)
    finally:
        db.close()
