"""Upload MP3 using a short-lived provider policy and fetch aligned sentences."""
import json
import os
import time
import uuid
import urllib.error
from http.client import IncompleteRead
from urllib.parse import urlsplit

import requests

http = requests.Session()
http.trust_env = False


def upload(p, audio):
    name = uuid.uuid4().hex + ".mp3"
    key = p["upload_dir"] + "/" + name
    fields = {"OSSAccessKeyId": p["oss_access_key_id"], "Signature": p["signature"],
              "policy": p["policy"], "x-oss-object-acl": p["x_oss_object_acl"],
              "x-oss-forbid-overwrite": p["x_oss_forbid_overwrite"], "key": key,
              "success_action_status": "200"}
    if urlsplit(p["upload_host"]).scheme != "https":
        raise RuntimeError("expected HTTPS upload")
    r = http.post(p["upload_host"], data=fields, files={"file": (name, audio)},
                      timeout=(420, 90), allow_redirects=False)
    if r.status_code != 200:
        raise RuntimeError(("upload", r.status_code))
    return key


def _read_with_retry(read):
    """Retry only idempotent reads, never a paid submission or a rejected credential."""
    temporary = {408, 429, 500, 502, 503, 504}
    for attempt in range(3):
        try:
            return read()
        except urllib.error.HTTPError as error:
            if error.code not in temporary or attempt == 2:
                raise
        except requests.HTTPError as error:
            if getattr(error.response, "status_code", None) not in temporary or attempt == 2:
                raise
        except (requests.Timeout, requests.ConnectionError, requests.exceptions.ChunkedEncodingError,
                urllib.error.URLError, TimeoutError, ConnectionError, IncompleteRead):
            if attempt == 2:
                raise
        print("转写结果查询暂时中断，正在重试原任务", flush=True)
        time.sleep(2 ** attempt)


def _record_completed(task):
    """按任务计费。结果下载失败或重试时也保留已经完成的转写。"""
    if not os.getenv("L2T_GATEWAY_URL"):
        return
    try:
        import sys
        from pathlib import Path
        api_dir = str(Path(__file__).resolve().parents[1] / "03_ocr")
        if api_dir not in sys.path:
            sys.path.insert(0, api_dir)
        from api_base import record_api_usage
        model = task.get("model") or "qwen3-asr-flash-filetrans"
        usage = dict(task.get("usage") or {})
        seconds = usage.get("seconds")
        # 百炼华北 2 北京公开价，按返回的计费秒数，不扣抵免费额度。
        if (model == "qwen3-asr-flash-filetrans" and type(seconds) in (int, float)
                and 0 < seconds < float("inf") and "estimated_cost_cny" not in usage):
            usage["estimated_cost_cny"] = round(seconds * 0.00022, 6)
        record_api_usage(os.environ["L2T_GATEWAY_URL"].rstrip("/") + "/api/asr/v1/filetrans",
                         model, usage, "2/7 云端语音转写")
    except Exception as exc:
        print(f"本次转写用量未记录（{type(exc).__name__}）", flush=True)


def recognize(audio, invoke):
    # A paid transcription job is submitted once.
    for attempt in range(3):
        policy = invoke("policy", "")
        try:
            key = upload(policy, audio)
            break
        except (requests.ConnectionError, requests.Timeout):
            if attempt == 2:
                raise
            print("音轨上传中断，正在重新上传", flush=True)
            time.sleep(2 ** attempt)
    task = invoke("submit", key)
    if "task" in task:
        for _ in range(360):
            time.sleep(5)
            done = _read_with_retry(lambda: invoke("status", task["task"]))
            if not done.get("pending"):
                task = done
                break
        else:
            raise TimeoutError("Filetrans timeout")
    task = dict(task)
    if invoke is gateway:
        _record_completed(task)
    url = task.pop("url")
    if urlsplit(url).scheme != "https":
        raise RuntimeError("expected HTTPS transcript")

    def download():
        response = http.get(url, timeout=(10, 30), allow_redirects=False)
        response.raise_for_status()
        return response.json()

    data = _read_with_retry(download)
    task["sentences"] = data["transcripts"][0]["sentences"]
    return task


def gateway(mode, key):
    import gateway_access
    import urllib.request
    base = os.environ["L2T_GATEWAY_URL"].rstrip("/")
    url = base + "/api/asr/v1/filetrans"
    req = urllib.request.Request(url, data=json.dumps(dict(mode=mode, key=key)).encode(),
                                 headers={"Content-Type": "application/json"})
    with gateway_access.open_request(req, timeout=90) as response:
        return json.load(response)
