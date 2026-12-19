"""Upload MP3 using a short-lived provider policy and fetch aligned sentences."""
import json
import os
import time
import uuid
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


def recognize(audio, invoke):
    # Only retry temporary storage uploads. A paid transcription job is submitted once.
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
            done = invoke("status", task["task"])
            if not done.get("pending"):
                task = done
                break
        else:
            raise TimeoutError("Filetrans timeout")
    url = task.pop("url")
    data = http.get(url, timeout=90, allow_redirects=False).json()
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
