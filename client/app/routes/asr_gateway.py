"""托管网关云端 ASR 代理：鉴权、每日分片配额、强制锁定 ASR 模型并转发至上游。"""
from __future__ import annotations

import json
import os
import sqlite3
import time
import urllib.error
import urllib.request

from app import config
from gateway_access import NoRedirect

_MAX_AUDIO_BODY_BYTES = 6 * 1024 * 1024


def _asr_cfg() -> tuple[str, str, str, int]:
    base = os.environ.get("L2T_ASR_BASE_URL", "").strip().rstrip("/")
    model = os.environ.get("L2T_ASR_MODEL", "qwen3-asr-flash").strip() or "qwen3-asr-flash"
    key = os.environ.get("L2T_ASR_KEY", "").strip()
    try:
        limit = int(os.environ.get("L2T_ASR_DAILY_CHUNKS", "6000").strip())
    except ValueError:
        limit = 6000
    return base, model, key, limit


def _opener():
    return urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())


def _reserve_chunk(limit: int) -> bool:
    if limit <= 0:
        return False
    day = int(time.time() // 86400)
    directory = config.db_dir()
    directory.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(directory / "asr_budget.sqlite3", timeout=15)
    try:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS usage (day INTEGER PRIMARY KEY, count INTEGER)")
            changed = db.execute(
                "INSERT INTO usage VALUES (?, 1) ON CONFLICT(day) DO UPDATE "
                "SET count=count+1 WHERE count < ?",
                (day, limit),
            )
            return changed.rowcount == 1
    finally:
        db.close()


def transcribe_chunk(handler) -> None:
    handler.close_connection = True
    endpoint, model, key, limit = _asr_cfg()
    if not endpoint.startswith("https://") or not key or limit <= 0:
        return handler._json({"error": "团队云端 ASR 服务尚未启用"}, 503)

    cl_raw = (handler.headers.get("Content-Length") or "").strip()
    if not cl_raw.isascii() or not cl_raw.isdigit():
        return handler._json({"error": "缺少 Content-Length"}, 411)
    size = int(cl_raw)
    if size <= 0 or size > _MAX_AUDIO_BODY_BYTES:
        return handler._json({"error": "音频分片体积超出限制（最大 6 MB）"}, 413)

    try:
        body = handler._body()
        messages = body.get("messages")
        if not isinstance(messages, list) or not 1 <= len(messages) <= 2:
            raise ValueError
        has_audio = False
        cleaned_msgs = []
        for msg in messages:
            role = msg.get("role")
            if role not in ("system", "user"):
                raise ValueError
            content = msg.get("content")
            if role == "system":
                if isinstance(content, str):
                    cleaned_msgs.append({"role": "system", "content": [{"type": "text", "text": content[:2000]}]})
                elif isinstance(content, list) and len(content) == 1 and content[0].get("type") == "text":
                    cleaned_msgs.append({"role": "system", "content": [{"type": "text", "text": str(content[0].get("text") or "")[:2000]}]})
                else:
                    raise ValueError
            else:
                if not isinstance(content, list) or len(content) != 1:
                    raise ValueError
                part = content[0]
                if part.get("type") != "input_audio":
                    raise ValueError
                ia = part.get("input_audio") or {}
                data_url = str(ia.get("data") or "")
                fmt = str(ia.get("format") or "wav").lower()
                if fmt not in ("wav", "mp3", "ogg", "flac", "pcm"):
                    raise ValueError
                if not data_url.startswith("data:audio/") or ";base64," not in data_url[:48]:
                    raise ValueError
                has_audio = True
                cleaned_msgs.append({
                    "role": "user",
                    "content": [{"type": "input_audio", "input_audio": {"data": data_url, "format": fmt}}],
                })
        if not has_audio:
            raise ValueError
    except (KeyError, ValueError, TypeError, AttributeError):
        return handler._json({"error": "ASR 请求格式无效（仅支持单段音频分片）"}, 400)

    if not _reserve_chunk(limit):
        return handler._json({"error": "今日团队云端 ASR 配额已用尽"}, 429)

    # 强制使用服务端配置的 ASR 模型，防止客户端滥用 Key 调用对话模型
    payload: dict = {
        "model": model,
        "messages": cleaned_msgs,
        "extra_body": {"asr_options": {"enable_itn": False}},
    }
    raw_out = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(
        f"{endpoint}/chat/completions",
        data=raw_out,
        method="POST",
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
            "Content-Length": str(len(raw_out)),
        },
    )
    try:
        with _opener().open(req, timeout=60) as resp:
            data = json.loads(resp.read().decode("utf-8"))
            return handler._json(data, resp.status)
    except urllib.error.HTTPError as exc:
        detail = exc.read().decode("utf-8", errors="replace")[:300]
        return handler._json({"error": f"上游 ASR 返回 HTTP {exc.code}: {detail}"}, 502 if exc.code >= 500 else exc.code)
    except Exception as exc:
        return handler._json({"error": f"上游 ASR 调用失败：{exc}"}, 502)
