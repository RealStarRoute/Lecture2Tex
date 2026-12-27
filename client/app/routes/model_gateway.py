"""托管入口仅转发本机讲义流水线的非流式文本与板书请求。"""
import base64
from decimal import Decimal
import json
import math
import urllib.error
import urllib.parse
import os
import sqlite3
import time
import urllib.request

from app import config
from app import gateway_security
from gateway_access import NoRedirect


def upstream_open(request, timeout):
    return urllib.request.build_opener(NoRedirect()).open(request, timeout=timeout)


def reserve_request(limit, *, images=False):
    """多个网关线程共享每日总量，重启后保留计数。"""
    day = int(time.time() // 86400)
    directory = config.db_dir()
    directory.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(directory / ("image_budget.sqlite3" if images else "model_budget.sqlite3"))
    try:
        with db:
            db.execute("CREATE TABLE IF NOT EXISTS usage (day INTEGER PRIMARY KEY, count INTEGER)")
            changed = db.execute(
                "INSERT INTO usage VALUES (?, 1) ON CONFLICT(day) DO UPDATE "
                "SET count=count+1 WHERE count < ?", (day, limit))
            return changed.rowcount == 1
    finally:
        db.close()


def _reserve_model(limit, cap, budget, model=""):
    """Reserve request and estimated maximum cost atomically. Unit: one millionth CNY."""
    from app import usage as billing
    day = int(time.time() // 86400)
    # 保留旧路由的预留下限。按实际选中模型的最大输入、无缓存与输出预算覆盖更高单价。
    estimate = billing.gateway_estimate(model, dict(prompt_tokens=1 << 20, completion_tokens=budget))
    hold = max(4 * (1 << 20) + 24 * budget, round((estimate or 0) * 1_000_000))
    directory = config.db_dir()
    directory.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(directory / "model_budget.sqlite3", timeout=15)
    try:
        with db:
            db.execute("BEGIN IMMEDIATE")
            db.execute("CREATE TABLE IF NOT EXISTS usage (day INTEGER PRIMARY KEY, count INTEGER)")
            db.execute("CREATE TABLE IF NOT EXISTS model_spend (day INTEGER PRIMARY KEY, "
                       "spent INTEGER, held INTEGER, settled INTEGER)")
            db.execute("INSERT OR IGNORE INTO usage VALUES (?,0)", (day,))
            db.execute("INSERT OR IGNORE INTO model_spend VALUES (?,0,0,0)", (day,))
            if db.execute("SELECT count FROM usage WHERE day=?", (day,)).fetchone()[0] >= limit:
                return None, "今日团队模型调用次数已用完"
            changed = db.execute("UPDATE model_spend SET held=held+? WHERE day=? AND spent+held+?<=?",
                                 (hold, day, hold, cap))
            if not changed.rowcount:
                return None, "今日团队模型预算不足（含进行中的请求预留金额）"
            db.execute("UPDATE usage SET count=count+1 WHERE day=?", (day,))
            return (day, hold), None
    finally:
        db.close()


def _settle_model(ticket, cost):
    day, hold = ticket
    # Missing usage, transport failure or interrupted process retains the reservation.
    # 用十进制金额向上取整。浮点数 0.001975 * 1e6 略大于 1975，直接 ceil 会多扣一单位。
    amount = (math.ceil(Decimal(str(cost)) * 1_000_000)
              if cost is not None and math.isfinite(cost) and cost >= 0 else hold)
    db = sqlite3.connect(config.db_dir() / "model_budget.sqlite3", timeout=15)
    try:
        with db:
            db.execute("UPDATE model_spend SET held=held-?,spent=spent+?,settled=settled+1 WHERE day=?",
                       (hold, amount, day))
    finally:
        db.close()


# 已分发的旧版没有 purpose，只匹配其内置评审系统提示的开头。
_LEGACY_REVIEW = (
    "你评审课堂讲义。", "你负责把一段数学讲义拆成", "你是审稿流程里的质疑者。",
    "你是一位严谨的数学讲义审稿人", "你是一位严谨的理工科课程讲义作者辩护人",
    "你是课堂讲义辩护人。", "你是独立数学仲裁员。", "你是独立验收员。",
    "你是 TeX 讲义的局部纠错器。", "你是数学讲义校订者。",
)


def select_model(body, vision):
    if vision:
        default = os.environ.get("L2T_VISION_MODEL", "").strip()
        # 旧客户端不标记轮次。只接受服务端显式启用的首轮模型，忽略客户端提供的模型名。
        if (default and body.get("purpose") == "board_ocr_pass1"
                and os.environ.get("L2T_OCR_PASS1_MODEL", "").strip() == "qwen/qwen3.7-flash"):
            return "qwen/qwen3.7-flash"
        return default
    first = body["messages"][0]
    legacy = ("purpose" not in body and first["role"] == "system"
              and isinstance(first["content"], str)
              and first["content"].startswith(_LEGACY_REVIEW))
    if body.get("purpose") == "content_review" or legacy:
        return os.environ.get("L2T_JUDGE_MODEL", "qwen/qwen3.5-plus").strip()
    return os.environ.get("L2T_TEXT_MODEL", "").strip()


def _metered_usage(model, usage):
    """只回传白名单中的计量数字。即使正文格式错误，已发生的用量仍应可核对。"""
    from app import usage as billing
    counts = {}
    for field, alias in (("prompt_tokens", "input_tokens"), ("completion_tokens", "output_tokens")):
        value = usage.get(field)
        counts[field] = int((usage.get(alias) if value is None else value) or 0)
    counts["total_tokens"] = int(usage.get("total_tokens") or sum(counts.values()))
    if any(v < 0 for v in counts.values()):
        raise ValueError
    counts["prompt_cache_hit_tokens"] = billing.tokens_of(usage)[2]
    actual = billing._opt_float(usage.get("cost_cny"))
    if actual is not None and math.isfinite(actual) and actual >= 0:
        counts["cost_cny"] = actual
    else:
        estimate = billing.gateway_estimate(model, counts)
        if estimate is not None:
            counts["estimated_cost_cny"] = estimate
    return counts


def complete(handler):
    handler.close_connection = True
    endpoint = os.environ.get("L2T_MODEL_BASE_URL", "").strip().rstrip("/")
    key = os.environ.get("L2T_MODEL_KEY", "").strip()
    limit = int(os.environ.get("L2T_MODEL_DAILY_REQUESTS", "0"))
    if not endpoint.startswith("https://") or not key or limit <= 0:
        return handler._json({"error": "团队模型尚未启用"}, 503)
    length = handler.headers.get("Content-Length", "")
    size = int(length) if length.isascii() and length.isdigit() and len(length) <= 10 else 0
    if size <= 0 or size > 12 * 1024 * 1024:
        return handler._json({"error": "模型请求大小无效"}, 413)
    try:
        body = handler._body()
        messages = body["messages"]
        if not isinstance(messages, list) or not 1 <= len(messages) <= 64:
            raise ValueError
        vision = False
        for message in messages:
            if message["role"] not in ("user", "assistant", "system"):
                raise ValueError
            content = message["content"]
            if isinstance(content, str):
                continue
            if not isinstance(content, list):
                raise ValueError
            for part in content:
                if part["type"] == "text":
                    continue
                if part["type"] != "image_url" or not part["image_url"]["url"].startswith("data:image/"):
                    raise ValueError
                vision = True
        budget = min(16384, max(1, int(body.get("max_tokens", 8192))))
    except (KeyError, ValueError, TypeError, AttributeError, OverflowError):
        return handler._json({"error": "模型请求格式无效"}, 400)
    model = select_model(body, vision)
    if not model:
        return handler._json({"error": "对应模型尚未配置"}, 503)
    payload = {}
    try:
        for field, maximum in (("temperature", 2), ("top_p", 1)):
            if field in body:
                value = float(body[field])
                if not math.isfinite(value) or not 0 <= value <= maximum:
                    raise ValueError
                payload[field] = value
        if body.get("response_format", {}).get("type") == "json_object":
            payload["response_format"] = {"type": "json_object"}
    except (ValueError, TypeError, AttributeError):
        return handler._json({"error": "模型参数无效"}, 400)
    sid = getattr(handler, "gateway_subject", "")
    if not gateway_security.consume(sid, "model-fair-daily", limit=max(1, limit*3//4), period=86400):
        return handler._json({"error": "本设备今日生成量较多，已为其他同学保留额度"}, 429)
    if not gateway_security.consume(sid, "model-tokens", budget, 24000000, 86400):
        return handler._json({"error": "本设备今日生成量较多，请稍后重试"}, 429)
    ticket = None
    raw_cap = os.environ.get("L2T_MODEL_DAILY_CNY")
    if raw_cap is not None:
        if not raw_cap.isascii() or not raw_cap.isdigit() or not 0 < int(raw_cap) <= 1000000:
            return handler._json({"error": "模型预算配置无效"}, 503)
        ticket, reason = _reserve_model(limit, int(raw_cap) * 1_000_000, budget, model)
        if not ticket:
            return handler._json({"error": reason}, 429)
    elif not reserve_request(limit):
        return handler._json({"error": "今日团队模型调用次数已用完"}, 429)
    payload.update(model=model, messages=messages, max_tokens=budget, stream=False,
                   thinking={"type": "disabled"}, chat_template_kwargs={"enable_thinking": False})
    request = urllib.request.Request(endpoint + "/chat/completions", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    request.add_unredirected_header("Authorization", "Bearer " + key)
    cost = None
    counts = {}
    try:
        try:
            response = upstream_open(request, timeout=150)
        except urllib.error.HTTPError as upstream_error:
            response = upstream_error
        with response as stream:
            raw = stream.read(16*1024*1024+1)
            if len(raw) > 16*1024*1024:
                raise ValueError
            result = json.loads(raw)
        if not isinstance(result, dict) or (result.get("usage") is not None and not isinstance(result["usage"], dict)):
            raise ValueError
        counts = _metered_usage(model, result.get("usage") or {})
        cost = counts.get("cost_cny", counts.get("estimated_cost_cny"))
        if isinstance(response, urllib.error.HTTPError):
            raise ValueError
        choice = result["choices"][0]
        content = choice["message"]["content"]
        if not isinstance(content, str) or key in content or endpoint in content:
            raise ValueError
    except (OSError, ValueError, TypeError, IndexError, KeyError, OverflowError):
        failure = {"error": "团队模型暂时无法响应"}
        if cost is not None or counts.get("total_tokens"):
            failure.update(model=model, usage=counts)
        return handler._json(failure, 502)
    finally:
        if ticket:
            _settle_model(ticket, cost)
    handler._json({"model": model, "choices": [{"message": {"role": "assistant", "content": content},
                                "finish_reason": "length" if choice.get("finish_reason") == "length" else "stop"}],
                   "usage": counts})

def redraw(handler):
    """把七牛异步图生图任务转为本地绘图步骤所需的单张图片响应。"""
    handler.close_connection = True
    endpoint = os.environ.get("L2T_MODEL_BASE_URL", "").strip().rstrip("/")
    key = os.environ.get("L2T_MODEL_KEY", "").strip()
    limit = int(os.environ.get("L2T_IMAGE_DAILY_REQUESTS", "0"))
    if not endpoint.startswith("https://") or not key or limit <= 0:
        return handler._json({"error": "重绘服务尚未启用"}, 503)
    length = handler.headers.get("Content-Length", "")
    if not length.isdecimal() or len(length) > 10 or not 0 < int(length) <= 8 * 1024 * 1024:
        return handler._json({"error": "图片请求大小无效"}, 413)
    try:
        body = handler._body()
        prompt = body["prompt"]
        image = body["image"]
        if not isinstance(prompt, str) or not 1 <= len(prompt) <= 2500:
            raise ValueError
        if not image.startswith("data:image/png;base64,"):
            raise ValueError
        encoded = image.split(",", 1)[1]
        if not base64.b64decode(encoded, validate=True).startswith(b"\x89PNG\r\n\x1a\n"):
            raise ValueError
    except (ValueError, TypeError, AttributeError, KeyError):
        return handler._json({"error": "需要有效的 PNG 参考图及重绘说明"}, 400)
    sid = getattr(handler, "gateway_subject", "")
    if not gateway_security.consume(sid, "image-fair-daily", limit=max(1, limit*3//4), period=86400):
        return handler._json({"error": "本设备今日重绘量较多，已为其他同学保留额度"}, 429)
    if not reserve_request(limit, images=True):
        return handler._json({"error": "今日重绘次数已用完"}, 429)

    def upstream(path, data=None):
        request = urllib.request.Request(endpoint + path, data=data, headers={"Content-Type": "application/json"})
        request.add_unredirected_header("Authorization", "Bearer " + key)
        with upstream_open(request, timeout=20) as response:
            return json.load(response)

    try:
        payload = {"model": "kling-v2-1", "image": encoded, "prompt": prompt, "n": 1, "aspect_ratio": "1:1"}
        task = upstream("/images/generations", json.dumps(payload).encode())["task_id"]
        deadline = time.monotonic() + 560
        while time.monotonic() < deadline:
            time.sleep(3)
            result = upstream("/images/tasks/" + urllib.parse.quote(task, safe=""))
            if result["status"] == "failed":
                break
            if result["status"] != "succeed":
                continue
            url = result["data"][0]["url"]
            target = urllib.parse.urlsplit(url)
            if target.scheme != "https" or target.hostname not in ("aitoken-result-cn.qnaigc.com", "aitoken-image.qnaigc.com"):
                break
            if target.port not in (None, 443) or target.username or target.password:
                break
            with upstream_open(urllib.request.Request(url), timeout=20) as response:
                raw = response.read(16 * 1024 * 1024 + 1)
            if len(raw) > 16 * 1024 * 1024 or not raw.startswith((b"\x89PNG", b"\xff\xd8")):
                break
            from app import usage as billing
            return handler._json({"data": [{"b64_json": base64.b64encode(raw).decode("ascii")}],
                                  "usage": {"estimated_cost_cny": billing.gateway_estimate(payload["model"], {})}})
    except (OSError, ValueError, KeyError, IndexError, TypeError):
        return handler._json({"error": "重绘服务暂时无法响应"}, 502)
    return handler._json({"error": "重绘未完成"}, 502)
