"""proofgrader_lite OpenAI 兼容 HTTP 适配器（独立拆分，零循环依赖）。"""
from __future__ import annotations

import json
import os
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from gateway_access import gateway_for, open_request as gateway_open

from pgl_errors import CallFailure, ModelFormatError, OutputTruncated, Unavailable

DEFAULT_TEMPERATURE = 0.6

# ═══════════════════════════════════════════════════════════════════════
# OpenAI 兼容适配器（可选；核心不依赖它）
# ═══════════════════════════════════════════════════════════════════════
_CLIENT_CONFIG = Path(__file__).resolve().parents[2] / "client/config.json"


def _client_endpoint():
    """Read a complete developer profile only. Never attach its key to another URL."""
    try:
        doc = json.loads(_CLIENT_CONFIG.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return None
    llm = doc.get("llm") if isinstance(doc, dict) else None
    if not isinstance(llm, dict):
        return None
    url, key, model = (str(llm.get(k) or "").strip() for k in ("base_url", "api_key", "model"))
    if not url or not key or key == "no-key" or gateway_for(url.rstrip("/") + "/chat/completions"):
        return None
    return url, key, model


def resolve_endpoint(api: str = "shared", model: str | None = None,
                     api_key: str | None = None) -> dict:
    """学生版走会话网关；独立运行时按端点匹配凭据，不跨服务拼接。"""
    base, key, mdl = api, api_key, model
    tier_url = os.environ.get("TIER2_API", "").strip().rstrip("/")
    tier_key = os.environ.get("TIER2_API_KEY", "").strip()
    if api in ("", None, "shared"):
        gateway = os.environ.get("L2T_GATEWAY_URL", "").strip().rstrip("/")
        if gateway:
            base = gateway + "/api/model/v1"
        elif tier_url and tier_url != "shared":
            base = tier_url
            mdl = mdl or os.environ.get("TIER2_MODEL")
        else:
            ocr = Path(__file__).resolve().parents[1] / "03_ocr"
            if str(ocr) not in sys.path:
                sys.path.insert(0, str(ocr))
            try:
                from api_base import load_api_config
                cfg = load_api_config(require_key=False)
            except Exception as exc:
                raise Unavailable("读不到共享 API 配置：" + type(exc).__name__) from exc
            base = str(cfg.get("base_url") or "")
            # A URL override alone must not forward an unrelated key from api_config.json.
            inherited = (os.environ.get("DEEPSEEK_API_KEY") if os.environ.get("DEEPSEEK_BASE_URL")
                         else cfg.get("api_key"))
            key = key or tier_key or str(inherited or "")
            default_model = cfg.get("model")
            if not key and not os.environ.get("DEEPSEEK_BASE_URL"):
                profile = _client_endpoint()
                if profile:
                    base, key, default_model = profile
            mdl = mdl or str(default_model or "")
    if not key and (not tier_url or tier_url == str(base).rstrip("/")):
        key = tier_key
    if not key and base and base.rstrip("/") == os.environ.get("DEEPSEEK_BASE_URL", "").rstrip("/"):
        key = os.environ.get("DEEPSEEK_API_KEY")
    if not base:
        raise Unavailable("没有可用的审阅端点（--api shared 无配置且未显式指定）")
    if gateway_for(str(base).rstrip("/") + "/chat/completions"):
        # The managed gateway uses gateway_open's session, never a developer bearer key.
        key = None
        mdl = "qwen/qwen3.5-plus"
    if not mdl:
        raise Unavailable("没有可用的审阅模型（--model 未指定，共享配置里也没有）")
    return {"base_url": str(base).rstrip("/"), "model": str(mdl),
            "api_key": key or None, "has_key": bool(key)}


def openai_complete(base_url: str, model: str, *, api_key: str | None = None,
                    timeout: float = 120.0, max_tokens: int = 8192,
                    temperature: float = DEFAULT_TEMPERATURE,
                    stage: str = "6/7 内容校验",
                    retries: int = 3, retry_wait: float = 2.0,
                    recorder=None, json_mode: str = "auto",
                    enable_thinking: bool = True,
                    budget_cap: int = 16384, purpose: str = "content_review"):
    """做一个 ``complete`` 回调：OpenAI 兼容 ``/chat/completions``。

    * 只用标准库 ``urllib``，不引第三方依赖；
    * 限定 ``timeout`` 与 ``max_tokens``，响应体也限长；
    * 503（本地模型加载中）与连接被拒**有限次**重试，其余错误直接报；
    * 任何时候都不打印/不抛出密钥；
    * 用量记账复用 ``steps/03_ocr/api_base.record_api_usage``（有就记，没有就算）。

    ``json_mode``：``auto``（提示里出现 json 就带 ``response_format=json_object``，
    端点回 400 说它不支持就自动退回）／``off``／``unsupported``（不发）。

    返回的回调带三个给「有界纠正重试」用的属性：``last_finish_reason``（最近一次
    调用的结束原因）、``max_tokens`` / ``widen_budget()``（单次调用期间临时放宽
    预算，用完由调用方还原）。
    """
    url = str(base_url).rstrip("/") + "/chat/completions"
    headers = {"Content-Type": "application/json"}
    if api_key:
        headers["Authorization"] = "Bearer " + api_key

    def _record(usage: dict, *, latency_ms: int, status: str,
                http_status: int | None, error: str, resolved_model=None) -> None:
        nonlocal recorder
        if recorder is None:
            recorder = _default_recorder()
        if recorder is None:
            return
        try:
            recorder(base_url=base_url, model=resolved_model or model, usage=usage, stage=stage,
                     latency_ms=latency_ms, status=status,
                     http_status=http_status, error=error,
                     has_api_key=bool(api_key))
        except Exception:                                # noqa: BLE001
            pass

    #: 端点是否认 ``response_format``：``auto`` 先试，回 400 就降为 ``unsupported``
    #: 并整轮不再发。用可变容器而不是 nonlocal，是为了让 ``complete`` 能写回。
    json_state = {"mode": json_mode}
    _tls = threading.local()
    _base_max_tokens = int(max_tokens)
    _stats_lock = threading.Lock()
    daily_limit = threading.Event()
    # 经费预留冲突时逐步降低同一审校任务的并发，保留每个分块的完整预算。
    capacity = threading.Condition()
    concurrency = None
    in_flight = 0

    def send(opener, req):
        nonlocal in_flight, concurrency
        with capacity:
            capacity.wait_for(lambda: concurrency is None or in_flight < concurrency)
            if daily_limit.is_set():
                raise Unavailable(exhausted)
            in_flight += 1
        try:
            with opener(req, timeout=timeout) as resp:
                return resp.read(4 << 20).decode("utf-8", "replace")
        except urllib.error.HTTPError as exc:
            if exc.code == 429 and gateway_for(url):
                detail = exc.read(1 << 20).decode("utf-8", "replace")
                try:
                    reason = json.loads(detail).get("error")
                except (ValueError, AttributeError):
                    reason = detail
                if isinstance(reason, str):
                    if reason.startswith(("本设备今日生成量较多", "今日团队模型调用次数已用完")):
                        daily_limit.set()
                    elif reason.startswith("今日团队模型预算不足"):
                        with capacity:
                            if concurrency is None or in_flight <= concurrency:
                                concurrency = max(1, in_flight // 2)
                exc.gateway_detail = detail
            raise
        finally:
            with capacity:
                in_flight -= 1
                capacity.notify_all()
    exhausted = "今日模型额度已达上限，已停止审校请求，请待额度恢复后重试"
    _stats = {
        "calls": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "reasoning_tokens": 0,
        "truncations": 0,
        "empty_responses": 0,
        "api_errors": 0,
        "elapsed_s": 0.0,
    }

    def _add_stat(**kw):
        with _stats_lock:
            for k, v in kw.items():
                _stats[k] = _stats.get(k, 0) + v

    def complete(messages) -> str:
        if not isinstance(messages, (list, tuple)) or not messages:
            raise CallFailure("messages 必须是非空列表", kind="program")
        payload = {
            "model": model,
            "messages": [dict(m) for m in messages],
            "max_tokens": int(getattr(_tls, "max_tokens", _base_max_tokens)),
            "temperature": float(temperature),
            "stream": False,
        }
        if gateway_for(url):
            payload["purpose"] = purpose
        cur_thinking = bool(getattr(_tls, "thinking", enable_thinking))
        if api_key and not cur_thinking:
            payload["thinking"] = {"type": "disabled"}
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        elif api_key and cur_thinking:
            # 显式保留思考能力；不强制覆盖模型默认推理档位以保持中转兼容
            pass
        # JSON 模式：只在本条提示确实要求 JSON 且非零转义定界块协议时开，端点不认就记下来不再重试
        _is_delim_proto = any(
            marker in str(m.get("content") or "")
            for m in payload["messages"]
            for marker in ("<<<QUOTE", "<<<REPLACE", "<<<TEX")
        )
        want_json = (not _is_delim_proto
                     and json_state["mode"] != "off"
                     and any("json" in str(m.get("content") or "").lower()
                             for m in payload["messages"]))
        if want_json and json_state["mode"] != "unsupported":
            payload["response_format"] = {"type": "json_object"}
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        last_error = ""
        for attempt in range(1, max(1, retries) + 1):
            if daily_limit.is_set():
                raise Unavailable(exhausted)
            req = urllib.request.Request(url, data=body, headers=headers)
            t0 = time.monotonic()
            try:
                host = (urllib.parse.urlparse(url).hostname or "").lower()
                if host in ("127.0.0.1", "localhost", "::1"):
                    _open = urllib.request.build_opener(urllib.request.ProxyHandler({})).open
                else:
                    _open = urllib.request.urlopen
                if gateway_for(url):
                    _open = gateway_open
                raw = send(_open, req)
                latency = int((time.monotonic() - t0) * 1000)
            except urllib.error.HTTPError as exc:
                latency = int((time.monotonic() - t0) * 1000)
                text = ""
                try:
                    text = getattr(exc, "gateway_detail", "") or exc.read(1 << 20).decode("utf-8", "replace")
                except Exception:                        # noqa: BLE001
                    pass
                try:
                    detail = json.loads(text)
                except (ValueError, RecursionError):
                    detail = {}
                if not isinstance(detail, dict):
                    detail = {}
                _record(detail["usage"] if isinstance(detail.get("usage"), dict) else {},
                        latency_ms=latency, status="error", resolved_model=detail.get("model"),
                        http_status=exc.code, error="HTTP %s" % exc.code)
                if exc.code in (401, 403):
                    # Some providers echo the submitted token in their error body.
                    raise Unavailable(f"审阅端点返回 HTTP {exc.code}，请检查认证状态及模型权限") from None
                if daily_limit.is_set():
                    raise Unavailable(exhausted) from exc
                if (exc.code == 400 and "response_format" in payload
                        and "response_format" in text.lower()):
                    # 端点不支持 JSON 模式：去掉再试一次，之后整轮都不再发
                    json_state["mode"] = "unsupported"
                    payload.pop("response_format", None)
                    body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
                    last_error = "端点不支持 response_format"
                    continue
                if exc.code in (429, 500, 502, 503, 504) and attempt < retries:
                    time.sleep(retry_wait * attempt)
                    last_error = "HTTP %s" % exc.code
                    continue
                raise Unavailable("审阅端点返回 HTTP %s：%s"
                                  % (exc.code, text[:200])) from exc
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
                latency = int((time.monotonic() - t0) * 1000)
                _record({}, latency_ms=latency, status="error",
                        http_status=None, error=type(exc).__name__)
                if attempt < retries:
                    time.sleep(retry_wait * attempt)
                    last_error = "%s: %s" % (type(exc).__name__, str(exc)[:160])
                    continue
                raise Unavailable("审阅端点连不上：%s" % type(exc).__name__) from exc
            try:
                doc = json.loads(raw)
            except ValueError as exc:
                _record({}, latency_ms=latency, status="error", http_status=200, error="响应不是 JSON")
                raise ModelFormatError("端点返回的不是 JSON：%s" % raw[:200]) from exc
            doc = doc if isinstance(doc, dict) else {}
            choices = doc.get("choices")
            usage = doc["usage"] if isinstance(doc.get("usage"), dict) else {}
            if (not isinstance(choices, list) or not choices or not isinstance(choices[0], dict)
                    or not isinstance(choices[0].get("message") or {}, dict)):
                _record(usage, latency_ms=latency, status="error", resolved_model=doc.get("model"),
                        http_status=200, error="响应缺少有效 choices")
                raise ModelFormatError("响应缺少 choices：%s" % raw[:200])
            message = choices[0].get("message") or {}
            text = message.get("content")
            finish_reason = str(choices[0].get("finish_reason") or "")
            _tls.last_finish_reason = finish_reason
            # 已产生计量的响应即使随后触发截断扩容或格式纠正，也只记这一次。
            _record(usage, latency_ms=latency, status="ok", resolved_model=doc.get("model"),
                    http_status=200, error="")
            ptok = int(usage.get("prompt_tokens") or 0)
            ctok = int(usage.get("completion_tokens") or 0)
            rtok = int((usage.get("completion_tokens_details") or {}).get("reasoning_tokens") or 0)
            _add_stat(
                calls=1,
                prompt_tokens=ptok,
                completion_tokens=ctok,
                reasoning_tokens=rtok,
                truncations=(1 if finish_reason == "length" else 0),
                elapsed_s=latency / 1000.0,
            )
            if not isinstance(text, str) or not text.strip():
                if finish_reason == "length":
                    # 思维链耗尽预算导致正文为空：抛 OutputTruncated 触发扩容重试，而非普通格式错
                    raise OutputTruncated(
                        "响应正文为空且触发长度截断（finish_reason='length'，max_tokens=%d，reasoning_tokens=%d）"
                        % (payload["max_tokens"], rtok),
                        finish_reason="length",
                    )
                _add_stat(empty_responses=1)
                raise ModelFormatError("响应正文为空（finish_reason=%r）"
                                       % (finish_reason,))
            return text
        _add_stat(api_errors=1)
        raise Unavailable("审阅端点重试 %d 次仍失败：%s" % (retries, last_error))

    # 内核做「有界纠正重试」时用这两个钩子：只在单次调用期间放宽预算，之后还原。
    # 用 thread-local 保存每线程的 max_tokens / last_finish_reason，避免并发块互相覆盖。
    _budget_cap = max(int(budget_cap), _base_max_tokens * 2, 16384)
    _host = (urllib.parse.urlparse(url).hostname or "").lower()
    _is_remote = _host not in ("", "127.0.0.1", "localhost", "::1") or os.environ.get("CONTENT_REVIEW_PARALLEL") == "1"

    class _OpenAIComplete:
        budget_cap = _budget_cap
        is_remote_http = _is_remote
        # 第二路文字端点对相同前缀计缓存价；不改变工具、补丁和主评端点的协议。
        share_review_input = _is_remote and purpose == "text"

        @property
        def quota_exhausted(self):
            return daily_limit.is_set()

        @property
        def max_tokens(self) -> int:
            return int(getattr(_tls, "max_tokens", _base_max_tokens))

        @max_tokens.setter
        def max_tokens(self, val: int) -> None:
            _tls.max_tokens = int(val)

        @property
        def last_finish_reason(self) -> str:
            return str(getattr(_tls, "last_finish_reason", ""))

        @last_finish_reason.setter
        def last_finish_reason(self, val: str) -> None:
            _tls.last_finish_reason = str(val)

        @property
        def thinking(self) -> bool:
            return bool(getattr(_tls, "thinking", enable_thinking))

        @thinking.setter
        def thinking(self, val: bool) -> None:
            _tls.thinking = bool(val)

        def widen_budget(self, factor: float = 2.0) -> int:
            cur = self.max_tokens
            nxt = min(self.budget_cap, max(cur + 2048, int(cur * factor)))
            self.max_tokens = nxt
            return nxt

        def get_stats(self) -> dict:
            with _stats_lock:
                out = dict(_stats)
                out["elapsed_s"] = round(float(out.get("elapsed_s") or 0.0), 2)
                return out

        def __call__(self, messages) -> str:
            return complete(messages)

    return _OpenAIComplete()


def _default_recorder():
    """复用 03_ocr 的用量记账；拿不到就返回 ``None``（不影响评审）。"""
    import sys
    from pathlib import Path
    ocr = Path(__file__).resolve().parents[1] / "03_ocr"
    if str(ocr) not in sys.path:
        sys.path.insert(0, str(ocr))
    try:
        from api_base import record_api_usage
    except Exception:                                    # noqa: BLE001
        return None
    return record_api_usage


