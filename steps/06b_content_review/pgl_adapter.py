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
def resolve_endpoint(api: str = "shared", model: str | None = None,
                     api_key: str | None = None) -> dict:
    """解析端点：``shared`` 读 ``steps/03_ocr/api_config.json``（含环境变量覆盖）。

    密钥来源优先级：``api_key`` 参数 → 共享配置 → ``TIER2_API_KEY`` 环境变量。
    环境变量这条路是给 ``run.sh`` 用的：它不把密钥放命令行（``ps`` 可见），
    ``--api-key`` 只留给直接调 CLI 的场景。

    返回 ``{"base_url","model","api_key"}``。**不打印密钥**；配不上时抛
    :class:`Unavailable`，调用方据此报「审阅不可用」而不是崩溃。
    """
    from pathlib import Path
    base, key = api, api_key
    mdl = model
    if api in ("", None, "shared"):
        ocr = Path(__file__).resolve().parents[1] / "03_ocr"
        import sys
        if str(ocr) not in sys.path:
            sys.path.insert(0, str(ocr))
        try:
            from api_base import load_api_config
            cfg = load_api_config(require_key=False)
        except Exception as exc:                        # noqa: BLE001
            raise Unavailable("读不到共享 API 配置：%s: %s"
                              % (type(exc).__name__, str(exc)[:200])) from exc
        base = str(cfg.get("base_url") or "")
        key = key or str(cfg.get("api_key") or "")
        mdl = mdl or str(cfg.get("model") or "")
    if not key:
        # run.sh 不把密钥写进 argv；显式端点这里补一次环境变量
        key = os.environ.get("TIER2_API_KEY") or ""
    if not base:
        raise Unavailable("没有可用的审阅端点（--api shared 无配置且未显式指定）")
    if not mdl:
        raise Unavailable("没有可用的审阅模型（--model 未指定，共享配置里也没有）")
    return {"base_url": str(base).rstrip("/"), "model": str(mdl),
            "api_key": key or None, "has_key": bool(key)}


def openai_complete(base_url: str, model: str, *, api_key: str | None = None,
                    timeout: float = 90.0, max_tokens: int = 2400,
                    temperature: float = DEFAULT_TEMPERATURE,
                    stage: str = "6/7 内容校验",
                    retries: int = 3, retry_wait: float = 2.0,
                    recorder=None, json_mode: str = "auto"):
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
                http_status: int | None, error: str) -> None:
        nonlocal recorder
        if recorder is None:
            recorder = _default_recorder()
        if recorder is None:
            return
        try:
            recorder(base_url=base_url, model=model, usage=usage, stage=stage,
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
        if api_key:
            # 云端推理模型：关思考，否则 completion 预算会被思维链吃光
            payload["thinking"] = {"type": "disabled"}
            payload["chat_template_kwargs"] = {"enable_thinking": False}
        # JSON 模式：只在本条提示确实要求 JSON 时开，端点不认就记下来不再重试
        want_json = (json_state["mode"] != "off"
                     and any("json" in str(m.get("content") or "").lower()
                             for m in payload["messages"]))
        if want_json and json_state["mode"] != "unsupported":
            payload["response_format"] = {"type": "json_object"}
        body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
        last_error = ""
        for attempt in range(1, max(1, retries) + 1):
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
                with _open(req, timeout=timeout) as resp:
                    raw = resp.read(4 << 20).decode("utf-8", "replace")
                latency = int((time.monotonic() - t0) * 1000)
            except urllib.error.HTTPError as exc:
                latency = int((time.monotonic() - t0) * 1000)
                text = ""
                try:
                    text = exc.read(2000).decode("utf-8", "replace")
                except Exception:                        # noqa: BLE001
                    pass
                _record({}, latency_ms=latency, status="error",
                        http_status=exc.code, error="HTTP %s" % exc.code)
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
                raise Unavailable("审阅端点连不上：%s" % last_error) from exc
            try:
                doc = json.loads(raw)
            except ValueError as exc:
                raise ModelFormatError("端点返回的不是 JSON：%s" % raw[:200]) from exc
            choices = doc.get("choices") if isinstance(doc, dict) else None
            if not isinstance(choices, list) or not choices:
                raise ModelFormatError("响应缺少 choices：%s" % raw[:200])
            message = choices[0].get("message") or {}
            text = message.get("content")
            # 适配器如实报告结束原因：``length`` 就是被预算截断，内核据此纠正重试
            _tls.last_finish_reason = str(
                choices[0].get("finish_reason") or "")
            if not isinstance(text, str) or not text.strip():
                raise ModelFormatError("响应正文为空（finish_reason=%r）"
                                       % (choices[0].get("finish_reason"),))
            usage = doc.get("usage") if isinstance(doc.get("usage"), dict) else {}
            _record(usage, latency_ms=latency, status="ok",
                    http_status=200, error="")
            return text
        raise Unavailable("审阅端点重试 %d 次仍失败：%s" % (retries, last_error))

    # 内核做「有界纠正重试」时用这两个钩子：只在单次调用期间放宽预算，之后还原。
    # 用 thread-local 保存每线程的 max_tokens / last_finish_reason，避免并发块互相覆盖。
    _budget_cap = max(_base_max_tokens * 3, 4096)
    _host = (urllib.parse.urlparse(url).hostname or "").lower()
    _is_remote = _host not in ("", "127.0.0.1", "localhost", "::1")

    class _OpenAIComplete:
        budget_cap = _budget_cap
        is_remote_http = _is_remote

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

        def widen_budget(self, factor: float = 1.8) -> int:
            cur = self.max_tokens
            nxt = min(self.budget_cap, max(cur + 400, int(cur * factor)))
            self.max_tokens = nxt
            return nxt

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


