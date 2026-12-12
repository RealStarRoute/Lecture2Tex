r"""llm.py — one OpenAI-compatible client for local llama-server and cloud APIs.

Only ids and text cross the model boundary.  Timestamps are assembled in
``fuse.py`` from ids; the model is never asked to write a number of seconds.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from gateway_access import gateway_for, open_request as gateway_open
from typing import Any

_DIRECT_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _urlopen(req_or_url: Any, timeout: float):
    """本地回环地址绕过系统代理，避免开代理时 llama-server/本地测试返回 502。"""
    url = req_or_url.full_url if isinstance(req_or_url, urllib.request.Request) else str(req_or_url)
    if gateway_for(url):
        return gateway_open(req_or_url, timeout=timeout)
    host = (urllib.parse.urlparse(url).hostname or "").lower()
    if host in ("127.0.0.1", "localhost", "::1"):
        return _DIRECT_OPENER.open(req_or_url, timeout=timeout)
    return urllib.request.urlopen(req_or_url, timeout=timeout)

HERE = Path(__file__).resolve().parent
PROFILES = HERE / "profiles.json"
PROMPTS = HERE / "prompts"


def load_profiles(path: str | Path | None = None) -> dict:
    p = Path(path) if path else PROFILES
    return json.loads(p.read_text(encoding="utf-8"))


def render_prompt(path: Path, values: dict[str, str]) -> tuple[str, str]:
    text = path.read_text(encoding="utf-8")
    if "===SYSTEM===" in text and "===USER===" in text:
        system, user = text.split("===SYSTEM===", 1)[1].split("===USER===", 1)
    else:
        system, user = "", text
    for k, v in values.items():
        system = system.replace("{{" + k + "}}", v)
        user = user.replace("{{" + k + "}}", v)
    return system.strip(), user.strip()


def _extract_json(text: str) -> Any:
    s = (text or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```(?:json)?\s*", "", s)
        s = re.sub(r"\s*```$", "", s)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    a, b = s.find("{"), s.rfind("}")
    if a >= 0 and b > a:
        try:
            return json.loads(s[a:b + 1])
        except json.JSONDecodeError:
            pass
    return None


@dataclass
class LlmConfig:
    profile: str = "stub"
    base_url: str = ""
    model: str = "stub"
    api_key: str = ""
    timeout: float = 120.0
    temperature: float = 0.0
    max_tokens: int = 4096
    enable_thinking: bool = False
    send_template_kwargs: bool = True
    retries: int = 1


class StubClient:
    """Deterministic offline profile: keeps the algorithm path, skips the model."""

    name = "stub"

    def __init__(self, config: LlmConfig | None = None):
        self.config = config or LlmConfig()
        # ⚠️ stub **不调模型**：不往 calls 里记"调用"（旧实现记 response={}
        # 的空记录，审计里出现 20 条，看报告的人以为真跑了模型）。
        self.calls: list[dict] = []
        self.skipped = {"align": 0, "fuse": 0}

    def select_units(self, payload: dict) -> dict | None:
        # 保留 payload 供审计/单测检查「送进去的候选集有多大」，但明确标
        # skipped —— meta.llm_calls 只统计真实调用。
        self.calls.append({"kind": "align", "payload": payload, "skipped": True})
        self.skipped["align"] += 1
        return {}

    def integrate_section(self, payload: dict) -> dict | None:
        self.calls.append({"kind": "fuse", "payload": payload, "skipped": True})
        self.skipped["fuse"] += 1
        return {}


class LlmClient:
    name = "llm"

    def __init__(self, config: LlmConfig):
        self.config = config
        self.calls: list[dict] = []
        self.usage = {"prompt_tokens": 0, "completion_tokens": 0,
                      "total_tokens": 0, "calls": 0}
        # ⑤ 按节并发调用（fuse.LLM_WORKERS），计数与调用记录要加锁
        self._lock = threading.Lock()

    def _endpoint(self) -> str:
        base = self.config.base_url.rstrip("/")
        if base.endswith("/v1"):
            return base + "/chat/completions"
        return base + "/v1/chat/completions"

    def health(self) -> bool:
        base = self.config.base_url.rstrip("/")
        url = (base if base.endswith("/v1") else base + "/v1")
        url = url[:-3] + "/health" if url.endswith("/v1") else url + "/health"
        try:
            with _urlopen(url, timeout=3) as resp:
                return resp.status == 200
        except (urllib.error.URLError, OSError, ValueError):
            return False

    def _cache_path(self, system: str, user: str) -> Path | None:
        raw = os.environ.get("REFINE_LLM_CACHE_DIR", "").strip()
        if not raw:
            return None
        key_obj = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "system": system,
            "user": user,
        }
        digest = hashlib.sha256(
            json.dumps(key_obj, sort_keys=True, ensure_ascii=False).encode("utf-8")
        ).hexdigest()
        return Path(raw) / f"{digest[:2]}" / f"{digest}.json"

    def chat(self, system: str, user: str) -> str | None:
        cache_file = self._cache_path(system, user)
        if cache_file is not None and os.environ.get("REFINE_LLM_NO_CACHE") != "1":
            if cache_file.is_file():
                try:
                    cached = json.loads(cache_file.read_text(encoding="utf-8"))
                    content = cached.get("response")
                    if isinstance(content, str) and content:
                        with self._lock:
                            self.calls.append({
                                "kind": "chat", "attempt": 0, "cached": True,
                                "system": system, "user": user,
                                "response": content, "usage": {},
                            })
                        return content
                except (OSError, json.JSONDecodeError):
                    pass

        body = {
            "model": self.config.model,
            "temperature": self.config.temperature,
            "max_tokens": self.config.max_tokens,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
        }
        if self.config.enable_thinking is False and self.config.send_template_kwargs:
            body["chat_template_kwargs"] = {"enable_thinking": False}
            # paratera 网关上的 DeepSeek-V4.1-Flash **不认** chat_template_kwargs，
            # 只认 thinking.type（2026-10-28 实测：只带前者 30s / reasoning 75 tok
            # 才答一道乘法；两个都带 2.6s / reasoning 0）。云端两个都给；本地
            # llama-server 不需要、也不带 key。
            if self.config.api_key:
                body["thinking"] = {"type": "disabled"}
        reasoning_effort = os.environ.get("FUSE_LLM_REASONING_EFFORT")
        if reasoning_effort:
            body.pop("chat_template_kwargs", None)
            body.pop("thinking", None)
            body["reasoning_effort"] = reasoning_effort
        headers = {"Content-Type": "application/json"}
        if self.config.api_key:
            headers["Authorization"] = "Bearer " + self.config.api_key
        data = json.dumps(body, ensure_ascii=False).encode("utf-8")
        last = ""
        last_status: int | None = None
        for attempt in range(self.config.retries + 1):
            req = urllib.request.Request(self._endpoint(), data=data, headers=headers,
                                         method="POST")
            t0 = time.monotonic()
            try:
                with _urlopen(req, timeout=self.config.timeout) as resp:
                    doc = json.loads(resp.read().decode("utf-8"))
                latency_ms = int((time.monotonic() - t0) * 1000)
                u = doc.get("usage") if isinstance(doc, dict) and isinstance(doc.get("usage"), dict) else {}
                try:
                    msg = doc["choices"][0]["message"]
                except (KeyError, IndexError, TypeError) as exc:
                    try:
                        ocr_dir = str(HERE.parent / "03_ocr")
                        if ocr_dir not in sys.path:
                            sys.path.insert(0, ocr_dir)
                        from api_base import is_real_api_key, record_api_usage
                        record_api_usage(
                            self.config.base_url, self.config.model, u, "5/7 互证融合",
                            latency_ms=latency_ms, status="error", http_status=200,
                            error=f"返回结构异常: {exc}"[:300],
                            has_api_key=(self.config.profile != "local" and is_real_api_key(self.config.api_key)),
                        )
                    except Exception:
                        pass
                    raise
                content = (msg.get("content") or "").strip()
                if not content and msg.get("reasoning_content"):
                    content = str(msg["reasoning_content"]).strip()
                with self._lock:
                    for key in ("prompt_tokens", "completion_tokens", "total_tokens"):
                        try:
                            self.usage[key] += int(u.get(key, 0) or 0)
                        except (TypeError, ValueError):
                            pass
                    self.usage["calls"] += 1
                    self.calls.append({"kind": "chat", "attempt": attempt,
                                       "system": system, "user": user,
                                       "response": content, "usage": u})
                try:
                    ocr_dir = str(HERE.parent / "03_ocr")
                    if ocr_dir not in sys.path:
                        sys.path.insert(0, ocr_dir)
                    from api_base import is_real_api_key, record_api_usage
                    record_api_usage(
                        self.config.base_url, self.config.model, u, "5/7 互证融合",
                        latency_ms=latency_ms,
                        has_api_key=(self.config.profile != "local" and is_real_api_key(self.config.api_key)),
                    )
                except Exception:
                    pass
                if cache_file is not None and content:
                    try:
                        cache_file.parent.mkdir(parents=True, exist_ok=True)
                        tmp = cache_file.with_suffix(".tmp")
                        tmp.write_text(json.dumps({
                            "model": self.config.model,
                            "response": content,
                        }, ensure_ascii=False), encoding="utf-8")
                        tmp.replace(cache_file)
                    except OSError:
                        pass
                return content
            except (urllib.error.URLError, urllib.error.HTTPError, KeyError, IndexError, TypeError,
                    json.JSONDecodeError, TimeoutError, OSError) as exc:
                last = f"{type(exc).__name__}: {exc}"
                last_status = getattr(exc, "code", None)
                with self._lock:
                    self.calls.append({"kind": "chat", "attempt": attempt,
                                       "system": system, "user": user,
                                       "error": last})
        try:
            ocr_dir = str(HERE.parent / "03_ocr")
            if ocr_dir not in sys.path:
                sys.path.insert(0, ocr_dir)
            from api_base import is_real_api_key, record_api_usage
            record_api_usage(
                self.config.base_url, self.config.model, {}, "5/7 互证融合",
                status="error", http_status=last_status, error=last[:300],
                has_api_key=(self.config.profile != "local" and is_real_api_key(self.config.api_key)),
            )
        except Exception:
            pass
        return None

    def _ask_json(self, prompt_name: str, values: dict[str, str]) -> Any:
        system, user = render_prompt(PROMPTS / prompt_name, values)
        txt = self.chat(system, user)
        if txt is None:
            return None
        return _extract_json(txt)

    def select_units(self, payload: dict) -> dict | None:
        raw = self._ask_json("align.md", {
            "section_json": json.dumps(payload.get("section", {}), ensure_ascii=False, indent=2),
            "lines_json": json.dumps(payload.get("lines", []), ensure_ascii=False, indent=2),
            "units_json": json.dumps(payload.get("units", []), ensure_ascii=False, indent=2),
        })
        return raw if isinstance(raw, dict) else None

    def integrate_section(self, payload: dict) -> dict | None:
        raw = self._ask_json("fuse.md", {
            "section_json": json.dumps(payload.get("section", {}), ensure_ascii=False, indent=2),
            "evidence_json": json.dumps(payload.get("evidence", []), ensure_ascii=False, indent=2),
        })
        return raw if isinstance(raw, dict) else None


def make_client(profile: str, base_url: str | None = None, model: str | None = None,
                api_key: str | None = None, timeout: float | None = None,
                max_tokens: int | None = None,
                enable_thinking: bool | None = None) -> Any:
    if profile in ("none", "off", "no-llm"):
        return None
    cfg = LlmConfig(profile=profile)
    if profile in ("stub", "mock"):
        return StubClient(cfg)
    profiles = load_profiles().get("profiles", {})
    p = profiles.get(profile, {})
    cfg.base_url = base_url or os.environ.get(p.get("base_url_env", ""), "") or p.get("base_url", "")
    cfg.model = model or os.environ.get(p.get("model_env", ""), "") or p.get("model", "")
    key_env = p.get("api_key_env", "")
    cfg.api_key = api_key or (os.environ.get(key_env, "") if key_env else "")
    # The board OCR API and refine API are intentionally one configuration.
    # Keep the historical FUSE_LLM_* overrides, then fall back to the shared
    # 03_ocr/api_config.json (or its DEEPSEEK_* environment variables).
    if profile == "api" and (not cfg.base_url or not cfg.model or not cfg.api_key):
        try:
            ocr_dir = HERE.parent / "03_ocr"
            if str(ocr_dir) not in sys.path:
                sys.path.insert(0, str(ocr_dir))
            from api_base import load_api_config

            shared = load_api_config(require_key=False)
            cfg.base_url = cfg.base_url or str(shared.get("base_url") or "")
            cfg.model = cfg.model or str(shared.get("model") or "")
            cfg.api_key = cfg.api_key or str(shared.get("api_key") or "")
        except (ImportError, OSError, ValueError, KeyError, TypeError):
            pass
    cfg.send_template_kwargs = bool(p.get("send_template_kwargs", profile == "local"))
    if timeout is not None:
        cfg.timeout = timeout
    if max_tokens is not None:
        cfg.max_tokens = max_tokens
    if enable_thinking is not None:
        cfg.enable_thinking = enable_thinking
    if not cfg.base_url:
        raise ValueError(f"profile {profile} has no base_url (set its env var or --base-url)")
    if not cfg.model:
        raise ValueError(f"profile {profile} has no model (set --model)")
    return LlmClient(cfg)
