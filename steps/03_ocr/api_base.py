"""OpenAI 兼容 API 基座（03_ocr 用，05_refine 的 OCR×ASR 互证也复用）。

为什么单独一份"基座"：仓库里 API 类需求至少有两处——03_ocr 的板书识别、
05_refine 的 LLM 互证。都各自写一份 HTTP + 重试 + 配置就是两份坑；
集中在这里，换服务商只改配置文件。

能力一览：
  * ``APIConfig``   —— 配置解析：默认值 < ``api_config.json`` < 环境变量 < 显式传参；
  * ``APIClient``   —— chat / 视觉 chat（图片 JPEG 压缩后走 base64 data URL），
                       指数退避重试（429/5xx/网络断），按 token 记账；
  * Batch 生命周期 —— 上传 JSONL -> 建 batch -> 轮询 -> 下载结果，
                       协议按 OpenAI Batch API（各家基本都兼容），路径可配。

配置文件放 ``steps/03_ocr/api_config.json``（含密钥，已进 .gitignore；
样例见 ``api_config.example.json``）。密钥也可走环境变量
``DEEPSEEK_API_KEY``（优先级高于文件）。

只用标准库 + numpy + opencv（主链路 PY 已有），不引 requests。
"""

from __future__ import annotations

import base64
import sys
import json
import os
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
import sys
from pathlib import Path

_COMMON = str(Path(__file__).resolve().parents[1] / "common")
if _COMMON not in sys.path:
    sys.path.insert(0, _COMMON)
import cv_image_io
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from gateway_access import gateway_for, open_request as gateway_open
from typing import TYPE_CHECKING, Any, Callable

if TYPE_CHECKING:
    import numpy as np

HERE = Path(__file__).resolve().parent

DEFAULTS: dict[str, Any] = {
    "base_url": "https://api.deepseek.com/v1",
    "model": "deepseek-v4.1",
    "batch_model": None,  # None -> 用 model
    "timeout_s": 180,
    "max_retries": 5,
    "retry_backoff_s": 2.0,
    "poll_interval_s": 30,
    "batch_completion_window": "24h",
    "jpeg_quality": 85,
    # 服务商路径不同可在这里改；默认是 OpenAI 兼容布局。
    "endpoints": {
        "chat": "/chat/completions",
        "files": "/files",
        "batches": "/batches",
        "file_content": "/files/{file_id}/content",
    },
}

_ENV: dict[str, str] = {
    "api_key": "DEEPSEEK_API_KEY",
    "base_url": "DEEPSEEK_BASE_URL",
    "model": "DEEPSEEK_MODEL",
    "batch_model": "DEEPSEEK_BATCH_MODEL",
}


class APIError(RuntimeError):
    """HTTP/协议层错误，``status`` 为 None 表示网络层失败。"""

    def __init__(self, message: str, status: int | None = None, body: str = "", *, usage_handled=False):
        super().__init__(message)
        self.status = status
        self.body = body
        self.usage_handled = usage_handled


class APIConfigError(APIError):
    """配置缺失/不合法（比如忘了填 api_key）。"""


def load_api_config(
    path: str | Path | None = None,
    *,
    require_key: bool = True,
    **overrides: Any,
) -> dict[str, Any]:
    """合并配置：DEFAULTS < json 文件 < 环境变量 < overrides。

    ``require_key=False`` 用于"只想看看配置长啥样"的场合（如自检打印）。
    """

    cfg = {k: (v.copy() if isinstance(v, dict) else v) for k, v in DEFAULTS.items()}
    # 文件层
    p = Path(path) if path else HERE / "api_config.json"
    if p.exists():
        try:
            loaded = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise APIConfigError(f"{p} 不是合法 JSON：{exc}") from exc
        for k, v in loaded.items():
            if v is None:
                continue
            if k == "endpoints" and isinstance(v, dict):
                cfg["endpoints"] = {**cfg["endpoints"], **v}
            else:
                cfg[k] = v
    # 环境变量层
    for field, env in _ENV.items():
        val = os.environ.get(env)
        if val:
            cfg[field] = val
    # 显式传参层
    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v
    if require_key and not cfg.get("api_key"):
        raise APIConfigError(
            f"缺少 api_key：复制 {HERE / 'api_config.example.json'} 为 api_config.json 填入，"
            f"或设环境变量 DEEPSEEK_API_KEY"
        )
    return cfg


def describe_config(cfg: dict[str, Any]) -> str:
    """脱敏摘要，用于日志/自检。"""

    key = str(cfg.get("api_key") or "")
    masked = (key[:6] + "…" + key[-4:]) if len(key) > 12 else ("***" if key else "(未配置)")
    return (
        f"base_url={cfg['base_url']} model={cfg.get('model')} "
        f"batch_model={cfg.get('batch_model') or cfg.get('model')} key={masked}"
    )


def encode_image(
    image: np.ndarray | str | Path,
    *,
    jpeg_quality: int = 85,
    max_side: int = 2048,
) -> str:
    """BGR 数组 / 图片路径 -> ``data:image/jpeg;base64,...``。

    走 JPEG（质量默认 85）而不是 PNG：板书截图体积约为 PNG 的 1/3-1/5，
    100 行板书的一个 batch 也就十几 MB。``max_side`` 防止单张意外巨图撑爆
    请求体；正常板书行宽 ~1300px，不会触发。
    """

    import cv2

    if isinstance(image, (str, Path)):
        img = cv_image_io.imread(str(image), cv2.IMREAD_COLOR)
        if img is None:
            raise APIError(f"读不到图片：{image}")
    else:
        img = image
        if img is None or getattr(img, "size", 0) == 0:
            raise APIError("空图")
    h, w = img.shape[:2]
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        img = cv2.resize(img, (int(w * scale), int(h * scale)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, int(jpeg_quality)])
    if not ok:
        raise APIError("JPEG 编码失败")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def _content_text(content: Any) -> str:
    """兼容 content 为字符串或多模态分片列表两种返回形态。"""

    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            part.get("text", "") for part in content if isinstance(part, dict)
        )
    return "" if content is None else str(content)


_USAGE_LOCK = threading.Lock()
_LEDGER_LOCK = threading.Lock()
_USAGE_MOD: Any = False


def _load_usage_module():
    """延迟加载 client/app/usage.py（纯标准库），便于 steps/ 任意子进程直接写用量 SQLite。"""
    global _USAGE_MOD
    if _USAGE_MOD is not False:
        return _USAGE_MOD
    with _USAGE_LOCK:
        if _USAGE_MOD is not False:
            return _USAGE_MOD
        try:
            import importlib.util

            usage_path = HERE.parents[1] / "client" / "app" / "usage.py"
            if usage_path.is_file():
                spec = importlib.util.spec_from_file_location("_l2t_local_usage", str(usage_path))
                if spec and spec.loader:
                    mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(mod)
                    _USAGE_MOD = mod
                    return mod
        except Exception:
            pass
        _USAGE_MOD = None
        return None


_DUMMY_LOCAL_KEYS = frozenset({
    "local", "none", "null", "ollama", "lm-studio", "lmstudio",
    "no-key", "nokey", "empty", "dummy", "sk-no-key-required",
})


def is_real_api_key(key: str | None) -> bool:
    """判断是否为有效云端/代理密钥（排除空串及 ollama/local/no-key 等本地占位符）。"""
    s = str(key or "").strip()
    if len(s) < 6 or not (s.isascii() and s.isprintable()):
        return False
    return s.lower() not in _DUMMY_LOCAL_KEYS


def record_api_usage(
    base_url: str,
    model: str,
    usage: dict | None,
    stage: str,
    *,
    job: str = "",
    latency_ms: int | None = None,
    status: str = "ok",
    http_status: int | None = 200,
    error: str = "",
    has_api_key: bool = False,
) -> None:
    """将云端 API 调用写入本地用量数据库，并支持 LECTURE_API_USAGE_LOG 跨系统回传。"""
    now = time.time()
    resolved_job = job or os.environ.get("LECTURE_API_JOB", "")
    resolved_stage = os.environ.get("LECTURE_API_STAGE", "").strip() or stage
    if os.environ.get("LECTURE_USAGE_SKIP_SQLITE") != "1":
        mod = _load_usage_module()
        if mod is not None:
            try:
                mod.record(
                    base_url=base_url,
                    model=model,
                    usage=usage or {},
                    job=resolved_job,
                    stage=resolved_stage,
                    latency_ms=latency_ms,
                    status=status,
                    http_status=http_status,
                    error=error,
                    created_at=now,
                    has_api_key=bool(has_api_key),
                )
            except Exception:
                pass
    destination = os.environ.get("LECTURE_API_USAGE_LOG")
    if not destination:
        return
    record = {
        "time": now,
        "created_at": now,
        "base_url": base_url,
        "model": model,
        "job": resolved_job,
        "stage": resolved_stage,
        "usage": usage or {},
        "latency_ms": latency_ms,
        "status": status,
        "http_status": http_status,
        "error": error,
        "has_api_key": bool(has_api_key),
    }
    data = (json.dumps(record, ensure_ascii=False) + "\n").encode("utf-8")
    try:
        # Windows 的 O_APPEND 不能保证多线程/多进程同时追加时各行都保留。
        # 进程内先串行；不同流水线子进程用同一文件尾部之外的一个字节互斥。
        flags = os.O_WRONLY | os.O_CREAT | os.O_APPEND | getattr(os, "O_BINARY", 0)
        with _LEDGER_LOCK:
            descriptor = os.open(destination, flags, 0o600)
            try:
                if os.name == "nt":
                    import msvcrt
                    os.lseek(descriptor, 1 << 40, os.SEEK_SET)
                    msvcrt.locking(descriptor, msvcrt.LK_LOCK, 1)
                    os.lseek(descriptor, 0, os.SEEK_END)
                remaining = memoryview(data)
                while remaining:
                    count = os.write(descriptor, remaining)
                    if count <= 0:
                        raise OSError("incomplete API usage record")
                    remaining = remaining[count:]
            finally:
                os.close(descriptor)  # 同时释放文件区间锁
    except OSError as exc:
        print("API usage ledger unavailable: %s" % type(exc).__name__)


class APIClient:
    """OpenAI 兼容客户端：chat / 视觉 chat / batch 全生命周期。"""

    def __init__(self, cfg: dict[str, Any] | None = None, *, board_ocr_pass1: bool = False):
        self.cfg = cfg if cfg is not None else load_api_config()
        self._board_ocr_pass1 = board_ocr_pass1
        self.usage = {"requests": 0, "prompt_tokens": 0, "completion_tokens": 0}
        self.endpoints: dict[str, str] = self.cfg["endpoints"]

    # ─────────────────────────────────────────── HTTP 底座

    def _request(
        self,
        method: str,
        path: str,
        *,
        payload: dict | None = None,
        raw_body: bytes | None = None,
        headers: dict[str, str] | None = None,
        retry_on_body: bool = True,
    ) -> tuple[int, bytes]:
        url = self.cfg["base_url"].rstrip("/") + path
        hdrs = {"Authorization": f"Bearer {self.cfg['api_key']}"}
        if headers:
            hdrs.update(headers)
        body = raw_body
        if payload is not None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            hdrs.setdefault("Content-Type", "application/json")

        n_retry = int(self.cfg["max_retries"])
        chat = method == "POST" and path == self.endpoints.get("chat") and isinstance(payload, dict)

        def failed_attempt(status=None, response=b""):
            # 每次实际发出的 chat 都单独入账。批处理只在下载结果时按条计量。
            if not chat:
                return
            try:
                reply = json.loads(response) if response else {}
            except (ValueError, RecursionError):
                reply = {}
            if not isinstance(reply, dict):
                reply = {}
            record_api_usage(
                self.cfg["base_url"], str(reply.get("model") or payload.get("model") or ""),
                reply["usage"] if isinstance(reply.get("usage"), dict) else {}, "3/7 板级 OCR",
                latency_ms=int((time.monotonic()-started)*1000),
                status="error", http_status=status, error=f"HTTP {status}" if status else "网络请求失败",
                has_api_key=is_real_api_key(self.cfg.get("api_key")),
            )

        last: Exception | None = None
        host = (urllib.parse.urlparse(url).hostname or "").lower()
        opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({})).open
            if host in ("127.0.0.1", "localhost", "::1")
            else urllib.request.urlopen
        )
        for attempt in range(n_retry + 1):
            if getattr(self, "daily_limit", ""):
                # 同一客户端已确认额度耗尽，此次没有再次发起请求。
                raise APIError(self.daily_limit, status=429, body=self.daily_limit, usage_handled=True)
            started = time.monotonic()
            try:
                req = urllib.request.Request(url, data=body, method=method, headers=hdrs)
                request_open = gateway_open if gateway_for(url) else opener
                with request_open(req, timeout=float(self.cfg["timeout_s"])) as resp:
                    return resp.getcode(), resp.read()
            except urllib.error.HTTPError as exc:
                raw = exc.read(1 << 20)
                failed_attempt(exc.code, raw)
                detail = raw[:2000].decode("utf-8", "replace")
                if exc.code == 429 and ("本设备今日生成量较多" in detail or "今日团队模型调用次数已用完" in detail):
                    self.daily_limit = "今日模型额度已达上限，已停止识别，请待额度恢复后重试"
                    raise APIError(self.daily_limit, status=429, body=detail, usage_handled=chat) from exc
                # 限流/网关抖动才重试；400/401/404 这类是确定性失败
                if exc.code in (429, 500, 502, 503, 504) and attempt < n_retry:
                    wait = float(exc.headers.get("Retry-After") or 0) or float(
                        self.cfg["retry_backoff_s"]
                    ) * (2**attempt)
                    time.sleep(min(wait, 60.0))
                    last = exc
                    continue
                raise APIError(f"HTTP {exc.code} {method} {path}: {detail}", status=exc.code,
                               body=detail, usage_handled=chat) from exc
            except (urllib.error.URLError, TimeoutError, ConnectionError, OSError) as exc:
                failed_attempt()
                # 网络断/超时：重试（POST body 是幂等的 JSON/batch 文件）
                if attempt < n_retry:
                    time.sleep(float(self.cfg["retry_backoff_s"]) * (2**attempt))
                    last = exc
                    continue
                raise APIError(f"网络失败 {method} {path}: {exc}", status=None, usage_handled=chat) from exc
        raise APIError(f"重试 {n_retry} 次仍失败 {method} {path}: {last}", status=None)

    def _json(self, method: str, path: str, *, payload: dict | None = None) -> dict:
        code, data = self._request(method, path, payload=payload)
        try:
            return json.loads(data.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise APIError(f"{method} {path} 返回非 JSON（{code}）: {data[:200]!r}") from exc

    # ─────────────────────────────────────────── chat

    def chat(
        self,
        messages: list[dict],
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float = 0.0,
        with_finish: bool = False,
    ) -> tuple[str, dict] | tuple[str, dict, str]:
        """一次对话。写稿可同时取本次结束原因，不在共享实例保存请求状态。"""

        body: dict[str, Any] = {
            "model": model or self.cfg["model"],
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens:
            body["max_tokens"] = int(max_tokens)
        # 配置里的 extra_body 原样并进请求（如 {"thinking": {"type": "disabled"}}）。
        # 实测 DeepSeek-V4.1-Flash 读一块板：思考模式 68s / 7.5k token（7.3k 是思考），
        # 关掉思考 5s / 0.2k token，输出几乎一样；且思考会把 max_tokens 吃光、回空串。
        body.update(self.cfg.get("extra_body") or {})
        # 只给托管网关发送阶段标记，不改变第三方 OpenAI 兼容接口的请求格式。
        if self._board_ocr_pass1 and gateway_for(self.cfg["base_url"].rstrip("/") + self.endpoints["chat"]):
            body["purpose"] = "board_ocr_pass1"
        use_model = model or self.cfg["model"]
        has_key = is_real_api_key(self.cfg.get("api_key"))
        t0 = time.monotonic()
        try:
            data = self._json("POST", self.endpoints["chat"], payload=body)
        except APIError as exc:
            if exc.usage_handled:
                raise
            record_api_usage(
                self.cfg["base_url"], use_model, {}, "3/7 板级 OCR",
                latency_ms=int((time.monotonic() - t0) * 1000),
                status="error", http_status=exc.status, error=str(exc)[:300],
                has_api_key=has_key,
            )
            raise
        latency_ms = int((time.monotonic() - t0) * 1000)
        usage = data.get("usage") if isinstance(data, dict) else None
        usage = usage if isinstance(usage, dict) else {}
        if isinstance(data, dict):
            use_model = data.get("model") or use_model
        try:
            choices = data["choices"]
            text = _content_text(choices[0]["message"]["content"])
        except (KeyError, IndexError, TypeError) as exc:
            record_api_usage(
                self.cfg["base_url"], use_model, usage, "3/7 板级 OCR",
                latency_ms=latency_ms, status="error", http_status=200,
                error=f"chat 返回结构异常: {json.dumps(data, ensure_ascii=False)[:240]}",
                has_api_key=has_key,
            )
            raise APIError(f"chat 返回结构异常: {json.dumps(data, ensure_ascii=False)[:400]}") from exc
        with _USAGE_LOCK:                 # board_ocr --workers 多线程共用一个客户端
            self.usage["requests"] += 1
            self.usage["prompt_tokens"] += int(usage.get("prompt_tokens") or 0)
            self.usage["completion_tokens"] += int(usage.get("completion_tokens") or 0)
        record_api_usage(
            self.cfg["base_url"], use_model, usage, "3/7 板级 OCR",
            latency_ms=latency_ms, has_api_key=has_key,
        )
        if with_finish:
            return text, usage, str(choices[0].get("finish_reason") or "")
        return text, usage

    def chat_image(
        self,
        prompt: str,
        image: np.ndarray | str | Path,
        *,
        model: str | None = None,
        max_tokens: int | None = None,
        temperature: float = 0.0,
        system: str | None = None,
        jpeg_quality: int | None = None,
    ) -> tuple[str, dict]:
        """带一张图的对话（图片自动 JPEG+base64）。"""

        messages: list[dict] = []
        if system:
            messages.append({"role": "system", "content": system})
        messages.append(
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {
                        "type": "image_url",
                        "image_url": {"url": encode_image(image, jpeg_quality=jpeg_quality or int(self.cfg["jpeg_quality"]))},
                    },
                ],
            }
        )
        return self.chat(
            messages, model=model, max_tokens=max_tokens, temperature=temperature
        )

    # ─────────────────────────────────────────── batch 生命周期
    # 协议按 OpenAI Batch API；各家兼容实现基本一致，路径不同改 endpoints 即可。

    @staticmethod
    def build_batch_request(
        custom_id: str,
        messages: list[dict],
        *,
        model: str,
        max_tokens: int | None = None,
        temperature: float = 0.0,
    ) -> dict:
        """一行 batch 请求（JSONL 的一个对象）。"""

        body: dict[str, Any] = {
            "model": model,
            "messages": messages,
            "temperature": temperature,
        }
        if max_tokens:
            body["max_tokens"] = int(max_tokens)
        return {
            "custom_id": custom_id,
            "method": "POST",
            "url": "/chat/completions",
            "body": body,
        }

    def upload_batch_file(self, requests: list[dict]) -> str:
        """把请求列表序列化成 JSONL 并上传，返回 file_id。"""

        payload = "\n".join(
            json.dumps(r, ensure_ascii=False) for r in requests
        ).encode("utf-8")
        boundary = "----dsh" + uuid.uuid4().hex
        parts = [
            (
                f'--{boundary}\r\nContent-Disposition: form-data; name="purpose"\r\n\r\nbatch\r\n'.encode()
            ),
            (
                f'--{boundary}\r\nContent-Disposition: form-data; name="file"; '
                f'filename="batch.jsonl"\r\nContent-Type: application/json\r\n\r\n'
            ).encode()
            + payload
            + b"\r\n",
            f"--{boundary}--\r\n".encode(),
        ]
        data = b"".join(parts)
        code, resp = self._request(
            "POST",
            self.endpoints["files"],
            raw_body=data,
            headers={
                "Content-Type": f"multipart/form-data; boundary={boundary}",
                # urllib 默认 chunked/无长度，显式给 Content-Length 更稳
                "Content-Length": str(len(data)),
            },
        )
        try:
            out = json.loads(resp.decode("utf-8"))
            file_id = out.get("id")
        except (json.JSONDecodeError, UnicodeDecodeError) as exc:
            raise APIError(f"files 返回异常（{code}）: {resp[:200]!r}") from exc
        if not file_id:
            raise APIError(f"files 返回缺 id: {out}")
        return str(file_id)

    def create_batch(self, file_id: str, *, model: str | None = None) -> dict:
        """建 batch（默认 24h 完成窗口），返回 batch 对象。"""

        return self._json(
            "POST",
            self.endpoints["batches"],
            payload={
                "input_file_id": file_id,
                "endpoint": self.endpoints["chat"],
                "completion_window": self.cfg["batch_completion_window"],
                "metadata": {"model": model or self.cfg.get("batch_model") or self.cfg["model"]},
            },
        )

    def get_batch(self, batch_id: str) -> dict:
        return self._json("GET", f"{self.endpoints['batches']}/{batch_id}")

    def wait_batch(
        self,
        batch_id: str,
        *,
        poll_s: float | None = None,
        timeout_s: float = 86400.0,
        on_poll: Callable[[dict], None] | None = None,
    ) -> dict:
        """轮询到终态（completed/failed/expired/cancelled），返回最终 batch 对象。"""

        interval = float(poll_s if poll_s is not None else self.cfg["poll_interval_s"])
        started = time.time()
        while True:
            info = self.get_batch(batch_id)
            if on_poll:
                on_poll(info)
            status = str(info.get("status", "")).lower()
            if status in {"completed", "failed", "expired", "cancelled"}:
                return info
            if time.time() - started > timeout_s:
                raise APIError(f"batch {batch_id} 超时未完成（status={status}）")
            time.sleep(interval)

    def download_batch_output(self, batch: dict) -> list[dict]:
        """下载并解析 output 文件（JSONL -> list[dict]），按 custom_id 可对回。"""

        file_id = batch.get("output_file_id")
        if not file_id:
            raise APIError(
                f"batch 没有 output_file_id（status={batch.get('status')}）；"
                f"error_file_id={batch.get('error_file_id')}"
            )
        path = self.endpoints["file_content"].format(file_id=file_id)
        code, data = self._request("GET", path)
        out: list[dict] = []
        for line in data.decode("utf-8", "replace").splitlines():
            line = line.strip()
            if line:
                out.append(json.loads(line))
        # Batch 结果同步记入本地用量看板
        default_model = str(
            (batch.get("metadata") or {}).get("model")
            or self.cfg.get("batch_model")
            or self.cfg.get("model")
            or ""
        )
        has_key = is_real_api_key(self.cfg.get("api_key"))
        for entry in out:
            resp = entry.get("response") if isinstance(entry.get("response"), dict) else {}
            body = resp.get("body") if isinstance(resp.get("body"), dict) else {}
            u = body.get("usage") if isinstance(body.get("usage"), dict) else {}
            st_code = resp.get("status_code")
            err = entry.get("error")
            ok = (not err) and (st_code is None or int(st_code) < 400)
            use_model = str(body.get("model") or default_model)
            record_api_usage(
                self.cfg["base_url"],
                use_model,
                u,
                "3/7 板级 OCR · Batch",
                status="ok" if ok else "error",
                http_status=int(st_code) if st_code is not None else (200 if ok else None),
                error="" if ok else str(err or f"HTTP {st_code}")[:300],
                has_api_key=has_key,
            )
        return out

    @staticmethod
    def batch_result_text(entry: dict) -> tuple[str, str | None]:
        """一行 batch 输出 -> (文本, 错误)。"""

        err = entry.get("error")
        resp = entry.get("response") or {}
        if err or resp.get("status_code", 200) >= 400:
            return "", str(err or resp.get("status_code"))
        body = resp.get("body") or {}
        try:
            return _content_text(body["choices"][0]["message"]["content"]), None
        except (KeyError, IndexError, TypeError):
            return "", "response-shape"
