"""独立生图 / 图生图（Image-Edit）API 底座（供 ④ 手绘图出版级重绘使用）。

与 ``steps/03_ocr/api_base.py`` 物理隔离，单独读取 ``steps/04_pictures/image_api_config.json``
（已被 ``.gitignore`` 忽略），绝不在日志、异常或标准输出中打印真实 API key。

支持协议：
- ``generations_json``：OpenAI 兼容 ``POST /images/generations`` JSON（带可选 ``image``
  data URL，实测 ``tokendance.space`` 的 ``qwen-image-2.1-turbo`` 原生支持参考图条件重绘）；
- ``edits_multipart``：OpenAI 兼容 ``POST /images/edits``（``multipart/form-data``）；
- ``auto``（默认）：带参考图时优先 ``generations_json``，若网关返回协议不支持（400/404/422）
  则自动尝试 ``edits_multipart``。

所有调用均自动写入本地用量看板（``api_base.record_api_usage``）。
"""

from __future__ import annotations

import argparse
import base64
import json
import os
import sys
import time
import urllib.error
import urllib.request
from dataclasses import dataclass, field
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from gateway_access import gateway_for, open_request as gateway_open
from typing import Any

_COMMON = str(Path(__file__).resolve().parents[1] / "common")
if _COMMON not in sys.path:
    sys.path.insert(0, _COMMON)
import cv_image_io

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
OCR_DIR = HERE.parent / "03_ocr"
if str(OCR_DIR) not in sys.path:
    sys.path.insert(0, str(OCR_DIR))

try:
    from api_base import is_real_api_key, record_api_usage
except Exception:  # noqa: BLE001
    def is_real_api_key(key: Any) -> bool:
        s = str(key or "").strip()
        return bool(s) and not s.upper().startswith("YOUR_")

    def record_api_usage(*args: Any, **kwargs: Any) -> None:  # type: ignore[misc]
        return None


DEFAULTS: dict[str, Any] = {
    "base_url": "https://tokendance.space/gateway/v1",
    "api_key": "",
    "model": "seedream-5.5",
    "size": "2048x2048",
    "fallback_model": "qwen-image-2.1-turbo",
    "fallback_size": "1024x1024",
    "critic_model": "qwen3-vl-plus",
    "protocol": "auto",  # auto | generations_json | edits_multipart
    "timeout": 120.0,
    "max_retries": 3,
    "backoff_s": 2.0,
}

_ENV_MAP = {
    "base_url": "IMAGE_API_BASE_URL",
    "api_key": "IMAGE_API_KEY",
    "model": "IMAGE_API_MODEL",
    "size": "IMAGE_API_SIZE",
    "fallback_model": "IMAGE_API_FALLBACK_MODEL",
    "fallback_size": "IMAGE_API_FALLBACK_SIZE",
    "critic_model": "IMAGE_API_CRITIC_MODEL",
    "protocol": "IMAGE_API_PROTOCOL",
}

DEFAULT_CONFIG_PATH = HERE / "image_api_config.json"


class ImageAPIError(RuntimeError):
    """生图 API 调用失败。"""


class ImageAPIConfigError(ImageAPIError):
    """生图 API 配置缺失或格式错误。"""


@dataclass
class ImageGenerationResult:
    """一次生图/编辑请求的返回结果。"""

    image_bgr: np.ndarray
    image_bytes: bytes
    model: str
    protocol: str
    elapsed_s: float
    revised_prompt: str = ""
    source_url: str = ""
    raw_usage: dict[str, Any] = field(default_factory=dict)


def load_image_api_config(
    path: str | Path | None = None,
    *,
    require_key: bool = True,
    **overrides: Any,
) -> dict[str, Any]:
    """合并配置：DEFAULTS < image_api_config.json < IMAGE_API_* 环境变量 < overrides。"""
    cfg = dict(DEFAULTS)
    p = Path(path) if path else DEFAULT_CONFIG_PATH
    if p.is_file():
        try:
            loaded = json.loads(p.read_text(encoding="utf-8"))
        except json.JSONDecodeError as exc:
            raise ImageAPIConfigError(f"{p} 不是合法 JSON：{exc}") from exc
        if not isinstance(loaded, dict):
            raise ImageAPIConfigError(f"{p} 顶层必须是 JSON 对象")
        for k, v in loaded.items():
            if v is not None:
                cfg[k] = v

    for field_name, env_name in _ENV_MAP.items():
        val = os.environ.get(env_name)
        if val:
            cfg[field_name] = val.strip()

    for k, v in overrides.items():
        if v is not None:
            cfg[k] = v

    cfg["base_url"] = str(cfg.get("base_url") or "").rstrip("/")
    cfg["model"] = str(cfg.get("model") or "").strip()
    cfg["protocol"] = str(cfg.get("protocol") or "auto").strip().lower()
    cfg["timeout"] = float(cfg.get("timeout") or 120.0)
    cfg["max_retries"] = max(1, int(cfg.get("max_retries") or 3))
    cfg["backoff_s"] = float(cfg.get("backoff_s") or 2.0)

    if cfg["model"] == "lecture-redraw":
        # 异步重绘由入口轮询，避免超时后重复提交付费任务。
        cfg.update(timeout=660, max_retries=1, protocol="generations_json", fallback_model="")
    if require_key and not is_real_api_key(cfg.get("api_key")):
        raise ImageAPIConfigError(
            f"缺少生图 API key：请复制 {HERE / 'image_api_config.example.json'} "
            f"为 {DEFAULT_CONFIG_PATH} 并填入 api_key，或设置环境变量 IMAGE_API_KEY"
        )
    if not cfg["base_url"]:
        raise ImageAPIConfigError("缺少生图 API base_url")
    if not cfg["model"]:
        raise ImageAPIConfigError("缺少生图 API model")
    return cfg


def is_image_api_configured(path: str | Path | None = None) -> bool:
    """检查本地是否已配置有效的生图 API key（不抛异常）。"""
    try:
        cfg = load_image_api_config(path, require_key=False)
        return is_real_api_key(cfg.get("api_key")) and bool(cfg.get("base_url"))
    except Exception:  # noqa: BLE001
        return False


def describe_image_config(cfg: dict[str, Any]) -> str:
    """脱敏摘要（绝不暴露完整 key）。"""
    key = str(cfg.get("api_key") or "")
    masked = (key[:6] + "…" + key[-4:]) if len(key) > 12 else ("***" if key else "(未配置)")
    fb = str(cfg.get("fallback_model") or "").strip()
    cr = str(cfg.get("critic_model") or "").strip()
    extra = ""
    if fb:
        extra += f" fallback={fb}"
    if cr:
        extra += f" critic={cr}"
    return (
        f"base_url={cfg.get('base_url')} model={cfg.get('model')} "
        f"protocol={cfg.get('protocol', 'auto')} size={cfg.get('size', '2048x2048')}"
        f"{extra} key={masked}"
    )


def build_fallback_client(cfg: dict[str, Any]) -> "ImageAPIClient | None":
    """若配置了与主模型不同的 fallback_model，构造互补生图客户端（共享 base_url/api_key）。"""
    fb_model = str(cfg.get("fallback_model") or "").strip()
    if not fb_model or fb_model == str(cfg.get("model") or "").strip():
        return None
    fb_cfg = dict(cfg)
    fb_cfg["model"] = fb_model
    fb_cfg["size"] = str(cfg.get("fallback_size") or "1024x1024")
    return ImageAPIClient(fb_cfg)


def build_critic_vlm_client(cfg: dict[str, Any]) -> Any | None:
    """若配置了 critic_model（如 qwen3-vl-plus），构造强多模态 Critic 客户端。"""
    cr_model = str(cfg.get("critic_model") or "").strip()
    if not cr_model or not is_real_api_key(cfg.get("api_key")):
        return None
    try:
        from api_base import APIClient, load_api_config
        vlm_cfg = load_api_config(
            base_url=cfg["base_url"],
            api_key=cfg["api_key"],
            model=cr_model,
            extra_body={"enable_thinking": False},
        )
        return APIClient(vlm_cfg)
    except Exception:  # noqa: BLE001
        return None


def _image_to_png_bytes(
    image: np.ndarray | str | Path | bytes,
    *,
    max_side: int = 1536,
    pad_square: bool = False,
) -> bytes:
    """把图片（BGR ndarray / 路径 / 原始字节）编码为 PNG 字节。

    ``pad_square=True`` 时用纯白边将非正方形图补成正方形，防止 1024x1024 生图拉伸纵横比。
    """
    if isinstance(image, bytes):
        arr = np.frombuffer(image, dtype=np.uint8)
        img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
        if img is None:
            raise ImageAPIError("无法解码输入的图片字节")
    elif isinstance(image, (str, Path)):
        img = cv_image_io.imread(str(image), cv2.IMREAD_COLOR)
        if img is None:
            raise ImageAPIError(f"读不到输入图片：{image}")
    else:
        img = image
        if img is None or getattr(img, "size", 0) == 0:
            raise ImageAPIError("输入图片为空")
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)

    if pad_square:
        h, w = img.shape[:2]
        side = max(h, w)
        pad_t = (side - h) // 2
        pad_b = side - h - pad_t
        pad_l = (side - w) // 2
        pad_r = side - w - pad_l
        img = cv2.copyMakeBorder(
            img, pad_t, pad_b, pad_l, pad_r,
            cv2.BORDER_CONSTANT, value=(255, 255, 255),
        )

    h, w = img.shape[:2]
    if max(h, w) > max_side:
        scale = max_side / float(max(h, w))
        img = cv2.resize(
            img,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )

    ok, buf = cv2.imencode(".png", img)
    if not ok:
        raise ImageAPIError("PNG 编码失败")
    return buf.tobytes()


def _decode_image_bytes(raw: bytes) -> np.ndarray:
    arr = np.frombuffer(raw, dtype=np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if img is None or img.size == 0:
        raise ImageAPIError("生图接口返回的图片无法解码")
    return img


def _build_multipart(
    fields: dict[str, str],
    files: list[tuple[str, str, str, bytes]],
) -> tuple[bytes, str]:
    boundary = "----Lecture2TexImageAPIBoundary9f3a2c1d"
    parts: list[bytes] = []
    for k, v in fields.items():
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{k}"\r\n\r\n'
            f"{v}\r\n".encode("utf-8")
        )
    for k, filename, content_type, data_bytes in files:
        parts.append(
            f"--{boundary}\r\n"
            f'Content-Disposition: form-data; name="{k}"; filename="{filename}"\r\n'
            f"Content-Type: {content_type}\r\n\r\n".encode("utf-8")
            + data_bytes
            + b"\r\n"
        )
    parts.append(f"--{boundary}--\r\n".encode("utf-8"))
    return b"".join(parts), f"multipart/form-data; boundary={boundary}"


class ImageAPIClient:
    """独立生图 / 参考图重绘 API 客户端。"""

    def __init__(self, cfg: dict[str, Any] | None = None):
        self.cfg = dict(cfg) if cfg is not None else load_image_api_config()
        self.base_url = str(self.cfg["base_url"]).rstrip("/")
        self.api_key = str(self.cfg["api_key"])
        self.model = str(self.cfg["model"])
        self.protocol = str(self.cfg.get("protocol") or "auto").strip().lower()
        self.size = str(self.cfg.get("size") or "1024x1024")
        self.timeout = float(self.cfg.get("timeout") or 120.0)
        self.max_retries = max(1, int(self.cfg.get("max_retries") or 3))
        self.backoff_s = float(self.cfg.get("backoff_s") or 2.0)
        self.usage: dict[str, int] = {"requests": 0, "images": 0, "errors": 0}

    def _http_post(
        self,
        path: str,
        body: bytes,
        content_type: str,
    ) -> tuple[int, bytes]:
        url = f"{self.base_url}{path}"
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": content_type,
        }
        last_exc: Exception | None = None
        for attempt in range(self.max_retries):
            req = urllib.request.Request(url, data=body, headers=headers, method="POST")
            try:
                request_open = gateway_open if gateway_for(url) else urllib.request.urlopen
                with request_open(req, timeout=self.timeout) as resp:
                    return int(resp.status), resp.read()
            except urllib.error.HTTPError as exc:
                raw = exc.read()
                code = int(exc.code)
                if code in (429, 500, 502, 503, 504) and attempt + 1 < self.max_retries:
                    time.sleep(self.backoff_s * (2 ** attempt))
                    continue
                return code, raw
            except (urllib.error.URLError, TimeoutError, OSError) as exc:
                last_exc = exc
                if attempt + 1 < self.max_retries:
                    time.sleep(self.backoff_s * (2 ** attempt))
                    continue
                raise ImageAPIError(f"生图网关网络异常（{path}）：{exc}") from exc
        raise ImageAPIError(f"生图网关重试耗尽（{path}）：{last_exc}")

    def _download_url(self, url: str) -> bytes:
        req = urllib.request.Request(url, method="GET")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                return resp.read()
        except Exception as exc:  # noqa: BLE001
            raise ImageAPIError(f"下载生成图片失败：{exc}") from exc

    def _parse_image_response(
        self,
        raw: bytes,
        *,
        protocol: str,
        elapsed_s: float,
    ) -> ImageGenerationResult:
        try:
            obj = json.loads(raw.decode("utf-8", errors="replace"))
        except json.JSONDecodeError as exc:
            raise ImageAPIError(f"生图接口返回非 JSON：{raw[:240]!r}") from exc

        data = obj.get("data") if isinstance(obj, dict) else None
        if not isinstance(data, list) or not data or not isinstance(data[0], dict):
            raise ImageAPIError(f"生图接口未返回 data 列表：{str(obj)[:300]}")

        item = data[0]
        img_bytes: bytes | None = None
        source_url = ""
        if item.get("b64_json"):
            img_bytes = base64.b64decode(item["b64_json"])
        elif item.get("url"):
            source_url = str(item["url"])
            img_bytes = self._download_url(source_url)
        else:
            raise ImageAPIError(f"生图接口 data[0] 既无 b64_json 也无 url：{list(item.keys())}")

        img_bgr = _decode_image_bytes(img_bytes)
        raw_usage = obj.get("usage") if isinstance(obj.get("usage"), dict) else {}
        return ImageGenerationResult(
            image_bgr=img_bgr,
            image_bytes=img_bytes,
            model=str(obj.get("model") or self.model),
            protocol=protocol,
            elapsed_s=elapsed_s,
            revised_prompt=str(item.get("revised_prompt") or ""),
            source_url=source_url,
            raw_usage=raw_usage,
        )

    def _record_usage(
        self,
        *,
        stage: str,
        status: str,
        http_status: int | None,
        error: str = "",
        raw_usage: dict[str, Any] | None = None,
    ) -> None:
        usage_dict = dict(raw_usage or {})
        if not usage_dict and status == "ok":
            usage_dict = {"prompt_tokens": 0, "completion_tokens": 0, "total_tokens": 0}
        try:
            record_api_usage(
                self.base_url,
                self.model,
                usage_dict,
                stage,
                status=status,
                http_status=http_status,
                error=error[:300] if error else "",
                has_api_key=is_real_api_key(self.api_key),
            )
        except Exception:  # noqa: BLE001
            pass

    def _call_generations_json(
        self,
        prompt: str,
        *,
        image_data_url: str | None = None,
        size: str | None = None,
        n: int = 1,
        extra_body: dict[str, Any] | None = None,
    ) -> tuple[int, bytes]:
        payload: dict[str, Any] = {
            "model": self.model,
            "prompt": prompt,
            "n": max(1, int(n)),
            "size": size or self.size,
        }
        if image_data_url:
            payload["image"] = image_data_url
        if extra_body:
            payload.update(extra_body)
        return self._http_post(
            "/images/generations",
            json.dumps(payload, ensure_ascii=False).encode("utf-8"),
            "application/json",
        )

    def _call_edits_multipart(
        self,
        prompt: str,
        png_bytes: bytes,
        *,
        size: str | None = None,
        n: int = 1,
    ) -> tuple[int, bytes]:
        body, ctype = _build_multipart(
            {
                "model": self.model,
                "prompt": prompt,
                "n": str(max(1, int(n))),
                "size": size or self.size,
            },
            [("image", "diagram.png", "image/png", png_bytes)],
        )
        return self._http_post("/images/edits", body, ctype)

    def edit_image(
        self,
        prompt: str,
        reference_image: np.ndarray | str | Path | bytes,
        *,
        size: str | None = None,
        n: int = 1,
        pad_square: bool = True,
        extra_body: dict[str, Any] | None = None,
        stage: str = "4/7 手绘图重绘 · Image API",
    ) -> ImageGenerationResult:
        """参考图条件重绘（Image-to-Image / Image-Edit）。"""
        png_bytes = _image_to_png_bytes(reference_image, pad_square=pad_square)
        data_url = "data:image/png;base64," + base64.b64encode(png_bytes).decode("ascii")

        t0 = time.monotonic()
        self.usage["requests"] += 1
        proto = self.protocol

        if proto == "edits_multipart":
            code, raw = self._call_edits_multipart(prompt, png_bytes, size=size, n=n)
            used_proto = "edits_multipart"
        else:
            code, raw = self._call_generations_json(
                prompt, image_data_url=data_url, size=size, n=n, extra_body=extra_body
            )
            used_proto = "generations_json"
            if proto == "auto" and code in (400, 404, 405, 422):
                # 某些 OpenAI 兼容网关只在 /images/edits 接受参考图
                code2, raw2 = self._call_edits_multipart(prompt, png_bytes, size=size, n=n)
                if code2 == 200:
                    code, raw, used_proto = code2, raw2, "edits_multipart"

        elapsed = time.monotonic() - t0
        if code != 200:
            self.usage["errors"] += 1
            err_msg = raw.decode("utf-8", errors="replace")[:300]
            self._record_usage(stage=stage, status="error", http_status=code, error=err_msg)
            raise ImageAPIError(f"生图 API 返回 HTTP {code}（{used_proto}）：{err_msg}")

        try:
            res = self._parse_image_response(raw, protocol=used_proto, elapsed_s=elapsed)
        except ImageAPIError as exc:
            self.usage["errors"] += 1
            self._record_usage(stage=stage, status="error", http_status=code, error=str(exc))
            raise

        self.usage["images"] += 1
        self._record_usage(stage=stage, status="ok", http_status=code, raw_usage=res.raw_usage)
        return res

    def generate_image(
        self,
        prompt: str,
        *,
        size: str | None = None,
        n: int = 1,
        extra_body: dict[str, Any] | None = None,
        stage: str = "4/7 手绘图生成 · Image API",
    ) -> ImageGenerationResult:
        """纯文生图（无参考图）。"""
        t0 = time.monotonic()
        self.usage["requests"] += 1
        code, raw = self._call_generations_json(
            prompt, image_data_url=None, size=size, n=n, extra_body=extra_body
        )
        elapsed = time.monotonic() - t0
        if code != 200:
            self.usage["errors"] += 1
            err_msg = raw.decode("utf-8", errors="replace")[:300]
            self._record_usage(stage=stage, status="error", http_status=code, error=err_msg)
            raise ImageAPIError(f"文生图 API 返回 HTTP {code}：{err_msg}")
        try:
            res = self._parse_image_response(raw, protocol="generations_json", elapsed_s=elapsed)
        except ImageAPIError as exc:
            self.usage["errors"] += 1
            self._record_usage(stage=stage, status="error", http_status=code, error=str(exc))
            raise
        self.usage["images"] += 1
        self._record_usage(stage=stage, status="ok", http_status=code, raw_usage=res.raw_usage)
        return res


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="独立生图 API 自检与单图重绘 CLI")
    ap.add_argument("--config", default=None, help="配置文件路径（默认 image_api_config.json）")
    ap.add_argument("--check", action="store_true", help="仅打印脱敏配置并退出")
    ap.add_argument("--image", default=None, help="参考图路径（传入则走参考图重绘）")
    ap.add_argument("--prompt", default=None, help="生图/重绘提示词")
    ap.add_argument("--out", default=None, help="输出图片路径")
    ap.add_argument("--size", default=None, help="输出尺寸（如 1024x1024）")
    args = ap.parse_args(argv)

    cfg = load_image_api_config(args.config, require_key=not args.check)
    if args.check:
        print(describe_image_config(cfg))
        return 0

    if not args.prompt or not args.out:
        ap.error("非 --check 模式下需要提供 --prompt 和 --out")

    client = ImageAPIClient(cfg)
    if args.image:
        res = client.edit_image(args.prompt, Path(args.image), size=args.size)
    else:
        res = client.generate_image(args.prompt, size=args.size)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_bytes(res.image_bytes)
    print(
        f"OK model={res.model} protocol={res.protocol} "
        f"shape={res.image_bgr.shape[:2]} elapsed={res.elapsed_s:.1f}s -> {out_path}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
