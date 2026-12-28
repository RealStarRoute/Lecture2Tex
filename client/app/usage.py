# -*- coding: utf-8 -*-
"""本地 API 实际开销记账与用量看板取数。

直接记录通过客户端「设置」或流水线 api_config.json 发起的每一次云端 API 调用：
  - 高密度讲义流水线：OCR / 手绘图提取与精修 / 互证融合 / JSON→TeX 写稿（含命令行 run.sh）
  - 网页端直连功能：纯语音总结 / 有问必答 / 刷题出题 / AI 考点提取 / 考前速览 / 连接测试

仅使用 Python 标准库，无第三方依赖，可在 client/ 与 steps/ 任意子进程里安全直接调用。

计费优先级：
  1. 接口响应自带费用字段（usage.cost_cny / usage.cost / usage.total_cost）；
  2. 设置页自定义单价（config.json 的 llm.price_prompt / llm.price_completion，元/百万 token）
     匹配当前设置模型时优先覆盖内置价目表；
  3. 内置常见模型价目表（DeepSeek / GLM / Qwen / OpenAI 等，元/百万 token）；
  4. 未命中的模型若设置页填了自定义单价则回退使用自定义单价，否则仍完整记录 token（费用记为空）。
"""
from __future__ import annotations

import contextlib
import csv
import datetime as _dt
import io
import json
import os
import shutil
import sqlite3
import subprocess
import threading
import time
import urllib.parse
import uuid
from contextvars import ContextVar
from pathlib import Path
from typing import Any

_CLIENT_ROOT = Path(__file__).resolve().parent.parent
_CONFIG_PATH = Path(os.environ.get("JIXUE_CONFIG_DIR") or _CLIENT_ROOT) / "config.json"
_BJ_TZ = _dt.timezone(_dt.timedelta(hours=8))
_BJ_OFFSET = 8 * 3600

_UNLABELED_JOB = "（未标注视频）"
_UNLABELED_STAGE = "（未标注阶段）"
_LABEL_MAX = 120

PRICE_NOTE = (
    "优先采用接口返回的实际费用；若接口仅返回 token，则按「设置页自定义单价 > 内置模型参考价（元/百万 token）」计算。"
    "可在右上角「设置」中填写你的实际输入/输出单价。"
)

_QINIU_GLM54 = "z-ai/glm-5.4"
_QINIU_GLM54_NAMES = (_QINIU_GLM54, "glm-5.4")

# 元 / 百万 token。DeepSeek 含北京工作日高峰（9–12, 14–18）/ 闲时半价；其余按常见公开挂牌参考价。
DEFAULT_PRICES: dict[str, dict[str, dict[str, float]]] = {
    "DeepSeek-V4.1-Flash": {
        "peak": {"prompt": 2.0, "cached_prompt": 0.04, "completion": 8.0},
        "offpeak": {"prompt": 1.0, "cached_prompt": 0.02, "completion": 4.0},
    },
    "DeepSeek-V4-Pro": {
        "peak": {"prompt": 9.0, "cached_prompt": 0.30, "completion": 27.0},
        "offpeak": {"prompt": 4.5, "cached_prompt": 0.15, "completion": 13.5},
    },
    "deepseek-chat": {
        "flat": {"prompt": 2.0, "cached_prompt": 0.20, "completion": 3.0},
    },
    "deepseek-reasoner": {
        "flat": {"prompt": 4.0, "cached_prompt": 1.00, "completion": 16.0},
    },
    "GLM-4.6V": {
        "flat": {"prompt": 2.0, "cached_prompt": 0.40, "completion": 6.0},
    },
    "GLM-4V": {
        "flat": {"prompt": 5.0, "cached_prompt": 1.00, "completion": 5.0},
    },
    "GLM-4V-Flash": {
        "flat": {"prompt": 0.0, "cached_prompt": 0.0, "completion": 0.0},
    },
    "GLM-4.6": {
        "flat": {"prompt": 2.0, "cached_prompt": 0.40, "completion": 8.0},
    },
    "GLM-4-Plus": {
        "flat": {"prompt": 5.0, "cached_prompt": 1.00, "completion": 5.0},
    },
    "GLM-4-Flash": {
        "flat": {"prompt": 0.1, "cached_prompt": 0.02, "completion": 0.1},
    },
    "GLM-5.3-Flash": {
        "flat": {"prompt": 0.5, "cached_prompt": 0.10, "completion": 2.0},
    },
    # 七牛按量刊例价 https://www.qiniu.com/ai/model/z-ai/glm-5.4
    _QINIU_GLM54: {
        "flat": {"prompt": 8.0, "cached_prompt": 2.0, "completion": 28.0},
    },
    "qwen-plus": {
        "flat": {"prompt": 0.8, "cached_prompt": 0.20, "completion": 2.0},
    },
    "qwen-max": {
        "flat": {"prompt": 2.4, "cached_prompt": 0.60, "completion": 9.6},
    },
    "qwen-turbo": {
        "flat": {"prompt": 0.3, "cached_prompt": 0.08, "completion": 0.6},
    },
    "qwen-vl-max": {
        "flat": {"prompt": 3.0, "cached_prompt": 0.75, "completion": 9.0},
    },
    "gpt-4o-mini": {
        "flat": {"prompt": 1.08, "cached_prompt": 0.54, "completion": 4.32},
    },
    "gpt-4o": {
        "flat": {"prompt": 18.0, "cached_prompt": 9.0, "completion": 72.0},
    },
    "gpt-4.1-mini": {
        "flat": {"prompt": 2.88, "cached_prompt": 0.72, "completion": 11.52},
    },
    "gpt-4.1": {
        "flat": {"prompt": 14.4, "cached_prompt": 3.6, "completion": 57.6},
    },
}

DEFAULT_ALIASES: dict[str, str] = {
    "deepseek-flash": "DeepSeek-V4.1-Flash",
    "deepseek-v4.1-flash": "DeepSeek-V4.1-Flash",
    "deepseek-v4.1-flash-1214": "DeepSeek-V4.1-Flash",
    "deepseek/deepseek-v4.1-flash-1214": "DeepSeek-V4.1-Flash",
    "deepseek-v4.1-flash-1017": "DeepSeek-V4.1-Flash",
    "deepseek-v4-flash": "DeepSeek-V4.1-Flash",
    "deepseek-v4-flash-vision-exp": "DeepSeek-V4.1-Flash",
    "deepseek-v4.1": "DeepSeek-V4.1-Flash",
    "deepseek-v4-pro": "DeepSeek-V4-Pro",
    "deepseek-v3": "deepseek-chat",
    "deepseek-v3.2": "deepseek-chat",
    "deepseek-v3-0324": "deepseek-chat",
    "deepseek-r1": "deepseek-reasoner",
    "glm-4.6v": "GLM-4.6V",
    "glm-4.5v": "GLM-4.6V",
    "glm-4v": "GLM-4V",
    "glm-4v-plus": "GLM-4V",
    "glm-4v-flash": "GLM-4V-Flash",
    "glm-4.6": "GLM-4.6",
    "glm-4.5": "GLM-4.6",
    "glm-4-plus": "GLM-4-Plus",
    "glm-4-flash": "GLM-4-Flash",
    "glm-4.5-flash": "GLM-4-Flash",
    "glm-5.3-flash": "GLM-5.3-Flash",
    "glm-5-flash": "GLM-5.3-Flash",
    "glm-4.7-flash": "GLM-5.3-Flash",
    "qwen3-max": "qwen-max",
    "qwen-vl-plus": "qwen-vl-max",
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS api_usage (
  id                INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at        REAL NOT NULL,
  base_url          TEXT NOT NULL DEFAULT '',
  model             TEXT NOT NULL DEFAULT '',
  tier              TEXT NOT NULL DEFAULT '',
  price_source      TEXT NOT NULL DEFAULT '',
  job               TEXT NOT NULL DEFAULT '',
  stage             TEXT NOT NULL DEFAULT '',
  prompt_tokens     INTEGER NOT NULL DEFAULT 0,
  completion_tokens INTEGER NOT NULL DEFAULT 0,
  cached_tokens     INTEGER NOT NULL DEFAULT 0,
  cost_cny          REAL,
  latency_ms        INTEGER,
  status            TEXT NOT NULL DEFAULT 'ok',
  http_status       INTEGER,
  error             TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_api_usage_time ON api_usage(created_at);
CREATE INDEX IF NOT EXISTS idx_api_usage_job ON api_usage(job);
CREATE INDEX IF NOT EXISTS idx_api_usage_stage ON api_usage(stage);
CREATE TABLE IF NOT EXISTS sync_meta (
  key   TEXT PRIMARY KEY,
  value TEXT NOT NULL
);
"""

_DUMMY_LOCAL_KEYS = frozenset({
    "local", "none", "null", "ollama", "lm-studio", "lmstudio",
    "no-key", "nokey", "empty", "dummy", "sk-no-key-required",
})
_BILLABLE_PRED = "(status='ok' OR prompt_tokens > 0 OR completion_tokens > 0 OR COALESCE(cost_cny, 0) > 0)"
_WSL_SYNC_LOCK = threading.Lock()
_WSL_SYNC_LAST_CHECK = 0.0
_WSL_SYNC_COOLDOWN_S = 10.0


# ------------------------------------------------------------------ 路径与库 --
def db_path() -> Path:
    """用量数据库路径：统一放在 data/.lecture2tex/usage.sqlite3，环境变量可覆盖。"""
    env = (os.environ.get("LECTURE_USAGE_DB") or os.environ.get("WEBUI_USAGE_DB") or "").strip()
    if env:
        return Path(env).expanduser()
    qdb = os.environ.get("WEBUI_QUEUE_DB", "").strip()
    if qdb:
        return Path(qdb).expanduser().parent / "usage.sqlite3"
    from . import config as cfgmod
    return cfgmod.db_dir() / "usage.sqlite3"


def connect() -> sqlite3.Connection:
    p = db_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p), timeout=15.0)
    conn.row_factory = sqlite3.Row
    if str(p).startswith("\\\\"):
        conn.execute("PRAGMA journal_mode=DELETE")
    else:
        try:
            conn.execute("PRAGMA journal_mode=WAL")
        except sqlite3.OperationalError:
            conn.execute("PRAGMA journal_mode=DELETE")
    conn.execute("PRAGMA synchronous=NORMAL")
    conn.execute("PRAGMA busy_timeout=15000")
    conn.executescript(_SCHEMA)
    def has_count():
        return any(r[1] == "call_count" for r in conn.execute("PRAGMA main.table_info(api_usage)"))
    if not has_count():
        try:
            conn.execute("ALTER TABLE api_usage ADD COLUMN call_count INTEGER NOT NULL DEFAULT 1")
        except sqlite3.OperationalError:
            if not has_count():
                raise
    return conn


@contextlib.contextmanager
def _db():
    conn = connect()
    try:
        yield conn
        conn.commit()
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


# ------------------------------------------------------------------ 配置与定价 --
def _load_client_config() -> dict[str, Any]:
    try:
        if _CONFIG_PATH.is_file():
            data = json.loads(_CONFIG_PATH.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                return data
    except Exception:
        pass
    return {}


def _opt_float(val: Any) -> float | None:
    if val is None or val == "":
        return None
    try:
        f = float(val)
    except (TypeError, ValueError):
        return None
    return f if f >= 0 else None


def is_local_url(base_url: str) -> bool:
    host = (urllib.parse.urlparse(base_url or "").hostname or "").lower()
    return host in ("127.0.0.1", "localhost", "::1")


def is_real_api_key(key: str | None) -> bool:
    """判断是否为有效云端/代理密钥（排除空串及 ollama/local/no-key 等本地占位符）。"""
    s = str(key or "").strip()
    if len(s) < 6 or not (s.isascii() and s.isprintable()):
        return False
    return s.lower() not in _DUMMY_LOCAL_KEYS


def should_skip_local(
    base_url: str,
    *,
    has_api_key: bool = False,
    allow_local: bool = False,
) -> bool:
    """本机回环端点默认跳过（本地免费 llama-server），但带真实 API Key 的本地反代照常记账。"""
    if not base_url or not is_local_url(base_url):
        return False
    if allow_local or has_api_key or os.environ.get("LECTURE_USAGE_RECORD_LOCAL") == "1":
        return False
    return True


def is_peak(ts: float | None = None) -> bool:
    """北京时间工作日 09:00-11:59、14:00-17:59 为高峰，其余为闲时。"""
    t = time.gmtime((time.time() if ts is None else ts) + _BJ_OFFSET)
    return t.tm_wday < 5 and (9 <= t.tm_hour < 12 or 14 <= t.tm_hour < 18)


def tokens_of(usage: dict | None) -> tuple[int, int, int]:
    """提取 (prompt_tokens, completion_tokens, cached_tokens)，兼容 OpenAI 与 DeepSeek 字段。"""
    if not isinstance(usage, dict):
        return 0, 0, 0

    def _int(v: Any) -> int:
        try:
            return max(0, int(v or 0))
        except (TypeError, ValueError):
            return 0

    prompt = _int(usage.get("prompt_tokens") if usage.get("prompt_tokens") is not None else usage.get("input_tokens"))
    completion = _int(
        usage.get("completion_tokens") if usage.get("completion_tokens") is not None else usage.get("output_tokens")
    )
    details = usage.get("prompt_tokens_details")
    if not isinstance(details, dict) or details.get("cached_tokens") is None:
        details = usage.get("input_tokens_details")
    cached = _int(
        usage.get("prompt_cache_hit_tokens")
        if usage.get("prompt_cache_hit_tokens") is not None
        else (details.get("cached_tokens") if isinstance(details, dict) else 0)
    )
    return prompt, completion, min(cached, prompt)


def _reported_cost(usage: dict | None) -> float | None:
    """若上游 API 直接在 usage 中返回了费用金额字段，直接采用。"""
    if not isinstance(usage, dict):
        return None
    for key in ("cost_cny", "cost", "total_cost"):
        val = _opt_float(usage.get(key))
        if val is not None:
            return round(val, 6)
    return None


def _all_prices(cfg: dict[str, Any]) -> dict[str, dict]:
    out: dict[str, dict] = {k: dict(v) for k, v in DEFAULT_PRICES.items()}
    custom = (cfg.get("usage") or {}).get("prices")
    if isinstance(custom, dict):
        for name, entry in custom.items():
            if isinstance(entry, dict):
                out[str(name)] = entry
    return out


def resolve_builtin_model(model: str, cfg: dict[str, Any] | None = None) -> tuple[str | None, dict | None]:
    """将模型名匹配到价目表规范名（忽略大小写，支持别名与版本后缀前缀匹配）。"""
    raw = (model or "").strip()
    if not raw:
        return None, None
    tbl = _all_prices(cfg if cfg is not None else _load_client_config())
    lower = raw.lower()
    exact = {k.lower(): k for k in tbl}
    if lower in exact:
        canon = exact[lower]
        return canon, tbl[canon]
    if lower in _QINIU_GLM54_NAMES:
        return _QINIU_GLM54, tbl[_QINIU_GLM54]
    if lower in DEFAULT_ALIASES and DEFAULT_ALIASES[lower] in tbl:
        canon = DEFAULT_ALIASES[lower]
        return canon, tbl[canon]
    # 去掉前缀路径（如 provider/model）再试一次
    if "/" in lower:
        tail = lower.rsplit("/", 1)[-1]
        if tail in exact:
            canon = exact[tail]
            return canon, tbl[canon]
        if tail in DEFAULT_ALIASES and DEFAULT_ALIASES[tail] in tbl:
            canon = DEFAULT_ALIASES[tail]
            return canon, tbl[canon]
    # 前缀匹配（如 deepseek-v4.1-flash-20261101）
    for key_l in sorted(exact, key=len, reverse=True):
        if key_l == _QINIU_GLM54:  # 未核价的 Flash、Turbo 等不同型号不可套用旗舰版单价。
            continue
        if lower.startswith(key_l + "-") or lower.startswith(key_l + ":"):
            canon = exact[key_l]
            return canon, tbl[canon]
    return None, None


def _settings_custom_rates(cfg: dict[str, Any]) -> tuple[str, dict[str, float] | None]:
    """读取设置页 llm.price_prompt / llm.price_completion（元/百万 token）。"""
    llm = cfg.get("llm") or {}
    model = str(llm.get("model") or "").strip()
    p_in = _opt_float(llm.get("price_prompt"))
    p_out = _opt_float(llm.get("price_completion"))
    if p_in is None and p_out is None:
        return model, None
    prompt_rate = p_in if p_in is not None else 0.0
    comp_rate = p_out if p_out is not None else 0.0
    p_cached = _opt_float(llm.get("price_cached_prompt"))
    cached_rate = p_cached if p_cached is not None else round(prompt_rate * 0.1, 6)
    return model, {"prompt": prompt_rate, "cached_prompt": cached_rate, "completion": comp_rate}


def _calc_from_rates(prompt: int, completion: int, cached: int, rates: dict[str, float]) -> float:
    miss = max(0, prompt - cached)
    p_rate = float(rates.get("prompt") or 0.0)
    c_rate = float(rates.get("cached_prompt") if rates.get("cached_prompt") is not None else p_rate)
    o_rate = float(rates.get("completion") or 0.0)
    return round((miss * p_rate + cached * c_rate + completion * o_rate) / 1_000_000.0, 6)


def gateway_estimate(model, usage, ts=None):
    """七牛参考价，按实际请求类型计费。缺少计量信息时保持未定价。"""
    prompt, completion, cached = tokens_of(usage)
    if model == "kling-v2-1":
        return 0.20  # 当前重绘接口固定一张图生图
    if not (prompt or completion):
        return None
    if model in ("deepseek/deepseek-v4.1-flash-1017", "deepseek/deepseek-v4.1-flash-1214", "deepseek-v4.1-flash-1214"):
        rates = DEFAULT_PRICES["DeepSeek-V4.1-Flash"]["peak" if is_peak(ts) else "offpeak"]
    elif (model or "").strip().lower() in _QINIU_GLM54_NAMES:
        rates = DEFAULT_PRICES[_QINIU_GLM54]["flat"]
    elif model == "qwen/qwen3.5-plus":
        p, c, o = ((0.8, 0.16, 4.8) if prompt <= 128000 else
                   (2, 0.4, 12) if prompt <= 256000 else (4, 0.8, 24))
        rates = dict(prompt=p, cached_prompt=c, completion=o)
    elif model in ("qwen/qwen3.7-flash", "qwen3.7-flash"):
        # 七牛普通缓存价，按单次请求的总输入长度分档。未启用显式缓存。
        # https://www.qiniu.com/ai/model/qwen/qwen3.7-flash
        p, c, o = ((0.2, 0.04, 0.8) if prompt <= 32000 else
                   (0.6, 0.12, 2.4) if prompt <= 256000 else (1.2, 0.24, 4.8))
        rates = dict(prompt=p, cached_prompt=c, completion=o)
    else:
        return None
    return _calc_from_rates(prompt, completion, cached, rates)


def _historical_gateway_costs(conn):
    """只对已知的旧版纯文本任务估价，保留原始账本。"""
    conn.create_function("lecture_estimate", 4, lambda p, c, h, ts: gateway_estimate(
        "deepseek/deepseek-v4.1-flash-1017",
        dict(prompt_tokens=p, completion_tokens=c, prompt_cache_hit_tokens=h), ts))
    conn.execute("""
        CREATE TEMP VIEW api_usage AS
        WITH raw AS (SELECT *, cost_cny IS NULL AND (model IN ('deepseek/deepseek-v4.1-flash-1214','deepseek-v4.1-flash-1214') OR (model='lecture'
            AND base_url LIKE '%/api/model/v1%' AND (prompt_tokens>0 OR completion_tokens>0)
            AND stage IN ('真题热力图','真题考点统计','考前速查卡','纯语音总结'))) AND status='ok' AND (prompt_tokens>0 OR completion_tokens>0) AS legacy
            FROM main.api_usage)
        SELECT id, created_at, base_url, model, tier, job, stage, prompt_tokens, completion_tokens, call_count,
            cached_tokens, latency_ms, status, http_status, error,
            CASE WHEN legacy THEN 'gateway_estimate' ELSE price_source END AS price_source,
            CASE WHEN legacy THEN lecture_estimate(prompt_tokens,completion_tokens,cached_tokens,created_at)
                 ELSE cost_cny END AS cost_cny FROM raw
    """)


def estimate(
    model: str,
    usage: dict | None,
    ts: float | None = None,
    *,
    cfg: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """按优先级估算一次调用的费用（元）。"""
    prompt, completion, cached = tokens_of(usage)
    reported = _reported_cost(usage)
    if reported is not None:
        return {
            "model": (model or "").strip(),
            "tier": "api",
            "price_source": "api",
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "cached_tokens": cached,
            "cost_cny": reported,
        }

    estimated = _opt_float(usage.get("estimated_cost_cny")) if isinstance(usage, dict) else None
    if estimated is not None and estimated >= 0:
        return dict(model=model, tier="gateway", price_source="gateway_estimate",
                    prompt_tokens=prompt, completion_tokens=completion,
                    cached_tokens=cached, cost_cny=round(estimated, 6))
    loaded = cfg if cfg is not None else _load_client_config()
    raw_model = (model or "").strip()
    if raw_model.lower() in _QINIU_GLM54_NAMES and not (prompt or completion):
        # 网关缺失用量时保留未报价状态，避免把未知支出展示为免费调用。
        return dict(model=raw_model, tier="", price_source="unknown", prompt_tokens=0,
                    completion_tokens=0, cached_tokens=0, cost_cny=None)
    cfg_model, custom_rates = _settings_custom_rates(loaded)

    # 1) 设置页填写了自定义单价且匹配当前设置模型 → 优先覆盖内置价目表
    if custom_rates is not None and cfg_model and raw_model.lower() == cfg_model.lower():
        return {
            "model": raw_model,
            "tier": "custom",
            "price_source": "custom",
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "cached_tokens": cached,
            "cost_cny": _calc_from_rates(prompt, completion, cached, custom_rates),
        }

    # 2) 内置/配置模型价目表
    canon, entry = resolve_builtin_model(raw_model, loaded)
    if entry is not None:
        if "peak" in entry and "offpeak" in entry:
            tier = "peak" if is_peak(ts) else "offpeak"
            rates = entry[tier]
        elif "flat" in entry and isinstance(entry["flat"], dict):
            tier = "flat"
            rates = entry["flat"]
        else:
            tier = "flat"
            rates = entry
        return {
            "model": canon or raw_model,
            "tier": tier,
            "price_source": "builtin",
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "cached_tokens": cached,
            "cost_cny": _calc_from_rates(prompt, completion, cached, rates),
        }

    # 3) 未在内置表中的模型，若设置页填了自定义单价，作为兜底单价使用
    if custom_rates is not None:
        return {
            "model": raw_model,
            "tier": "custom",
            "price_source": "custom",
            "prompt_tokens": prompt,
            "completion_tokens": completion,
            "cached_tokens": cached,
            "cost_cny": _calc_from_rates(prompt, completion, cached, custom_rates),
        }

    return {
        "model": raw_model,
        "tier": "",
        "price_source": "unknown",
        "prompt_tokens": prompt,
        "completion_tokens": completion,
        "cached_tokens": cached,
        "cost_cny": None,
    }


# ------------------------------------------------------------------ 写入记账 --
_job_capture: ContextVar[tuple[str, list[dict]] | None] = ContextVar("usage_job", default=None)


@contextlib.contextmanager
def capture_job(job: str):
    """收集本任务在宿主进程内的调用，收据复用同一份计价结果，不重复入库。"""
    rows = []
    token = _job_capture.set((job, rows))
    try:
        yield rows
    finally:
        _job_capture.reset(token)


def _clean_label(raw: str | None, fallback: str) -> str:
    s = " ".join(str(raw or "").split()).strip()
    return s[:_LABEL_MAX] if s else fallback


def record(
    *,
    base_url: str = "",
    model: str = "",
    usage: dict | None = None,
    job: str = "",
    stage: str = "",
    latency_ms: int | None = None,
    status: str = "ok",
    http_status: int | None = 200,
    error: str = "",
    created_at: float | None = None,
    allow_local: bool = False,
    has_api_key: bool = False,
) -> dict[str, Any] | None:
    """记录一次直连云端（或带密钥本地反代）API 调用。永不抛异常影响主业务流程。"""
    if should_skip_local(base_url, has_api_key=has_api_key, allow_local=allow_local):
        return None
    ts = time.time() if created_at is None else float(created_at)
    capture = _job_capture.get()
    if capture is not None:
        job = capture[0]
    job_label = _clean_label(job or os.environ.get("LECTURE_API_JOB"), _UNLABELED_JOB)
    stage_label = _clean_label(stage or os.environ.get("LECTURE_API_STAGE"), _UNLABELED_STAGE)

    p_tok, c_tok, _ = tokens_of(usage)
    has_billable_usage = (p_tok > 0 or c_tok > 0 or _reported_cost(usage) is not None)
    if status == "ok" or has_billable_usage or (isinstance(usage, dict) and usage.get("estimated_cost_cny") is not None):
        est = estimate(model, usage, ts)
        rec_model = est["model"] or (model or "").strip()
        tier = est["tier"]
        price_source = est["price_source"]
        prompt_tok = est["prompt_tokens"]
        comp_tok = est["completion_tokens"]
        cached_tok = est["cached_tokens"]
        cost_cny = est["cost_cny"]
    else:
        rec_model = (model or "").strip()
        tier = ""
        price_source = ""
        prompt_tok, comp_tok, cached_tok = tokens_of(usage)
        cost_cny = None

    count = usage.get("call_count") if isinstance(usage, dict) else None
    row = {
        "created_at": ts,
        "base_url": str(base_url or "").strip()[:240],
        "model": rec_model[:120],
        "tier": tier,
        "price_source": price_source,
        "job": job_label,
        "stage": stage_label,
        "prompt_tokens": prompt_tok,
        "completion_tokens": comp_tok,
        "cached_tokens": cached_tok,
        "cost_cny": cost_cny,
        "latency_ms": int(latency_ms) if latency_ms is not None else None,
        "status": status,
        "http_status": int(http_status) if http_status is not None else None,
        "error": str(error or "")[:300],
        "call_count": count if isinstance(count, int) and 1 <= count <= 1000000 else 1,
    }
    if capture is not None:
        # 即便看板数据库暂不可写，也保留已发生的费用。
        capture[1].append(row)
    try:
        with _db() as conn:
            conn.execute(
                "INSERT INTO api_usage (created_at, base_url, model, tier, price_source, job, stage,"
                " prompt_tokens, completion_tokens, cached_tokens, cost_cny, latency_ms, status, http_status, error, call_count)"
                " VALUES (:created_at, :base_url, :model, :tier, :price_source, :job, :stage,"
                " :prompt_tokens, :completion_tokens, :cached_tokens, :cost_cny, :latency_ms, :status, :http_status, :error, :call_count)",
                row,
            )
    except Exception:
        return None
    return row


# Windows 和 Mac 的桌面程序都包含本模块。Mac 的 eval 脚本则在单独展开的引擎里。
def is_generation_receipt(doc) -> bool:
    """兼容未记录 token 的旧收据，拒绝缺失或无法对账的阶段数据。"""
    if not isinstance(doc, dict) or not doc.get("job_id") or not isinstance(doc.get("stages"), dict):
        return False
    stages = doc["stages"].values()
    for unit in (doc, *stages):
        if not isinstance(unit, dict) or not isinstance(unit.get("estimated_cny"), (int, float)):
            return False
        if not all(isinstance(unit.get(key), int) for key in ("calls", "unpriced")):
            return False
    return all(doc[key] == round(sum(s[key] for s in stages), 6)
               for key in ("calls", "unpriced", "estimated_cny"))


def receipt_report(work: Path, receipt: dict) -> dict:
    """直接使用结算时的结果，不用当前价表对历史调用重新计费。"""
    def stats(unit):
        prompt = unit.get("prompt_tokens", 0)
        completion = unit.get("completion_tokens", 0)
        return dict(calls=unit["calls"], unpriced=unit["unpriced"], errors=unit.get("errors", 0),
                    prompt_tokens=prompt, completion_tokens=completion, total_tokens=prompt+completion,
                    cached_tokens=unit.get("cached_tokens", 0),
                    missing_token_calls=unit.get("missing_token_calls",
                                                 unit["calls"] if "prompt_tokens" not in unit else 0))

    steps = [dict(step=name, label=name, model=" / ".join(unit.get("models", [])) or "未标注",
                  estimated_tokens=False, cost_cny=unit["estimated_cny"], **stats(unit))
             for name, unit in receipt["stages"].items()]
    return dict(schema_version=2, source="generation_usage", job_id=receipt["job_id"],
                lecture=str(work.resolve()), generated_at=_dt.datetime.now().isoformat(timespec="seconds"),
                steps=steps, totals=dict(estimated_cost_cny=receipt["estimated_cny"], **stats(receipt)))


def receipt_summary(report: dict) -> str:
    t = report["totals"]
    price = (f"已报价估算 ¥{t['estimated_cost_cny']:.6f}，另有 {t['unpriced']} 次未报价"
             if not t["calls"] or t["unpriced"] < t["calls"] else f"全部 {t['unpriced']} 次未报价")
    return (f"本任务累计 {t['calls']} 次调用，含 {t['errors']} 次失败，"
            f"{price}。"
            f"已记录 {t['total_tokens']:,} tokens，输入 {t['prompt_tokens']:,}（含缓存 {t['cached_tokens']:,}），"
            f"输出 {t['completion_tokens']:,}，{t['missing_token_calls']} 次无 token 明细。")


def receipt_markdown(report: dict) -> str:
    lines = ["# 本次讲义生成费用", "", f"- 队列任务 `{report['job_id']}`",
             f"- 收据 `logs/generation_usage.json`，汇总于 {report['generated_at']}",
             "- " + receipt_summary(report), "",
             "| 阶段 | 模型 | 调用 | 失败 | 输入 | 其中缓存 | 输出 | 未报价 | 已报价估算 |",
             "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |"]
    for item in report["steps"]:
        name = item["label"].replace("|", r"\|")
        model = item["model"].replace("|", r"\|")
        price = "未报价" if item["calls"] == item["unpriced"] else f"¥{item['cost_cny']:.6f}"
        lines.append(f"| {name} | {model} | {item['calls']} | {item['errors']} | "
                     f"{item['prompt_tokens']:,} | {item['cached_tokens']:,} | {item['completion_tokens']:,} | "
                     f"{item['unpriced']} | {price} |")
    return "\n".join(lines) + "\n"


def write_receipt_reports(work: Path, report: dict) -> None:
    for path, text in (
        (work / "cost_report.json", json.dumps(report, ensure_ascii=False, indent=2)),
        (work / "cost_report.md", receipt_markdown(report)),
        (work / "logs/cost_report.log", receipt_summary(report) + "\n"),
    ):
        tmp = path.with_suffix("." + uuid.uuid4().hex + ".tmp")
        try:
            tmp.write_text(text, "utf8")
            tmp.replace(path)
        finally:
            tmp.unlink(missing_ok=True)


# ------------------------------------------------------------------ 看板聚合 --
def _bj_dt(ts: float) -> _dt.datetime:
    return _dt.datetime.fromtimestamp(float(ts), tz=_BJ_TZ)


def _bj_iso(ts: float | None) -> str:
    return _bj_dt(ts).strftime("%Y-%m-%d %H:%M:%S") if ts else ""


def _stage_group(stage: str) -> str:
    """「3/7 板级 OCR · 首轮（给 ASR 当上下文）」→「3/7 板级 OCR」；「纯语音总结 · 分块摘要」→「纯语音总结」。"""
    if not stage or stage == _UNLABELED_STAGE:
        return _UNLABELED_STAGE
    return stage.split(" · ")[0].split("（")[0].strip() or stage


def _week_bounds(d: _dt.date) -> tuple[str, _dt.date, _dt.date, str]:
    iso_year, iso_week, _ = d.isocalendar()
    monday = d - _dt.timedelta(days=d.weekday())
    sunday = monday + _dt.timedelta(days=6)
    key = f"{iso_year}-W{iso_week:02d}"
    label = f"{monday.strftime('%m-%d')}~{sunday.strftime('%m-%d')}"
    return key, monday, sunday, label


def _empty_bucket(key: str, label: str, extra: dict | None = None) -> dict[str, Any]:
    out: dict[str, Any] = {
        "key": key,
        "label": label,
        "requests": 0,
        "unpriced_ok": 0,
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cached_tokens": 0,
        "cost_cny": 0.0,
    }
    if extra:
        out.update(extra)
    return out


def _add_bucket(bucket: dict[str, Any], row: sqlite3.Row) -> None:
    bucket["requests"] += row["call_count"]
    bucket["unpriced_ok"] += row["call_count"] if row["cost_cny"] is None else 0
    bucket["prompt_tokens"] += int(row["prompt_tokens"] or 0)
    bucket["completion_tokens"] += int(row["completion_tokens"] or 0)
    bucket["cached_tokens"] += int(row["cached_tokens"] or 0)
    bucket["cost_cny"] = round(bucket["cost_cny"] + float(row["cost_cny"] or 0.0), 6)


def _period_totals(conn: sqlite3.Connection, now_ts: float | None = None) -> dict[str, dict[str, Any]]:
    """计算顶部 4 张汇总卡：累计合计 / 本月 / 本周 / 今日（北京时间自然日/自然周/自然月）。"""
    now_dt = _bj_dt(time.time() if now_ts is None else now_ts)
    today_start = _dt.datetime(now_dt.year, now_dt.month, now_dt.day, tzinfo=_BJ_TZ)
    week_key, monday, sunday, week_label = _week_bounds(now_dt.date())
    week_start = _dt.datetime(monday.year, monday.month, monday.day, tzinfo=_BJ_TZ)
    month_start = _dt.datetime(now_dt.year, now_dt.month, 1, tzinfo=_BJ_TZ)

    def _agg(since_ts: float | None, label: str) -> dict[str, Any]:
        cols = (
            "SELECT COALESCE(SUM(call_count), 0) AS requests,"
            f" SUM(CASE WHEN {_BILLABLE_PRED} AND cost_cny IS NULL THEN call_count ELSE 0 END) AS unpriced_ok,"
            " SUM(CASE WHEN status='ok' THEN call_count ELSE 0 END) AS ok,"
            f" COALESCE(SUM(CASE WHEN {_BILLABLE_PRED} THEN prompt_tokens ELSE 0 END), 0) AS prompt_tokens,"
            f" COALESCE(SUM(CASE WHEN {_BILLABLE_PRED} THEN completion_tokens ELSE 0 END), 0) AS completion_tokens,"
            f" COALESCE(SUM(CASE WHEN {_BILLABLE_PRED} THEN cached_tokens ELSE 0 END), 0) AS cached_tokens,"
            f" COALESCE(SUM(CASE WHEN {_BILLABLE_PRED} THEN COALESCE(cost_cny, 0) ELSE 0 END), 0) AS cost_cny"
            " FROM api_usage"
        )
        if since_ts is None:
            r = conn.execute(cols).fetchone()
        else:
            r = conn.execute(cols + " WHERE created_at >= ?", (since_ts,)).fetchone()
        return {
            "label": label,
            "unpriced_ok": int(r["unpriced_ok"] or 0),
            "requests": int(r["requests"] or 0),
            "ok": int(r["ok"] or 0),
            "prompt_tokens": int(r["prompt_tokens"] or 0),
            "completion_tokens": int(r["completion_tokens"] or 0),
            "cached_tokens": int(r["cached_tokens"] or 0),
            "cost_cny": round(float(r["cost_cny"] or 0.0), 6),
        }

    return {
        "all_time": _agg(None, "全部时间"),
        "month": _agg(month_start.timestamp(), now_dt.strftime("%Y-%m")),
        "week": _agg(week_start.timestamp(), week_label),
        "today": _agg(today_start.timestamp(), now_dt.strftime("%Y-%m-%d")),
    }


def _scope(days: Any, now_ts: float | None = None) -> tuple[str, list]:
    try:
        span = int(days) if days not in (None, "", "all") else 0
    except (TypeError, ValueError):
        span = 0
    if span > 0:
        now = time.time() if now_ts is None else float(now_ts)
        return " WHERE created_at >= ?", [now - span * 86400]
    return " WHERE 1=1", []


def _fetch_wsl_usage_rows(after_id: int, distro: str | None = None, limit: int = 1000) -> list[dict[str, Any]]:
    """以只读方式从 WSL 默认 usage.sqlite3 拉取 id > after_id 的记录（安全避开跨盘 WAL 锁）。"""
    if not shutil.which("wsl.exe"):
        return []
    d = (distro or os.environ.get("LECTURE_PIPELINE_WSL_DISTRO") or "").strip()
    prefix = ["wsl.exe", *(["-d", d] if d else []), "--exec"]
    script = (
        "import json, pathlib, sqlite3, sys; "
        "p = pathlib.Path.home() / 'lecture2tex-webui' / 'usage.sqlite3'; "
        "after = int(sys.argv[1]); lim = int(sys.argv[2]); "
        "p.is_file() or (print('[]'), sys.exit(0)); "
        "c = sqlite3.connect(f'file:{p}?mode=ro', uri=True, timeout=2.0); "
        "c.row_factory = sqlite3.Row; "
        "count = 'call_count' if any(r[1]=='call_count' for r in c.execute('PRAGMA table_info(api_usage)')) else '1 AS call_count'; "
        "rows = [dict(r) for r in c.execute("
        "'SELECT id, created_at, base_url, model, tier, price_source, job, stage, "
        "prompt_tokens, completion_tokens, cached_tokens, cost_cny, latency_ms, "
        "status, http_status, error, ' + count + ' FROM api_usage WHERE id > ? ORDER BY id ASC LIMIT ?', "
        "(after, lim))]; "
        "c.close(); "
        "print(json.dumps(rows, ensure_ascii=False))"
    )
    try:
        res = subprocess.run(
            [*prefix, "python3", "-c", script, str(int(after_id)), str(int(limit))],
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            timeout=3.5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        if res.returncode != 0 or not res.stdout.strip():
            return []
        data = json.loads(res.stdout.strip())
        return data if isinstance(data, list) else []
    except Exception:
        return []


def sync_from_wsl(*, force: bool = False, distro: str | None = None) -> int:
    """在 Windows 上将 WSL 命令行手工 ./run.sh 写入的用量增量同步到 Windows 看板库。"""
    global _WSL_SYNC_LAST_CHECK
    if os.environ.get("LECTURE_USAGE_SYNC_WSL") == "0":
        return 0
    if not force:
        if os.name == "nt" and not os.environ.get("LECTURE_USAGE_SYNC_WSL"):
            from .pipeline import native_windows_python
            if native_windows_python():
                return 0
        if os.name != "nt":
            return 0
        # 显式指定测试/隔离库时不自动拉取宿主机 WSL 历史
        if (os.environ.get("LECTURE_USAGE_DB") or os.environ.get("WEBUI_USAGE_DB") or "").strip():
            return 0
    now = time.monotonic()
    with _WSL_SYNC_LOCK:
        if not force and (now - _WSL_SYNC_LAST_CHECK) < _WSL_SYNC_COOLDOWN_S:
            return 0
        _WSL_SYNC_LAST_CHECK = now
        try:
            with _db() as conn:
                r = conn.execute("SELECT value FROM sync_meta WHERE key='wsl_last_id'").fetchone()
                last_id = int(r["value"]) if r else 0
        except Exception:
            return 0
        rows = _fetch_wsl_usage_rows(last_id, distro=distro)
        if not rows:
            return 0
        inserted = 0
        try:
            with _db() as conn:
                # 拉取期间另一客户端进程可能已同步该批。写锁内复核游标，避免重复入账或回退。
                conn.execute("BEGIN IMMEDIATE")
                current = conn.execute("SELECT value FROM sync_meta WHERE key='wsl_last_id'").fetchone()
                last_id = max_id = max(last_id, int(current["value"]) if current else 0)
                imported = set()
                for item in rows:
                    try:
                        rid = int(item.get("id") or 0)
                    except (TypeError, ValueError):
                        continue
                    if rid <= last_id or rid in imported:
                        continue
                    imported.add(rid)
                    max_id = max(max_id, rid)
                    count = item.get("call_count")
                    conn.execute(
                        "INSERT INTO api_usage (created_at, base_url, model, tier, price_source, job, stage,"
                        " prompt_tokens, completion_tokens, cached_tokens, cost_cny, latency_ms, status, http_status, error, call_count)"
                        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                        (
                            float(item.get("created_at") or time.time()),
                            str(item.get("base_url") or "")[:240],
                            str(item.get("model") or "")[:120],
                            str(item.get("tier") or ""),
                            str(item.get("price_source") or ""),
                            str(item.get("job") or _UNLABELED_JOB)[:_LABEL_MAX],
                            str(item.get("stage") or _UNLABELED_STAGE)[:_LABEL_MAX],
                            int(item.get("prompt_tokens") or 0),
                            int(item.get("completion_tokens") or 0),
                            int(item.get("cached_tokens") or 0),
                            item.get("cost_cny"),
                            item.get("latency_ms"),
                            str(item.get("status") or "ok"),
                            item.get("http_status"),
                            str(item.get("error") or "")[:300],
                            count if type(count) is int and 1 <= count <= 1000000 else 1,
                        ),
                    )
                    inserted += 1
                if max_id > last_id:
                    conn.execute(
                        "INSERT INTO sync_meta (key, value) VALUES ('wsl_last_id', ?)"
                        " ON CONFLICT(key) DO UPDATE SET value=excluded.value",
                        (str(max_id),),
                    )
        except Exception:
            return 0
        return inserted


def overview(days: Any = None, limit: int = 50, *, now_ts: float | None = None) -> dict[str, Any]:
    """用量看板取数：合计 / 每天 / 每周 / 每月 / 各阶段 / 各视频 / 最近调用。"""
    sync_from_wsl()
    scope, args = _scope(days, now_ts=now_ts)
    ok_scope = f"{scope} AND {_BILLABLE_PRED}"
    conn = connect()
    try:
        _historical_gateway_costs(conn)
        t = conn.execute(
            "SELECT COALESCE(SUM(call_count), 0) AS requests,"
            " SUM(CASE WHEN status='ok' THEN call_count ELSE 0 END) AS ok,"
            " SUM(CASE WHEN status='error' THEN call_count ELSE 0 END) AS errors,"
            f" SUM(CASE WHEN {_BILLABLE_PRED} AND cost_cny IS NULL THEN call_count ELSE 0 END) AS unpriced_ok,"
            f" COALESCE(SUM(CASE WHEN {_BILLABLE_PRED} THEN prompt_tokens ELSE 0 END), 0) AS prompt_tokens,"
            f" COALESCE(SUM(CASE WHEN {_BILLABLE_PRED} THEN completion_tokens ELSE 0 END), 0) AS completion_tokens,"
            f" COALESCE(SUM(CASE WHEN {_BILLABLE_PRED} THEN cached_tokens ELSE 0 END), 0) AS cached_tokens,"
            f" COALESCE(SUM(CASE WHEN {_BILLABLE_PRED} THEN COALESCE(cost_cny, 0) ELSE 0 END), 0) AS cost_cny"
            f" FROM api_usage{scope}",
            args,
        ).fetchone()
        totals = {
            "requests": int(t["requests"] or 0),
            "ok": int(t["ok"] or 0),
            "errors": int(t["errors"] or 0),
            "unpriced_ok": int(t["unpriced_ok"] or 0),
            "prompt_tokens": int(t["prompt_tokens"] or 0),
            "completion_tokens": int(t["completion_tokens"] or 0),
            "cached_tokens": int(t["cached_tokens"] or 0),
            "cost_cny": round(float(t["cost_cny"] or 0.0), 6),
        }

        summary_cards = _period_totals(conn, now_ts=now_ts)

        # 按天 / 按周 / 按月（北京时间）
        days_map: dict[str, dict[str, Any]] = {}
        weeks_map: dict[str, dict[str, Any]] = {}
        months_map: dict[str, dict[str, Any]] = {}
        for r in conn.execute(
            f"SELECT created_at, call_count, prompt_tokens, completion_tokens, cached_tokens, cost_cny FROM api_usage{ok_scope} ORDER BY created_at",
            args,
        ):
            dt = _bj_dt(r["created_at"])
            d_key = dt.strftime("%Y-%m-%d")
            d_b = days_map.setdefault(d_key, _empty_bucket(d_key, dt.strftime("%m-%d"), {"day": d_key}))
            _add_bucket(d_b, r)

            w_key, monday, sunday, w_label = _week_bounds(dt.date())
            w_b = weeks_map.setdefault(
                w_key,
                _empty_bucket(
                    w_key,
                    w_label,
                    {"week": w_key, "start_day": monday.isoformat(), "end_day": sunday.isoformat()},
                ),
            )
            _add_bucket(w_b, r)

            m_key = dt.strftime("%Y-%m")
            m_b = months_map.setdefault(m_key, _empty_bucket(m_key, m_key, {"month": m_key}))
            _add_bucket(m_b, r)

        by_day = [days_map[k] for k in sorted(days_map)]
        by_week = [weeks_map[k] for k in sorted(weeks_map)]
        by_month = [months_map[k] for k in sorted(months_map)]

        # 各阶段费用
        stages: dict[str, dict[str, Any]] = {}
        for r in conn.execute(
            "SELECT stage, COALESCE(SUM(call_count), 0) AS requests,"
            " COALESCE(SUM(prompt_tokens),0) AS prompt_tokens,"
            " COALESCE(SUM(completion_tokens),0) AS completion_tokens,"
            " COALESCE(SUM(cached_tokens),0) AS cached_tokens,"
            " SUM(CASE WHEN cost_cny IS NULL THEN call_count ELSE 0 END) AS unpriced_ok, COALESCE(SUM(COALESCE(cost_cny, 0)),0) AS cost_cny"
            f" FROM api_usage{ok_scope} GROUP BY stage",
            args,
        ):
            name = _stage_group(r["stage"])
            row = stages.setdefault(
                name,
                {
                    "stage": name, "unpriced_ok": 0,
                    "requests": 0,
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "cached_tokens": 0,
                    "cost_cny": 0.0,
                },
            )
            for k in ("requests", "prompt_tokens", "completion_tokens", "cached_tokens", "unpriced_ok"):
                row[k] += int(r[k] or 0)
            row["cost_cny"] = round(row["cost_cny"] + float(r["cost_cny"] or 0.0), 6)
        by_stage = sorted(stages.values(), key=lambda x: (-x["cost_cny"], -x["requests"]))

        # 各视频费用
        videos: list[dict[str, Any]] = []
        for r in conn.execute(
            "SELECT job, COALESCE(SUM(call_count), 0) AS requests,"
            " COALESCE(SUM(prompt_tokens),0) AS prompt_tokens,"
            " COALESCE(SUM(completion_tokens),0) AS completion_tokens,"
            " COALESCE(SUM(cached_tokens),0) AS cached_tokens,"
            " SUM(CASE WHEN cost_cny IS NULL THEN call_count ELSE 0 END) AS unpriced_ok, COALESCE(SUM(COALESCE(cost_cny, 0)),0) AS cost_cny,"
            " COUNT(DISTINCT stage) AS stage_count,"
            " MIN(created_at) AS first_at, MAX(created_at) AS last_at"
            f" FROM api_usage{ok_scope} GROUP BY job ORDER BY last_at DESC LIMIT 300",
            args,
        ):
            d = dict(r)
            d["cost_cny"] = round(float(d["cost_cny"] or 0.0), 6)
            d["first_iso"] = _bj_iso(d.pop("first_at"))
            d["last_iso"] = _bj_iso(d.pop("last_at"))
            videos.append(d)

        # 最近调用
        recent: list[dict[str, Any]] = []
        lim = max(1, min(int(limit or 50), 500))
        for r in conn.execute(
            "SELECT id, created_at, model, tier, price_source, job, stage,"
            " prompt_tokens, completion_tokens, cached_tokens, cost_cny,"
            " latency_ms, status, http_status, error"
            f" FROM api_usage{scope} ORDER BY id DESC LIMIT ?",
            args + [lim],
        ):
            d = dict(r)
            d["created_iso"] = _bj_iso(d.pop("created_at"))
            recent.append(d)
    finally:
        conn.close()

    total_cost = totals["cost_cny"]
    total_reqs = totals["ok"]
    for s in by_stage:
        if total_cost > 0:
            s["share"] = round(s["cost_cny"] / total_cost, 4)
        elif total_reqs > 0:
            s["share"] = round(s["requests"] / total_reqs, 4)
        else:
            s["share"] = 0.0

    cfg = _load_client_config()
    cfg_model, custom_rates = _settings_custom_rates(cfg)
    return {
        "source": "direct",
        "days": days,
        "totals": totals,
        "summary_cards": summary_cards,
        "by_day": by_day,
        "by_week": by_week,
        "by_month": by_month,
        "by_stage": by_stage,
        "videos": videos,
        "recent": recent,
        "pricing": {
            "active_model": cfg_model,
            "custom_prompt": custom_rates["prompt"] if custom_rates else None,
            "custom_completion": custom_rates["completion"] if custom_rates else None,
            "note": PRICE_NOTE,
        },
    }


def export_csv(days: Any = None) -> str:
    """按视频汇总的用量表（CSV，Excel 可直接打开）。"""
    data = overview(days)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["视频 / 任务", "请求数", "输入 token", "其中缓存命中", "输出 token", "费用（元）", "阶段数", "首次调用", "最近调用"])
    for v in data["videos"]:
        w.writerow([
            v["job"],
            v["requests"],
            v["prompt_tokens"],
            v["cached_tokens"],
            v["completion_tokens"],
            f"{float(v['cost_cny']):.4f}",
            v["stage_count"],
            v["first_iso"],
            v["last_iso"],
        ])
    return "\ufeff" + buf.getvalue()


def dispatch_api(handler, method: str, path: str, q: dict) -> bool:
    """处理 /api/usage/* 接口。"""
    try:
        if path == "/api/usage/overview" and method == "GET":
            handler._json(overview(q.get("days"), q.get("limit")))
        elif path == "/api/usage/export.csv" and method == "GET":
            data = export_csv(q.get("days")).encode("utf-8")
            handler.send_response(200)
            handler.send_header("Content-Type", "text/csv; charset=utf-8")
            handler.send_header("Content-Length", str(len(data)))
            handler.send_header("Content-Disposition", "attachment; filename*=UTF-8''usage.csv")
            handler.end_headers()
            handler.wfile.write(data)
        else:
            handler._json({"error": "未知接口"}, 404)
    except ValueError as e:
        handler._json({"error": str(e)}, 400)
    return True


__all__ = [
    "DEFAULT_PRICES",
    "PRICE_NOTE",
    "db_path",
    "connect",
    "estimate",
    "record",
    "overview",
    "export_csv",
    "dispatch_api",
    "is_peak",
    "is_local_url",
    "is_real_api_key",
    "should_skip_local",
    "sync_from_wsl",
    "tokens_of",
]
