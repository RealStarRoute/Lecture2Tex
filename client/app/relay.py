# -*- coding: utf-8 -*-
"""统一 API 中转与配额：模型 Key 只留在 Server，按账号发中转 Key 和积分，按视频/阶段记费用。

客户端（桌面版，有 GPU）不配自己的模型 Key：把 base_url 指到本服务的 /v1、api_key 换成
这里发的中转 Key，OCR、互证、写稿的请求就都经过这里。本模块做四件事：

  1. 鉴权：Authorization: Bearer l2t_... → 查出归属账号（库里只存 Key 的 SHA-256）；
  2. 额度：按账号记积分余额，余额用完返回 402，不再转发；
  3. 转发：请求原样转给上游模型服务商，换成 Server 自己保存的 Key；
  4. 记账：按上游返回的 usage 折算费用（元）与积分，写进 SQLite，供「用量看板」汇总。

客户端可以带两个归属头（流水线会自动带），看板才能按「哪个视频、哪个阶段」出账：
  X-Lecture-Job:    视频或任务名
  X-Lecture-Stage:  流水线阶段

费用口径：内置价目表是 DeepSeek 官方挂牌价（分高峰/闲时），config.json 的 relay.prices 可按
供应商实际结算价覆盖；只有价目表里有的模型才会被转发，保证每一笔都能算出钱。
"""
from __future__ import annotations

import contextlib
import csv
import hashlib
import http.client
import io
import json
import os
import secrets
import sqlite3
import time
import traceback
import urllib.error
import urllib.request
import uuid
from pathlib import Path

from . import config as cfgmod
from . import store as storemod

KEY_PREFIX = "l2t_"
RELAY_PATHS = ("/v1/chat/completions", "/v1/models")
_JOB_HEADER, _STAGE_HEADER = "X-Lecture-Job", "X-Lecture-Stage"
_BJ_OFFSET = 8 * 3600            # 北京时间 = UTC+8：峰谷时段和看板的「天」都按它算
_UNLABELED_JOB, _UNLABELED_STAGE = "（未标注视频）", "（未标注阶段）"
_LABEL_MAX = 120
PRICE_NOTE = ("费用按 DeepSeek 官方挂牌价估算（北京时间工作日 9–12 点、14–18 点为高峰价，"
              "其余时段半价；法定节假日按工作日算）。供应商实际结算价可能不同，可在 config.json 的 "
              "relay.prices 里改成实际价格。")

# 上游模型 API 直连，绕过系统代理：代理软件掉线会让请求挂死（与 client/run.sh、05_refine/llm.py 一致）
_DIRECT = urllib.request.build_opener(urllib.request.ProxyHandler({}))

DEFAULTS: dict = {
    "credit_unit_cny": 0.01,     # 1 积分对应多少元
    "default_credits": 2000,     # 新账号第一次领 Key 时自动发放的积分
    "timeout_s": 900,            # 写稿一次可能要好几分钟
    "max_body_mb": 32,           # 带图请求（base64）的上限
    "upstream_base_url": "",     # 留空 → steps/03_ocr/api_config.json → DEEPSEEK_* 环境变量
    "upstream_api_key": "",
    "upstream_model": "",        # 留空 → 用价目表里的规范模型名
    "public_base_url": "",       # 给客户端看的接入地址；留空 → VIDSUM_PUBLIC_ORIGIN → 当前请求的 Host
    "admins": [],                # 可以给所有账号发额度的用户名
}

# 元 / 百万 token。来源：api-docs.deepseek.com/zh-cn/quick_start/pricing（2026-11-26 核对）
DEFAULT_PRICES: dict = {
    "DeepSeek-V4.1-Flash": {
        "peak": {"prompt": 2.0, "cached_prompt": 0.04, "completion": 8.0},
        "offpeak": {"prompt": 1.0, "cached_prompt": 0.02, "completion": 4.0},
    },
    "DeepSeek-V4-Pro": {
        "peak": {"prompt": 9.0, "cached_prompt": 0.30, "completion": 27.0},
        "offpeak": {"prompt": 4.5, "cached_prompt": 0.15, "completion": 13.5},
    },
}
# 同一个模型在服务商那里的不同叫法 → 价目表里的规范名
DEFAULT_ALIASES: dict = {
    "deepseek-flash": "DeepSeek-V4.1-Flash",
    "deepseek-v4.1-flash": "DeepSeek-V4.1-Flash",
    "deepseek-v4.1-flash-1017": "DeepSeek-V4.1-Flash",
    "deepseek-v4-flash": "DeepSeek-V4.1-Flash",
    "deepseek-v4-flash-vision-exp": "DeepSeek-V4.1-Flash",
    "deepseek-v4-pro": "DeepSeek-V4-Pro",
}

_SCHEMA = """
CREATE TABLE IF NOT EXISTS relay_keys (
  id          TEXT PRIMARY KEY,
  owner_id    TEXT NOT NULL,
  name        TEXT NOT NULL DEFAULT '',
  secret_hash TEXT NOT NULL UNIQUE,
  prefix      TEXT NOT NULL,
  created_at  REAL NOT NULL,
  last_used   REAL,
  revoked_at  REAL
);
CREATE INDEX IF NOT EXISTS idx_relay_keys_owner ON relay_keys(owner_id, revoked_at);
CREATE TABLE IF NOT EXISTS relay_quota (
  owner_id   TEXT PRIMARY KEY,
  granted    REAL NOT NULL DEFAULT 0,
  used       REAL NOT NULL DEFAULT 0,
  updated_at REAL
);
CREATE TABLE IF NOT EXISTS relay_usage (
  id                INTEGER PRIMARY KEY AUTOINCREMENT,
  owner_id          TEXT NOT NULL,
  key_id            TEXT NOT NULL DEFAULT '',
  created_at        REAL NOT NULL,
  model             TEXT NOT NULL DEFAULT '',
  tier              TEXT NOT NULL DEFAULT '',
  job               TEXT NOT NULL DEFAULT '',
  stage             TEXT NOT NULL DEFAULT '',
  prompt_tokens     INTEGER NOT NULL DEFAULT 0,
  completion_tokens INTEGER NOT NULL DEFAULT 0,
  cached_tokens     INTEGER NOT NULL DEFAULT 0,
  cost_cny          REAL,
  credits           REAL,
  latency_ms        INTEGER,
  status            TEXT NOT NULL,
  http_status       INTEGER,
  error             TEXT NOT NULL DEFAULT ''
);
CREATE INDEX IF NOT EXISTS idx_relay_usage_owner ON relay_usage(owner_id, created_at);
CREATE INDEX IF NOT EXISTS idx_relay_usage_time ON relay_usage(created_at);
CREATE INDEX IF NOT EXISTS idx_relay_usage_job ON relay_usage(owner_id, job);
"""


# ------------------------------------------------------------------ 配置 --
def settings() -> dict:
    """relay 配置：内置默认 < config.json 的 relay 段。每次都重读，改配置不用重启。"""
    cfg = cfgmod.load().get("relay")
    out = dict(DEFAULTS)
    for k, v in (cfg.items() if isinstance(cfg, dict) else []):
        if v is not None:
            out[k] = v
    return out


def _custom(section: str) -> dict:
    custom = cfgmod.load().get("relay", {}).get(section)
    return custom if isinstance(custom, dict) else {}


def prices() -> dict:
    """开放模型 → 价目。内置官方挂牌价，config.json 的 relay.prices 可覆盖或追加。"""
    table = json.loads(json.dumps(DEFAULT_PRICES))
    table.update(_custom("prices"))
    return table


def aliases() -> dict:
    out = dict(DEFAULT_ALIASES)
    out.update(_custom("model_aliases"))
    return {str(k).lower(): str(v) for k, v in out.items()}


def resolve_model(model: str) -> str | None:
    """请求里的模型名 → 价目表里的规范名；不在价目表里返回 None（不开放）。"""
    name = str(model or "").strip()
    table = prices()
    if name in table:
        return name
    mapped = aliases().get(name.lower())
    if mapped in table:
        return mapped
    return next((k for k in table if k.lower() == name.lower()), None)


def upstream() -> tuple[str, str]:
    """(base_url, api_key)。上游 Key 只在本进程内使用，永远不写进响应、日志或用量表。"""
    s = settings()
    base = str(s.get("upstream_base_url") or "").strip()
    key = str(s.get("upstream_api_key") or "").strip()
    if not (base and key):
        try:
            doc = json.loads(cfgmod.NOTES_API_CONFIG.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            doc = {}
        # 与流水线共用同一份配置：换服务商只改一处
        base = base or str(doc.get("base_url") or "").strip()
        key = key or str(doc.get("api_key") or "").strip()
    base = os.environ.get("DEEPSEEK_BASE_URL", "").strip() or base
    key = os.environ.get("DEEPSEEK_API_KEY", "").strip() or key
    base = os.environ.get("LECTURE_RELAY_UPSTREAM_URL", "").strip() or base
    key = os.environ.get("LECTURE_RELAY_UPSTREAM_KEY", "").strip() or key
    return base.rstrip("/"), key


def is_admin(username: str | None) -> bool:
    if not username:
        return False
    configured = settings().get("admins") or []
    if isinstance(configured, str):
        configured = configured.split(",")
    names = {str(x).strip() for x in configured if str(x).strip()}
    names |= {x.strip() for x in os.environ.get("LECTURE_ADMINS", "").split(",") if x.strip()}
    return username in names


# ------------------------------------------------------------------ 计价 --
def is_peak(ts: float) -> bool:
    """北京时间工作日 9:00–12:00、14:00–18:00 为高峰。没有节假日日历，节假日按工作日算（只会偏高）。"""
    bj = time.gmtime(ts + _BJ_OFFSET)
    minutes = bj.tm_hour * 60 + bj.tm_min
    return bj.tm_wday < 5 and (540 <= minutes < 720 or 840 <= minutes < 1080)


def _tier_of(price: dict, ts: float) -> tuple[str, dict]:
    if "peak" in price or "offpeak" in price:
        return ("peak", price["peak"]) if is_peak(ts) else ("offpeak", price.get("offpeak") or price["peak"])
    if "flat" in price:
        return "flat", price["flat"]          # 自定义价目的不分时段写法：{"flat": {...}}
    return "flat", price                      # 直接就是单价表


def tokens_of(usage: dict | None) -> tuple[int, int, int]:
    """usage → (输入, 输出, 其中缓存命中的输入)。兼容 DeepSeek 与 OpenAI 两种字段名。"""
    usage = usage if isinstance(usage, dict) else {}

    def _int(v) -> int:
        try:
            return max(0, int(v or 0))
        except (TypeError, ValueError):
            return 0

    prompt = _int(usage.get("prompt_tokens"))
    details = usage.get("prompt_tokens_details")
    cached = usage.get("prompt_cache_hit_tokens")
    if cached is None and isinstance(details, dict):
        cached = details.get("cached_tokens")
    return prompt, _int(usage.get("completion_tokens")), min(prompt, _int(cached))


def estimate(model: str, usage: dict | None, ts: float) -> dict | None:
    """按 usage 折算这一笔的费用；模型没在价目表里返回 None。"""
    canonical = resolve_model(model)
    if canonical is None:
        return None
    tier, unit = _tier_of(prices()[canonical], ts)
    prompt, completion, cached = tokens_of(usage)

    def _rate(name: str) -> float:
        try:
            return float(unit.get(name) or 0)
        except (TypeError, ValueError):
            return 0.0

    cached_rate = _rate("cached_prompt") if unit.get("cached_prompt") is not None else _rate("prompt")
    cost = ((prompt - cached) * _rate("prompt") + cached * cached_rate
            + completion * _rate("completion")) / 1_000_000
    return {
        "model": canonical, "tier": tier,
        "prompt_tokens": prompt, "completion_tokens": completion, "cached_tokens": cached,
        "cost_cny": round(cost, 8),
    }


def credits_of(cost_cny: float) -> float:
    try:
        unit = float(settings().get("credit_unit_cny") or 0)
    except (TypeError, ValueError):
        unit = 0.0
    return round(cost_cny / unit, 6) if unit > 0 else 0.0


# -------------------------------------------------------------------- 库 --
def db_path() -> Path:
    """用量库默认与任务队列库放同一个目录（Linux 文件系统，drvfs 上的 WAL 锁不可靠）。"""
    env = os.environ.get("WEBUI_RELAY_DB", "").strip()
    if env:
        return Path(env)
    return storemod.db_path().parent / "relay.sqlite3"


def connect(path: str | Path | None = None) -> sqlite3.Connection:
    p = Path(path) if path else db_path()
    p.parent.mkdir(parents=True, exist_ok=True)
    conn = sqlite3.connect(str(p), timeout=30, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA journal_mode=WAL")
    conn.execute("PRAGMA busy_timeout=10000")
    conn.executescript(_SCHEMA)
    return conn


@contextlib.contextmanager
def _db(path: str | Path | None = None):
    """一条事务：正常结束时提交，出异常回滚；连接一定关闭。"""
    conn = connect(path)
    try:
        with conn:
            yield conn
    finally:
        conn.close()


def _hash(secret: str) -> str:
    return hashlib.sha256(secret.encode("utf-8")).hexdigest()


def balance(conn: sqlite3.Connection, owner: str) -> dict:
    r = conn.execute("SELECT granted, used FROM relay_quota WHERE owner_id=?", (owner,)).fetchone()
    granted = float(r["granted"]) if r else 0.0
    used = float(r["used"]) if r else 0.0
    return {"granted": granted, "used": used, "remaining": granted - used}


def grant_credits(owner: str, credits, mode: str = "add") -> dict:
    """给账号发额度：mode=add 在总额度上追加，mode=set 把总额度设为该值。"""
    owner = str(owner or "").strip()
    if not owner:
        raise ValueError("缺少用户名")
    try:
        credits = float(credits)
    except (TypeError, ValueError):
        raise ValueError("积分必须是数字") from None
    if not 0 <= credits <= 1e9:
        raise ValueError("积分需在 0 到 10 亿之间")
    assign = "granted=excluded.granted" if mode == "set" else "granted=relay_quota.granted+excluded.granted"
    with _db() as conn:
        conn.execute(
            "INSERT INTO relay_quota (owner_id, granted, used, updated_at) VALUES (?, ?, 0, ?) "
            f"ON CONFLICT(owner_id) DO UPDATE SET {assign}, updated_at=excluded.updated_at",
            (owner, credits, time.time()))
        return balance(conn, owner)


def issue_key(owner: str, name: str = "") -> dict:
    """给账号签发中转 Key。完整 Key 只在这一次返回，库里只存哈希；每个账号只保留一枚有效 Key。"""
    secret = KEY_PREFIX + secrets.token_urlsafe(32)
    kid, now = uuid.uuid4().hex[:12], time.time()
    with _db() as conn:
        # 第一次领 Key 时按默认额度开户；之后重新生成 Key 不影响余额
        conn.execute("INSERT OR IGNORE INTO relay_quota (owner_id, granted, used, updated_at) VALUES (?, ?, 0, ?)",
                     (owner, float(settings().get("default_credits") or 0), now))
        conn.execute("UPDATE relay_keys SET revoked_at=? WHERE owner_id=? AND revoked_at IS NULL",
                     (now, owner))
        conn.execute(
            "INSERT INTO relay_keys (id, owner_id, name, secret_hash, prefix, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (kid, owner, str(name or "").strip()[:40], _hash(secret), secret[:12], now))
        bal = balance(conn, owner)
    return {"key": secret, "id": kid, "prefix": secret[:12], "balance": bal}


def revoke_key(owner: str) -> bool:
    with _db() as conn:
        cur = conn.execute("UPDATE relay_keys SET revoked_at=? WHERE owner_id=? AND revoked_at IS NULL",
                           (time.time(), owner))
        return cur.rowcount > 0


def active_key(conn: sqlite3.Connection, owner: str) -> dict | None:
    r = conn.execute("SELECT id, name, prefix, created_at, last_used FROM relay_keys "
                     "WHERE owner_id=? AND revoked_at IS NULL ORDER BY created_at DESC LIMIT 1",
                     (owner,)).fetchone()
    return dict(r) if r else None


def authenticate(header: str) -> tuple[str, str] | None:
    """Authorization: Bearer l2t_... → (账号, key_id)；无效返回 None。"""
    parts = (header or "").split(None, 1)
    if len(parts) != 2 or parts[0].lower() != "bearer" or not parts[1].strip().startswith(KEY_PREFIX):
        return None
    try:
        with _db() as conn:
            r = conn.execute("SELECT id, owner_id FROM relay_keys WHERE secret_hash=? AND revoked_at IS NULL",
                             (_hash(parts[1].strip()),)).fetchone()
            if r is None:
                return None
            conn.execute("UPDATE relay_keys SET last_used=? WHERE id=?", (time.time(), r["id"]))
            return r["owner_id"], r["id"]
    except sqlite3.Error:
        traceback.print_exc()
        return None


def _record(conn: sqlite3.Connection, owner: str, key_id: str, *, model: str, status: str,
            tier: str = "", job: str = "", stage: str = "", usage: dict | None = None,
            cost_cny=None, credits=None, latency_ms=None, http_status=None, error: str = "") -> None:
    prompt, completion, cached = tokens_of(usage)
    conn.execute(
        "INSERT INTO relay_usage (owner_id, key_id, created_at, model, tier, job, stage, prompt_tokens,"
        " completion_tokens, cached_tokens, cost_cny, credits, latency_ms, status, http_status, error)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (owner, key_id, time.time(), model, tier, job, stage, prompt, completion, cached,
         cost_cny, credits, latency_ms, status, http_status, str(error)[:300]))


# ------------------------------------------------------------------ 中转 --
def is_relay_path(path: str) -> bool:
    return path.split("?", 1)[0] in RELAY_PATHS


def handle_relay(handler) -> None:
    """模型中转入口：由 server._route 在同源/JSON 通用检查之前调用（Bearer 鉴权，不是浏览器接口）。"""
    try:
        if handler.path.split("?", 1)[0] == "/v1/models":
            return _relay_models(handler)
        if handler.command != "POST":
            return _relay_error(handler, 405, "method_not_allowed",
                                "统一 API 只接受 POST /v1/chat/completions")
        _relay_chat(handler)
    except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError):
        pass
    except Exception as e:      # 单个请求出错不能把服务线程带崩
        traceback.print_exc()
        try:
            _relay_error(handler, 500, "relay_error", f"中转内部错误：{e}")
        except Exception:
            pass


def _send(handler, status: int, payload, headers: dict | None = None) -> None:
    body = payload if isinstance(payload, bytes) else json.dumps(payload, ensure_ascii=False).encode("utf-8")
    handler.send_response(status)
    handler.send_header("Content-Type", "application/json; charset=utf-8")
    handler.send_header("Cache-Control", "no-store")
    for k, v in (headers or {}).items():
        handler.send_header(k, str(v))
    handler.send_header("Content-Length", str(len(body)))
    handler.end_headers()
    handler.wfile.write(body)


def _relay_error(handler, status: int, code: str, message: str) -> None:
    _send(handler, status, {"error": {"message": message, "type": code, "code": code}})


def _relay_models(handler) -> None:
    data = [{"id": name, "object": "model", "owned_by": "lecture2tex-relay"} for name in sorted(prices())]
    _send(handler, 200, {"object": "list", "data": data})


def _label(value, fallback: str) -> str:
    """请求头的归属标签 → 干净的展示文本。客户端按 UTF-8 百分号编码（见
    steps/03_ocr/api_base.py 的 relay_headers），这里解回来；老客户端不编码也不受影响。"""
    try:
        text = urllib.parse.unquote(str(value or ""))
    except Exception:
        text = str(value or "")
    text = " ".join(text.split())
    return text[:_LABEL_MAX] if text else fallback


def _forward(body: dict) -> tuple[int, bytes, str, str]:
    """转给上游。返回 (HTTP 状态, 响应体, 错误说明, 上游 Key)；上游 Key 只用来抹掉响应里可能的回显。"""
    base, key = upstream()
    if not (base and key):
        return 503, b"", "服务器还没有配置上游模型 Key（见 README「统一 API 中转」）", key
    req = urllib.request.Request(
        base + "/chat/completions",
        data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
        headers={"Content-Type": "application/json", "Accept": "application/json",
                 "Authorization": f"Bearer {key}"},
        method="POST")
    try:
        with _DIRECT.open(req, timeout=float(settings().get("timeout_s") or 900)) as resp:
            return resp.getcode(), resp.read(), "", key
    except urllib.error.HTTPError as exc:
        return exc.code, exc.read()[:65536], "", key
    except (urllib.error.URLError, http.client.HTTPException, TimeoutError, ConnectionError, OSError) as exc:
        return 502, b"", f"上游模型服务不可达：{getattr(exc, 'reason', None) or exc}", key


def _relay_chat(handler) -> None:
    started = time.time()
    who = authenticate(handler.headers.get("Authorization") or "")
    if who is None:
        return _relay_error(handler, 401, "invalid_api_key",
                            "中转 Key 无效或已撤销：登录网页版，在「用量看板」重新生成")
    owner, key_id = who
    try:
        length = int(handler.headers.get("Content-Length") or 0)
    except ValueError:
        length = -1
    limit = int(float(settings().get("max_body_mb") or 32) * 1024 * 1024)
    if length <= 0:
        return _relay_error(handler, 400, "invalid_request", "缺少请求体")
    if length > limit:
        handler.close_connection = True      # 请求体没读完，这条连接不能复用
        return _relay_error(handler, 413, "request_too_large", f"请求体超过 {limit >> 20} MB 上限")
    raw = handler.rfile.read(length)
    try:
        body = json.loads(raw.decode("utf-8"))
    except (UnicodeDecodeError, ValueError):
        return _relay_error(handler, 400, "invalid_json", "请求体不是合法的 JSON")
    if not isinstance(body, dict) or not isinstance(body.get("messages"), list):
        return _relay_error(handler, 400, "invalid_request", "请求体需要是含 messages 数组的 JSON 对象")
    if body.get("stream"):
        return _relay_error(handler, 400, "stream_not_supported",
                            "统一 API 暂不支持流式输出：去掉 stream 或设为 false")
    model = str(body.get("model") or "").strip()
    canonical = resolve_model(model)
    if canonical is None:
        return _relay_error(handler, 403, "model_not_allowed",
                            f"模型「{model or '未指定'}」没有在统一 API 开放，可用模型见 GET /v1/models")
    job = _label(handler.headers.get(_JOB_HEADER), _UNLABELED_JOB)
    stage = _label(handler.headers.get(_STAGE_HEADER), _UNLABELED_STAGE)

    with _db() as conn:
        bal = balance(conn, owner)
        if bal["remaining"] <= 0:
            _record(conn, owner, key_id, model=canonical, job=job, stage=stage,
                    status="denied", http_status=402, error="积分额度已用完")
            return _relay_error(handler, 402, "insufficient_quota",
                                f"积分额度已用完（已用 {bal['used']:.2f} / 共 {bal['granted']:.2f}），"
                                "请联系管理员发放")

    upstream_body = dict(body)
    upstream_body["model"] = str(settings().get("upstream_model") or "").strip() or canonical
    status, payload, error, secret = _forward(upstream_body)
    if secret:      # 个别网关会在报错里回显 Key，抹掉再回给客户端
        payload = payload.replace(secret.encode("utf-8"), b"***")
        error = error.replace(secret, "***")
    if status == 200 and not payload:
        status, error = 502, "上游返回了空响应"
    ok = status == 200
    usage: dict = {}
    if ok:
        try:
            usage = (json.loads(payload.decode("utf-8")) or {}).get("usage") or {}
        except (UnicodeDecodeError, ValueError, AttributeError):
            usage = {}
    done = time.time()
    est = estimate(canonical, usage, started) if ok else None
    cost = float(est["cost_cny"]) if est else 0.0
    credits = credits_of(cost) if est else 0.0

    with _db() as conn:
        if ok:
            conn.execute("UPDATE relay_quota SET used=used+?, updated_at=? WHERE owner_id=?",
                         (credits, done, owner))
        _record(conn, owner, key_id, model=canonical, tier=(est or {}).get("tier", ""),
                job=job, stage=stage, usage=usage, cost_cny=cost if est else None,
                credits=credits if est else None, latency_ms=int((done - started) * 1000),
                status="ok" if ok else "error", http_status=status,
                error=error or ("" if ok else f"上游返回 HTTP {status}"))
        bal = balance(conn, owner)
    headers = {"X-Lecture-Cost-Cny": f"{cost:.6f}", "X-Lecture-Credits": f"{credits:.4f}",
               "X-Lecture-Balance": f"{bal['remaining']:.2f}"}
    if payload:
        # 上游的响应/报错原样回给客户端：流水线靠 HTTP 状态码决定要不要重试
        return _send(handler, status, payload, headers)
    return _relay_error(handler, status, "upstream_error", error or f"上游返回 HTTP {status}")


# -------------------------------------------------------------- 看板取数 --
def _bj_iso(ts) -> str:
    return time.strftime("%Y-%m-%d %H:%M:%S", time.gmtime(float(ts) + _BJ_OFFSET)) if ts else ""


def _stage_group(stage: str) -> str:
    """「3/7 板级 OCR · 首轮（给 ASR 当上下文）」→「3/7 板级 OCR」：看板按步骤汇总。"""
    if not stage or stage == _UNLABELED_STAGE:
        return _UNLABELED_STAGE
    return stage.split(" · ")[0].split("（")[0].strip() or stage


def _scope(owner: str | None, days) -> tuple[str, list]:
    """owner=None 表示看全部账号（管理员）。返回 SQL 的 WHERE 片段与参数。"""
    sql, args = " WHERE 1=1", []
    if owner is not None:
        sql += " AND owner_id=?"
        args.append(owner)
    try:
        span = int(days) if days not in (None, "", "all") else 0
    except (TypeError, ValueError):
        span = 0
    if span > 0:
        sql += " AND created_at>=?"
        args.append(time.time() - span * 86400)
    return sql, args


_SUMS = (" COUNT(*) AS requests, COALESCE(SUM(prompt_tokens),0) AS prompt_tokens,"
         " COALESCE(SUM(completion_tokens),0) AS completion_tokens,"
         " COALESCE(SUM(cached_tokens),0) AS cached_tokens,"
         " COALESCE(SUM(cost_cny),0) AS cost_cny, COALESCE(SUM(credits),0) AS credits")


def overview(owner: str | None, days=None, limit: int = 50) -> dict:
    """用量看板的一次取数：合计 / 按天 / 按阶段 / 按模型 / 按视频 / 最近调用 / 余额。"""
    scope, args = _scope(owner, days)
    ok = scope.replace(" WHERE 1=1", " WHERE status='ok'", 1)      # 钱只算成功的调用
    conn = connect()
    try:
        t = conn.execute(
            "SELECT COUNT(*) AS requests,"
            " SUM(CASE WHEN status='ok' THEN 1 ELSE 0 END) AS ok,"
            " SUM(CASE WHEN status='error' THEN 1 ELSE 0 END) AS errors,"
            " SUM(CASE WHEN status='denied' THEN 1 ELSE 0 END) AS denied,"
            " COALESCE(SUM(prompt_tokens),0) AS prompt_tokens,"
            " COALESCE(SUM(completion_tokens),0) AS completion_tokens,"
            " COALESCE(SUM(cached_tokens),0) AS cached_tokens,"
            " COALESCE(SUM(cost_cny),0) AS cost_cny, COALESCE(SUM(credits),0) AS credits"
            f" FROM relay_usage{scope}", args).fetchone()
        totals = {k: (float(t[k] or 0) if k in ("cost_cny", "credits") else int(t[k] or 0))
                  for k in t.keys()}
        by_day = [dict(r) for r in conn.execute(
            "SELECT date(CAST(created_at AS INTEGER)+28800,'unixepoch') AS day," + _SUMS
            + f" FROM relay_usage{ok} GROUP BY day ORDER BY day", args)]
        stages: dict[str, dict] = {}
        for r in conn.execute("SELECT stage," + _SUMS + f" FROM relay_usage{ok} GROUP BY stage", args):
            name = _stage_group(r["stage"])
            row = stages.setdefault(name, {"stage": name, "requests": 0, "prompt_tokens": 0,
                                           "completion_tokens": 0, "cached_tokens": 0,
                                           "cost_cny": 0.0, "credits": 0.0})
            for k in ("requests", "prompt_tokens", "completion_tokens", "cached_tokens"):
                row[k] += int(r[k] or 0)
            row["cost_cny"] += float(r["cost_cny"] or 0)
            row["credits"] += float(r["credits"] or 0)
        by_stage = sorted(stages.values(), key=lambda x: -x["cost_cny"])
        by_model = [dict(r) for r in conn.execute(
            "SELECT model," + _SUMS + f" FROM relay_usage{ok} GROUP BY model ORDER BY cost_cny DESC", args)]
        videos = []
        for r in conn.execute(
                "SELECT job," + _SUMS + ", COUNT(DISTINCT stage) AS stage_count, MIN(created_at) AS first_at,"
                f" MAX(created_at) AS last_at FROM relay_usage{ok} GROUP BY job"
                " ORDER BY last_at DESC LIMIT 300", args):
            d = dict(r)
            d["first_iso"], d["last_iso"] = _bj_iso(d.pop("first_at")), _bj_iso(d.pop("last_at"))
            videos.append(d)
        recent = []
        for r in conn.execute(
                "SELECT id, created_at, model, tier, job, stage, prompt_tokens, completion_tokens,"
                " cached_tokens, cost_cny, credits, latency_ms, status, http_status, error, owner_id"
                f" FROM relay_usage{scope} ORDER BY id DESC LIMIT ?",
                args + [max(1, min(int(limit or 50), 500))]):
            d = dict(r)
            d["created_iso"] = _bj_iso(d.pop("created_at"))
            recent.append(d)
        by_user = []
        if owner is None:
            for r in conn.execute("SELECT owner_id," + _SUMS + f" FROM relay_usage{ok} GROUP BY owner_id"
                                  " ORDER BY cost_cny DESC", args):
                d = dict(r)
                d["balance"] = balance(conn, d["owner_id"])
                by_user.append(d)
        quotas = ([{"owner_id": owner, **balance(conn, owner)}] if owner is not None
                  else [dict(r) for r in conn.execute(
                      "SELECT owner_id, granted, used, granted-used AS remaining FROM relay_quota"
                      " ORDER BY owner_id")])
    finally:
        conn.close()
    total_cost = totals["cost_cny"]
    for s in by_stage:
        s["share"] = round(s["cost_cny"] / total_cost, 4) if total_cost else 0.0
    return {
        "source": "relay", "owner": owner, "days": days,
        "totals": totals, "quotas": quotas,
        "balance": quotas[0] if owner is not None else None,
        "by_day": by_day, "by_stage": by_stage, "by_model": by_model,
        "videos": videos, "recent": recent, "by_user": by_user,
        "credit_unit_cny": float(settings().get("credit_unit_cny") or 0),
        "price_note": PRICE_NOTE,
    }


def export_csv(owner: str | None, days=None) -> str:
    """按视频汇总的用量表（CSV，Excel 可直接打开）。"""
    data = overview(owner, days)
    buf = io.StringIO()
    w = csv.writer(buf)
    w.writerow(["视频 / 任务", "请求数", "输入 token", "其中缓存命中", "输出 token", "费用（元）", "积分",
                "阶段数", "首次调用", "最近调用"])
    for v in data["videos"]:
        w.writerow([v["job"], v["requests"], v["prompt_tokens"], v["cached_tokens"], v["completion_tokens"],
                    f"{float(v['cost_cny']):.4f}", f"{float(v['credits']):.2f}", v["stage_count"],
                    v["first_iso"], v["last_iso"]])
    return "\ufeff" + buf.getvalue()


def users() -> list[dict]:
    """管理员视角：每个账号的额度与用量。"""
    with _db() as conn:
        rows = conn.execute(
            "SELECT q.owner_id AS owner_id, q.granted AS granted, q.used AS used,"
            " (SELECT COUNT(*) FROM relay_usage u WHERE u.owner_id=q.owner_id AND u.status='ok') AS requests,"
            " (SELECT COUNT(*) FROM relay_keys k WHERE k.owner_id=q.owner_id AND k.revoked_at IS NULL) AS has_key"
            " FROM relay_quota q ORDER BY q.owner_id").fetchall()
    return [{"owner_id": r["owner_id"], "granted": float(r["granted"]), "used": float(r["used"]),
             "remaining": float(r["granted"]) - float(r["used"]), "requests": int(r["requests"] or 0),
             "has_key": bool(r["has_key"])} for r in rows]


# ---------------------------------------------------------- 网页端接口 --
def public_base_url(handler) -> str:
    base = str(settings().get("public_base_url") or "").strip()
    if not base:
        base = os.environ.get("VIDSUM_PUBLIC_ORIGIN", "").strip()
    if not base:
        base = f"http://{handler.headers.get('Host') or '127.0.0.1'}"
    return base.rstrip("/") + "/v1"


def key_info(handler, username: str) -> dict:
    _, key = upstream()
    conn = connect()
    try:
        key_row, bal = active_key(conn, username), balance(conn, username)
    finally:
        conn.close()
    models = []
    for name, price in sorted(prices().items()):
        entry = {"id": name, **price}
        models.append(entry)
    return {
        "configured": bool(key),
        "base_url": public_base_url(handler),
        "key": key_row,
        "balance": bal,
        "models": models,
        "credit_unit_cny": float(settings().get("credit_unit_cny") or 0),
        "is_admin": is_admin(username),
        "price_note": PRICE_NOTE,
    }


def dispatch_api(handler, method: str, path: str, q: dict, username: str) -> bool:
    """登录会话下的接口：/api/relay/* 管 Key 与额度，/api/usage/* 给用量看板取数。"""
    try:
        if path == "/api/relay/key" and method == "GET":
            handler._json(key_info(handler, username))
        elif path == "/api/relay/key" and method == "POST":
            name = str((handler._body() or {}).get("name") or "")
            handler._json(issue_key(username, name))
        elif path == "/api/relay/key/revoke" and method == "POST":
            handler._json({"ok": revoke_key(username)})
        elif path == "/api/relay/users" and method == "GET":
            if not is_admin(username):
                handler._json({"error": "只有管理员可以查看全部账号"}, 403)
            else:
                handler._json({"users": users()})
        elif path == "/api/relay/quota" and method == "POST":
            if not is_admin(username):
                handler._json({"error": "只有管理员可以发放额度"}, 403)
            else:
                body = handler._body() or {}
                mode = "set" if body.get("set") else "add"
                handler._json({"balance": grant_credits(body.get("username"), body.get("credits"), mode)})
        elif path == "/api/usage/overview" and method == "GET":
            everyone = q.get("all") == "1" and is_admin(username)
            handler._json(overview(None if everyone else username, q.get("days"), q.get("limit")))
        elif path == "/api/usage/export.csv" and method == "GET":
            everyone = q.get("all") == "1" and is_admin(username)
            data = export_csv(None if everyone else username, q.get("days")).encode("utf-8")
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


__all__ = ["RELAY_PATHS", "PRICE_NOTE", "handle_relay", "is_relay_path", "dispatch_api", "overview"]
