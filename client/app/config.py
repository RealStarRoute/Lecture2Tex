# -*- coding: utf-8 -*-
"""配置读写：config.json + 环境变量覆盖。"""
from __future__ import annotations

import copy
import json
import os
import sys
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PROJECT_ROOT = ROOT.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))
AUDIO_NOTES_DIR = "audio-only"
CONFIG_PATH = Path(os.environ.get("JIXUE_CONFIG_DIR") or ROOT) / "config.json"
STUDENT_GATEWAY = "https://10.129.246.27"
GATEWAY_CERT = ROOT / "app" / "l2t-edge.pem"


def hosted_service() -> bool:
    return os.environ.get("LECTURE_HOSTED_SERVICE") == "1"

DEFAULTS = {
    "server": {"host": "127.0.0.1", "port": 8322},
    "asr": {
        "initial_prompt": "",
    },
    "llm": {
        # provider: auto（默认：有 api_key 走云端 API，否则本地）| api（任意 OpenAI 兼容云端 API）
        #           | local（仓库约定的本地 llama-server，离线）；旧值 glm 自动视同 api
        "provider": "auto",
        "api_key": "",             # 也可用环境变量 OPENAI_API_KEY / LLM_API_KEY / DEEPSEEK_API_KEY 等
        "base_url": "https://api.openai.com/v1",
        "model": "gpt-4o-mini",
        "temperature": 0.6,
        "top_p": 0.95,
        "timeout": 600,
        "max_retries": 3,
        "chunk_chars": 6000,
        "max_workers": 2,
        "price_prompt": None,      # 可选：自定义输入单价（元 / 百万 token），留空则走内置价目表
        "price_completion": None,  # 可选：自定义输出单价（元 / 百万 token），留空则走内置价目表
    },
    "image_api": {
        "api_key": "",             # 可选：④b 手绘图重绘独立生图密钥（也可走环境变量 IMAGE_API_KEY）
        "base_url": "",            # 可选：留空使用 steps/04_pictures/image_api.py 默认地址
        "model": "",               # 可选：留空使用默认生图模型
    },
    "cloud_hub": {
        "enabled": True,
        "base_url": "",             # 部署时配置讲义服务入口
        "read_token": "",          # 只读访问令牌（拉取/阅读课程讲义）
        "admin_token": "",         # 管理员发布令牌（仅生产机填写，用于上传/删除）
        "auto_publish": False,     # 勾选后，新讲次成功产出 PDF 时按课程串行发布单讲
        "include_lectures": True,  # 兼容旧配置，云端仅支持单讲 PDF
        "timeout": 30,
    },
    "outputs_dir": "",             # 留空默认落盘到 data/.lecture2tex/outputs
    "upload": {
        "max_gb": 20,            # 上传文件大小上限（GB）
        "max_bytes": 0,          # 精确字节上限，>0 时优先于 max_gb（测试用）
        "dir": "",               # 留空默认落盘到 data/.lecture2tex/uploads
    },
}


def _merge(base: dict, extra: dict) -> dict:
    out = copy.deepcopy(base)
    for k, v in (extra or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


def load_file() -> dict:
    cfg = copy.deepcopy(DEFAULTS)
    if CONFIG_PATH.exists():
        try:
            cfg = _merge(cfg, json.loads(CONFIG_PATH.read_text(encoding="utf-8")))
        except Exception as e:
            print(f"[config] 读取 config.json 失败，使用默认配置: {e}")
    return cfg


def gateway_url() -> str:
    gateway = os.environ.get("L2T_GATEWAY_URL", "").strip().rstrip("/")
    if gateway:
        parsed = urllib.parse.urlsplit(gateway)
        if (parsed.scheme != "https" or not parsed.hostname or parsed.username
                or parsed.password or parsed.query or parsed.fragment):
            raise ValueError("请配置有效的统一 HTTPS 入口")
    return gateway


def load() -> dict:
    cfg = load_file()
    # 环境变量覆盖 API 配置（兼容任意 OpenAI 格式服务）
    for var in ("OPENAI_API_KEY", "LLM_API_KEY", "DEEPSEEK_API_KEY",
                "ZHIPUAI_API_KEY", "GLM_API_KEY", "BIGMODEL_API_KEY"):
        v = os.environ.get(var, "").strip()
        if v:
            cfg["llm"]["api_key"] = v
            break
    for var in ("OPENAI_BASE_URL", "LLM_BASE_URL"):
        v = os.environ.get(var, "").strip()
        if v:
            cfg["llm"]["base_url"] = v
            break
    for var in ("OPENAI_MODEL", "LLM_MODEL"):
        v = os.environ.get(var, "").strip()
        if v:
            cfg["llm"]["model"] = v
            break
    for field, env_var in (
        ("api_key", "IMAGE_API_KEY"),
        ("base_url", "IMAGE_API_BASE_URL"),
        ("model", "IMAGE_API_MODEL"),
    ):
        v = os.environ.get(env_var, "").strip()
        if v:
            cfg["image_api"][field] = v
    for field, env_var in (
        ("base_url", "L2T_CLOUD_URL"),
        ("read_token", "L2T_CLOUD_READ_TOKEN"),
        ("admin_token", "L2T_CLOUD_ADMIN_TOKEN"),
    ):
        v = os.environ.get(env_var, "").strip()
        if v:
            cfg["cloud_hub"][field] = v
            cfg["cloud_hub"]["enabled"] = True
    gateway = gateway_url()
    if gateway and not hosted_service():
        # 兼容既有 SDK 非空字段校验，入口不使用客户端凭据。
        cfg["llm"].update(provider="api", base_url=gateway + "/api/model/v1",
                          api_key="no-key", model="lecture")
        cfg["image_api"].update(base_url=gateway + "/api/model/v1",
                                api_key="public-gateway", model="lecture-redraw")
    return cfg


def save(cfg: dict) -> None:
    """仅保存与默认值可 JSON 化的部分；保证目录存在。"""
    CONFIG_PATH.write_text(json.dumps(cfg, ensure_ascii=False, indent=2), encoding="utf-8")


#: provider=local 时实际使用的端点与模型（llama-server 的 -a 别名）
LOCAL_LLM = {"base_url": "http://127.0.0.1:8080/v1", "model": "qwen3-8b",
             "chunk_chars": 6000, "max_workers": 1}


def effective_provider(cfg: dict) -> str:
    """auto → 配了 api_key 走 api，否则 local；旧值 glm 自动归一化为 api。"""
    p = (cfg["llm"].get("provider") or "auto").strip().lower()
    if p == "glm":
        return "api"
    if p == "auto":
        return "api" if cfg["llm"].get("api_key") else "local"
    return p


def llm_settings(cfg: dict) -> dict:
    """按 provider 给出本次调用用的 llm 配置。"""
    llm = dict(cfg["llm"])
    llm["provider"] = effective_provider(cfg)
    if llm["provider"] == "local":
        llm.update(LOCAL_LLM)
    return llm


#: 讲义流水线 OCR/写稿的云端配置（与 run.sh --OCRapi 共用）
NOTES_API_CONFIG = ROOT.parent / "steps" / "03_ocr" / "api_config.json"


def notes_api_source(cfg: dict) -> str | None:
    """按优先级查找讲义 API 配置来源。"""
    if os.environ.get("L2T_GATEWAY_URL", "").strip() and not hosted_service():
        return "settings"
    if os.environ.get("DEEPSEEK_API_KEY", "").strip():
        return "pipeline"
    try:
        dedicated = json.loads(NOTES_API_CONFIG.read_text(encoding="utf-8"))
        if str(dedicated.get("api_key") or "").strip():
            return "pipeline"
    except (OSError, ValueError, AttributeError):
        pass

    llm = llm_settings(cfg)
    if llm["provider"] == "api" and all(
        str(llm.get(field) or "").strip() for field in ("api_key", "base_url", "model")
    ):
        return "settings"
    return None


def default_backend(cfg: dict) -> str:
    return "api" if notes_api_source(cfg) else "local"


def project_path(value: str | Path) -> Path:
    """将项目相对路径转换为实际路径，同时读取旧版绝对路径。"""
    path = Path(value).expanduser()
    return path if path.is_absolute() else PROJECT_ROOT / path


def project_reference(value: str | Path) -> str:
    """项目内路径按仓库根目录保存，外部资源保留原绝对位置。"""
    if not value:
        return ""
    path = Path(os.path.abspath(project_path(value)))
    try:
        return path.relative_to(PROJECT_ROOT).as_posix()
    except ValueError:
        return str(path)


def data_root() -> Path:
    """项目统一数据根目录：默认 <repo>/data，可用 LECTURE_VAULT_DIR 覆盖。"""
    env = os.environ.get("LECTURE_VAULT_DIR", "").strip()
    return Path(env).expanduser().resolve() if env else (PROJECT_ROOT / "data")


def runtime_dir() -> Path:
    """所有运行期状态数据（输出、上传、缓存、阅读进度）统一放在 data/.lecture2tex/。"""
    return data_root() / ".lecture2tex"


def db_dir() -> Path:
    """SQLite 数据库目录：原生本地盘直接放 data/.lecture2tex/；跨 9P 挂载（Windows \\\\wsl.localhost\\
    或 WSL /mnt/<drive>/）时 SQLite 无法加文件锁，自动落到本地用户目录并由 data/.lecture2tex/.epoch 同步清空状态。
    """
    rdir = runtime_dir()
    s = str(rdir)
    if s.startswith("\\\\") or (os.name != "nt" and s.startswith("/mnt/")):
        return Path.home() / "lecture2tex-webui"
    return rdir


def outputs_dir(cfg: dict) -> Path:
    raw = str(cfg.get("outputs_dir") or "").strip()
    if not raw or raw == "outputs":
        return runtime_dir() / "outputs"
    p = Path(raw)
    return p if p.is_absolute() else (ROOT / p)


def uploads_dir(cfg: dict) -> Path:
    raw = str((cfg.get("upload") or {}).get("dir") or "").strip()
    if not raw or raw == "uploads":
        return runtime_dir() / "uploads"
    p = Path(raw)
    return p if p.is_absolute() else (ROOT / p)


def upload_max_bytes(cfg: dict) -> int:
    up = cfg.get("upload") or {}
    try:
        if int(up.get("max_bytes") or 0) > 0:
            return int(up["max_bytes"])
        return int(float(up.get("max_gb") or 20) * (1 << 30))
    except (TypeError, ValueError):
        return 20 << 30


def mask_key(key: str) -> str:
    if not key:
        return ""
    if len(key) <= 8:
        return key[:2] + "****"
    return key[:4] + "****" + key[-4:]
