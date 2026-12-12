# -*- coding: utf-8 -*-
"""GLM 大模型总结：分块 map + 汇总 reduce，支持断点续传与取消。"""
from __future__ import annotations

import concurrent.futures as futures
import re
import time
from pathlib import Path
from typing import Callable

try:
    import requests
except ImportError:  # 只读页面/离线演示不依赖 requests；真正调 LLM 时再提示安装
    requests = None

from .utils import fmt_dur

CANCELLED = object()


def _fmt(tpl: str, **kw) -> str:
    """安全的模板填充：显式替换 {key}，模板中的其它花括号（如 LaTeX 示例）不受影响。"""
    for k, v in kw.items():
        tpl = tpl.replace("{" + k + "}", str(v))
    return tpl


class LLMAuthError(Exception):
    pass


_PLACEHOLDER_KEY_RE = re.compile(r"^(?:sk-)?(?:xxx+|your[_-]?key|placeholder|这里填写|请填写)", re.I)


def _is_valid_api_key(key: str) -> bool:
    s = (key or "").strip()
    if len(s) < 8 or _PLACEHOLDER_KEY_RE.search(s):
        return False
    return s.isascii() and s.isprintable()


def repo_api_llm_cfg(base_cfg: dict | None = None) -> dict | None:
    """读取仓库 steps/03_ocr/api_config.json（或环境变量）的默认文本模型配置作为兜底。

    仅服务端内部读取，绝不打印或泄露 API Key。
    """
    import json
    import os
    from . import config as cfgmod

    r_key = ""
    r_base = ""
    r_model = ""
    p = cfgmod.NOTES_API_CONFIG
    if p.is_file():
        try:
            raw = json.loads(p.read_text(encoding="utf-8"))
            r_key = str(raw.get("api_key") or "").strip()
            r_base = str(raw.get("base_url") or "").strip()
            r_model = str(raw.get("text_model") or raw.get("model") or "").strip()
        except Exception:
            pass
    if not _is_valid_api_key(r_key):
        env_key = os.environ.get("DEEPSEEK_API_KEY", "").strip()
        env_base = os.environ.get("DEEPSEEK_BASE_URL", "").strip() or r_base
        env_model = os.environ.get("DEEPSEEK_MODEL", "").strip() or r_model or "DeepSeek-V4.1-Flash"
        if _is_valid_api_key(env_key) and env_base:
            r_key, r_base, r_model = env_key, env_base, env_model
    if not (_is_valid_api_key(r_key) and r_base and r_model):
        return None
    out = dict(base_cfg or {})
    out.update({
        "provider": "api",
        "base_url": r_base.rstrip("/"),
        "model": r_model,
        "api_key": r_key,
    })
    return out


def resolve_summary_llm(cfg: dict) -> dict:
    """解析总结阶段使用的 LLM：默认尊重客户端设置；auto 且未配 Key 且本地未启动时自动复用仓库文本模型。"""
    from . import config as cfgmod
    from . import pipeline

    llm_cfg = cfgmod.llm_settings(cfg)
    raw_provider = str((cfg.get("llm") or {}).get("provider", "auto")).strip().lower()
    if raw_provider == "auto" and pipeline.is_local_url(llm_cfg.get("base_url", "")):
        if not pipeline._llm_healthy(llm_cfg.get("base_url", "")):
            fb = repo_api_llm_cfg(llm_cfg)
            if fb is not None:
                return fb
    return llm_cfg


_DIRECT_HOSTS = (".paratera.com", "llmapi.paratera.com", ".bigmodel.cn", "open.bigmodel.cn",
                 ".deepseek.com", "api.deepseek.com")


def _needs_direct(url: str) -> bool:
    from urllib.parse import urlparse
    host = (urlparse(url or "").hostname or "").lower()
    return any(host == h or host.endswith(h) for h in _DIRECT_HOSTS)


def _chat_once(cfg_llm: dict, messages: list[dict], cancel: "futures.Event | None" = None) -> str:
    """单端点调用 OpenAI 兼容 Chat Completion，带瞬态错误重试；返回正文文本。"""
    if requests is None:
        raise RuntimeError("缺少 requests 依赖：请先 pip install -r requirements.txt")
    from .pipeline import is_local_url
    from . import usage as usagemod
    api_key = (cfg_llm.get("api_key") or "").strip()
    local = is_local_url(cfg_llm.get("base_url", ""))
    has_key = (str(cfg_llm.get("provider") or "").lower() != "local") and usagemod.is_real_api_key(api_key)
    usage_job = str(cfg_llm.get("_usage_job") or "").strip()
    usage_stage = str(cfg_llm.get("_usage_stage") or "纯语音总结").strip()
    if not api_key and not local:
        raise LLMAuthError("未配置大模型 API Key：请打开页面右上角“设置”填入任意 OpenAI 兼容 API Key，"
                           "或设置环境变量 OPENAI_API_KEY / LLM_API_KEY；也可改用本地模型（离线）。")
    if api_key and not local and (not api_key.isascii() or not api_key.isprintable()):
        raise LLMAuthError("大模型 API Key 格式无效，请在设置中填写服务商提供的密钥。")
    base = (cfg_llm.get("base_url") or "").rstrip("/")
    url = base if base.endswith("/chat/completions") else (base + "/chat/completions")
    headers = {"Content-Type": "application/json"}
    if api_key and (not local or has_key):
        headers["Authorization"] = f"Bearer {api_key}"
    payload = {
        "model": cfg_llm.get("model") or "gpt-4o-mini",
        "messages": messages,
        "temperature": cfg_llm.get("temperature", 0.6),
        "top_p": cfg_llm.get("top_p", 0.95),
        "stream": False,
    }
    if cfg_llm.get("json_output"):
        payload["response_format"] = {"type": "json_object"}
    if cfg_llm.get("thinking") is False:
        payload["thinking"] = {"type": "disabled"}
    if cfg_llm.get("max_tokens"):
        payload["max_tokens"] = int(cfg_llm["max_tokens"])
    timeout = int(cfg_llm.get("timeout", 600))
    retries = int(cfg_llm.get("max_retries", 3))
    last_err: Exception | None = None
    last_status: int | None = None
    for attempt in range(1, retries + 1):
        if cancel is not None and cancel.is_set():
            raise RuntimeError("已取消")
        t0 = time.monotonic()
        try:
            req_kw = {"headers": headers, "json": payload, "timeout": timeout}
            if local or _needs_direct(url):
                req_kw["proxies"] = {"http": None, "https": None}
            from . import config as cfgmod
            from gateway_access import gateway_for, credentials
            gateway = gateway_for(url)
            if gateway:
                if gateway == cfgmod.STUDENT_GATEWAY:
                    req_kw["verify"] = str(cfgmod.GATEWAY_CERT)
                headers["X-L2T-Session"] = credentials(gateway)
                req_kw["allow_redirects"] = False
                req_kw["proxies"] = {"http": None, "https": None}
            r = requests.post(url, **req_kw)
            latency_ms = int((time.monotonic() - t0) * 1000)
            if r.status_code in (429, 500, 502, 503, 504) and attempt < retries:
                wait = 5 * attempt
                last_status = r.status_code
                last_err = RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
                time.sleep(wait)
                continue
            if r.status_code == 401 and gateway and attempt < retries:
                credentials(gateway, force=True)
                continue
            if r.status_code == 401:
                usagemod.record(
                    base_url=base, model=payload["model"], job=usage_job, stage=usage_stage,
                    latency_ms=latency_ms, status="error", http_status=401, error=r.text[:300],
                    has_api_key=has_key,
                )
                raise LLMAuthError(f"API Key 无效 (401)：{r.text[:300]}")
            if r.status_code != 200:
                usagemod.record(
                    base_url=base, model=payload["model"], job=usage_job, stage=usage_stage,
                    latency_ms=latency_ms, status="error", http_status=r.status_code, error=r.text[:300],
                    has_api_key=has_key,
                )
                raise RuntimeError(f"大模型 API HTTP {r.status_code}: {r.text[:500]}")
            data = r.json()
            msg = (data.get("choices") or [{}])[0].get("message") or {}
            # Qwen3 等思考模型可能把 <think>…</think> 混在正文里
            text = re.sub(r"<think>[\s\S]*?</think>", "", msg.get("content") or "").strip()
            if not text:
                text = (msg.get("reasoning_content") or "").strip()
            if not text:
                usagemod.record(
                    base_url=base,
                    model=str(data.get("model") or payload["model"]),
                    usage=data.get("usage"),
                    job=usage_job,
                    stage=usage_stage,
                    latency_ms=latency_ms,
                    status="error",
                    http_status=200,
                    error="大模型返回空内容",
                    has_api_key=has_key,
                )
                raise RuntimeError(f"大模型返回空内容: {str(data)[:400]}")
            usagemod.record(
                base_url=base,
                model=str(data.get("model") or payload["model"]),
                usage=data.get("usage"),
                job=usage_job,
                stage=usage_stage,
                latency_ms=latency_ms,
                status="ok",
                http_status=200,
                has_api_key=has_key,
            )
            return text
        except LLMAuthError:
            raise
        except requests.exceptions.RequestException as e:
            last_err = e
            if attempt < retries:
                time.sleep(5 * attempt)
    usagemod.record(
        base_url=base, model=payload["model"], job=usage_job, stage=usage_stage,
        status="error", http_status=last_status, error=str(last_err or "")[:300],
        has_api_key=has_key,
    )
    raise RuntimeError(f"大模型 API 调用失败（重试 {retries} 次）: {last_err}")


def _chat(cfg_llm: dict, messages: list[dict], cancel: "futures.Event | None" = None) -> str:
    """调用大模型 Chat Completion；云端鉴权/端点失败时自动兜底复用仓库 api_config.json。"""
    try:
        return _chat_once(cfg_llm, messages, cancel)
    except Exception as err:
        msg = str(err)
        if "已取消" in msg or "格式无效" in msg:
            raise
        if (cfg_llm.get("provider") or "").lower() == "local" or cfg_llm.get("_no_fallback"):
            raise
        fb = repo_api_llm_cfg(cfg_llm)
        if fb is None:
            raise
        cur_sig = (
            (cfg_llm.get("base_url") or "").rstrip("/"),
            cfg_llm.get("model") or "",
            (cfg_llm.get("api_key") or "").strip(),
        )
        fb_sig = (fb["base_url"].rstrip("/"), fb["model"], fb["api_key"])
        if fb_sig == cur_sig:
            raise
        out = _chat_once(fb, messages, cancel)
        cfg_llm["_resolved_model"] = fb["model"]
        return out


# ---------------------------------------------------------------- prompt ---

STYLE_DESC = {
    "course": "课程笔记（面向复习：突出知识点、概念定义、论证逻辑与例子，条理清晰）",
    "meeting": "会议纪要（突出议题、讨论要点、结论、待办事项）",
    "general": "内容总结（突出主题脉络、核心观点与结论）",
    "lecture_tech": "技术讲座总结（突出技术原理、方案对比、实践建议）",
}

MAP_PROMPT = """你是一名专业的中文课程讲义整理专家。下面是视频《{title}》第 {i}/{n} 段的语音转写稿（每行以 [时间] 开头）。
请输出这一段的详细笔记，要求：
1. 使用简体中文，按时间与逻辑顺序完整提炼本段讲述的主题、定义、定理、论证过程、关键例证与结论；
2. 采用客观严谨的课程讲义语言，不要写“转写稿称”“本段提到”等元叙述；若语音识别存在明显同音笔误（如将“黎曼”误写为“伊曼”），请结合学科语境修正为规范写法，但不得虚构未讲过的内容；
3. 保留专有名词、人名、作品名、术语的原文写法；剔除口语重复与寒暄；
4. 在每条核心论述或段落末尾标注对应时间，如（12:03-15:40）；
5. 数学公式与符号表达式的写法（重要）：行内公式一律用 $...$ 包裹（如 $f(x)=x^2$、$\\{x\\in S:P(x)\\}$），独立成行的公式用 $$...$$ 包裹；禁止使用 \\( \\) 或 \\[ \\] 定界；零散的单个符号（如 ∈、∀、∅）可保留 Unicode 写法；公式内不得出现中文汉字——需要中文说明时写在公式后面的括号里，且不要用 \\text 包裹中文；
6. 直接输出笔记，不要开场白。{extra_note}

转写稿：
{chunk}
"""

REDUCE_PROMPT = """下面是视频《{title}》（时长 {duration}，共 {n} 段）各段语音的笔记，按时间顺序排列。
请将其整合成一份完整的{style}，Markdown 格式，风格贴近正式大学课程讲义（Lecture2TeX 风格），要求：
1. 使用简体中文，语气温润、严谨、连贯，像可读的正式讲义正文一样展开；严禁出现“转写称”“摘要转写中提到”“转写稿说”等元叙述，遇到明显 ASR 同音笔误请结合上下文学科知识自然修正，但不得虚构未讲过的事实、数据或人名；
2. 结构固定为以下四个二级标题（标题文字保持简洁，不要把括号里的说明写进标题）：
   - `## 一句话总结`（1-2 句连贯自然段概括全讲主线）
   - `## 内容脉络`（主体讲解部分，按主题用 `### 标题（mm:ss-mm:ss）` 分节）
   - `## 关键要点`（用简洁编号或分条列出核心知识点，便于考前速览）
   - `## 值得记住的话`（用简洁分条摘录原话中的金句/重要结论，没有可省略此节）
3. `## 内容脉络` 的写作规范（非常重要）：
   - **必须以连续流畅的自然段行文**（每段 2-4 句，段落之间逻辑衔接自然），**禁止用 `- ` / `* ` 无序列表逐条罗列正文**（仅在确实需要列举若干并列公理或分步算法时才可少量使用编号列表）；
   - 遇到明确的定义、定理、命题、引理、推论或典型例题时，可另起一段以 `**定义（名称）**：`、`**定理（名称）**：`、`**命题（名称）**：`、`**例（名称）**：` 开头展开，关键公式用 `$$...$$` 独立展示；
   - 在每个核心陈述句或自然段末尾附上对应时间戳，例如 `……从而得到域的公理化定义（38:12-46:50）。`，把时间戳放在句末而非句首；
4. 数学公式与符号表达式的写法（重要）：行内公式一律用 $...$ 包裹（如 $f(x)=x^2$、$A\\cup B$、$2^E$），独立成行的公式用 $$...$$ 包裹；禁止使用 \\( \\) 或 \\[ \\] 定界；零散的单个符号（如 ∈、∀、∅、ℵ₀）可保留 Unicode 写法；公式内不得出现中文汉字——需要中文说明时写在公式后面的括号里，且不要用 \\text 包裹中文；
5. 直接输出 Markdown 正文，不要额外解释、不要用代码块包裹全文。{extra}

各段笔记：
{joined}
"""

DIRECT_PROMPT = """下面是视频《{title}》（时长 {duration}）的完整语音转写稿（每行以 [时间] 开头）。
请将其整理成{style}，Markdown 格式，风格贴近正式大学课程讲义（Lecture2TeX 风格），要求：
1. 使用简体中文，语气温润、严谨、连贯，像可读的正式讲义正文一样展开；严禁出现“转写称”“转写稿说”等元叙述，剔除口语冗余，遇到明显 ASR 同音笔误请结合上下文学科知识自然修正，但不得虚构事实、数据或人名；
2. 结构固定为以下四个二级标题（标题文字保持简洁，不要把括号里的说明写进标题）：
   - `## 一句话总结`（1-2 句连贯自然段概括全讲主线）
   - `## 内容脉络`（主体讲解部分，按主题用 `### 标题（mm:ss-mm:ss）` 分节）
   - `## 关键要点`（用简洁编号或分条列出核心知识点，便于考前速览）
   - `## 值得记住的话`（用简洁分条摘录原话中的金句/重要结论，没有可省略此节）
3. `## 内容脉络` 的写作规范（非常重要）：
   - **必须以连续流畅的自然段行文**（每段 2-4 句，段落之间逻辑衔接自然），**禁止用 `- ` / `* ` 无序列表逐条罗列正文**（仅在确实需要列举若干并列公理或分步算法时才可少量使用编号列表）；
   - 遇到明确的定义、定理、命题、引理、推论或典型例题时，可另起一段以 `**定义（名称）**：`、`**定理（名称）**：`、`**命题（名称）**：`、`**例（名称）**：` 开头展开，关键公式用 `$$...$$` 独立展示；
   - 在每个核心陈述句或自然段末尾附上对应时间戳，例如 `……从而得到域的公理化定义（38:12-46:50）。`，把时间戳放在句末而非句首；
4. 数学公式与符号表达式的写法（重要）：行内公式一律用 $...$ 包裹（如 $f(x)=x^2$、$A\\cup B$、$2^E$），独立成行的公式用 $$...$$ 包裹；禁止使用 \\( \\) 或 \\[ \\] 定界；零散的单个符号（如 ∈、∀、∅、ℵ₀）可保留 Unicode 写法；公式内不得出现中文汉字——需要中文说明时写在公式后面的括号里，且不要用 \\text 包裹中文；
5. 直接输出 Markdown 正文，不要额外解释、不要用代码块包裹全文。{extra}

转写稿：
{chunk}
"""


def _extra_block(extra: str) -> str:
    extra = (extra or "").strip()
    if not extra:
        return ""
    return ("\n6. 用户对这份总结提出了额外要求，请务必优先满足：\n   " +
            "\n   ".join(extra.splitlines()))


def _extra_note_map(extra: str) -> str:
    extra = (extra or "").strip()
    if not extra:
        return ""
    return (f"\n8. 此外，用户特别关注以下方面，请在摘要中优先、完整保留相关内容：{extra}")


# ------------------------------------------------------------- chunking ---

def make_chunks(segments: list[dict], chunk_chars: int = 6000) -> list[list[dict]]:
    """把 segment 列表聚合成若干块（确定性切分，保证续传一致）。"""
    chunks: list[list[dict]] = []
    cur: list[dict] = []
    size = 0
    for seg in segments:
        cur.append(seg)
        size += len(seg["text"])
        if size >= chunk_chars:
            chunks.append(cur)
            cur, size = [], 0
    if cur:
        chunks.append(cur)
    return chunks


def _chunk_text(title: str, chunk: list[dict]) -> str:
    from .utils import build_txt
    return build_txt(chunk)


# ------------------------------------------------------------- pipeline ---

def summarize_transcript(
    segments: list[dict],
    title: str,
    duration: float,
    style: str,
    llm_cfg: dict,
    blocks_dir: Path,
    cancel=None,
    on_log: Callable[[str], None] = lambda m: None,
    on_progress: Callable[[float], None] = lambda p: None,
    extra_request: str = "",
) -> tuple[str, list[str]]:
    """转写稿 -> 总结 markdown。返回 (summary_md, 分块摘要列表)。
    blocks_dir 下已有 blk_XXX.md 的块会直接复用（断点续传）。"""
    blocks_dir.mkdir(parents=True, exist_ok=True)
    style = STYLE_DESC.get(style, STYLE_DESC["general"])
    extra_note_map = _extra_note_map(extra_request)  # 分块阶段：提醒优先保留关注点
    extra_block = _extra_block(extra_request)        # 汇总阶段：完整注入要求
    chunk_chars = int(llm_cfg.get("chunk_chars", 6000))
    chunks = make_chunks(segments, chunk_chars)
    on_log(f"转写稿共 {len(segments)} 段 / {sum(len(s['text']) for s in segments)} 字，"
           f"按 {chunk_chars} 字切分为 {len(chunks)} 块")

    def _stage_cfg(stage_label: str) -> dict:
        c = dict(llm_cfg)
        c["_usage_job"] = title
        c["_usage_stage"] = stage_label
        return c

    def _sync_resolved(c: dict) -> None:
        if c.get("_resolved_model"):
            llm_cfg["_resolved_model"] = c["_resolved_model"]

    def do_block(i: int, chunk: list[dict]) -> str:
        cache = blocks_dir / f"blk_{i:03d}.md"
        if cache.exists() and cache.stat().st_size > 0:
            text = cache.read_text(encoding="utf-8")
            on_log(f"块 {i + 1}/{len(chunks)}：使用已有缓存 {cache.name}")
            return text
        t0, t1 = chunk[0]["start"], chunk[-1]["end"]
        prompt = _fmt(MAP_PROMPT, title=title, i=i + 1, n=len(chunks),
                                   chunk=_chunk_text(title, chunk),
                                   extra_note=extra_note_map)
        if cancel is not None and cancel.is_set():
            raise RuntimeError("已取消")
        on_log(f"块 {i + 1}/{len(chunks)}（{fmt_dur(t0)}-{fmt_dur(t1)}，"
               f"{sum(len(s['text']) for s in chunk)} 字）→ 调用大模型 API（{llm_cfg.get('model')}）…")
        c = _stage_cfg("纯语音总结 · 分块摘要")
        text = _chat(c, [{"role": "user", "content": prompt}], cancel)
        _sync_resolved(c)
        cache.write_text(text, encoding="utf-8")
        on_log(f"块 {i + 1}/{len(chunks)} 完成（{len(text)} 字）")
        return text

    if len(chunks) <= 1:
        # 短转写稿：直接整篇总结
        on_progress(0.5)
        prompt = _fmt(DIRECT_PROMPT, title=title, duration=fmt_dur(duration),
                                      style=style, chunk=_chunk_text(title, segments),
                                      extra=extra_block)
        c = _stage_cfg("纯语音总结")
        summary = _chat(c, [{"role": "user", "content": prompt}], cancel)
        _sync_resolved(c)
        on_progress(1.0)
        return summary, []

    # map：并发分块摘要
    summaries: list[str | None] = [None] * len(chunks)
    done = 0
    workers = max(1, int(llm_cfg.get("max_workers", 2)))
    with futures.ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {ex.submit(do_block, i, c): i for i, c in enumerate(chunks)}
        for fut in futures.as_completed(futs):
            i = futs[fut]
            summaries[i] = fut.result()  # 异常向上抛
            done += 1
            on_progress(done / len(chunks) * 0.85)
            if cancel is not None and cancel.is_set():
                raise RuntimeError("已取消")

    # reduce：汇总
    on_log(f"全部分块完成，汇总为最终{('总结')}…")
    joined = "\n\n".join(
        f"### 第 {i + 1} 段（{fmt_dur(chunks[i][0]['start'])}-{fmt_dur(chunks[i][-1]['end'])}）\n{s}"
        for i, s in enumerate(summaries) if s
    )
    prompt = _fmt(REDUCE_PROMPT, title=title, duration=fmt_dur(duration),
                                  n=len(chunks), style=style, joined=joined,
                                  extra=extra_block)
    c_red = _stage_cfg("纯语音总结 · 汇总成稿")
    final = _chat(c_red, [{"role": "user", "content": prompt}], cancel)
    _sync_resolved(c_red)
    on_progress(1.0)
    return final, [s or "" for s in summaries]
