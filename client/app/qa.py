# -*- coding: utf-8 -*-
"""有问必答（本地讲义 + 考点库 RAG 问答引擎）。

工作流：
1. 从本地 Vault（fuse.json 讲义段落/公式）+ 考点库（exam_imports.sqlite3）检索 Top-K 相关片段，
   每个片段携带精确的 vault_id / t_start / reader_url 溯源信息；
2. 优先读取「设置」页（client/config.json）的 LLM API 配置；未填写时自动复用仓库
   steps/03_ocr/api_config.json 的文本模型配置（绝不打印/泄露 API Key）；
3. 若无可用 Key 或接口不可达，优雅降级返回基于本地讲义的精准摘录，并附完整溯源跳转。
"""
from __future__ import annotations

import json
import re
import time
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any

from . import config as cfgmod
from . import readonly, vault

ROOT = Path(__file__).resolve().parent.parent
REPO_ROOT = ROOT.parent
DATA = ROOT / "data"
HISTORY_FILE = DATA / "qa_history.json"
MAX_HISTORY = 60

_PLACEHOLDER_PAT = re.compile(r"^(?:sk-)?(?:xxx+|your[_-]?key|placeholder|这里填写|请填写)", re.I)


def _is_valid_key(key: str) -> bool:
    s = (key or "").strip()
    if len(s) < 8:
        return False
    if _PLACEHOLDER_PAT.search(s):
        return False
    if any(ord(ch) > 127 for ch in s):
        return False
    return True


def resolve_llm_candidates() -> list[dict[str, Any]]:
    """按优先级返回所有可用的 LLM 配置候选：设置页 > 仓库 steps/03_ocr/api_config.json。"""
    cands: list[dict[str, Any]] = []
    seen: set[tuple[str, str, str]] = set()

    def _add(item: dict[str, Any]) -> None:
        sig = (item["base_url"], item["model"], item["api_key"])
        if sig not in seen:
            seen.add(sig)
            cands.append(item)

    cfg = cfgmod.load()
    llm = cfg.get("llm") or {}
    key = str(llm.get("api_key") or "").strip()
    base = str(llm.get("base_url") or "").strip()
    model = str(llm.get("model") or "").strip()
    if _is_valid_key(key) and base and model:
        _add({
            "ready": True,
            "source": "settings",
            "source_label": "客户端设置",
            "base_url": base.rstrip("/"),
            "model": model,
            "api_key": key,
        })

    # 自动兜底复用仓库 steps/03_ocr/api_config.json（仅服务端读取，绝不回传给前端）
    repo_cfg_path = REPO_ROOT / "steps" / "03_ocr" / "api_config.json"
    if repo_cfg_path.is_file():
        try:
            raw = json.loads(repo_cfg_path.read_text(encoding="utf-8"))
            r_key = str(raw.get("api_key") or "").strip()
            r_base = str(raw.get("base_url") or "").strip()
            r_model = str(raw.get("text_model") or raw.get("model") or "").strip()
            if _is_valid_key(r_key) and r_base and r_model:
                _add({
                    "ready": True,
                    "source": "repo_api_config",
                    "source_label": "仓库默认文本模型",
                    "base_url": r_base.rstrip("/"),
                    "model": r_model,
                    "api_key": r_key,
                })
        except Exception:
            pass

    return cands


def resolve_llm_config() -> dict[str, Any]:
    """解析首选可用 LLM 配置：设置页 > 仓库 steps/03_ocr/api_config.json > none。"""
    cands = resolve_llm_candidates()
    if cands:
        return cands[0]
    cfg = cfgmod.load()
    llm = cfg.get("llm") or {}
    base = str(llm.get("base_url") or "").strip()
    model = str(llm.get("model") or "").strip()
    return {
        "ready": False,
        "source": "none",
        "source_label": "未配置 API（离线检索模式）",
        "base_url": base.rstrip("/") if base else "",
        "model": model,
        "api_key": "",
    }


def status() -> dict[str, Any]:
    """返回前端可用的状态摘要（绝不包含 api_key）。"""
    c = resolve_llm_config()
    return {
        "ready": c["ready"],
        "source": c["source"],
        "source_label": c["source_label"],
        "model": c["model"],
    }


def _terms(text: str) -> set[str]:
    s = (text or "").lower()
    words = set(re.findall(r"[a-z0-9_\\]+", s))
    cjk = re.findall(r"[\u4e00-\u9fff]+", s)
    for seg in cjk:
        if len(seg) <= 2:
            words.add(seg)
        else:
            words.add(seg)
            for i in range(len(seg) - 1):
                words.add(seg[i:i + 2])
    return {w for w in words if len(w) >= 2 or ("\u4e00" <= w <= "\u9fff")}


def _score_text(q_terms: set[str], raw_q: str, hay: str, title: str = "") -> float:
    if not hay:
        return 0.0
    low = hay.lower()
    score = 0.0
    if raw_q and raw_q in low:
        score += 6.0
    if raw_q and title and raw_q in title.lower():
        score += 4.0
    t_hay = _terms(hay)
    overlap = q_terms & t_hay
    score += len(overlap) * 1.4
    if title:
        t_title = _terms(title)
        score += len(q_terms & t_title) * 2.2
    return score


def _fmt_ts(sec: float | int | None) -> str:
    if sec is None:
        return ""
    t = max(0, int(sec))
    h, rem = divmod(t, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def retrieve_context(
    query: str,
    *,
    course_id: str | None = None,
    vault_id: str | None = None,
    point_id: str | None = None,
    top_k: int = 6,
) -> list[dict[str, Any]]:
    """从本地 Vault 讲义与考点库召回最相关的 Top-K 溯源片段。"""
    q = (query or "").strip()
    raw_q = q.lower()
    q_terms = _terms(q)
    candidates: list[tuple[float, dict[str, Any]]] = []

    # 1. 考点库召回
    pts = readonly.exam_points(course=course_id or None).get("points", [])
    for p in pts:
        pid = p.get("id") or ""
        hay = " ".join(str(p.get(k) or "") for k in ("title", "summary", "source_text", "lecture_title", "course"))
        sc = _score_text(q_terms, raw_q, hay, str(p.get("title") or ""))
        if point_id and pid == point_id:
            sc += 50.0
        if vault_id and p.get("vault_id") == vault_id:
            sc += 4.0
        if sc <= 0 and not (point_id and pid == point_id):
            continue
        vid = p.get("vault_id") or ""
        t_start = p.get("start")
        rurl = f"/reader.html?vault={urllib.parse.quote(vid)}&tab=pdf" + (f"&t={int(t_start)}" if t_start is not None else "") if vid else ""
        candidates.append((sc + 0.8, {
            "kind": "exam",
            "point_id": pid,
            "vault_id": vid,
            "course_id": p.get("course_id") or "",
            "course": p.get("course") or "",
            "title": p.get("title") or "考点",
            "section": p.get("lecture_title") or p.get("document") or "",
            "t_start": t_start,
            "time_label": _fmt_ts(t_start),
            "snippet": (p.get("summary") or p.get("source_text") or "")[:360],
            "reader_url": rurl,
        }))

    # 2. 本地 Vault 讲义（fuse.json）召回
    lectures = vault.list_lectures()
    for lec in lectures:
        lid = lec["id"]
        if vault_id and lid != vault_id:
            continue
        if course_id and not vault_id:
            if lec.get("course_id") != course_id and lec.get("course") != course_id:
                # 若选的是考点导入课程，名称可能一致，按名称兜底匹配
                if course_id.startswith("vault-") and lec.get("course_id") != course_id:
                    continue
        ldir = vault.resolve_lecture_dir(lid)
        if not ldir:
            continue
        fuse = vault._load_json(vault.lecture_content_dir(ldir) / "fuse.json")
        for sec in fuse.get("sections") or []:
            stitle = str(sec.get("title") or "")
            blocks = sec.get("blocks") or []
            lines = [str(b.get("text") or "").strip() for b in blocks if str(b.get("text") or "").strip()]
            body = "\n".join(lines)
            sc = _score_text(q_terms, raw_q, body, stitle)
            if vault_id and lid == vault_id and sc == 0 and lines:
                sc = 0.5  # 显式锁定讲次时保留若干核心节作为兜底上下文
            if sc <= 0:
                continue
            t0 = sec.get("t_start")
            if t0 is None and blocks:
                t0 = blocks[0].get("t")
            rurl = f"/reader.html?vault={urllib.parse.quote(lid)}&tab=pdf" + (f"&t={int(t0)}" if t0 is not None else "")
            candidates.append((sc, {
                "kind": "lecture",
                "point_id": "",
                "vault_id": lid,
                "course_id": lec.get("course_id") or "",
                "course": lec.get("course") or "",
                "title": lec.get("title") or lid,
                "section": stitle or lec.get("title") or lid,
                "t_start": t0,
                "time_label": _fmt_ts(t0),
                "snippet": body[:420],
                "reader_url": rurl,
            }))

    candidates.sort(key=lambda x: -x[0])
    out: list[dict[str, Any]] = []
    seen = set()
    for _, item in candidates:
        sig = (item["kind"], item["vault_id"], item["section"], item["title"])
        if sig in seen:
            continue
        seen.add(sig)
        out.append(item)
        if len(out) >= top_k:
            break
    return out


def chat_completion(
    messages: list[dict[str, str]],
    *,
    cfg: dict[str, Any] | None = None,
    timeout: float = 90.0,
    temperature: float = 0.3,
    max_tokens: int | None = None,
    disable_thinking: bool = False,
    usage_job: str = "",
    usage_stage: str = "有问必答",
) -> str:
    """通用 OpenAI 兼容文本对话调用（直连本机回环绕过代理，首选失败时自动切换备用配置，绝不打印密钥）。"""
    from . import usage as usagemod

    cands = [cfg] if (cfg and cfg.get("ready")) else []
    for extra in resolve_llm_candidates():
        if not any(
            x.get("base_url") == extra.get("base_url")
            and x.get("model") == extra.get("model")
            and x.get("api_key") == extra.get("api_key")
            for x in cands
        ):
            cands.append(extra)
    if not cands:
        raise RuntimeError("未配置可用的 LLM API Key")

    last_err: Exception | None = None
    last_cand: dict[str, Any] | None = None
    for c in cands:
        last_cand = c
        url = c["base_url"].rstrip("/") + "/chat/completions"
        host = (urllib.parse.urlparse(url).hostname or "").lower()
        opener = (
            urllib.request.build_opener(urllib.request.ProxyHandler({})).open
            if host in ("127.0.0.1", "localhost", "::1")
            else urllib.request.urlopen
        )

        def _call(use_no_think: bool) -> dict[str, Any]:
            body: dict[str, Any] = {
                "model": c["model"],
                "messages": messages,
                "temperature": temperature,
            }
            if max_tokens is not None:
                body["max_tokens"] = int(max_tokens)
            if use_no_think:
                body["thinking"] = {"type": "disabled"}
            req = urllib.request.Request(
                url,
                data=json.dumps(body, ensure_ascii=False).encode("utf-8"),
                method="POST",
                headers={
                    "Content-Type": "application/json",
                    "Authorization": f"Bearer {c['api_key']}",
                },
            )
            with opener(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))

        t0 = time.monotonic()
        has_key = (c.get("source") != "local") and usagemod.is_real_api_key(c.get("api_key"))
        try:
            try:
                data = _call(disable_thinking)
            except urllib.error.HTTPError as exc:
                if disable_thinking and exc.code in (400, 422):
                    data = _call(False)
                else:
                    raise
            latency_ms = int((time.monotonic() - t0) * 1000)
            choices = data.get("choices") or []
            if not choices:
                usagemod.record(
                    base_url=c["base_url"],
                    model=str(data.get("model") or c["model"]),
                    usage=data.get("usage"),
                    job=usage_job,
                    stage=usage_stage,
                    latency_ms=latency_ms,
                    status="error",
                    http_status=200,
                    error="模型未返回有效回答",
                    has_api_key=has_key,
                )
                last_err = RuntimeError("模型未返回有效回答")
                continue
            msg = choices[0].get("message") or {}
            content = str(msg.get("content") or "").strip()
            if not content:
                usagemod.record(
                    base_url=c["base_url"],
                    model=str(data.get("model") or c["model"]),
                    usage=data.get("usage"),
                    job=usage_job,
                    stage=usage_stage,
                    latency_ms=latency_ms,
                    status="error",
                    http_status=200,
                    error="模型返回空内容",
                    has_api_key=has_key,
                )
                last_err = RuntimeError("模型返回空内容")
                continue
            if cfg is not None:
                cfg["model"] = c["model"]
                cfg["source"] = c.get("source", cfg.get("source", ""))
            usagemod.record(
                base_url=c["base_url"],
                model=str(data.get("model") or c["model"]),
                usage=data.get("usage"),
                job=usage_job,
                stage=usage_stage,
                latency_ms=latency_ms,
                status="ok",
                http_status=200,
                has_api_key=has_key,
            )
            return content
        except Exception as exc:
            last_err = exc
            usagemod.record(
                base_url=c.get("base_url", ""),
                model=c.get("model", ""),
                job=usage_job,
                stage=usage_stage,
                latency_ms=int((time.monotonic() - t0) * 1000),
                status="error",
                http_status=getattr(exc, "code", None),
                error=str(exc)[:300],
                has_api_key=has_key,
            )
            continue

    raise last_err or RuntimeError("所有 LLM 配置均调用失败")


def _load_history() -> list[dict[str, Any]]:
    try:
        if HISTORY_FILE.is_file():
            data = json.loads(HISTORY_FILE.read_text(encoding="utf-8"))
            if isinstance(data, list):
                return data
    except Exception:
        pass
    return []


def _save_history(items: list[dict[str, Any]]) -> None:
    HISTORY_FILE.parent.mkdir(parents=True, exist_ok=True)
    tmp = HISTORY_FILE.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(items[-MAX_HISTORY:], ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(HISTORY_FILE)


def get_history() -> dict[str, Any]:
    return {"status": status(), "items": _load_history()}


def clear_history() -> dict[str, Any]:
    _save_history([])
    return {"ok": True}


def ask(
    question: str,
    *,
    course_id: str = "",
    vault_id: str = "",
    point_id: str = "",
    history: list[dict[str, str]] | None = None,
) -> dict[str, Any]:
    """回答学生提问，返回 Markdown 答案 + 可点击讲义/考点溯源引用并落盘历史。"""
    q = (question or "").strip()
    if not q:
        raise ValueError("请输入你的问题")
    citations = retrieve_context(
        q,
        course_id=course_id or None,
        vault_id=vault_id or None,
        point_id=point_id or None,
        top_k=6,
    )
    ctx_blocks = []
    for i, c in enumerate(citations, 1):
        where = f"{c['title']} · {c['section']}" + (f" ({c['time_label']})" if c["time_label"] else "")
        ctx_blocks.append(f"[{i}] {where}\n{c['snippet']}")
    ctx_text = "\n\n".join(ctx_blocks) if ctx_blocks else "（本地讲义库与考点库暂未命中直接相关段落，请结合课程基础知识作答并明确提示。）"

    llm_cfg = resolve_llm_config()
    mode = "llm"
    fallback_reason = ""
    if llm_cfg["ready"]:
        msgs: list[dict[str, str]] = [
            {
                "role": "system",
                "content": (
                    "你是 Lecture2TeX 课程学习助教，请用清晰、严谨的中文回答学生问题。"
                    "优先依据下方提供的本地讲义与考点摘录作答，并在关键结论后用 [1]、[2] 标注引用编号；"
                    "数学公式请使用 $...$ 或 $$...$$（LaTeX 语法）。不要编造未在资料中出现的页码或时间。"
                ),
            }
        ]
        for turn in (history or [])[-4:]:
            role = turn.get("role")
            text = str(turn.get("content") or "").strip()
            if role in ("user", "assistant") and text:
                msgs.append({"role": role, "content": text[:1200]})
        msgs.append({
            "role": "user",
            "content": f"【参考讲义与考点摘录】\n{ctx_text}\n\n【学生问题】\n{q}",
        })
        try:
            qa_scope = vault_id or course_id or (citations[0]["title"] if citations else "")
            answer = chat_completion(
                msgs,
                cfg=llm_cfg,
                usage_job=f"问答 · {qa_scope}" if qa_scope else "有问必答",
                usage_stage="有问必答",
            )
        except Exception as exc:
            mode = "offline_fallback"
            fallback_reason = f"AI 接口暂不可用（{exc}），已降级为本地讲义检索摘录"
            answer = _offline_answer(q, citations, fallback_reason)
    else:
        mode = "offline_fallback"
        fallback_reason = "尚未配置 LLM API Key（可在右上角「⚙ 设置」中填写），当前已返回本地讲义检索摘录"
        answer = _offline_answer(q, citations, fallback_reason)

    record = {
        "id": "qa-" + uuid.uuid4().hex[:10],
        "created_at": int(time.time()),
        "question": q,
        "answer": answer,
        "mode": mode,
        "model": llm_cfg["model"] if mode == "llm" else "local-retrieval",
        "fallback_reason": fallback_reason,
        "scope": {"course_id": course_id, "vault_id": vault_id, "point_id": point_id},
        "citations": citations,
    }
    items = _load_history()
    items.append(record)
    _save_history(items)
    return record


def _offline_answer(q: str, citations: list[dict[str, Any]], note: str) -> str:
    if not citations:
        return f"_{note}_\n\n未在本地讲义库与考点库中找到与「{q}」直接匹配的段落。建议先在「课程讲义」选择对应课程或放宽关键词。"
    lines = [f"_{note}_\n", f"根据本地讲义与考点库，为你找到 **{len(citations)}** 处最相关的原文依据："]
    for i, c in enumerate(citations, 1):
        loc = f"{c['title']} · {c['section']}" + (f" [{c['time_label']}]" if c["time_label"] else "")
        lines.append(f"\n**[{i}] {loc}**\n> {c['snippet'].replace(chr(10), ' ')}")
    return "\n".join(lines)
