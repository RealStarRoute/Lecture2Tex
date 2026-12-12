# -*- coding: utf-8 -*-
"""ASR 课堂作业 / 考试重点 / 事务提醒提炼器。

工作流：
1. 规则预筛：从 asr.json 毫秒级捞出疑似作业/考试/事务候选片段（附前后 1 句上下文）；
2. LLM 精炼纠错：仅把候选片段送给轻量文本模型，纠正 ASR 错别字、剔除纯讲课误报，
   每条凝练为 ≤ 28 字的一句话提醒；
3. 持久化缓存：写入 <讲次目录>/classroom_alerts.json（按 asr.json mtime 失效），
   前端默认只展示已精炼的干净提醒，绝不把杂乱原始 ASR 原文直接堆在界面上。
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from . import config as cfgmod
from . import summarize, vault

ALERTS_FILENAME = "classroom_alerts.json"

_ICON_LABEL = {
    "homework": ("📝", "作业"),
    "exam": ("🎯", "考试/重点"),
    "admin": ("📢", "事务"),
}

# 候选预筛规则（略宽，交由 LLM 做精准去伪与纠错凝练）
_CANDIDATE_RULES: list[tuple[str, re.Pattern[str]]] = [
    (
        "homework",
        re.compile(
            r"(?:交作业|布置作业|本周作业|这周作业|下周作业|作业题|课后作业|课后题|思考题|"
            r"习题\s*\d|第[一二三四五六七八九十\d]+章.*(?:作业|习题)|"
            r"(?:周五|周四|周三|周二|周一|周末|下周|明天|今晚).{0,8}(?:交|提交|截止|补交)|"
            r"deadline|ddl|留作作业|当作业)",
            re.I,
        ),
    ),
    (
        "exam",
        re.compile(
            r"(?:期中考试|期末考试|期中考|期末考|随堂测|小测|必考|常考|爱考|考过|会考|"
            r"考试范围|考试重点|开卷|闭卷|压轴题|大题|扣分)",
            re.I,
        ),
    ),
    (
        "admin",
        re.compile(
            r"(?:调课|补课|停课|放假|习题课|答疑时间|助教答疑|签到|点名|实验报告|大作业|分组|课程论文)",
            re.I,
        ),
    ),
]

_DISTILL_SYSTEM = (
    "你是严谨的高校课程助教。下面给出某堂课语音转写（ASR）中可能包含作业、考试安排或课堂事务的候选片段。"
    "语音转写通常存在同音错别字、断句混乱和口语赘词，且部分片段只是普通讲课误触关键词。\n"
    "请你：\n"
    "1. 严格剔除普通讲课内容（非明确作业布置、非考试范围/考点说明、非调课/答疑/实验等事务的误报一律删除）；\n"
    "2. 纠正明显的语音识别错别字（如把同音错字改回正确课程用语）；\n"
    "3. 合并重复提及的同一事项，每条凝练成一句干净书面语（不超过 28 个字），不要口语废话；\n"
    "4. 只输出严格的 JSON 数组，不要 Markdown 代码块或任何解释。格式：\n"
    '[{"kind":"homework|exam|admin","time_sec":123,"text":"不超过28字的精炼提醒"}]\n'
    "若没有任何真正有价值的作业/考试/事务提醒，输出空数组 []。"
)


def fmt_ts(sec: float) -> str:
    s = max(0, int(sec))
    h, rem = divmod(s, 3600)
    m, sec_i = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{sec_i:02d}" if h else f"{m:02d}:{sec_i:02d}"


def _load_asr_segments(asr_path: Path) -> list[tuple[float, str]]:
    try:
        raw = json.loads(asr_path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return []
    segs = raw if isinstance(raw, list) else raw.get("segments") or raw.get("utterances") or []
    out: list[tuple[float, str]] = []
    for seg in segs:
        if not isinstance(seg, dict):
            continue
        txt = str(seg.get("text") or "").strip()
        if not txt or len(txt) < 3:
            continue
        t = seg.get("start")
        if t is None:
            t = seg.get("t0") or seg.get("begin_time") or 0.0
        try:
            t_f = float(t)
            if t_f > 43200:
                t_f /= 1000.0
        except (TypeError, ValueError):
            t_f = 0.0
        out.append((t_f, txt))
    return out


def extract_candidate_snippets(ldir: Path, *, max_candidates: int = 16) -> list[dict[str, Any]]:
    """从 asr.json 预筛候选片段（附前后 1 句上下文，供 LLM 纠错与精炼）。"""
    asr_path = ldir / "asr.json"
    if not asr_path.is_file():
        return []
    segs = _load_asr_segments(asr_path)
    hits: list[dict[str, Any]] = []
    for idx, (t_sec, txt) in enumerate(segs):
        hit_kind = None
        for kind, pat in _CANDIDATE_RULES:
            if pat.search(txt):
                hit_kind = kind
                break
        if hit_kind is None:
            continue
        # 20 秒内合并为一个窗口
        if hits and abs(t_sec - hits[-1]["time_sec"]) <= 20.0:
            if txt not in hits[-1]["context"]:
                hits[-1]["context"] = (hits[-1]["context"] + " " + txt).strip()[:240]
            continue
        parts = []
        if idx > 0 and abs(t_sec - segs[idx - 1][0]) <= 10.0:
            parts.append(segs[idx - 1][1])
        parts.append(txt)
        if idx + 1 < len(segs) and abs(segs[idx + 1][0] - t_sec) <= 10.0:
            parts.append(segs[idx + 1][1])
        hits.append({
            "kind": hit_kind,
            "time_sec": round(t_sec, 1),
            "time_str": fmt_ts(t_sec),
            "context": " ".join(parts).strip()[:240],
        })
        if len(hits) >= max_candidates:
            break
    return hits


def _normalize_alerts(items: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    seen_txt: set[str] = set()
    for it in items:
        if not isinstance(it, dict):
            continue
        kind = str(it.get("kind") or "admin").strip().lower()
        if kind not in _ICON_LABEL:
            kind = "admin"
        txt = re.sub(r"\s+", " ", str(it.get("text") or "").strip())
        if not txt or len(txt) < 4:
            continue
        norm = re.sub(r"[，。、！？,.\s]+", "", txt)
        if norm in seen_txt:
            continue
        seen_txt.add(norm)
        try:
            t_sec = min(86400.0, max(0.0, float(it.get("time_sec") or 0.0)))
        except (TypeError, ValueError, OverflowError):
            t_sec = 0.0
        icon, label = _ICON_LABEL[kind]
        out.append({
            "kind": kind,
            "icon": icon,
            "label": label,
            "time_sec": round(t_sec, 1),
            "time_str": fmt_ts(t_sec),
            "text": txt[:60],
        })
    prio = {"homework": 0, "exam": 1, "admin": 2}
    out.sort(key=lambda x: (prio.get(x["kind"], 9), x["time_sec"]))
    return out[:8]


def _parse_json_array(raw: str) -> list[dict[str, Any]]:
    s = (raw or "").strip()
    m = re.search(r"\[.*\]", s, re.S)
    if not m:
        return []
    try:
        parsed = json.loads(m.group(0))
        return parsed if isinstance(parsed, list) else []
    except Exception:
        return []


def get_cached_alerts(ldir: Path) -> list[dict[str, Any]] | None:
    """读取已精炼缓存的 classroom_alerts.json；未精炼或已过期返回 None。"""
    cache_path = ldir / ALERTS_FILENAME
    asr_path = ldir / "asr.json"
    if not cache_path.is_file():
        return None
    try:
        doc = json.loads(cache_path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return None
    if not asr_path.is_file() and not doc.get("alerts"):
        return None
    if asr_path.is_file() and doc.get("asr_mtime_ns") != asr_path.stat().st_mtime_ns:
        return None
    return _normalize_alerts(doc.get("alerts") or [])


def distill_lecture_alerts(
    ldir: Path,
    *,
    lecture_title: str = "",
    cfg: dict | None = None,
    force: bool = False,
) -> list[dict[str, Any]]:
    """对单讲候选 ASR 片段调用轻量 LLM 纠错去伪并凝练，结果缓存到 classroom_alerts.json。"""
    if not force:
        cached = get_cached_alerts(ldir)
        if cached is not None:
            return cached

    asr_path = ldir / "asr.json"
    mtime_ns = asr_path.stat().st_mtime_ns if asr_path.is_file() else 0
    candidates = extract_candidate_snippets(ldir)
    cache_path = ldir / ALERTS_FILENAME

    if not candidates:
        cache_path.write_text(
            json.dumps({"asr_mtime_ns": mtime_ns, "distilled": True, "alerts": []}, ensure_ascii=False, indent=2),
            encoding="utf-8",
        )
        return []

    llm_cfg = dict(summarize.resolve_summary_llm(cfg or cfgmod.load()))
    llm_cfg["temperature"] = 0.1
    llm_cfg["_usage_job"] = lecture_title or ldir.name
    llm_cfg["_usage_stage"] = "课堂提醒提炼"

    lines = [
        f"- [{c['time_str']} | time_sec={c['time_sec']}] ({c['kind']}) {c['context']}"
        for c in candidates
    ]
    user_msg = f"课程讲次：{lecture_title or ldir.name}\n候选转写片段：\n" + "\n".join(lines)
    raw_reply = summarize._chat(
        llm_cfg,
        [
            {"role": "system", "content": _DISTILL_SYSTEM},
            {"role": "user", "content": user_msg},
        ],
        None,
    )
    alerts = _normalize_alerts(_parse_json_array(raw_reply))
    cache_path.write_text(
        json.dumps({"asr_mtime_ns": mtime_ns, "distilled": True, "alerts": alerts}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return alerts


def get_all_cached_alerts(course_id: str | None = None) -> dict[str, list[dict[str, Any]]]:
    """批量读取已精炼缓存的课堂提醒（绝不返回未纠错的原始 ASR 片段）。"""
    out: dict[str, list[dict[str, Any]]] = {}
    for lec in vault.list_lectures():
        if course_id and lec["course_id"] != course_id and lec["course"] != course_id:
            continue
        ldir = vault.resolve_lecture_dir(lec["id"])
        if ldir is None:
            continue
        cached = get_cached_alerts(ldir)
        if cached:
            out[lec["id"]] = cached
    return out
