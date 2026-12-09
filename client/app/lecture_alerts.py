# -*- coding: utf-8 -*-
"""翘课/走神救命条：从 asr.json 自动抽取老师提过的作业、考试重点与课堂事务提醒。

零 API 成本、纯本地毫秒级规则扫描 + mtime 缓存。
"""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from . import vault

# (类别键, 图标, 标签, 正向触发正则)
_RULES: list[tuple[str, str, str, re.Pattern[str]]] = [
    (
        "homework",
        "📝",
        "作业",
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
        "🎯",
        "考试/重点",
        re.compile(
            r"(?:期中考试|期末考试|期中考|期末考|随堂测|小测|必考|常考|爱考|考过|会考|"
            r"考试范围|考试重点|重点掌握|开卷|闭卷|压轴题|大题|扣分|容易错|易错点|"
            r"记住这个结论|非常重要|千万不要忘)",
            re.I,
        ),
    ),
    (
        "admin",
        "📢",
        "事务",
        re.compile(
            r"(?:调课|补课|停课|放假|习题课|答疑时间|助教答疑|签到|点名|实验报告|大作业|分组|课程论文)",
            re.I,
        ),
    ),
]

# 过滤常见误报（如数学里“作为…”、“思考一下…”）
_NOISE_RE = re.compile(r"^(?:嗯|啊|呃|好|那|那么|这个|就是|对|对吧|行|OK)[，。,\s]*$")

# 内存缓存：{str(asr_path): (mtime_ns, alerts_list)}
_CACHE: dict[str, tuple[int, list[dict[str, Any]]]] = {}


def _fmt_ts(sec: float) -> str:
    s = max(0, int(sec))
    h, rem = divmod(s, 3600)
    m, sec_i = divmod(rem, 60)
    return f"{h:d}:{m:02d}:{sec_i:02d}" if h else f"{m:02d}:{sec_i:02d}"


def _load_asr_segments(asr_path: Path) -> list[tuple[float, str]]:
    try:
        raw = json.loads(asr_path.read_text(encoding="utf-8", errors="replace"))
    except Exception:
        return []
    segs = raw.get("segments") or raw.get("utterances") or (raw if isinstance(raw, list) else [])
    out: list[tuple[float, str]] = []
    for seg in segs:
        if not isinstance(seg, dict):
            continue
        txt = str(seg.get("text") or "").strip()
        if not txt or len(txt) < 4 or _NOISE_RE.match(txt):
            continue
        t = seg.get("start")
        if t is None:
            t = seg.get("t0") or seg.get("begin_time") or 0.0
        try:
            t_f = float(t)
            # 某些格式是毫秒
            if t_f > 43200:
                t_f /= 1000.0
        except (TypeError, ValueError):
            t_f = 0.0
        out.append((t_f, txt))
    return out


def extract_lecture_alerts(ldir: Path, *, max_alerts: int = 8) -> list[dict[str, Any]]:
    """从单讲目录的 asr.json 抽取作业/考试/事务提醒（带时间戳与去重合并）。"""
    asr_path = ldir / "asr.json"
    if not asr_path.is_file():
        return []
    try:
        mtime = asr_path.stat().st_mtime_ns
    except OSError:
        return []

    key = str(asr_path)
    cached = _CACHE.get(key)
    if cached and cached[0] == mtime:
        return cached[1][:max_alerts]

    segs = _load_asr_segments(asr_path)
    hits: list[dict[str, Any]] = []

    for idx, (t_sec, txt) in enumerate(segs):
        matched_rule = None
        for kind, icon, label, pat in _RULES:
            if pat.search(txt):
                matched_rule = (kind, icon, label)
                break
        if matched_rule is None:
            continue

        kind, icon, label = matched_rule
        # 合并紧邻 15 秒内同类别的连续提醒
        if hits and hits[-1]["kind"] == kind and abs(t_sec - hits[-1]["time_sec"]) <= 18.0:
            prev = hits[-1]["text"]
            if len(prev) < 110 and txt not in prev:
                hits[-1]["text"] = (prev + " " + txt).strip()[:130]
            continue

        # 补一点后文上下文，避免单句太短看不懂
        snippet = txt
        if len(snippet) < 18 and idx + 1 < len(segs) and abs(segs[idx + 1][0] - t_sec) <= 8.0:
            snippet = (snippet + " " + segs[idx + 1][1]).strip()

        hits.append({
            "kind": kind,
            "icon": icon,
            "label": label,
            "time_sec": round(t_sec, 1),
            "time_str": _fmt_ts(t_sec),
            "text": snippet[:130],
        })

    # 优先级排序：作业 > 考试/重点 > 事务，同类别按时间序
    prio = {"homework": 0, "exam": 1, "admin": 2}
    hits.sort(key=lambda x: (prio.get(x["kind"], 9), x["time_sec"]))
    _CACHE[key] = (mtime, hits)
    return hits[:max_alerts]


def get_lecture_alerts(lecture_id: str, *, max_alerts: int = 8) -> list[dict[str, Any]]:
    ldir = vault.resolve_lecture_dir(lecture_id)
    if ldir is None:
        return []
    return extract_lecture_alerts(ldir, max_alerts=max_alerts)


def get_all_lectures_alerts(course_id: str | None = None) -> dict[str, list[dict[str, Any]]]:
    """批量返回课程（或全部）各讲次的课堂提醒，供「课程讲义」页一次拉取。"""
    out: dict[str, list[dict[str, Any]]] = {}
    for lec in vault.list_lectures():
        if course_id and lec["course_id"] != course_id and lec["course"] != course_id:
            continue
        ldir = vault.resolve_lecture_dir(lec["id"])
        if ldir is None:
            continue
        alerts = extract_lecture_alerts(ldir, max_alerts=6)
        if alerts:
            out[lec["id"]] = alerts
    return out
