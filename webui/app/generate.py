# -*- coding: utf-8 -*-
"""资料生成：多讲义合并、分层/专题/双语、速查、导图/对比表与多格式导出。

全部走确定性模板，不调用大模型。有真实 Job 产物时优先拼接真实讲义，
否则退到 data/exam_points.json（或 data.example/）里的考点。
"""
from __future__ import annotations

import csv
import difflib
import io
import json
import re
import time
import uuid
from pathlib import Path

from . import knowledge, readonly

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
GEN_DIR = DATA / "generated"

KINDS = {
    "merge": "多讲义合并",
    "layered": "分层讲义",
    "topic": "专题讲义",
    "bilingual": "双语讲义",
    "quickref": "考前速查",
    "mindmap": "思维导图",
    "compare": "对比表",
}

ARTIFACTS = {
    "notes.md": "text/markdown; charset=utf-8",
    "notes.tex": "text/plain; charset=utf-8",
    "notes.json": "application/json; charset=utf-8",
    "notes.csv": "text/csv; charset=utf-8",
    "meta.json": "application/json; charset=utf-8",
}


def _safe_id(value: str) -> str:
    value = re.sub(r"[^0-9A-Za-z_-]+", "-", str(value or "")).strip("-")
    return value or "generated"


def _course_name(course_id: str) -> str:
    for c in readonly.courses(None).get("courses", []):
        if c.get("id") == course_id:
            return c.get("name") or course_id
    return course_id


def _points(course_id: str | None) -> list[dict]:
    return readonly.exam_points(course=course_id or None).get("points", [])


def _pct(value) -> str:
    try:
        return f"{round(float(value or 0) * 100)}%"
    except (TypeError, ValueError):
        return "—"


def _job_excerpt(job, limit: int = 12000) -> tuple[str, str]:
    """返回 (标题, 讲义/总结正文)。只读 Job 自己的产物目录。"""
    title = getattr(job, "title", None) or getattr(job, "id", "任务")
    candidates = [
        job.out_dir / "work" / "notes.tex",
        job.out_dir / "summary.md",
        job.out_dir / "transcript.txt",
    ]
    for path in candidates:
        if not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except Exception:
            continue
        text = text.strip()
        if text:
            if len(text) > limit:
                text = text[:limit].rstrip() + "\n\n…（已截断，完整内容见原任务）"
            return str(title), text
    return str(title), ""


def _point_sections(points: list[dict]) -> list[dict]:
    groups: dict[tuple, list[dict]] = {}
    for p in points:
        key = (p.get("lecture_no") or 0, p.get("lecture_title") or "未分讲")
        groups.setdefault(key, []).append(p)
    sections = []
    for (no, title), items in sorted(groups.items(), key=lambda kv: kv[0][0]):
        label = f"L{int(no):02d} {title}" if no else title
        lines = []
        for p in items:
            tags = "、".join(p.get("tags") or []) or "—"
            lines.append(f"### {p.get('title')}\n\n{p.get('summary') or ''}\n\n"
                         f"- 重要度：{_pct(p.get('importance'))}　掌握度：{_pct(p.get('mastery'))}　标签：{tags}")
        sections.append({"heading": label, "body": "\n\n".join(lines),
                          "points": [p.get("id") for p in items]})
    return sections


def _terms_for(points: list[dict]) -> list[dict]:
    terms = knowledge.glossary(None).get("terms", [])
    hay = " ".join(" ".join(str(x) for x in (p.get("title"), p.get("summary"),
                                              " ".join(p.get("tags") or [])))
                   for p in points).lower()
    hit = [t for t in terms if str(t.get("term", "")).lower() in hay]
    return hit or terms


def _formulas_for(points: list[dict]) -> list[dict]:
    tags = {t for p in points for t in (p.get("tags") or [])}
    formulas = knowledge.formulas(None).get("formulas", [])
    return [f for f in formulas if set(f.get("tags") or []) & tags] or formulas


def _build_merge(payload: dict, mgr) -> tuple[str, list[dict], list[dict]]:
    points = _points(payload.get("course_id"))
    job_ids = [str(x) for x in payload.get("job_ids") or [] if x]
    sections, sources = [], []
    for jid in job_ids:
        job = mgr.get(jid) if mgr else None
        if not job:
            continue
        title, text = _job_excerpt(job)
        sources.append({"job_id": jid, "title": title, "chars": len(text)})
        sections.append({"heading": title, "body": text or "（该任务暂无可合并的文本产物）",
                         "job_id": jid})
    if points:
        sections += _point_sections(points)
    if not sections:
        sections = [{"heading": "暂无资料", "body": "请选择任务或导入课程考点后再生成。"}]
    return "综合讲义", sections, sources


def _build_layered(payload: dict, mgr) -> tuple[str, list[dict], list[dict]]:
    points = _points(payload.get("course_id"))
    level = payload.get("level") or "all"
    basic, advanced, challenge = [], [], []
    for p in points:
        title = p.get("title")
        summary = p.get("summary") or ""
        source = p.get("source_text") or summary
        if level in ("all", "basic"):
            basic.append(f"**{title}**\n\n{summary}\n\n> 一句话：{summary[:80]}")
        if level in ("all", "advanced"):
            advanced.append(f"**{title}**\n\n{source}\n\n- 适用条件 / 易错点：见来源片段。")
        if level in ("all", "challenge"):
            challenge.append(f"**{title}**\n\n1. 如果去掉关键条件，结论还成立吗？\n"
                             f"2. 能否举一个反例或构造一个更紧的界？\n3. 与同标签考点如何区分？")
    sections = []
    if basic:
        sections.append({"heading": "基础层 · 先会复述", "body": "\n\n".join(basic)})
    if advanced:
        sections.append({"heading": "提高层 · 会解释与推导", "body": "\n\n".join(advanced)})
    if challenge:
        sections.append({"heading": "挑战层 · 会迁移与辨错", "body": "\n\n".join(challenge)})
    return f"分层讲义 · {_course_name(payload.get('course_id') or '')}".strip(), sections, []


def _build_topic(payload: dict, mgr) -> tuple[str, list[dict], list[dict]]:
    points = _points(payload.get("course_id"))
    topic = str(payload.get("topic") or "").strip()
    if topic:
        points = [p for p in points if topic in (p.get("tags") or [])]
    if not points:
        points = _points(payload.get("course_id"))[:8]
    name = topic or ((points[0].get("tags") or ["综合"])[0] if points else "综合")
    lines = []
    for p in points:
        lines.append(f"### {p.get('title')}\n\n{p.get('summary') or ''}\n\n"
                     f"- 来源：L{p.get('lecture_no') or '?'} · {p.get('lecture_title') or ''}\n"
                     f"- 重要度 {_pct(p.get('importance'))} / 掌握度 {_pct(p.get('mastery'))}\n"
                     f"- 原文：{p.get('source_text') or '—'}")
    terms = _terms_for(points)
    formulas = _formulas_for(points)
    if terms:
        lines.append("### 本专题术语\n\n" + "\n".join(
            f"- **{t.get('term')}**（{t.get('en') or '—'}）：{t.get('definition')}" for t in terms[:8]))
    if formulas:
        lines.append("### 本专题公式\n\n" + "\n".join(
            f"- **{f.get('name')}**：`{f.get('latex')}` — {f.get('note')}" for f in formulas[:8]))
    return f"专题讲义 · {name}", [{"heading": name, "body": "\n\n".join(lines)}], []


def _build_bilingual(payload: dict, mgr) -> tuple[str, list[dict], list[dict]]:
    points = _points(payload.get("course_id"))
    terms = {t.get("term"): t for t in _terms_for(points)}
    lines = []
    for p in points:
        term = terms.get(p.get("title"), {})
        lines.append(
            f"### {p.get('title')} / {term.get('en') or 'Key concept'}\n\n"
            f"**中文**：{p.get('summary') or ''}\n\n"
            f"**English**：{term.get('definition') or p.get('summary') or ''}\n\n"
            f"**Keywords**：{', '.join(p.get('tags') or []) or '—'}\n\n"
            f"**Source**：L{p.get('lecture_no') or '?'} {p.get('lecture_title') or ''}"
        )
    body = "\n\n".join(lines) or "暂无考点。"
    return f"Bilingual Notes · {_course_name(payload.get('course_id') or '')}".strip(), [
        {"heading": "中英对照 / Chinese–English", "body": body}], []


def _build_quickref(payload: dict, mgr) -> tuple[str, list[dict], list[dict]]:
    points = _points(payload.get("course_id"))
    ranked = sorted(points, key=lambda p: (-float(p.get("importance") or 0),
                                           -int(p.get("frequency") or 0)))[:10]
    lines = ["| 考点 | 一句话 | 重要度 | 掌握度 |", "|---|---|---|---|"]
    for p in ranked:
        lines.append(f"| {p.get('title')} | {p.get('summary') or ''} | "
                     f"{_pct(p.get('importance'))} | {_pct(p.get('mastery'))} |")
    formulas = _formulas_for(points)[:8]
    terms = _terms_for(points)[:8]
    pitfalls = [p for p in points if p.get("source_text")][:6]
    sections = [{"heading": "高频考点一张纸", "body": "\n".join(lines)}]
    if formulas:
        sections.append({"heading": "公式速查", "body": "\n".join(
            f"- **{f.get('name')}**：`{f.get('latex')}` — {f.get('note')}" for f in formulas)})
    if terms:
        sections.append({"heading": "术语速查", "body": "\n".join(
            f"- **{t.get('term')}**：{t.get('definition')}" for t in terms)})
    if pitfalls:
        sections.append({"heading": "易错原文", "body": "\n\n".join(
            f"- **{p.get('title')}**：{p.get('source_text')}" for p in pitfalls)})
    return f"考前速查 · {_course_name(payload.get('course_id') or '')}".strip(), sections, []


def _build_mindmap(payload: dict, mgr) -> tuple[str, list[dict], list[dict]]:
    tree = knowledge.mindmap(payload.get("course_id"))
    lines = [f"- **{tree.get('name') or '知识导图'}**"]
    for child in tree.get("children", []):
        lines.append(f"  - {child.get('name')}")
        for leaf in child.get("children", []):
            lines.append(f"    - {leaf.get('name')}")
    return f"思维导图 · {_course_name(payload.get('course_id') or '')}".strip(), [
        {"heading": "知识导图（Markdown 大纲）", "body": "\n".join(lines)}], []


def _build_compare(payload: dict, mgr) -> tuple[str, list[dict], list[dict]]:
    rows = knowledge.compare(payload.get("course_id")).get("rows", [])
    lines = ["| 标签 | 考点 | 重要度 | 掌握度 | 讲次 |", "|---|---|---|---|---|"]
    for row in rows:
        for p in row.get("points", []):
            lines.append(f"| {row.get('tag')} | {p.get('title')} | {_pct(p.get('importance'))} | "
                         f"{_pct(p.get('mastery'))} | L{p.get('lecture_no') or '?'} |")
    return f"对比表 · {_course_name(payload.get('course_id') or '')}".strip(), [
        {"heading": "按标签对比", "body": "\n".join(lines)}], []


BUILDERS = {
    "merge": _build_merge, "layered": _build_layered, "topic": _build_topic,
    "bilingual": _build_bilingual, "quickref": _build_quickref,
    "mindmap": _build_mindmap, "compare": _build_compare,
}


def _tex_escape(text: str) -> str:
    table = {
        "\\": r"\textbackslash{}", "&": r"\&", "%": r"\%", "$": r"\$", "#": r"\#",
        "_": r"\_", "{": r"\{", "}": r"\}", "~": r"\textasciitilde{}", "^": r"\textasciicircum{}",
    }
    return "".join(table.get(ch, ch) for ch in str(text or ""))


def _render_markdown(title: str, sections: list[dict], meta: dict) -> str:
    out = [f"# {title}", "", f"> 生成时间：{meta.get('created_text')}　类型：{meta.get('kind_label')}　"
           f"课程：{meta.get('course') or '全部'}", ""]
    if meta.get("source_jobs"):
        out += ["**来源任务**：" + "、".join(x.get("title") or x.get("job_id")
                                            for x in meta["source_jobs"]), ""]
    for sec in sections:
        out += [f"## {sec.get('heading')}", "", sec.get("body") or "", ""]
    out += ["---", "", "> 本资料由本地确定性模板生成；AI 不可用时仍可复现。"]
    return "\n".join(out).strip() + "\n"


def _render_tex(title: str, sections: list[dict], meta: dict) -> str:
    lines = [r"\documentclass[UTF8,a4paper,11pt]{ctexart}",
             r"\usepackage[margin=2.2cm]{geometry}", r"\usepackage{amsmath,amssymb}",
             r"\usepackage{hyperref}", r"\title{" + _tex_escape(title) + "}",
             r"\author{Lecture2Tex}", r"\date{" + _tex_escape(meta.get("created_text", "")) + "}",
             r"\begin{document}", r"\maketitle"]
    for sec in sections:
        lines += [r"\section{" + _tex_escape(sec.get("heading", "")) + "}"]
        body = sec.get("body") or ""
        for para in re.split(r"\n\s*\n", body):
            para = para.strip()
            if not para:
                continue
            if para.startswith("|"):
                lines += [r"\begin{verbatim}", para, r"\end{verbatim}"]
            else:
                lines += [_tex_escape(para).replace("\n", " ") + r"\par"]
    lines += [r"\end{document}", ""]
    return "\n".join(lines)


def _render_csv(points: list[dict]) -> str:
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(["考点", "课程", "讲次", "重要度", "频次", "掌握度", "标签", "概述", "原文"])
    for p in points:
        writer.writerow([p.get("title"), p.get("course"), p.get("lecture_no"),
                         _pct(p.get("importance")), p.get("frequency"),
                         _pct(p.get("mastery")), " ".join(p.get("tags") or []),
                         p.get("summary"), p.get("source_text")])
    return "\ufeff" + buf.getvalue()


def create(payload: dict, mgr=None) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("请求体必须是 JSON 对象")
    kind = str(payload.get("kind") or "merge")
    if kind not in BUILDERS:
        raise ValueError(f"未知资料类型：{kind}")
    title, sections, sources = BUILDERS[kind](payload, mgr)
    title = str(payload.get("title") or title).strip()
    course_id = str(payload.get("course_id") or "").strip()
    now = time.time()
    gid = time.strftime("%y%m%d-%H%M%S") + "-" + uuid.uuid4().hex[:5]
    same = [x for x in list_generated(course_id or None).get("items", [])
            if x.get("kind") == kind and x.get("course_id") == course_id and x.get("title") == title]
    meta = {
        "id": gid, "title": title, "kind": kind, "kind_label": KINDS[kind],
        "version": len(same) + 1,
        "course_id": course_id, "course": _course_name(course_id) if course_id else "",
        "created": now, "created_text": time.strftime("%Y-%m-%d %H:%M", time.localtime(now)),
        "source_jobs": sources,
        "formats": ["md", "tex", "json", "csv"],
        "sections": len(sections),
        "chars": sum(len(str(s.get("body") or "")) for s in sections),
        "note": "确定性模板生成；不依赖大模型。",
    }
    points = _points(course_id)
    if kind == "topic" and payload.get("topic"):
        points = [p for p in points if payload["topic"] in (p.get("tags") or [])]
    doc = {"meta": meta, "sections": sections, "points": points}

    out_dir = GEN_DIR / gid
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "notes.md").write_text(_render_markdown(title, sections, meta), encoding="utf-8")
    (out_dir / "notes.tex").write_text(_render_tex(title, sections, meta), encoding="utf-8")
    (out_dir / "notes.json").write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    (out_dir / "notes.csv").write_text(_render_csv(points), encoding="utf-8")
    return meta


def list_generated(course: str | None = None) -> dict:
    items = []
    if GEN_DIR.is_dir():
        for d in GEN_DIR.iterdir():
            if not d.is_dir():
                continue
            f = d / "meta.json"
            if not f.is_file():
                continue
            try:
                meta = json.loads(f.read_text(encoding="utf-8"))
            except Exception:
                continue
            if course and meta.get("course_id") != course:
                continue
            meta["files"] = [{"name": n, "url": f"/api/generated/{d.name}/file?name={n}"}
                             for n in ARTIFACTS if (d / n).is_file()]
            items.append(meta)
    items.sort(key=lambda x: x.get("created", 0), reverse=True)
    return {"source": "generated", "total": len(items), "items": items}


def get_generated(gid: str) -> dict | None:
    d = GEN_DIR / _safe_id(gid)
    f = d / "meta.json"
    if not f.is_file():
        return None
    try:
        meta = json.loads(f.read_text(encoding="utf-8"))
        doc = json.loads((d / "notes.json").read_text(encoding="utf-8"))
    except Exception:
        return None
    meta["doc"] = doc
    meta["markdown"] = (d / "notes.md").read_text(encoding="utf-8") if (d / "notes.md").is_file() else ""
    return meta


def diff(left: str, right: str) -> dict:
    """两份生成资料的 Markdown 统一 diff。"""
    a, b = get_generated(left), get_generated(right)
    if not a or not b:
        raise ValueError("资料不存在")
    def content(text: str) -> list[str]:
        # 生成时间只是元数据，不应让每个版本都显示成“有改动”
        return [ln for ln in (text or "").splitlines() if not ln.startswith("> 生成时间：")]

    lines = list(difflib.unified_diff(content(a.get("markdown")),
                                       content(b.get("markdown")),
                                       fromfile=a.get("title", left), tofile=b.get("title", right),
                                       lineterm=""))
    added = sum(1 for x in lines if x.startswith("+") and not x.startswith("+++"))
    removed = sum(1 for x in lines if x.startswith("-") and not x.startswith("---"))
    return {"left": a.get("meta", a), "right": b.get("meta", b),
            "diff": "\n".join(lines), "added": added, "removed": removed}


def artifact_path(gid: str, name: str) -> Path | None:
    if name not in ARTIFACTS:
        return None
    d = (GEN_DIR / _safe_id(gid)).resolve()
    root = GEN_DIR.resolve()
    if root not in d.parents:
        return None
    f = d / name
    return f if f.is_file() else None


def delete(gid: str) -> bool:
    d = (GEN_DIR / _safe_id(gid)).resolve()
    root = GEN_DIR.resolve()
    if root not in d.parents or not d.is_dir():
        return False
    for child in sorted(d.rglob("*"), reverse=True):
        if child.is_file():
            child.unlink()
        elif child.is_dir():
            child.rmdir()
    d.rmdir()
    return True
