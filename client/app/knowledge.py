# -*- coding: utf-8 -*-
"""知识库：知识点索引、术语表、公式库、真题映射、导图/对比/时间线。

全部由 exam_points.json 确定性生成，不调用大模型；有同名 JSON 时优先读文件。
"""
from __future__ import annotations

import json
from pathlib import Path

from . import readonly

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
DATA_EXAMPLE = ROOT / "data.example"


def _read(name: str, default):
    for base in (DATA, DATA_EXAMPLE):
        f = base / name
        if not f.exists():
            continue
        try:
            return json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
    return default


def _points(course: str | None = None) -> list[dict]:
    pts = readonly.exam_points().get("points", [])
    if course:
        pts = [p for p in pts if p.get("course_id") == course]
    return pts


def knowledge(course: str | None = None) -> dict:
    pts = _points(course)
    out = []
    for p in pts:
        tags = set(p.get("tags") or [])
        related = [q["id"] for q in pts
                   if q.get("id") != p.get("id") and tags & set(q.get("tags") or [])][:6]
        out.append({
            "id": p.get("id"), "title": p.get("title"), "summary": p.get("summary"),
            "course_id": p.get("course_id"), "course": p.get("course"),
            "lecture_id": p.get("lecture_id"), "lecture_no": p.get("lecture_no"),
            "lecture_title": p.get("lecture_title"), "tags": p.get("tags") or [],
            "importance": p.get("importance"), "mastery": p.get("mastery"),
            "related": related, "prereq": sorted(tags)[:3],
            "source_text": p.get("source_text"),
            "has_formula_source": any(s.get("formula_pages") for s in p.get("sources", [])),
        })
    return {"source": "exam_points", "total": len(out), "points": out}


TERMS = [
    ("最短路", "shortest path", "在带权图中求两点之间边权之和最小的路径。"),
    ("最小生成树", "minimum spanning tree", "连接所有顶点且边权和最小的树。"),
    ("拓扑排序", "topological sort", "对有向无环图给出满足所有先后约束的线性序列。"),
    ("平衡因子", "balance factor", "AVL 树中左子树高度减右子树高度，取值 -1/0/1。"),
    ("黑高", "black height", "红黑树中从某节点到叶子的路径上的黑色节点数。"),
    ("并查集", "disjoint set union", "支持合并集合与查询代表元的树形结构，常带路径压缩。"),
    ("动态规划", "dynamic programming", "把问题拆成重叠子问题，保存子问题解以避免重复计算。"),
    ("主定理", "master theorem", "求解 T(n)=aT(n/b)+f(n) 型递归复杂度的公式。"),
    ("等价无穷小", "equivalent infinitesimal", "极限过程中比值趋于 1 的两个无穷小，可用于乘除替换。"),
    ("导数", "derivative", "函数在某点处的瞬时变化率，定义为差商的极限。"),
    ("定积分", "definite integral", "函数在区间上的黎曼和的极限，几何上表示有向面积。"),
    ("行列式", "determinant", "由方阵元素按排列符号求和得到的标量，可判断可逆性。"),
    ("特征值", "eigenvalue", "满足 Ax=λx 的标量 λ，其中 x 为非零向量。"),
    ("二次型", "quadratic form", "关于变量的二次齐次多项式，可用对称矩阵表示。"),
]

FORMULAS = [
    ("Dijkstra 松弛", r"d[v] \leftarrow \min(d[v],\, d[u] + w(u,v))", "只适用于非负边权", ["图论", "最短路"]),
    ("Bellman-Ford", r"d[v] \leftarrow \min(d[v],\, d[u] + w(u,v))", "做 V-1 轮，可处理负权并检测负环", ["图论", "最短路"]),
    ("AVL 平衡因子", r"BF(node) = h(left) - h(right)", "取值 -1、0、1", ["树", "AVL"]),
    ("主定理", r"T(n) = aT(n/b) + f(n)", "比较 f(n) 与 n^{log_b a}", ["复杂度", "分治"]),
    ("等价无穷小", r"x \sim \sin x \sim \tan x \sim \ln(1+x)\quad(x\to 0)", "加减慎用，乘除可换", ["极限"]),
    ("牛顿-莱布尼茨", r"\int_a^b f(x)\,dx = F(b) - F(a)", "F 为 f 的原函数", ["积分"]),
    ("行列式展开", r"|A| = \sum_{j=1}^n a_{ij}(-1)^{i+j}M_{ij}", "按第 i 行展开", ["线性代数", "行列式"]),
    ("特征方程", r"\det(A - \lambda I) = 0", "解出特征值 λ", ["线性代数", "特征值"]),
]


def glossary(course: str | None = None) -> dict:
    pts = _points(course)
    by_term = {t[0]: t for t in TERMS}
    rows = []
    for p in pts:
        hay = " ".join(str(x) for x in (p.get("title"), p.get("summary"),
                                         " ".join(p.get("tags") or [])))
        matched = [t for t in TERMS if t[0] in hay]
        if not matched:
            matched = [by_term.get(p.get("title"), (p.get("title"), "", p.get("summary") or "", []))]
        for t in matched:
            rows.append({
                "term": t[0], "en": t[1], "definition": t[2],
                "course_id": p.get("course_id"), "course": p.get("course"),
                "lecture_no": p.get("lecture_no"), "tags": p.get("tags") or [],
                "point_id": p.get("id"),
            })
    seen, out = set(), []
    for r in rows:
        key = (r["term"], r["course_id"])
        if key not in seen:
            seen.add(key)
            out.append(r)
    return {"source": "generated", "total": len(out), "terms": out}


def formulas(course: str | None = None) -> dict:
    pts = _points(course)
    tags = {t for p in pts for t in (p.get("tags") or [])}
    if course:
        rows = [f for f in FORMULAS if set(f[3]) & tags] or FORMULAS
    else:
        rows = FORMULAS
    out = [{"name": n, "latex": l, "note": note, "tags": tg}
           for n, l, note, tg in rows]
    return {"source": "generated", "total": len(out), "formulas": out}

def past_exams(course: str | None = None) -> dict:
    """把考点映射成历年真题（确定性模板，source=generated）。"""
    pts = _points(course)
    groups = {}
    for p in pts:
        groups.setdefault(p.get("course_id"), []).append(p)
    papers, questions = [], []
    for cid, items in groups.items():
        cname = items[0].get("course") or cid
        for year, name in ((2025, "期中"), (2024, "期末")):
            pid = f"{cid}-{year}-{name}"
            papers.append({"id": pid, "year": year, "name": name,
                           "course_id": cid, "course": cname})
            for i, p in enumerate(items):
                typ = ("choice", "fill", "short")[(i + year) % 3]
                others = [q for q in items if q.get("id") != p.get("id")]
                if typ == "choice":
                    opts = [p.get("summary") or p.get("title")]
                    for q in others[:3]:
                        opts.append(q.get("summary") or q.get("title"))
                    while len(opts) < 4:
                        opts.append("以上说法都不完整")
                    stem = f"关于「{p.get('title')}」，下列说法正确的是？"
                    answer = "A"
                elif typ == "fill":
                    opts = []
                    stem = f"「{p.get('title')}」的核心结论是：______。"
                    answer = p.get("summary") or p.get("source_text") or ""
                else:
                    opts = []
                    stem = f"简述「{p.get('title')}」的关键步骤、适用条件与常见错误。"
                    answer = p.get("source_text") or p.get("summary") or ""
                imp = float(p.get("importance") or 0)
                questions.append({
                    "id": f"{pid}-q{i + 1}", "paper_id": pid, "year": year,
                    "paper": name, "course_id": cid, "course": cname,
                    "point_id": p.get("id"), "point_title": p.get("title"),
                    "lecture_no": p.get("lecture_no"), "type": typ,
                    "stem": stem, "options": opts, "answer": answer,
                    "difficulty": "难" if imp >= 0.8 else ("中" if imp >= 0.5 else "易"),
                    "score": 10 if typ != "short" else 15,
                })
    return {"source": "generated", "papers": papers, "questions": questions}


def graph(course: str | None = None) -> dict:
    pts = _points(course)
    nodes = [{"id": p.get("id"), "label": p.get("title"),
              "course": p.get("course"), "tags": p.get("tags") or [],
              "importance": p.get("importance")} for p in pts]
    edges = []
    seen = set()
    for i, a in enumerate(pts):
        for b in pts[i + 1:]:
            shared = set(a.get("tags") or []) & set(b.get("tags") or [])
            if shared:
                edges.append({"source": a.get("id"), "target": b.get("id"),
                              "label": sorted(shared)[0]})
                seen.add((a.get("id"), b.get("id")))
    for i, a in enumerate(pts):
        for b in pts[i + 1:]:
            key = (a.get("id"), b.get("id"))
            if key in seen:
                continue
            if a.get("lecture_id") and a.get("lecture_id") == b.get("lecture_id"):
                edges.append({"source": a.get("id"), "target": b.get("id"), "label": "同讲"})
    return {"source": "generated", "nodes": nodes, "edges": edges}


def mindmap(course: str | None = None) -> dict:
    pts = _points(course)
    groups = {}
    for p in pts:
        key = (p.get("course_id"), p.get("lecture_no"), p.get("lecture_title"))
        groups.setdefault(key, []).append(p)
    children = []
    for (cid, no, title), items in sorted(groups.items(), key=lambda kv: (str(kv[0][0]), kv[0][1] or 0)):
        label = f"L{int(no):02d} {title}" if no else (title or "未分讲")
        children.append({"name": label, "children": [
            {"name": p.get("title"), "id": p.get("id"),
             "importance": p.get("importance")} for p in items
        ]})
    return {"source": "generated", "name": "知识导图", "children": children}


def compare(course: str | None = None) -> dict:
    pts = _points(course)
    tags = sorted({t for p in pts for t in (p.get("tags") or [])})
    rows = []
    for t in tags:
        rows.append({"tag": t, "points": [
            {"id": p.get("id"), "title": p.get("title"),
             "importance": p.get("importance"), "mastery": p.get("mastery"),
             "lecture_no": p.get("lecture_no")} for p in pts if t in (p.get("tags") or [])
        ]})
    return {"source": "generated", "rows": rows}


def timeline(course: str | None = None) -> dict:
    pts = _points(course)
    groups = {}
    for p in pts:
        groups.setdefault((p.get("lecture_no"), p.get("lecture_title")), []).append(p)
    items = []
    for (no, title), ps in sorted(groups.items(), key=lambda kv: kv[0][0] or 0):
        items.append({"lecture_id": ps[0].get("lecture_id"), "lecture_no": no,
                      "lecture_title": title, "points": [
                          {"id": p.get("id"), "title": p.get("title"),
                           "importance": p.get("importance")} for p in ps
                      ]})
    return {"source": "generated", "items": items}

def syllabus(course: str | None = None) -> dict:
    """大纲对齐：课程讲次 → 考点覆盖，标出空讲与高频讲。"""
    courses = readonly.courses(None).get("courses", [])
    if course:
        courses = [c for c in courses if c.get("id") == course]
    out = []
    for c in courses:
        lectures = []
        for lec in c.get("lectures", []):
            no = lec.get("no")
            pts = [p for p in _points(c.get("id")) if p.get("lecture_no") == no]
            lectures.append({
                "id": lec.get("id"), "no": no, "title": lec.get("title"),
                "job_id": lec.get("job_id"), "point_count": len(pts),
                "high_count": sum(1 for p in pts if float(p.get("importance") or 0) >= 0.8),
                "covered": bool(pts), "points": [p.get("title") for p in pts],
            })
        out.append({
            "id": c.get("id"), "name": c.get("name"), "term": c.get("term"),
            "lecture_count": len(lectures),
            "covered_count": sum(1 for x in lectures if x["covered"]),
            "lectures": lectures,
        })
    return {"source": "generated", "courses": out}
