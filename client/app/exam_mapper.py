# -*- coding: utf-8 -*-
"""历年真题 / 作业反查讲义 + 整门课高频考点热力图。

输入：粘贴的真题/作业文本，或上传的 PDF / TXT / MD 文件。
输出：
1. 逐题定位：每道题命中的 Top-3 讲次章节、匹配关键词/数学符号、原文摘录与直达 PDF 链接；
2. 考点热力图：先把各题考点归并为标准考点并统计题量，再逐个列出讲过该考点、且在原文中找到依据的讲次与章节。
"""
from __future__ import annotations

import math
import re
import urllib.parse
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from . import vault
from .cheatsheet import _SECTION_RE, _strip_doc_body

MAX_EXAM_UPLOAD = 32 * 1024 * 1024

_STOPWORDS = {
    "证明", "计算", "求解", "已知", "其中", "如果", "那么", "使得", "存在", "任意",
    "所有", "如下", "下列", "以下", "关于", "对于", "假设", "试证", "求出", "判断",
    "说明", "理由", "问题", "题目", "本题", "满分", "解答", "答案", "解析", "或者",
    "以及", "并且", "因为", "所以", "可以", "不是", "没有", "一个", "两个", "三个",
    "当且仅当", "当且", "且仅", "仅当", "若且", "满足", "成立", "给定", "利用",
    "begin", "end", "textbf", "emph", "frac", "left", "right", "quad", "text",
    "align", "equation", "item", "section", "subsection", "proof", "theorem",
    "definition", "lemma", "proposition", "corollary", "remark", "label", "ref",
}

_Q_SPLIT_RE = re.compile(
    r"(?:^|\n)\s*(?=(?:第\s*[一二三四五六七八九十\d]+\s*[题大]|"
    r"[一二三四五六七八九十]+\s*[、.]\s*|"
    r"(?:Problem|Question|Ex(?:ercise)?)\s*\d+[.:：]?|"
    r"\d{1,2}\s*[.、)）]\s*(?=\S)))",
    re.I,
)


def extract_text_from_upload(filename: str, body: bytes) -> str:
    """从上传的 PDF / TXT / MD 字节流中提取纯文本。"""
    ext = Path(filename).suffix.lower()
    if ext in (".txt", ".md", ".tex"):
        return body.decode("utf-8-sig", errors="replace")
    if ext == ".pdf":
        try:
            import fitz  # PyMuPDF
        except ImportError as exc:
            raise RuntimeError("当前环境未安装 PyMuPDF（fitz），请直接粘贴真题文本或上传 .txt/.md") from exc
        try:
            doc = fitz.open(stream=body, filetype="pdf")
        except Exception as exc:
            raise ValueError("无法读取试卷，请检查 PDF 文件是否完整") from exc
        try:
            pages = [page.get_text("text") or "" for page in doc]
        finally:
            doc.close()
        text = "\n\n".join(p.strip() for p in pages if p.strip())
        if not text.strip():
            raise ValueError("该 PDF 无可提取文本层（可能是纯扫描图片），请粘贴题目文本")
        return text
    raise ValueError(f"不支持的文件类型：{ext or '未知'}（仅支持 .pdf / .txt / .md / .tex）")


def split_exam_questions(text: str) -> list[str]:
    """将整份试卷/作业文本切分为独立题目列表。"""
    raw = (text or "").replace("\r\n", "\n").strip()
    if not raw:
        return []
    # Markdown 回忆卷常用引用块写题干，答案和解题过程在引用块外。
    heading = re.search(r"(?m)^#{1,6}\s+.*(?:填空|选择|判断|计算题|问答|简答|解答题)", raw)
    if heading:
        quoted = []
        current = []
        for line in raw[heading.start():].splitlines() + [""]:
            line = line.strip()
            if line.startswith(">"):
                value = line[1:].strip()
                if value:
                    current.append(value)
            elif current:
                block = " ".join(current)
                if quoted and re.match(r"^[（(]\d+[）)]", block):
                    quoted[-1] += " " + block
                else:
                    quoted.append(block)
                current = []
        if len(quoted) >= 2:
            return quoted[:80]
    parts = [p.strip() for p in _Q_SPLIT_RE.split(raw) if p and p.strip()]
    # 如果正则没切开，退回到空行分段
    if len(parts) <= 1:
        parts = [p.strip() for p in re.split(r"\n\s*\n+", raw) if p.strip()]
    # 过滤掉纯卷头/过短噪音（< 6 字符）
    out: list[str] = []
    for p in parts:
        clean = re.sub(r"\s+", " ", p).strip()
        if len(clean) >= 6:
            out.append(clean)
    return out[:80]


def _tokenize(text: str) -> Counter[str]:
    """抽取中文 2–4 字词组、英文/数学标识符与 LaTeX 命令，返回词频表。"""
    counts: Counter[str] = Counter()
    # 1. LaTeX 数学命令（如 \det, \ker, \dim, \gcd, \lim, \int）
    for cmd in re.findall(r"\\([a-zA-Z]{2,16})", text):
        low = cmd.lower()
        if low not in _STOPWORDS:
            counts[f"\\{low}"] += 2  # 数学符号加权

    # 2. 英文/缩写术语（如 Cauchy, Heine, Borel, rank, eigen）
    for word in re.findall(r"[A-Za-z][A-Za-z0-9_]{2,20}", text):
        low = word.lower()
        if low not in _STOPWORDS:
            counts[low] += 1

    # 3. 中文连续片段 → 2-gram 与 3-gram（无需第三方分词库，对数学术语极准）
    for seg in re.findall(r"[\u4e00-\u9fff]{2,}", text):
        n = len(seg)
        if n <= 4:
            if seg not in _STOPWORDS:
                counts[seg] += 2
        for k in (2, 3):
            for i in range(0, max(0, n - k + 1)):
                gram = seg[i:i + k]
                if gram not in _STOPWORDS:
                    counts[gram] += 1
    return counts


def _index_course_sections(course_id: str) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    """扫描目标课程所有讲次的 notes.tex，建立章节倒排索引。"""
    all_lecs = vault.list_lectures()
    lecs = [x for x in all_lecs if x["course_id"] == course_id or x["course"] == course_id]
    if not lecs:
        raise ValueError("未找到指定课程的本地讲义")
    course_name = lecs[0]["course"]

    sections: list[dict[str, Any]] = []
    for lec in lecs:
        ldir = vault.resolve_lecture_dir(lec["id"])
        if ldir is None:
            continue
        tex_path = ldir / "notes.tex"
        if tex_path.is_file():
            body = _strip_doc_body(tex_path.read_text(encoding="utf-8", errors="replace"))
        elif lec.get("has_pdf"):
            from . import card_extract
            # 复用云端 TeX 或 PDF 文本层，不调用模型。
            try:
                body = card_extract.source(ldir)
            except (RuntimeError, ValueError, OSError):
                continue
            body = re.sub(r"(?m)^第(\d+)页\s*$", r"\\section{第 \1 页}", body)
        else:
            continue
        if not body.strip():
            continue
        pdf_url = (
            f"/api/vault/lectures/{urllib.parse.quote(lec['id'])}/pdf"
            if lec.get("has_pdf") else ""
        )

        matches = list(_SECTION_RE.finditer(body))
        if not matches:
            plain = re.sub(r"\s+", " ", body).strip()
            sections.append({
                "lecture_id": lec["id"],
                "lecture_no": lec.get("no"),
                "lecture_title": lec["title"],
                "section_title": "全文",
                "pdf_url": pdf_url,
                "title_tokens": _tokenize(lec["title"]),
                "body_tokens": _tokenize(plain),
                "content": plain, "snippet": plain[:200],
            })
            continue

        for idx, m in enumerate(matches):
            sec_title = m.group(2).strip()
            start = m.end()
            end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
            chunk = body[start:end]
            plain = re.sub(r"\\(label|ref|includegraphics|vspace|hspace)\*?\{[^}]*\}", "", chunk)
            plain = re.sub(r"\s+", " ", plain).strip()
            sections.append({
                "lecture_id": lec["id"],
                "lecture_no": lec.get("no"),
                "lecture_title": lec["title"],
                "section_title": sec_title,
                "pdf_url": pdf_url,
                "title_tokens": _tokenize(sec_title),
                "body_tokens": _tokenize(plain),
                "content": plain, "snippet": plain[:200],
            })

    if not sections:
        raise ValueError("该课程暂无可检索的讲义正文，请先下载或生成讲义")
    return course_name, lecs, sections


def map_exam_to_course(course_id: str, exam_text: str, *, top_k: int = 3, semantic: bool = True) -> dict[str, Any]:
    """将真题文本逐题反查到课程讲义章节，并按考点统计热度、列出讲过该考点的讲次。"""

    questions = split_exam_questions(exam_text)
    if not questions:
        raise ValueError("未识别到有效题目，请粘贴至少一道真题或作业题")

    if semantic:
        from . import exam_points
        groups, cached = exam_points.extract(questions)
        course_name, _, sections = _index_course_sections(course_id)
        return dict(exam_points.map_points(course_id, questions, groups, sections, cached), course=course_name)
    course_name, _, sections = _index_course_sections(course_id)
    top_k = max(1, min(top_k, 3))
    cached = False
    if semantic:
        from . import exam_semantic
        decisions, cached = exam_semantic.analyze(questions, sections)
        try:
            groups = exam_semantic.group_points(questions, decisions, sections)
            grouping = "model"
        except (ValueError, RuntimeError, OSError, KeyError):
            # 归并失败不丢掉逐题结果：考点文字完全相同的题本地合并，其余各算一个考点。
            merged: dict[str, list[int]] = {}
            for q_idx, decision in enumerate(decisions, 1):
                merged.setdefault(decision["concept"].strip() or f"第 {q_idx} 题", []).append(q_idx)
            groups = [dict(name=name, questions=qs) for name, qs in merged.items()]
            grouping = "fallback"
        point_of = {q: g["name"] for g in groups for q in g["questions"]}
    else:
        grouping, point_of = "section", {}
        # 计算每个 token 的 IDF
        n_docs = len(sections)
        df: Counter[str] = Counter()
        for sec in sections:
            vocab = set(sec["title_tokens"].keys()) | set(sec["body_tokens"].keys())
            for tok in vocab:
                df[tok] += 1
        idf = {tok: math.log((n_docs + 1.0) / (cnt + 0.5)) + 1.0 for tok, cnt in df.items()}

    mapped_questions: list[dict[str, Any]] = []
    # 每个考点统计题量，并记录在哪些讲次的哪些章节找到了原文依据
    points: dict[str, dict[str, Any]] = {}

    for q_idx, q_text in enumerate(questions, 1):
        if semantic:
            decision = decisions[q_idx-1]
            evidence = decision["matches"][:top_k]
            top_matches = [(1.0 / (2 ** rank), sections[item["section"]], [])
                           for rank, item in enumerate(evidence)]
        else:
            q_tokens = _tokenize(q_text)
            scored: list[tuple[float, dict[str, Any], list[str]]] = []

            for sec in sections:
                score = 0.0
                matched: list[tuple[float, str]] = []
                for tok, qf in q_tokens.items():
                    in_title = sec["title_tokens"].get(tok, 0)
                    in_body = sec["body_tokens"].get(tok, 0)
                    if not in_title and not in_body:
                        continue
                    w = idf.get(tok, 1.0)
                    # 标题命中权重 3x，正文按 log(1+tf) 计分
                    contrib = w * (3.0 * math.log1p(in_title) + math.log1p(in_body)) * math.log1p(qf)
                    score += contrib
                    matched.append((contrib, tok))
                if score > 0.5:
                    matched.sort(reverse=True)
                    # 去重展示最核心的 6 个命中词
                    top_terms = [t for _, t in matched[:6]]
                    scored.append((score, sec, top_terms))

            scored.sort(key=lambda x: x[0], reverse=True)
            max_s = scored[0][0] if scored else 1.0
            top_matches = [item for item in scored[:top_k] if item[0] >= 0.35 * max_s]
            # 关键词模式没有模型考点，用最佳命中章节的标题作为考点名
            point_of[q_idx] = top_matches[0][1]["section_title"] if top_matches else "未命中讲义的题目"

        point = points.setdefault(point_of[q_idx], {
            "name": point_of[q_idx], "questions": [], "matched": 0, "weighted_score": 0.0, "lectures": {},
        })
        point["questions"].append(q_idx)
        point["matched"] += 1 if top_matches else 0

        hits_out = []
        # 每道命中题计 1 分，按排名（1、0.5、0.25）分给各命中章节
        unit = 1.0 / sum(1.0 / (2 ** r) for r in range(len(top_matches))) if top_matches else 0.0
        for rank, (sc, sec, terms) in enumerate(top_matches):
            rel_conf = None if semantic else round(min(0.99, sc / (max_s + 2.0) * (1.0 if rank == 0 else 0.85)), 2)
            hits_out.append({
                "lecture_id": sec["lecture_id"],
                "lecture_title": sec["lecture_title"],
                "section_title": sec["section_title"],
                "score": round(sc, 2),
                "confidence": rel_conf,
                "matched_terms": terms,
                "pdf_url": sec["pdf_url"],
                "snippet": sec["snippet"],
                "reason": evidence[rank]["reason"] if semantic else "",
                "evidence": evidence[rank]["evidence"] if semantic else "",
            })
            rank_w = unit / (2 ** rank)
            lec = point["lectures"].setdefault(sec["lecture_id"], {
                "lecture_id": sec["lecture_id"],
                "lecture_no": sec["lecture_no"],
                "lecture_title": sec["lecture_title"],
                "pdf_url": sec["pdf_url"],
                "questions": [],
                "weighted_score": 0.0,
                "sections": {},
            })
            if q_idx not in lec["questions"]:
                lec["questions"].append(q_idx)
            sec_entry = lec["sections"].setdefault(sec["section_title"], {
                "section_title": sec["section_title"], "questions": [], "evidence": [],
            })
            if q_idx not in sec_entry["questions"]:
                sec_entry["questions"].append(q_idx)
            if semantic:
                sec_entry["evidence"].append({
                    "question": q_idx, "reason": evidence[rank]["reason"], "quote": evidence[rank]["evidence"],
                })
            point["weighted_score"] += rank_w
            lec["weighted_score"] += rank_w

        mapped_questions.append({
            "index": q_idx,
            "question": q_text,
            "concept": decision["concept"] if semantic else "",
            "point": point_of[q_idx],
            "matches": hits_out,
        })

    max_count = max((len(p["questions"]) for p in points.values()), default=0) or 1
    heatmap_points = []
    for point in points.values():
        lectures = []
        for lec in point["lectures"].values():
            lectures.append({
                "lecture_id": lec["lecture_id"],
                "lecture_no": lec["lecture_no"],
                "lecture_title": lec["lecture_title"],
                "pdf_url": lec["pdf_url"],
                "question_count": len(lec["questions"]),
                "weighted_score": round(lec["weighted_score"], 2),
                "sections": sorted(lec["sections"].values(),
                                   key=lambda s: (-len(s["questions"]), s["section_title"])),
            })
        # 依据强的讲次在前，同分按讲次号
        lectures.sort(key=lambda x: (-x["weighted_score"],
                                     x["lecture_no"] if isinstance(x["lecture_no"], int) else 10 ** 6,
                                     x["lecture_title"]))
        count = len(point["questions"])
        heatmap_points.append({
            "name": point["name"],
            "question_count": count,
            "question_indexes": point["questions"],
            "matched_question_count": point["matched"],
            "share_pct": round(count / len(questions) * 100, 1),
            "intensity": round(count / max_count, 2),
            "weighted_score": round(point["weighted_score"], 2),
            "lectures": lectures,
        })
    # 题多的考点在前，题数相同看依据强弱，再按首次出现的题号
    heatmap_points.sort(key=lambda x: (-x["question_count"], -x["weighted_score"], x["question_indexes"][0]))

    return {
        "course": course_name,
        "method": "semantic" if semantic else "keyword",
        "cached": cached,
        "course_id": course_id,
        "question_count": len(questions),
        "matched_question_count": sum(1 for q in mapped_questions if q["matches"]),
        "point_grouping": grouping,
        "heatmap_points": heatmap_points,
        "questions": mapped_questions,
    }
