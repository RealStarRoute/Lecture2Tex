# -*- coding: utf-8 -*-
"""历年真题 / 作业反查讲义 + 整门课高频考点热力图。

输入：粘贴的真题/作业文本，或上传的 PDF / TXT / MD 文件。
输出：
1. 逐题定位：每道题命中的 Top-3 讲次章节、匹配关键词/数学符号、原文摘录与直达 PDF 链接；
2. 整门课考点热力图：按讲次与按章节统计真题命中频次、加权分值占比与热度强度（0..1）。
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
        return body.decode("utf-8", errors="replace")
    if ext == ".pdf":
        try:
            import fitz  # PyMuPDF
        except ImportError as exc:
            raise RuntimeError("当前环境未安装 PyMuPDF（fitz），请直接粘贴真题文本或上传 .txt/.md") from exc
        doc = fitz.open(stream=body, filetype="pdf")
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
        if not tex_path.is_file():
            continue
        body = _strip_doc_body(tex_path.read_text(encoding="utf-8", errors="replace"))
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
                "snippet": plain[:200],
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
                "snippet": plain[:200],
            })

    if not sections:
        raise ValueError("该课程下暂无可索引的 notes.tex 讲义内容")
    return course_name, lecs, sections


def map_exam_to_course(course_id: str, exam_text: str, *, top_k: int = 3) -> dict[str, Any]:
    """将真题文本逐题反查到课程讲义章节，并生成整门课考点热力图。"""
    course_name, lecs, sections = _index_course_sections(course_id)
    questions = split_exam_questions(exam_text)
    if not questions:
        raise ValueError("未识别到有效题目，请粘贴至少一道真题或作业题")

    # 计算每个 token 的 IDF
    n_docs = len(sections)
    df: Counter[str] = Counter()
    for sec in sections:
        vocab = set(sec["title_tokens"].keys()) | set(sec["body_tokens"].keys())
        for tok in vocab:
            df[tok] += 1
    idf = {tok: math.log((n_docs + 1.0) / (cnt + 0.5)) + 1.0 for tok, cnt in df.items()}

    mapped_questions: list[dict[str, Any]] = []
    lec_heat: dict[str, dict[str, Any]] = {}
    for lec in lecs:
        lec_heat[lec["id"]] = {
            "lecture_id": lec["id"],
            "lecture_no": lec.get("no"),
            "lecture_title": lec["title"],
            "pdf_url": f"/api/vault/lectures/{urllib.parse.quote(lec['id'])}/pdf" if lec.get("has_pdf") else "",
            "question_hits": 0,
            "weighted_score": 0.0,
            "sections_hit": Counter(),
        }

    sec_heat: dict[tuple[str, str], dict[str, Any]] = {}

    for q_idx, q_text in enumerate(questions, 1):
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

        hits_out = []
        seen_lecs_for_q: set[str] = set()
        for rank, (sc, sec, terms) in enumerate(top_matches):
            rel_conf = round(min(0.99, sc / (max_s + 2.0) * (1.0 if rank == 0 else 0.85)), 2)
            hits_out.append({
                "lecture_id": sec["lecture_id"],
                "lecture_title": sec["lecture_title"],
                "section_title": sec["section_title"],
                "score": round(sc, 2),
                "confidence": rel_conf,
                "matched_terms": terms,
                "pdf_url": sec["pdf_url"],
                "snippet": sec["snippet"],
            })
            # 热度统计（第 1 命中权重 1.0，第 2 命中 0.5，第 3 命中 0.25）
            rank_w = 1.0 / (2 ** rank)
            lh = lec_heat.get(sec["lecture_id"])
            if lh is not None:
                if sec["lecture_id"] not in seen_lecs_for_q:
                    lh["question_hits"] += 1
                    seen_lecs_for_q.add(sec["lecture_id"])
                lh["weighted_score"] += rank_w
                lh["sections_hit"][sec["section_title"]] += 1

            skey = (sec["lecture_id"], sec["section_title"])
            if skey not in sec_heat:
                sec_heat[skey] = {
                    "lecture_id": sec["lecture_id"],
                    "lecture_title": sec["lecture_title"],
                    "section_title": sec["section_title"],
                    "pdf_url": sec["pdf_url"],
                    "hits": 0,
                    "weighted_score": 0.0,
                }
            sec_heat[skey]["hits"] += 1
            sec_heat[skey]["weighted_score"] += rank_w

        mapped_questions.append({
            "index": q_idx,
            "question": q_text[:300],
            "matches": hits_out,
        })

    # 汇总讲次热力图
    total_w = sum(x["weighted_score"] for x in lec_heat.values()) or 1.0
    max_w = max((x["weighted_score"] for x in lec_heat.values()), default=0.0) or 1.0
    heatmap_lectures = []
    for lh in lec_heat.values():
        top_secs = [s for s, _ in lh["sections_hit"].most_common(3)]
        heatmap_lectures.append({
            "lecture_id": lh["lecture_id"],
            "lecture_no": lh["lecture_no"],
            "lecture_title": lh["lecture_title"],
            "pdf_url": lh["pdf_url"],
            "question_hits": lh["question_hits"],
            "weighted_score": round(lh["weighted_score"], 2),
            "share_pct": round(lh["weighted_score"] / total_w * 100, 1) if lh["weighted_score"] > 0 else 0.0,
            "intensity": round(lh["weighted_score"] / max_w, 2) if lh["weighted_score"] > 0 else 0.0,
            "top_sections": top_secs,
        })

    hot_sections = sorted(
        sec_heat.values(),
        key=lambda x: (x["weighted_score"], x["hits"]),
        reverse=True,
    )[:12]
    for hs in hot_sections:
        hs["weighted_score"] = round(hs["weighted_score"], 2)

    return {
        "course": course_name,
        "course_id": course_id,
        "question_count": len(questions),
        "matched_question_count": sum(1 for q in mapped_questions if q["matches"]),
        "heatmap_lectures": heatmap_lectures,
        "hot_sections": hot_sections,
        "questions": mapped_questions,
    }
