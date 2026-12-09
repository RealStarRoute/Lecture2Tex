# -*- coding: utf-8 -*-
"""练习与测验：AI 深度命题 + 离线规则兜底、六项质量检测、组卷、闪卡与错题本。"""
from __future__ import annotations

import hashlib
import json
import random
import re
import time
import uuid
from datetime import date, timedelta
from pathlib import Path

from urllib.parse import quote as _quote

from . import qa, readonly, vault

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
QUESTIONS_FILE = DATA / "questions.json"
QUIZZES_FILE = DATA / "quizzes.json"
FLASHCARDS_FILE = DATA / "flashcards.json"
WRONG_FILE = DATA / "wrongbook.json"

TYPES = {"choice": "选择", "fill": "填空", "short": "简答", "proof": "证明"}
DIFFICULTY = {"easy": "易", "medium": "中", "hard": "难"}


def _read(path: Path, default):
    try:
        if path.is_file():
            return json.loads(path.read_text(encoding="utf-8"))
    except Exception:
        pass
    return default


def _write(path: Path, doc) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)


def _vault_points(course_id: str | None = None, vault_id: str | None = None) -> list[dict]:
    """从本地 Vault 讲义（fuse.json）提炼可出题/可制卡的知识点，全部自带视频与 PDF 跳转链接。"""
    vk = vault.extract_course_knowledge(course_id=course_id or None, vault_id=vault_id or None)
    pts: list[dict] = []
    for lec in vk.get("lectures") or []:
        lid = lec["id"]
        ldir = vault.resolve_lecture_dir(lid)
        fuse = vault._load_json(vault.lecture_content_dir(ldir) / "fuse.json") if ldir else {}
        for idx, sec in enumerate(fuse.get("sections") or []):
            title = str(sec.get("title") or "").strip()
            blocks = sec.get("blocks") or []
            texts = [str(b.get("text") or "").strip() for b in blocks if str(b.get("text") or "").strip()]
            if not title or not texts:
                continue
            summary = " ".join(texts)[:220]
            t0 = sec.get("t_start")
            if t0 is None and blocks:
                t0 = blocks[0].get("t")
            rurl = f"/reader.html?vault={_quote(lid)}&tab=pdf" + (f"&t={int(t0)}" if t0 is not None else "")
            pts.append({
                "id": f"vpt_{lid}_{idx}",
                "course_id": lec.get("course_id") or "",
                "course": lec.get("course") or "",
                "title": title,
                "summary": summary,
                "source_text": "\n".join(texts[:4])[:480],
                "importance": 0.72,
                "frequency": 1,
                "lecture_no": lec.get("no"),
                "lecture_title": lec.get("title"),
                "vault_id": lid,
                "start": t0,
                "reader_url": rurl,
                "tags": [lec.get("course") or "本地讲义"],
            })
            if len(pts) >= 40:
                return pts
    return pts


def _points(course_id: str | None, vault_id: str | None = None) -> list[dict]:
    pts = readonly.exam_points(course=course_id or None).get("points", [])
    if vault_id:
        matched = [p for p in pts if p.get("vault_id") == vault_id]
        if matched:
            return matched
        return _vault_points(course_id=course_id, vault_id=vault_id)
    if pts:
        return pts
    return _vault_points(course_id=course_id)


def _clamp(value, lo, hi):
    return max(lo, min(hi, value))


def _norm(text) -> str:
    return re.sub(r"\s+", "", str(text or "")).lower()


def _tokens(text) -> set:
    return set(re.findall(r"[0-9A-Za-z_\u4e00-\u9fff]{2,}", str(text or "").lower()))


def _jaccard(a: str, b: str) -> float:
    sa, sb = _tokens(a), _tokens(b)
    return len(sa & sb) / max(1, len(sa | sb))


def _seed(point_id: str, kind: str, index: int) -> int:
    raw = f"{point_id}|{kind}|{index}".encode("utf-8")
    return int(hashlib.md5(raw).hexdigest()[:8], 16)


def _clean_text(text: str) -> str:
    s = str(text or "").replace("\ufffd", " ")
    s = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f]", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s


def _repair_latex_str(text: str) -> str:
    """修复 LLM 在 JSON 字符串中少写反斜杠导致的 LaTeX 控制字符损坏（如 \\frac -> \\x0crac）。"""
    if not isinstance(text, str) or not text:
        return ""
    s = text.replace("\x0c", "\\f").replace("\x08", "\\b")
    s = re.sub(r"\t(?=(?:heta|au|imes|ext|an|o\b|ilde|riangle|op|frac|extbf|extrm))", r"\\t", s)
    s = re.sub(r"\r(?=(?:ho|ight|m\b|angle))", r"\\r", s)
    s = re.sub(r"\n(?=(?:abla|eq|u\b|ot\b))", r"\\n", s)
    return s.strip()


def _parse_json_array(raw: str) -> list[dict]:
    """容错解析 LLM 返回的 JSON 数组（剥离 markdown 围栏并修复非法 LaTeX 转义）。"""
    s = str(raw or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", s)
        s = re.sub(r"\s*```$", "", s).strip()
    lo = s.find("[")
    hi = s.rfind("]")
    if lo < 0 or hi <= lo:
        raise ValueError("模型未返回 JSON 数组")
    arr_str = s[lo:hi + 1]
    try:
        data = json.loads(arr_str)
    except json.JSONDecodeError:
        fixed = re.sub(r'(?<!\\)\\(?!["\\/bfnrtu])', r"\\\\", arr_str)
        data = json.loads(fixed)
    if not isinstance(data, list):
        raise ValueError("模型返回的 JSON 顶层不是数组")
    return [x for x in data if isinstance(x, dict)]


def _build_lecture_context(points: list[dict], course_id: str, vault_id: str, max_chars: int = 4600) -> str:
    """从本地 Vault 讲义（fuse.json）抽取完整公式、推导与物理/数学背景供 AI 深度命题。"""
    vids: list[str] = []
    if vault_id:
        vids.append(vault_id)
    for p in points:
        vid = str(p.get("vault_id") or "").strip()
        if vid and vid not in vids:
            vids.append(vid)
    if not vids and course_id:
        for lec in vault.list_lectures():
            if lec.get("course_id") == course_id:
                vids.append(lec["id"])
                if len(vids) >= 2:
                    break
    chunks: list[str] = []
    used = 0
    for vid in vids[:3]:
        ldir = vault.resolve_lecture_dir(vid)
        if not ldir:
            continue
        fuse = vault._load_json(vault.lecture_content_dir(ldir) / "fuse.json")
        secs = fuse.get("sections") or []
        if not secs:
            continue
        chunks.append(f"【讲义 {vid} 原文节选】")
        for sec in secs:
            stitle = _clean_text(sec.get("title") or "")
            blocks = sec.get("blocks") or []
            lines = [_clean_text(b.get("text") or "") for b in blocks if _clean_text(b.get("text") or "")]
            if not lines:
                continue
            piece = f"### {stitle}\n" + "\n".join(lines)
            if used + len(piece) > max_chars:
                remain = max_chars - used
                if remain > 160:
                    chunks.append(piece[:remain] + "…")
                break
            chunks.append(piece)
            used += len(piece)
        if used >= max_chars:
            break
    return "\n\n".join(chunks)


_BANNED_PHRASES = (
    "以上说法都不完整",
    "以上都不对",
    "以上都正确",
    "下列说法正确的是？",
    "核心结论是：______",
)


def _generate_questions_llm(
    points: list[dict],
    types: list[str],
    count: int,
    difficulty: str,
    course_id: str,
    vault_id: str,
) -> tuple[list[dict], str]:
    """调用大模型，基于本地讲义原文与考点生成大学考试级高质量题目。"""
    cfg = qa.resolve_llm_config()
    if not cfg.get("ready"):
        raise RuntimeError("未配置可用的 LLM API Key")

    sampled_points = points[:16]
    point_lines = []
    for idx, p in enumerate(sampled_points):
        title = _clean_text(p.get("title") or "")
        summary = _clean_text(p.get("summary") or "")
        src = _clean_text(p.get("source_text") or "")[:240]
        point_lines.append(f"[{idx}] 考点：{title}\n    摘要：{summary}" + (f"\n    摘录：{src}" if src else ""))
    lecture_ctx = _build_lecture_context(sampled_points, course_id, vault_id)

    type_names = [f"{t}（{TYPES[t]}）" for t in types]
    diff_label = DIFFICULTY.get(difficulty, "中")
    system_prompt = (
        "你是顶尖研究型大学理工科核心课程的命题教授，负责根据讲义原文和考点命制高质量期末考试题与进阶练习题。\n"
        "严格遵守以下命题红线与标准：\n"
        "1. 【严禁水题模板】绝对禁止使用“关于「X」，下列说法正确的是？”、“「X」的核心结论是：______”、“简述「X」的关键步骤、适用条件与常见错误”等空泛套话；绝对禁止出现“以上说法都不完整”“以上都不对”“以上都正确”等敷衍选项。\n"
        "2. 【紧扣讲义实质】每道题必须立足所给讲义原文中的具体物理图像、数学公式、推导假设、边界条件、守恒量或典型算例，考察学生的真正理解、定量分析或概念辨析能力，而不是机械抄写标题。\n"
        "3. 【选择题规范（type=choice）】题干给出具体条件/情境/推导前提；4 个选项长度大致均衡、语法平行；3 个干扰项必须针对学生真实易错点（如符号混淆、漏掉适用条件、极限行为判断错误、概念张冠李戴），不能一眼看出破绽；answer 填 A/B/C/D 之一。\n"
        "4. 【填空题规范（type=fill）】题干为完整的物理/数学陈述，用 ______ 挖去最核心的公式、物理量、定量关系、判据条件或极限结果（优先考察公式、条件与定量结论，避免仅挖空定理名称）；答案必须精确简短（通常 2~28 字），绝不允许把一整段话作为填空答案。\n"
        "5. 【简答/证明题规范（type=short 或 proof）】提出有具体抓手的分析、推导、比较或条件讨论问题（例如在给定约束下导出关系、比较两种情形并解释物理机制）；参考答案分点清晰（1. 2. 3.），逻辑严谨。\n"
        "6. 【公式与解析】数学公式严格使用合法 LaTeX（行内用 $...$），在 JSON 字符串中反斜杠必须双写（如 \\\\frac、\\\\alpha）。每道题必须给出详细的 explanation（解题思路、关键公式以及干扰项排除理由）。\n"
        "7. 【严格 JSON 输出】只输出一个合法 JSON 数组，不要输出任何额外解释文字。"
    )
    user_prompt = (
        f"请命制 {count} 道高质量题目，题型均匀覆盖：{', '.join(type_names)}，目标难度：{diff_label}（{difficulty}）。\n"
        "每道题的 JSON 对象必须包含以下字段：\n"
        '- "point_index": 整数（对应下方考点列表的编号 0..N-1）\n'
        '- "type": "choice" | "fill" | "short" | "proof"（必须是上面要求的题型之一）\n'
        '- "difficulty": "easy" | "medium" | "hard"\n'
        '- "stem": 题干（填空题必须包含 ______）\n'
        '- "options": 选择题为 4 个不含 A./B. 前缀的选项字符串数组；非选择题为空数组 []\n'
        '- "answer": 选择题填 "A"/"B"/"C"/"D"；填空/简答/证明填参考答案\n'
        '- "explanation": 详细解析（讲清正确推导/物理意义及易错点）\n\n'
        "=== 考点列表 ===\n"
        + "\n".join(point_lines)
        + ("\n\n=== 本地讲义原文（命题核心依据） ===\n" + lecture_ctx if lecture_ctx else "")
    )

    p_scope = vault_id or course_id or (sampled_points[0].get("course") if sampled_points else "")
    raw = qa.chat_completion(
        [{"role": "system", "content": system_prompt}, {"role": "user", "content": user_prompt}],
        cfg=cfg,
        timeout=75.0,
        temperature=0.4,
        max_tokens=min(4096, max(1800, count * 420)),
        disable_thinking=True,
        usage_job=f"刷题 · {p_scope}" if p_scope else "刷题出题",
        usage_stage="刷题出题",
    )
    items = _parse_json_array(raw)

    valid_bodies: list[tuple[dict, dict, str]] = []
    for idx, item in enumerate(items):
        kind = str(item.get("type") or "").strip().lower()
        if kind not in TYPES:
            kind = types[idx % len(types)]
        stem = _repair_latex_str(str(item.get("stem") or ""))
        explanation = _repair_latex_str(str(item.get("explanation") or ""))
        if len(stem) < 10 or any(bad in stem for bad in _BANNED_PHRASES):
            continue

        pidx = item.get("point_index")
        try:
            pidx_int = int(pidx)
            if not (0 <= pidx_int < len(sampled_points)):
                pidx_int = idx % len(sampled_points)
        except Exception:
            pidx_int = idx % len(sampled_points)
        point = sampled_points[pidx_int]

        diff = str(item.get("difficulty") or difficulty).strip().lower()
        if diff not in DIFFICULTY:
            diff = difficulty if difficulty in DIFFICULTY else "medium"

        if kind == "choice":
            raw_opts = item.get("options") or []
            opts = [re.sub(r"^[A-D][\.\、\s]+", "", _repair_latex_str(str(o))) for o in raw_opts if str(o or "").strip()]
            if len(opts) != 4 or len(set(_norm(o) for o in opts)) < 4:
                continue
            if any(any(bad in o for bad in _BANNED_PHRASES) for o in opts):
                continue
            ans_raw = str(item.get("answer") or "A").strip().upper()
            letter = ans_raw[:1] if ans_raw[:1] in "ABCD" else "A"
            ans_idx = "ABCD".index(letter)
            body = {
                "type": "choice",
                "stem": stem,
                "options": opts,
                "answer": letter,
                "answer_index": ans_idx,
                "answer_text": opts[ans_idx],
                "explanation": explanation or f"正确答案为 {letter}：{opts[ans_idx]}",
            }
        elif kind == "fill":
            ans = _repair_latex_str(str(item.get("answer") or ""))
            if not ans or len(ans) > 65:
                continue
            if "___" not in stem:
                stem = stem.rstrip("。.") + "：______。"
            body = {
                "type": "fill",
                "options": [],
                "stem": stem,
                "answer": ans,
                "answer_text": ans,
                "explanation": explanation or f"应填：{ans}",
            }
        else:
            ans = _repair_latex_str(str(item.get("answer") or ""))
            if len(ans) < 8:
                continue
            body = {
                "type": kind,
                "options": [],
                "stem": stem,
                "answer": ans,
                "answer_text": ans,
                "explanation": explanation or ans,
            }
        valid_bodies.append((point, body, diff))
        if len(valid_bodies) >= count:
            break

    if not valid_bodies:
        raise RuntimeError("模型输出未能通过题目质量校验")

    now = time.time()
    out: list[dict] = []
    for point, body, diff in valid_bodies:
        kind = body["type"]
        out.append({
            "id": "q_" + uuid.uuid4().hex[:10],
            "course_id": course_id or point.get("course_id") or "",
            "course": point.get("course") or "",
            "point_id": point.get("id"),
            "point_title": point.get("title"),
            "lecture_no": point.get("lecture_no"),
            "vault_id": point.get("vault_id") or vault_id,
            "t_start": point.get("start"),
            "reader_url": point.get("reader_url") or "",
            "type": kind,
            "type_label": TYPES[kind],
            "difficulty": diff,
            "difficulty_label": DIFFICULTY[diff],
            "score": 10 if kind in ("choice", "fill") else 15,
            "generated_by": "llm",
            "model": cfg.get("model") or "",
            "created": now,
            **body,
        })
    return out, str(cfg.get("model") or "")


_FALLBACK_DISTRACTORS = [
    "该结论在任意边界与参数条件下均无条件成立，与前提假设无关",
    "该规律仅用于定性估算，无法建立变量间的定量约束关系",
    "该性质与系统的约束条件或守恒关系完全独立，不随状态变化",
    "在极限情形下该关系必然发散，因此不能用于物理或工程分析",
]


def _pick_key_blank(text: str) -> tuple[str, str]:
    """从陈述句中提取一个简短核心术语/公式挖空，避免把整段话当填空答案。"""
    s = _clean_text(text)
    if not s:
        return "", ""
    # 1. 优先挖取行内数学公式
    m = re.search(r"\$([^$]{2,36})\$", s)
    if m:
        ans = m.group(0)
        stem = s[:m.start()] + "______" + s[m.end():]
        return stem, ans
    # 2. 按标点分句，优先取含核心结论的短子句（4~24 字）
    clauses = [c.strip() for c in re.split(r"[，,；;。：:]", s) if 4 <= len(c.strip()) <= 24]
    if clauses:
        target = clauses[-1] if len(clauses) > 1 else clauses[0]
        if target in s and len(s) > len(target) + 4:
            return s.replace(target, "______", 1), target
    # 3. 退回末尾短语
    if len(s) > 14:
        cut = max(4, min(14, len(s) // 3))
        ans = s[-cut:].rstrip("。.;；")
        stem = s[:-cut] + "______。"
        return stem, ans
    return f"该知识点的核心表述为：______。", s


def _choice(point: dict, points: list[dict], index: int) -> dict:
    rng = random.Random(_seed(point.get("id", ""), "choice", index))
    title = _clean_text(point.get("title") or "该知识点")
    correct = _clean_text(point.get("summary") or point.get("source_text") or title)
    others = []
    for p in points:
        if p.get("id") == point.get("id"):
            continue
        cand = _clean_text(p.get("summary") or p.get("source_text") or "")
        if len(cand) >= 8 and _norm(cand) != _norm(correct) and cand not in others:
            others.append(cand)
    rng.shuffle(others)
    options = [correct] + others[:3]
    for fb in _FALLBACK_DISTRACTORS:
        if len(options) >= 4:
            break
        if _norm(fb) not in {_norm(o) for o in options}:
            options.append(fb)
    rng.shuffle(options)
    answer_index = options.index(correct)
    letter = "ABCD"[answer_index]
    return {
        "type": "choice",
        "stem": f"结合课程讲义中「{title}」的定义与条件，下列判断最准确的是？",
        "options": options,
        "answer": letter,
        "answer_index": answer_index,
        "answer_text": correct,
        "explanation": f"根据讲义「{title}」的核心结论，正确选项为 {letter}：{correct}",
    }


def _fill(point: dict) -> dict:
    title = _clean_text(point.get("title") or "该知识点")
    base = _clean_text(point.get("summary") or point.get("source_text") or title)
    cloze_stem, blank_ans = _pick_key_blank(base)
    stem = f"在「{title}」相关内容中：{cloze_stem}"
    return {
        "type": "fill",
        "options": [],
        "stem": stem,
        "answer": blank_ans,
        "answer_text": blank_ans,
        "explanation": f"完整表述：{base}",
    }


def _short(point: dict, proof: bool = False) -> dict:
    title = _clean_text(point.get("title") or "该知识点")
    ans = _clean_text(point.get("source_text") or point.get("summary") or "")
    if proof:
        stem = f"结合讲义推导，请说明「{title}」的成立前提并给出关键推导思路。"
    else:
        stem = f"结合讲义内容，解释「{title}」的核心物理/数学含义，并指出应用时必须注意的前提条件。"
    return {
        "type": "proof" if proof else "short",
        "options": [],
        "stem": stem,
        "answer": ans,
        "answer_text": ans,
        "explanation": ans,
    }


def _quality(q: dict, previous: list[dict], point: dict, target: str) -> dict:
    answer = q.get("answer_text") or q.get("answer") or ""
    stem = q.get("stem") or ""
    importance = float(point.get("importance") or 0)
    coverage = round(_clamp(0.55 + 0.4 * importance + 0.05 * min(3, int(point.get("frequency") or 0)) / 3, 0, 1), 2)
    if q.get("type") == "fill":
        answerability = 0.88 if 2 <= len(answer) <= 48 else 0.55
    else:
        answerability = round(_clamp(0.45 + len(answer) / 140, 0, 1), 2)
    if q.get("type") == "choice":
        opts = [str(x) for x in q.get("options") or []]
        distinct = len(set(_norm(x) for x in opts)) / max(1, len(opts))
        has_bad = any(any(bad in o for bad in _BANNED_PHRASES) for o in opts)
        ambiguity = round(_clamp(0.05 + (1 - distinct) * 0.7 + (0.35 if has_bad else 0.0), 0, 1), 2)
    elif q.get("type") == "fill":
        ambiguity = 0.12 if 2 <= len(answer) <= 48 else 0.45
    else:
        ambiguity = 0.12
    duplicate = round(max([_jaccard(stem, p.get("stem") or "") for p in previous] or [0]), 2)
    leakage = 0.7 if (q.get("type") != "choice" and len(_norm(answer)) >= 3 and _norm(answer) in _norm(stem)) else 0.02
    target_score = {"easy": 0.35, "medium": 0.6, "hard": 0.85}.get(target, 0.6)
    actual = {"easy": 0.35, "medium": 0.6, "hard": 0.85}.get(q.get("difficulty", "medium"), 0.6)
    difficulty_fit = round(1 - abs(actual - target_score), 2)
    overall = round(_clamp(0.24 * coverage + 0.18 * answerability + 0.18 * (1 - ambiguity)
                           + 0.14 * (1 - duplicate) + 0.12 * (1 - leakage)
                           + 0.14 * difficulty_fit, 0, 1), 2)
    passed = overall >= 0.62 and ambiguity <= 0.4 and duplicate <= 0.5 and leakage <= 0.3
    return {
        "coverage": coverage, "answerability": answerability, "ambiguity": ambiguity,
        "duplicate": duplicate, "leakage": leakage, "difficulty_fit": difficulty_fit,
        "overall": overall, "passed": passed,
    }


def generate_questions(payload: dict, save: bool = True) -> dict:
    if not isinstance(payload, dict):
        raise ValueError("请求体必须是 JSON 对象")
    course_id = str(payload.get("course_id") or "").strip()
    vault_id = str(payload.get("vault_id") or "").strip()
    points = _points(course_id, vault_id=vault_id or None)
    wanted = [str(x) for x in payload.get("point_ids") or [] if x]
    if wanted:
        points = [p for p in points if p.get("id") in wanted]
    if not points:
        raise ValueError("没有可选考点或本地讲义，请先在「课程讲义」或「知识中心」准备数据")
    count = _clamp(int(payload.get("count") or 10), 1, 60)
    types = [t for t in (payload.get("types") or ["choice", "fill", "short"])
             if t in TYPES] or ["choice"]
    target = str(payload.get("difficulty") or "medium")
    use_llm = bool(payload.get("use_llm"))
    existing = _read(QUESTIONS_FILE, {"source": "file", "questions": []}).get("questions", [])
    previous = list(existing)
    generated: list[dict] = []
    generation_mode = "offline"
    model_used = ""
    fallback_reason = ""

    if use_llm:
        try:
            llm_qs, model_used = _generate_questions_llm(points, types, count, target, course_id, vault_id)
            point_by_id = {p.get("id"): p for p in points}
            for q in llm_qs:
                pt = point_by_id.get(q.get("point_id"), points[0])
                q["quality"] = _quality(q, previous, pt, target)
                previous.append(q)
                generated.append(q)
            generation_mode = "llm"
        except Exception as exc:
            fallback_reason = str(exc)
            generation_mode = "offline_fallback"

    if not generated:
        now = time.time()
        for i in range(count):
            point = points[i % len(points)]
            kind = types[i % len(types)]
            if kind == "choice":
                body = _choice(point, points, i)
            elif kind == "fill":
                body = _fill(point)
            elif kind == "proof":
                body = _short(point, proof=True)
            else:
                body = _short(point)
            imp = float(point.get("importance") or 0)
            diff = "hard" if imp >= 0.8 else ("medium" if imp >= 0.5 else "easy")
            q = {
                "id": "q_" + uuid.uuid4().hex[:10], "course_id": course_id or point.get("course_id") or "",
                "course": point.get("course") or "", "point_id": point.get("id"),
                "point_title": point.get("title"), "lecture_no": point.get("lecture_no"),
                "vault_id": point.get("vault_id") or vault_id,
                "t_start": point.get("start"),
                "reader_url": point.get("reader_url") or "",
                "type": kind, "type_label": TYPES[kind], "difficulty": diff,
                "difficulty_label": DIFFICULTY[diff], "score": 10 if kind in ("choice", "fill") else 15,
                "generated_by": "offline",
                "created": now, **body,
            }
            q["quality"] = _quality(q, previous, point, target)
            previous.append(q)
            generated.append(q)

    if save:
        existing.extend(generated)
        _write(QUESTIONS_FILE, {"source": "file", "updated": date.today().isoformat(),
                                "questions": existing[-800:]})
    out = {
        "source": "generated",
        "generation_mode": generation_mode,
        "model": model_used,
        "total": len(generated),
        "questions": generated,
    }
    if fallback_reason:
        out["fallback_reason"] = fallback_reason
    return out


def list_questions(course: str | None = None, point_id: str | None = None) -> dict:
    doc = _read(QUESTIONS_FILE, {"source": "empty", "questions": []})
    items = doc.get("questions", [])
    if course:
        items = [q for q in items if q.get("course_id") == course]
    if point_id:
        items = [q for q in items if q.get("point_id") == point_id]
    return {"source": doc.get("source", "empty"), "total": len(items),
            "questions": list(reversed(items))}


def delete_question(qid: str) -> bool:
    doc = _read(QUESTIONS_FILE, {"source": "file", "questions": []})
    before = len(doc.get("questions", []))
    doc["questions"] = [q for q in doc.get("questions", []) if q.get("id") != qid]
    if len(doc["questions"]) == before:
        return False
    _write(QUESTIONS_FILE, doc)
    return True


def check_questions(payload: dict) -> dict:
    ids = [str(x) for x in payload.get("question_ids") or [] if x]
    doc = _read(QUESTIONS_FILE, {"source": "file", "questions": []})
    items = doc.get("questions", [])
    if ids:
        items = [q for q in items if q.get("id") in ids]
    by_point: dict[str, dict] = {}
    issues = []
    for q in items:
        quality = q.get("quality") or {}
        point = q.get("point_id") or "unknown"
        row = by_point.setdefault(point, {"point_id": point, "point_title": q.get("point_title"),
                                          "count": 0, "passed": 0, "sum": 0.0})
        row["count"] += 1
        row["sum"] += float(quality.get("overall") or 0)
        row["passed"] += 1 if quality.get("passed") else 0
        for key in ("ambiguity", "duplicate", "leakage"):
            if float(quality.get(key) or 0) > (0.4 if key == "ambiguity" else 0.5):
                issues.append({"question_id": q.get("id"), "kind": key,
                               "value": quality.get(key), "stem": q.get("stem")})
    rows = []
    for row in by_point.values():
        row["average"] = round(row["sum"] / max(1, row["count"]), 2)
        row.pop("sum", None)
        rows.append(row)
    passed = sum(1 for q in items if (q.get("quality") or {}).get("passed"))
    overall = round(sum(float((q.get("quality") or {}).get("overall") or 0) for q in items)
                    / max(1, len(items)), 2)
    return {
        "source": "generated", "total": len(items), "passed": passed,
        "failed": len(items) - passed, "overall": overall,
        "coverage": round(sum(float((q.get("quality") or {}).get("coverage") or 0) for q in items)
                           / max(1, len(items)), 2),
        "issues": issues[:50], "by_point": sorted(rows, key=lambda x: -x["average"]),
        "dimensions": ["覆盖度", "可答性", "歧义", "重复", "泄题", "难度校准"],
    }


def build_quiz(payload: dict) -> dict:
    ids = [str(x) for x in payload.get("question_ids") or [] if x]
    doc = _read(QUESTIONS_FILE, {"source": "file", "questions": []})
    bank = {q.get("id"): q for q in doc.get("questions", [])}
    if ids:
        questions = [bank[x] for x in ids if x in bank]
    else:
        questions = list(bank.values())
    if not questions:
        raise ValueError("题库为空，请先生成题目")
    candidates = questions
    questions = [q for q in candidates if (q.get("quality") or {}).get("passed", True)]
    quality_fallback = not questions
    if quality_fallback:
        # 全部被质量检测标为“需复核”时仍允许组卷，避免二次生成后无法出卷的死路；
        # 前端会继续显示每题的质量徽章，可自行取舍。
        questions = candidates
    quiz_id = "quiz_" + uuid.uuid4().hex[:8]
    total = sum(int(q.get("score") or 10) for q in questions)
    quiz = {
        "id": quiz_id, "title": str(payload.get("title") or "限时测验").strip(),
        "course_id": payload.get("course_id") or questions[0].get("course_id"),
        "question_ids": [q.get("id") for q in questions],
        "time_limit": _clamp(int(payload.get("time_limit") or 30), 5, 240),
        "total_score": total, "created": time.time(),
        "blueprint": {t: sum(1 for q in questions if q.get("type") == t) for t in TYPES},
        "quality_fallback": quality_fallback,
        "quality_excluded": len(candidates) - len(questions),
    }
    docq = _read(QUIZZES_FILE, {"source": "file", "quizzes": []})
    docq.setdefault("quizzes", []).append(quiz)
    _write(QUIZZES_FILE, docq)
    return quiz


def list_quizzes(course: str | None = None) -> dict:
    doc = _read(QUIZZES_FILE, {"source": "empty", "quizzes": []})
    items = doc.get("quizzes", [])
    if course:
        items = [q for q in items if q.get("course_id") == course]
    return {"source": doc.get("source", "empty"), "total": len(items),
            "quizzes": list(reversed(items))}


def get_quiz(quiz_id: str, with_answers: bool = False) -> dict | None:
    doc = _read(QUIZZES_FILE, {"source": "file", "quizzes": []})
    quiz = next((q for q in doc.get("quizzes", []) if q.get("id") == quiz_id), None)
    if not quiz:
        return None
    bank = {q.get("id"): q for q in _read(QUESTIONS_FILE, {"questions": []}).get("questions", [])}
    questions = []
    for qid in quiz.get("question_ids", []):
        q = bank.get(qid)
        if not q:
            continue
        item = {k: v for k, v in q.items() if with_answers or k not in ("answer", "answer_text", "answer_index")}
        questions.append(item)
    return {**quiz, "questions": questions}


def _answer_correct(q: dict, answer) -> bool:
    if answer is None:
        return False
    if q.get("type") == "choice":
        return str(answer).strip().upper()[:1] == str(q.get("answer") or "").upper()[:1]
    expected = _norm(q.get("answer_text") or q.get("answer"))
    got = _norm(answer)
    if not got:
        return False
    if expected in got or got in expected:
        return True
    a, b = _tokens(expected), _tokens(got)
    return len(a & b) / max(1, len(a)) >= 0.35


def submit_quiz(quiz_id: str, answers: dict) -> dict:
    quiz = get_quiz(quiz_id, with_answers=True)
    if not quiz:
        raise ValueError("试卷不存在")
    answers = answers or {}
    rows = []
    score = 0
    for q in quiz.get("questions", []):
        got = answers.get(q.get("id"))
        ok = _answer_correct(q, got)
        if ok:
            score += int(q.get("score") or 10)
        else:
            add_wrong({"course_id": q.get("course_id"), "point_id": q.get("point_id"),
                       "point_title": q.get("point_title"), "question_id": q.get("id"),
                       "vault_id": q.get("vault_id") or "", "t_start": q.get("t_start"),
                       "reader_url": q.get("reader_url") or "",
                       "stem": q.get("stem"), "user_answer": got or "",
                       "answer": q.get("answer_text") or q.get("answer") or "",
                       "explanation": q.get("explanation") or q.get("answer_text") or q.get("answer") or ""})
        rows.append({"question_id": q.get("id"), "stem": q.get("stem"), "type": q.get("type"),
                     "point_id": q.get("point_id"), "vault_id": q.get("vault_id") or "",
                     "reader_url": q.get("reader_url") or "",
                     "user_answer": got or "", "correct": ok,
                     "answer": q.get("answer_text") or q.get("answer") or "",
                     "explanation": q.get("explanation") or "",
                     "score": int(q.get("score") or 10) if ok else 0})
    result = {"quiz_id": quiz_id, "score": score, "total_score": quiz.get("total_score", 0),
              "correct": sum(1 for r in rows if r["correct"]), "total": len(rows),
              "rows": rows, "submitted": time.time()}
    doc = _read(QUIZZES_FILE, {"source": "file", "quizzes": []})
    for q in doc.get("quizzes", []):
        if q.get("id") == quiz_id:
            q["last_result"] = result
    _write(QUIZZES_FILE, doc)
    return result


def flashcards(course: str | None = None, vault_id: str | None = None) -> dict:
    points = _points(course, vault_id=vault_id or None)
    doc = _read(FLASHCARDS_FILE, {"source": "file", "cards": {}, "custom": []})
    states = doc.get("cards", {})
    today = date.today().isoformat()
    cards = []
    for c in doc.get("custom", []):
        if course and c.get("course_id") and c.get("course_id") != course:
            continue
        if vault_id and c.get("vault_id") and c.get("vault_id") != vault_id:
            continue
        st = states.get(c["id"], {})
        cards.append({
            **c,
            "ease": st.get("ease", 2.5), "interval": st.get("interval", 0),
            "reviews": st.get("reviews", 0), "due": st.get("due", today),
            "due_now": st.get("due", today) <= today,
        })
    for p in points:
        cid = "fc_" + str(p.get("id"))
        st = states.get(cid, {})
        cards.append({
            "id": cid, "course_id": p.get("course_id"), "point_id": p.get("id"),
            "vault_id": p.get("vault_id") or "", "t_start": p.get("start"),
            "reader_url": p.get("reader_url") or "",
            "front": p.get("title"), "back": p.get("summary") or p.get("source_text") or "",
            "tags": p.get("tags") or [], "importance": p.get("importance"),
            "ease": st.get("ease", 2.5), "interval": st.get("interval", 0),
            "reviews": st.get("reviews", 0), "due": st.get("due", today),
            "due_now": st.get("due", today) <= today,
        })
    cards.sort(key=lambda c: (not c["due_now"], c["due"]))
    return {"source": "generated", "total": len(cards),
            "due": sum(1 for c in cards if c["due_now"]), "cards": cards}


def add_custom_flashcard(front: str, back: str, *, course_id: str = "", vault_id: str = "",
                         point_id: str = "", reader_url: str = "") -> dict:
    f = (front or "").strip()
    b = (back or "").strip()
    if not f or not b:
        raise ValueError("卡片正面与背面均不能为空")
    doc = _read(FLASHCARDS_FILE, {"source": "file", "cards": {}, "custom": []})
    card = {
        "id": "fc_qa_" + uuid.uuid4().hex[:8],
        "course_id": course_id,
        "point_id": point_id,
        "vault_id": vault_id,
        "reader_url": reader_url,
        "front": f[:240],
        "back": b[:1200],
        "tags": ["有问必答"],
        "importance": 0.8,
    }
    doc.setdefault("custom", []).append(card)
    _write(FLASHCARDS_FILE, doc)
    return card


def review_card(card_id: str, grade: str) -> dict:
    grade = grade if grade in ("again", "hard", "good", "easy") else "good"
    doc = _read(FLASHCARDS_FILE, {"source": "file", "cards": {}})
    card = doc.setdefault("cards", {}).setdefault(card_id, {})
    ease = float(card.get("ease", 2.5))
    interval = int(card.get("interval", 0))
    if grade == "again":
        interval, ease = 1, max(1.3, ease - 0.2)
    elif grade == "hard":
        interval, ease = max(1, int(interval * 1.2) or 1), max(1.3, ease - 0.1)
    elif grade == "easy":
        interval, ease = max(3, int(interval * 2.5) or 7), min(3.2, ease + 0.15)
    else:
        interval, ease = max(1, int(interval * 1.8) or 4), ease
    due = (date.today() + timedelta(days=interval)).isoformat()
    card.update({"ease": round(ease, 2), "interval": interval, "due": due,
                 "reviews": int(card.get("reviews", 0)) + 1,
                 "last_grade": grade, "last_review": date.today().isoformat()})
    _write(FLASHCARDS_FILE, doc)
    return {"id": card_id, **card}


def list_wrong(course: str | None = None, include_resolved: bool = False) -> dict:
    doc = _read(WRONG_FILE, {"source": "file", "items": []})
    items = doc.get("items", [])
    if course:
        items = [x for x in items if x.get("course_id") == course]
    if not include_resolved:
        items = [x for x in items if not x.get("resolved")]
    return {"source": doc.get("source", "file"), "total": len(items),
            "items": list(reversed(items))}


def add_wrong(entry: dict) -> dict:
    doc = _read(WRONG_FILE, {"source": "file", "items": []})
    item = {"id": "w_" + uuid.uuid4().hex[:8], "created": time.time(),
            "resolved": False, **entry}
    doc.setdefault("items", []).append(item)
    _write(WRONG_FILE, doc)
    return item


def update_wrong(wid: str, resolved: bool) -> bool:
    doc = _read(WRONG_FILE, {"source": "file", "items": []})
    item = next((x for x in doc.get("items", []) if x.get("id") == wid), None)
    if not item:
        return False
    item["resolved"] = bool(resolved)
    _write(WRONG_FILE, doc)
    return True


def delete_wrong(wid: str) -> bool:
    doc = _read(WRONG_FILE, {"source": "file", "items": []})
    before = len(doc.get("items", []))
    doc["items"] = [x for x in doc.get("items", []) if x.get("id") != wid]
    if len(doc["items"]) == before:
        return False
    _write(WRONG_FILE, doc)
    return True
