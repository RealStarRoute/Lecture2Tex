#!/usr/bin/env python3
"""structured_writer.py —— 实验组 R：结构化 JSON 写稿 + 确定性 LaTeX 渲染器（Stage 2）。

将「数学推理/讲义组织」与「LaTeX 环境/排版」解耦：
- 模型只输出结构化 JSON（标题、定义/定理/例题/证明/段落块、前提条件、推导步骤、结果）；
- 程序确定性渲染为合法 LaTeX，统计 JSON 转义错误、截断率与回退率。
仅用于实验组 R 探索，未验证显著收益前不进入默认生产配置。
"""
from __future__ import annotations

import json
import re
from typing import Any

STRUCTURED_SYSTEM = (
    "你是大学数学讲义编撰专家。请把给定课堂板书与讲解整理为结构化 JSON 讲义，"
    "专注数学正确性、前提完整性和推导严谨性，严格输出合法 JSON（LaTeX 反斜杠双写），"
    "不要 markdown 代码围栏或额外解释。"
)

STRUCTURED_USER_SUFFIX = """\

请严格按以下 JSON 结构输出本节讲义（所有 LaTeX 公式内的反斜杠必须双写为 `\\\\`）：
{
  "title": "本节标题（≤14字）",
  "blocks": [
    {
      "type": "paragraph|definition|theorem|lemma|proposition|corollary|example|proof|remark",
      "name": "可选名称（如 最大公因式），无则空串",
      "conditions": ["关键前提条件列表，无则空数组"],
      "steps": [
        {"text": "中文叙述（可含行内 $...$）", "formula": "可选独立展示公式（不含定界符），无则空串"}
      ],
      "result": "可选最终结论/答案，无则空串",
      "sources": ["B001L001"]
    }
  ]
}
要求：保留所有重要定义、定理、证明关键步骤与例题数据；禁止编造无依据公式；遇到教师口述跨代数结构推广须核验并保留适用范围。
"""

_VALID_ENVS = {"definition", "theorem", "lemma", "proposition", "corollary", "example", "proof", "remark"}


def parse_structured_json(raw: str) -> tuple[dict[str, Any] | None, str]:
    """容错解析模型输出的结构化讲义 JSON，返回 (obj, error_reason)。"""
    s = re.sub(r"^```(?:json)?\s*|\s*```$", "", (raw or "").strip())
    if not s:
        return None, "empty_response"
    cands = [s]
    m = re.search(r"\{.*\}", s, re.S)
    if m and m.group(0) != s:
        cands.append(m.group(0))
    last_err = ""
    for c in cands:
        for txt in (c, re.sub(r'(?<!\\)\\(?![\\/"bfnrtu])', r"\\\\", c)):
            try:
                obj = json.loads(txt)
                if isinstance(obj, dict) and isinstance(obj.get("blocks"), list):
                    return obj, ""
            except json.JSONDecodeError as exc:
                last_err = str(exc)[:120]
    return None, f"json_decode_error: {last_err}"


def render_structured_to_tex(doc: dict[str, Any]) -> str:
    """将结构化讲义 JSON 确定性渲染为合法 LaTeX 章节正文。"""
    title = str(doc.get("title") or "未命名章节").strip()
    out: list[str] = [f"\\section{{{title}}}", ""]

    for blk in doc.get("blocks") or []:
        if not isinstance(blk, dict):
            continue
        btype = str(blk.get("type") or "paragraph").strip().lower()
        name = str(blk.get("name") or "").strip()
        conds = [str(c).strip() for c in (blk.get("conditions") or []) if str(c).strip()]
        steps = blk.get("steps") or []
        result = str(blk.get("result") or "").strip()

        inner: list[str] = []
        if conds:
            inner.append("前提条件：" + "；".join(conds) + "。")
        for st in steps:
            if not isinstance(st, dict):
                continue
            txt = str(st.get("text") or "").strip()
            form = str(st.get("formula") or "").strip()
            if txt:
                inner.append(txt)
            if form:
                # 剥离可能误带的定界符
                form_c = re.sub(r"^(?:\$\$|\\\[)\s*|\s*(?:\$\$|\\\])$", "", form).strip()
                if form_c:
                    inner.append(f"\\[\n{form_c}\n\\]")
        if result:
            inner.append(result)
        if not inner:
            continue

        body = "\n\n".join(inner)
        if btype in _VALID_ENVS:
            if name and btype != "proof":
                out.append(f"\\begin{{{btype}}}[{name}]\n{body}\n\\end{{{btype}}}")
            else:
                out.append(f"\\begin{{{btype}}}\n{body}\n\\end{{{btype}}}")
        else:
            out.append(body)
        out.append("")

    return "\n".join(out).strip() + "\n"
