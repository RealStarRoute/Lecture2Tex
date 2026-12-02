"""ASR 语义增强的参考图条件重绘 + Render-and-Compare Critic 闭环（方案二升级版）。

将独立生图 API（``image_api.py``，如 ``qwen-image-2.1-turbo``）与既有 TikZ Critic 闭环
（``tikz_critic.py``）统一为三模式出版级重绘引擎：

- ``hybrid``（推荐）：
  1. 先结合原图、OCR 与 ASR 讲解上下文抽取结构化 ``Diagram IR``；
  2. 对纯数学解析图（``number_line`` / ``coordinate_plot`` / ``venn_set``）优先尝试
     TikZ 矢量代码重绘（可编辑 LaTeX/SVG），若 Critic 拒绝则自动回退到 Image-Edit；
  3. 对物理示意图、几何/受力/轨道/流程草图（``physics_schematic`` / ``geometry`` /
     ``flowchart`` / 复杂黑板草图）直接走 **参考图条件 Image-Edit + ASR + Critic 闭环**。
- ``image``：全部适合重绘的板书图均走 Image-Edit + ASR + Critic 闭环。
- ``tikz``：纯 TikZ/SVG Critic 闭环（保留原方案二路径用于消融对比）。

若最佳候选仍未通过 Critic 质量门槛（或检测到水印/伪影/漏标），自动优雅回退到白底纸面原图。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

from image_api import ImageAPIClient, ImageAPIError
import tikz_critic

TIKZ_PREFERRED_TYPES = frozenset({"number_line", "coordinate_plot", "venn_set"})

IMAGE_CRITIC_PROMPT = """你是一位极其严格的理工科教材插图审稿人（Render-and-Compare Critic）。
你将看到两张图：
- 左图（图 1）：教师黑板手绘图的白底纸面原图；
- 右图（图 2）：由生图模型结合课堂上下文重绘后的出版级候选图。

请结合下方结构化图语义（Diagram IR）与课堂讲授上下文，逐项核查右图是否忠实还原了左图的科学含义。

Diagram IR：
{ir_json}

课堂讲授上下文（ASR）：
{asr_context}

审稿核查项（严格打分 0.0~1.0）：
1. topology_score：几何拓扑、力学矢量方向、连接关系、曲线形态、虚实线是否与左图一致？
2. label_score：原图所有数学/物理符号（如 L、mg、F、x、y、角度等）是否准确清晰、拼写无误？有无把原图符号改错（如把 mg 改成 n）或凭空编造多余字母？
3. layout_score：各元素相对位置、倾角与比例是否与左图一致？
4. aesthetic_score：是否为纯白背景、线条清晰干净、符合教科书插图审美？
5. has_watermark_or_artifact：是否存在水印（如“AI生成”）、乱码文字、多余黑板边框或脏污？

只输出 JSON（禁止解释文字与 markdown 围栏）：
{{
  "topology_score": 0.0,
  "label_score": 0.0,
  "layout_score": 0.0,
  "aesthetic_score": 0.0,
  "has_watermark_or_artifact": false,
  "missing_labels": ["遗漏或写错的符号"],
  "extra_hallucinated_labels": ["凭空多出来的符号"],
  "verdict": "accept | repair | reject",
  "issues": ["最多 3 条最关键的科学或标注问题"],
  "repair_instruction": "若需重绘，给出一段英文/中文可直接喂给生图模型的精确修正指令（明确指出要保留什么、补上什么符号、删掉什么多余符号）；若 accept 则留空"
}}
"""


@dataclass
class ImageRedrawCandidate:
    """一次参考图重绘候选及其 Critic 评估结果。"""

    round_idx: int
    prompt: str
    image_bgr: np.ndarray | None = None
    image_bytes: bytes = b""
    model: str = ""
    protocol: str = ""
    elapsed_s: float = 0.0
    error: str = ""
    is_blank: bool = False
    ink_ratio: float = 0.0
    visual_sim: float = 0.0
    topology_score: float = 0.0
    label_score: float = 0.0
    layout_score: float = 0.0
    aesthetic_score: float = 0.0
    has_watermark_or_artifact: bool = False
    missing_labels: list[str] = field(default_factory=list)
    extra_hallucinated_labels: list[str] = field(default_factory=list)
    verdict: str = "reject"
    issues: list[str] = field(default_factory=list)
    repair_instruction: str = ""
    total_score: float = 0.0

    def to_audit(self) -> dict[str, Any]:
        return {
            "round": self.round_idx,
            "model": self.model,
            "protocol": self.protocol,
            "elapsed_s": round(self.elapsed_s, 2),
            "error": self.error[:200] if self.error else "",
            "is_blank": self.is_blank,
            "ink_ratio": round(self.ink_ratio, 4),
            "visual_sim": round(self.visual_sim, 3),
            "topology_score": round(self.topology_score, 3),
            "label_score": round(self.label_score, 3),
            "layout_score": round(self.layout_score, 3),
            "aesthetic_score": round(self.aesthetic_score, 3),
            "has_watermark_or_artifact": self.has_watermark_or_artifact,
            "missing_labels": self.missing_labels,
            "extra_hallucinated_labels": self.extra_hallucinated_labels,
            "verdict": self.verdict,
            "issues": self.issues,
            "total_score": round(self.total_score, 3),
        }


@dataclass
class DiagramRedrawResult:
    """统一重绘引擎结果（可产出 image_redraw PNG 或 TikZ 代码/SVG）。"""

    accepted: bool
    backend: str = "none"  # "image" | "tikz" | "none"
    mode: str = "hybrid"
    diagram_type: str = "unknown"
    skipped: bool = False
    skip_reason: str = ""
    ir: dict[str, Any] | None = None
    # Image-Edit 产物
    image_bgr: np.ndarray | None = None
    image_bytes: bytes = b""
    best_image_candidate: ImageRedrawCandidate | None = None
    image_candidates: list[ImageRedrawCandidate] = field(default_factory=list)
    # TikZ 产物（hybrid/tikz 路径）
    tikz_result: tikz_critic.TikzSynthesisResult | None = None
    rounds_used: int = 0

    def to_audit(self) -> dict[str, Any]:
        best_score = 0.0
        if self.backend == "image" and self.best_image_candidate is not None:
            best_score = self.best_image_candidate.total_score
        elif self.backend == "tikz" and self.tikz_result and self.tikz_result.best_candidate:
            best_score = self.tikz_result.best_candidate.total_score
        elif self.best_image_candidate is not None:
            best_score = self.best_image_candidate.total_score
        elif self.tikz_result and self.tikz_result.best_candidate:
            best_score = self.tikz_result.best_candidate.total_score

        out: dict[str, Any] = {
            "accepted": self.accepted,
            "backend": self.backend,
            "mode": self.mode,
            "diagram_type": self.diagram_type,
            "skipped": self.skipped,
            "skip_reason": self.skip_reason,
            "rounds_used": self.rounds_used,
            "best_score": round(best_score, 3),
            "ir": self.ir,
        }
        if self.image_candidates:
            out["image_candidates"] = [c.to_audit() for c in self.image_candidates]
        if self.tikz_result is not None:
            out["tikz_critic"] = self.tikz_result.to_audit()
        return out


def trim_white_margin(
    bgr: np.ndarray,
    *,
    pad: int = 24,
    white_thresh: int = 245,
) -> np.ndarray:
    """裁掉方形补边生成图四周多余的纯白留白，恢复紧凑纵横比。"""
    if bgr is None or bgr.size == 0:
        return bgr
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    mask = gray < white_thresh
    if not np.any(mask):
        return bgr
    ys, xs = np.where(mask)
    h, w = gray.shape[:2]
    y0 = max(0, int(ys.min()) - pad)
    y1 = min(h, int(ys.max()) + pad + 1)
    x0 = max(0, int(xs.min()) - pad)
    x1 = min(w, int(xs.max()) + pad + 1)
    if (y1 - y0) < 32 or (x1 - x0) < 32:
        return bgr
    return bgr[y0:y1, x0:x1].copy()


def _check_blank_or_solid(bgr: np.ndarray) -> tuple[bool, float]:
    """检测图片是否几乎空白（墨迹 <0.2%）或整幅纯黑/过暗（>75%）。"""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY) if bgr.ndim == 3 else bgr
    ink_ratio = float((gray < 210).mean())
    return (ink_ratio < 0.002 or ink_ratio > 0.75), ink_ratio


def _encode_png(bgr: np.ndarray) -> bytes:
    ok, buf = cv2.imencode(".png", bgr)
    if not ok:
        raise RuntimeError("PNG 编码失败")
    return buf.tobytes()


def extract_diagram_ir(
    vlm_client: Any,
    paper_img: np.ndarray,
    raw_crop: np.ndarray,
    *,
    ocr_lines: list[str] | None = None,
    asr_context: str = "",
    caption: str = "",
    max_tokens: int = 2048,
) -> dict[str, Any]:
    """抽取结构化 Diagram IR（复用 tikz_critic.IR_PROMPT）。"""
    paper_bgr = cv2.cvtColor(paper_img, cv2.COLOR_GRAY2BGR) if paper_img.ndim == 2 else paper_img
    raw_bgr = cv2.cvtColor(raw_crop, cv2.COLOR_GRAY2BGR) if raw_crop.ndim == 2 else raw_crop
    ir_prompt = tikz_critic.IR_PROMPT.format(
        ocr="\n".join((ocr_lines or [])[:45]) or "（无）",
        asr=asr_context.strip() or "（无对应时段语音）",
        caption=caption or "（无）",
    )
    try:
        raw = tikz_critic._chat_vlm(
            vlm_client, ir_prompt, [paper_bgr, raw_bgr],
            max_tokens=max_tokens, temperature=0.0,
        )
        parsed = tikz_critic.parse_json_obj(raw)
        if isinstance(parsed, dict):
            return parsed
    except Exception:  # noqa: BLE001
        pass
    return {"diagram_type": "unknown", "labels": [], "elements": []}


def _extract_label_strings(ir: dict[str, Any]) -> list[str]:
    out: list[str] = []
    for item in (ir.get("labels") or []):
        if isinstance(item, dict):
            txt = str(item.get("text") or item.get("latex") or "").strip()
            pos = str(item.get("position") or "").strip()
            if txt:
                out.append(f"{txt} ({pos})" if pos else txt)
        elif isinstance(item, str) and item.strip():
            out.append(item.strip())
    return out[:16]


def _extract_element_strings(ir: dict[str, Any]) -> list[str]:
    out: list[str] = []
    for item in (ir.get("elements") or []):
        if isinstance(item, dict):
            desc = str(item.get("desc") or item.get("description") or item.get("kind") or "").strip()
            if desc:
                out.append(desc)
        elif isinstance(item, str) and item.strip():
            out.append(item.strip())
    return out[:12]


def build_image_edit_prompt(
    ir: dict[str, Any],
    *,
    ocr_lines: list[str] | None = None,
    asr_context: str = "",
    caption: str = "",
    repair_instruction: str = "",
    missing_labels: list[str] | None = None,
    extra_labels: list[str] | None = None,
) -> str:
    """根据 Diagram IR + ASR 上下文构造高保真科学插图参考重绘提示词。"""
    dtype = str(ir.get("diagram_type") or "unknown")
    summary = str(ir.get("summary") or ir.get("title") or caption or "scientific lecture blackboard diagram").strip()
    elems = _extract_element_strings(ir)
    labels = _extract_label_strings(ir)
    rels = [str(r).strip() for r in (ir.get("relations") or [])[:8] if str(r).strip()]

    parts = [
        "Redraw the provided hand-drawn blackboard sketch into a crisp, publication-grade "
        "academic textbook scientific illustration on a pure solid white (#FFFFFF) background.",
        "CRITICAL FAITHFULNESS RULES: Strictly preserve the EXACT spatial layout, tilt angles, "
        "geometry, solid vs. dashed lines, arrow directions, and relative positions of every "
        "element in the reference sketch. Do NOT rotate, mirror, or invent unrelated objects.",
        f"Diagram subject ({dtype}): {summary}.",
    ]
    if elems:
        parts.append("Key geometric/physical elements to render cleanly: " + "; ".join(elems) + ".")
    if rels:
        parts.append("Spatial and physical relations: " + "; ".join(rels) + ".")
    if labels:
        parts.append(
            "EXACT mathematical/physical labels to keep clearly legible in clean academic "
            "italic serif typography at their original locations: ["
            + ", ".join(labels)
            + "]. Do NOT replace, misspell, drop, or invent extra letters."
        )
    else:
        parts.append(
            "Preserve only the exact symbols visible in the reference sketch; do not invent random text."
        )
    if asr_context:
        excerpt = " ".join(asr_context.strip().split())[:260]
        parts.append(f"Lecture speech context (for disambiguating blurry strokes only): {excerpt}.")
    elif ocr_lines:
        ocr_excerpt = "; ".join(ln.strip() for ln in ocr_lines[:8] if ln.strip())[:200]
        if ocr_excerpt:
            parts.append(f"Nearby blackboard text context: {ocr_excerpt}.")

    parts.append(
        "Visual style: clean flat 2D vector-like textbook line art, uniform crisp thin black ink "
        "lines, subtle academic blue or red accents ONLY for force/momentum/velocity vectors if "
        "present, pure white background, NO shading gradients, NO 3D photorealism, NO chalk "
        "smudges, NO blackboard border, NO watermarks, NO 'AI生成' text."
    )

    if repair_instruction or missing_labels or extra_labels:
        fix_bits: list[str] = []
        if repair_instruction:
            fix_bits.append(repair_instruction.strip())
        if missing_labels:
            fix_bits.append(
                "MUST include and clearly draw these previously missing/misread labels: "
                + ", ".join(missing_labels[:8])
            )
        if extra_labels:
            fix_bits.append(
                "REMOVE these hallucinated/unwanted extra labels: "
                + ", ".join(extra_labels[:8])
            )
        parts.append("CORRECTIONS REQUIRED FROM PREVIOUS ATTEMPT: " + " | ".join(fix_bits))

    return "\n".join(parts)


def critic_review_redraw(
    vlm_client: Any,
    paper_img: np.ndarray,
    redraw_bgr: np.ndarray,
    ir: dict[str, Any],
    *,
    asr_context: str = "",
    max_tokens: int = 2048,
) -> dict[str, Any]:
    """用 VLM Critic 对比原图与重绘候选图，返回结构化审稿评分。"""
    paper_bgr = cv2.cvtColor(paper_img, cv2.COLOR_GRAY2BGR) if paper_img.ndim == 2 else paper_img
    prompt = IMAGE_CRITIC_PROMPT.format(
        ir_json=json.dumps(ir, ensure_ascii=False, indent=2),
        asr_context=asr_context or "（无）",
    )
    raw = tikz_critic._chat_vlm(
        vlm_client, prompt, [paper_bgr, redraw_bgr],
        max_tokens=max_tokens, temperature=0.0,
    )
    return tikz_critic.parse_json_obj(raw) or {}


def _score_candidate(
    cand: ImageRedrawCandidate,
    paper_img: np.ndarray,
    vlm_client: Any,
    ir: dict[str, Any],
    *,
    asr_context: str = "",
    max_tokens: int = 2048,
) -> None:
    """对单张重绘候选执行确定性指标 + VLM Render-and-Compare Critic 打分。"""
    if cand.image_bgr is None or cand.image_bgr.size == 0:
        cand.verdict = "reject"
        cand.total_score = 0.0
        return

    is_blank, ink_ratio = _check_blank_or_solid(cand.image_bgr)
    cand.is_blank = is_blank
    cand.ink_ratio = ink_ratio
    if is_blank:
        cand.verdict = "reject"
        cand.issues = [f"重绘图几乎空白或纯黑（ink_ratio={ink_ratio:.4f}）"]
        cand.total_score = 0.0
        return

    sim = tikz_critic.compute_visual_similarity(paper_img, cand.image_bgr)
    cand.visual_sim = float(sim[0]) if isinstance(sim, tuple) else float(sim)

    try:
        crit = critic_review_redraw(
            vlm_client,
            paper_img,
            cand.image_bgr,
            ir,
            asr_context=asr_context,
            max_tokens=max_tokens,
        )
    except Exception as exc:  # noqa: BLE001
        crit = {}
        cand.issues = [f"Critic 审稿调用失败：{exc}"]

    def _clamp(val: Any, default: float = 0.0) -> float:
        try:
            return max(0.0, min(1.0, float(val)))
        except (TypeError, ValueError):
            return default

    if crit:
        cand.topology_score = _clamp(crit.get("topology_score"), 0.0)
        cand.label_score = _clamp(crit.get("label_score"), 0.0)
        cand.layout_score = _clamp(crit.get("layout_score"), 0.0)
        cand.aesthetic_score = _clamp(crit.get("aesthetic_score"), 0.0)
        cand.has_watermark_or_artifact = bool(crit.get("has_watermark_or_artifact", False))
        cand.missing_labels = [
            str(x).strip() for x in (crit.get("missing_labels") or []) if str(x).strip()
        ]
        cand.extra_hallucinated_labels = [
            str(x).strip()
            for x in (crit.get("extra_hallucinated_labels") or [])
            if str(x).strip()
        ]
        verdict = str(crit.get("verdict") or "repair").strip().lower()
        cand.verdict = verdict if verdict in ("accept", "repair", "reject") else "repair"
        cand.issues = [str(x).strip() for x in (crit.get("issues") or []) if str(x).strip()]
        cand.repair_instruction = str(crit.get("repair_instruction") or "").strip()
    else:
        cand.topology_score = cand.visual_sim
        cand.label_score = 0.5
        cand.layout_score = cand.visual_sim
        cand.aesthetic_score = 0.7
        cand.verdict = "repair"

    cand.total_score = (
        0.30 * cand.topology_score
        + 0.30 * cand.label_score
        + 0.20 * cand.layout_score
        + 0.10 * cand.aesthetic_score
        + 0.10 * cand.visual_sim
    )
    if cand.has_watermark_or_artifact:
        cand.total_score *= 0.4
        if "检测到水印或明显伪影" not in cand.issues:
            cand.issues.insert(0, "检测到水印或明显伪影")


def _candidate_accepted(cand: ImageRedrawCandidate, min_score: float) -> bool:
    if cand.image_bgr is None or cand.is_blank or cand.has_watermark_or_artifact:
        return False
    if cand.verdict == "reject":
        return False
    if cand.verdict == "accept" and cand.total_score >= min_score:
        return True
    if cand.total_score >= max(min_score + 0.08, 0.84) and not cand.missing_labels:
        return True
    return False


def redraw_with_image_api(
    vlm_client: Any,
    img_client: ImageAPIClient,
    paper_img: np.ndarray,
    raw_crop: np.ndarray,
    *,
    ir: dict[str, Any] | None = None,
    ocr_lines: list[str] | None = None,
    asr_context: str = "",
    caption: str = "",
    max_rounds: int = 1,
    min_score: float = 0.74,
    max_tokens: int = 2048,
) -> DiagramRedrawResult:
    """运行「ASR 语义 IR → 参考图条件重绘 → Render-and-Compare Critic → 靶向修补」闭环。"""
    if ir is None:
        ir = extract_diagram_ir(
            vlm_client,
            paper_img,
            raw_crop,
            ocr_lines=ocr_lines,
            asr_context=asr_context,
            caption=caption,
            max_tokens=max_tokens,
        )

    dtype = str(ir.get("diagram_type") or "unknown").strip()
    if dtype in ("photo", "table", "text_only", "unsuitable"):
        return DiagramRedrawResult(
            accepted=False,
            backend="none",
            mode="image",
            diagram_type=dtype,
            skipped=True,
            skip_reason=str(ir.get("skip_reason") or f"diagram_type={dtype} 不适合重绘"),
            ir=ir,
        )

    candidates: list[ImageRedrawCandidate] = []
    repair_instruction = ""
    missing_labels: list[str] = []
    extra_labels: list[str] = []
    rounds_used = 0

    for r_idx in range(max(0, int(max_rounds)) + 1):
        prompt = build_image_edit_prompt(
            ir,
            ocr_lines=ocr_lines,
            asr_context=asr_context,
            caption=caption,
            repair_instruction=repair_instruction,
            missing_labels=missing_labels,
            extra_labels=extra_labels,
        )
        cand = ImageRedrawCandidate(round_idx=r_idx, prompt=prompt)
        try:
            gen = img_client.edit_image(
                prompt,
                paper_img,
                pad_square=True,
                stage="4/7 手绘图重绘 · Image API" if r_idx == 0 else "4/7 手绘图修补 · Image API",
            )
            trimmed = trim_white_margin(gen.image_bgr, pad=24)
            cand.image_bgr = trimmed
            cand.image_bytes = _encode_png(trimmed)
            cand.model = gen.model
            cand.protocol = gen.protocol
            cand.elapsed_s = gen.elapsed_s
        except ImageAPIError as exc:
            cand.error = str(exc)
            cand.issues = [f"生图 API 失败：{exc}"]
            cand.verdict = "reject"
            candidates.append(cand)
            break

        _score_candidate(
            cand,
            paper_img,
            vlm_client,
            ir,
            asr_context=asr_context,
            max_tokens=max_tokens,
        )
        candidates.append(cand)
        rounds_used = r_idx

        if _candidate_accepted(cand, min_score=min_score):
            return DiagramRedrawResult(
                accepted=True,
                backend="image",
                mode="image",
                diagram_type=dtype,
                ir=ir,
                image_bgr=cand.image_bgr,
                image_bytes=cand.image_bytes,
                best_image_candidate=cand,
                image_candidates=candidates,
                rounds_used=rounds_used,
            )

        repair_instruction = cand.repair_instruction or "；".join(cand.issues[:2])
        missing_labels = list(cand.missing_labels)
        extra_labels = list(cand.extra_hallucinated_labels)

    best = max(candidates, key=lambda c: c.total_score) if candidates else None
    accepted = bool(best and _candidate_accepted(best, min_score=min_score))
    return DiagramRedrawResult(
        accepted=accepted,
        backend="image" if accepted else "none",
        mode="image",
        diagram_type=dtype,
        ir=ir,
        image_bgr=best.image_bgr if (accepted and best) else None,
        image_bytes=best.image_bytes if (accepted and best) else b"",
        best_image_candidate=best,
        image_candidates=candidates,
        rounds_used=rounds_used,
    )


def redraw_diagram(
    vlm_client: Any,
    paper_img: np.ndarray,
    raw_crop: np.ndarray,
    *,
    mode: str = "hybrid",
    img_client: ImageAPIClient | None = None,
    tectonic: str | None = None,
    ocr_lines: list[str] | None = None,
    asr_context: str = "",
    caption: str = "",
    tikz_k: int = 2,
    tikz_rounds: int = 2,
    image_rounds: int = 1,
    min_image_score: float = 0.74,
    max_tokens: int = 4096,
) -> DiagramRedrawResult:
    """统一路由入口：支持 ``hybrid`` / ``image`` / ``tikz`` 三种重绘策略。"""
    norm_mode = (mode or "hybrid").strip().lower()
    if norm_mode == "tikz":
        if not tectonic:
            return DiagramRedrawResult(
                accepted=False, backend="none", mode="tikz",
                skipped=True, skip_reason="找不到 tectonic",
            )
        syn = tikz_critic.synthesize_tikz(
            vlm_client,
            paper_img,
            raw_crop,
            tectonic=tectonic,
            ocr_lines=ocr_lines,
            asr_context=asr_context,
            caption=caption,
            k_candidates=tikz_k,
            max_rounds=tikz_rounds,
            mode="critic",
            max_tokens=max_tokens,
        )
        return DiagramRedrawResult(
            accepted=syn.accepted,
            backend="tikz" if syn.accepted else "none",
            mode="tikz",
            diagram_type=syn.diagram_type,
            skipped=syn.skipped,
            skip_reason=syn.skip_reason,
            ir=syn.ir,
            tikz_result=syn,
            rounds_used=syn.rounds_used,
        )

    ir = extract_diagram_ir(
        vlm_client,
        paper_img,
        raw_crop,
        ocr_lines=ocr_lines,
        asr_context=asr_context,
        caption=caption,
        max_tokens=min(max_tokens, 2048),
    )
    dtype = str(ir.get("diagram_type") or "unknown").strip()

    if dtype in ("photo", "table", "text_only", "unsuitable"):
        return DiagramRedrawResult(
            accepted=False,
            backend="none",
            mode=norm_mode,
            diagram_type=dtype,
            skipped=True,
            skip_reason=str(ir.get("skip_reason") or f"diagram_type={dtype} 不适合重绘"),
            ir=ir,
        )

    if norm_mode == "image":
        if img_client is None:
            return DiagramRedrawResult(
                accepted=False, backend="none", mode="image",
                diagram_type=dtype, skipped=True,
                skip_reason="未配置独立生图 API（image_api_config.json）",
                ir=ir,
            )
        return redraw_with_image_api(
            vlm_client,
            img_client,
            paper_img,
            raw_crop,
            ir=ir,
            ocr_lines=ocr_lines,
            asr_context=asr_context,
            caption=caption,
            max_rounds=image_rounds,
            min_score=min_image_score,
            max_tokens=min(max_tokens, 2048),
        )

    # hybrid 模式：
    # 1. 纯数学解析图（数轴/函数坐标/韦恩图）且 tectonic 可用 -> 先走 TikZ（可编辑矢量代码）
    tikz_res: tikz_critic.TikzSynthesisResult | None = None
    if dtype in TIKZ_PREFERRED_TYPES and tectonic:
        tikz_res = tikz_critic.synthesize_tikz(
            vlm_client,
            paper_img,
            raw_crop,
            tectonic=tectonic,
            ocr_lines=ocr_lines,
            asr_context=asr_context,
            caption=caption,
            k_candidates=tikz_k,
            max_rounds=tikz_rounds,
            mode="critic",
            max_tokens=max_tokens,
        )
        if tikz_res.accepted:
            return DiagramRedrawResult(
                accepted=True,
                backend="tikz",
                mode="hybrid",
                diagram_type=dtype,
                ir=ir,
                tikz_result=tikz_res,
                rounds_used=tikz_res.rounds_used,
            )

    # 2. 物理示意图/几何图/复杂黑板草图，或 TikZ 未通过时 -> 走独立生图 API + Critic 闭环
    if img_client is not None:
        img_res = redraw_with_image_api(
            vlm_client,
            img_client,
            paper_img,
            raw_crop,
            ir=ir,
            ocr_lines=ocr_lines,
            asr_context=asr_context,
            caption=caption,
            max_rounds=image_rounds,
            min_score=min_image_score,
            max_tokens=min(max_tokens, 2048),
        )
        img_res.mode = "hybrid"
        img_res.tikz_result = tikz_res
        return img_res

    # 3. 未配置生图 API 时，兜底回退到 TikZ
    if tikz_res is None and tectonic:
        tikz_res = tikz_critic.synthesize_tikz(
            vlm_client,
            paper_img,
            raw_crop,
            tectonic=tectonic,
            ocr_lines=ocr_lines,
            asr_context=asr_context,
            caption=caption,
            k_candidates=tikz_k,
            max_rounds=tikz_rounds,
            mode="critic",
            max_tokens=max_tokens,
        )
        return DiagramRedrawResult(
            accepted=tikz_res.accepted,
            backend="tikz" if tikz_res.accepted else "none",
            mode="hybrid",
            diagram_type=dtype,
            ir=ir,
            tikz_result=tikz_res,
            rounds_used=tikz_res.rounds_used,
        )

    return DiagramRedrawResult(
        accepted=False,
        backend="none",
        mode="hybrid",
        diagram_type=dtype,
        ir=ir,
        tikz_result=tikz_res,
    )
