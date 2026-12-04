"""ASR 语义增强的参考图条件重绘 + Render-and-Compare Critic 闭环（方案二 v2）。

核心升级（将真实黑板图通过率从 ~60% 推向 ~90%）：
1. **按图形类别隔离提示词**（``geometry`` / ``coordinate_plot`` / ``physics_schematic``）：
   纯几何图严格禁用红蓝彩色、禁用额外箭头与 ``\\vec{}``，彻底杜绝跨类污染；
2. **多色粉笔保色白底输入**（``prepare_reference_image``）：检测到黑板含多色粉笔
   （如蓝线 $M,-M$ + 绿线 $M_1,M_2$）时自动生成保色白底图，避免强转黑白丢失语义分层；
3. **分流修补闭环**：
   - 若首轮 ``topo >= 0.8`` 且 ``layout >= 0.8``（结构已对，仅缺/错少量标注）→ **局部微调**
     （以首轮生成图为底图做外科手术式补标，不再扔掉重画）；
   - 若首轮结构出错（``topo < 0.8`` 或 ``layout < 0.8``）→ **切换互补模型**（如
     ``seedream-5.5`` ↔ ``qwen-image-2.1-turbo``）在原参考图上重绘；
4. **强多模态 Critic 裁判**（支持独立配置 ``qwen3-vl-plus``）与反抖动审稿口径。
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

IMAGE_CRITIC_PROMPT = """你是一位严谨且客观的理工科教材插图审稿人（Render-and-Compare Critic）。
你将看到两张图：
- 左图（图 1）：教师黑板手绘图的参考原图；
- 右图（图 2）：由生图模型重绘后的出版级候选图。

请结合下方结构化图语义（Diagram IR）与课堂讲授上下文，逐项核查右图是否忠实还原了左图的科学含义。

Diagram IR：
{ir_json}

课堂讲授上下文（ASR）：
{asr_context}

审稿核查口径（严格但公正，打分 0.0~1.0）：
1. topology_score：几何拓扑、连接关系、虚实线、曲线趋势、矢量方向是否与左图一致？
   【重要】教师手绘难免线条发抖/微弯，右图将手抖的直边拉直、圆/椭圆画规整属于合理的出版级规范化，**不要**把手抖画弯的直边误判为“曲面”来扣分；重点抓真正的拓扑错误（如漏线段、多画箭头、虚实线颠倒、交点错误）。
2. label_score：左图清晰可见的数学/物理符号（如 A、B、C、x、y、M、mg、L 等）是否准确还原且位置正确？
   【重要】仅以左图真实可见的符号为准，不要强行要求添加左图原本就没有的字母，也不要漏掉左图已标出的字母。
3. layout_score：各元素相对位置、象限与比例是否与左图一致？
4. aesthetic_score：是否为纯白背景、线条清晰干净、已清理黑板边缘残字/噪点、符合教科书审美？
5. has_watermark_or_artifact：是否存在水印（如“AI生成”）、乱码文字或大块黑板脏污？

只输出 JSON（禁止解释文字与 markdown 围栏）：
{{
  "topology_score": 0.0,
  "label_score": 0.0,
  "layout_score": 0.0,
  "aesthetic_score": 0.0,
  "has_watermark_or_artifact": false,
  "missing_labels": ["左图清晰可见但右图遗漏或写错的符号"],
  "extra_hallucinated_labels": ["左图没有但右图凭空多出来的符号"],
  "verdict": "accept | repair | reject",
  "issues": ["最多 3 条最关键的科学或标注问题"],
  "repair_instruction": "若需修补，给出可直接喂给生图模型的精确修正指令（英文优先，明确指出要保留什么、补上或删除什么）；若 accept 则留空"
}}
"""


@dataclass
class ImageRedrawCandidate:
    """一次参考图重绘候选及其 Critic 评估结果。"""

    round_idx: int
    prompt: str
    repair_strategy: str = "initial"  # initial | surgical_patch | model_switch | retry_orig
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
            "strategy": self.repair_strategy,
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
    """统一重绘引擎结果（可产出 image_redraw PNG、TikZ 代码/SVG 或 PPT 擦字清理图）。"""

    accepted: bool
    backend: str = "none"  # "image" | "tikz" | "ppt_clean" | "none"
    mode: str = "hybrid"
    figure_source: str = "hand_drawn"  # "hand_drawn" | "ppt"
    diagram_type: str = "unknown"
    skipped: bool = False
    skip_reason: str = ""
    ir: dict[str, Any] | None = None
    # Image-Edit / PPT-Clean 产物
    image_bgr: np.ndarray | None = None
    image_bytes: bytes = b""
    best_image_candidate: ImageRedrawCandidate | None = None
    image_candidates: list[ImageRedrawCandidate] = field(default_factory=list)
    # TikZ 产物（hybrid/tikz 路径）
    tikz_result: tikz_critic.TikzSynthesisResult | None = None
    # PPT 分流与擦字审计
    source_classification: dict[str, Any] | None = None
    ppt_clean_audit: dict[str, Any] | None = None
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
            "figure_source": self.figure_source,
            "diagram_type": self.diagram_type,
            "skipped": self.skipped,
            "skip_reason": self.skip_reason,
            "rounds_used": self.rounds_used,
            "best_score": round(best_score, 3),
            "ir": self.ir,
        }
        if self.source_classification is not None:
            out["source_classification"] = self.source_classification
        if self.ppt_clean_audit is not None:
            out["ppt_clean"] = self.ppt_clean_audit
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


def has_multicolor_chalk(raw_crop: np.ndarray) -> bool:
    """判断原始黑板裁片是否含显著多色粉笔（如蓝+绿、红+黄等语义分色）。"""
    if raw_crop is None or raw_crop.ndim != 3 or raw_crop.size == 0:
        return False
    hsv = cv2.cvtColor(raw_crop, cv2.COLOR_BGR2HSV)
    # 只看较亮且高饱和的粉笔前景像素
    fg = (hsv[:, :, 1] > 75) & (hsv[:, :, 2] > 110)
    if float(fg.mean()) < 0.006:
        return False
    hues = hsv[:, :, 0][fg]
    # 统计 12 个色相桶（每桶 15 度），至少 2 个非相邻桶各有 >=18% 前景占比
    hist, _ = np.histogram(hues, bins=12, range=(0, 180))
    major_bins = [i for i, c in enumerate(hist) if c >= max(30, int(0.18 * len(hues)))]
    if len(major_bins) < 2:
        return False
    # 确认至少存在两个色相差 >= 2 桶（>=30度）的主色
    for i in range(len(major_bins)):
        for j in range(i + 1, len(major_bins)):
            d = abs(major_bins[i] - major_bins[j])
            if min(d, 12 - d) >= 2:
                return True
    return False


def chalk_to_color_paper(raw_crop: np.ndarray) -> np.ndarray:
    """将暗底彩色粉笔图转为白底保色图（保留粉笔色相，背景变纯白）。"""
    gray = cv2.cvtColor(raw_crop, cv2.COLOR_BGR2GRAY)
    k = max(21, (min(gray.shape[:2]) // 8) | 1)
    bg = cv2.GaussianBlur(gray, (k, k), 0)
    diff = cv2.subtract(gray, bg)
    # 计算粉笔墨迹强度 alpha in [0, 1]
    hi = max(28.0, float(np.percentile(diff, 99.2)))
    alpha = np.clip((diff.astype(np.float32) - 10.0) / max(18.0, hi - 10.0), 0.0, 1.0)
    alpha = np.power(alpha, 0.75)

    # 在白底上加深原粉笔色相（避免浅黄/浅绿在白底上看不清）
    hsv = cv2.cvtColor(raw_crop, cv2.COLOR_BGR2HSV).astype(np.float32)
    sat = hsv[:, :, 1]
    # 饱和度低的白粉笔 -> 黑色；高饱和彩粉笔 -> 保留色相并压深明度到 ~55%
    dark_hsv = hsv.copy()
    dark_hsv[:, :, 1] = np.where(sat > 55, np.minimum(255.0, sat * 1.35), 0.0)
    dark_hsv[:, :, 2] = np.where(sat > 55, 145.0, 20.0)
    ink_bgr = cv2.cvtColor(dark_hsv.astype(np.uint8), cv2.COLOR_HSV2BGR).astype(np.float32)

    white = np.full_like(ink_bgr, 255.0)
    a3 = alpha[:, :, None]
    out = white * (1.0 - a3) + ink_bgr * a3
    return np.clip(out, 0, 255).astype(np.uint8)


def prepare_reference_image(paper_img: np.ndarray, raw_crop: np.ndarray) -> tuple[np.ndarray, bool]:
    """为生图模型准备最佳参考图：多色粉笔黑板图自动保色转白底，否则用清晰白底纸面图。"""
    if raw_crop is not None and has_multicolor_chalk(raw_crop):
        # 仅当底色确实是暗黑板（中位亮度 < 130）时做保色白底转换
        gray = cv2.cvtColor(raw_crop, cv2.COLOR_BGR2GRAY) if raw_crop.ndim == 3 else raw_crop
        if float(np.median(gray)) < 130.0:
            return chalk_to_color_paper(raw_crop), True
    paper_bgr = cv2.cvtColor(paper_img, cv2.COLOR_GRAY2BGR) if paper_img.ndim == 2 else paper_img
    return paper_bgr, False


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
    seen: set[str] = set()
    for item in (ir.get("labels") or []):
        if isinstance(item, dict):
            txt = str(item.get("latex") or item.get("text") or "").strip().strip("$")
        elif isinstance(item, str):
            txt = item.strip().strip("$")
        else:
            continue
        if txt and txt not in seen:
            seen.add(txt)
            out.append(txt)
    return out[:16]


def _style_rules_for_type(dtype: str, *, multicolor: bool = False) -> str:
    """按图形类别返回严格隔离的视觉风格规则，避免把物理矢量箭头污染到纯几何图。"""
    if dtype == "geometry":
        color_note = (
            "Preserve subtle color distinction ONLY where colored chalk distinguishes vectors/lines in the sketch; "
            if multicolor else
            "Use crisp thin BLACK ink ONLY on a pure solid white (#FFFFFF) background; "
        )
        return (
            "GEOMETRY STYLE RULES: Pure 2D flat academic textbook line art. " + color_note
            + "Use strictly straight rulers for straight edges, smooth arcs for circles, and preserve "
            "solid vs. dashed lines and right-angle/dot markers exactly as drawn. "
            "ARROWHEAD RULE: Preserve arrowheads ONLY where an arrow is explicitly drawn in the sketch "
            "(such as vector geometry arrows); NEVER invent arrowheads on plain line segments that have "
            "no arrow in the sketch, and NEVER convert plain scalar letters (like 'r') into vector "
            "arrows. NO 3D shading, NO chalk smudges, NO watermarks."
        )
    if dtype in ("coordinate_plot", "number_line"):
        color_rule = (
            "Preserve the distinct color coding of curves/bound lines shown in the reference sketch "
            "(e.g. blue vs. green/dark ink) cleanly on pure white background. "
            if multicolor else
            "Use crisp thin BLACK ink lines on pure solid white (#FFFFFF) background. "
        )
        return (
            "COORDINATE PLOT STYLE RULES: " + color_rule
            + "Draw strictly horizontal x-axis and strictly vertical y-axis with clean arrowheads ONLY "
            "at the positive axis ends. Render smooth clean mathematical curves, exact open vs. filled "
            "endpoint dots, and crisp vertical/horizontal dashed lines. Do NOT invent extra formulas or "
            "unseen labels. NO chalk smudges, NO blackboard borders, NO watermarks."
        )
    if dtype == "physics_schematic":
        return (
            "PHYSICS DIAGRAM STYLE RULES: Clean flat 2D vector-like academic textbook scientific "
            "illustration on a pure solid white (#FFFFFF) background. Crisp thin black ink lines for "
            "bodies, axes, and orbits; subtle academic navy-blue or dark-red accents ONLY for force, "
            "momentum, or velocity arrows that already exist in the sketch. Keep vector notation "
            "(e.g. \\vec{L}) and subscripts sharp. NO 3D photorealism, NO chalk smudges, NO watermarks."
        )
    return (
        "VISUAL STYLE RULES: Clean flat 2D vector-like academic textbook line art on a pure solid "
        "white (#FFFFFF) background, crisp uniform black ink lines, remove stray cropped blackboard "
        "text at margins, NO chalk smudges, NO shading gradients, NO watermarks, NO 'AI生成' text."
    )


def build_image_edit_prompt(
    ir: dict[str, Any],
    *,
    ocr_lines: list[str] | None = None,
    asr_context: str = "",
    caption: str = "",
    multicolor: bool = False,
    repair_instruction: str = "",
    missing_labels: list[str] | None = None,
    extra_labels: list[str] | None = None,
) -> str:
    """根据参考图本身 + 类别隔离风格 + ASR 语境 + 精确符号清单构造高保真重绘提示词。"""
    dtype = str(ir.get("diagram_type") or "scientific diagram")
    labels = _extract_label_strings(ir)

    parts = [
        "Trace and cleanly redraw the provided hand-drawn blackboard sketch into a crisp, "
        "publication-grade academic textbook diagram on a pure solid white (#FFFFFF) background.",
        "CRITICAL PIXEL-FAITHFULNESS RULES: Trust the reference sketch directly for ALL shapes, "
        "geometry, tilt angles, solid vs. dashed lines, intersections, and relative positions. "
        "Clean up shaky hand-drawn strokes into crisp straight lines and smooth curves WITHOUT "
        "changing the topology, proportions, or orientation. Remove stray half-cut blackboard text "
        "or borders at crop margins.",
        f"Diagram category: {dtype}.",
    ]
    if labels:
        parts.append(
            "EXACT mathematical/physical symbols visible in the sketch to render sharply in clean "
            "academic italic serif math typography at their exact original positions: ["
            + ", ".join(labels)
            + "]. Do NOT drop, misspell, relocate, or invent extra labels not present in the sketch."
        )
    else:
        parts.append(
            "Preserve only the symbols clearly drawn inside the diagram; do not invent extra text."
        )
    if asr_context:
        excerpt = " ".join(asr_context.strip().split())[:260]
        parts.append(
            f"Classroom speech context (ONLY to disambiguate blurry strokes/symbols, NEVER to add "
            f"unseen objects): {excerpt}."
        )
    elif ocr_lines:
        ocr_excerpt = "; ".join(ln.strip() for ln in ocr_lines[:6] if ln.strip())[:180]
        if ocr_excerpt:
            parts.append(f"Nearby blackboard text context: {ocr_excerpt}.")

    parts.append(_style_rules_for_type(dtype, multicolor=multicolor))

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


def build_surgical_patch_prompt(
    ir: dict[str, Any],
    *,
    repair_instruction: str = "",
    missing_labels: list[str] | None = None,
    extra_labels: list[str] | None = None,
) -> str:
    """构造外科手术式局部微调提示词（直接以首轮高分生成图为底图，仅修复标注/小瑕疵）。"""
    dtype = str(ir.get("diagram_type") or "scientific diagram")
    fix_bits: list[str] = []
    if repair_instruction:
        fix_bits.append(repair_instruction.strip())
    if missing_labels:
        fix_bits.append(
            "ADD or fix these exact missing/misread labels in crisp italic serif math font: "
            + ", ".join(missing_labels[:8])
        )
    if extra_labels:
        fix_bits.append(
            "ERASE these unwanted extra labels or spurious arrows cleanly to pure white: "
            + ", ".join(extra_labels[:8])
        )
    if not fix_bits:
        fix_bits.append("Fix the minor label placement and alignment while keeping all geometry unchanged.")

    return "\n".join([
        "SURGICAL IN-PLACE EDIT of this already-clean academic textbook diagram.",
        "CRITICAL RULE: Keep the existing lines, curves, axes, proportions, and overall layout "
        "COMPLETELY UNCHANGED. Do NOT redraw or alter any correct geometric elements.",
        "APPLY ONLY THESE EXACT FIXES: " + " | ".join(fix_bits),
        _style_rules_for_type(dtype, multicolor=False),
    ])


def critic_review_redraw(
    vlm_client: Any,
    ref_img: np.ndarray,
    redraw_bgr: np.ndarray,
    ir: dict[str, Any],
    *,
    asr_context: str = "",
    max_tokens: int = 2048,
) -> dict[str, Any]:
    """用 VLM Critic 对比参考图与重绘候选图，返回结构化审稿评分。"""
    ref_bgr = cv2.cvtColor(ref_img, cv2.COLOR_GRAY2BGR) if ref_img.ndim == 2 else ref_img
    prompt = IMAGE_CRITIC_PROMPT.format(
        ir_json=json.dumps(ir, ensure_ascii=False, indent=2),
        asr_context=asr_context or "（无）",
    )
    raw = tikz_critic._chat_vlm(
        vlm_client, prompt, [ref_bgr, redraw_bgr],
        max_tokens=max_tokens, temperature=0.0,
    )
    return tikz_critic.parse_json_obj(raw) or {}


def _score_candidate(
    cand: ImageRedrawCandidate,
    paper_img: np.ndarray,
    ref_img: np.ndarray,
    critic_client: Any,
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
            critic_client,
            ref_img,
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
    # 强 Critic（如 qwen3-vl-plus）常在 0.90+ 高分图上仍给 repair 提极细微排版建议；
    # 若拓扑、标注、布局三大科学维度全部 >= 0.85 且总分 >= 0.86，视为达标放行
    if (
        cand.total_score >= max(min_score + 0.12, 0.86)
        and cand.topology_score >= 0.85
        and cand.label_score >= 0.85
        and cand.layout_score >= 0.85
    ):
        return True
    return False


def redraw_with_image_api(
    vlm_client: Any,
    img_client: ImageAPIClient,
    paper_img: np.ndarray,
    raw_crop: np.ndarray,
    *,
    ir: dict[str, Any] | None = None,
    fallback_img_client: ImageAPIClient | None = None,
    critic_vlm_client: Any | None = None,
    ocr_lines: list[str] | None = None,
    asr_context: str = "",
    caption: str = "",
    max_rounds: int = 2,
    min_score: float = 0.74,
    max_tokens: int = 2048,
) -> DiagramRedrawResult:
    """运行 v2 闭环：保色参考图 → 分类隔离提示词 → Critic 审稿 → 局部微调 / 切换互补模型。"""
    judge_client = critic_vlm_client or vlm_client
    ref_img, multicolor = prepare_reference_image(paper_img, raw_crop)

    if ir is None:
        ir = extract_diagram_ir(
            judge_client,
            ref_img,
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
    rounds_used = 0
    used_fallback = False

    for r_idx in range(max(0, int(max_rounds)) + 1):
        prev = candidates[-1] if candidates else None
        active_client = img_client
        input_img = ref_img
        strategy = "initial"

        if r_idx == 0:
            prompt = build_image_edit_prompt(
                ir,
                ocr_lines=ocr_lines,
                asr_context=asr_context,
                caption=caption,
                multicolor=multicolor,
            )
        elif (
            prev is not None
            and prev.image_bgr is not None
            and prev.topology_score >= 0.80
            and prev.layout_score >= 0.80
            and not prev.has_watermark_or_artifact
            and prev.repair_strategy != "surgical_patch"
        ):
            # 分支 A：结构/布局已对（>=0.80），仅修补漏标/错标 → 在上一轮好图上外科手术式微调
            strategy = "surgical_patch"
            input_img = prev.image_bgr
            active_client = (
                fallback_img_client
                if (fallback_img_client is not None and prev.model != img_client.model)
                else img_client
            )
            prompt = build_surgical_patch_prompt(
                ir,
                repair_instruction=prev.repair_instruction or "；".join(prev.issues[:2]),
                missing_labels=prev.missing_labels,
                extra_labels=prev.extra_hallucinated_labels,
            )
        elif fallback_img_client is not None and not used_fallback:
            # 分支 B：结构画歪 → 切换到互补生图模型，在原始参考图上重绘
            strategy = "model_switch"
            used_fallback = True
            active_client = fallback_img_client
            input_img = ref_img
            prompt = build_image_edit_prompt(
                ir,
                ocr_lines=ocr_lines,
                asr_context=asr_context,
                caption=caption,
                multicolor=multicolor,
                repair_instruction=(prev.repair_instruction or "；".join(prev.issues[:2])) if prev else "",
                missing_labels=prev.missing_labels if prev else [],
                extra_labels=prev.extra_hallucinated_labels if prev else [],
            )
        else:
            # 分支 C：同模型带修正指令回到原始参考图重试
            strategy = "retry_orig"
            input_img = ref_img
            prompt = build_image_edit_prompt(
                ir,
                ocr_lines=ocr_lines,
                asr_context=asr_context,
                caption=caption,
                multicolor=multicolor,
                repair_instruction=(prev.repair_instruction or "；".join(prev.issues[:2])) if prev else "",
                missing_labels=prev.missing_labels if prev else [],
                extra_labels=prev.extra_hallucinated_labels if prev else [],
            )

        cand = ImageRedrawCandidate(round_idx=r_idx, prompt=prompt, repair_strategy=strategy)
        try:
            gen = active_client.edit_image(
                prompt,
                input_img,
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
            if fallback_img_client is not None and not used_fallback:
                continue
            break

        _score_candidate(
            cand,
            paper_img,
            ref_img,
            judge_client,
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
    fallback_img_client: ImageAPIClient | None = None,
    critic_vlm_client: Any | None = None,
    tectonic: str | None = None,
    ocr_lines: list[str] | None = None,
    asr_context: str = "",
    caption: str = "",
    board_mode: str = "",
    auto_classify_source: bool = True,
    tikz_k: int = 2,
    tikz_rounds: int = 2,
    image_rounds: int = 2,
    min_image_score: float = 0.74,
    max_tokens: int = 4096,
) -> DiagramRedrawResult:
    """统一路由入口：先视觉判别 PPT 截图 vs 手绘图，PPT 仅擦除边缘多余文字，手绘图走重建闭环。"""
    norm_mode = (mode or "hybrid").strip().lower()
    judge_client = critic_vlm_client or vlm_client
    src_cls_dict: dict[str, Any] | None = None

    if auto_classify_source:
        import ppt_cleaner

        cls_res = ppt_cleaner.classify_figure_source(
            judge_client, raw_crop, board_mode=board_mode, max_tokens=min(max_tokens, 1024),
        )
        src_cls_dict = cls_res.to_dict()
        if cls_res.figure_source == "ppt":
            if not cls_res.has_stray_text:
                clean_res = ppt_cleaner.PPTCleanResult(
                    image_bgr=raw_crop.copy(),
                    modified=False,
                    method="none",
                    regions=[],
                    critic_ok=True,
                    notes="分类器确认无多余外部文字，直接保留原 PPT 截图",
                )
            else:
                clean_res = ppt_cleaner.clean_ppt_stray_text(
                    judge_client, raw_crop, img_client=img_client, max_tokens=min(max_tokens, 1024),
                )
            return DiagramRedrawResult(
                accepted=True,
                backend="ppt_clean",
                mode=norm_mode,
                figure_source="ppt",
                diagram_type="ppt_figure",
                image_bgr=clean_res.image_bgr,
                image_bytes=_encode_png(clean_res.image_bgr),
                source_classification=src_cls_dict,
                ppt_clean_audit=clean_res.to_audit(),
            )

    if norm_mode == "tikz":
        if not tectonic:
            return DiagramRedrawResult(
                accepted=False, backend="none", mode="tikz",
                skipped=True, skip_reason="找不到 tectonic",
            )
        syn = tikz_critic.synthesize_tikz(
            judge_client,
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

    ref_img, _ = prepare_reference_image(paper_img, raw_crop)
    ir = extract_diagram_ir(
        judge_client,
        ref_img,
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
            fallback_img_client=fallback_img_client,
            critic_vlm_client=critic_vlm_client,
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
            judge_client,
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
            fallback_img_client=fallback_img_client,
            critic_vlm_client=critic_vlm_client,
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
            judge_client,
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
