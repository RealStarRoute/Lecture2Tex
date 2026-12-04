"""PPT 截图 vs 手绘图视觉判别 + PPT 边缘多余文字擦除（方案 C）。

分流规则：
- ``ppt``：主体为电子排版 / 印刷体 / 矢量图 / 照片的 PPT 课件图（即使老师用激光笔/手写笔在上面
  圈画了几笔注释，或是在教室投影幕布上拍到的电子图，均归为 ``ppt``）→ **绝不做手绘重建**，
  仅抹除裁框边缘被截进来的不必要文字（PPT 正文、标题、页码、水印），严格保留图内部坐标/图例/标注。
- ``hand_drawn``：主体为人类手绘的图形（黑板粉笔、白板水笔、平板白底手绘、纸面手绘）→ 走
  v2 出版级重建 + Critic 闭环。

PPT 擦字方案 C（混合策略）：
1. VLM 定位图外/边缘被截进来的多余文字框（归一化 0~1000 坐标）；
2. 对纯色/均匀背景区域（周边 6px 环带标准差 < 18）走确定性局部背景填充 + OpenCV TELEA 修补
   （0 幻觉、0 生图成本、图主体 100% 像素不动）；
3. 对复杂/渐变/纹理背景区域（周边标准差 >= 18）且配置了 ``img_client`` 时，调用生图 API 做
   「仅擦除指定多余文字、其余像素 100% 保持不变」编辑，并经 VLM Critic 校验防篡改，校验不通过
   则安全回退到确定性修补或原图。
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Any

import cv2
import numpy as np

import tikz_critic

CLASSIFY_SOURCE_PROMPT = """请判断这张课堂截图中，**核心图形主体**是「PPT 电子图/印刷图」还是「人类手绘图」。

严格判定规则：
1. 选 "ppt"：
   - 图形主体是电脑绘制的电子矢量图、PPT 课件插图、教材印刷图、软件渲染图、实验照片或带印刷体标注的示意图；
   - **即使**老师在电子图上随手用红笔/激光笔/粉笔圈画了少量箭头或注释，主体仍是电子图 → 选 "ppt"；
   - **即使**画面是从教室投影幕布上拍下来的（偏暗或略模糊），只要画的是电子课件图 → 选 "ppt"。
2. 选 "hand_drawn"：
   - 图形主体完全由人手绘制（黑板粉笔手绘、白板/平板白底手绘、纸面铅笔/水笔手绘）；
   - **注意**：白底平板或白纸上的纯手绘图虽然是白底，但线条与文字均为手写笔画 → 选 "hand_drawn"。

同时请判断：如果这是 "ppt"，裁框边缘或图外是否混入了不必要的残缺正文、PPT 标题、页码或水印（如边角半个汉字、无关标题、水印文字）。

只输出 JSON（禁止解释与 markdown 围栏）：
{
  "figure_source": "ppt | hand_drawn",
  "confidence": 0.95,
  "has_stray_text": false,
  "reason": "一句话说明判断依据（<=30字）"
}
"""

DETECT_STRAY_TEXT_PROMPT = """这是一张从课堂 PPT 课件中裁出来的配图。裁框时偶尔会把图外/边角的无关 PPT 正文、标题、页码或水印一起截进来。

请你找出所有**应该被抹除的不必要外部文字区域**，并用归一化坐标 [x0, y0, x1, y1]（范围 0~1000，左上角为 0,0，右下角为 1000,1000）标出它们的紧凑包围盒。

严格区分规则：
- **必须标出（要抹除）**：
  1. 贴近图像四条边缘的残缺/完整 PPT 正文、项目符号句子、课件大标题、章节号（如左上角“动和力”、左下角“运动”、底部半行字）；
  2. 页码、日期、学校/平台水印（如“读书郎”、右上角页号）。
- **严禁标出（必须保留）**：
  1. 图表内部的任何坐标轴刻度、轴名称（x, y, t, F 等）、图例、公式标注、曲线/部件名称、数据标签；
  2. 示意图不可分割的内部说明文字。

如果图像非常干净、没有任何需要抹除的外部多余文字，返回空列表 `[]`。

只输出 JSON（禁止解释与 markdown 围栏）：
{
  "stray_regions": [
    {
      "bbox_1000": [x0, y0, x1, y1],
      "text": "该区域文字内容",
      "reason": "边角PPT标题/残缺正文/页码/水印"
    }
  ]
}
"""

VERIFY_PPT_CLEAN_PROMPT = """请对比两张 PPT 截图：
- 图 1：原始 PPT 截图；
- 图 2：尝试抹除多余外部文字（{removed_texts}）后的清理结果。

请严格核查：
1. 多余外部文字是否已干净抹除且没有明显脏污/伪影？
2. 核心图形本身的所有线条、颜色、形状和**图内部标注**是否 100% 保持原样未被篡改、重画或丢失？

只输出 JSON（禁止解释与 markdown 围栏）：
{{
  "stray_removed": true,
  "diagram_preserved": true,
  "issues": ["若有篡改或残留问题简述，否则空列表"]
}}
"""


@dataclass
class FigureSourceClassification:
    """单张裁片的来源判别结果（ppt vs hand_drawn）。"""

    figure_source: str  # "ppt" | "hand_drawn"
    confidence: float = 0.0
    has_stray_text: bool = False
    reason: str = ""
    fallback_used: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "figure_source": self.figure_source,
            "confidence": round(self.confidence, 3),
            "has_stray_text": self.has_stray_text,
            "reason": self.reason,
            "fallback_used": self.fallback_used,
        }


@dataclass
class StrayTextRegion:
    """检出的一处 PPT 多余文字区域。"""

    bbox_px: list[int]  # [x0, y0, x1, y1]
    text: str = ""
    reason: str = ""
    border_std: float = 0.0
    complex_bg: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "bbox_px": self.bbox_px,
            "text": self.text,
            "reason": self.reason,
            "border_std": round(self.border_std, 2),
            "complex_bg": self.complex_bg,
        }


@dataclass
class PPTCleanResult:
    """PPT 截图多余文字清理结果。"""

    image_bgr: np.ndarray
    modified: bool
    method: str  # "none" | "deterministic_inpaint" | "image_api" | "fallback_orig"
    regions: list[StrayTextRegion] = field(default_factory=list)
    critic_ok: bool = True
    notes: str = ""

    def to_audit(self) -> dict[str, Any]:
        return {
            "modified": self.modified,
            "method": self.method,
            "n_regions": len(self.regions),
            "regions": [r.to_dict() for r in self.regions],
            "critic_ok": self.critic_ok,
            "notes": self.notes,
        }


def classify_figure_source(
    vlm_client: Any,
    raw_crop: np.ndarray,
    *,
    board_mode: str = "",
    max_tokens: int = 1024,
) -> FigureSourceClassification:
    """视觉判别单张图是 ``ppt`` 截图还是 ``hand_drawn`` 手绘图（不再盲信 board_mode）。"""
    fallback_src = "ppt" if str(board_mode or "").strip().lower() == "ppt" else "hand_drawn"
    if vlm_client is None or raw_crop is None or raw_crop.size == 0:
        return FigureSourceClassification(
            figure_source=fallback_src, confidence=0.5,
            reason="无视觉客户端，按 board_mode 兜底", fallback_used=True,
        )

    img_bgr = cv2.cvtColor(raw_crop, cv2.COLOR_GRAY2BGR) if raw_crop.ndim == 2 else raw_crop
    try:
        raw = tikz_critic._chat_vlm(
            vlm_client, CLASSIFY_SOURCE_PROMPT, [img_bgr],
            max_tokens=max_tokens, temperature=0.0,
        )
        parsed = tikz_critic.parse_json_obj(raw)
    except Exception as exc:  # noqa: BLE001
        return FigureSourceClassification(
            figure_source=fallback_src, confidence=0.5,
            reason=f"判别调用失败，按 board_mode 兜底：{exc}"[:100], fallback_used=True,
        )

    if not isinstance(parsed, dict):
        return FigureSourceClassification(
            figure_source=fallback_src, confidence=0.5,
            reason="判别返回非 JSON，按 board_mode 兜底", fallback_used=True,
        )

    src = str(parsed.get("figure_source") or "").strip().lower()
    if src not in ("ppt", "hand_drawn"):
        src = fallback_src
    try:
        conf = max(0.0, min(1.0, float(parsed.get("confidence", 0.8))))
    except (TypeError, ValueError):
        conf = 0.8
    return FigureSourceClassification(
        figure_source=src,
        confidence=conf,
        has_stray_text=bool(parsed.get("has_stray_text", False)),
        reason=str(parsed.get("reason") or "")[:100],
        fallback_used=False,
    )


def _border_stats(img_bgr: np.ndarray, box: list[int], ring: int = 6) -> tuple[np.ndarray, float]:
    """采样框外一圈 ring 像素，返回 (背景中位 BGR, 灰度标准差)。"""
    H, W = img_bgr.shape[:2]
    x0, y0, x1, y1 = box
    ox0, oy0 = max(0, x0 - ring), max(0, y0 - ring)
    ox1, oy1 = min(W, x1 + ring), min(H, y1 + ring)
    patch = img_bgr[oy0:oy1, ox0:ox1]
    mask = np.ones(patch.shape[:2], dtype=bool)
    mask[max(0, y0 - oy0):max(0, y1 - oy0), max(0, x0 - ox0):max(0, x1 - ox0)] = False
    ring_px = patch[mask]
    if ring_px.size == 0:
        return np.array([255.0, 255.0, 255.0], dtype=np.float32), 0.0
    med_bgr = np.median(ring_px, axis=0).astype(np.float32)
    gray_px = 0.114 * ring_px[:, 0] + 0.587 * ring_px[:, 1] + 0.299 * ring_px[:, 2]
    return med_bgr, float(np.std(gray_px))


def detect_stray_ppt_text(
    vlm_client: Any,
    raw_crop: np.ndarray,
    *,
    complex_std_thresh: float = 18.0,
    max_tokens: int = 1024,
) -> list[StrayTextRegion]:
    """用 VLM 定位 PPT 截图里需要抹除的外部/边缘多余文字框（带安全防误删过滤）。"""
    if vlm_client is None or raw_crop is None or raw_crop.size == 0:
        return []
    img_bgr = cv2.cvtColor(raw_crop, cv2.COLOR_GRAY2BGR) if raw_crop.ndim == 2 else raw_crop
    H, W = img_bgr.shape[:2]

    try:
        raw = tikz_critic._chat_vlm(
            vlm_client, DETECT_STRAY_TEXT_PROMPT, [img_bgr],
            max_tokens=max_tokens, temperature=0.0,
        )
        parsed = tikz_critic.parse_json_obj(raw)
    except Exception:  # noqa: BLE001
        return []

    if not isinstance(parsed, dict):
        return []
    raw_list = parsed.get("stray_regions")
    if not isinstance(raw_list, list):
        return []

    regions: list[StrayTextRegion] = []
    img_area = float(H * W)
    for item in raw_list[:10]:
        if not isinstance(item, dict):
            continue
        bb = item.get("bbox_1000")
        if not isinstance(bb, (list, tuple)) or len(bb) != 4:
            continue
        try:
            nx0, ny0, nx1, ny1 = [float(v) for v in bb]
        except (TypeError, ValueError):
            continue
        x0 = max(0, min(W - 1, int(round(nx0 / 1000.0 * W))))
        y0 = max(0, min(H - 1, int(round(ny0 / 1000.0 * H))))
        x1 = max(0, min(W, int(round(nx1 / 1000.0 * W))))
        y1 = max(0, min(H, int(round(ny1 / 1000.0 * H))))
        if x1 - x0 < 6 or y1 - y0 < 6:
            continue
        area_ratio = ((x1 - x0) * (y1 - y0)) / max(1.0, img_area)
        # 安全护栏：单个多余文字框面积超过整图 35% 视为误检，绝不抹除主体
        if area_ratio > 0.35:
            continue
        reason_str = str(item.get("reason") or "").strip()[:80]
        # 防自相矛盾护栏：若 VLM 在 reason 里明确说明属于图表内部/坐标轴/应保留文字，则绝不抹除
        if any(k in reason_str for k in ("坐标轴", "图表内部", "内部说明", "不可分割", "应保留", "必须保留", "axis label", "internal label")):
            continue
        _, std = _border_stats(img_bgr, [x0, y0, x1, y1])
        regions.append(
            StrayTextRegion(
                bbox_px=[x0, y0, x1, y1],
                text=str(item.get("text") or "").strip()[:60],
                reason=reason_str[:60],
                border_std=std,
                complex_bg=(std >= complex_std_thresh),
            )
        )
    return regions


def erase_regions_deterministic(
    img_bgr: np.ndarray,
    regions: list[StrayTextRegion],
    *,
    pad: int = 4,
) -> np.ndarray:
    """确定性局部擦除：纯色/均匀背景用局部背景中位色填充 + 边缘 TELEA 平滑，原图主体 100% 不动。"""
    out = img_bgr.copy()
    H, W = out.shape[:2]
    inpaint_mask = np.zeros((H, W), dtype=np.uint8)

    for reg in regions:
        x0, y0, x1, y1 = reg.bbox_px
        px0, py0 = max(0, x0 - pad), max(0, y0 - pad)
        px1, py1 = min(W, x1 + pad), min(H, y1 + pad)
        med_bgr, std = _border_stats(out, [px0, py0, px1, py1], ring=8)
        if std < 18.0:
            # 均匀底色：直接用周边中位色填充，再沿 2px 边界轻度 inpaint 消除接缝
            out[py0:py1, px0:px1] = np.clip(med_bgr, 0, 255).astype(np.uint8)
            cv2.rectangle(inpaint_mask, (px0, py0), (max(px0, px1 - 1), max(py0, py1 - 1)), 255, 2)
        else:
            # 略复杂底色兜底：整块交给 TELEA inpaint
            inpaint_mask[py0:py1, px0:px1] = 255

    if np.any(inpaint_mask > 0):
        out = cv2.inpaint(out, inpaint_mask, inpaintRadius=3, flags=cv2.INPAINT_TELEA)
    return out


def _verify_ppt_cleanup(
    vlm_client: Any,
    orig_bgr: np.ndarray,
    cleaned_bgr: np.ndarray,
    regions: list[StrayTextRegion],
    *,
    max_tokens: int = 1024,
) -> tuple[bool, str]:
    """用 VLM Critic 核验生图 API 擦字结果：确保只擦了多余文字、未改动原图主体。"""
    removed = "、".join(r.text or r.reason for r in regions if (r.text or r.reason)) or "边缘多余文字"
    prompt = VERIFY_PPT_CLEAN_PROMPT.format(removed_texts=removed)
    try:
        raw = tikz_critic._chat_vlm(
            vlm_client, prompt, [orig_bgr, cleaned_bgr],
            max_tokens=max_tokens, temperature=0.0,
        )
        parsed = tikz_critic.parse_json_obj(raw)
    except Exception as exc:  # noqa: BLE001
        return False, f"PPT 擦字复核调用失败：{exc}"
    if not isinstance(parsed, dict):
        return False, "PPT 擦字复核返回非 JSON"
    ok = bool(parsed.get("stray_removed")) and bool(parsed.get("diagram_preserved"))
    issues = parsed.get("issues") or []
    note = "；".join(str(x) for x in issues[:2]) if issues else ""
    return ok, note


def clean_ppt_stray_text(
    vlm_client: Any,
    raw_crop: np.ndarray,
    *,
    img_client: Any | None = None,
    complex_std_thresh: float = 18.0,
    max_tokens: int = 1024,
) -> PPTCleanResult:
    """方案 C 混合擦除 PPT 截图中的不必要外部文字。

    - 无多余文字 → 原样返回（0 成本、0 改动）；
    - 多余文字均位于均匀/纯色背景 → 确定性局部背景填充 + TELEA 修补（0 幻觉、0 成本）；
    - 存在复杂/渐变背景多余文字且提供了 ``img_client`` → 走生图 API 局部擦除 + Critic 复核，
      复核不通过则自动回退到确定性修补结果。
    """
    img_bgr = cv2.cvtColor(raw_crop, cv2.COLOR_GRAY2BGR) if raw_crop.ndim == 2 else raw_crop.copy()
    regions = detect_stray_ppt_text(
        vlm_client, img_bgr,
        complex_std_thresh=complex_std_thresh, max_tokens=max_tokens,
    )
    if not regions:
        return PPTCleanResult(
            image_bgr=img_bgr,
            modified=False,
            method="none",
            regions=[],
            critic_ok=True,
            notes="未检测到边缘多余文字，保留原始 PPT 截图",
        )

    det_cleaned = erase_regions_deterministic(img_bgr, regions)
    has_complex = any(r.complex_bg for r in regions)

    if not has_complex or img_client is None:
        return PPTCleanResult(
            image_bgr=det_cleaned,
            modified=True,
            method="deterministic_inpaint",
            regions=regions,
            critic_ok=True,
            notes=f"均匀背景确定性擦除 {len(regions)} 处边缘多余文字",
        )

    # 复杂背景分支：调用生图 API 仅擦除指定外部文字 + Critic 防篡改校验
    targets = [
        f"'{r.text}' ({r.reason or 'margin text'})" if r.text else (r.reason or "stray margin text")
        for r in regions
    ]
    prompt = (
        "STRICT TEXT ERASURE ONLY (DO NOT REDRAW THE DIAGRAM). "
        "Remove ONLY these unwanted stray texts/watermarks near the crop margins: "
        + "; ".join(targets)
        + ". Fill the erased areas seamlessly with the surrounding slide background. "
        "CRITICAL: Keep EVERY SINGLE LINE, COLOR, SHAPE, PHOTO, AND INTERNAL DIAGRAM LABEL "
        "100% PIXEL-IDENTICAL to the input image. Do NOT re-style, simplify, or alter the diagram."
    )
    try:
        gen = img_client.edit_image(
            prompt, img_bgr, pad_square=False,
            stage="4/7 PPT 截图擦除多余文字 · Image API",
        )
        # 还原到与原图一致的尺寸便于对比与排版
        cand_bgr = gen.image_bgr
        if cand_bgr.shape[:2] != img_bgr.shape[:2]:
            cand_bgr = cv2.resize(
                cand_bgr, (img_bgr.shape[1], img_bgr.shape[0]),
                interpolation=cv2.INTER_AREA,
            )
        ok, note = _verify_ppt_cleanup(vlm_client, img_bgr, cand_bgr, regions, max_tokens=max_tokens)
        if ok:
            return PPTCleanResult(
                image_bgr=cand_bgr,
                modified=True,
                method="image_api",
                regions=regions,
                critic_ok=True,
                notes=f"复杂背景生图擦除 {len(regions)} 处多余文字并通过防篡改复核",
            )
        return PPTCleanResult(
            image_bgr=det_cleaned,
            modified=True,
            method="deterministic_inpaint",
            regions=regions,
            critic_ok=False,
            notes=f"生图擦除未通过复核（{note or '可能改动主体'}），已回退确定性局部修补",
        )
    except Exception as exc:  # noqa: BLE001
        return PPTCleanResult(
            image_bgr=det_cleaned,
            modified=True,
            method="deterministic_inpaint",
            regions=regions,
            critic_ok=False,
            notes=f"生图擦除异常（{str(exc)[:80]}），已回退确定性局部修补",
        )
