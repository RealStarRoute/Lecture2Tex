r"""⑤ 互证内的「按时间戳嵌图」：把 04 提图的结果并进 fuse.json。

为什么并入 ⑤
=============
图片本身没有可靠时钟：`pictures.json` 里的 `t_picked`/`t_first` 只说明
「这一帧出现在视频里」，不说明老师正在讲它。原先 ⑥ 独立成一步时，只能拿
图片时间去猜节，图片时间一偏就插错节。

现在图片作为 ⑤ 的第三路输入（ASR + OCR + 图），跟 OCR 行用同一套时间证据：

    图 → 所在的板（source_image）→ 板窗口内的 ASR 证据单元 → 用该单元的时间
    → 找到已归入同一 ASR 单元的那一节 → 插一个 kind="figure" 块

**时间以 ASR 为主**：只要板窗口里有语音，就用语音单元的时间，图片自带的
时间只作记录/兜底，绝不优先。没有语音时才退到板的 `t_done`；板对得上但没有
时间窗时才用图片时间（并记 warning）；**`source_image` 对不上任何板时直接进
附录**——图片时间不可信，不拿它猜节。

幂等：每次先删掉已有的 `kind == "figure"` 块再重插，重复跑不会叠加。
"""
from __future__ import annotations

import json
import re
from difflib import SequenceMatcher
import sys
from pathlib import Path
from typing import Any

_COMMON = str(Path(__file__).resolve().parents[1] / "common")
if _COMMON not in sys.path:
    sys.path.insert(0, _COMMON)
import cv_image_io

import cv2
import numpy as np

FIGURE_KIND = "figure"
APPENDIX_TITLE = "板书图（未定位到片段）"
ANCHOR_SIMILARITY = 0.5   # ④b 抄出的锚点与板书行的相似度下限


def _norm_image(value: Any) -> str:
    """`boards/b2.png` 与 `b2.png` 视为同一块板。"""
    s = str(value or "").replace("\\", "/").strip()
    return s.rsplit("/", 1)[-1].lower()


def _numbers(*vals: Any) -> list[float]:
    return [float(v) for v in vals if isinstance(v, (int, float)) and not isinstance(v, bool)]


def _pick_picture_time(pic: dict) -> float | None:
    for k in ("t_picked", "t_first"):
        v = pic.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
    return None


def _board_of(pic: dict, boards: list[Any]) -> Any | None:
    key = _norm_image(pic.get("source_image"))
    if not key:
        return None
    for b in boards:
        if _norm_image(getattr(b, "image", "")) == key:
            return b
    return None


def _overlap(a0: float, a1: float, b0: float, b1: float) -> float:
    return max(0.0, min(a1, b1) - max(a0, b0))


def _units_in_board(units: list[Any], t0: float | None, t1: float | None) -> list[Any]:
    if t0 is None or t1 is None:
        return []
    scored = []
    for u in units:
        ov = _overlap(float(u.start), float(u.end), t0, t1)
        if ov > 0:
            scored.append((ov, float(u.start), u))
    scored.sort(key=lambda x: (x[0], x[1]), reverse=True)
    return [x[2] for x in scored]


def _nearest_unit(units: list[Any], t: float | None, limit: float = 30.0) -> Any | None:
    if t is None:
        return None
    best = None
    best_d = None
    for u in units:
        d = 0.0 if u.start <= t <= u.end else min(abs(float(u.start) - t),
                                                 abs(float(u.end) - t))
        if best_d is None or d < best_d:
            best, best_d = u, d
    if best is not None and best_d is not None and best_d <= limit:
        return best
    return None


def _caption(pic: dict) -> str:
    prefix = "PPT：" if pic.get("board_mode") == "ppt" else "板书："
    # 兼容旧版④b：仅在同图原始回答精确复现旧截断值时续回尾部，保留另行编辑过的说明。
    audit = pic.get("refine")
    answer = audit.get("answer") if isinstance(audit, dict) else None
    for field, raw_key, cutoff in (("caption", "caption", 80), ("anchor_text", "anchor", 120)):
        text = str(pic.get(field) or "").strip()
        if text:
            raw = str(answer.get(raw_key) or "").strip() if isinstance(answer, dict) else ""
            if len(raw) > cutoff and raw[:cutoff].strip() == text:
                text = raw
            return prefix + " ".join(text.splitlines())
    kind = str(pic.get("type") or "diagram")
    label = {"diagram": "示意图", "plot": "函数图像", "chart": "图表",
             "table": "表格", "photo": "照片"}.get(kind, "示意图")
    return prefix + label


def _load_text_match():
    """延迟加载共享文本匹配模块 steps/common/text_match.py。"""
    import sys as _sys
    common_dir = str(Path(__file__).resolve().parent.parent / "common")
    if common_dir not in _sys.path:
        _sys.path.insert(0, common_dir)
    import text_match  # noqa: PLC0415
    return text_match


def _figure_block(
    pic: dict,
    bundle: Any,
    warnings: list[dict],
    *,
    scan_cache: Any = None,
    asr_index: Any = None,
) -> dict:
    """一张图 → 一个 fuse 块。

    独立保留 t_draw（视觉落笔/翻页时刻）与 t_explain（高置信 ASR 讲解时刻），
    最终展示时间 t 优先级：高置信 t_explain > 可靠视觉 t_draw > 局部非闲聊 ASR > 板/图兜底。
    绝不让低置信文本匹配覆盖可靠的视觉定位。
    """
    board = _board_of(pic, list(getattr(bundle, "boards", []) or []))
    units = list(getattr(bundle, "asr_units", []) or [])
    t0 = getattr(board, "t_start", None) if board is not None else None
    t1 = getattr(board, "t_done", None) if board is not None else None
    board_spans = list(getattr(board, "time_spans", None) or []) if board is not None else []
    pic_t = _pick_picture_time(pic)

    # 1. 视觉时钟：t_draw（来自 scan.npz 局部目标墨迹增长 / PPT 切换）
    t_draw: float | None = None
    t_range: list[float] | None = None
    visual_source = "none"
    visual_conf = 0.0
    if scan_cache is not None and board is not None:
        clk = scan_cache.locate(
            board_image=str(getattr(board, "image", "") or pic.get("source_image") or ""),
            board_rect=getattr(board, "rect", None),
            bbox_native=pic.get("bbox_native"),
            time_spans=board_spans,
            t_start=t0,
            t_done=t1,
            t_picked=getattr(board, "t_picked", None) or pic_t,
            board_mode=pic.get("board_mode") or getattr(board, "mode", None),
        )
        t_draw = clk.t_draw
        t_range = [clk.t_range[0], clk.t_range[1]] if clk.t_range else None
        visual_source = clk.source
        visual_conf = float(clk.confidence)

    # 2. 讲解时刻：t_explain（用共享 text_match 在局部窗口匹配 anchor_text / caption，严控高置信门槛）
    t_explain: float | None = None
    explain_conf = 0.0
    explain_span: list[float] | None = None
    query_parts = [str(pic.get("anchor_text") or "").strip(), str(pic.get("caption") or "").strip()]
    query_text = " ".join(q for q in query_parts if len(q) >= 4)
    if query_text and asr_index is not None and asr_index.n > 0:
        if t_draw is not None:
            q_lo, q_hi = max(0.0, t_draw - 20.0), t_draw + 90.0
        elif t0 is not None and t1 is not None:
            q_lo, q_hi = float(t0), float(t1)
        else:
            q_lo, q_hi = None, None
        mc = asr_index.best_match(query_text, t_lo=q_lo, t_hi=q_hi, sep_s=20.0)
        if mc is not None and mc.score >= 0.35 and mc.coverage >= 0.25 and mc.margin >= 0.08:
            t_explain = round(mc.t_start, 2)
            explain_conf = round(min(0.96, 0.62 + 0.34 * mc.score), 3)
            explain_span = [round(mc.t_start, 2), round(mc.t_end, 2)]

    # 3. 兜底 ASR 候选（兼容无 scan.npz 的历史用例）
    cand = []
    if board_spans:
        seen_u: set[str] = set()
        for a, b in board_spans:
            for u in _units_in_board(units, a, b):
                if u.id not in seen_u:
                    seen_u.add(u.id)
                    cand.append(u)
        cand.sort(key=lambda u: float(u.start))
    if not cand:
        cand = _units_in_board(units, t0, t1)
    # 兜底优先用 pic_t 附近的非闲聊 ASR，避免全板所有图挤在 cand[0]
    unit = None
    if pic_t is not None and cand:
        unit = _nearest_unit(cand, pic_t, limit=60.0)
    if unit is None:
        unit = cand[0] if cand else _nearest_unit(units, t1)

    t = None
    span = None
    quality = "unknown"
    t_source = "none"
    t_confidence = 0.0
    evidence = None

    if t_explain is not None:
        t = t_explain
        span = explain_span
        quality = "unit"
        t_source = "anchor_match"
        t_confidence = explain_conf
    elif t_draw is not None and visual_conf >= 0.45:
        t = t_draw
        span = t_range
        quality = "visual"
        t_source = visual_source
        t_confidence = visual_conf
    elif unit is not None:
        t = float(unit.start)
        span = [float(unit.start), float(unit.end)]
        quality = "unit"
        t_source = "asr"
        t_confidence = 0.45
        evidence = unit.id
        if pic_t is not None and abs(pic_t - t) > 60.0:
            warnings.append({
                "level": "info", "code": "figure_time_from_asr",
                "detail": ("图 %s 自带时间 %.1fs 与 ASR 证据 %s（%.1fs）相差 %.0fs，"
                           "按 ASR 定位" % (pic.get("image"), pic_t, unit.id, t,
                                           abs(pic_t - t))),
            })
    elif t_draw is not None:
        t = t_draw
        span = t_range
        quality = "visual"
        t_source = visual_source
        t_confidence = visual_conf
    elif t1 is not None:
        t = float(t1)
        quality = "board_only"
        t_source = "board"
        t_confidence = 0.30
    elif board is not None and pic_t is not None:
        # 板对得上、但板本身没有时间窗：这是唯一允许用图片时间的场景。
        t = float(pic_t)
        quality = "picture_only"
        t_source = "picture"
        t_confidence = 0.25
        warnings.append({
            "level": "warn", "code": "figure_time_from_picture",
            "detail": ("图 %s 对应的板没有时间窗，只能用图片时间 %.1fs（可能不准）"
                       % (pic.get("image"), pic_t)),
        })
    elif board is None:
        # source_image 对不上任何板：既没有 ASR 证据，也没有板的上下文。
        # 图片时间不可信，宁可进附录，也不要按它猜一个节。
        warnings.append({
            "level": "warn", "code": "figure_without_board",
            "detail": ("图 %s 的 source_image=%r 对不上任何板；"
                       "不按图片时间 %s 猜节，放入附录"
                       % (pic.get("image"), pic.get("source_image"),
                          ("%.1fs" % pic_t) if pic_t is not None else "（无）")),
        })

    fid = "fig_%04d" % int(pic.get("id") or 0)
    block = {
        "kind": FIGURE_KIND,
        "text": _caption(pic),
        "src": "figure:" + fid,
        "sources": ["figure:" + fid],
        "t": t,
        "t_draw": t_draw,
        "t_explain": t_explain,
        "t_range": t_range,
        "t_span": span,
        "t_confidence": t_confidence,
        "time_quality": quality,
        # 07 靠这个字段出 \includegraphics；相对工作目录
        "image": str(pic.get("image") or ""),
        "board": pic.get("source_image"),
        "bbox": pic.get("bbox_native"),
        "t_source": t_source,
        "picture_t": pic_t,
        "time_evidence": evidence,
    }
    # ④b/④c 精修产物：统一由 steps/figure_schema.py 透传，避免手工漏字段
    try:
        import sys as _sys
        _steps_dir = str(Path(__file__).resolve().parent.parent)
        if _steps_dir not in _sys.path:
            _sys.path.insert(0, _steps_dir)
        from figure_schema import copy_figure_fields as _copy_fig_fields
        _copy_fig_fields(pic, block)
    except Exception:
        for _k in ("image_clean", "image_redraw", "image_redraw_score",
                   "image_vec", "tikz", "anchor_text"):
            block[_k] = pic.get(_k)
    return block


def _norm(text: str) -> str:
    t = re.sub(r"\\(text|mathrm|mathbf|operatorname)\b", "", str(text or ""))
    return re.sub(r"[\s$\\{}()（）,，.。:：;；]", "", t).lower()


def _anchor_hit(sections: list[dict], pic: dict) -> tuple[dict, dict] | None:
    """④b 给了锚点（这幅图配的那行板书）时，找同一块板上最像它的板书块。

    比时间可靠：一块板常讲十几分钟，「板窗口内重叠最多的讲话」落在哪都有可能；
    图紧挨着它配的那道例题写，例题行在哪节，图就该在哪节、紧跟在那行后面。
    """
    anchor = _norm(pic.get("anchor_text") or "")
    if len(anchor) < 4:
        return None
    key = _norm_image(pic.get("source_image"))
    best, best_r = None, ANCHOR_SIMILARITY
    for s in sections:
        for b in s.get("blocks") or []:
            if str(b.get("kind")) in ("speech", FIGURE_KIND):
                continue
            if key and _norm_image(b.get("board")) != key:
                continue
            bt = _norm(b.get("text") or "")
            if not bt:
                continue
            r = SequenceMatcher(None, anchor, bt).ratio()
            if anchor in bt or bt in anchor:
                r = max(r, 0.9 if min(len(bt), len(anchor)) >= 6 else r)
            if r > best_r:
                best, best_r = (s, b), r
    return best


def _pick_section_by_time(sections: list[dict], t: float) -> dict | None:
    best, best_d = None, None
    for s in sections:
        a, b = s.get("t_start"), s.get("t_end")
        if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
            continue
        if a <= t <= b:
            return s
        d = min(abs(t - a), abs(t - b))
        if best_d is None or d < best_d:
            best, best_d = s, d
    return best


def _pick_section_by_unit(sections: list[dict], unit_id: str | None) -> dict | None:
    """优先用「这个 ASR 单元已经归到哪一节」决定图的位置。"""
    if not unit_id:
        return None
    needle = "asr:" + unit_id
    for s in sections:
        for b in s.get("blocks") or []:
            srcs = [b.get("src")] + list(b.get("sources") or [])
            if needle in [str(x) for x in srcs if x]:
                return s
    return None


def _sort_blocks(blocks: list[dict]) -> list[dict]:
    # 同一时刻：讲稿 → 公式 → 图（图放在被讲到的内容之后更自然）
    order = {"speech": 0, "text": 1, "formula": 2, "example": 3, "figure": 4}
    return sorted(blocks, key=lambda b: (b.get("t") is None, b.get("t") or 0.0,
                                         order.get(str(b.get("kind")), 5)))


ADJACENT_S = 180.0       # 相邻时间窗：同一块板/连续板上的重复图
DUP_HAMMING = 8          # 64-bit dHash 距离阈值


def _pic_time(pic: dict) -> float | None:
    for k in ("t_picked", "t_first", "t_start"):
        v = pic.get(k)
        if isinstance(v, (int, float)) and not isinstance(v, bool):
            return float(v)
    return None


def _board_group(pic: dict) -> str:
    """b01e01_s02/s03/s04 是同一块物理板的不同页，归为同一组。"""
    stem = _norm_image(pic.get("source_image"))
    return re.sub(r"_s\d+(?:\.\w+)?$", "", stem)


def _dhash(im: np.ndarray) -> int:
    im = cv2.resize(im, (9, 8), interpolation=cv2.INTER_AREA)
    bits = im[:, 1:] > im[:, :-1]
    out = 0
    for b in bits.flatten():
        out = (out << 1) | int(bool(b))
    return out


def _corr64(a: np.ndarray | None, b: np.ndarray | None) -> float:
    if a is None or b is None:
        return 0.0
    fa, fb = a.astype(float).ravel(), b.astype(float).ravel()
    if fa.std() < 1e-6 or fb.std() < 1e-6:
        return 0.0
    return float(np.corrcoef(fa, fb)[0, 1])


_OrbFeatures = tuple[int, np.ndarray | None, np.ndarray | None] | tuple[int, np.ndarray | None]


def _orb_desc(im: np.ndarray, slide: bool = False) -> _OrbFeatures:
    orb = cv2.ORB_create(500)
    kps, desc = orb.detectAndCompute(im, None)
    xy = np.asarray([k.pt for k in kps], np.float32) if slide and kps else None
    return len(kps or ()), desc, xy


def _orb_match(a: _OrbFeatures | None, b: _OrbFeatures | None) -> tuple[int, float]:
    if not a or not b or a[1] is None or b[1] is None or a[0] == 0 or b[0] == 0:
        return 0, 0.0
    # 互为最近邻且距离 < 45。仅合格的正向匹配可能通过交叉检查。
    # 反向仍在完整的 a 中查找，不能先删去那些正向未达标的描述子。
    bf = cv2.BFMatcher(cv2.NORM_HAMMING)
    forward = [m for m in bf.match(a[1], b[1]) if m.distance < 45]
    if not forward:
        return 0, 0.0
    reverse = bf.match(b[1][[m.trainIdx for m in forward]], a[1])
    pairs = [forward[m.queryIdx] for m in reverse if m.trainIdx == forward[m.queryIdx].queryIdx]
    good = len(pairs)
    # 课件不同例题常共用符号、箭头等局部线条。只有原判据可能判重的图才检查几何，
    # 要求同一变换在两图的横纵方向上都有足够覆盖，不能只对齐一个标签。
    if (good >= 25 and good >= .22 * min(a[0], b[0]) and len(a) == len(b) == 3
            and a[2] is not None and b[2] is not None):
        x = a[2][[m.queryIdx for m in pairs]]
        y = b[2][[m.trainIdx for m in pairs]]
        transform, mask = cv2.estimateAffinePartial2D(x, y, ransacReprojThreshold=4, maxIters=500)
        if transform is None or mask is None or mask.mean() < .5:
            return 0, 0.0
        inliers = mask.ravel().astype(bool)
        for subset, points in ((x, a[2]), (y, b[2])):
            if np.any(np.ptp(subset[inliers], axis=0) < .45 * np.ptp(points, axis=0)):
                return 0, 0.0
    return good, good / max(1, min(a[0], b[0]))


def _dedup_pictures(pics: list[dict], workdir: Path) -> tuple[list[dict], list[dict]]:
    """全局去重：相似或相含的图只保留**最先出现**的一张。

    判重（不再限 180s 邻域）：
    1. 同一来源板 + 图注高度相似（≥0.45）且视觉接近；
    2. 同一块板上重叠包含面积 ≥50%；
    3. 同一块物理板 64×64 灰度 MAE ≤10；
    4. dHash ≤8（视觉接近）或 dHash ≤10 + 归一化相关 ≥0.65 + 图注相似 ≥0.45；
    5. ORB 局部特征交叉匹配（免疫裁剪偏移/缩放/翻拍色差）：
       good ≥25 且 ratio ≥0.22 且图注相似 ≥0.38，或 good ≥80 且 ratio ≥0.35。
    课件额外排除同页分栏，复核前景相关性与局部特征的空间分布。
    """
    ordered = sorted(pics, key=lambda x: (_pic_time(x) is None, _pic_time(x) or 0.0))
    kept: list[dict] = []
    dropped: list[dict] = []
    hashes: dict[int, int] = {}
    thumbs: dict[int, np.ndarray] = {}
    orbs: dict[int, _OrbFeatures] = {}
    for pic in ordered:
        slide = pic.get("board_mode") == "ppt" or pic.get("figure_mode") == "ppt-direct"
        h = None
        th = None
        ob = None
        img = workdir / str(pic.get("image") or "").replace("\\", "/")
        im = cv_image_io.imread(str(img), cv2.IMREAD_GRAYSCALE) if img.is_file() else None
        if im is not None and im.size:
            h = _dhash(im)
            th = cv2.resize(im, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
            ob = _orb_desc(im, slide)
        dup = None
        for j, old in enumerate(kept):
            same_board = (_norm_image(old.get("source_image"))
                          == _norm_image(pic.get("source_image")))
            old_th = thumbs.get(id(old))
            if same_board:
                a, b = old.get("bbox_native"), pic.get("bbox_native")
                if a and b:
                    ix = max(0, min(a[2], b[2]) - max(a[0], b[0]))
                    iy = max(0, min(a[3], b[3]) - max(a[1], b[1]))
                    small = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
                    if small > 0 and ix * iy >= .5 * small:
                        dup = j
                        break
                    # 同页分栏、前后状态可能共用整套坐标轴或器件。不同区域保留供写稿选用。
                    if slide and small > 0 and pic.get("source_image") and not np.array_equal(th, old_th):
                        continue
            same_board_group = _board_group(old) == _board_group(pic)
            old_cap = str(old.get("caption") or "").strip()
            new_cap = str(pic.get("caption") or "").strip()
            cap_sim = (SequenceMatcher(None, old_cap, new_cap).ratio()
                       if old_cap and new_cap else 0.0)
            # 图注只能辅助判重，不能把“同名但不同内容”的曲线误删。
            visual_match = (th is not None and old_th is not None
                            and float(np.abs(th - old_th).mean()) <= 10.0)
            # 白底稀疏曲线的背景可以占绝大多数像素，低 MAE 还须有前景相关性。
            if slide and visual_match and not np.array_equal(th, old_th) and _corr64(th, old_th) < .55:
                visual_match = False
            if visual_match and old_cap and new_cap and (old_cap == new_cap or cap_sim >= 0.75):
                dup = j
                break
            if visual_match and same_board and (old_cap == new_cap or cap_sim >= 0.45):
                dup = j
                break
            # 低对比度黑板上 dHash 会失真；同一块物理板用 64×64 灰度 MAE
            if same_board_group and visual_match:
                dup = j
                break
            if h is not None and hashes.get(id(old)) is not None:
                hdist = bin(h ^ hashes[id(old)]).count("1")
                if visual_match and hdist <= DUP_HAMMING:
                    dup = j
                    break
                if hdist <= 10 and cap_sim >= 0.45 and _corr64(th, thumbs.get(id(old))) >= 0.65:
                    dup = j
                    break
            # 跨页动画/翻拍稳健判重：ORB 局部特征交叉匹配
            og, oratio = _orb_match(ob, orbs.get(id(old)))
            if (og >= 80 and oratio >= 0.35) or (og >= 25 and oratio >= 0.22 and cap_sim >= 0.38):
                dup = j
                break
        if dup is None:
            kept.append(pic)
            if h is not None:
                hashes[id(pic)] = h
            if th is not None:
                thumbs[id(pic)] = th
            if ob is not None:
                orbs[id(pic)] = ob
        else:
            # 同图去重保留最早出现的一张；若较晚同图通过了出版级重绘/TikZ复核而最早图未通过，继承重绘产物
            old = kept[dup]
            if not old.get("image_redraw") and pic.get("image_redraw"):
                old["image_redraw"] = pic["image_redraw"]
                if pic.get("image_redraw_score") is not None:
                    old["image_redraw_score"] = pic["image_redraw_score"]
            if not old.get("tikz") and pic.get("tikz"):
                old["tikz"] = pic["tikz"]
            dropped.append(pic)
    return kept, dropped


def attach_figures(sections: list[dict], bundle: Any, pictures_path: Path,
                   warnings: list[dict] | None = None,
                   dry_run: bool = False) -> dict:
    """把 pictures.json 里的真图按 ASR 证据插进 sections（就地修改）。"""
    warnings = warnings if warnings is not None else []
    removed = 0
    for s in sections:
        keep = []
        for b in s.get("blocks") or []:
            if str(b.get("kind")) == FIGURE_KIND:
                removed += 1
            else:
                keep.append(b)
        s["blocks"] = keep
    sections[:] = [s for s in sections if s.get("id") != 9999 or s.get("blocks")]

    stats = {"figures": 0, "placed": 0, "appendix": 0, "skipped_no_image": 0,
             "removed_previous": removed, "asr_timed": 0, "board_timed": 0,
             "picture_timed": 0, "visual_timed": 0, "no_time": 0}
    p = Path(pictures_path)
    if not p.is_file():
        return stats
    try:
        doc = json.loads(p.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        warnings.append({"level": "warn", "code": "pictures_unreadable",
                         "detail": "读不了 %s：%s" % (p, exc)})
        return stats
    pics = [x for x in (doc.get("pictures") or [])
            if isinstance(x, dict) and x.get("figure", True)]
    pics, deduped = _dedup_pictures(pics, p.parent)
    stats["deduped"] = len(deduped)
    if deduped:
        warnings.append({"level": "info", "code": "figures_deduplicated",
                         "detail": "相邻时间段重复图合并 %d 张：%s" % (
                             len(deduped),
                             "、".join(str(x.get("image")) for x in deduped[:6]))})

    # 整讲只加载一次 scan.npz 与 ASR 滑窗索引
    scan_cache = None
    try:
        from figure_clock import ScanClockCache  # noqa: PLC0415
        modes = {str(pic.get("board_mode") or "").lower() for pic in pics if pic.get("image")}
        if modes:
            mode = next(iter(modes)) if len(modes) == 1 else None
            scan_cache = ScanClockCache.from_workdir(p.parent, mode=mode)
    except Exception:
        scan_cache = None
    asr_index = None
    try:
        units_all = list(getattr(bundle, "asr_units", []) or [])
        if units_all and pics:
            tm = _load_text_match()
            asr_index = tm.ASRWindowIndex([
                {"start": float(u.start), "end": float(u.end), "text": str(getattr(u, "text", "") or "")}
                for u in units_all
            ])
    except Exception:
        asr_index = None

    misplaced: list[dict] = []
    for pic in pics:
        if not pic.get("image"):
            stats["skipped_no_image"] += 1
            continue
        blk = _figure_block(pic, bundle, warnings, scan_cache=scan_cache, asr_index=asr_index)
        stats["figures"] += 1
        src_k = blk["t_source"]
        if src_k in ("asr", "board", "picture"):
            stats[src_k + "_timed"] += 1
        elif src_k in ("visual_draw", "ppt_transition", "anchor_match"):
            stats["visual_timed"] += 1
        else:
            stats["no_time"] += 1
        hit = _anchor_hit(sections, pic)
        if hit is not None:
            sec, anchor_blk = hit
            at = anchor_blk.get("t")
            # 若已有高置信视觉/讲解时钟，仅借用 anchor 确定所在节与位置，不被粗板头时间拉偏
            if isinstance(at, (int, float)) and blk.get("t_confidence", 0.0) < 0.70:
                blk["t"] = float(at)
                blk["t_span"] = anchor_blk.get("t_span")
                blk["t_source"] = "anchor"
            blk["anchor_src"] = anchor_blk.get("src")
            sec.setdefault("blocks", []).append(blk)
            stats["placed"] += 1
            stats["anchored"] = stats.get("anchored", 0) + 1
            continue
        t = blk.get("t")
        if t is None:
            misplaced.append(blk)
            continue
        sec = (_pick_section_by_unit(sections, blk.get("time_evidence"))
               or _pick_section_by_time(sections, float(t)))
        if sec is None:
            misplaced.append(blk)
            continue
        sec.setdefault("blocks", []).append(blk)
        stats["placed"] += 1

    for s in sections:
        s["blocks"] = _sort_blocks(s.get("blocks") or [])
    if misplaced:
        sections.append({
            "id": 9999, "title": APPENDIX_TITLE,
            "title_evidence": {"sources": [], "t": None},
            "t_start": None, "t_end": None, "boards": [], "token_estimate": 0,
            "blocks": _sort_blocks(misplaced), "unknown_time": True,
            "coverage": {"window_units": 0, "matched_units": 0, "block_units": 0},
        })
        stats["appendix"] = len(misplaced)
        warnings.append({"level": "warn", "code": "figures_unplaced",
                         "detail": "%d 张图没有可用的时间证据，放入附录节"
                                   % len(misplaced)})
    return stats
