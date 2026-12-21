#!/usr/bin/env python3
"""figure_selection.py —— 复用原有④⑤⑥图片处理与排版能力的 DSH 候选选图模块。

职责划分：
1. 严格区分「正式教学候选插图（candidate_figures.json）」与「辅助板书证据（reference_crops.json）」：
   - 经过④⑤阶段去重、定位的正式图片（pictures/）进入 candidate_figures.json；
   - figure:delta_*、boards/delta_*.png、boards/b*.png 整板照、reference_only 裁片进入 reference_crops.json，
     仅供 DSH 使用 read_image 核对公式与板书，严禁直接作为插图嵌入成稿。
2. 当候选图 >= 5 张时，生成带外部编号条（不遮挡原图）且保持原宽高比的缩略图集，提升 DSH 看图效率。
3. 解析 DSH 输出的 workspace/selected_figures.json，按稳定占位符 %%FIGk%% 复用原有
   figure_render.insert_figures(..., append_unused=False) 与 figure_numbering.renumber_and_sync_figures()
   完成统一排版、版本优选、图号重编与正文引用同步。
"""
from __future__ import annotations

import json
import pathlib
import re
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[2]
for _p in (str(ROOT / "steps"), str(ROOT / "steps/06_json_to_tex")):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import figure_numbering as FN  # noqa: E402
import figure_render as FR  # noqa: E402
from figure_schema import FIGURE_PASSTHROUGH_FIELDS  # noqa: E402

_DELTA_SRC_RE = re.compile(r"^figure:delta_\d+$", re.I)
_BOARD_PATH_RE = re.compile(r"^(?:\.\./source/)?boards/", re.I)
_DELTA_PATH_RE = re.compile(r"(?:^|/)delta_\d+\.png$", re.I)
_AUX_CAPTIONS = frozenset({"补充板书", "课堂提问", "板书补充", "辅助板书"})


def is_auxiliary_board_crop(block: dict[str, Any]) -> bool:
    """判断 fuse.json 中的 figure 块是否属于辅助板书证据（而非正式教学候选插图）。"""
    src = str(block.get("src") or "").strip()
    img = str(block.get("image") or "").strip().replace("\\", "/")
    txt = str(block.get("text") or "").strip()

    if block.get("reference_only"):
        return True
    if _DELTA_SRC_RE.match(src):
        return True
    if _BOARD_PATH_RE.match(img) or _DELTA_PATH_RE.search(img):
        return True
    if txt in _AUX_CAPTIONS and not img.startswith("pictures/"):
        return True
    return False


def _load_pictures_index(lecture_dir: pathlib.Path) -> dict[str, dict[str, Any]]:
    """加载 pictures.json 建立按 image 路径 / stem 检索的补充元数据索引。"""
    idx: dict[str, dict[str, Any]] = {}
    pj = lecture_dir / "pictures.json"
    if not pj.is_file():
        return idx
    try:
        doc = json.loads(pj.read_text(encoding="utf-8"))
    except Exception:
        return idx
    items = doc.get("pictures") if isinstance(doc, dict) else doc
    if not isinstance(items, list):
        return idx
    for it in items:
        if not isinstance(it, dict):
            continue
        for k in ("image", "file", "path"):
            v = str(it.get(k) or "").strip().replace("\\", "/")
            if v:
                idx[v] = it
                idx[pathlib.Path(v).name] = it
        if it.get("id") is not None:
            idx[f"fig_{int(it['id']):04d}.png"] = it
    return idx


def collect_candidate_figures(
    lecture_dir: pathlib.Path,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """从 fuse.json（+ pictures.json 补齐元数据）分离正式候选插图与辅助板书证据。

    返回 (candidate_figures, reference_crops)：
    - candidate_figures：经过④⑤阶段处理的正式候选图片，带稳定 id="FIG001" 与占位符 "%%FIG1%%"；
    - reference_crops：delta_* / boards/ 整板照等辅助识别材料，仅供 read_image 核对公式。
    """
    fuse_p = lecture_dir / "fuse.json"
    if not fuse_p.is_file():
        return [], []
    doc = json.loads(fuse_p.read_text(encoding="utf-8"))
    pic_idx = _load_pictures_index(lecture_dir)

    candidates: list[dict[str, Any]] = []
    ref_crops: list[dict[str, Any]] = []
    seen_cand_imgs: set[str] = set()
    seen_ref_imgs: set[str] = set()

    for sec in doc.get("sections") or []:
        for b in sec.get("blocks") or []:
            if b.get("kind") != "figure":
                continue
            img = str(b.get("image") or "").strip().replace("\\", "/")
            if not img:
                continue

            if is_auxiliary_board_crop(b):
                if img in seen_ref_imgs:
                    continue
                seen_ref_imgs.add(img)
                ref_crops.append({
                    "id": f"REF{len(ref_crops) + 1:03d}",
                    "source_id": str(b.get("src") or ""),
                    "image": img,
                    "role": str(b.get("text") or "辅助板书"),
                    "timestamp": b.get("t"),
                    "reference_only": bool(b.get("reference_only", True)),
                })
                continue

            if img in seen_cand_imgs:
                continue
            seen_cand_imgs.add(img)

            # 结合 pictures.json 补齐可能缺省的派生字段（不覆盖 fuse.json 已有值）
            extra = pic_idx.get(img) or pic_idx.get(pathlib.Path(img).name) or {}
            k_num = len(candidates) + 1
            rec: dict[str, Any] = {
                "id": f"FIG{k_num:03d}",
                "index": k_num,
                "placeholder": f"%%FIG{k_num}%%",
                "source_id": str(b.get("src") or ""),
                "image": img,
                "caption": str(b.get("text") or extra.get("caption") or "").strip(),
                "timestamp": b.get("t"),
            }
            # 兼容旧 OCR 缓存中误按 JSON 控制字符解码的数学符号。
            rec["caption"] = rec["caption"].replace("$\theta$", r"$\theta$")
            for fkey in FIGURE_PASSTHROUGH_FIELDS:
                val = b.get(fkey)
                if val is None and fkey in extra:
                    val = extra.get(fkey)
                rec[fkey] = val
            if b.get("verified_blocks"):
                rec["verified_blocks"] = b["verified_blocks"]
            candidates.append(rec)

    # 同时把 boards/ 下未出现在 fuse 的整板照登记为辅助参考（仅作 read_image 查错，绝不入稿）
    boards_dir = lecture_dir / "boards"
    if boards_dir.is_dir():
        for bp in sorted(boards_dir.glob("b*.png")):
            rel = f"boards/{bp.name}"
            if rel not in seen_ref_imgs:
                seen_ref_imgs.add(rel)
                ref_crops.append({
                    "id": f"REF{len(ref_crops) + 1:03d}",
                    "source_id": f"board:{bp.stem}",
                    "image": rel,
                    "role": "整板黑板参考照（严禁嵌入正文）",
                    "timestamp": None,
                    "reference_only": True,
                })

    return candidates, ref_crops


def build_thumbnail_sheets(
    candidates: list[dict[str, Any]],
    lecture_dir: pathlib.Path,
    out_dir: pathlib.Path,
    *,
    batch_size: int = 8,
) -> list[str]:
    """当候选图 >= 5 张时生成带独立编号标题栏的缩略图集，保持原图宽高比且不遮挡图像内容。"""
    if len(candidates) < 5:
        return []
    try:
        from PIL import Image, ImageDraw  # noqa: PLC0415
    except ImportError:
        return []

    out_dir.mkdir(parents=True, exist_ok=True)
    sheets: list[str] = []
    cols = 2
    cell_w, cell_h, header_h, pad = 520, 340, 32, 16

    for s_idx in range(0, len(candidates), batch_size):
        batch = candidates[s_idx:s_idx + batch_size]
        rows = (len(batch) + cols - 1) // cols
        canvas = Image.new(
            "RGB",
            (cols * (cell_w + pad) + pad, rows * (cell_h + header_h + pad) + pad),
            (245, 245, 245),
        )
        draw = ImageDraw.Draw(canvas)
        for i, item in enumerate(batch):
            r, c = divmod(i, cols)
            x0 = pad + c * (cell_w + pad)
            y0 = pad + r * (cell_h + header_h + pad)
            # 顶部独立标签条（绝不覆盖图像内容）
            draw.rectangle([x0, y0, x0 + cell_w, y0 + header_h], fill=(32, 41, 57))
            draw.text((x0 + 8, y0 + 8), f"{item['id']} ({item['placeholder']})", fill=(255, 255, 255))
            # 图像区
            draw.rectangle([x0, y0 + header_h, x0 + cell_w, y0 + header_h + cell_h], fill=(255, 255, 255), outline=(200, 200, 200))
            img_rel = item.get("image_clean") or item.get("image") or ""
            img_p = lecture_dir / str(img_rel)
            if img_p.is_file():
                try:
                    with Image.open(img_p) as im:
                        im = im.convert("RGB")
                        im.thumbnail((cell_w - 8, cell_h - 8))
                        ox = x0 + (cell_w - im.width) // 2
                        oy = y0 + header_h + (cell_h - im.height) // 2
                        canvas.paste(im, (ox, oy))
                except Exception:
                    pass
        sheet_name = f"sheet_{len(sheets) + 1:02d}.png"
        canvas.save(out_dir / sheet_name)
        sheets.append(sheet_name)
    return sheets


def load_selected_figures(
    selected_path: pathlib.Path,
    candidates: list[dict[str, Any]],
) -> tuple[dict[int, dict[str, Any]], dict[str, Any]]:
    """读取 DSH 输出的 workspace/selected_figures.json 并映射回候选图原索引（1-based）。"""
    by_id = {c["id"].upper(): c for c in candidates}
    selected_map: dict[int, dict[str, Any]] = {}
    meta: dict[str, Any] = {
        "has_decision_file": selected_path.is_file(),
        "total_candidates": len(candidates),
        "selected_ids": [],
        "rejected_ids": [],
        "unknown_ids": [],
    }
    if not selected_path.is_file():
        return selected_map, meta

    try:
        doc = json.loads(selected_path.read_text(encoding="utf-8"))
    except Exception as exc:
        meta["parse_error"] = str(exc)
        return selected_map, meta

    entries = doc.get("figures") if isinstance(doc, dict) else doc
    if not isinstance(entries, list):
        return selected_map, meta

    for entry in entries:
        if not isinstance(entry, dict):
            continue
        fid = str(entry.get("id") or "").strip().upper()
        if fid not in by_id:
            if fid:
                meta["unknown_ids"].append(fid)
            continue
        cand = by_id[fid]
        if bool(entry.get("selected")):
            merged = dict(cand)
            if entry.get("caption"):
                merged["text"] = str(entry["caption"]).strip()
            else:
                merged["text"] = cand.get("caption") or ""
            merged["t"] = cand.get("timestamp")
            merged["src"] = cand.get("source_id") or ""
            merged["_n"] = cand["index"]
            selected_map[int(cand["index"])] = merged
            meta["selected_ids"].append(fid)
        else:
            meta["rejected_ids"].append(fid)
    return selected_map, meta


_DIRECT_BOARD_FIG_ENV_RE = re.compile(
    r"\\begin\{figure\}(?:\[[^\]]*\])?.*?\\includegraphics(?:\[[^\]]*\])?\{(?:\.\./source/)?boards/[^}]+\}.*?\\end\{figure\}\s*",
    re.S,
)
_DIRECT_BOARD_INC_RE = re.compile(
    r"\\includegraphics(?:\[[^\]]*\])?\{(?:\.\./source/)?boards/[^}]+\}",
)


def strip_disallowed_board_embeds(tex: str) -> tuple[str, int]:
    """安全兜底：移除 DSH 意外直接写入的 boards/ 整板照或 delta_ 裁片嵌入，不伤及正文。"""
    removed = 0

    def _cnt_env(m: re.Match) -> str:
        nonlocal removed
        removed += 1
        return ""

    out = _DIRECT_BOARD_FIG_ENV_RE.sub(_cnt_env, tex)

    def _cnt_inc(m: re.Match) -> str:
        nonlocal removed
        removed += 1
        return ""

    out = _DIRECT_BOARD_INC_RE.sub(_cnt_inc, out)
    return out, removed


def preserve_graph_evidence(fig, lecture_dir):
    """跳点的实心标记和虚线容易被矢量化抹掉，只在有原始截图时改用原图。"""
    caption = fig.get("text") or ""
    if not caption.startswith("板书"):
        return
    # 开球的边缘、去心标记和相交的细线与正文笔画很像。未经复核的圈内
    # 字母不能用来断言集合间的包含关系，原图和时间戳仍可回看。
    sketch = re.search("手绘|示意图",caption)
    geometry = sketch and re.search("开球|闭球|邻域|集合|大圈|小圈|圆盘|边界",caption)
    if geometry and re.search("大圈|小圈|带圈数字",caption):
        fig["text"] = "板书：圈示区域与标记"
    elif sketch and "开球" in caption and "半径" in caption:
        fig["text"] = "板书：开球的中心与半径示意"
    elif sketch and "数轴" in caption and "标有" in caption:
        fig["text"] = "板书：数轴上的点与区间"
    if geometry or re.search("空心|实心|跳跃|间断点|开闭端点|数轴", caption):
        image = fig.get("image") or ""
        if re.fullmatch(r"pictures/fig_\d+\.png", image) and (lecture_dir / image).is_file():
            for key in ("image_vec", "image_clean", "image_redraw", "tikz"):
                fig.pop(key, None)
    if not re.search("图像|函数|间断点", caption):
        return
    # 仅靠草图自动生成的图题无法可靠区分原函数与反函数，正文仍保留精确的定义域和值域。
    if "手绘" in caption and re.search(r"\\arc(?:sin|cos|tan)\b|反[正余]弦|反正切", caption):
        fig["text"] = "板书：反三角函数与原函数的关系示意"
    elif "手绘" in caption and "一致连续" in caption and r"\delta" in caption:
        fig["text"] = "板书：连续函数的图像与辅助线"


def render_dsh_figures_in_tex(
    tex: str,
    candidates: list[dict[str, Any]],
    selected_path: pathlib.Path,
    lecture_dir: pathlib.Path,
) -> tuple[str, dict[str, Any]]:
    """按 DSH 选图决策复用 figure_render.insert_figures(..., append_unused=False) 与 figure_numbering。"""
    tex, stripped_boards = strip_disallowed_board_embeds(tex)
    selected_map, sel_meta = load_selected_figures(selected_path, candidates)

    # 构建与原始候选编号对齐的插图槽位列表（未选中的槽位保持拒绝，不触发渲染）
    # 为防止排除部分候选图后编号错位：
    # - 正文中的 %%FIGk%% 永远指向 candidate index == k；
    # - 仅当 k 在 selected_map 中（或无 selected_figures.json 但 k 属于合法 candidate 且正文显式引用）才渲染。
    allowed_slots: dict[int, dict[str, Any]] = {}
    if sel_meta["has_decision_file"]:
        allowed_slots = selected_map
    else:
        for c in candidates:
            m = dict(c)
            m["text"] = c.get("caption") or ""
            m["t"] = c.get("timestamp")
            m["src"] = c.get("source_id") or ""
            m["_n"] = c["index"]
            allowed_slots[int(c["index"])] = m

    # 识别正文中实际出现的占位符，校验未知/被拒/重复占位符，再映射为紧凑列表交给原 insert_figures
    unknown_ph: list[int] = []
    rejected_ph: list[int] = []
    duplicate_ph: list[int] = []
    used_orig_k: list[int] = []
    seen_orig_k: set[int] = set()

    def _remap(m: re.Match) -> str:
        k = int(m.group(1))
        if k not in {int(c["index"]) for c in candidates}:
            unknown_ph.append(k)
            return ""
        if k not in allowed_slots:
            rejected_ph.append(k)
            return ""
        if k in seen_orig_k:
            duplicate_ph.append(k)
            return ""
        seen_orig_k.add(k)
        used_orig_k.append(k)
        return f"%%FIG{len(used_orig_k)}%%"

    remapped_tex = FR.FIG_MARK.sub(_remap, tex)
    ordered_figs = []
    for new_i, orig_k in enumerate(used_orig_k, 1):
        fg = dict(allowed_slots[orig_k])
        preserve_graph_evidence(fg, lecture_dir)
        fg["_n"] = new_i
        ordered_figs.append(fg)

    render_rep: dict[str, Any] = {}
    rendered_tex, placed_count = FR.insert_figures(
        remapped_tex,
        ordered_figs,
        lecture_dir,
        append_unused=False,
        report=render_rep,
    )

    # 复用原有 figure_numbering.py 统一重编图号、注入 \label{fig:K} 并同步正文引用
    rendered_tex = FN.renumber_and_sync_figures(rendered_tex)
    num_audit = FN.audit_figures(rendered_tex)

    selected_but_unplaced = [
        f"FIG{k:03d}" for k in sorted(allowed_slots)
        if sel_meta["has_decision_file"] and k not in seen_orig_k
    ]
    report = {
        **sel_meta,
        "placed_count": placed_count,
        "stripped_board_embeds": stripped_boards,
        "unknown_placeholders": unknown_ph,
        "rejected_placeholders_ignored": rejected_ph,
        "duplicate_placeholders_ignored": duplicate_ph,
        "selected_but_unplaced": selected_but_unplaced,
        "numbering_audit": num_audit,
    }
    return rendered_tex, report
