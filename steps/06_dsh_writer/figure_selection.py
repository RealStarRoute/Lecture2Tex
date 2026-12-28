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
from figure_schema import FIGURE_PASSTHROUGH_FIELDS, is_portal_screen  # noqa: E402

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
    # A progressive slide may not yet contain the plotted data at the
    # beginning of the speech segment. Link to the actual captured frame.
    picked = {}
    try:
        pages = json.loads((lecture_dir / "boards.json").read_text("utf8")).get("boards", [])
        picked = {page["image"]: page.get("t_picked") for page in pages
                  if isinstance(page, dict) and page.get("mode") == "ppt"
                  and isinstance(page.get("image"), str)}
    except (OSError, ValueError, TypeError, AttributeError):
        pass
    for it in items:
        if not isinstance(it, dict):
            continue
        t = picked.get(str(it.get("source_image", "")).replace("\\", "/"))
        if (isinstance(t, (int, float)) and t >= 0 and
                all(isinstance(it.get(k), (int, float)) for k in ("t_start", "t_done"))
                and it["t_start"] <= t <= it["t_done"]):
            it["_slide_time"] = t
        for k in ("image", "file", "path"):
            v = str(it.get(k) or "").strip().replace("\\", "/")
            if v:
                idx[v] = it
                idx[pathlib.Path(v).name] = it
        if it.get("id") is not None:
            idx[f"fig_{int(it['id']):04d}.png"] = it
    return idx


def _stable_slide_time(cap, root, page, source, picked):
    """若课件在换页前就已完整，尽量将链接置于稳定画面内，给读者留出观看时间。"""
    import cv2
    import numpy as np
    when = picked-8
    rect = page.get("rect")
    if (cap is None or not isinstance(rect,list) or len(rect)!=4 or rect[:2]!=[0,0]
            or when<page["t_start"] or not cap.isOpened()):
        return picked
    try:
        if not (root/source).is_file():
            return picked
        target = cv2.imdecode(np.fromfile(root/source,np.uint8),0)
        if target is None or not cap.set(cv2.CAP_PROP_POS_MSEC,1000*when):
            return picked
        ok,frame = cap.read()
        if not ok:
            return picked
        h,w = target.shape
        if h!=frame.shape[0] or w>frame.shape[1] or min(h,w)<320:
            return picked
        def thumbnail(a):
            return cv2.resize(a,(w//5,h//5),interpolation=cv2.INTER_AREA)
        current = thumbnail(cv2.cvtColor(frame[:,:w],cv2.COLOR_BGR2GRAY))
        expected = thumbnail(target)
        if (expected.std()>=8 and cv2.absdiff(current,expected).mean()<.3
                and cv2.matchTemplate(current,expected,cv2.TM_CCOEFF_NORMED)[0,0]>.997):
            return when
    except (OSError,cv2.error):
        pass
    return picked


def align_captured_frames(lecture, tex):
    """图片元数据缺失时，以同源 PPT 的采集帧为图注跳转点。正文仍跳到讲解起点。"""
    if r"\tstamp{" not in tex:
        return tex
    root = pathlib.Path(lecture)
    try:
        manifest = json.loads((root/"boards.json").read_bytes())
        pages = manifest["boards"]
        pics = json.loads((root/"pictures.json").read_bytes())["pictures"]
    except (ValueError, TypeError, OSError, KeyError):
        return tex
    if not isinstance(pages,list) or not isinstance(pics,list):
        return tex

    def unique(records, field):
        out = {}
        for record in records:
            if not isinstance(record,dict):
                continue
            k = record.get(field)
            if type(k) not in (int,str):
                continue
            if isinstance(k,str):
                k = k.replace("\\","/")
            out[k] = None if k in out else record
        return out

    import cv2
    cap = None
    name = str(manifest.get("video") or "")
    video = root/name if re.fullmatch(r"[^/:\\]+\.mp4",name,re.I) else None
    stable = {}
    shots = unique(pages,"image")
    figures = unique(pics,"id")

    def align(m):
        nonlocal cap
        pic = figures.get(int(m[2]))
        if (not pic or pic.get('figure_mode') != "ppt-direct" or
                pic.get("t_start") is not None or pic.get("t_done") is not None):
            return m[0]
        source = str(pic.get("source_image","")).replace("\\","/")
        page = shots.get(source)
        if not page or page.get('mode') != 'ppt' or not re.fullmatch(r"boards/[\w-]+\.png",source):
            return m[0]
        times = [page.get(k) for k in ('t_start','t_picked','t_done')]
        if not all(type(v) in (int,float) and 0 <= v < 86400 for v in times):
            return m[0]
        start,picked,end = times
        old = sum(int(v)*60**i for i,v in enumerate(reversed(m[1].split(':'))))
        # 小数秒向下取整，防止跳到下一页。若有回看，只有采集起止与
        # 某一完整时段严格重合、旧链接来自某个已记录时段时才重新定位。
        spans = page.get('time_spans')
        if not (start <= int(picked) <= end and old < int(picked)-1
                and isinstance(spans,list) and spans):
            return m[0]
        if any(not isinstance(s,list) or len(s)!=2 or
               not all(type(v) in (int,float) and 0<=v<86400 for v in s)
               or s[0]>s[1] for s in spans):
            return m[0]
        if (not any(s[0]-.51<=old<=s[1]+.51 for s in spans)
                or not any(abs(s[0]-start)<.002 and abs(s[1]-end)<.002 for s in spans)
                or any(prev[1]>=nxt[0] for prev,nxt in zip(spans,spans[1:]))):
            return m[0]
        if source not in stable:
            if cap is None and video is not None and video.is_file() and video.stat().st_size>1024:
                try:
                    cap = cv2.VideoCapture(str(video))
                except cv2.error:
                    pass
            stable[source] = _stable_slide_time(cap,root,page,source,int(picked))
        if old>=stable[source]:
            return m[0]
        h,rem = divmod(stable[source],3600)
        mins,seconds = divmod(rem,60)
        stamp = (f'{h}:' if h else '')+f'{mins:02d}:{seconds:02d}'
        return m[0].replace(m[1],stamp,2)

    try:
        return re.sub(r"\\tstamp\{((?:\d{1,2}:)?[0-5]\d:[0-5]\d)\}\{图 · \1 · figure:fig\\_(\d{1,8})\}",align,tex)
    finally:
        if cap is not None:
            cap.release()


def _restore_caption(text: str, pic: dict) -> str:
    """兼容跳过④⑤、直接用旧 fuse 写稿。只认同图原始回答和旧版截断位置。"""
    prefix = re.match(r"^(?:PPT|板书)：", text)
    head = prefix[0] if prefix else ""
    title = text[len(head):]
    audit = pic.get("refine")
    answer = audit.get("answer") if isinstance(audit, dict) else None
    field = "caption" if pic.get("caption") else "anchor"
    saved = str(pic.get("caption") or pic.get("anchor_text") or "").strip()
    raw = str(answer.get(field) or "").strip() if isinstance(answer, dict) else ""
    limit = 80 if field == "caption" else 40
    for full in (raw, saved):
        if (len(full) > limit and title == full[:limit].strip()
                and saved and full.startswith(saved)):
            return head + " ".join(full.splitlines())
    return text


_PANEL_CLAIM = re.compile(
    r"(?P<side>[左右])(?:侧|边|图|子图)(?:中|上)?(?:标示|标明|标注|标出|画出|给出|显示)(?:了)?"
    r"(?:相应|对应|待求|所求)?的?(?P<label>[一-鿿]{1,10}(?:位置|坐标|方向|轨迹|交点))(?=[。；]|$)")


def _unmarked_peer(path: pathlib.Path, side: str) -> bool:
    """同一轮廓出现两次，待求侧只能有空轮廓。保留独立标记或从轮廓伸出的引线。"""
    import cv2
    import numpy as np

    try:
        img = cv2.imdecode(np.fromfile(path, dtype=np.uint8), cv2.IMREAD_COLOR)
    except (OSError, cv2.error):
        return False
    if img is None:
        return False
    h, w = img.shape[:2]
    if h < 160 or not 1.5 < w/h < 3.8:
        return False
    if side == "左":
        img = cv2.flip(img, 1)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    bg = float(np.median(gray[::5, ::5]))
    if bg < 205 or np.mean(np.abs(gray[::5, ::5].astype(float)-bg) < 10) < .78:
        return False
    mask = ((gray < bg-42) | (np.ptp(img, axis=2) > 65)).astype(np.uint8)
    contours, tree = cv2.findContours(mask, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    # 比对封闭区域，避免旁边的标注和穿过外边界的箭头改变整体尺寸。
    holes = sorted((cv2.boundingRect(c), j) for j,c in enumerate(contours)
                   if tree[0,j,3] >= 0 and cv2.contourArea(c) > .09*w*h)
    if len(holes) != 2:
        return False
    ((x,y,a,b),i), ((u,v,s,t),j) = holes
    if (x+a > .45*w or u < .55*w or abs(v-y) > .04*h or abs(b-t) > .04*h or abs(a-s) > .03*w
            or tree[0,j,2] >= 0 or cv2.matchShapes(contours[i], contours[j], cv2.CONTOURS_MATCH_I1, 0.) > .05):
        return False
    outline = contours[tree[0,j,3]]
    # 只忽略轮廓线本身。内外两条边长度相差过大时可能连有箭头，不能判作留白。
    if not .9 < cv2.arcLength(outline, True)/cv2.arcLength(contours[j], True) < 1.1:
        return False
    cv2.drawContours(mask, [outline], 0, 0, max(6, round(.04*h)))
    mask[:, :round(.56*w)] = 0
    marks = [c for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
             if cv2.contourArea(c) > 3]
    if not marks:
        return True
    if len(marks) != 1:
        return False
    # 轮廓外带弥散红光晕的小光点可以是演示指针。普通彩色实点、轮廓内的点均保留。
    x,y,a,b = cv2.boundingRect(marks[0])
    if not (4 <= a < .06*h and .75*a <= b <= 1.3*a
            and cv2.pointPolygonTest(outline, (x+a/2, y+b/2), True) < -a/2):
        return False
    region = img[max(0,y-b):y+2*b, max(0,x-a):x+2*a].astype(np.int16)
    red = region[:,:,2] - np.maximum(region[:,:,0], region[:,:,1])
    return np.count_nonzero(red > 110) > .12*a*b and np.count_nonzero(red > 18) > 1.7*a*b


def _panel_check(lecture_dir, rec):
    caption = rec["caption"]
    anchor = str(rec.get("anchor_text") or "")
    if (not caption.startswith("PPT：") or not re.search(r"思考|求|如何|怎样|[?？]", anchor)
            or any(rec.get(k) for k in ("image_clean", "image_vec", "image_redraw", "tikz"))
            or not re.fullmatch(r"pictures/fig_\d+\.png", rec["image"])):
        return None
    match = _PANEL_CLAIM.search(caption)
    if not match:
        return None
    side, label = match["side"], match["label"].replace("的", "")
    opposite = "左" if side == "右" else "右"
    if label not in anchor.replace("的", "") or opposite not in caption:
        return None
    path = (lecture_dir / rec["image"]).resolve()
    if path.is_relative_to(lecture_dir.resolve()) and _unmarked_peer(path, side):
        return [side, label]
    return None


def _panel_text(text, check):
    """只替换已核实为待求量的标注断言，保留主题、另一幅图的标注和求解过程。"""
    def replace(m):
        if [m["side"], m["label"].replace("的", "")] == check:
            return m["side"] + "图给出相同的轮廓"
        return m[0]
    return _PANEL_CLAIM.sub(replace, text)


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
    seen_diagrams = set()

    for sec in doc.get("sections") or []:
        for b in sec.get("blocks") or []:
            if b.get("kind") != "figure":
                continue
            img = str(b.get("image") or "").strip().replace("\\", "/")
            if not img:
                continue

            extra = pic_idx.get(img) or pic_idx.get(pathlib.Path(img).name) or {}
            audit = extra.get("refine") or {}
            if not isinstance(audit, dict):
                audit = {}
            if audit.get("reference_only") or audit.get("role") == "装饰":
                if audit.get("reference_only") and img not in seen_ref_imgs:
                    seen_ref_imgs.add(img)
                    ref_crops.append(dict(id=f"REF{len(ref_crops)+1:03d}", source_id=str(b.get("src") or ""),
                                          image=img, role="裁片不完整，仅核对原始证据", timestamp=b.get("t"),
                                          reference_only=True))
                continue
            source = extra.get("source_image") or b.get("board") or img
            if any(is_portal_screen(lecture_dir / folder, source)
                   for folder in ("board_ocr_pass1", "board_ocr")):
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
            if "_slide_time" in extra:
                rec["timestamp"] = extra["_slide_time"]
            # 保留原始索引，令同一图在材料包和候选清单里的说明一致。
            original = rec["caption"]
            rec["caption"] = _restore_caption(original, extra).replace("$\theta$", r"$\theta$")
            for fkey in FIGURE_PASSTHROUGH_FIELDS:
                val = b.get(fkey)
                if val is None and fkey in extra:
                    val = extra.get(fkey)
                rec[fkey] = val
            if audit.get("restored") and extra.get("image_clean"):
                # A previous fusion may still reference the truncated crop/vector.
                rec.update(image_clean=extra["image_clean"], image_vec=None,
                           image_redraw=None, tikz=None)
            if check := _panel_check(lecture_dir, rec):
                rec["panel_check"] = check
                rec["caption"] = _panel_text(rec["caption"], check)
            if rec["caption"] != original:
                rec["fuse_caption"] = original
            if b.get("verified_blocks"):
                rec["verified_blocks"] = b["verified_blocks"]
            # Collapse only literal frame repeats with identical teaching context.
            # Visually similar frames can differ by a minus sign or a single vector.
            if (rec["caption"] and not rec.get("verified_blocks") and not rec.get("tikz")
                    and not rec.get("image_redraw") and not rec.get("image_vec")):
                image = rec.get("image_clean") or rec["image"]
                if re.fullmatch(r"pictures/[\w.-]+\.(png|jpg|jpeg)",image,re.I):
                    import hashlib
                    path = lecture_dir / image
                    try:
                        if path.resolve().is_relative_to(lecture_dir.resolve()) and path.is_file():
                            with path.open("rb") as fh:
                                digest = hashlib.sha256()
                                for data in iter(lambda: fh.read(65536), b""):
                                    digest.update(data)
                            key = (source, rec["caption"], digest.digest())
                            if key in seen_diagrams:
                                continue
                            seen_diagrams.add(key)
                    except OSError:
                        pass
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
            caption = str(entry.get("caption") or "").strip()
            source = cand.get("caption") or ""
            # 一些旧选图记录复制了截断前缀。畸形改写不能覆盖已有的完整公式。
            if (not caption or caption == cand.get("fuse_caption")
                    or (len(re.findall(r"(?<!\\)\$", caption)) % 2 and source
                        and not len(re.findall(r"(?<!\\)\$", source)) % 2)):
                caption = source
            merged["text"] = caption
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


def verified_axis_caption(text):
    """Ticks visible in a detected crop do not establish the bounds of an axis."""
    return re.sub(r"(?<=[图线表])，(?:横|纵|[xyXY])轴(?:的)?范围(?:为|是)?\s*"
                  r"\$\s*[-+]?\d+(?:\.\d+)?\s*(?:\\sim|～|~|至)\s*[-+]?\d+(?:\.\d+)?\s*\$"
                  r"(?=。|$)", "", text)


_PANEL_ID = re.compile(r"[(（]([a-zA-Z])[)）]")
_STAGE = re.compile(
    r"(?:为|表示|是)?(?:从高温热源|向低温热源)?"
    r"(?:(?:等温|等压|等容|等体)?(吸热|放热|绝热)(?:Q_?\{?[a-zA-Z0-9]\}?)?(?:并|且)?)?"
    r"(膨胀|压缩)?(?:过程|阶段)?"
)


def _panel_stages(text, *, grouped):
    """Read a complete list of labelled stages. No inference from missing arrows."""
    text = re.sub(r"\\[()]|\$|\s", "", text)
    marks = list(_PANEL_ID.finditer(text))
    if len(marks) < 2 or len({m[1] for m in marks}) != len(marks):
        return {}
    lead = text[:marks[0].start()]
    if (re.search(r"若|假设|假如|错误|误以为|不|并非|反例|可能|反向|逆向|下图|另图|图\d|分别", lead)
            or (not grouped and "图" not in lead)):
        return {}
    if grouped and not re.fullmatch(r"(?:展示|表示|给出|示出|包括)?(?:气缸|活塞|系统|工质|气体)?(?:在|的)?", lead):
        return {}  # 附带其他事实的图注不整句简化。
    stages, labels = {}, []
    for i, mark in enumerate(marks):
        labels.append(mark[1])
        tail = text[mark.end():marks[i+1].start() if i+1 < len(marks) else None]
        if grouped and i+1 < len(marks) and tail in ("", "、"):
            continue
        if i+1 < len(marks):
            tail = re.sub(r"[、与和及，,；;]$", "", tail)
        elif grouped:
            tail = re.sub(r"(?:[二两三四五六七八九\d]+个?阶段)?。?$", "", tail)
        else:
            # A trailing summary of the whole sequence is not part of the final label.
            tail = re.split(r"[，,](?:以上|上述|这)?[二两三四五六七八九\d]+个?(?:阶段|过程)", tail, maxsplit=1)[0]
        stage = _STAGE.fullmatch(tail)
        if not stage or not any(stage.groups()):
            return {}
        for label in labels:
            stages[label] = stage.groups()
        labels.clear()
    return stages


def _consistent_panel_caption(caption, tex, slot):
    """Only trim conflicting process claims; never edit the figure or teaching text."""
    title = re.fullmatch(r"((?:PPT：)?[\u4e00-\u9fffA-Za-z0-9 ]{2,40}图)[，,：:](.{1,160})", caption)
    if not title or not (claims := _panel_stages(title[2], grouped=True)):
        return caption
    # The first explanatory sentence must immediately follow this standalone slot.
    match = re.search(rf"(?m)^%%FIG{slot}%%[ \t]*\n(?:[ \t]*\n)*([^\n。%]{{1,380}})(?:。|$)", tex)
    if not match:
        return caption
    body = _panel_stages(match[1], grouped=False)
    if body.keys() != claims.keys():
        return caption
    for label, conditions in claims.items():
        # Distinguish heat exchange from motion. Unknown on either side is not a conflict.
        if any(a and b and a != b for a, b in zip(conditions, body[label])):
            return title[1] + "。"
    return caption


def _restore_chalk_axes(fig, pic, lecture_dir):
    """Keep the original chalk for plots where thin strokes encode mathematical facts."""
    if pic.get("figure_source") != "hand_drawn" or fig.get("tikz") or fig.get("image_redraw"):
        return
    name = str(fig.get("image") or "")
    source = str(pic.get("source_image") or "").replace("\\", "/")
    caption = str(pic.get("caption") or fig.get("text") or "")
    number_line = "数轴" in caption
    set_diagram = (re.search("集合|内部点|边界小圆|大圈|大圆", caption)
                   and re.search("小圈|小圆|内部点|邻域", caption)
                   and not re.search("交集|并集|数轴|函数|坐标系|曲线", caption))
    small_sketch = number_line or "开球" in caption
    if (not re.fullmatch(r"pictures/fig_\d+\.png", name)
            or not re.fullmatch(r"boards/[\w.-]+\.(?:png|jpe?g)", source, re.I)
            or not (small_sketch or set_diagram or re.search("函数|坐标系|横轴|纵轴|曲线|间断点", caption))):
        return
    board = lecture_dir / source
    if not board.is_file() or not board.resolve().is_relative_to(lecture_dir.resolve()):
        return
    import cv2
    import numpy as np
    from slide_context import chalk_axis_box, chalk_set_box
    from uuid import uuid4

    try:
        frame = cv2.imdecode(np.fromfile(board, np.uint8), cv2.IMREAD_COLOR)
        if frame is None:
            return
        box = pic.get("bbox_native")
        rect = chalk_set_box(frame,box) if set_diagram else None
        if set_diagram and not rect:
            return
        # Small detections are already localised. Keep a narrow bleed for
        # centre dots, braces and subscripts very close to the detector edge.
        if (small_sketch and isinstance(box, (list, tuple)) and len(box) == 4
                and all(type(n) is int for n in box)):
            x0, y0, x1, y1 = box
            h, w = frame.shape[:2]
            if (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h
                    and 48 <= x1-x0 <= 150 and 36 <= y1-y0 <= 120):
                pad = round(.13 * max(x1-x0, y1-y0))
                rect = (max(0,x0-pad), max(0,y0-pad), min(w,x1+pad), min(h,y1+pad))
        if not rect and "开球" not in caption:
            rect = chalk_axis_box(frame, box, number_line)
        if rect:
            l, t, r, b = rect
            ok, data = cv2.imencode(".png", frame[t:b, l:r])
            if not ok:
                return
            rel = name[:-4] + "_axis.png"
            target = lecture_dir / rel
            temp = target.with_suffix(".tmp-" + uuid4().hex)
            try:
                temp.write_bytes(data.tobytes())
                temp.replace(target)
            finally:
                temp.unlink(missing_ok=True)
            fig.update(image_clean=rel, image_vec=None, number_line=number_line)
        elif (lecture_dir/name).is_file():
            # Vectorisation can erase a shallow branch, a hole or a dotted line.
            fig.update(image_vec=None, image_clean=None)
    except (OSError, ValueError, cv2.error):
        return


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
        labels = {re.sub(r"\s+", "", s) for s in re.findall(r"\$([^$]+)\$", caption)}
        if labels == {"x_0", r"x_0-\delta", r"x_0+\delta"}:
            fig["text"] = r"板书：数轴上 $x_0$ 的 $\delta$ 邻域"
        elif labels == {"x_1,x_2"} and "有限点集" in str(fig.get("anchor_text") or ""):
            fig["text"] = "板书：有限点集及其补集中的区间"
        elif r"\beta" in labels and "0" in labels:
            fig["text"] = r"板书：数轴上的零点与 $\beta$ 附近的区间"
        else:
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
        topic = "反余弦" if re.search(r"\\arccos\b|反余弦", caption) else "反三角函数"
        fig["text"] = f"板书：{topic}讲解中的曲线草图"
    elif "手绘" in caption and "一致连续" in caption and r"\delta" in caption:
        fig["text"] = "板书：连续函数的图像与辅助线"


def _matching_chalk(root, first, second, threshold):
    """Compare the whole chalk signal under translation and very small changes in scale.

    Normalize by *both* full images, not the intersection. Extra writing outside
    the overlapping crop must count against the match.
    """
    import cv2
    import numpy as np

    def strokes(fig):
        image = fig.get("image_clean") or fig.get("image") or ""
        if not re.fullmatch(r"pictures/fig_\d+(?:_axis)?\.png", image):
            return None
        path = (root / image).resolve()
        if not path.is_relative_to(root.resolve()) or not path.is_file():
            return None
        gray = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_GRAYSCALE)
        if gray is None or min(gray.shape) < 24 or max(gray.shape) > 640:
            return None
        ink = cv2.subtract(gray, cv2.GaussianBlur(gray, (0, 0), 3))
        if np.count_nonzero(ink > 12) < 80:
            return None
        return ink.astype(np.float32)

    try:
        a, b = strokes(first), strokes(second)
        if a is None or b is None:
            return False
        for scale in (1., .98, 1.02):
            small = cv2.resize(b, None, fx=scale, fy=scale)
            h, w = small.shape
            canvas = cv2.copyMakeBorder(a, h, h, w, w, cv2.BORDER_CONSTANT)
            score = cv2.matchTemplate(canvas, small, cv2.TM_CCORR).max()
            if score >= threshold * cv2.norm(a) * cv2.norm(small):
                return True
    except (OSError, ValueError, cv2.error):
        pass
    return False


def _filter_sketches(tex, figures, root):
    """Only discard unreferenced, uninformative chalk. Keep original slot IDs for audit."""
    if re.search(r"图\s*[0-9一二三四五六七八九十]|\\\w*ref\*?\{fig[:\-]", tex):
        return tex, figures, []
    retained, mapping, skipped = [], {}, []
    for mark in FR.FIG_MARK.finditer(tex):
        i = int(mark[1])
        fig = figures[i - 1]
        title = fig.get("text") or ""
        before = FR.FIG_MARK.split(tex[max(0, mark.start()-350):mark.start()])[-1]
        after = FR.FIG_MARK.split(tex[mark.end():mark.end()+350])[0]
        context = before + "\n" + after
        reason = None
        if not re.search(r"[上下左右此该本如见由从配]图|图中|图示|插图|示意图", context):
            if (title == "板书：圈示区域与标记" and "带圈数字" in (fig.get("caption") or "")
                    and not re.search(r"圈|圆|球|邻域|边界|阴影|集合|标记", context)):
                reason = "unrelated_marks"
            axis = title == r"板书：数轴上 $x_0$ 的 $\delta$ 邻域"
            graph = "函数" in title and "辅助线" in title and not re.search(
                r"空心|实心|间断|极限|导数|渐近|切线|虚线|标出|标有|新增|[<>≤≥]|\\(?:frac|int|sqrt)", title)
            if (axis or graph) and isinstance(fig.get("t"), (int, float)):
                for prev in retained:
                    prior = prev.get("text") or ""
                    if axis and prior != title:
                        continue
                    if graph and not ("函数" in prior and "辅助线" in prior):
                        continue
                    if (isinstance(prev.get("t"), (int, float)) and abs(prev["t"] - fig["t"]) <= 120
                            and _matching_chalk(root, prev, fig, .74 if axis else .89)):
                        reason = "repeated_chalk"
                        break
        if reason:
            skipped.append({"id":fig.get("id"), "reason":reason})
            continue
        fig["_n"] = mapping[i] = len(retained) + 1
        retained.append(fig)
    def replace(m):
        target = mapping.get(int(m[1]))
        return f"%%FIG{target}%%" if target else ""
    return FR.FIG_MARK.sub(replace, tex), retained, skipped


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
    pictures = _load_pictures_index(lecture_dir)
    for new_i, orig_k in enumerate(used_orig_k, 1):
        fg = dict(allowed_slots[orig_k])
        preserve_graph_evidence(fg, lecture_dir)
        _restore_chalk_axes(fg, pictures.get(fg.get("image"), {}), lecture_dir)
        if fg.get("text"):
            fg["text"] = verified_axis_caption(fg["text"])
            fg["text"] = _consistent_panel_caption(fg["text"], remapped_tex, new_i)
            # Centripetal force is a resultant, not another independent force.
            if "受力分析" in fg["text"]:
                fg["text"] = fg["text"].replace("及向心力。", "及合力的向心分量。")
                if "惯性力" in tex and "斜面参考系" in tex:
                    fg["text"] = fg["text"].replace(
                        "地面系下 $m_1$ 和 $m_2$ 的受力分析及加速度分量示意图。",
                        "滑块与斜面的受力和加速度分量（惯性力只用于斜面系）。")
        if check := fg.get("panel_check"):
            fg["text"] = _panel_text(fg["text"], check)
            # 旧稿也可能照抄原图注。只核对独立槽位后紧接的首句，不扫描整段推导。
            marker = rf"(?m)(^%%FIG{new_i}%%[ \t]*\n(?:[ \t]*\n)*)([^\n。]{{1,180}}。)"
            remapped_tex = re.sub(marker, lambda m: m[1] + _panel_text(m[2], check), remapped_tex)
        fg["_n"] = new_i
        ordered_figs.append(fg)

    remapped_tex, ordered_figs, skipped = _filter_sketches(remapped_tex, ordered_figs, lecture_dir)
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
        "skipped_sketches": skipped,
        "numbering_audit": num_audit,
    }
    return rendered_tex, report
