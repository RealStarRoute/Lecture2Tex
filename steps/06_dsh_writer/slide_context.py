"""仅在同页 OCR 和图形结构同时支持时，补全被裁掉的公式分支或坐标图组。"""
import json
from importlib import import_module
from pathlib import Path
import re


_MAP = re.compile(r"导图|结构图|流程图|框图|概念图|分类示意|信息图|mind\s*map|flow\s*chart", re.I)


def _plain(value):
    return re.sub(r"[\W_]", "", str(value or "")).casefold()


def _page(lecture, source):
    if not re.fullmatch(r"boards/[\w.-]+\.(png|jpe?g|webp)", source, re.I):
        return "", None
    try:
        root = Path(lecture).resolve()
        path = (root / "board_ocr" / (Path(source).stem + ".board_ocr.json")).resolve()
        if not path.is_relative_to(root):
            return "", None
        doc = json.loads(path.read_text("utf8"))
        page = "\n".join(str(r.get("text") or r.get("latex") or "") for r in doc["regions"])
        return page, doc.get("image_size")
    except (OSError, ValueError, KeyError, TypeError, AttributeError, RuntimeError):
        return "", None


def _matches_page(lecture, source, pic):
    """图注和同页识读都须包含锚点的教学主题。"""
    anchor = _plain(pic.get("anchor_text"))
    caption = _plain(pic.get("caption"))
    if len(anchor) < 4 or not any(anchor[i:i+4] in caption for i in range(len(anchor)-3)):
        return False
    page, _ = _page(lecture, source)
    return anchor in _plain(page) and page.count("=") + page.count("＝") >= 3


def chart_count(caption):
    match = re.match(r"^(?:PPT：)?([3-6三四五六])[个幅张组][^，。\n]{0,24}(?:坐标图|曲线图|折线图)", str(caption))
    return int(match[1].translate(str.maketrans("三四五六", "3456"))) if match else 0


def _chart_row(pic, pictures, lecture):
    """只有连续面板标签、总图题和最右一幅的小图题同时匹配，才拼回同一排。"""
    count = chart_count(pic.get("caption"))
    if not count or pic.get("figure_mode") != "ppt-direct":
        return None
    source = str(pic.get("source_image", "")).replace("\\", "/")
    page, size = _page(lecture, source)
    if not (isinstance(size, list) and len(size) == 2 and all(type(n) is int and n >= 480 for n in size)):
        return None
    w, h = size
    anchor = _plain(pic.get("anchor_text"))
    labels = re.findall(r"[(（]([a-z])[)）]", page.lower())
    if (labels != list("abcdef"[:count]) or len(anchor) < 8 or anchor not in _plain(page)
            or not 1.2 <= w/h <= 1.95):
        return None

    def bounded(box):
        return (isinstance(box, (tuple, list)) and len(box) == 4 and all(type(v) is int for v in box)
                and 0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h)

    box = pic.get("bbox_native")
    if not bounded(box):
        return None
    x, top, right, bottom = box
    unit = w/count
    if x > .3*unit or abs(w-right-unit) > .3*unit or not .14*h < bottom-top < .55*h:
        return None
    peers = []
    for other in pictures:
        if other is pic or not isinstance(other, dict) or other.get("figure") is False:
            continue
        if str(other.get("source_image", "")).replace("\\", "/") != source:
            continue
        region = other.get("bbox_native")
        if not bounded(region):
            return None
        left, y, end, end_y = region
        overlap = min(bottom, end_y)-max(top, y)
        if overlap <= 0:
            continue
        title = str(other.get("anchor_text") or "").strip()
        if (other.get("figure_mode") != "ppt-direct" or not 0 < right-left < .24*unit
                or w-end > .18*unit or overlap < .7*(bottom-top)
                or not top <= y < end_y <= bottom
                or not re.match(r"[(（]" + labels[-1] + r"[)）]", title, re.I)
                or len(_plain(title)) < 4 or _plain(title) not in _plain(page)):
            return None
        peers.append(other)
    if len(peers) == 1:
        return peers[0], (0, top, w, bottom), (w, h)
    return None


def chart_companions(lecture, figures):
    """写稿和渲染使用同一个图组判据。没有清单或同页佐证时不猜。"""
    wanted = {f["image"] for f in figures if chart_count(f.get("caption"))}
    if not wanted:
        return {}
    try:
        pictures = json.loads((Path(lecture)/"pictures.json").read_text("utf8"))["pictures"]
    except (OSError, TypeError, ValueError, KeyError):
        return {}
    result = {}
    if isinstance(pictures, list):
        for pic in pictures:
            if not isinstance(pic, dict) or pic.get("image") not in wanted:
                continue
            pair = _chart_row(pic, pictures, lecture)
            if pair and pair[0].get("image"):
                result[pic["image"]] = pair[0]["image"]
    return result


def _cut_chart_pair(frame, pic, pictures, lecture):
    """图注略去了标题中的修饰语时，用同页标题和裁片识读复核右侧缺图。"""
    caption = str(pic.get("caption") or "")
    if (pic.get("figure_mode") != "ppt-direct" or pic.get("board_mode") != "ppt"
            or pic.get("source") != "trained-diagram" or pic.get("image_clean")
            or pic.get("figure") is False or chart_count(caption)
            or not re.search(r"曲线|折线|坐标图|line chart", caption, re.I)
            or re.search(r"照片|实物|封面|肖像|摄影|风景", caption)):
        return None
    source = str(pic.get("source_image") or "").replace("\\", "/")
    if any(other is not pic and isinstance(other, dict) and other.get("figure") is not False
           and str(other.get("source_image") or "").replace("\\", "/").casefold() == source.casefold()
           for other in pictures):
        return None
    page, size = _page(lecture, source)
    anchor = _plain(str(pic.get("anchor_text") or "").partition("\n")[0])
    box = pic.get("bbox_native")
    h, w = frame.shape[:2]
    if (size != [w, h] or len(anchor) < 8 or anchor not in _plain(page)
            or not isinstance(box, (tuple, list)) or len(box) != 4 or any(type(x) is not int for x in box)):
        return None
    try:
        report = json.loads((Path(lecture)/"chapter_request.json").read_text("utf8"))
        reading = report["visuals"][pic["image"]]
    except (OSError, ValueError, TypeError, KeyError):
        return None
    if not isinstance(reading, str) or not re.search(
            r"右(?:侧|边)(?:的|独立|辅助|局部)?(?:小|子|坐标|示意|曲线|对比)?图"
            r"[^。]{0,100}(?:部分可见|部分裁切|局部可见|仅显示|(?<!未)(?<!没有)被截断|标签缺失)", reading):
        return None
    # 图题逐字出现在整页和局部时，允许图注与题名只共享三个连续字。
    # “变化曲线”等泛称不能单独充当匹配依据。
    view = _plain(reading)
    subject = re.split(r"曲线|折线|坐标图|line chart", caption, maxsplit=1, flags=re.I)[0]
    text = _plain(re.sub(r"变化|关系|对比|示意|趋势", " ", subject))
    length, target = (3, anchor) if anchor in view else (4, _plain(page))
    if not any(text[i:i+length] in target and text[i:i+length] in view
               for i in range(len(text)-length+1)):
        return None
    try:
        edge = import_module("steps.04_pictures.ppt_edge_clean")
        context_box, gutter = edge.ppt_context_box, edge._gutter
    except (ImportError, AttributeError):
        return None
    # 复用插图阶段的主图边框、相邻两轴共顶点和横轴穿过切口判定。
    rect = context_box(frame, box, caption + "\n" + anchor, page.splitlines())
    if not rect or rect[:2] != list(box[:2]) or rect[2] <= box[2] or rect[3] < box[3]:
        return None
    x, y, right, bottom = rect
    # 固定留白有时仍压在横轴末端的单位或变量上，只延伸到紧邻的空白带。
    import cv2
    strip = frame[y:bottom, right-1:min(w, right+max(10, (right-x)//40))]
    dark = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY) < 180
    if dark[:, :2].any():
        extra = gutter(dark.T)
        if not extra:
            return None
        right += extra - 1
    return x, y, right, bottom


def _branches_cut(frame, bbox):
    """在单色背景上，以横向分叉线、主干、各支线和同排公式框确认缺失。"""
    import cv2
    import numpy as np

    h, w = frame.shape[:2]
    x1, y1, x2, y2 = bbox
    bg = np.median(frame[::12, ::12], axis=(0, 1)).astype(np.int16)
    mask = (np.abs(frame.astype(np.int16) - bg).max(axis=2) > 45).astype(np.uint8)
    # 排除课件编辑窗口、画中画和杂色背景，白底和深底的课件均可处理。
    if mask.mean() > .32 or any(edge.mean() > .18 for edge in
            (mask[:h//30], mask[-h//30:], mask[:, :w//30], mask[:, -w//30:])):
        return False
    boxes = []
    for contour in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x, y, a, b = cv2.boundingRect(contour)
        if not (.09*w < a < .31*w and .055*h < b < .24*h and y > .45*h):
            continue
        if cv2.contourArea(contour) < .85*a*b:
            continue
        inside = mask[y+b//6:y+b-b//6, x+a//8:x+a-a//8]
        if .015 < inside.mean() < .5:
            boxes.append((x+a//2, y+b//2, y+b))
    if len(boxes) < 3:
        return False

    def lines(width, height):
        kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (width, height))
        strokes = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
        return [cv2.boundingRect(c) for c in
                cv2.findContours(strokes, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]]

    stems = lines(1, h//30)
    for x, y, a, b in lines(w//2, 1):
        if not (y1 < y < y2 and b < .025*h and x < w*.3 and x+a > w*.7):
            continue
        if not any(abs(u-w/2) < .12*w and v < y-.035*h and abs(v+d-y) < .02*h
                   for u, v, _, d in stems):
            continue
        tips = [u for u, v, _, d in stems if x-.01*w < u < x+a+.01*w
                and abs(v-y) < .015*h and v+d > y+.03*h]
        linked = [(cx, cy, bottom) for cx, cy, bottom in boxes
                  if cy > y+.07*h and any(abs(t-cx) < .045*w for t in tips)]
        if len(linked) < 3 or max(p[1] for p in linked)-min(p[1] for p in linked) > .10*h:
            continue
        if any(cx < x1 or cx > x2 or bottom > y2+.03*h for cx, _, bottom in linked):
            return True
    return False


def formula_diagram_box(frame, pic, pictures, lecture):
    """返回插图在原页上的完整范围。证据不全时保留已有裁片。"""
    if frame is None or frame.ndim != 3 or frame.shape[2] != 3:
        return None
    h, w = frame.shape[:2]
    if min(h, w) < 480 or not 1.2 <= w/h <= 1.95:
        return None
    row = _chart_row(pic, pictures, lecture)
    if row and row[2] == (w, h):
        return row[1]
    pair = _cut_chart_pair(frame, pic, pictures, lecture)
    if pair:
        return pair
    if pic.get("figure_mode") != "ppt-direct" or not _MAP.search(str(pic.get("caption"))):
        return None
    bbox = pic.get("bbox_native")
    if not (isinstance(bbox, (tuple, list)) and len(bbox) == 4 and all(type(v) is int for v in bbox)):
        return None
    x1, y1, x2, y2 = bbox
    if not (0 <= x1 < w/2 < x2 <= w and 0 <= y1 < h/2 < y2 <= h
            and x2-x1 >= .42*w and y2-y1 >= .32*h):
        return None
    source = str(pic.get("source_image", "")).replace("\\", "/")
    if not re.fullmatch(r"boards/[\w.-]+\.(png|jpe?g|webp)", source, re.I):
        return None
    for other in pictures:
        if other is pic or not isinstance(other, dict) or other.get("figure") is False:
            continue
        if str(other.get("source_image", "")).replace("\\", "/").casefold() == source.casefold():
            return None
    if _matches_page(lecture, source, pic) and _branches_cut(frame, bbox):
        return 0, 0, w, h
    return None
