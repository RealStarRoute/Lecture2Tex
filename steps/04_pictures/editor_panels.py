"""只标记能够由整帧独立核实的课件编辑器干扰，不修改原图。"""
from __future__ import annotations

import cv2
import numpy as np
from pathlib import Path
import re


def _thumbnail(gray, box):
    # 左栏必须有多张同宽、上下分开的 4:3 小页。不能只凭候选框靠左来判断。
    h, w = gray.shape
    x, y, right, bottom = box
    top = h // 5
    strip = gray[top:round(.92*h), :round(.17*w)]
    cols = np.flatnonzero((strip < 202).mean(axis=0) > .58)
    if len(cols) > 24:
        return False
    for a in cols[cols < .045*w]:
        for b in cols[(cols > a+.065*w) & (cols < a+.15*w)]:
            if min(right, b) - max(x, a) < .60 * (right-x):
                continue
            panel = strip[:, a:b+1]
            # 页边框细线比内侧纸面和编辑区背景都暗。合并相邻粗线。
            rows = np.flatnonzero((panel < 202).mean(axis=1) > .85)
            rows = rows[np.diff(rows, prepend=-10) > 3]
            count = 0
            hits = False
            for lo, hi in zip(rows, rows[1:]):
                if not 1.26 < (b-a)/(hi-lo) < 1.42:
                    continue
                page = panel[lo+4:hi-4]
                if ((page[:, [0, -1]] < 202).mean() > .90
                        and (page[:, 4:-4] > 220).mean() > .50):
                    count += 1
                    hits |= min(bottom, top+hi)-max(y, top+lo) > .30*min(hi-lo, bottom-y)
                if count >= 2 and hits:
                    return True
    return False


def _video_overlap(board, box):
    # 与 OCR 编辑器检测的要求一致，验证视频的两条竖边和底边连续贯通。
    h, w = board.shape[:2]
    gray = cv2.cvtColor(board[:round(.34*h)], cv2.COLOR_BGR2GRAY)
    dark = gray < 85
    cols = np.flatnonzero(dark[:h//8].all(axis=0))
    if len(cols) < 4 or not .70*w < cols[0] < .83*w:
        return False
    u = int(cols[0])
    rows = np.flatnonzero(dark[:, u:].all(axis=1))
    if len(rows) < 2:
        return False
    v = int(rows[-1]) + 1
    if not (1.60 < (w-u)/v < 2.1 and dark[:v, u:u+2].all()
            and dark[:v, -2:].all() and dark[v-2:v, u:].all()):
        return False
    x, y, right, bottom = box
    dx, dy = right - max(u, x), min(v, bottom) - y
    if min(dx, dy) < 12 or dx*dy < .02*(right-x)*(bottom-y):
        return False
    # 排除纯色边框、文字框和只有少量坐标轴的区域。
    video = gray[3:v-3, u+3:-3]
    return video.std() > 35 and (video < 85).mean() > .10 and (video > 145).mean() > .10


def editor_obstruction(board, box) -> str | None:
    """BGR 整板、原生像素 xyxy。返回 thumbnail、pip 或 None。"""
    if (not isinstance(board, np.ndarray) or board.dtype != np.uint8
            or board.ndim != 3 or board.shape[2] != 3):
        return None
    h, w = board.shape[:2]
    if h < 1000 or not 1.65 < w/h < 2:
        return None
    try:
        x, y, right, bottom = map(int, box)
    except (TypeError, ValueError, OverflowError):
        return None
    if not (0 <= x < right <= w and 0 <= y < bottom <= h):
        return None
    side = right < .19*w and y > .12*h
    corner = right > .70*w and y < .34*h
    if not side and not corner:
        return None
    try:
        from board_ocr import slide_view
    except ImportError:
        return None
    slide = slide_view(board)
    if slide is board or slide.strides != board.strides or not np.shares_memory(slide, board):
        return None
    rect = x, y, right, bottom
    if side and _thumbnail(cv2.cvtColor(board, cv2.COLOR_BGR2GRAY), rect):
        return "thumbnail"
    if corner and _video_overlap(board, rect):
        return "pip"
    return None


def recover_pip_plot(board, box):
    """仅在选中预览页证实小窗下方无笔画、主图边缘完整时取回课件像素。"""
    from board_ocr import slide_view
    from slide_variants import _main, _mini, _similarity

    slide = slide_view(board)
    if not np.shares_memory(board, slide) or slide is board or not _video_overlap(board,box):
        return
    # slide_view 保留 5px 余量，_main 再从细边框内侧取 2px，返回透明缺角。
    dy,offset = divmod(slide.ctypes.data-board.ctypes.data,board.strides[0])
    dx = offset//board.strides[1]
    page = (dx+5,dy+5,dx+slide.shape[1]-6,dy+slide.shape[0]-6)
    if not 1.28<(page[2]-page[0])/(page[3]-page[1])<1.38:
        return
    h,w = board.shape[:2]
    sidebar = board[:,:round(.18*w)]
    blue,green,red = cv2.split(sidebar)
    outline = (red>120) & (green<130) & (red.astype(int)-green>50) & (red.astype(int)-blue>50)
    active = []
    for x,y,u,v,_ in cv2.connectedComponentsWithStats(outline.astype(np.uint8))[2][1:]:
        if not (.065*w<u<.16*w and 1.26<u/v<1.42 and y>.12*h):
            continue
        border = outline[y:y+v,x:x+u]
        if min(border[:5].mean(1).max(),border[-5:].mean(1).max(),
               border[:,:5].mean(0).max(),border[:,-5:].mean(0).max())>.92:
            active.append((x,y,x+u-1,y+v-1))
    if len(active)!=1:
        return
    x,y,r,b = active[0]
    reference = _mini(board,page)
    if max(_similarity(reference,_mini(board,(x+k,y+k,r-k,b-k))) for k in (1,2,3))<.75:
        return
    # 禁止从缩略图补画，不调用角落修复模式。
    canvas = _main(board,page,active[0],recover=False)
    if canvas is None or canvas.shape[2]!=4:
        return
    x0,y0 = page[0]+2,page[1]+2
    mask = (canvas[:,:,:3].min(2)<205) & (canvas[:,:,3]>0)
    x,y,r,b = box
    l,t = max(0,x-x0),max(0,y-y0)
    u,v = min(mask.shape[1],r-x0),min(mask.shape[0],b-y0)
    if min(u-l,v-t)<180 or not .005<mask[t:v,l:u].mean()<.35:
        return
    # 扩到四边均有连续净空，避免切掉坐标名、刻度和近框箭头。
    for _ in range(max(mask.shape)):
        edges = [mask[t:v,l:l+5].any(),mask[t:t+5,l:u].any(),
                 mask[t:v,u-5:u].any(),mask[v-5:v,l:u].any()]
        if not any(edges):
            break
        l,t,u,v = l-int(edges[0]),t-int(edges[1]),u+int(edges[2]),v+int(edges[3])
        if (min(l,t)<0 or u>mask.shape[1] or v>mask.shape[0]
                or u-l>1.15*(r-x) or v-t>1.15*(b-y)):
            return
    else:
        return
    return canvas[t:v,l:u], [l+x0,t+y0,u+x0,v+y0]


def reconcile_editor_plots(root, records):
    """深色图表会淹没侧栏的细边框。只在主图已保留且与选中页互证时消除副本。"""
    import cv_image_io
    from board_ocr import _editor_overflow_view
    from slide_context import _editor_plot, _rail_table

    usable = [p for p in records if p.get("source")=="trained-diagram" and p.get("figure") is True
              and p.get("figure_mode")=="ppt-direct" and p.get("board_mode")=="ppt"
              and not (p.get("refine") or {}).get("reference_only")
              and re.fullmatch(r"pictures/fig_\d+\.png",str(p.get("image")))
              and isinstance(p.get("bbox_native"),list) and len(p["bbox_native"])==4
              and all(type(x) is int for x in p["bbox_native"])]
    if len(usable)<2 or len({p["source_image"] for p in usable})!=1:
        return
    source = str(usable[0]["source_image"]).replace("\\","/")
    if not re.fullmatch(r"boards/[\w.-]+\.png",source) or not any("拟合" in str(p.get("caption")) for p in usable):
        return
    board = cv_image_io.imread(str(root/source))
    if board is None or board.ndim!=3 or board.shape[2]!=3 or board.shape[0]<1000:
        return
    view = _editor_overflow_view(board)
    if view is None or view.shape[1]>=board.shape[1] or not np.shares_memory(view,board):
        return
    offset = (view.ctypes.data-board.ctypes.data)%board.strides[0]//board.strides[1]
    main = [p for p in usable if p['bbox_native'][0]>=offset and not p.get('image_clean')]
    if len(main)!=1:
        return
    primary = main[0]
    rail = [p for p in usable if 0<=p['bbox_native'][0]<p['bbox_native'][2]<offset and not p.get('image_clean')]
    for p in rail:
        old = cv_image_io.imread(str(root/p['image']))
        if old is None:
            continue
        # 红色选中框必须完整落入原裁片，并与主画布上的闭合坐标图像素匹配。
        panel = _editor_plot(board,old,p,usable,'',adjacent=primary)
        if panel is None:
            continue
        rel = primary["image"][:-4]+"_context.png"
        if not cv_image_io.imwrite(str(root/rel),panel):
            return
        primary.update(image_clean=rel)
        primary.setdefault("refine",{})["editor_panel"] = True
        p["figure"] = False
        p.setdefault("refine",{}).update(reference_only=True,editor_obstruction="thumbnail",
            rejected="与已恢复的主画布图表重复",duplicate_of=primary["image"])
        break
    else:
        return
    # 非选中页可能是唯一的数据来源。仅裁掉相邻残片，并保留表格与曲线两部分。
    for other in rail:
        if other is p or other['bbox_native'][3]>p['bbox_native'][1]:
            continue
        x,y,r,b = other['bbox_native']
        crop = cv_image_io.imread(str(root/other['image']))
        if crop is None or not np.array_equal(crop,board[y:b,x:r]):
            continue
        table = _rail_table(crop)
        if table is None:
            continue
        rel = other["image"][:-4]+"_context.png"
        if cv_image_io.imwrite(str(root/rel),table):
            other.update(image_clean=rel)
            other.setdefault("refine",{})["editor_table"] = True
            if '拟合' in str(other.get('caption')) and other.get('anchor_text')==primary.get('anchor_text'):
                other["caption"] = "数据表及对应的曲线图。"
