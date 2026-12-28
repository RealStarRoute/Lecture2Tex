# -*- coding: utf-8 -*-
"""PPT 浅底裁片边缘被切入的半截孤立文字残影无损擦除。

两侧仅清除贴边断笔、方形多笔画字和低位空心句号构成的孤立组。上下边缘规则：
1. 浅色背景（85 分位灰度 >= 180）；
2. 连通域必须直接接触顶边 (y == 0) 或底边 (y + h == H)——图内正常字母标注绝不动；
3. 连通域高度 <= 11% 图高、宽度 <= 18% 图宽、面积 <= 1.2% 图面积（排除顶板/大图形）；
4. 同一边界至少出现 2 个满足条件的孤立窄块（确认是“半行文字”而非单个箭头尖端）。
命中后用图像边缘浅底中值色柔和填充（含 1px 抗锯齿外扩）。
"""
from __future__ import annotations

import re

import cv2
import numpy as np


def _gutter(strip: np.ndarray) -> int:
    """从切口往外走到第一条连续空白带，最多补一小段。"""
    gap = 0
    for offset, row in enumerate(strip, 1):
        gap = 0 if row.any() else gap + 1
        if gap == 6:
            return offset - 2
    return 0


def _formula_tree(mask, contours, box, neighbors):
    """只接受一条贯穿页面的分叉线，且至少三个末端正对同排的公式框。"""
    h, w = mask.shape
    x1, y1, x2, y2 = box
    if not (1.2 < w/h < 1.95 and x1 < w/2 < x2 and y1 < h/2 < y2
            and x2-x1 > .42*w and y2-y1 > .32*h):
        return False
    if any(p.mean() > .18 for p in (mask[:h//30], mask[-h//30:], mask[:, :w//30], mask[:, -w//30:])):
        return False
    labels = []
    for (x, y, a, b), c in contours:
        if not (.09*w < a < .31*w and .055*h < b < .24*h and y > .55*h):
            continue
        inside = mask[y+b//6:y+b-b//6, x+a//8:x+a-a//8]
        if cv2.contourArea(c) > .85*a*b and .015 < inside.mean() < .5:
            labels.append((x, y, a, b))
    if len(labels) < 3:
        return False
    for (x, y, a, b), _ in contours:
        if not (x < .3*w and x+a > .7*w and .08*h < b < .3*h and y1 < y < y2):
            continue
        branch = mask[y:y+b, x:x+a]
        row = int(branch.sum(axis=1).argmax())
        if (not .12*b < row < .75*b or branch[row].mean() < .9
                or branch[:row, a*2//5:a*3//5].mean(axis=0).max() < .8):
            continue
        tips = x + np.flatnonzero(branch[row:].mean(axis=0) > .75)
        linked = [(u, v, s, t) for u, v, s, t in labels
                  if v > y+b and np.any(np.abs(tips-u-s/2) < .045*w)]
        if len(linked) < 3 or np.ptp([v+t//2 for u,v,s,t in linked]) > .1*h:
            continue
        # 公式框有时也被单独检出，只有它们不算另一幅独立插图。
        if any(not any(min(r,u+s)-max(l,u) > .75*max(s,r-l) and
                       min(d,v+t)-max(k,v) > .7*max(t,d-k) for u,v,s,t in linked)
               for l,k,r,d in neighbors):
            continue
        if any(u+s/2 < x1 or u+s/2 > x2 or v+t > y2+.03*h for u,v,s,t in linked):
            return True
    return False


def _matching_labels(caption, ocr):
    """图注中的数学标记须在课件上单独成行，排除只在大段正文出现的变量。"""
    def normalize(text):
        text = text.replace(r"\(", "$").replace(r"\)", "$")
        return re.sub(r"\\(?:mathrm|text)\b|[\s{}]", "", text)

    labels = set(re.findall(r"\$([^$\n]+)\$", normalize(caption)))
    return len(labels) >= 2 and len(labels & {normalize(line).strip("$") for line in ocr}) >= 2


def _row_label_bottom(mask, contours, box):
    """同行的多幅小示意图，若与主体对齐的下标被切穿，沿原宽度恢复到第一条空白带。"""
    x1, y1, x2, y2 = box
    w, h = x2-x1, y2-y1
    dy = _gutter(mask[y2:y2+h//9, x1:x2])
    if dy <= 4:
        return None
    bodies = [(x,y,a,b) for (x,y,a,b), _ in contours
              if x1 <= x and x+a <= x2 and y >= y1 and .12*w < a < .5*w and b > .25*h
              and .02*h < y2-y-b < .22*h]
    if len(bodies) < 2:
        return None
    band = mask[y2-h//5:y2+dy, x1:x2]
    for c in cv2.findContours(band, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        u, v, s, t = cv2.boundingRect(c)
        if not (0 < u < u+s < w and 0 < v < h//5-1 and h//5 < v+t
                and .025*h < t < .2*h and s < .13*w):
            continue
        for x, y, a, b in bodies:
            if not x <= x1+u+s/2 <= x+a:
                continue
            if any(abs(y0-y) < .05*h and abs(h0-b) < .05*h and abs(w0-a) < .1*w
                   and abs(x0-x) > .9*a for x0, y0, w0, h0 in bodies):
                return [x1, y1, x2, y2+dy]
    return None


def _open_axis_labels(mask, box):
    """无封闭图框的坐标图。两侧须确有断笔，横轴穿过右边缘，且图组四周留白。"""
    x1, y1, x2, y2 = box
    w, h = x2-x1, y2-y1
    part = mask[y1:y2, x1:x2]
    if not all(.035 < part[:, i].mean() < .32 for i in (0, -1)):
        return None
    col = int(part.sum(axis=0).argmax())
    row = int(part.sum(axis=1).argmax())
    if not (.02*w < col < .3*w and row > .8*h and part[:row, col].mean() > .9
            and part[row, col:].mean() > .95 and part[row, -1]):
        return None
    # 先沿整页找上下间隙。再沿这一带向左右寻找首个间隙，不跨过相邻图表。
    top = _gutter(mask[max(0, y1-h//7):y1][::-1])
    bottom = _gutter(mask[y2:y2+h//7])
    if not top or not bottom:
        return None
    band = mask[y1-top:y2+bottom]
    left = _gutter(band[:, max(0, x1-w//2):x1].T[::-1])
    right = _gutter(band[:, x2:x2+w//2].T)
    if (not left or not right or not band[top+row, x2:x2+w//20].all()
            or band[:, x1-left:x2+right].mean() > .25):
        return None
    return [x1-left, y1-top, x2+right, y2+bottom]


def _framed_row(mask, contours, box, count, neighbors):
    """检测框从侧面切入表框中的一组并排图。只恢复与图注数量吻合的独立外框。"""
    x1, y1, x2, y2 = box
    w, h = x2-x1, y2-y1
    for (x, y, a, b), contour in contours:
        right, bottom = x+a, y+b
        if not (.72*w < a < 1.45*w and .55*h < b < 1.16*h and x < x2 and y < y2
                and min(right, x2)-max(x, x1) >= .65*a
                and min(bottom, y2)-max(y, y1) >= .87*b and cv2.contourArea(contour) > .96*a*b):
            continue
        if any(l < right and r > x and t < bottom and d > y for l,t,r,d in neighbors):
            continue
        frame = mask[y:bottom, x:right]
        if not all(edge.any(axis=0).mean() > .98 for edge in
                   (frame[:4], frame[-4:], frame.T[:4], frame.T[-4:])):
            continue
        # 不把原框外的邻图带进来，也不裁掉原框已有的正文或标注。
        if mask[y1:y2,x1:x2].sum() != mask[max(y1,y):min(y2,bottom), max(x1,x):min(x2,right)].sum():
            continue
        inner = frame[5:-5, 5:-5]
        panels = sorted((u+x+5, v, s, t) for c in cv2.findContours(
            inner, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            for u,v,s,t in [cv2.boundingRect(c)]
            if .35*a/count < s < a/count and .35*b < t < .92*b and cv2.contourArea(c) > .2*s*t)
        if (len(panels) != count or np.ptp([v for u,v,s,t in panels]) > .08*b
                or np.ptp([t for u,v,s,t in panels]) > .1*b
                or any(u+s > n[0] for (u,v,s,t),n in zip(panels,panels[1:]))):
            continue
        if any(u < edge < u+s for edge in (x1,x2) for u,v,s,t in panels):
            return [x, y, right, bottom]
    return None


def _row_count(caption, ocr):
    """须有独立的分组描述，且同一条 OCR 同时包含分组、主题和数量。"""
    def compact(s):
        return re.sub(r"[\W_]", "", s).translate(str.maketrans("二两三四五六", "223456"))

    match = re.fullmatch(
        r"([^。；：\n]{4,30}?)(?:(\d+)[幅种个张类组]|的)([一-鿿]{2,14}?)(?:示意|对比|比较)?图[。.]?",
        compact(caption))
    if not match:
        return None
    prefix, stated, topic = match.groups()
    # 特写不完整时图题可能只写分组和主题。数量须由同一行独立证明，冲突时不猜。
    counts = set()
    for line in ocr:
        text = compact(line)
        found = re.search(re.escape(topic) + r"(?:总数|数量|数|共计|共)(\d+)$", text)
        if found and prefix[:4] in text[:found.start()]:
            counts.add(found[1])
    if len(counts) == 1:
        count = counts.pop()
        if count in ("3", "4", "5", "6") and (not stated or count == stated):
            return int(count)


def _separate_row(mask, contours, box, count, neighbors):
    """只取被两边切穿的唯一等宽图组。排除同数多排、非成员邻图及框间的文字。"""
    x1,y1,x2,y2 = box
    H,W = mask.shape
    cells = [(x,y,a,b) for (x,y,a,b), c in contours
             if y1 <= y < y+b <= y2 and .08*H < b < .4*H and .09*W < a < W/count
             and cv2.contourArea(c) > .96*a*b]
    valid = []
    for x,y,a,b in cells:
        if not x < x1 < x+a:
            continue
        row = sorted((u,v,s,t) for u,v,s,t in cells if abs(v-y) < .04*b
                     and abs(t-b) < .04*b and abs(s-a) < .04*a)
        if len(row) != count or row[0][0] != x or not row[-1][0] < x2 < row[-1][0]+row[-1][2]:
            continue
        l, r = x-5, row[-1][0]+row[-1][2]+5
        top, bottom = min(v for _,v,_,_ in row)-5, max(v+t for _,v,_,t in row)+5
        if not (0 <= l < r <= W and 0 <= top < bottom <= H and x2-x1 > .5*(r-l)):
            continue
        if any(not 6 <= n[0]-u-s <= .3*a for (u,v,s,t),n in zip(row,row[1:])):
            continue
        # 单独检出的同组小图可以并存，其他邻图不得卷入。
        if any(not any(min(right,u+s)-max(left,u) > .75*max(s,right-left) and
                       min(d,v+t)-max(k,v) > .75*max(t,d-k) for u,v,s,t in row)
               for left,k,right,d in neighbors if left < r and right > l and k < bottom and d > top):
            continue
        if mask[top:bottom, l:r].sum() == sum(int(mask[v:v+t,u:u+s].sum()) for u,v,s,t in row):
            valid.append([l,top,r,bottom])
    return valid[0] if len(valid) == 1 else None


def _diagram_heading(caption, ocr):
    title = re.match(r"^([^$：:，。；\n]{3,24}?)(?:示意图|流程图|关系图|结构图|框图)(?=[：:。.]|$)", caption)
    if title and any(title[1] in line for line in ocr):
        return title[0]


def _paired_ends(mask, contours, box):
    """上下色块在同一连通域，原图只切掉下端。沿相同宽度恢复到封闭、留白的底边。"""
    x1,y1,x2,y2 = box
    w,h = x2-x1,y2-y1
    for (x,y,a,b), _ in contours:
        end = y+b
        if not (x1+4 <= x < x+a <= x2-4 and a > .78*w and y1 < y < y1+.1*h
                and y2+.15*h < end < y2+.5*h and end+5 <= mask.shape[0]):
            continue
        part = mask[y:end, x:x+a]
        filled = part.mean(axis=1) > .9
        bands = np.flatnonzero(np.diff(np.r_[False, filled, False]))
        if len(bands) != 4:
            continue
        start,first,second,last = bands
        if not (start == 0 and last == b and .2*b < first < .4*b
                and abs(first-(b-second)) < .05*b and y+second+4 < y2):
            continue
        if (not mask[end:end+5, x1:x2].any() and not mask[y2:end,x1:x].any()
                and not mask[y2:end,x+a:x2].any()):
            return [x1,y1,x2,end+5]


def context_caption(caption, ocr, box, rect):
    """特写缺少一端时，不能从多段符号描述推断各端角色，保留有课件佐证的图题。"""
    if rect[:3] == box[:3] and rect[3]-box[3] > .15*(box[3]-box[1]):
        title = _diagram_heading(caption, ocr)
        if (title and len(re.findall(r"\$[^$\n]+\$|\\\(.+?\\\)", caption)) >= 3
                and re.search(r"[，；,;]", caption)):
            return title + "。"
    return caption


def _question_title(anchor, ocr):
    """题干必须明确指图，且在同一题的 OCR 中找到符号标记或条件，不能借用下一题。"""
    def key(s):
        return re.sub(r"[\W_]", "", s)

    query = key(anchor or "")
    if len(query) < 6:
        return None
    hits = [i for i,line in enumerate(ocr) if query in key(line)]
    if len(hits) != 1:
        return None
    index = hits[0]
    line = ocr[index]
    if not (re.search(r"如[上下左右]?图|见[上下左右]?图|图[中上示]|据图", line)
            and re.search(r"[?？]|求|证明|试问|判断|例\s*\d", line)):
        return None
    lines = [line]
    for note in ocr[index+1:index+6]:
        if re.match(r"\s*(?:[（(]?\d{1,2}[）)．、]|[0-9]{1,2}\.(?!\d)|例\s*\d)", note) or re.search(r"[?？]", note):
            break
        lines.append(note)
    evidence = "\n".join(lines)
    labels = {m.strip() for m in re.findall(r"\$([^$\n]{1,40})\$", evidence.replace(r"\(", "$").replace(r"\)", "$"))}
    if len(labels) < 2 and not re.search(r"[\w})]\s*(?:[<>=≤≥]|\\leq?|\\geq?)\s*[\w{(]", evidence):
        return None
    # 不再把原特写中的局部描述当作整幅图的图题，也不把 OCR 中的答案转写为图注。
    subject = re.match(r"^(?:\d+[.．、]\s*)?([一-鿿A-Za-z0-9、]{2,18}的[一-鿿]{1,9})(?:如|见)[上下左右]?图", line)
    return subject[1]+"及课件标注。" if subject else "题图及课件标注。"


def question_context(board, box, caption, anchor, ocr, neighbors=()):
    """题图被裁成局部时取回跨过切口的单个连通图及相邻标签，空白行分隔其他题目。"""
    if (not caption or not ocr or neighbors or min(board.shape[:2]) < 480
            or re.search(r"照片|实物|封面|肖像|摄影|风景", caption)):
        return None
    title = _question_title(anchor, ocr)
    if not title:
        return None
    H,W = board.shape[:2]
    x1,y1,x2,y2 = box
    w,h = x2-x1,y2-y1
    if not (0 <= x1 < x2 <= W and 0 <= y1 < y2 <= H and min(w,h) >= 100):
        return None
    # 最暗通道同时保留浅色底上的彩色批注框和细轴线。
    gray = board.min(axis=2)
    sample = gray[::5,::5]
    paper = float(np.median(sample))
    if paper < 205 or np.mean(np.abs(sample.astype(float)-paper) < 10) < .55:
        return None
    mask = (gray < paper-35).astype(np.uint8)
    for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,a,b = cv2.boundingRect(c)
        right, end = x+a, y+b
        if not (.35*W < a < .96*W and .15*H < b < .65*H
                and (a > 1.35*w or b > 1.35*h)
                and min(right,x2)-max(x,x1) > .75*w and min(end,y2)-max(y,y1) > .75*h):
            continue
        # 四边至少一处确有断笔。仅凭外围矩形包围特写不足以证明是同一幅图。
        cut = np.zeros((h,w), np.uint8)
        cv2.drawContours(cut, [c], 0, 1, 1, offset=(-x1,-y1))
        if not (cut[0].any() or cut[-1].any() or cut[:,0].any() or cut[:,-1].any()):
            continue
        top, bottom = min(y,y1), max(end,y2)
        body = mask[y:end,x:right]
        # 与整宽的相邻标题条或分隔条粘连时不向该行延伸。
        if (top < 2 or bottom+2 > H or mask[top-2:top].any() or mask[bottom:bottom+2].any()
                or body.mean() > .75 or body[:b//25].mean() > .9 or body[-(b//25):].mean() > .9):
            continue
        cols = np.flatnonzero(mask[top:bottom].any(axis=0))
        left, last = int(cols[0]), int(cols[-1])+1
        if x-left > .12*a or last-right > .12*a:
            continue
        rect = [max(0,min(left-5,x1)),top-1,min(W,max(last+5,x2)),bottom+1]
        return rect, title
    return None


def _cut_table_bottom(board, box, caption, ocr):
    """仅末行被横切时补全原表。行数需同时由图注、原页文字和完整网格确认。"""
    counts = re.compile(r"(?<![\d.])([4-9]|1\d|20)\s*[排行层]")
    stated = set(counts.findall(caption))
    if len(stated) != 1 or stated != set(counts.findall("\n".join(ocr))):
        return None
    count = int(next(iter(stated)))
    x, y, right, bottom = box
    w, h = right-x, bottom-y
    height, width = board.shape[:2]
    if not (0 <= x < right <= width and 0 <= y < bottom <= height and min(w, h) >= 220):
        return None
    gray = cv2.cvtColor(board[y:bottom+h//4, x:right], cv2.COLOR_BGR2GRAY)
    ink = gray < 125
    rules = ink.mean(axis=1) >= .85
    runs = np.flatnonzero(np.diff(np.r_[False, rules, False])).reshape(-1, 2)
    if len(runs) != count+1 or not runs[-2,1] < h < runs[-1,0]:
        return None
    spacing = np.diff(runs.mean(axis=1))
    step = np.median(spacing)
    if (step < 16 or np.max(abs(spacing-step)) > .08*step
            or np.max(runs[:,1]-runs[:,0]) > .15*step or runs[0,0] > .2*h):
        return None
    # 两侧表框必须连续跨过切口，外面还要有留白，防止并入下一组或旁边的正文。
    end = int(runs[-1,1])
    sides = np.flatnonzero(ink[runs[0,0]:end].mean(axis=0) > .96)
    if not len(sides) or sides[0] > .08*w or sides[-1] < .92*w:
        return None
    pad = _gutter(gray[end:end+max(8, int(.3*step))] < 200)
    # 表框交点的抗锯齿可能多出一两个像素。
    if pad and not (ink[h:end+pad, :max(0, sides[0]-2)].any()
                    or ink[h:end+pad, sides[-1]+3:].any()):
        return [x, y, right, y+end+pad]


def _cut_vector_label(board, box, caption, ocr, neighbors):
    """图中两个矢量与同页等式相符，侧边切过带矢量箭头的孤立字母时补齐。"""
    def vectors(text):
        return set(re.findall(r"\\vec\s*\{([A-Za-z])\}", text))

    visible = vectors(caption)
    if (len(visible) < 2 or not any("=" in row and visible < (terms := vectors(row))
                                    and len(terms-visible) == 1 for row in ocr)):
        return None
    x, y, right, bottom = box
    w, h = right-x, bottom-y
    height, width = board.shape[:2]
    if not (0 <= x < right <= width and 0 <= y < bottom <= height and min(w,h) >= 180):
        return None
    found = []
    for flip, room in ((False, x), (True, width-right)):
        pad = min(room, w//4)
        if pad < 15:
            continue
        strip = (board[y:bottom, right-w//4:right+pad][:, ::-1] if flip
                 else board[y:bottom, x-pad:x+w//4])
        gray = cv2.cvtColor(strip, cv2.COLOR_BGR2GRAY)
        if (gray[:,pad] < 165).sum() < 4 or (gray > 205).mean() < .8:
            continue
        _, ids, stats, _ = cv2.connectedComponentsWithStats((gray < 165).astype(np.uint8))
        shapes = stats[1:].tolist()
        for k, (u,v,a,b,_) in enumerate(shapes, 1):
            if not (6 <= u < pad-3 and pad+2 < u+a < gray.shape[1]-1 and .04*h < b < .18*h
                    and .5*b < a < 1.9*b and 5 < v < h-b-4):
                continue
            arrows = [j for j,(l,t,s,d,_) in enumerate(shapes, 1)
                      if u <= l and l+s <= u+a and t >= 3 and 0 < v-t-d < .35*b
                      and .25*a < s < a and 2*d < s < 8*d and d < .32*b]
            if len(arrows) != 1:
                continue
            # 扩出来的条带只允许这个字母和上标箭头，不能卷入旁边正文或另一幅图。
            if not set(np.unique(ids[:,u-6:pad])) <= {0,k,arrows[0]}:
                continue
            delta = pad-u+6
            lo, hi = (right,right+delta) if flip else (x-delta,x)
            if not any(l < hi and r > lo and t < bottom and btm > y for l,t,r,btm in neighbors):
                found.append([x if flip else lo, y, hi if flip else right, bottom])
    return found[0] if len(found) == 1 else None


def _paired_flow_panel(board, box, caption, ocr, neighbors):
    """两种介质的并排示意图。须同时找到截断的双标题、中央色块及两侧独立流向标记。"""
    if not re.search(r"界面|边界|接触|介质|相邻", caption):
        return None
    labels = re.findall(r"(?<![A-Za-z\\])([A-Za-z]{3,15})\s+([A-Z])(?![a-zA-Z])", caption)
    if len(labels) != 2 or labels[0][0] != labels[1][0] or labels[0][1] == labels[1][1]:
        return None
    title = " ".join(" ".join(label) for label in labels)
    if sum(" ".join(line.split()) == title for line in ocr) != 1:
        return None
    x,y,r,b = box
    height,width = board.shape[:2]
    w,h = r-x,b-y
    if not (0 < x < r <= width and .1*height < y < b < .9*height
            and .12*width < w < .42*width and min(w,h) >= 180):
        return None
    gray = cv2.cvtColor(board,cv2.COLOR_BGR2GRAY)
    paper = np.median(gray[::6,::6])
    if paper < 210:
        return None
    ink = gray < paper-15

    def spans(mask, gap=1):
        u = np.flatnonzero(mask)
        return [(int(v[0]),int(v[-1])+1) for v in np.split(u,np.flatnonzero(np.diff(u)>gap)+1) if v.size]

    bands = spans(ink[:,x:r].any(axis=1))
    cap = next((i for i,(a,z) in enumerate(bands) if a < y < z), None)
    if cap is None or cap+1 >= len(bands):
        return None
    top,base = bands[cap]
    body,bottom = bands[cap+1]
    if not (top >= 7 and .03*h < base-top < .16*h and 0 < body-base < .08*h
            and body < y+.22*h and b-.14*h < bottom <= b-5):
        return None
    words = spans(ink[top:base,x:r].any(axis=0), max(6,w//24))
    if len(words)!=2 or not (words[0][0] > 0 and words[0][1] < .47*w
                             and words[1][0] > .5*w and words[1][1] < w):
        return None
    columns = spans(ink[top:b].any(axis=0))
    cores = [i for i,(a,z) in enumerate(columns) if a < x+.1*w and z > r-.23*w]
    if len(cores) != 1 or cores[0] in (0,len(columns)-1):
        return None
    idx = cores[0]
    (left,lend),(mid,mend),(right,finish) = columns[idx-1:idx+2]
    if not (left >= 8 and finish+8 < width and .2*w < x-left < .6*w
            and .1*w < finish-r < .5*w and 0 < mid-lend < .09*w and 0 < right-mend < .09*w
            and right <= r and x <= mid+5 and ink[body:bottom,mid:mend].mean() > .62):
        return None
    for a,z in ((left,lend),(right,finish)):
        part = board[top:b,a:z]
        color = (np.ptp(part,axis=2)>50)
        ys = np.flatnonzero(color.any(axis=1))
        if (not .2*w < z-a < .58*w or color.mean()<.06 or not .15*h<ys[0]<ys[-1]<.8*h
                or np.any(ink[top:base,a:z])):
            return None
    if (ink[top-7:top,left-7:finish+7].any() or ink[b-5:b,left-7:finish+7].any()
            or ink[top:b,left-7:left].any() or ink[top:b,finish:finish+7].any()):
        return None
    rect = [left-6,top-6,finish+6,b]
    if any(a<rect[2] and c>rect[0] and t<rect[3] and z>rect[1] for a,t,c,z in neighbors):
        return None
    return rect


def _paired_picture_labels(board, box, caption, ocr):
    """2×2 示意图两侧的短标题须有整页文字佐证，且两排边界一致、上下有留白。"""
    if not re.search("示意图|关系图|对照图|概念图|结构图",caption):
        return
    labels = set(row.strip() for row in ocr if re.fullmatch(r"[一-鿿]{2,8}",row.strip()) and row.strip() in caption)
    labels = {s for s in labels if not any(s!=t and s in t for t in labels)}
    if len(labels)<4:
        return
    x,y,r,b = box
    h,w = board.shape[:2]
    if not (0<=x<r<=w and 5<=y<b<=h-5 and .53*w<r-x<.86*w and .42*h<b-y<.83*h):
        return
    gray = cv2.cvtColor(board[y:b],cv2.COLOR_BGR2GRAY)
    paper = float(np.percentile(gray[::6,::6],80))
    ink = np.abs(gray.astype(np.int16)-paper)>9
    if paper<205 or ink[:5,8:-8].any() or ink[-5:,8:-8].any():
        return
    def bands(active, size):
        a = np.flatnonzero(active)
        return [(int(v[0]),int(v[-1])+1) for v in np.split(a,np.flatnonzero(np.diff(a)>.015*size)+1)
                if len(v)>.16*size]
    rows = bands(ink.mean(axis=1)>.42,b-y)
    if (len(rows)!=2 or rows[0][0]>.09*(b-y) or rows[1][1]<.91*(b-y)
            or not .05*(b-y)<rows[1][0]-rows[0][1]<.24*(b-y)):
        return
    pairs = [bands(ink[a:z].mean(axis=0)>.61,w) for a,z in rows]
    if any(len(pair)!=2 for pair in pairs):
        return
    (l,p),(q,end) = pairs[0]
    if (not .04*w<q-p<.19*w or abs((p-l)-(end-q))>.045*w
            or any(abs(s-t)>.025*w for i,j in zip(*pairs) for s,t in zip(i,j))):
        return
    left = min(row[0][0] for row in pairs)
    right = max(row[1][1] for row in pairs)
    if (not ((l+.1*(p-l)<x<p-.1*(p-l) and abs(r-right)<.04*w)
             or (q+.1*(end-q)<r<end-.1*(end-q) and abs(x-left)<.04*w))
            or not 8<=left<right<=w-8 or ink[:,left-8:left].any() or ink[:,right:right+8].any()):
        return
    return [min(x,left-7),y,max(r,right+7),b]


def _plot_scale(mask, box, contours, clipped):
    """检测上边界切过“基数和上标”的网格图，补齐倍率、外框、末刻度及坐标标签。"""
    x,y,r,b = box
    w,h = r-x,b-y
    H,W = mask.shape
    frames = [(u,v,a,d) for (u,v,a,d),c in contours
              if x<u<x+.24*w and y<v<y+.20*h and .75*w<a<1.06*w and .48*h<d<.84*h
              and abs(u+a-r)<.08*w and v+d<b and cv2.contourArea(c)>.93*a*d]
    if len(frames)!=1:
        return
    u,v,a,d = frames[0]
    plot = mask[v:v+d,u:u+a]
    def rules(density):
        runs = np.flatnonzero(np.diff(np.r_[False,density>.5,False])).reshape(-1,2)
        return len(runs) if all(end-start<.06*len(density) for start,end in runs) else 0
    if plot.mean()>.28 or rules(plot.mean(axis=0))<4 or rules(plot.mean(axis=1))<3:
        return
    marks = [cv2.boundingRect(c) for c in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]]
    above = sorted((l,t,s,z) for l,t,s,z in marks if u<=l<u+.22*a and v-.24*d<t<t+z<v and s>2 and z>3)
    if (not 3<=len(above)<=7 or above[0][0]>u+.06*a
            or not any(t<y<t+z for l,t,s,z in above)
            or any(q[0]-p[0]-p[2]>.06*d for p,q in zip(above,above[1:]))):
        return
    # 确实有提升的小字，不能把相邻标题误当作倍率。
    _,t,_,z = above[-1]
    if sum(t<k and t+z<k+size-.02*d and z<size for _,k,_,size in above[:-1])<2:
        return
    top = min(p[1] for p in above)-5
    left, right, bottom = x, max(r,u+a+round(.05*d)), b
    for l,t,s,z in marks:
        if x-.05*d<=l<=x+2 and v<t<v+d and s<.17*d:
            left = min(left,l-5)
        if u+.27*a<l<u+.73*a and t<=b<=t+z<b+.06*d and z<.18*d:
            bottom = max(bottom,t+z+5)
    if not (0<=left<=x and 0<=top<y and right<=W and bottom<=H and (right-left)*(bottom-top)<1.24*w*h):
        return
    # 只清掉扩框时切穿、仍与框外相连的角落残笔。不得抹除完整符号、轴线或倍率。
    cuts = []
    for l,t,s,z in marks:
        if l>=right or t>=bottom or l+s<=left or t+z<=top:
            continue
        if left<=l and top<=t and l+s<=right and t+z<=bottom:
            if ((t+z<=y and (l,t,s,z) not in above)
                    or t>=b or (l>=r and not v<=t<v+1.16*d)):
                return
            continue
        if ((l<left and l+s<u-.06*a and t+z<v+.12*d)
                or (t+z>bottom and t>v+1.2*d and l+s<u+.18*a)):
            cuts.append((l,t,l+s,t+z))
        else:
            return
    # 包围盒不能与其他连通域重叠，否则即使靠边也不动这些笔画。
    if any(x0-1<l+s and l<x3+1 and y0-1<t+z and t<y3+1
           for x0,y0,x3,y3 in cuts for l,t,s,z in marks if (l,t,l+s,t+z) not in cuts):
        return
    if clipped is not None:
        clipped.extend(cuts)
    return [left,top,right,bottom]


def distinct_panel(board, box, caption, neighbors=(), *, clipped=None):
    """修复多栏课件中截断的热源标注、夹入相邻栏的剖面图和坐标轴。
    始终取自原页。邻图、留白和轮廓不支持唯一裁框时，不做猜测。
    """
    if not neighbors or not caption or min(board.shape[:2]) < 600:
        return None
    heat = re.search("低温热源|高温热源", caption) and re.search("做功|吸热|放热", caption)
    section = re.search("剖面|剖视", caption)
    cycle = re.search(r"循环", caption) and re.search(r"p\s*[-−–]\s*V", caption, re.I)
    if not (heat or section or cycle):
        return None
    h,w = board.shape[:2]
    x,y,r,b = box
    if not (0 <= x < r <= w and 0 <= y < b <= h and min(r-x,b-y) > 150):
        return None
    mask = np.uint8(cv2.cvtColor(board,cv2.COLOR_BGR2GRAY) < 180)
    shapes = [cv2.boundingRect(c) for c in cv2.findContours(mask,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]]
    if heat:
        # 竖向能流图：上下两条平行热源框外，横向公式被原框从右侧截断。
        items = [(l,t,a,k) for l,t,a,k in shapes if x<=l<r and y<=t<b and
                 .60*(r-x)<a<1.2*(r-x) and .8*(b-y)<k<1.3*(b-y)]
        if len(items)!=1:
            return None
        l,t,a,k = items[0]
        if l+a>r+5 or t+k>h or not all(mask[v:v+int(.16*k),l:l+a].sum(1).max()>.65*a
                                       for v in [t,t+int(.84*k)]):
            return None
        marks = [(u,v,c,d) for u,v,c,d in shapes if r-.08*a < u < r+.24*a
                 and t<v<t+.5*k and 4<=d<.12*k and c<.15*a and d*c>=45]
        if not marks or not any(u<=r<u+c+2 for u,v,c,d in marks):
            return None
        right = max(u+c for u,v,c,d in marks)
        if (not r+5<right<=w-10 or mask[y:max(b,t+k),right:right+9].any()
                or max(v+d for u,v,c,d in marks)-min(v for u,v,c,d in marks)>.13*k):
            return None
        rect = [max(0,x-6),max(0,y-3),right+7,min(h,max(b+12,t+k+10))]
    else:
        # 两个候选框重叠，检测器把中间栏的杂文同时框进左右两幅独立图。
        if not any(min(r,R)>max(x,X) and min(b,B)-max(y,Y)>.45*(b-y)
                   and ((X>x if section else X<x)) for X,Y,R,B in neighbors):
            return None
        items = [(l,t,a,k) for l,t,a,k in shapes if x<=l and l+a<=r and y<t and t+k<=b
                 and .16*(r-x)<a<.60*(r-x)
                 and ((.76*(b-y)<k and k>1.6*a) if section else (.44*(b-y)<k and a>k))]
        if len(items)!=1:
            return None
        l,t,a,k = items[0]
        if section:
            if (l+a>x+.6*(r-x) or min(t,l,h-t-k,w-l-a)<12 or
                    mask[t-10:t+k+10,l-10:l+a+10].sum()!=mask[t:t+k,l:l+a].sum()):
                return None
            rect = [l-10,t-10,l+a+10,t+k+10]
        else:
            # L 形坐标及内部闭合曲线都存在，连同轴端字母一起保留。
            axes = mask[t:t+k,l:l+a]
            if (l<x+.35*(r-x) or axes[:,:a//8].sum(0).max()<.88*k or
                    axes[-k//8:].sum(1).max()<.88*a or
                    not any(l<u and t<v and u+c<l+a and v+d<t+k and c>.42*a and d>.42*k
                            for u,v,c,d in shapes)):
                return None
            rect = [l-23,t-10,l+a+5,t+k+24]
            if min(rect[0],rect[1],w-rect[2],h-rect[3]) < 0:
                return None
            # 右上方紧挨中文说明，若切线穿字，绝不裁掉轴箭头。
            if mask[t:t+k//2,l+a-5:l+a+5].any():
                # 右边栏多行正文从图形右上方开始，与轴箭头在高度上不相交。
                # 只有在空白隔带分开两者时，剔除边缘字头；绝不截去箭头。
                x0 = l+a-5
                split = t+k//2
                if (clipped is None or mask[t-10:split,x0-16:x0].any()
                        or mask[split-10:split+10,x0:rect[2]].any()
                        or not mask[t:split,rect[2]:rect[2]+10].any()):
                    return None
                clipped.append((x0,t-10,rect[2],split))
    return rect


def context_crop(board, rect, clipped):
    """只处理另存的扩框裁片，原页与原始检测裁片保持原样。"""
    x,y,r,b = rect
    roi = board[y:b,x:r]
    if not clipped:
        return roi
    out = roi.copy()
    paper = np.median(roi[::5,::5],axis=(0,1)).astype(roi.dtype)
    for l,t,u,v in clipped:
        out[max(0,t-y-1):v-y+1,max(0,l-x-1):u-x+1] = paper
    return out


def ppt_context_box(board, box, caption, ocr, neighbors=(), *, clipped=None):
    """课件原框切过图形或公式标签时，从原页补全。无足够证据则沿用裁片。"""
    if not caption or not ocr or min(board.shape[:2]) < 480:
        return None
    if re.search(r"照片|实物|封面|肖像|摄影|风景", caption):
        return None
    if rect := _paired_flow_panel(board,box,caption,ocr,neighbors):
        return rect
    if rect := _cut_vector_label(board, box, caption, ocr, neighbors):
        return rect
    if not neighbors and (rect := _cut_table_bottom(board, box, caption, ocr)):
        return rect
    if not neighbors and (rect := _paired_picture_labels(board,box,caption,ocr)):
        return rect
    chart = re.search(r"曲线|折线|坐标图|line chart", caption, re.I)
    formula = re.search(r"公式|方程|等式", caption)
    diagram = re.search(r"导图|结构图|流程图|概念图|分类示意|信息图|框图", caption)
    group = re.match(r"^\s*([二两三四五六2-6])[幅种个张类组][^。；\n]{0,20}图", caption)
    row_count = _row_count(caption, ocr)
    heading = not neighbors and _diagram_heading(caption, ocr)
    labels = not neighbors and _matching_labels(caption, ocr)
    if not (chart or formula or diagram or group or labels or row_count or heading):
        return None
    page = re.sub(r"[\W_]", "", "".join(ocr)).casefold()
    text = re.sub(r"[\W_]", "", caption).casefold()
    if not any(text[i:i+4] in page for i in range(len(text)-3)):
        return None
    x1, y1, x2, y2 = box
    w, h = x2-x1, y2-y1
    H, W = board.shape[:2]
    if not (0 <= x1 < x2 <= W and 0 <= y1 < y2 <= H and min(w,h) >= 220):
        return None
    gray = cv2.cvtColor(board, cv2.COLOR_BGR2GRAY)
    region = gray[y1:y2:4, x1:x2:4]
    # 密集分组图和大色块的裁片中位数常是图形颜色，以整页浅底估计背景。
    if row_count or heading:
        paper = float(np.median(gray[::5, ::5]))
        if paper >= 205:
            dark = (gray < paper-45).astype(np.uint8)
            shapes = [(rect,c) for c in cv2.findContours(dark, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
                      if (rect := cv2.boundingRect(c))[2] >= .08*w]
            rect = (_separate_row(dark, shapes, box, row_count, neighbors) if row_count
                    else _paired_ends(dark, shapes, box))
            if rect:
                return rect
    bg = float(np.median(region))
    if bg < 205 or np.mean(np.abs(region.astype(float)-bg) < 10) < .65:
        return None
    mask = (gray < bg-45).astype(np.uint8)
    contours = [(rect, c) for c in cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
                if (rect := cv2.boundingRect(c))[2] >= min(w, W)*.08]
    equations = sum(s.count("=")+s.count("＝") for s in ocr)
    if (formula or diagram) and equations >= 3 and _formula_tree(mask, contours, box, neighbors):
        return [0, 0, W, H]
    if group:
        count = int(group[1].translate(str.maketrans("二两三四五六", "223456")))
        rect = _framed_row(mask, contours, box, count, neighbors)
        if rect:
            return rect
    if neighbors:
        return None
    if labels and mask[y2-1, x1:x2].any():
        rect = _row_label_bottom(mask, contours, box)
        if rect:
            return rect
    if formula and equations >= 2 and x1 > w//12:
        # 至少两行短标注被左边界切过，向左找到留白即止，避免卷入相邻正文。
        cut = mask[y1:y2, x1-1:x1+2].any(axis=1)
        runs = np.diff(np.flatnonzero(np.diff(np.r_[False, cut, False])))[::2]
        if len(runs) >= 2 and max(runs) < .07*h and cut.mean() < .22:
            dx = _gutter(mask[y1:y2, x1-w//12:x1].T[::-1])
            if dx > 4:
                return [x1-dx, y1, x2, y2]
    if not chart:
        return None
    if rect := _plot_scale(mask,box,contours,clipped):
        return rect
    # 图框须完整落在裁片内。仅恢复被下缘切过的横轴标题及误擦的刻度。
    plots = [(x,y,a,b) for (x,y,a,b),c in contours
             if x1 <= x < x+a <= x2 and y1 <= y < y+b <= y2 and a > .55*w
             and b > .45*h and cv2.contourArea(c) > .9*a*b]
    if not plots:
        return _open_axis_labels(mask, box)
    if len(plots) != 1:
        return None
    x, y, a, b = plots[0]
    if .65*h < y+b-y1 < .96*h and mask[y2-1, x:x+a].any():
        dy = _gutter(mask[y2:y2+h//12, x1:x2])
        if dy > 4:
            return [x1, y1, x2, y2+dy]
    # 相邻坐标图的纵轴和一段横轴已经落在框内。两轴共用一处直角且
    # 和主图同一行时，补齐剩余曲线和轴标签，不跨入其他版块。
    for (u, v, s, t), _ in contours:
        if not (x+a < u < x2-.05*w and u-x-a < .08*w and x2+.15*w < u+s
                and .4*a < s < 1.2*a and y <= v and v+t <= y+b and .5*b < t):
            continue
        other = mask[v:v+t, u:u+s]
        if (other.mean() > .32 or other[:10].max(axis=0).mean() > .3
                or other[:, -10:].max(axis=1).mean() > .3
                or other[:, :10].max(axis=1).mean() < .92 or other[-10:].max(axis=0).mean() < .92
                or not other[-10:, x2-u-1:x2-u+1].any()):
            continue
        right = min(W, u+s+max(6, s//28))
        dy = _gutter(mask[y2:y2+h//9, x:right]) if mask[y2-1, x:right].any() else 0
        return [x1, y1, right, y2+dy]
    return None


def _side_sentence(img, labels, stats):
    """以边缘向内为正方向，须依次有断笔、完整方块字、低位空心句号。"""
    h, w = labels.shape
    for cid in np.unique(labels[:, 0]):
        if not cid:
            continue
        x, y, a, b, _ = map(int, stats[cid])
        if not (20 <= b <= min(.11*h, .08*w) and a <= .25*b and b < y < h-2*b):
            continue
        region = labels[y-b//2:y+b+b//2, :min(w//5, 3*b)]
        runs = np.flatnonzero(np.diff(np.r_[False, region.any(axis=0), False]))
        if len(runs) < 6:
            continue
        _, cut, start, end, dot, stop = runs[:6]
        if not (cut == a and 2 <= start-cut <= .4*b and .8*b <= end-start <= 1.4*b
                and 2 <= dot-end <= .4*b and stop <= .16*w
                and (runs[6] if len(runs)>6 else region.shape[1])-stop >= .45*b):
            continue
        group = region[:, :stop]
        glyph = group[:, start:end] > 0
        rows = np.flatnonzero(glyph.any(axis=1))
        if not (.8*b <= rows[-1]-rows[0]+1 <= 1.4*b and rows[0] >= b//5
                and rows[-1] < len(group)-b//5 and .15 < glyph[rows].mean() < .55
                and np.count_nonzero(np.diff(glyph, axis=0), axis=0).max() >= 8):
            continue
        ring = group[:, dot:stop] > 0
        ys = np.flatnonzero(ring.any(axis=1))
        ring = ring[ys[0]:ys[-1]+1]
        dh, dw = ring.shape
        if not (.16*b <= dh <= .36*b and .8*dh <= dw <= 1.25*dh
                and 0 <= rows[-1]-ys[-1] <= .22*b and not ring[dh//2,dw//2]
                and len(cv2.findContours(ring.astype(np.uint8), cv2.RETR_LIST,
                                         cv2.CHAIN_APPROX_SIMPLE)[0]) == 2):
            continue
        # 仅擦浅底黑字，保留彩色坐标、标记和纹理背景。
        patch = img[y-b//2:y+b+b//2, :stop]
        if ((img.ndim == 3 and np.ptp(patch[group>0, :3], axis=1).max() > 22)
                or np.percentile(patch[group==0], 5) < 190):
            continue
        yield from np.unique(group[group>0]).tolist()


def clean_ppt_edge_text(img: np.ndarray) -> tuple[np.ndarray, int]:
    """返回 (处理后图像, 擦除的孤立残字连通域个数)。未命中时原样返回且 0 修改。"""
    if img is None or img.size == 0 or img.ndim < 2:
        return img, 0
    h, w = img.shape[:2]
    if h < 40 or w < 40:
        return img, 0
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    bg_val = float(np.percentile(gray, 85))
    if bg_val < 180.0:
        return img, 0

    # 二值化提取暗色前景（比浅底暗至少 40 灰度级）
    dark = (gray < bg_val - 40.0).astype(np.uint8)
    # 轻微闭运算连接同一汉字内部极近断点，但不把字符和主图连起来
    num_labels, labels, stats, _ = cv2.connectedComponentsWithStats(dark, connectivity=8)
    if num_labels <= 1:
        return img, 0

    max_bh = max(8, int(round(h * 0.11)))
    max_bw = max(12, int(round(w * 0.18)))
    max_area = int(round(h * w * 0.012))

    top_ids: list[int] = []
    bot_ids: list[int] = []
    for cid in range(1, num_labels):
        x, y, bw, bh, area = (int(stats[cid, i]) for i in range(5))
        if area < 6 or area > max_area:
            continue
        if bh > max_bh or bw > max_bw:
            continue
        if y <= 1:
            top_ids.append(cid)
        elif y + bh >= h - 1:
            bot_ids.append(cid)

    erase_ids = list(_side_sentence(img, labels, stats))
    erase_ids.extend(_side_sentence(img[:, ::-1], labels[:, ::-1], stats))
    for edge_ids, is_top in ((top_ids, True), (bot_ids, False)):
        if len(edge_ids) < 2:
            continue
        erase_ids.extend(edge_ids)
        # 同行带内的小笔画碎片（如“态”字下方不接触 y=0 的心字底两点）一并清除
        xs = [int(stats[c, 0]) for c in edge_ids]
        xe = [int(stats[c, 0]) + int(stats[c, 2]) for c in edge_ids]
        x_lo, x_hi = min(xs) - 12, max(xe) + 12
        for cid in range(1, num_labels):
            if cid in erase_ids:
                continue
            x, y, bw, bh, area = (int(stats[cid, i]) for i in range(5))
            if area < 4 or area > max_area // 2 or bw > max_bw or bh > max_bh:
                continue
            if x + bw < x_lo or x > x_hi:
                continue
            if is_top and (y + bh) <= max_bh:
                erase_ids.append(cid)
            elif (not is_top) and y >= h - max_bh:
                erase_ids.append(cid)
    if not erase_ids:
        return img, 0

    mask = np.isin(labels, erase_ids).astype(np.uint8)
    # 1px 外扩清掉抗锯齿灰边
    mask = cv2.dilate(mask, np.ones((3, 3), np.uint8), iterations=1)

    out = img.copy()
    bg_pixels = img[dark == 0]
    if bg_pixels.size > 0:
        fill = np.median(bg_pixels, axis=0).astype(img.dtype)
        out[mask > 0] = fill
    return out, len(erase_ids)
