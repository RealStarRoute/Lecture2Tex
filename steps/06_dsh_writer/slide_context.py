"""仅在同页 OCR 和图形结构同时支持时，补全被裁掉的公式分支或坐标图组。"""
import json
from importlib import import_module
from pathlib import Path
import re


_MAP = re.compile(r"导图|结构图|流程图|框图|概念图|分类示意|信息图|mind\s*map|flow\s*chart", re.I)


def _plain(value):
    return re.sub(r"[\W_]", "", str(value or "")).casefold()


def _clean_panel_edges(gray, rect, caption):
    """仅沿干净分隔带排除越界的邻列、下面一行算式和邻图。"""
    import numpy as np
    x,y,r,b = rect
    h,w = b-y,r-x
    if min(h,w) < 180 or np.median(gray[y:b:6,x:r:6]) < 214:
        return
    ink = gray < 195
    mask = ink[y:b,x:r]

    def runs(line):
        return np.flatnonzero(np.diff(np.r_[False,line,False])).reshape(-1,2).tolist()

    if '坐标轴' in caption and '惯性系' in caption:
        # 两条纵轴与共同的横轴确认主图。说明栏可能一路延伸到横轴右下角。
        axes = runs(mask.sum(axis=0) > .48*h)
        lines = runs(mask.sum(axis=1) > .52*w)
        if len(axes)!=2 or len(lines)!=1 or not .62*h < lines[0][0] < .85*h:
            return
        k = sum(lines[0])//2
        a,c = (sum(axis)//2 for axis in axes)
        if not (.05*w<a<c<.48*w and mask[k,a:c].mean()>.94):
            return
        # 右端不是单个轴名而是多个分行的变换关系。按上、下分隔带取回整行图文。
        if len([u for u,v in runs(ink[y:b,r-35:].any(axis=1)) if v-u>.04*h])<3:
            return
        edges = runs(~ink.any(axis=1))
        top = [j-7 for i,j in edges if j-i>=14 and y-.09*h<j<y+.1*h]
        low = [i+7 for i,j in edges if j-i>=14 and b-.04*h<i<b+.1*h]
        if not top or not low:
            return
        top,bottom = min(top),max(low)
        cols = np.flatnonzero(ink[top:bottom].any(axis=0))
        if len(cols) and x-.04*w<cols[0] and r+.22*w<cols[-1]<gray.shape[1]-10:
            return max(0, int(cols[0])-9),top,int(cols[-1])+10,bottom

    if re.search('弹簧|车内|平动加速',caption) and b+10<len(ink):
        rows = mask.any(axis=1)
        bands = runs(rows)
        # 下一行公式只伸进了少量笔画，且有独立的横向空隙。
        if (len(bands)>=2 and bands[-1][1]==h and bands[-1][0]>.96*h
                and bands[-1][0]-bands[-2][1]>.045*h and ink[b:b+8,x:r].any(axis=1).all()
                and mask[bands[-1][0]:].mean()<.065):
            return x,y,x+w,y+bands[-2][1]+(bands[-1][0]-bands[-2][1])//2
    if re.search('地心系|日心系|轨道',caption) and x>10:
        # 另一子图的地平线从左延伸进来，圆轨道与它有独立的纵向留白。
        for i,j in runs(~mask.any(axis=0)):
            if .02*w<i<.12*w and j-i>.03*w and j<.19*w and mask[:,:i].any(axis=1).sum()<.1*h:
                if ink[y:b,x-6:x+1].all(axis=1).any():
                    return x+(i+j)//2,y,r,b
    return


def _corner_gutter(frame, rect, caption):
    """图轴必须延伸到页边时，仅沿贯通的 L 形空隙裁掉邻行残字。"""
    import cv2
    import numpy as np
    x,y,r,b = rect
    view = frame[y:b,x:r]
    h,w = view.shape[:2]
    if min(h,w)<220:
        return
    mask = view.min(axis=2) < 215
    if '半圆' in caption and '坐标' in caption:
        # 左下角越界算式与 y 轴之间必须存在整条净空，且两轴在图内相交。
        vx = int(mask.sum(axis=0).argmax())
        hy = int(mask.sum(axis=1).argmax())
        if not (.15*w<vx<.42*w and .33*h<hy<.67*h
                and mask[:,vx].mean()>.7 and mask[hy].mean()>.7):
            return
        strip = mask[::-1]
        height,width = round(.18*h),round(.9*vx)
        if not strip[:height,0].any() or not strip[:3,:width].any():
            return
        bottom = True
    elif '列车' in caption and '加速度' in caption and w>3*h:
        strip = mask
        height,width = round(.13*h),round(.18*w)
        if not (strip[0,:width].any() and strip[:height,w//2:].any()
                and y>=4 and (frame[y-4:y,x:x+width].min(axis=2)<215).any(axis=1).all()):
            return
        bottom = False
    else:
        return
    if (strip[height-5:height+5,:width+5].any() or strip[:height+5,width-5:width+5].any()
            or strip[:height,:width].mean()>.34):
        return
    rgba = cv2.cvtColor(view,cv2.COLOR_BGR2BGRA)
    edge = slice(-height,None) if bottom else slice(0,height)
    # 纯色课件保留原底色，避免透明角在白纸上变成白块。
    rim = np.vstack((view[edge,width:width+4].reshape(-1,3),
                     (view[-height-4:-height,:width] if bottom else view[height:height+4,:width]).reshape(-1,3)))
    if np.ptp(rim,axis=0).max() <= 5:
        rgba[edge,:width,:3] = np.median(rim,axis=0)
    else:
        rgba[edge,:width,3] = 0
    return rgba


def _label_bounds(gray, rect, caption):
    """只认投影与轴端对齐、四周有白边的短标签，不按固定距离盲目外扩。"""
    import numpy as np
    x, y, r, b = rect
    h, w = b-y, r-x
    H, W = gray.shape
    panel = gray[y:b, x:r]
    if min(h, w) < 140 or np.median(panel[::5, ::5]) < 211:
        return
    ink = gray < 192
    mask = ink[y:b,x:r]
    if '晶格' in caption:
        # 独立晶格子图下方常有通往另一张能级图的引线。保留所有圆和文字。
        rows = ink[y:min(H,b+4),x:r].sum(axis=1)
        if len(rows) < h+4 or not np.all((rows[-8:] > 0) & (rows[-8:] < .025*w)):
            return
        empty = np.flatnonzero(rows[:h] == 0)
        if len(empty) < 5 or not np.all(np.diff(empty[-5:]) == 1):
            return
        end = int(empty[-1])+1
        if (end > .70*h and (rows[end:] <= .025*w).all()
                and (rows[:end] >= .04*w).sum() > .35*h):
            return x,y,r,y+end-2
        return
    if not re.search('曲线|坐标|球壳|速度空间|函数图',caption):
        return
    cols, rows = mask.sum(axis=0), mask.sum(axis=1)
    vx, hy = int(cols.argmax()), int(rows.argmax())
    if cols[vx] < .43*h or rows[hy] < .40*w:
        return

    def isolated(strip, center, span, length):
        # strip 始终从现有裁框向外。窄、短、居中，且远侧和两侧无截断。
        indices = np.flatnonzero(strip.any(axis=1))
        if not len(indices) or indices[0] > .055*length:
            return 0
        stop = int(indices[-1])+1
        lo = np.flatnonzero(strip.any(axis=0))
        if (stop+6 <= len(strip) and .018*length <= stop-indices[0] <= .13*length
                and 4 <= lo[0] and lo[-1]+5 < span and .014*span <= lo[-1]-lo[0] <= .24*span
                and abs((lo[0]+lo[-1])/2-center) < .062*span):
            return stop+5
        return 0

    top = right = bottom = 0
    if vx < .27*w and hy > .68*h:
        if mask[:round(.05*h),vx].any():
            top = isolated(ink[max(0,y-round(.19*h)):y,x:r][::-1],vx,w,h)
        if mask[hy,-round(.05*w):].any():
            right = isolated(ink[y:b,r:r+round(.16*w)].T,hy,h,w)
    # 斜向轴下端的下标可能只有一半，沿原字形找第一处净空。
    if b < H and mask[-1].any() and '球壳' in caption:
        lower = ink[b:b+round(.07*h),x:r]
        clear = np.flatnonzero(~lower.any(axis=1))
        if len(clear) >= 6 and 0 < clear[0] and clear[5] == clear[0]+5:
            strokes = np.flatnonzero(ink[b-1:b+clear[0],x:r].any(axis=0))
            if strokes[-1]-strokes[0] < .12*w and 0 < strokes[0] and strokes[-1] < w-1:
                bottom = int(clear[0])+4
    if top or right or bottom:
        if right and (ink[y-top:y,r:r+right].any() or ink[b:b+bottom,r:r+right].any()):
            return
        return x,y-top,r+right,b+bottom


def _merge_inset(tex, records):
    """相邻的局部照片和全景若取自同一课件，且照片完整包含于全景，则只排全景。"""
    from slide_variants import _ART
    from figure_numbering import renumber_and_sync_figures
    import numpy as np
    import cv2
    if len(records)<2 or re.search(r"\\\w*ref\*?\{fig:|(?<!\{)图\s*[一二三四五六七八九十\d]|参见图",tex):
        return tex
    matches = list(_ART.finditer(tex))
    for left,right in zip(matches,matches[1:]):
        if left['file'] not in records or right['file'] not in records:
            continue
        source,a,partial = records[left['file']]
        other,full,_ = records[right['file']]
        if source!=other or not partial or int(right['n'])!=int(left['n'])+1:
            continue
        x,y,r,b = a
        u,v,s,t = full
        if not (s-u>1.5*(r-x) and v<=y and b<=t and u<=x+.20*(r-x) and r<=s):
            continue
        between = tex[left.end():right.start()]
        if len(between)>330 or re.search(r"图|\\(?:\w*section|begin|end|includegraphics)",between):
            continue
        # 仅当被截断的局部确有大块照片，且整张照片在下一张图内时，合并图注。
        image = cv2.imdecode(np.fromfile(source,np.uint8),cv2.IMREAD_GRAYSCALE)
        if image is None:
            continue
        inset = image[y:b,x:r] < 197
        rows = np.flatnonzero(inset.mean(axis=1)>.5)
        cols = np.flatnonzero(inset.mean(axis=0)>.55)
        if len(rows)<.4*(b-y) or len(cols)<.4*(r-x):
            continue
        # 矩形内需连续，排除仅有几个大字或稀疏边框的误判。
        px,py = int(np.median(cols)), int(np.median(rows))
        if not (x+px-.23*(r-x)>u and inset[py-30:py+30,px-30:px+30].mean()>.8):
            continue
        box = cv2.connectedComponentsWithStats(inset.astype('uint8'))[2][1:]
        big = [z for z in box if z[4]>.16*inset.size]
        if len(big)!=1:
            continue
        i,j,w,h,_ = big[0]
        if not (u<x+i<x+i+w<s and v<y+j<y+j+h<t and i+w<r-x and j+h<b-y):
            continue
        caption = left['caption'].rstrip('。')+"；"+right['caption']
        fig = right[0].replace(right['caption'],caption,1).replace(
            right['stamp'],left['stamp']+" "+right['stamp'],1)
        return renumber_and_sync_figures(tex[:left.start()]+fig+between+tex[right.end():])
    return tex


def _split_plot_panel(full, left, seam, right, top, bottom):
    """Require one closed, coloured plot crossing the seam on a bounded dark panel."""
    import cv2
    import numpy as np
    gray = cv2.cvtColor(full, cv2.COLOR_BGR2GRAY)
    roi = full[top:bottom, left:right]
    ink = (gray[top:bottom, left:right] > 125) & (np.ptp(roi, axis=2) > 40)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ink.astype("uint8"))
    hits = []
    for idx, (x,y,w,h,_) in enumerate(stats[1:], 1):
        if (w < .55*(right-left) or h < .4*(bottom-top)
                or not top+y+.2*h < seam < top+y+.8*h):
            continue
        mask = labels[y:y+h,x:x+w] == idx
        band = max(4, min(w,h)//30)
        if (min(edge.sum(axis=0).max() for edge in (mask[:,:band], mask[:,-band:])) >= .85*h
                and min(edge.sum(axis=1).max() for edge in (mask[:band], mask[-band:])) >= .85*w):
            hits.append((left+x,top+y,w,h))
    if len(hits) != 1:
        return None
    x,y,w,h = hits[0]
    # Axis lines themselves can break an otherwise dark field. Measure
    # the margins outside the axes, stopping at the first light gutter.
    dark = gray < 100
    side = dark[y:y+h].mean(axis=0) >= .65
    rim = max(2,w//100)
    ls = np.flatnonzero(~side[:x-rim])
    rs = np.flatnonzero(~side[x+w+rim:])
    if not ls.size or not rs.size:
        return None
    l, r = ls[-1]+1, x+w+rim+rs[0]
    if not (l >= left-.3*w and r <= right+.3*w and .04*w < min(x-l,r-x-w)
            and max(x-l,r-x-w) < .4*w):
        return None
    # Stop at an overlaid camera or UI strip even when the rest of that
    # row is black. A full-frame grab could otherwise include bystanders.
    strip = max(3,w//40)
    rows = ((dark[:,l:l+strip].mean(axis=1) > .75)
            & (dark[:,r-strip:r].mean(axis=1) > .75))
    upper, lower = np.flatnonzero(~rows[:y]), np.flatnonzero(~rows[y+h:])
    if not upper.size or not lower.size:
        return None
    t,b = upper[-1]+1,y+h+lower[0]
    if not (top <= t < y-.04*h and y+1.04*h < b <= bottom
            and max(y-t,b-y-h) < .4*h and dark[t:b,l:r].mean() > .75):
        return None
    # An inset may cover a shallow corner above the formula. When a title
    # crosses the cut, keep its source pixels, excluding the inset entirely.
    if np.any(gray[t,l:r] > 145):
        edge = np.flatnonzero(dark[:t,l:l+strip].mean(axis=1) < .75)
        if not edge.size or not top <= edge[-1]+1 < t or t-edge[-1]-1 > .06*h:
            return None
        start = edge[-1]+1
        cap = gray[start:t,l:r]
        foreign = np.flatnonzero((cap > 80).mean(axis=0) > .58)
        if not foreign.size or foreign[0] < .65*(r-l) or cap[0,:foreign[0]].max() > 80:
            return None
        cut = foreign[0]-strip
        if cap[:,cut:foreign[0]].max() > 80:
            return None
        view = cv2.cvtColor(full[start:b,l:r], cv2.COLOR_BGR2BGRA)
        view[:t-start,cut:] = 0
        return view
    return full[t:b,l:r]


def _cached_plot_panel(pair, refs):
    """No video: allow only exact, nonblank overlap and a complete panel.

    Both crops used equal padding on each side. Subtracting height from
    width removes the padding, yielding the original analysis-to-video scale.
    """
    import numpy as np
    l,t,r,b = pair[0]["rect"]
    h,w = refs[0].shape[:2]
    if r-l == b-t:
        return None
    scale = (w-h)/(r-l-b+t)
    if not .5 <= scale <= 8:
        return None
    pad = (w-scale*(r-l))/2
    offset = scale*(pair[1]["rect"][1]-t)
    if not (0 <= pad <= 8*scale and pad.is_integer() and offset.is_integer()):
        return None
    offset = int(offset)
    if not 3 <= h-offset <= 16*scale:
        return None
    overlap = refs[0][offset:]
    if overlap.std()<15 or not np.array_equal(overlap, refs[1][:h-offset]):
        return None
    full = np.concatenate((refs[0][:offset],refs[1]))
    return _split_plot_panel(full,0,(offset+h)//2,w,0,len(full))


def _recover_split_plot(root, pic, frame, old):
    """Verify two legacy board crops against one frame and extract only a bounded plot."""
    import cv2
    import numpy as np
    if (pic.get("board_mode") != "classroom" or pic.get("figure_source") != "ppt"
            or not re.search("曲线|坐标|函数图", str(pic.get("caption")))):
        return None
    try:
        src = str(pic["source_image"]).replace("\\","/")
        if not re.fullmatch(r"boards/[\w-]+\.png", src):
            return None
        h,w = frame.shape[:2]
        ch,cw = old.shape[:2]
        if not (.65*w <= cw <= w and .35*h <= ch <= h):
            return None
        # Only touch the original crop or its unmodified legacy expansion.
        box = pic["bbox_native"]
        if not (len(box)==4 and all(type(q) is int for q in box)
                and 0 <= box[0] < box[2] <= w and 0 <= box[1] < box[3] <= h):
            return None
        _,_,_,(x,y) = cv2.minMaxLoc(cv2.matchTemplate(frame,old,cv2.TM_CCOEFF_NORMED))
        if (not (x <= box[0] and y <= box[1] and x+cw >= box[2] and y+ch >= box[3])
                or not np.array_equal(frame[y:y+ch,x:x+cw],old)):
            return None
        manifest = json.loads((root/"boards.json").read_bytes())
        pages = manifest["boards"]
        def name(row):
            return row["image"].replace("\\","/")
        source, = [row for row in pages if name(row)==src]
        time = source["t_picked"]
        if not (type(time) in (int,float) and 0 <= time < 86400
                and source["t_start"] <= time <= source["t_done"]):
            return None
        pair = [row for row in pages if row.get("t_picked")==time and row.get("mode")=="classroom"]
        if (len(pair)!=2 or source not in pair or pair[0]["board_id"]==pair[1]["board_id"]
                or name(pair[0])==name(pair[1])
                or any(row.get("cause")!="slide" or row.get("keep") is not True
                       or row["t_start"]!=source["t_start"] or row["t_done"]!=source["t_done"]
                       or not re.fullmatch(r"boards/[\w-]+\.png",name(row))
                       or len(row["rect"])!=4 or not all(type(q) is int for q in row["rect"])
                       for row in pair)):
            return None
        pair.sort(key=lambda row:row["rect"][1])
        l,t,r,b = pair[0]["rect"]
        l2,t2,r2,b2 = pair[1]["rect"]
        if (not (0 <= l == l2 < r == r2 <= 960 and 0 <= t < b <= t2 < b2 <= 540
                 and t2-b <= 6 and b-t == b2-t2 and b-t >= 75)
                or (y+ch!=h if pair[0] is source else y!=0)):
            return None
        refs = []
        for row in pair:
            path = (root/name(row)).resolve()
            if path.parent != root/"boards" or not path.is_file():
                return None
            ref = frame if row is source else cv2.imdecode(np.fromfile(path,np.uint8),1)
            if ref is None or ref.shape!=frame.shape or ref.std()<15:
                return None
            refs.append(ref)
        video = (root/manifest["video"]).resolve()
        if video.parent!=root or video.suffix.lower() not in (".mp4",".mov",".mkv"):
            return None
        if not video.exists():
            return _cached_plot_panel(pair,refs)
        if not video.is_file():
            return None
        cap = cv2.VideoCapture(str(video))
        try:
            if not cap.set(cv2.CAP_PROP_POS_MSEC,time*1000):
                return None
            ok, full = cap.read()
            if not ok:
                return None
        finally:
            cap.release()
        H,W = full.shape[:2]
        if abs(W/H-16/9) > .01:
            return None
        coords = []
        for row, ref in zip(pair,refs):
            x0,y0,x1,y1 = [round(v*W/960) for v in row["rect"]]
            pad = round((w-(x1-x0))/2)
            if not (0 <= pad <= W/120 and abs(h-(y1-y0)-2*pad)<=1
                    and 0 <= x0-pad <= W-w and 0 <= y0-pad <= H-h):
                return None
            u,v = x0-pad,y0-pad
            actual = full[v:v+h,u:u+w]
            if (cv2.absdiff(ref,actual).mean() > 1
                    or cv2.matchTemplate(actual,ref,cv2.TM_CCOEFF_NORMED)[0,0] < .995):
                return None
            coords.append((u,v))
        (a,c),(d,e) = coords
        if a == d and e <= c+h:
            return _split_plot_panel(full,a,(e+c+h)//2,a+w,c,e+h)
    except (OSError, ValueError, TypeError, KeyError, AttributeError, OverflowError, cv2.error):
        pass
    return None


def _stacked_histograms(frame, gray, box, pic, records):
    """右列四幅同轴图被分成两组时，沿净空分组并保留每一幅的编号。"""
    import cv2
    import numpy as np
    if pic.get('board_mode')!='ppt' or '直方图' not in str(pic.get('caption')):
        return
    src = str(pic.get("source_image")).replace("\\","/")
    pair = [s for s in records if isinstance(s,dict) and s.get("figure") is True
            and str(s.get("source_image")).replace("\\","/")==src]
    if len(pair)!=2 or not any(s is pic for s in pair):
        return
    for s in pair:
        bounds = s.get("bbox_native")
        if ("直方图" not in str(s.get("caption")) or not isinstance(bounds,list)
                or len(bounds)!=4 or not all(type(z) is int for z in bounds)):
            return
    pair.sort(key=lambda s:s["bbox_native"][1])
    (a,t,r,b),(c,v,u,d) = [s["bbox_native"] for s in pair]
    H,W = gray.shape
    x = min(a,c)
    if not (.35*W < x < .65*W and max(a,c)-x < .05*W and .9*W < min(r,u)
            and max(r,u)<=W and 0<=t<v<b<d<=H and b-v<.15*H and min(H,W)>=400):
        return
    ink = gray < 192
    column = ink[:,x:]
    if np.median(gray[::6,x::6]) < 212 or column[:,-5:].any():
        return
    # 轴、柱子和折线应连为一体，标号在其右侧并相互对齐。
    stats = cv2.connectedComponentsWithStats(column.astype('uint8'))[2][1:]
    plots = sorted([(int(j),int(i+x),int(w),int(h)) for i,j,w,h,_ in stats
                    if w>.65*(W-x) and h>.1*H])
    if len(plots)!=4:
        return
    for idx,(y,l,w,h) in enumerate(plots):
        roi = ink[y:y+h,l:l+w]
        tick = np.flatnonzero(ink[y:y+h//2,l+w:].any(0))
        if (not .10*H<h<.26*H or l<=x+8 or len(tick)<6 or tick[0]<4
                or tick[-1]>.16*w or roi[:,w//3:2*w//3].sum(0).max()<.7*h
                or roi[-h//5:].sum(1).max()<.60*w
                or idx and not .13*H<y-plots[idx-1][0]<.25*H):
            return
    if not plots[1][0]<v<plots[2][0]<b<plots[3][0]:
        return
    i = 0 if pic is pair[0] else 2
    left = min(z[1] for z in plots[i:i+2])-7
    start,end = plots[i][0],plots[i+1][0]+plots[i+1][3]
    if not (box[0]<left and box[1]<=start<end<=box[3]):
        return
    # 保留底部轴名，在第一条有足够宽度的横向净空内结束。
    rows = ink[:,left:].any(1)
    pad = max(5,H//112)
    if rows[start-pad:start].any():
        return
    stop = next((k for k in range(end,min(H-pad,end+round(.05*H)))
                 if not rows[k:k+pad].any()),None)
    if stop is None or (i==0 and stop+pad>plots[2][0]):
        return
    top,bottom = start-pad,stop+pad//2
    view = frame[top:bottom,left:]
    # 左列文字偶尔探进坐标轴上方。仅当文字行跨越旧裁框且有净空隔离时去掉。
    limit = (W-left)//10
    corner = ink[top:top+len(view)//3,left:left+limit]
    edge = np.flatnonzero(corner.any(1))
    if edge.size:
        cut = int(edge[-1])+6
        row = ink[top+edge[0]:top+cut,box[0]:left]
        if cut>.32*len(view) or row.any(0).mean()<=.55 or not row[:,:4].any():
            return
        strip = corner[:cut]
        col = np.flatnonzero(strip.any(0))
        width = int(col[-1])+6
        if width>=limit or strip[-5:,:width].any():
            return
        bg = view[cut-5:cut,:width]
        if np.ptp(bg,axis=(0,1)).max()>10:
            return
        view = view.copy()
        view[:cut,:width] = np.median(bg,axis=(0,1))
    return view


def _linked_formula_plot(frame, old, pic, records):
    """只在裁框穿过同一坐标图上方两条带分式的根号时，恢复完整课件面板。"""
    import cv2
    import numpy as np
    if (pic.get("board_mode") != "ppt" or pic.get("source") != "trained-diagram"
            or pic.get("figure") is not True or not isinstance(pic.get("refine"), dict)
            or pic["refine"].get("complete") is not False):
        return
    box = pic.get("bbox_refined")
    if not isinstance(box, list) or len(box)!=4 or not all(type(i) is int for i in box):
        return
    H, W = frame.shape[:2]
    x,y,r,b = box
    if not (0 <= x < .24*W and .22*H < y < .55*H and .85*W < r <= W
            and .84*H < b <= H and min(H,W) >= 420 and np.array_equal(frame[y:b,x:r], old)):
        return
    src = str(pic.get("source_image")).replace("\\","/")
    if any(isinstance(s,dict) and s is not pic and s.get("figure") is not False
           and str(s.get("source_image")).replace("\\","/")==src for s in records):
        return
    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    ink = gray < 185
    # 排除摄像头、邻图和深色边栏；要求底部横轴和左侧纵轴均可辨。
    if (np.median(gray[::6,::6]) < 212 or ink.mean() > .15 or ink[:5].any()
            or ink[:,:5].any() or ink[:,-5:].any() or ink[-5:].any()
            or ink[int(.7*H):b,x:r].sum(1).max() < .44*W
            or ink[y:b,x:x+W//4].sum(0).max() < .30*H):
        return
    _,labels,stats,_ = cv2.connectedComponentsWithStats(ink.astype("uint8"))
    roots = []
    for i,(a,t,w,h,_) in enumerate(stats[1:],1):
        if not (.065*W < w < .25*W and .09*H < h < .28*H and x < a < a+w < r
                and t+.25*h < y < t+.8*h):
            continue
        # 横顶线须连着越过裁边的竖笔；中段还应有一条独立分数线。
        if ((labels[t:t+h//6,a:a+w]==i).sum(1).max() > .6*w
                and (ink[t+h//3:t+2*h//3,a:a+w] &
                     (labels[t+h//3:t+2*h//3,a:a+w]!=i)).sum(1).max() > .5*w):
            roots.append((a,t))
    if len(roots)!=2 or abs(roots[0][0]-roots[1][0]) < .2*W or abs(roots[0][1]-roots[1][1]) > .05*H:
        return
    return frame


def _editor_plot(frame, old, pic, records, tex, *, adjacent=None):
    """Require agreement of the selected thumbnail, full plot and caption anchor.

    A model may attach the active slide's caption to the previous thumbnail.
    Never use a sidebar crop itself as evidence of which slide was selected.
    """
    import cv2
    import numpy as np
    H,W = frame.shape[:2]
    def bounds(s):
        box = s.get('bbox_native')
        if isinstance(box,list) and len(box)==4 and all(type(v) is int for v in box):
            x,y,r,b = box
            if 0<=x<r<=W and 0<=y<b<=H:
                return box
    box = bounds(pic)
    if not box or pic.get('figure') is not True or pic.get("board_mode")!="ppt":
        return
    x,y,r,b = box
    anchor = _plain(pic.get("anchor_text"))
    if (not (x<.06*W and .1*W<r<.25*W and y>.12*H and b-y<.36*H)
            or len(anchor)<12 or '拟合' not in str(pic.get('caption'))
            or old.shape!=frame[y:b,x:r].shape
            or (adjacent is None and not np.array_equal(frame[y:b,x:r],old))):
        return
    peers = [s for s in records if isinstance(s,dict) and s is not pic
             and s.get('source_image')==pic.get('source_image') and s.get('figure') is True
             and s.get('figure_mode')=='ppt-direct' and _plain(s.get('anchor_text'))==anchor
             and '拟合' in str(s.get('caption')) and bounds(s)
             and s['bbox_native'][0]>.26*W and s['bbox_native'][2]-s['bbox_native'][0]>.33*W]
    if len(peers)!=1 or (adjacent is not None and peers[0] is not adjacent):
        return
    if adjacent is None and any(peers[0].get(k) and (str(peers[0][k]) in tex
            or str(peers[0][k]).removesuffix('.png')+'_panel.png' in tex) for k in ('image','image_clean')):
        return
    # PowerPoint selection outline, independently of the mistaken crop.
    rail = frame[:,:r]
    red = ((rail[:,:,2]>120) & (rail[:,:,2].astype(int)-rail[:,:,1]>50) & (rail[:,:,1]<130))
    selected = []
    for l,t,w,h,_ in cv2.connectedComponentsWithStats(red.astype('uint8'))[2][1:]:
        if not (.55*r<w<r and 1.2*h<w<1.9*h and t>.1*H):
            continue
        rect = red[t:t+h,l:l+w]
        if (min(rect[:4].mean(1).max(),rect[-4:].mean(1).max(),
                rect[:,:4].mean(0).max(),rect[:,-4:].mean(0).max())>.91):
            selected.append((l,t,rail[t:t+h,l:l+w]))
    if len(selected)!=1:
        return
    left,top,right,bottom = peers[0]['bbox_native']
    panel = _split_plot_panel(frame,left,(top+bottom)//2,right,0,H)
    if panel is None:
        return
    # Compare only the inner chart, not the dark border or camera cutout.
    l,t,thumb = selected[0]
    if adjacent is not None:
        # The cleaner may erase the next page number outside the selection.
        # Require exact pixels *inside* the whole selected slide.
        if l<x or t<y or not np.array_equal(old[t-y:t-y+len(thumb),l-x:l-x+thumb.shape[1]],thumb):
            return
    for width in range(round(.68*thumb.shape[1]),thumb.shape[1],2):
        height = round(width*panel.shape[0]/panel.shape[1])
        if height>len(thumb) or min(width,height)<60:
            continue
        template = cv2.resize(panel[:,:,:3],(width,height),interpolation=cv2.INTER_AREA)[6:-6,6:-6]
        if cv2.matchTemplate(thumb,template,cv2.TM_CCOEFF_NORMED).max()>.74:
            return panel


def _rail_table(old):
    """Isolate one complete dark panel containing both a table and a plot."""
    import cv2
    gray = cv2.cvtColor(old,cv2.COLOR_BGR2GRAY)
    h,w = gray.shape
    panels = [(x,y,u,v) for x,y,u,v,_ in cv2.connectedComponentsWithStats((gray<90).astype('uint8'))[2][1:]
              if .6*w<u<.91*w and v>.6*h and 3<x<w-u-3 and 3<y<h-v-3]
    if len(panels)!=1:
        return
    x,y,u,v = panels[0]
    if gray[y-3:y,x:x+u].min()<165 or gray[y+v:y+v+3,x:x+u].min()<165:
        return
    bright = gray[y:y+v,x:x+u]>160
    regions = sorted((a,b,c,d) for a,b,c,d,_ in cv2.connectedComponentsWithStats(bright.astype('uint8'))[2][1:]
                     if c>.25*u and d>.52*v)
    if len(regions)==2:
        (a,b,c,d),(l,t,r,s) = regions
        if a+c<l and abs(b-t)<.05*v and s>d and r>c:
            return old[y:y+v,x:x+u]


def _combine_editor_fit(tex, frame, old, pic, records):
    """Merge an adjacent selected thumbnail with its matching full-size plot."""
    from slide_variants import _ART
    from figure_numbering import renumber_and_sync_figures
    if re.search(r"\\\w*ref\*?\{fig:|(?<!\{)图\s*[一二三四五六七八九十\d]",tex):
        return
    matches = list(_ART.finditer(tex))
    for a,b in zip(matches,matches[1:]):
        if (b['file']!=pic['image'] or tex[a.end():b.start()].strip()
                or int(b['n'])!=int(a['n'])+1 or a['stamp'].split('}')[0]!=b['stamp'].split('}')[0]
                or not all("拟合" in m['caption'] and "概率" in m['caption'] for m in (a,b))
                or any(int(i)>=int(b['n']) for i in re.findall(r"参见图~\{(\d+)\}",tex))):
            continue
        peer = next((p for p in records if isinstance(p,dict) and p.get('image')==a['file']),None)
        if peer is None:
            continue
        panel = _editor_plot(frame,old,pic,records,tex,adjacent=peer)
        if panel is not None:
            combined = a[0].replace(a['stamp'],a['stamp']+' '+b['stamp'])
            return panel,a['file'],renumber_and_sync_figures(tex[:a.start()]+combined+tex[b.end():])


def recover_axis_labels(lecture, tex):
    """以同源课件像素校验现有裁片，只为缺标注的图生成新的派生视图。"""
    import cv2
    import numpy as np
    from uuid import uuid4
    root = Path(lecture).resolve()
    try:
        records = json.loads((root/'pictures.json').read_bytes()).get('pictures',[])
    except (OSError, ValueError, AttributeError):
        return tex
    insets = {}
    if not isinstance(records,list):
        return tex
    for pic in records:
        if not isinstance(pic,dict):
            continue
        name = str(pic.get('image','')).replace('\\','/')
        caption = str(pic.get('caption') or '')
        if (pic.get('figure_mode') != 'ppt-direct' or not re.fullmatch(r'pictures/fig_\d+\.png',name)
                or not re.search('直方图|晶格|曲线|坐标|球壳|速度空间|函数图|弹簧|车内|平动加速|地心系|日心系|轨道|列车|肖像|卫星云图|照片',caption)):
            continue
        key = next((name[:-4]+s+'.png' for s in ('','_slide','_context')
                    if '{'+name[:-4]+s+'.png}' in tex),None)
        if not key:
            continue
        src = (root/str(pic.get('source_image','')).replace('\\','/')).resolve()
        crop = (root/key).resolve()
        if (not src.is_relative_to(root/'boards') or not src.is_file()
                or not crop.is_relative_to(root/'pictures') or not crop.is_file()
                or (root/'pictures').resolve() != root/'pictures'):
            continue
        frame = cv2.imdecode(np.fromfile(src,np.uint8),cv2.IMREAD_COLOR)
        old = cv2.imdecode(np.fromfile(crop,np.uint8),cv2.IMREAD_UNCHANGED)
        if frame is None or old is None or old.ndim != 3 or old.shape[2]!=3:
            continue
        joined = _recover_split_plot(root, pic, frame, old)
        new_tex = tex
        if joined is None and key==name and '拟合' in caption:
            joined = _editor_plot(frame,old,pic,records,tex)
            if joined is None and old.shape[1]<frame.shape[1]*.25:
                pair = _combine_editor_fit(tex,frame,old,pic,records)
                if pair:
                    joined,key,new_tex = pair
                    name = key
                elif '概率' in caption and _editor_plot(frame,old,pic,records,'') is not None:
                    from slide_variants import _ART
                    for art in _ART.finditer(tex):
                        if art['file']!=key or art['caption']!=caption:
                            continue
                        following = tex[art.end():art.end()+250].split(r'\begin{center}',1)[0]
                        if re.search('能级.{0,40}概率.{0,40}求和关系',following):
                            joined = _rail_table(old)
                            if joined is not None:
                                new_tex = tex[:art.start('caption')]+"各能级概率表与概率分布曲线。"+tex[art.end('caption'):]
                        break
        if joined is None and key.endswith("_context.png") and "曲线" in caption:
            joined = _linked_formula_plot(frame, old, pic, records)
        if joined is not None:
            ok, data = cv2.imencode('.png',joined)
            if ok:
                dest = name[:-4]+'_panel.png'
                tmp = (root/dest).with_suffix('.tmp-'+uuid4().hex)
                tmp.write_bytes(data.tobytes())
                tmp.replace(root/dest)
                tex = new_tex.replace('{'+key+'}','{'+dest+'}')
            continue
        H,W = frame.shape[:2]
        h,w = old.shape[:2]
        if min(h,w)<140 or h>H or w>W or (w>.72*W and '列车' not in caption):
            continue
        native = pic.get('bbox_native')
        if not isinstance(native,list) or len(native)!=4 or not all(type(i) is int for i in native):
            continue
        a,c,u,v = native
        if not (0<=a<u<=W and 0<=c<v<=H):
            continue
        gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
        x0,y0 = max(0,min(a-w//4,W-w)),max(0,min(c-h//4,H-h))
        if w>.72*W or re.search("肖像|卫星云图|照片",caption):
            x0,x1 = 0,W
        else:
            x1 = max(u+w//4,x0+w)
        region = gray[y0:max(v+h//4,y0+h),x0:x1]
        if region.shape[0]<h or region.shape[1]<w:
            continue
        match = cv2.matchTemplate(region,cv2.cvtColor(old,cv2.COLOR_BGR2GRAY),cv2.TM_CCOEFF_NORMED)
        _,score,_,(i,j) = cv2.minMaxLoc(match)
        x,y = x0+i,y0+j
        if score<.99 or cv2.absdiff(frame[y:y+h,x:x+w],old).mean() > .25:
            continue
        box = x,y,x+w,y+h
        if re.search("肖像|卫星云图|照片",caption):
            insets[key] = (src,box,key.endswith("_context.png"))
        rect = _clean_panel_edges(gray,box,caption) or _label_bounds(gray,box,caption)
        if rect:
            left,top,right,bottom = rect
            view = frame[top:bottom,left:right]
        else:
            view = _stacked_histograms(frame,gray,box,pic,records)
            if view is None:
                view = _corner_gutter(frame,box,caption)
            if view is None:
                continue
        ok, data = cv2.imencode('.png',view)
        if ok:
            dest = name[:-4]+'_labels.png'
            tmp = (root/dest).with_suffix('.tmp-'+uuid4().hex)
            tmp.write_bytes(data.tobytes())
            tmp.replace(root/dest)
            tex = tex.replace('{'+key+'}','{'+dest+'}')
    return _merge_inset(tex,insets)


def _paired_panel_margin(frame, rect):
    """双框示意图：右侧算式被截断时，按整行的上下留白找回同页说明。"""
    import cv2
    import numpy as np
    x, y, r, b = rect
    H, W = frame.shape[:2]
    h, w = b-y, r-x
    pad = max(6, round(H*.01))
    if not (0 <= x < .08*W and .6*W < r < .92*W and h > .53*H and pad <= y < b <= H-pad):
        return
    strip = cv2.cvtColor(frame[y-pad:b+pad], cv2.COLOR_BGR2GRAY)
    if np.median(strip[::6, ::6]) < 214:
        return
    ink = strip < 195
    # Require continuous blank gutters, including over the new pixels.
    if ink[:pad].any() or ink[-pad:].any() or ink[:, :x].any() or ink[:, -pad:].any():
        return
    band = ink[pad:-pad]
    crossing = band[:,r-1] & band[:,r]
    tail = band[:,r:]
    if crossing.sum() < 4 or not .008 < tail.mean() < .18:
        return
    # Two closed rectangular frames must align, either stacked on the
    # left or side-by-side below the equation. Veto any third large panel.
    boxes = []
    for u,v,a,c,_ in cv2.connectedComponentsWithStats(band.astype(np.uint8))[2][1:].tolist():
        if u+a > r and a > .12*w and c > .18*h:
            return
        if a < .22*w or c < .27*h:
            continue
        block = band[v:v+c, u:u+a]
        if (u < x or u+a >= r or min(block[:4].mean(1).max(), block[-4:].mean(1).max(),
                                      block[:,:4].mean(0).max(), block[:,-4:].mean(0).max()) < .96):
            return
        boxes.append((u,v,a,c))
    if len(boxes) != 2:
        return
    (i,j,a,c),(p,q,d,e) = sorted(boxes,key=lambda box: box[1])
    if abs(a-d) > .04*w:
        return
    stacked = (abs(i-p) < .02*w and j+c < q and i+a < x+.7*w
               and crossing[:j+c].any() and crossing[q:].any())
    paired = (abs(j-q) < .02*h and abs(c-e) < .02*h and j > .33*h
              and (i+a < p or p+d < i) and not crossing[j:].any())
    if not (stacked or paired):
        return
    right = int(np.flatnonzero(band.any(axis=0))[-1])+1
    if .05*w < right-r < .44*w:
        return frame[y-pad:b+pad, x:right+pad]


def _legend_margin(frame, rect, caption):
    """Recover a stack of solid colour keys sliced by a chart's right edge."""
    import cv2
    import numpy as np
    x, y, r, b = rect
    h, w = frame.shape[:2]
    if not re.search("曲线|概率|图例|分布图|坐标", caption) or r >= .96*w or r-x < .42*w:
        return None
    rgb = frame[y:b]
    saturated = (np.ptp(rgb, axis=2) > 90).astype("uint8")
    stats = cv2.connectedComponentsWithStats(saturated)[2][1:]
    keys = [(u, u+width) for u, v, width, height, area in stats
            if r-.17*w < u < r-5 and r+8 < u+width < .98*w
            and .024*h < height < .13*h and width > 1.3*height and area > .56*width*height]
    if len(keys) < 2 or np.ptp([k[0] for k in keys]) > .025*w:
        return None
    # Include the axis caption below the ticks, but stop before the footer.
    right = min(w, max(k[1] for k in keys)+12)
    limit = min(h, max(b, min(int(.91*h), b+int(.17*h))))
    band = frame[b:limit, x:right]
    rows = np.flatnonzero((band.min(axis=2)<150).sum(axis=1)>5)
    bottom = b+int(rows[-1])+1 if rows.size else b
    return frame[max(0,y-8):min(h,bottom+10), max(0,x-8):right]


def _trim_slide_margin(frame, rect, pic):
    """只裁掉越过上边界的邻图碎边，或完整落在留白中的画中画角。"""
    import cv2
    import numpy as np
    x, y, r, b = rect
    crop = frame[y:b, x:r]
    h, w = frame.shape[:2]
    if (pic.get("board_mode") != "ppt" or pic.get("figure_mode") != "ppt-direct"
            or pic.get("source") != "trained-diagram" or min(crop.shape[:2]) < 140
            or frame.ndim != 3 or frame.shape[2] != 3 or frame.dtype != np.uint8):
        return crop

    expanded = _legend_margin(frame, rect, str(pic.get("caption", "")))
    if expanded is not None:
        return expanded
    # A cropped neighbouring glyph at the top-left of a right-hand diagram.
    if x > .45*w and y > .3*h and "示意" in str(pic.get("caption", "")):
        edge = frame[y-6:b, x-12:x+int(.12*(r-x))]
        ink = edge.min(axis=2) < 155
        if (ink[6:6+int(.15*(b-y)), 11:13].all(axis=1).any()
                and not ink[:6+int(.22*(b-y)), 12+int(.04*(r-x)):].any()
                and not ink[6+int(.15*(b-y)):, :12+int(.04*(r-x))].any()
                and ink[:,0].sum() >= 8 and not ink[:6].any()):
            return crop[:, int(.04*(r-x)):]

    if re.search('公式|对比|比较|示意', str(pic.get('caption', ''))):
        whole = _paired_panel_margin(frame, rect)
        if whole is not None:
            return whole

    # 要求碎边至少有一笔在本框外连续延伸，框内只剩 1-3 像素。
    # 整条分隔带必须空白。允许 PPT 画布两侧贯穿整带的灰色窗框。
    if y >= 32:
        band = frame[y-32:y+18, x:r]
        rails = (band.min(axis=(0, 2)) >= 180) & (np.ptp(band, axis=(0, 2)) <= 6)
        ink = (band.min(axis=2) < 212) & ~rails
        if ink[32].any() and not ink[35:].any():
            stats = cv2.connectedComponentsWithStats(ink.astype("uint8"))[2][1:]
            crossing = [s for s in stats if s[1]+s[3] > 32]
            if crossing and all(s[1] <= 24 and s[2] < .20*(r-x) for s in crossing):
                return crop[5:]

    # 先在整帧上验证右上角视频窗的左右和底边。不能从一个局部黑块猜测。
    if not (.09*h < y < .32*h and .58*w < x < .85*w and r < .94*w):
        return crop
    gray = cv2.cvtColor(frame[:min(b, round(.38*h))], cv2.COLOR_BGR2GRAY)
    dark = gray < 85
    cols = dark[:y, x:r].all(axis=0)
    corners = np.flatnonzero(cols[:-1] & cols[1:])
    if not corners.size:
        return crop
    u = x + int(corners[0])
    rows = dark[y:, u:].all(axis=1)
    edges = np.flatnonzero(rows[:-1] & rows[1:])
    if not edges.size:
        return crop
    v = y + int(edges[-1]) + 2
    if not (1.65 < (w-u)/v < 2.05 and .17*w < w-u < .34*w
            and dark[:v, u:u+2].all() and dark[:v, -2:].all()
            and .55 < (u-x)/(r-x) < .98 and .02 < (v-y)/(b-y) < .32):
        return crop
    video = gray[3:v-3, u+3:-3]
    if video.std() < 35 or (video < 85).mean() < .1 or (video > 145).mean() < .1:
        return crop
    pad = max(8, round(.006*w))
    for gap in (frame[y:v+pad, u-pad:u], frame[v:v+pad, u:r]):
        if gap.min() < 205 or np.ptp(gap) > 15:
            return crop
    # 横轴和纵轴常与小窗投影重叠。仅透明裁切已确认的角落，不改任何 RGB。
    result = cv2.cvtColor(crop, cv2.COLOR_BGR2BGRA)
    result[:v-y, u-x:, 3] = 0
    return result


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


def _reference_table(frame, box, rejected, page, paragraph):
    """同排被误拒的三线表：表格列的连续读数与紧随本图的正文必须逐一相符。"""
    import cv2
    import numpy as np
    mention = re.search(r"表中|附表|表格|右表|下表|见表", paragraph)
    if not mention or len(rejected) != 1:
        return None
    values = re.findall(r"(?<![\d.])\d+\.\d+(?![\d.])", paragraph[mention.end():])
    if len(set(values)) < 3:
        return None
    rows = [re.search(r"[^\d\s].*?\s+(\d+\.\d+)\s*$", line) for line in page.splitlines()]
    cells = [match[1] if match else None for match in rows]
    if sum(cells[i:i+len(values)] == values for i in range(len(cells))) != 1:
        return None
    x, y, r, b = box
    l, t, right, bottom = rejected[0]
    if not (r < l < right <= frame.shape[1] and y <= t < bottom <= b
            and bottom-t >= .4*(b-y) and right-l >= 100):
        return None
    gray = cv2.cvtColor(frame[y:b], cv2.COLOR_BGR2GRAY)
    ink = gray[:, l:right] < 195
    # 拼接同页的两个原生裁片，不重复夹在中间的独立图；留白必须完整。
    if (ink[:t-y+3].any() or ink[bottom-y-3:].any() or ink[:, :4].any()
            or ink[:, -4:].any() or (gray[:, r-4:r] < 195).any()):
        return None
    rules = np.flatnonzero(ink.mean(axis=1) > .8)
    if not len(rules) or rules[-1]-rules[0] < .70*(bottom-t):
        return None
    headers = [v for v in rules if .1 < (v-rules[0])/(rules[-1]-rules[0]) < .4]
    if not headers:
        return None
    # OCR 在整页上，不能仅凭同页出现过这些数就拼表。两列的可见数据行数也须吻合。
    body = ink[headers[-1]+1:rules[-1]]
    width = body.shape[1]
    active = (body[:, :width//2].any(axis=1) & body[:, 2*width//3:].any(axis=1)
              & (body.mean(axis=1) < .68))
    bands = np.flatnonzero(np.diff(np.r_[False, active, False])).reshape(-1, 2)
    if sum(end-start >= 4 for start, end in bands) != len(values):
        return None
    return np.concatenate((frame[y:b, x:r], frame[y:b, l:right]), axis=1)


def _same_visible_drawing(reference, other, visible):
    """跨页只允许复用相同图形。归一化仅供比对，输出始终是原始像素。"""
    import cv2
    import numpy as np
    aligned = cv2.resize(other, reference.shape[::-1], interpolation=cv2.INTER_AREA)
    a, b = reference[visible], aligned[visible]
    # 原图不能验证遮挡处的字。只接受该处为一根延续至可见部分的直边，拒绝增补文字。
    hidden = np.argwhere(~visible)
    edge, start = int(hidden[-1, 0]+1), int(hidden[0, 1])
    ink = aligned[:edge, start:] < 157
    columns = np.flatnonzero(ink.any(axis=0))
    if (not len(columns) or columns[-1]-columns[0] > 6 or ink[:, columns].mean() < .80
            or not (reference[edge:edge+4, start+columns] < 157).any(axis=1).all()):
        return False
    if (a.std() < 10 or b.std() < 10 or np.corrcoef(a, b)[0, 1] < .98
            or cv2.absdiff(reference, aligned)[visible].mean() > 5):
        return False
    # 全局相关性可能放过一枚不同的数字或正负号。还要逐笔双向核对。
    for src, target in ((reference, aligned), (aligned, reference)):
        near = cv2.dilate((target < 185).astype("uint8"), np.ones((5, 5), np.uint8))
        if ((src < 157) & visible & (near == 0)).any():
            return False
    return True


def _diagram_relations(lines):
    """两端标签相同的图，允许中间的三项等式移项、单独的变量标签换序。"""
    atom = r"[A-Za-z](?:_[A-Za-z0-9])?"
    eq = re.compile(rf"\$({atom})=({atom})([+-])({atom})\$")
    for i, label in enumerate(lines):
        if len(label) < 7 or not re.search("[\u4e00-\u9fff]", label):
            continue
        middle = []
        for line in lines[i+1:i+6]:
            if not line.startswith("$"):
                if len(line) >= 7 and line != label and re.search("[\u4e00-\u9fff]", line) and len(middle) >= 3:
                    matches = [m.groups() for s in middle if (m := eq.fullmatch(s))]
                    if len(matches) == 1:
                        a,b,sign,c = matches[0]
                        total, terms = (a, (b,c)) if sign == "+" else (b, (a,c))
                        if len({a,b,c}) == 3 and all(eq.fullmatch(s) or s in {f"${x}$" for x in (a,b,c)}
                                                       for s in middle):
                            yield label, line, total, tuple(sorted(terms))
                break
            middle.append("".join(line.split()))


def _uncovered_copy(frame, box, lecture, peers, page):
    """截图右上角画中画压住图框时，在同讲 PPT 中找唯一且有相同标注的完整副本。"""
    from difflib import SequenceMatcher
    import cv2
    import numpy as np
    x, y, r, b = box
    h, w = frame.shape[:2]
    if not (.6*w < x < .9*w and .12*h < y < .35*h and b > .4*h and r < w):
        return None
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    # 画中画有连续深色左、下边框，内部应有视频纹理。
    cols = np.flatnonzero((gray[:y, x:r] < 85).mean(axis=0) > .97) + x
    rows = np.flatnonzero((gray[y:y+(b-y)//5, r:] < 85).mean(axis=1) > .97) + y
    if len(cols) < 2 or len(rows) < 2:
        return None
    u, v = int(cols[0]), int(rows[-1]+1)
    if not (1.45 < (w-u)/v < 2.15 and gray[:v, u:].std() > 22):
        return None
    top = max(0, y - (b-y)//5)
    mask = (gray[top:b, x:r] < 197).astype("uint8")
    mask[:v-top, u-x:] = 0
    shapes = [rect for rect in cv2.connectedComponentsWithStats(mask)[2][1:].tolist()
              if rect[2] > .4*(r-x) and rect[3] > .6*(b-y)]
    if len(shapes) != 1:
        return None
    a, c, width, height, _ = shapes[0]
    if not (c > 6 and top+c < y and 0 < x+a+width-u < .08*width
            and v-top-c < .2*height and not mask[-4:].any()
            and not mask[:, :4].any() and not mask[:, -4:].any()):
        return None
    ref = gray[top+c-6:b, x:r]
    visible = np.ones_like(ref, dtype=bool)
    visible[:v-top-c+6, u-x:] = False
    labels = [s.strip() for s in page.splitlines() if s.strip()]
    matches = []
    for source, bounds in peers:
        text, size = _page(lecture, source)
        lines = [s.strip() for s in text.splitlines() if s.strip()]
        span = SequenceMatcher(None, labels, lines, autojunk=False).find_longest_match()
        common = "".join(labels[span.a:span.a+span.size])
        if span.size < 4 or len(common) < 24 or "=" not in common:
            # OCR 有时将单独的变量标签串入等式。仍须通过下方可见图形逐笔比对。
            if not set(_diagram_relations(labels)).intersection(_diagram_relations(lines)):
                continue
        try:
            path = (Path(lecture) / source).resolve()
            if not path.is_relative_to(Path(lecture).resolve()) or not path.is_file():
                continue
            original = cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_COLOR)
        except (OSError, ValueError, RuntimeError, cv2.error):
            continue
        if original is None or size != list(original.shape[1::-1]):
            continue
        l, t, right, bottom = bounds
        if not (0 <= l < right <= size[0] and 0 <= t < bottom <= size[1]):
            continue
        alt = cv2.cvtColor(original[t:bottom, l:right], cv2.COLOR_BGR2GRAY)
        for i, j, sw, sh, _ in cv2.connectedComponentsWithStats((alt < 197).astype("uint8"))[2][1:].tolist():
            scale = sw / width
            if not (1 <= scale <= 2 and abs(sh/height-scale) < .01):
                continue
            left, start = i-round(a*scale), j-round(6*sh/height)
            end, stop = left+round((r-x)*scale), start+round(len(ref)*sh/height)
            if not (0 <= left < end <= right-l and 0 <= start < stop <= bottom-t):
                continue
            candidate = alt[start:stop, left:end]
            if _same_visible_drawing(ref, candidate, visible):
                matches.append(original[t+start:t+stop, l+left:l+end])
    return matches[0] if len(matches) == 1 else None


def _axis_panels(gray):
    """Find isolated L-shaped axes, rejecting rectangular borders and text."""
    import cv2
    import numpy as np
    ink = (gray < 168).astype(np.uint8)
    for a,c,w,h,_ in cv2.connectedComponentsWithStats(ink)[2][1:].tolist():
        if min(w,h) < 100 or not .72 < w/h < 1.6:
            continue
        patch = ink[c:c+h, a:a+w]
        if (patch.mean() < .12 and patch[:, :w//8].mean(0).max() > .50
                and patch[-h//8:].mean(1).max() > .64
                and patch[:, -w//8:].mean(0).max() < .5):
            yield a,c,w,h


def verified_series(frame, pic):
    """Group repeated diagrams only with matching labels and a unique geometric match."""
    import cv2
    import numpy as np
    caption = str(pic.get("caption") or "")
    x,y,r,b = pic["bbox_native"]
    H,W = frame.shape[:2]
    if pic.get("source") != "trained-diagram" or pic.get("board_mode") != "ppt":
        return
    if not re.search(r"温度|热流|热平衡|熵|分布曲线|[pP].{0,8}V", caption):
        return
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if np.median(gray[::9,::9]) < 195:
        return
    if 1.28 < W/H < 1.37 and re.search(r"[pP].{0,8}V", caption):
        # On a slide with a grid of plots, a crop can extend into another row.
        axes = list(_axis_panels(gray))
        if len(axes) != 4:
            return
        found = [(a,c,w,h) for a,c,w,h in axes
                 if min(r,a+w)-max(x,a) > .78*w and min(b,c+h)-max(y,c) > .78*h]
        if len(found) != 1:
            return
        a,c,w,h = found[0]
        if (sum(abs(v-c)<.2*h for _,v,_,_ in axes)!=2 or
                sum(abs(u-a)<.4*w for u,_,_,_ in axes)!=2):
            return
        # A tinted square backing separates the diagram and labels from other rows.
        paper = float(np.percentile(gray[::8,::8], 85))
        panels = [row for row in cv2.connectedComponentsWithStats((gray < paper-4).astype(np.uint8))[2][1:].tolist()
                  if row[0]<=a and row[1]<=c and row[0]+row[2]>=a+w and row[1]+row[3]>=c+h
                  and w<row[2]<1.6*w and h<row[3]<1.6*h and row[4]>.68*row[2]*row[3]]
        if len(panels)==1:
            u,v,q,s,_ = panels[0]
            # Retain the V label, leaving out a lower panel ID when separated by a gutter.
            lower = v+s
            if c+h > .8*H:
                ink = gray[c+h:lower,u:u+q] < 145
                ys = np.flatnonzero(ink.any(1))
                if len(ys) and ys[-1] < .18*h:
                    lower = min(lower,c+h+ys[-1]+4)
            return frame[v:lower,u:u+q]
        return
    if 1.28 < W/H < 1.37 and "温度" in caption and x < .1*W and r < .55*W:
        # Complete a row of identical colored reservoirs connected by an ellipsis.
        blue = (frame[:,:,0].astype(float)-frame[:,:,2] > 75).astype(np.uint8)
        marks = sorted((a,c,w,h) for a,c,w,h,_ in cv2.connectedComponentsWithStats(blue)[2][1:].tolist()
                       if min(w,h)>40 and .7<w/h<1.3 and y<c<c+h<b)
        if (4<=len(marks)<=8 and marks[-1][0]>.76*W and
                all(max(col)-min(col)<9 for col in list(zip(*marks))[1:])):
            spacing = np.diff([p[0] for p in marks])
            if (spacing.min()>2.5*marks[0][2] and spacing.max()<2*spacing.min()
                    and .58*H<y<.7*H and b>.9*H):
                rows = np.flatnonzero((gray[y:,W//20:-W//20]<140).any(1))
                gaps = np.flatnonzero(np.diff(rows)>28)
                if len(gaps)==0 and len(rows) and rows[0]>15 and y+rows[-1]<.98*H:
                    return frame[y+rows[0]-8:y+rows[-1]+9,:]
        return
    if not 1.65 < W/H < 2:
        return
    try:
        from board_ocr import slide_view
    except ImportError:
        return
    canvas = slide_view(frame)
    if canvas is frame or not np.shares_memory(canvas, frame):
        return
    top, offset = divmod(canvas.ctypes.data-frame.ctypes.data,frame.strides[0])
    left = offset//frame.strides[1]
    height,width = canvas.shape[:2]
    local = gray[top:top+height, left:left+width]
    if re.search("热流|热平衡",caption):
        boxes = sorted((c,a,w,h) for a,c,w,h,_ in cv2.connectedComponentsWithStats((local<160).astype(np.uint8))[2][1:].tolist()
                       if min(w,h)>.1*height and a+w<.54*width)
        if len(boxes)!=4:
            return
        (u,l,w,h),(v,z,s,t),(j,d,f,g),(k,e,m,n)=boxes
        if (max(abs(w-h),abs(s-t),abs(w-s),abs(h-g),abs(h-n),abs(u-v))<8 and
                2.5*w<f<4*w and abs((j-u)-(k-j))<10 and 1.5*h<j-u<2.5*h and
                max(abs(l-d),abs(l-e),abs(z+s-d-f),abs(f-m))<8 and
                (r<left or x<=left+l+8 and r>=left+z+s-8)):
            return canvas[max(0,u-12):k+n+12,max(0,l-12):z+s+12]
    if "熵" in caption and "曲线" in caption:
        axes = sorted(_axis_panels(local))
        if len(axes)!=3 or any(max(v)-min(v)>8 for v in list(zip(*axes))[1:]):
            return
        a,c,w,h=axes[0]
        gap=axes[1][0]-a
        if not (1.14*w<gap<1.6*w and abs(axes[2][0]-a-2*gap)<8):
            return
        chosen=[i for i,(u,v,q,s) in enumerate(axes)
                if min(r-left,u+q)-max(x-left,u)>.75*q and min(b-top,v+s)-max(y-top,v)>.75*s]
        if r<left and re.search("三个|三幅",caption):
            chosen=[0,1,2]
        if chosen and c>.25*h:
            return canvas[c-round(.21*h):c+h+round(.11*h),
                          max(0,axes[min(chosen)][0]-round(.17*w)):axes[max(chosen)][0]+w+6]
    if ("分布曲线" in caption and x>left and r<left+width and
            r-x>.6*width and y>top+.14*height and b>top+.85*height):
        # A horizontal gutter below the title and video window bounds the whole graph.
        rows = np.flatnonzero((local<170).any(1))
        gaps = [(m,n) for m,n in zip(rows,rows[1:]) if .1*height<m<n<.23*height and n-m>15]
        if len(gaps)==1 and abs(gaps[0][1]+top-y)<.06*height:
            inside = local[:, :round(.9*width)]
            tail = np.flatnonzero((inside<170).any(1))
            if len(tail) and .78*height < tail[-1] < .945*height:
                return canvas[gaps[0][1]-8:tail[-1]+6,round(.02*width):width-5]


def expand_cut_ink(frame, pic):
    """Extend a clipped light-background slide context to clear whitespace on every cut edge."""
    if (pic.get("source")!="trained-diagram" or pic.get("figure_mode")!="ppt-direct"
            or (pic.get("refine") or {}).get("complete") is not False):
        return
    rect=pic.get("bbox_refined")
    if not isinstance(rect,(tuple,list)) or len(rect)!=4 or not all(type(a) is int for a in rect):
        return
    x,y,r,b=rect
    h,w=frame.shape[:2]
    if not (0<=x<r<=w and 0<=y<b<=h and r-x>.38*w and b-y>.32*h):
        return
    import cv2
    import numpy as np
    gray=cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    if np.median(gray[::6,::6])<205:
        return
    ink=gray<177
    def grow(mask, start):
        if start<=0 or mask[max(0,start-2):start+2].sum()<7:
            return start
        # Stop at a genuine gutter rather than at the gap between two glyphs.
        gutter=max(8,round(len(mask)*.014))
        free=0
        for i in range(start-1,-1,-1):
            free=0 if mask[i] else free+1
            if free>=gutter:
                return i+gutter//2
        return 0
    for _ in range(3):
        old=x,y,r,b
        cols=ink[y:b].sum(axis=0)
        x,r=grow(cols,x),w-grow(cols[::-1],w-r)
        rows=ink[:,x:r].sum(axis=1)
        y,b=grow(rows,y),h-grow(rows[::-1],h-b)
        if old==(x,y,r,b):
            break
    if [x,y,r,b]!=list(rect) and (r-x)*(b-y)<=2.4*(rect[2]-rect[0])*(rect[3]-rect[1]):
        return frame[y:b,x:r]


def source_panel(frame, pic, pictures, lecture, following):
    """依据课堂原图恢复被遮挡的面板或正文直接引用的同页数据表。"""
    def box_of(item):
        box = item.get("bbox_native")
        if isinstance(box, (list, tuple)) and len(box) == 4 and all(type(v) is int for v in box):
            return box

    box = box_of(pic)
    if (not box or pic.get("board_mode") != "ppt" or pic.get("figure_mode") != "ppt-direct"
            or pic.get("figure") is not True or pic.get("source") != "trained-diagram"):
        return None
    x, y, r, b = box
    h, w = frame.shape[:2]
    if not (0 <= x < r <= w and 0 <= y < b <= h and min(b-y, r-x) >= 100):
        return None
    source = str(pic.get("source_image")).replace("\\", "/")
    page, size = _page(lecture, source)
    if not page or size != [w, h]:
        return None
    rejected, peers = [], []
    for item in pictures:
        if not isinstance(item, dict) or item.get("board_mode") != "ppt" or not box_of(item):
            continue
        name = str(item.get("source_image")).replace("\\", "/")
        if name == source and item.get("figure") is False:
            rejected.append(box_of(item))
        elif name != source and item.get("figure") is True:
            peers.append((name, box_of(item)))
    if rejected:
        table = _reference_table(frame, box, rejected, page, following)
        if table is not None:
            return table
    if (pic.get("refine") or {}).get("complete") is False:
        from uncovered_slide import uncovered_diagram
        original = uncovered_diagram(lecture, frame, pic)
        if original is not None:
            return original
        restored = _uncovered_copy(frame, box, lecture, peers, page)
        return restored if restored is not None else expand_cut_ink(frame,pic)
    return None


def recover_overlay_grid(lecture, pic, frame):
    """Find a real earlier frame with the whole grid, including the rows under a PPT banner."""
    if (pic.get("board_mode") != "ppt" or not pic.get("source_image")
            or frame is None or frame.ndim != 3 or frame.shape[2] != 3):
        return None
    import cv2
    import numpy as np
    h, w = frame.shape[:2]
    if min(h, w) < 240:
        return None
    # A wide, light, saturated block across the middle, not a title or a row of markers.
    def paint(im):
        return (np.ptp(im, axis=2) > 24) & (im.min(axis=2) > 80)

    if paint(frame[::8, ::8]).mean() < .05:
        return None
    painted = cv2.connectedComponentsWithStats(paint(frame).astype("uint8"))[2][1:]
    bars = [(y, y+bh) for _,y,bw,bh,n in painted if bw > .7*w and .12*h < bh < .5*h
            and n > .56*bw*bh and y > .18*h and y+bh < .82*h]
    if len(bars) != 1:
        return None
    top, bottom = bars[0]

    def verified_grid(view):
        if view.shape != frame.shape or paint(view[top:bottom]).mean() > .07:
            return
        # Rectangular panels must continue across the hidden band. Determine the
        # grid from the candidate itself; do not infer missing cells or dots.
        gray = cv2.cvtColor(view, cv2.COLOR_BGR2GRAY)
        ink = (gray < 182).astype("uint8")
        closed = cv2.morphologyEx(ink, cv2.MORPH_CLOSE, np.ones((5,5), "uint8"))
        cells = [(x,y,a,b) for x,y,a,b,_ in cv2.connectedComponentsWithStats(closed)[2][1:]
                 if .055*w < a < .32*w and .07*h < b < .34*h
                 and (ink[y:y+b,x:x+a].mean(1) > .45).sum() >= 5]
        if len(cells) < 9:
            return
        rows = []
        for cell in sorted(cells, key=lambda c: c[1]):
            if not rows or cell[1] - rows[-1][0][1] > .02*h:
                rows.append([])
            rows[-1].append(cell)
        if len(rows)<3 or len(rows[0])<3 or any(len(row)!=len(rows[0]) for row in rows):
            return
        grid = np.array([sorted(row) for row in rows], dtype=float)
        gaps = np.diff(grid[:,:,1].mean(1))
        if (np.ptp(grid[:,:,0], axis=0).max() > .025*w or gaps.max() > 1.12*gaps.min()
                or grid[0,0,1]+grid[0,0,3] >= top or grid[-1,0,1] <= bottom
                or not any(y<bottom and y+b>top for _,y,_,b in cells)):
            return
        dots = np.ptp(view,axis=2) > 80
        counts = [int(dots[y:y+b,x:x+a].sum()) for x,y,a,b in cells]
        if min(counts)<12 or min(counts)<.6*max(counts):
            return
        # The requested fragment must actually belong to the grid.
        l,t,r,b = pic["bbox_native"]
        if not any(l < x+cw/2 < r and t < y+ch/2 < b for x,y,cw,ch in cells):
            return
        stop = min(w, max(x+a for x,_,a,_ in cells) + round(.012*w))
        if (gray[:,stop-4:stop] < 150).any():
            return
        # Compare both sides separately, including dot positions. Ignore any
        # animated marginal commentary beyond the last column, not the labels.
        for band in (slice(0,top-8), slice(bottom+8,h)):
            a, b = frame[band,:stop], view[band,:stop]
            delta = cv2.absdiff(a,b)
            if delta.mean() > 4 or (delta>80).sum() > 16:
                return
            for src, dst in ((a,b),(b,a)):
                key = np.ptp(src,axis=2)>100
                near = cv2.dilate((np.ptp(dst,axis=2)>65).astype("uint8"), np.ones((5,5),"uint8"))
                if key.sum()<30 or (key & (near==0)).sum()>4:
                    return
        return view[:,:stop].copy()

    try:
        root = Path(lecture).resolve()
        info = json.loads((root/"boards.json").read_text("utf8"))
        source = pic["source_image"].replace("\\","/")
        pages = [q for q in info["boards"] if q["image"].replace("\\","/")==source and q["mode"]=="ppt"]
        if len(pages)!=1:
            return None
        page = pages[0]
        video = (root/info["video"]).resolve()
        if video.parent != root or video.suffix.lower() not in (".mp4",".mkv",".mov") or not video.is_file():
            return None
        when = float(page["t_picked"])
        if not 0 <= page["t_start"] < when <= page["t_done"]:
            return None
        cap = cv2.VideoCapture(str(video))
        try:
            for dt in (1, 2, 4, 8):
                if when-dt < page["t_start"] or not cap.set(cv2.CAP_PROP_POS_MSEC,1000*(when-dt)):
                    continue
                ok, raw = cap.read()
                if not ok:
                    continue
                hh,ww = raw.shape[:2]
                x,y,r,b = [round(v*ww/960) for v in page["rect"]]
                if not (0 <= x < r <= ww and 0 <= y < b <= hh):
                    continue
                panel = verified_grid(raw[y:b,x:r])
                if panel is not None:
                    return panel
        finally:
            cap.release()
    except (OSError, ValueError, TypeError, AttributeError, KeyError, OverflowError, cv2.error):
        pass
    return None


def recover_clipped_slide(lecture, pic, board):
    """Recover only a proven crop of a slide between two matching PPT views."""
    if (pic.get("board_mode") != "classroom" or pic.get("figure_source") != "ppt"
            or not re.search("函数|曲线|坐标|图像|图表", str(pic.get("caption")))):
        return None
    import cv2
    import numpy as np
    try:
        root = Path(lecture).resolve()
        manifest = json.loads((root / "boards.json").read_text("utf8"))
        pages = manifest["boards"]
        i = next(i for i, p in enumerate(pages) if p["image"] == pic["source_image"])
        if not 0 < i < len(pages)-1:
            return None
        prev, page, after = pages[i-1:i+2]
        if (prev["mode"] != "ppt" or after["mode"] != "ppt" or prev["rect"] != after["rect"]
                or not prev["board_id"] == page["board_id"] == after["board_id"]
                or not pic["t_start"] <= page["t_picked"] <= pic["t_done"]):
            return None
        video = (root / manifest["video"]).resolve()
        if video.parent != root or video.suffix.lower() not in (".mp4", ".mkv", ".mov") or not video.is_file():
            return None
        cap = cv2.VideoCapture(str(video))
        try:
            if not cap.set(cv2.CAP_PROP_POS_MSEC, 1000 * page["t_picked"]):
                return None
            ok, full = cap.read()
            if not ok:
                return None
        finally:
            cap.release()
        h, w = full.shape[:2]
        # Wholeboard stores screen coordinates on the 960 x 540 analysis canvas.
        if abs(w/h - 16/9) > .02:
            return None
        x, y, r, b = [round(v * w / 960) for v in prev["rect"]]
        if not (0 <= x < r <= w and 0 <= y < b <= h and 1.2 <= (r-x)/(b-y) <= 1.9):
            return None
        slide = full[y:b, x:r]
        bh, bw = board.shape[:2]
        if (min(bh, bw) < 150 or bw > r-x or bh > b-y
                or bw*bh > .72*(r-x)*(b-y) or np.std(board) < 10):
            return None
        match = cv2.matchTemplate(slide, board, cv2.TM_CCOEFF_NORMED)
        _, score, _, (u, v) = cv2.minMaxLoc(match)
        if score >= .98 and cv2.absdiff(slide[v:v+bh, u:u+bw], board).mean() <= 3:
            return slide
    except (OSError, ValueError, TypeError, AttributeError, KeyError, StopIteration, cv2.error):
        pass
    return None


def chalk_set_box(frame, box):
    """For a single chalk set with a marked neighbourhood, retain the original strokes."""
    import cv2
    import numpy as np
    if not isinstance(box,(list,tuple)) or len(box)!=4 or not all(type(n) is int for n in box):
        return
    x,y,r,b = box
    h,w = frame.shape[:2]
    if not (0<=x<r<=w and 0<=y<b<=h and r-x>=55 and b-y>=45):
        return
    gray = cv2.cvtColor(frame[y:b,x:r], cv2.COLOR_BGR2GRAY)
    ink = cv2.subtract(gray,cv2.GaussianBlur(gray,(0,0),4))
    mask = cv2.morphologyEx((ink>7).astype("uint8"),cv2.MORPH_CLOSE,np.ones((3,3),np.uint8))
    contours,_ = cv2.findContours(mask,cv2.RETR_LIST,cv2.CHAIN_APPROX_SIMPLE)
    shapes = []
    for curve in contours:
        l,t,u,v = cv2.boundingRect(curve)
        area = cv2.contourArea(curve)
        if min(u,v)>=10 and .52<=u/v<=1.75 and .55*u*v<=area<=.94*u*v:
            shapes.append((area,l,t,u,v))
    if not shapes:
        return
    largest,l,t,u,v = max(shapes)
    if min(u,v)<45 or largest<.035*gray.size:
        return
    # Both sides of one chalk outline have nearly identical centroids.
    nested = False
    for area,i,j,a,c in shapes:
        if abs(i+a/2-l-u/2)>.49*u or abs(j+c/2-t-v/2)>.49*v:
            if area>=.17*largest:
                return
        elif .025*largest<=area<=.27*largest:
            nested = True
    if not nested:
        return
    margin = round(.18*max(u,v))
    top = max(0,y+t-margin)
    bottom = min(h,y+t+v+margin)
    if y+t <= margin:
        bottom = min(b,y+t+v+2*margin)
    return (max(0,x+l-margin), top, min(w,x+l+u+margin), bottom)

def chalk_axis_box(frame, box, number_line=False):
    """Locate an axis inside a wide chalkboard detection, retaining tick labels."""
    import cv2
    import numpy as np
    if not isinstance(box, (tuple, list)) or len(box) != 4 or not all(type(v) is int for v in box):
        return None
    left, top, right, bottom = box
    h, w = frame.shape[:2]
    bw, bh = right-left, bottom-top
    if not (0 <= left < right <= w and 0 <= top < bottom <= h and min(bw,bh) >= 80):
        return None
    if not number_line and bw < 2.25*bh:
        return None
    # Reject rails, board edges and underlined text in adjacent columns.
    paper = (frame[:,:,1].astype(np.int16)-frame[:,:,2] > 8)
    if paper.mean() < .45:
        return None
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    chalk = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9,9)))
    strokes = (chalk > 30).astype("uint8")
    lines = cv2.HoughLinesP(strokes, 1, np.pi/360, 30, minLineLength=38, maxLineGap=6)
    # Include faint axes split by ticks: follow short gaps, never join separate plots.
    mask = cv2.dilate(strokes, np.ones((4,1),np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((1,6),np.uint8))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, np.ones((1,45),np.uint8))
    lines = list(lines) if lines is not None else []
    for x,y,dx,dy,_ in cv2.connectedComponentsWithStats(mask)[2][1:]:
        if dy<13:
            lines.append(np.array([x,y+dy//2,x+dx,y+dy//2]))
    candidates = []
    for segment in lines:
        x, y, u, v = map(int, segment.ravel())
        a, b = sorted((x,u))
        mid = (y+v)//2
        if not (left <= (x+u)/2 <= right and max(12,top-bh*.15) <= mid < min(h-12,bottom)
                and abs(y-v) < .14*(b-a) and b-a >= max(.28*bh, 50)
                and paper[mid-8:mid-4,a:b].mean() > .5
                and paper[mid+5:mid+9,a:b].mean() > .5
                and b-a < max(200,.76*bw)):
            continue
        if number_line:
            # A fraction bar or underline has writing directly above it.
            if strokes[mid-12:mid-5,a:b].sum() > .7*(b-a) or (a+b)/2 > right-.15*bw:
                continue
        else:
            # An abscissa has a crossing vertical stroke, unlike a fraction bar.
            roi = strokes[max(0,mid-int(.4*bh)):min(h,mid+int(.4*bh)),a:b]
            strength = cv2.dilate(roi, np.ones((1,5),np.uint8)).sum(axis=0)
            if strength.max() < .24*bh:
                continue
        candidates.append((b-a,a,mid,b))
    if not candidates:
        return None
    length, a, y, b = max(candidates)
    if any(n >= .85*length and (r<a or l>b) for n,l,_,r in candidates):
        return None
    if number_line:
        if bw < 1.45*bh and top+.15*bh < y < bottom-.15*bh:
            return None
        margin = int(length*.29)
        return (max(0,a-margin), max(0,y-int(.17*length)),
                min(w,b+margin), min(h,y+min(int(.36*length),max(26,int(.15*bh)))))
    # Preserve the full vertical range of a function plot.
    margin = int(.25*length)
    l, r = max(0,a-margin), min(w,b+margin)
    if r-l > .8*bw:
        return None
    counts = strokes[top:bottom,l:r].sum(axis=1)
    active = np.flatnonzero(counts >= 4)
    # Ignore an isolated rail below a broad blank strip under the graph.
    for end, nxt in zip(active,active[1:]):
        if end > y-top and nxt-end > bh*.3 and nxt > bh*.9:
            bottom = top+int(end)+12
            break
    return l, top, r, bottom


def comparison_box(frame, box):
    """Grow one isolated panel only when a centered arrow joins two outlined boxes."""
    import cv2
    import numpy as np
    h, w = frame.shape[:2]
    x, y, r, b = box
    if not (0 <= x < r <= w and 0 <= y < b <= h and min(r-x, b-y) >= 80):
        return None
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    if np.median(gray[::8, ::8]) < 190:
        return None
    contours = cv2.findContours((gray < 175).astype("uint8"), cv2.RETR_EXTERNAL,
                                cv2.CHAIN_APPROX_SIMPLE)[0]
    panels, arrows = [], []
    for contour in contours:
        a, c, width, height = cv2.boundingRect(contour)
        if (.62 < width/(r-x) < 1.4 and .65 < height/(b-y) < 1.4
                and abs(c+height/2-(y+b)/2) < .12*height
                and cv2.contourArea(contour) > .93*width*height):
            panels.append((a, c, a+width, c+height))
        elif 4*height < width < 18*height and height >= 4:
            arrows.append((a+width/2, c+height/2, width))
    pairs = []
    for left, right in zip(sorted(panels), sorted(panels)[1:]):
        gap = right[0]-left[2]
        if not .4*(r-x) < gap < 1.6*(r-x):
            continue
        if not any(abs((p[0]+p[2]-x-r)/2) < .14*(r-x) for p in (left, right)):
            continue
        if any(abs(u-(left[2]+right[0])/2) < .12*gap and abs(v-(y+b)/2) < .1*(b-y)
               and .2*gap < length < .7*gap for u, v, length in arrows):
            # Canonical borders for either half of the same comparison. Leave a gap
            # before any separate label below the boxes, never a sliver of text.
            pairs.append((max(0,left[0]-8), max(0,min(left[1],right[1])-8),
                          min(w,right[2]+8), min(h,max(left[3],right[3])+6)))
    return pairs[0] if len(pairs) == 1 else None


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


def overlaps_neighbor(original, proposal, neighbors):
    """Reject extensions that newly cross the interior of a sibling detection."""
    for l, top, right, bottom in neighbors:
        if right <= l or bottom <= top:
            continue
        def area(bounds):
            a,c,d,e = bounds
            return max(0,min(d,right)-max(l,a))*max(0,min(e,bottom)-max(top,c))
        if area(proposal)-area(original) > .08*(right-l)*(bottom-top):
            return True
    return False


def framed_plot_box(frame, box, caption):
    """Find a dominant rectangular plot, including exterior ticks and legends."""
    import cv2
    import numpy as np
    import re

    if not re.search("趋势图|散点图|变化曲线|增长曲线|演化曲线|折线图|柱状图", caption or ""):
        return None
    H, W = frame.shape[:2]
    x,y,r,b = map(int,box)
    if not (H >= 360 and 0 <= x < r <= W and 0 <= y < b <= H and r-x >= .45*W):
        return None
    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    if np.median(gray[:H//20,::5]) < 210 or np.median(gray[::5,::5]) < 210:
        return None
    mask = (gray < 183).astype(np.uint8)
    frames = []
    for a,c,w,h,_ in cv2.connectedComponentsWithStats(mask)[2][1:]:
        if w < .54*W or h < .34*H or w > .94*W or h > .85*H:
            continue
        if min(a+w,r)-max(x,a) < .62*w or min(c+h,b)-max(y,c) < .62*h:
            continue
        crop = mask[c:c+h,a:a+w]
        # Require all four borders, not just long curves or table text.
        dh,dw = max(4,h//40),max(4,w//40)
        if all(strip.max(axis=0).mean() > .92 for strip in
               (crop[:dh],crop[-dh:],crop[:,:dw].T,crop[:,-dw:].T)):
            frames.append((a,c,w,h))
    if len(frames)!=1:
        return None
    a,c,w,h = frames[0]
    margin = max(5,int(.013*H))
    if x<a-margin and y<c-margin and r>a+w+margin and b>c+h+margin:
        return None
    # The legend can sit outside the axes. Stop at broad horizontal gutters.
    rows = mask.sum(axis=1)
    top, bottom = min(y,c), max(b,c+h)
    for step, pos in ((-1,top),(1,bottom)):
        stop = max(0,pos-H//8) if step<0 else min(H,pos+H//8)
        quiet = 0
        if step == 1 and pos > .92*H:
            continue
        for k in range(pos,stop,step):
            quiet = quiet+1 if rows[k] < 3 else 0
            if quiet > .027*H:
                break
            if step<0:
                top = k
            else:
                bottom = k+1
    cols = np.flatnonzero(mask[top:bottom].sum(axis=0)>2)
    if not len(cols):
        return None
    left,right = max(0,min(x,int(cols[0])-margin)), min(W,max(r,int(cols[-1])+margin))
    return [left, int(top), right, int(bottom)]


def chart_row_box(frame, box, caption):
    """Restore a cropped row only when the slide and the explicit panel count agree."""
    import cv2
    import numpy as np
    import re

    count = re.search(r"(?<![第\d])([三四五六3-6])(?:个|幅|组|张)[^，。；\n]{0,18}(?:坐标图|曲线图|函数图)", caption or "")
    if not count:
        return None
    expected = "三四五六".index(count[1]) + 3 if count[1] in "三四五六" else int(count[1])
    x, y, r, b = map(int, box)
    H, W = frame.shape[:2]
    h = b-y
    if not (0 <= x < r <= W and 0 <= y < b <= H and h >= 100 and r-x >= 1.6*h):
        return None
    gray = cv2.cvtColor(frame[y:b], cv2.COLOR_BGR2GRAY)
    paper = np.median(gray[::6, ::6])
    if paper < 190:
        return None
    ink = (gray < paper-65).astype(np.uint8)
    components = cv2.connectedComponentsWithStats(ink)[2][1:]
    panels = sorted((int(a),int(c),int(w),int(v)) for a,c,w,v,_ in components
                    if v >= .48*h and w >= .38*h)
    if len(panels) != expected:
        return None
    # Axis-like components have a long left upright and a bottom baseline.
    for a,c,w,v in panels:
        chart = ink[c:c+v, a:a+w]
        if (chart[:, :w//5].mean(axis=0).max() < .65 or chart[-v//5:].mean(axis=1).max() < .36
                or chart.mean() > .25 or c == 0 or c+v >= h):
            return None
    for values in list(zip(*panels))[1:]:
        if max(values)-min(values) > .12*h:
            return None
    spacing = np.diff([p[0] for p in panels])
    if spacing.max() > 1.2*spacing.min() or spacing.min() < max(p[2] for p in panels):
        return None
    first, last = panels[0], panels[-1]
    if not (first[0] < x < first[0]+first[2] or last[0] < r < last[0]+last[2]):
        return None
    if x > first[0]+first[2] or r < last[0]:
        return None
    # Include the y-axis symbol and the right arrow label. Do not grow vertically.
    pad = int(.13*h)
    return [max(0, min(x, first[0]-pad)), y, min(W, max(r, last[0]+last[2]+pad)), b]


def complete_diagram_box(frame, box, neighbors=()):
    """Recover a severed diagram on a light slide. Require continuous ink
    across a crop edge and a quiet gutter beyond every newly included label.
    Coordinates and returned pixels always refer to the unscaled source.
    """
    import cv2
    import numpy as np

    H, W = frame.shape[:2]
    x, y, r, b = box
    w, h = r-x, b-y
    if not (0 <= x < r <= W and 0 <= y < b <= H and min(w, h) >= 85):
        return None
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    paper = np.median(gray[::8, ::8])
    if paper < 195:
        return None
    mask = (gray < paper-35).astype(np.uint8)
    if mask[y:b, x:r].mean() > .38:
        return None
    ink = cv2.dilate(mask, np.ones((3, 3), np.uint8))
    stats = cv2.connectedComponentsWithStats(ink)[2][1:]
    a,c,d,e = x,y,r,b
    # Preserve small cut labels too. They must actually cross the boundary,
    # since glyphs from nearby paragraphs can merely graze its exterior.
    for u,v,width,height,area in stats.tolist():
        s, t = u+width, v+height
        if area < 30:
            continue
        overlap = max(0,min(s,r)-max(u,x))*max(0,min(t,b)-max(v,y))
        if max(x-u,y-v,s-r,t-b) <= 2:
            continue
        if max(width/w, height/h) < .18:
            if overlap < width*height*.43 or min(width,height) < 6:
                continue
        elif (overlap < width*height*.42 and not
              (height>.5*h and width<.15*w and overlap>=.20*width*height)):
            continue
        # Ignore clipped source components unless only dilation, not the
        # original figure, touches the frame edge.
        if ((u<=0 and x>.03*w and mask[v:t,0].any())
                or (s>=W and W-r>.03*w and mask[v:t,-1].any())
                or (v<=0 and y>.03*h and mask[0,u:s].any())
                or (t>=H and mask[-1,u:s].any())):
            continue
        a,c,d,e = min(a,u),min(c,v),max(d,s),max(e,t)
    # When two neighbouring figures have overlapping detector boxes, a
    # short border fragment can belong entirely to the sibling. Split along
    # a substantial blank column, only if all removed ink is in that sibling.
    for l,top,right,bottom in neighbors:
        if min(b,bottom)-max(y,top)<.8*h:
            continue
        occupied = mask[y:b,:].any(axis=0)
        gaps = np.flatnonzero(np.diff(np.r_[False, ~occupied, False])).reshape(-1,2)
        for lo,hi in gaps.tolist():
            if hi-lo < .08*w or top>y:
                continue
            if (lo<=l<=hi<r and (lo+hi)/2 >= x+.65*w and right>r and d==r and occupied[hi:r].any()
                    and not mask[max(y,bottom):b,hi:r].any()):
                d = (lo+hi)//2
            if (x<lo<=right<=hi and (lo+hi)/2 <= x+.35*w and l<x and a==x and occupied[x:lo].any()
                    and not mask[max(y,bottom):b,x:lo].any()):
                a = (lo+hi)//2
    if (a,c,d,e) == (x,y,r,b):
        return None

    # Include detached axis labels and legend text. Stop before a neighbouring
    # column, next problem or subtitles. Never accept a partial expansion.
    gap = max(8, round(min(w,h)*.044))
    def extend(line, edge, sign, *, bottom_edge=False):
        out = line[edge:] if sign>0 else line[:edge][::-1]
        gaps = np.flatnonzero(np.diff(np.r_[False, out==0, False])).reshape(-1,2)
        for lo, hi in gaps:
            # A slide's lowest rows may contain subtitles or player controls.
            # A short blank strip here is a stronger separator than the usual
            # axis-label gap. Limit this check to the bottom, never the sides.
            footer = bottom_edge and edge+hi>.94*H
            if hi-lo >= (min(gap,6) if footer else gap) or hi == len(out):
                # Stop at the leading edge of the gutter. Advancing halfway
                # on every pass would shrink the visible gap, crossing it on
                # the next pass and eventually swallowing a neighbouring row.
                return edge + sign*int(lo)
        return edge + sign*len(out)
    for _ in range(3):
        prev = a,c,d,e
        cols = mask[c:e].any(axis=0)
        if a<x or cols[max(0,a-2):a+2].any():
            left = extend(cols,a,-1)
            # Several lines of explanatory text crossing this same edge
            # need their starts too, as long as the entire band is isolated.
            paragraph = mask[y:b,max(0,x-10):x+10].any(axis=1)
            bands = np.flatnonzero(np.diff(np.r_[False,paragraph,False])).reshape(-1,2)
            if (left >= x-.22*w or a < x-.22*w or
                    (left>0 and sum(hi-lo>h*.04 for lo,hi in bands)>=3)):
                a = left
        if d>r or cols[d-2:d+2].any():
            right = extend(cols,d,1)
            if right <= r+.22*w or d > r+.22*w:
                d = right
        rows = mask[:,a:d].any(axis=1)
        if c<y or rows[max(0,c-2):c+2].any():
            top = extend(rows,c,-1)
            if top >= y-.16*h or c < y-.16*h:
                c = top
        if e>b or rows[e-2:e+2].any():
            bottom = extend(rows,e,1,bottom_edge=True)
            if bottom <= b+.20*h or e > b+.20*h:
                e = bottom
        if prev == (a,c,d,e):
            break
    if (d-a)*(e-c) > 2.25*w*h or d-a>2*w or e-c>2*h:
        return None
    # Small inset of blank paper, without collecting neighbouring lettering.
    pad = max(3, gap//3)
    while pad and (mask[max(0,c-pad):c,a:d].any() or mask[e:e+pad,a:d].any()
                   or mask[c:e,max(0,a-pad):a].any() or mask[c:e,d:d+pad].any()):
        pad -= 1
    expanded = max(0,a-pad),max(0,c-pad),min(W,d+pad),min(H,e+pad)
    if overlaps_neighbor(box, expanded, neighbors):
        return None
    return expanded
