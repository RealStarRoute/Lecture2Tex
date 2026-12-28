"""Check occupation plots against the exact integer partition table in the same example."""
from collections import Counter
import json
from math import comb, factorial, prod
from pathlib import Path
import re
import shutil
from tempfile import NamedTemporaryFile


def distribution(frame):
    """Read isolated cyan markers on a single, regularly spaced ladder, bottom line = 0."""
    import cv2
    import numpy as np
    if frame is None or not 0.65 < frame.shape[1] / frame.shape[0] < 1.4:
        return ()
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    bars = np.flatnonzero((gray < 165).sum(axis=1) > .4*w)
    if not bars.size:
        return ()
    lines = np.array([row.mean() for row in np.split(bars, np.where(np.diff(bars)>1)[0]+1)])
    if len(lines)<5:
        return ()
    pitch = np.median(np.diff(lines))
    # A row through several markers may fail the dark-pixel threshold.
    gaps = np.flatnonzero(abs(np.diff(lines) - 2*pitch) < .22*pitch)
    if len(gaps)==1:
        j = int(gaps[0])
        lines = np.insert(lines,j+1,(lines[j]+lines[j+1])/2)
    if pitch < 7 or lines[-1]-lines[0]<.52*h or max(abs(np.diff(lines)-pitch))>.26*pitch:
        return ()
    b, g, r = cv2.split(frame.astype('int16'))
    mask = ((b-r>65) & (g-r>40)).astype('uint8')
    # A horizontal grid line through a marker can divide it into two components.
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((max(3, round(.2*pitch)),1),np.uint8))
    dots = cv2.connectedComponentsWithStats(mask)[2][1:]
    levels = []
    for x,y,width,height,area in dots:
        if area < 4:
            continue
        if (not .4*pitch < width < 1.1*pitch or not .23*pitch < height < .89*pitch
                or width < height or area < .45*width*height or x < w*.16 or x+width>=w):
            return ()
        center = y+(height-1)/2
        level = int(abs(lines[::-1]-center).argmin())
        if abs(lines[-1-level]-center)>.24*pitch:
            return ()
        levels.append(level)
    return tuple(sorted(levels,reverse=True))


_CHART = re.compile(
    r"(?m)^\\begin\{center\}\n\\includegraphics[^\n]*\{(pictures/fig_\d+(?:_\w+)?\.png)\}\n"
    r"(?P<label>.*?\\quad PPT：)(?P<caption>[^\\\n]*?能级[^\n]*?) (?P<stamp>\\tstamp[^\n]*)\n"
    r"\\end\{center\}\n+(?P<readout>\\tsmarkcopy\{[\d:]+\}\{图中[^\n]*)$"
)


def _merge_repeated_pairs(lecture, tex):
    """Keep the clearer repeat of an entire comparison, never dedup by W alone."""
    from slide_variants import _ART
    import cv2
    import numpy as np

    if re.search(r"\\\w*ref\*?[\[{]fig:|(?<!\{)图\s*\d", tex):
        return tex

    def decode(m, table):
        path = lecture / m["file"]
        if not path.is_file() or not path.stat().st_size:
            return
        img = cv2.imdecode(np.fromfile(str(path),np.uint8),1)
        levels = distribution(img)
        if not 3 <= len(levels) <= 12 or len(set(levels)) < 2:
            return
        row = ",".join(map(str, levels))
        counts = Counter(levels)
        weight = factorial(len(levels)) // prod(factorial(k) for k in counts.values())
        if not re.search(r"(?m)^\\\(" + row + rf"\\\) & {weight} & {counts[0]} & {weight*counts[0]} \\\\$", table):
            return
        if any(int(n) != weight for n in re.findall(r"[（(](\d+)[）)]", m["caption"])):
            return
        # Verify that the chart itself agrees, including grid and marker positions.
        ink = (cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) < 180).astype("uint8")
        frames = [cv2.boundingRect(c) for c in cv2.findContours(
            ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]
            if cv2.contourArea(c) > .33*ink.size]
        if len(frames) != 1:
            return
        x,y,w,h = frames[0]
        if min(x,y,img.shape[0]-h-y,img.shape[1]-w-x) < 3:
            return
        crop = img[y:y+h,x:x+w]
        small = cv2.resize(crop, (64,80), interpolation=cv2.INTER_AREA)
        return levels, weight, w*h, cv2.GaussianBlur(small,(5,5),1)

    arts = list(_ART.finditer(tex))
    for i in range(len(arts)-3):
        a,b,c,d = arts[i:i+4]
        if tex[a.end():b.start()].strip() or tex[c.end():d.start()].strip():
            continue
        between = tex[b.end():c.start()].strip()
        if not (re.match(r"\\tsmarkcopy\{[\d:]+\}\{(?:这)?两(?:幅)?图", between)
                and "能级" in between and "蓝点" in between and len(between) < 450
                and not re.search(r"\\(?:begin|end|include|.*section)|上图|下图|前两|后两|左图|右图", between)):
            continue
        start = tex.rfind("个人票数（降序）", 0, a.start())
        if start < 0 or a.start()-start > 8000 or re.search(
                r"\\section|\\begin\{(?:exercise|example)|费米|玻色", tex[start:a.start()]):
            continue
        # Only replace descriptive captions. Nothing may assert a new condition.
        if not all(re.fullmatch(
                r"(?:标题为\s*[（(]\d+[）)]\s*的散点图|能级(?:分布)?示意图)，纵轴(?:刻度|标度为|为能量)"
                r"\s*(?:\$?0\$?\s*至\s*)?\$?\d*E\$?，(?:含|分布有|蓝点表示)"
                r"(?:若干|[一二三四五六七八九十\d]+个)?(?:蓝色数据点|蓝色圆点|粒子占据状态)。",
                m["caption"]) for m in (a,b,c,d)):
            continue
        table = tex[start:a.start()].split(r"\end{tabular}",1)[0]
        decoded = [decode(m,table) for m in (a,b,c,d)]
        if any(v is None for v in decoded) or decoded[0][0] == decoded[1][0]:
            continue
        if not all(new[0] == old[0] and new[2] > old[2] and
                   cv2.matchTemplate(old[3],new[3],cv2.TM_CCOEFF_NORMED)[0,0] > .85
                   for old,new in zip(decoded[:2],decoded[2:])):
            continue
        out = []
        for old,new,(_,weight,_,_) in zip((a,b),(c,d),decoded[2:]):
            axis = re.search(r"纵轴[^，]+",old["caption"])[0]
            caption = rf"能级占据示意图，{axis}，蓝点表示粒子，微观态数 \(W={weight}\)。"
            out.append(new[0].replace(new["caption"], caption).replace(
                new["stamp"],old["stamp"]+" "+new["stamp"]))
        from figure_numbering import renumber_and_sync_figures
        return renumber_and_sync_figures(tex[:a.start()] + "\n\n".join(out)
                                         + "\n\n" + between + "\n" + tex[d.end():])
    return tex


def _matches_partition_grid(frame, rows):
    """Verify every plotted occupation vector against the table, not just the count."""
    import cv2
    import numpy as np
    if not 6 <= len(rows) <= 60 or len(rows) != len(set(rows)):
        return False
    h,w = frame.shape[:2]
    ink = (cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) < 198).astype("uint8")
    panels = []
    for c in cv2.findContours(ink, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,a,b = cv2.boundingRect(c)
        if .55*b < a < 1.1*b and b > .1*h and cv2.contourArea(c) > .72*a*b:
            panels.append((x,y,a,b))
    if len(panels) != len(rows):
        return False
    height = np.median([b for _,_,_,b in panels])
    actual = []
    for x,y,a,b in panels:
        # Include the baseline dots even when they extend below the last line.
        left, pad = round(.25*a), round(.04*b)
        if (abs(height-b) > .07*height or min(x-left,y-pad,w-x-a-pad,h-y-b-pad)<0):
            return False
        levels = distribution(frame[y-pad:y+b+pad,x-left:x+a+pad])
        if not levels:
            return False
        actual.append(levels)
    return sorted(actual) == sorted(rows)


def _probability_panel(frame, boxes):
    """Locate one framed chart with a descending blue trace across both cuts."""
    import cv2
    import numpy as np
    gray = cv2.cvtColor(frame,cv2.COLOR_BGR2GRAY)
    light = cv2.morphologyEx((gray > 170).astype("uint8"),cv2.MORPH_CLOSE,np.ones((7,7),np.uint8))
    panels = []
    for x,y,w,h,area in cv2.connectedComponentsWithStats(light)[2][1:]:
        if w < 160 or h < 200 or area < .8*w*h or not .45 < w/h < 1.6:
            continue
        if not all(min(x+w,r)-max(x,l) > .85*(r-l) and min(y+h,b)-max(y,t) > .85*(b-t)
                   for l,t,r,b in boxes):
            continue
        top, bottom = boxes
        if not (top[1] < y+.2*h and bottom[3] > y+.85*h
                and y+.25*h < bottom[1] < top[3] < y+.8*h):
            continue
        image = frame[y:y+h,x:x+w]
        blue,green,red = cv2.split(image.astype("int16"))
        mask = (blue-red>60) & (blue-green>22)
        overlap = mask[bottom[1]-y:top[3]-y, max(top[0],bottom[0],x)-x:min(top[2],bottom[2])-x]
        if not overlap.size or overlap.any(axis=1).mean() < .45:
            continue
        rows,cols = np.nonzero(mask)
        if (np.unique(rows).size < .5*h or np.ptp(cols) < .4*w
                or np.corrcoef(cols,rows)[0,1] < .85):
            continue
        # Both fragments must be parts of the same axes, not two stacked plots.
        ink = gray[y:y+h,x:x+w] < 165
        vertical = np.flatnonzero(ink[:,5:-5].mean(axis=0) > .65)+5
        horizontal = np.flatnonzero(ink[5:-5].mean(axis=1) > .5)+5
        if (vertical.size and horizontal.size and np.ptp(horizontal) < .04*h
                and np.ptp(vertical) < .04*w and vertical[0] < .45*w and horizontal[0] > .75*h):
            panels.append(image)
    return panels[0] if len(panels)==1 else None


def _restore_split_curve(lecture, tex, pics):
    from slide_variants import _ART
    from figure_numbering import renumber_and_sync_figures
    import cv2
    import numpy as np
    if re.search(r"\\\w*ref\*?[\[{]fig:|(?<!\{)图\s*\d|上图和下图|两幅图分别",tex):
        return tex
    arts = list(_ART.finditer(tex))
    for a,b in zip(arts,arts[1:]):
        if (tex[a.end():b.start()].strip()
                or a["stamp"].split("}",1)[0] != b["stamp"].split("}",1)[0]
                or not re.fullmatch(r"概率随能量增加而减小的曲线局部，纵轴范围 \$[\d.]+\$ 至 \$[\d.]+\$。",a["caption"])
                or not re.fullmatch(r"概率随能量增加(?:呈指数衰减|而减小)的曲线图。",b["caption"])):
            continue
        pair = [pics.get(str(int(m["id"])),{}) for m in (a,b)]
        src = str(pair[0].get("source_image") or "").replace("\\","/")
        boxes = [p.get("bbox_refined") for p in pair]
        if (not re.fullmatch(r"boards/[\w.-]+\.png",src)
                or not all(p.get("source_image")==pair[0]["source_image"]
                           and p.get("figure_mode")=="ppt-direct"
                           and (p.get("refine") or {}).get("complete") is False for p in pair)
                or not all(isinstance(box,list) and len(box)==4
                           and all(isinstance(v,int) and v>=0 for v in box) for box in boxes)):
            continue
        try:
            frame = cv2.imdecode(np.fromfile(str(lecture/src),np.uint8),1)
            if frame is None or not all(np.array_equal(
                cv2.imdecode(np.fromfile(str(lecture/m["file"]),np.uint8),1),frame[y:v,x:u])
                    for m,(x,y,u,v) in zip((a,b),boxes)):
                continue
            panel = _probability_panel(frame, boxes)
            if panel is None:
                continue
            name = f'pictures/fig_{a["id"]}_curve.png'
            target = lecture/name
            with NamedTemporaryFile(dir=target.parent,delete=False) as stream:
                tmp = Path(stream.name)
            try:
                cv2.imencode(".png",panel)[1].tofile(str(tmp))
                tmp.replace(target)
            finally:
                tmp.unlink(missing_ok=True)
        except (OSError,cv2.error):
            continue
        complete = a[0].replace(a["file"],name).replace(a["caption"],"单粒子概率随能量增加而减小。")
        complete = complete.replace(a["stamp"], a["stamp"]+" "+b["stamp"])
        return renumber_and_sync_figures(tex[:a.start()]+complete+tex[b.end():])
    return tex


def _occupations_before(text):
    """Convert the nearest occupation table to per-particle levels.

    Two (n_0,...,n_k),W pairs can share a printed row. Counts alone are
    ambiguous; require the header, both conservation laws and each weight.
    """
    local = text[-8000:].rsplit(r"\section{",1)[-1]
    start = local.rfind(r"\begin{array}")
    # A histogram of W is not a second problem. Only look behind it when
    # *all* of its weights and multiplicities match the actual table below.
    hist = None
    summary = re.match(
        r"\\begin\{array\}\{[crl|]+\}W&([\d&]+)\\\\\\hline"
        r"\\text\{方案数\}&([\d&]+)\\end\{array\}",
        re.sub(r"\s+", "", local[start:]))
    if summary:
        weights, counts = (s.split("&") for s in summary.groups())
        if (len(weights) != len(counts) or len(set(weights)) != len(weights)
                or any(not re.fullmatch(r"[1-9]\d{0,19}", n) for n in weights+counts)):
            return []
        hist = dict(zip(map(int,weights), map(int,counts)))
        start = local.rfind(r"\begin{array}",0,start)
    if start<0:
        return []
    body,sep,after = local[start:].partition(r"\end{array}")
    if not sep or re.search(r"费米|玻色|反例|错误|\\begin\{problem\}",after):
        return []
    if after.count(r"\begin{array}") != int(hist is not None):
        return []
    # Do not reuse a distinguishable-particle table for a new statistics
    # problem. A comparison of the two conventions is explicitly labelled.
    if "不可分辨" in after and (not hist or not re.search(
            r"\\subsection\{可分辨与不可分辨粒子\}",after)
            or after.count(r"\subsection{") != 1):
        return []
    head,sep,body = re.sub(r"\s+", "", body).partition(r"\hline")
    headers = re.findall(r"\([nN]_0,\\(?:ldots|dots),[nN]_\{?(\d{1,2})\}?\)&W",head)
    if not sep or len(headers) not in (1,2) or len(set(headers))!=1:
        return []
    rows = []
    frequencies = Counter()
    for line in body.rstrip("\\").split(r"\\"):
        cells = line.split("&")
        if len(cells)!=2*len(headers):
            return []
        for counts,weight in zip(cells[::2],cells[1::2]):
            if not re.fullmatch(r"\(\d{1,2}(?:,\d{1,2})+\)",counts) or not re.fullmatch(r"\d{1,20}",weight):
                return []
            v = tuple(map(int,counts[1:-1].split(",")))
            if len(v)!=int(headers[0])+1 or not 1<=sum(v)<=60 or factorial(sum(v))!=int(weight)*prod(map(factorial,v)):
                return []
            state = tuple(i for i in reversed(range(len(v))) for _ in range(v[i]))
            if rows and (len(state)!=len(rows[0]) or sum(state)!=sum(rows[0])):
                return []
            rows.append(state)
            frequencies[int(weight)] += 1
    if hist is not None and frequencies != hist:
        return []
    return rows


def _problem_levels(before, after):
    """Before the table is generated, verify the actual question and solution total."""
    from occupation_validation import _partitions
    problem = before[-800:].rsplit(r"\begin{problem}",1)
    if len(problem)!=2 or not problem[1].strip().endswith(r"\end{problem}"):
        return []
    text = re.sub(r'\s+|\\[()]','',problem[1])
    m = re.search(r'在(\d{1,2})个可分辨粒子分布于(\d{1,2})E总能量',text)
    if not m or re.search('限制|仅限|至多|非等距|简并|反例|错误|费米|玻色',text):
        return []
    n,e = map(int,m.groups())
    if not (2<=n<=12 and 1<=e<=16):
        return []
    solution = re.sub(r'\s+|\\[()]','',after[:350])
    if f"全部{comb(e+n-1,n-1)}个微观态等概率出现" not in solution:
        return []
    return [tuple(reversed(row)) for row in _partitions(n,e)]


def _verified_probabilities(chart, rows):
    """Cross-check a table's companion scatter, without guessing tiny OCR digits."""
    import cv2
    import numpy as np
    n, energy = len(rows[0]), sum(rows[0])
    if n<2 or not 5 <= energy <= 16 or len(set(rows)) != len(rows):
        return
    totals = [0]*(energy+1)
    for state in rows:
        if len(state) != n or sum(state) != energy:
            return
        weight = factorial(n)//prod(map(factorial, Counter(state).values()))
        for i in state:
            totals[i] += weight
    if sum(totals) != n*comb(n+energy-1, energy):
        return
    gray = cv2.cvtColor(chart, cv2.COLOR_BGR2GRAY)
    h,w = gray.shape
    panels = sorted((x,y,a,b) for x,y,a,b,_ in
                    cv2.connectedComponentsWithStats((gray>165).astype('uint8'))[2][1:]
                    if a>.25*w and b>.55*h)
    if len(panels)!=2:
        return
    (l,t,u,v),(x,y,a,b) = panels
    if l+u>=x or abs(t-y)>.05*h or u>=a or v>=b:
        return
    dots = sorted((i+c/2,j+d/2) for i,j,c,d,_ in
                  cv2.connectedComponentsWithStats((gray<115).astype('uint8'))[2][1:]
                  if x+.25*a<i<x+a and y<j<y+.90*b and max(c,d)<.04*a)
    if len(dots)!=len(totals):
        return
    xs,ys = np.array(dots).T
    if (xs[-1]-xs[0]<.58*a or ys[-1]-ys[0]<.75*b
            or max(abs(xs-np.linspace(xs[0], xs[-1], len(xs))))>max(1.6,.012*a)):
        return
    predicted = np.interp(totals,[totals[-1],totals[0]],[ys[-1],ys[0]])
    if max(abs(ys-predicted))<=max(2,.016*b):
        return [k/sum(totals) for k in totals]


def _annotate_probabilities(lecture, tex, pics):
    from slide_variants import _ART
    import cv2
    import numpy as np

    def append(m):
        if m["caption"]!="数据表及对应的曲线图。":
            return m[0]
        pic = pics.get(str(int(m["id"])),{})
        if not (pic.get("refine") or {}).get("editor_table"):
            return m[0]
        nearby = tex[m.end():m.end()+1800].split(r"\section{",1)[0]
        grid = re.search(r"\{pictures/fig_(\d+)_levels\.png\}",nearby)
        if not grid or "p(E_i)" not in nearby[:180] or "概率" not in nearby[:180]:
            return m[0]
        rows = _occupations_before(tex[:m.start()])
        if not rows:
            return m[0]
        other = pics.get(str(int(grid[1])),{})
        sources = [str(p.get("source_image") or "").replace("\\","/") for p in (pic,other)]
        if not all(re.fullmatch(r"boards/[\w.-]+\.png",name) for name in sources):
            return m[0]
        try:
            frame, board, chart, displayed = [
                cv2.imdecode(np.fromfile(lecture/name,np.uint8),cv2.IMREAD_UNCHANGED)
                for name in (*sources,m["file"],grid[0][1:-1])]
            if (any(im is None or im.ndim!=3 or im.shape[2]!=3 for im in (frame,board,chart))
                    or not np.array_equal(displayed,board)
                    or not _matches_partition_grid(board,rows)
                    or any(u>v for u,v in zip(chart.shape,frame.shape))):
                return m[0]
            x,y = cv2.minMaxLoc(cv2.matchTemplate(frame,chart,cv2.TM_CCOEFF_NORMED))[3]
            if not np.array_equal(chart,frame[y:y+chart.shape[0],x:x+chart.shape[1]]):
                return m[0]
            values = _verified_probabilities(chart, rows)
        except (OSError, cv2.error):
            return m[0]
        if not values:
            return m[0]
        # State only the independently computed result, not what a thumbnail
        # supposedly says. Keep the image, figure number and playback link.
        note = "按权重复算，能级 0、1、2 的概率约为 " + "、".join(
            f"{p:.4f}" for p in values[:3]) + "。"
        return m[0].replace(m["caption"],note,1)

    return _ART.sub(append,tex)


def _restore_partition_grid(lecture, tex, *, grid_only=False):
    """Expand an incomplete multi-panel crop only from its own verified source."""
    from slide_variants import _ART
    import cv2
    import numpy as np
    manifest = lecture/"pictures.json"
    if not manifest.is_file():
        return tex
    try:
        pics = {str(p["id"]):p for p in json.loads(manifest.read_bytes())["pictures"]}
    except (OSError, ValueError, TypeError, KeyError):
        return tex

    def expand(m):
        if not re.fullmatch(r"(?:[一二三四五六七八九十\d]+个)?能级分布示意图(?:，显示粒子在不同能级的占据情况"
                            r"|，蓝点(?:代表|表示)粒子在不同能级上的占据情况"
                            r"|，展示粒子在不同能级上的排布方式|，纵轴为能量\s*\$E\$，蓝点表示粒子占据状态)?。",m["caption"]):
            return m[0]
        pic = pics.get(str(int(m["id"])),{})
        src = str(pic.get("source_image") or "").replace("\\","/")
        if (not re.fullmatch(r"boards/[\w.-]+\.png",src)
                or pic.get("figure_mode") != "ppt-direct"
                or (pic.get("refine") or {}).get("complete") is not False):
            return m[0]
        start = tex.rfind("个人票数（降序）",0,m.start())
        table_reference = "表中 "
        if start >= 0 and m.start()-start <= 8000 and r"\section{" not in tex[start:m.start()]:
            table = tex[start:m.start()].split(r"\end{tabular}",1)[0]
            rows = [tuple(map(int, row.split(","))) for row in re.findall(
                r"(?m)^\\\((\d+(?:,\d+)+)\\\) & \d+ & \d+ & \d+ \\\\$",table)]
        else:
            rows = _occupations_before(tex[:m.start()])
            if not rows and 'n_0,' not in tex[:m.start()].rsplit(r"\begin{array}",1)[-1].lower():
                rows = _problem_levels(tex[:m.start()],tex[m.end():])
                table_reference = "全部 "
        if not rows:
            return m[0]
        path = lecture/src
        if not path.is_file() or not (lecture/m["file"]).is_file():
            return m[0]
        try:
            frame = cv2.imdecode(np.fromfile(str(path),np.uint8),1)
            crop = cv2.imdecode(np.fromfile(str(lecture/m["file"]),np.uint8),1)
            if (frame is None or crop is None or crop.size > .65*frame.size
                    or any(u>v for u,v in zip(crop.shape,frame.shape))
                    or not _matches_partition_grid(frame, rows)):
                return m[0]
            x,y = cv2.minMaxLoc(cv2.matchTemplate(frame,crop,cv2.TM_CCOEFF_NORMED))[3]
            if not np.array_equal(crop,frame[y:y+crop.shape[0],x:x+crop.shape[1]]):
                return m[0]
            # Keep the source pixels, ID and clock. Never overwrite a partial input.
            name = f'pictures/fig_{m["id"]}_levels.png'
            target = lecture/name
            with NamedTemporaryFile(dir=target.parent,delete=False) as stream:
                tmp = Path(stream.name)
            try:
                shutil.copyfile(path,tmp)
                tmp.replace(target)
            finally:
                tmp.unlink(missing_ok=True)
        except (OSError, cv2.error):
            return m[0]
        return m[0].replace(m["file"],name).replace(m["caption"],
            f"能级分布示意图，展示{table_reference}{len(rows)} 种占据方案。")
    tex = _ART.sub(expand,tex)
    if "_levels.png}" in tex and "数据表及对应的曲线图。" in tex:
        tex = _annotate_probabilities(lecture,tex,pics)
    return tex if grid_only else _restore_split_curve(lecture,tex,pics)


def _coin_panel(frame):
    """Recover three superimposed peaks and their colour key, excluding the video inset."""
    import cv2
    import numpy as np
    if frame is None:
        return
    hue, sat, val = cv2.split(cv2.cvtColor(frame, cv2.COLOR_BGR2HSV))
    masks = [(hue > lo) & (hue < hi) & (sat > 90) & (val > 125)
             for lo,hi in ((8,28),(75,100),(128,165))]
    parts = [cv2.connectedComponentsWithStats(m.astype('uint8'))[2][1:] for m in masks]
    # The narrowest curve is connected to the coloured baseline.
    peaks = [(x,y,w,h) for x,y,w,h,a in parts[-1] if h>130 and 1.2<w/h<1.8 and .01<a/(w*h)<.10]
    if len(peaks)!=1:
        return
    x,y,w,h = peaks[0]
    keys = []
    previous = w
    for mask, components in zip(masks,parts):
        key = [(u,v,b,d) for u,v,b,d,a in components
               if x+w < u < x+1.2*w and y<v<y+.78*h and .15*w<b<.5*w
               and .12*h<d<.23*h and a>.65*b*d]
        if len(key)!=1:
            return
        keys.append(key[0])
        # Check both arms of each peak at half height and their common apex.
        band = mask[y+int(.44*h):y+int(.55*h),x:x+w]
        if not band.size or not mask[y:y+int(.1*h),x+int(.43*w):x+int(.57*w)].any():
            return
        arms = np.flatnonzero(band.any(axis=0))
        if (not arms.size or not arms[0]<w/2<arms[-1]
                or abs(arms[0]+arms[-1]-w)>.04*w or np.ptp(arms)>.7*previous):
            return
        previous = np.ptp(arms)
    if any(abs(u-a)>.02*w or not .23*h<d-v<.38*h for (u,v,_,_), (a,d,_,_) in zip(keys,keys[1:])):
        return
    left,top = x-round(.37*w),y-round(.335*h)
    right,bottom = max(u+b for u,v,b,d in keys)+round(.04*w),y+round(1.59*h)
    if left<0 or top<0 or bottom>frame.shape[0] or right>frame.shape[1]:
        return
    panel = frame[top:bottom,left:right].copy()
    # Only mask the region above the key when blank gutters isolate it from all plot ink.
    col = x+w+round(.04*w)-left
    row = keys[0][1]-round(.04*h)-top
    bg = int(np.median(panel))
    def blank(region):
        return region.size and np.abs(region.astype("int16")-bg).max()<22
    if bg<185 or not blank(panel[:row,col-5:col]) or not blank(panel[row:row+5,col:]):
        return
    panel[:row,col:] = bg
    if all(blank(edge) for edge in (panel[:4],panel[-4:],panel[:,:4],panel[:,-4:])):
        return panel


def _restore_coin_plot(lecture, tex):
    if "硬币" not in tex or "三条曲线" not in tex:
        return tex
    import cv2
    import numpy as np
    from figure_numbering import renumber_and_sync_figures
    matches = list(re.finditer(
        r"(?m)^\\tsmarkcopy\{[\d:]+\}\{当硬币数 [^%\n]{1,180}峰值归一化[^%\n]{1,180}"
        r"\\tsmarkcopy\{([\d:]+)\}\{(图中给出 [^%\n。]{1,100}三条曲线)[^%\n]*$",tex))
    if len(matches)!=1:
        return tex
    match = matches[0]
    nearby = re.split(r"\\(?:sub)*section\{",tex[:match.start()])[-1]
    nearby += re.split(r"\\(?:sub)*section\{",tex[match.end():])[0]
    if r"\includegraphics" in nearby or "正面" not in match[0]:
        return tex
    values = re.findall(r"N\s*=\s*(\d+)",match[2])
    if len(values)!=3 or not all(int(a)<int(b) for a,b in zip(values,values[1:])):
        return tex
    fallback = tex[:match.start(2)]+"课件"+tex[match.start(2):]
    if (r"\tstamp{" not in tex or re.search(r"\\\w*ref\*?[\[{]fig:|(?<!\{)图\s*\d",tex)
            or not re.fullmatch(r"(?:\d{1,2}:)?[0-5]\d:[0-5]\d",match[1])):
        return fallback
    try:
        blocks = {}
        for section in json.loads((lecture/"fuse.json").read_bytes())["sections"]:
            for b in section["blocks"]:
                if str(b.get("src")).startswith("ocr:") and b.get("board"):
                    blocks.setdefault(b["board"],[]).append(b["text"])
        sources = [src for src,rows in blocks.items() if re.fullmatch(r"boards/[\w-]+\.png",src)
                   and "正面朝上硬币" in "".join(rows) and "峰值" in "".join(rows)
                   and [v for r in rows for v in re.findall(r"N\s*=\s*(\d+)",r)]==values]
        src, = sources
        page, = [b for b in json.loads((lecture/"boards.json").read_bytes())["boards"]
                 if b["image"]==src and b["mode"]=="ppt"]
        figure, = [b for b in json.loads((lecture/"pictures.json").read_bytes())["pictures"]
                   if b.get("source_image","").replace("\\","/")==src and b.get("board_mode")=="ppt"]
        fid = f'{int(figure["id"]):04d}'
        clock = sum(int(v)*60**i for i,v in enumerate(reversed(match[1].split(":"))))
        if (not fid.isdigit() or f"fig_{fid}" in tex or rf"fig\_{fid}" in tex
                or not page["t_start"]-1<=clock<=page["t_done"]):
            return tex if f"fig_{fid}" in tex else fallback
        picked = int(page["t_picked"])
        if not page["t_start"]<=picked<=page["t_done"]<86400:
            return fallback
        panel = _coin_panel(cv2.imdecode(np.fromfile(lecture/src,np.uint8),1))
        if panel is None:
            return fallback
        name = f"pictures/fig_{fid}_coins.png"
        target = lecture/name
        ok,data = cv2.imencode(".png",panel)
        if not ok:
            return fallback
        with NamedTemporaryFile(dir=target.parent,delete=False) as stream:
            tmp = Path(stream.name)
        try:
            tmp.write_bytes(data.tobytes())
            tmp.replace(target)
        finally:
            tmp.unlink(missing_ok=True)
    except (ValueError,KeyError,TypeError,OSError,AttributeError,OverflowError,cv2.error):
        return fallback
    hours,rem = divmod(picked,3600)
    stamp = (f"{hours}:" if hours else "")+f"{rem//60:02}:{rem%60:02}"
    art = rf"""\begin{{center}}
\includegraphics[width=.47\linewidth,height=.20\textheight,keepaspectratio]{{{name}}}
\\[2pt]{{\small\textbf{{图 0}}\quad PPT：不同硬币数下正面数分布的相对宽度（峰值归一化）。 \tstamp{{{stamp}}}{{图 · {stamp} · figure:fig\_{fid}}}\allowbreak}}
\end{{center}}

"""
    return renumber_and_sync_figures(tex[:match.start()]+art+tex[match.start():])


def _curve_matches(frame, counts):
    """Require all plotted dots to agree with the preceding probability table."""
    import cv2
    import numpy as np
    h, w = frame.shape[:2]
    gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    dots = sorted((x+a/2, y+b/2) for x,y,a,b,n in
                  cv2.connectedComponentsWithStats((gray < 110).astype('uint8'))[2][1:]
                  if .24*w < x < .96*w and .075*h < y < .9*h
                  and .011*w < a < .023*w and .8*a <= b <= 1.25*a and n > .6*a*b)
    if len(dots) != len(counts) or len(dots) < 6 or counts[0] <= counts[-1]:
        return False
    x,y = np.array(dots).T
    expected = np.interp(counts,[counts[-1],counts[0]],[y[-1],y[0]])
    return (x[-1]-x[0] > w*.48 and y[-1]-y[0] > h*.6
            and max(abs(x-np.linspace(x[0],x[-1],len(x)))) < .013*w
            and max(abs(y-expected)) < .017*h)


def _restore_energy_curve(lecture, tex):
    # Only append at the last figure position, preserving existing labels.
    if not lecture or "能级" not in tex or "图中曲线" not in tex:
        return tex
    matches = list(re.finditer(
        r"(?m)^\\tsmarkcopy\{([\d:]+)\}\{(?=[^\n]*能级)(?=[^\n]*概率)(?=[^\n]*作图)[^\n]*图中曲线[^\n]*$", tex))
    if len(matches) != 1:
        return tex
    m = matches[0]
    before = tex[:m.start()]
    table = before[before.rfind(r"\begin{tabular}"):]
    if len(table)>1300 or "includegraphics" in table+tex[m.start():] or "p_i" not in table:
        return tex
    rows = re.findall(r"(?m)^(\d+) & (\d+) & \\\((\d+)/(\d+)\\\) &",table)
    counts = [int(row[1]) for row in rows]
    if not 6 <= len(rows) <= 17 or any(int(i)!=k or v!=n or int(total)!=sum(counts)
                                       for k,(i,v,n,total) in enumerate(rows)):
        return tex
    manifest = Path(lecture)/"pictures.json"
    if not manifest.is_file():
        return tex
    import cv2
    import numpy as np
    found = {}
    for pic in json.loads(manifest.read_text("utf8")).get("pictures",[]):
        name = str(pic.get("source_image","")).replace("\\","/")
        if (not re.fullmatch(r"boards/[\w.-]+\.png",name)
                or not re.search("概率.*能量|能量.*概率",str(pic.get("caption")))
                or not re.fullmatch(r"pictures/fig_\d+\.png",str(pic.get("image")))):
            continue
        path = Path(lecture)/name
        if not path.is_file() or not path.resolve().is_relative_to((Path(lecture)/"boards").resolve()):
            continue
        try:
            frame = cv2.imdecode(np.fromfile(path,np.uint8),1)
            if frame is not None and _curve_matches(frame,counts):
                found[name] = pic
        except (OSError,cv2.error):
            continue
    if len(found)!=1:
        return tex
    name,pic = next(iter(found.items()))
    ident = Path(pic["image"]).stem[4:]
    dest = Path(lecture)/"pictures"/f"fig_{ident}_probability.png"
    if not dest.parent.is_dir() or not dest.parent.resolve().is_relative_to(Path(lecture).resolve()):
        return tex
    try:
        with NamedTemporaryFile(dir=dest.parent,delete=False) as tmp:
            tmp.write((Path(lecture)/name).read_bytes())
        Path(tmp.name).replace(dest)
    except OSError:
        return tex
    name = "pictures/"+dest.name
    num = 1+max(map(int,re.findall(r"\\label\{fig:(\d+)\}",before)),default=0)
    block = (r"\begin{center}"+"\n"+r"\includegraphics[width=.46\linewidth,height=.22\textheight,keepaspectratio]{"
             + name + "}\n"+r"\\[2pt]{\small\textbf{图 "+str(num)+r"}\quad 单粒子占据各能级的概率与拟合曲线。 "
             +r"\tstamp{"+m[1]+"}{图 · "+m[1]+r" · figure:fig\_"+ident+r"}\allowbreak}\label{fig:"+str(num)
             +"}\n"+r"\end{center}"+"\n\n")
    return before+block+tex[m.start():]


def repair(lecture, tex):
    tex = _restore_energy_curve(lecture, tex)
    tex = _restore_coin_plot(lecture, tex)
    if "个人票数（降序）" not in tex:
        if "能级分布示意图" in tex and ("n_0," in tex.lower() or "可分辨粒子分布于" in tex):
            return _restore_partition_grid(lecture,tex,grid_only=True)
        return tex
    import cv2
    import numpy as np
    tex = _restore_partition_grid(lecture, _merge_repeated_pairs(lecture, tex))
    changed = False
    seen = {}
    merged = {}
    def checked(m):
        nonlocal changed
        before = tex[:m.start()]
        start = before.rfind("个人票数（降序）")
        if start < 0 or m.start()-start>8000 or re.search(
                r"\\(?:\w*section|begin\{(?:exercise|example))|费米|玻色|费米子|不可分辨粒子的分布", before[start:]):
            return m[0]
        caption, desc = m['caption'],m['readout']
        if ("个能级分布示意图" in caption and "每个小图" in desc and "可分辨" in desc
                and "同层的粒子互换并不产生新向量" in before[max(0,start-1000):start]):
            # The table models labelled people by their ticket counts only.
            changed = True
            return (m[0].replace(caption,"能级分布示例，括号内为对应的微观态数。")
                    .replace("下方括号内数字","括号内数字")
                    .replace("同一能级上交换两个可分辨粒子会得到不同的微观态",
                             "在本题中，交换所得票数不同的两人会产生新的微观态"))
        if (not re.search("蓝点|蓝色", caption+desc) or not re.search("纵轴|蓝点|蓝色",caption)
                or re.search(r"\\(?:ref|label|begin|include|frac|sum)|[？?]|反例|举例|假如|思考|如果|另设", desc)
                or len(desc)>380):
            return m[0]
        path = lecture / m[1]
        if not path.is_file() or path.stat().st_size == 0:
            return m[0]
        levels = distribution(cv2.imdecode(np.fromfile(str(path), np.uint8), 1))
        if not 3<=len(levels)<=12 or len(set(levels))<2:
            return m[0]
        row = ','.join(map(str,levels))
        sizes = Counter(levels)
        weight = factorial(len(levels))//prod(factorial(i) for i in sizes.values())
        if not re.search(r"(?m)^\\\("+row+rf"\\\) & {weight} & {sizes[0]} & {weight*sizes[0]} \\\\$",
                         before[start:].split(r"\end{tabular}",1)[0]):
            return m[0]
        # A duplicated slide might also be the target of a remote reference.
        stamps = re.findall(r"\\tsmarkcopy\{([\d:]+)\}",desc)
        first = seen.get((start,row))
        if (first and first not in merged and len(set(stamps)) == 1
                and not re.search(r"\\\w*ref\*?[\[{]fig:|(?<!\{)图\s*\d",tex)):
            # Both video appearances stay navigable after two copies become one.
            stamp = m['stamp'].partition(r"}\label{fig:")[0]
            link = re.search(r"\\tstamp\{[\d:]+\}\{[^{}]*\}\\allowbreak",stamp)
            combined = first
            if link and link[0] not in first:
                combined = combined.replace(r"}\label{fig:", " " + link[0] + r"}\label{fig:",1)
            targets = re.findall(r"\\tsmarkcopy\{([\d:]+)\}",first)
            if len(set(targets))==1:
                split = combined.rfind(r"\tsmarkcopy{")
                combined = combined[:split]+combined[split:].replace(targets[0],stamps[0],1)
            if set(stamps).issubset(re.findall(r"\\tsmarkcopy\{([\d:]+)\}",combined)):
                merged[first] = combined
                return ""
        cap = rf"能级占据图，蓝点对应 \({len(levels)}\) 个粒子。"
        intro = rf"按能量从高到低读出各粒子的能量（以 \(E\) 为单位）为 \(({row})\)，总能量为 \({sum(levels)}E\)。"
        explanation = rf"相同能级上的粒子互换不改变分配，故 \(W={len(levels)}!/("
        explanation += r"\,".join(f"{i}!" for i in sizes.values() if i>1) or "1"
        explanation += rf")={weight}\)。"
        text = rf"\tsmarkcopy{{{stamps[0]}}}{{{intro}}}\tsmarkcopy{{{stamps[-1]}}}{{{explanation}}}"
        changed = True
        seen[start,row] = m[0].replace(caption,cap).replace(desc,text)
        return seen[start,row]
    result = _CHART.sub(checked,tex)
    if changed:
        for old, new in merged.items():
            result = result.replace(old,new,1)
        from figure_numbering import renumber_and_sync_figures
        result = renumber_and_sync_figures(result)
    return result
