"""Check a single equally spaced level diagram against its integer partition table."""
from collections import Counter
from math import comb, factorial, prod
from pathlib import Path
import re


def _measure(path, top):
    import cv2
    import numpy as np
    from PIL import Image

    with Image.open(path) as image:
        w, h = image.size
        if not (100 <= w <= 2400 and 100 <= h <= 2400):
            return
        rgb = np.asarray(image.convert("RGB"), dtype=np.int16)
    dark = rgb.max(axis=2) < 175
    rows = np.flatnonzero(dark.sum(axis=1) > .37*w)
    if not len(rows):
        return
    lines = np.array([g.mean() for g in np.split(rows, np.where(np.diff(rows)>1)[0]+1)])
    # Some slides also contain the top border of a box, above the highest level.
    if len(lines) not in (top+1, top+2):
        return
    levels = lines[::-1][:top+1]
    pitch = (levels[0]-levels[-1])/top
    if pitch < 8 or np.max(abs(levels-(levels[0]-pitch*np.arange(top+1)))) > .17*pitch:
        return
    # Validate the label cadence separately from the horizontal lines.
    for i,y in enumerate(levels):
        ink = dark[int(y-.28*pitch):int(y+.28*pitch)+1,:int(.26*w)].sum()
        if (i%2 == 0 and ink < .4*pitch) or (i%2 and ink > .1*pitch):
            return
    r,g,b = rgb.transpose(2,0,1)
    blue = ((b-r>70) & (g-r>40)).astype(np.uint8)
    _,_,stats,centers = cv2.connectedComponentsWithStats(blue)
    found = []
    for (_,_,dx,dy,area),(x,y) in zip(stats[1:], centers[1:]):
        if area < .01*pitch**2:
            continue
        if not (.3*pitch <= min(dx,dy) <= max(dx,dy) <= pitch
                and area >= .43*dx*dy and x > .30*w):
            return
        i = int(np.argmin(abs(levels-y)))
        if abs(levels[i]-y) > .21*pitch:
            return
        found.append(i)
    return tuple(sorted(found, reverse=True))


def _table(prefix, top):
    for table in reversed(re.findall(r"\\begin\{tabular\}(.*?)\\end\{tabular\}",prefix,re.S)):
        if "个人票数" not in table or "降序" not in table:
            continue
        rows = re.findall(r"\\\((\d{1,2}(?:,\d{1,2}){1,11})\\\)&(\d+)&(\d+)&(\d+)\\\\",
                          re.sub(r"[ \t]", "",table))
        counts = {}
        for seq, weight, zero, weighted in rows:
            values = tuple(map(int,seq.split(",")))
            n = len(values)
            w = factorial(n)//prod(factorial(k) for k in Counter(values).values())
            if (sum(values)!=top or values!=tuple(sorted(values,reverse=True))
                    or values in counts or (int(weight),int(zero),int(weighted)) !=
                    (w, values.count(0), w*values.count(0))):
                return
            counts[values] = w
        if counts and all(len(v)==n for v in counts) and sum(counts.values())==comb(n+top-1,top):
            return counts
        return


_CLAIM = re.compile(
    r"(?P<head>能级示意图给出一个具体占据情形：纵轴为能量，刻度\s*\\\("
    r"(?P<ticks>0(?:,\d{1,2}E){2,8})\\\))，图中[^。{}\n]{1,155}。")


def repair(tex, lecture):
    if not lecture or "个人票数" not in tex:
        return tex

    def check(m):
        ticks = list(map(int,m["ticks"].replace("E","").split(",")))
        if ticks != list(range(0,ticks[-1]+1,2)):
            return m[0]
        tail = tex[m.end():m.end()+850]
        pic = re.match(r"[^%\n]*\s*\\begin\{center\}\s*\\includegraphics(?:\[[^\]]*\])?"
                       r"\{(pictures/[\w.-]+\.png)\}",tail)
        if not pic or re.search(r"错误|误区|反例|不正确|[“%]",tex[tex.rfind("\n",0,m.start())+1:m.start()]):
            return m[0]
        table = _table(tex[max(0,m.start()-9000):m.start()],ticks[-1])
        if not table:
            return m[0]
        try:
            base = Path(lecture).resolve()
            path = (base/pic[1]).resolve()
            path.relative_to(base)
            values = _measure(path,ticks[-1])
        except (ValueError, ImportError, OSError):
            return m[0]
        if values not in table:
            return m[0]
        occ = Counter(values)
        seq = ",".join(map(str,values))
        return (m["head"] + r"。图中每隔两级标注一次，相邻能级间隔为 \(E\)。"
                + rf"按能量从高到低，各粒子能量以 \(E\) 为单位依次为 \(({seq})\)，"
                + rf"共占据 \({len(occ)}\) 个能级，对应 \({table[values]}\) 个微观态。")

    tex = _CLAIM.sub(check,tex)
    return _reconcile_counts(tex)


def _reconcile_counts(tex):
    """Identify per-particle energies and mean occupation from a verified full enumeration."""
    def qualify(m):
        n, units = int(m["number"])+1, int(m["units"])
        if not 3 <= n <= 12 or not 2 <= units <= 16:
            return m[0]
        table = _table(tex[max(0,m.start()-9000):m.start()],units)
        seq = (units,)+(0,)*(n-1)
        if not table or table.get(seq) != n:
            return m[0]
        return "例如各粒子的能量以 "+r"\(E\) 为单位按降序为 \(("+",".join(map(str,seq))+r")\)"+m["detail"]
    tex = re.sub(r"例如分布 \\\(\(1(?:,0){1,12},(?P<number>\d+)\)\\\)"
                 r"(?P<detail>（一个粒子在 \\\((?P<units>[1-9]\d?)E\\\)，(?P<count>[一二三四五六七八九十])个在 \\\(0\\\)）给出)",
                 lambda m: qualify(m) if m["number"]==str(" 一二三四五六七八九十".index(m["count"])) else m[0],tex)

    def rounded(m):
        table = re.findall(r"\\begin\{tabular\}.*?\\end\{tabular\}",tex[:m.start()][-9000:],re.S)
        table = [part for part in table if '个人票数' in part]
        if not table:
            return m[0]
        top = re.search(r"\\\((\d+)(?:,0)+\\\)",table[-1])
        if not top or not 2 <= int(top[1]) <= 16:
            return m[0]
        counts = _table(table[-1],int(top[1]))
        if not counts:
            return m[0]
        num = sum(v.count(0)*w for v,w in counts.items())
        den = sum(counts.values())
        if f"{num}/{den}" not in tex[max(0,m.start()-9000):m.start()]:
            return m[0]
        if int(m[1].replace(".","")) != num*1000//den:
            return m[0]
        return r"\overline{n}_0=\frac{"+str(num)+"}{"+str(den)+r"}\approx "+format(num/den,".3f")+"."
    return re.sub(r"\\overline\{n\}_0=(\d+\.\d{3})\\quad\(\\text\{课堂保留三位小数\}\)\.", rounded,tex)
