"""Restore verified slides selected from the thumbnail rail of a PPT editor."""
from __future__ import annotations

import json
from pathlib import Path
import re

import cv2
import numpy as np

_ART_PATTERN = (
    r"(?m)^\\begin\{center\}\s*\\includegraphics(?:\[[^\]\n]*\])?"
    r"\{(?P<file>pictures/fig_(?P<id>\d+)%s\.png)\}\s*"
    r"\\\\\[2pt\]\{\\small\\textbf\{图 (?P<n>\d+)\}\\quad PPT[：:]"
    r"(?P<caption>[^\n]*?)\s*(?P<stamp>\\tstamp\{[\d:]+\}\{[^{}]*\}\\allowbreak)"
    r"\}\\label\{fig:(?P=n)\}\s*\\end\{center\}")
_ART = re.compile(_ART_PATTERN % r"(?:_slide|_context)?")
_PAGE_ART = re.compile(_ART_PATTERN % r"_page")


_PLAYBACK = re.compile(r"\\tstamp\{[\d:]+\}\{[^{}]*\}\\allowbreak")


def _caption_key(text):
    """Allow only equivalent label boilerplate, never fuzzy-match quantities."""
    text = text.strip().removeprefix("PPT：").strip().removesuffix("。")
    match = re.fullmatch(
        r"(.+?[，,])标注了?([\u4e00-\u9fff、]{2,60}?)(?:的?位置(?:[与及和]公式)?)?", text)
    if not match:
        return text
    subject, labels = match.groups()
    # Legacy variants use both expanded and elided shared nouns.
    if re.fullmatch(r"最概然(?:速率)?、平均(?:速率)?[和及]方均根速率", labels):
        labels = "最概然速率、平均速率和方均根速率"
        if re.fullmatch(r"(?:分子|麦克斯韦)速率分布曲线图?[，,]", subject):
            subject = "麦克斯韦速率分布曲线，"
    return subject, labels


def _compact_page_caption(page):
    """Deduplicate only inside one restored page, retaining every link in order."""
    raw = page["caption"] + " " + page["stamp"]
    stamps = list(_PLAYBACK.finditer(raw))
    if len(stamps) < 2 or len(stamps) != raw.count(r"\tstamp"):
        return page[0]
    def detail(text):
        return "公式" in text, "位置" in text, len(text)

    captions, seen, start = [], {}, 0
    changed = False
    for stamp in stamps:
        text = raw[start:stamp.start()].strip()
        start = stamp.end()
        key = _caption_key(text)
        if key in seen:
            # Prefer the original wording with the most detail (e.g. 位置与公式).
            index = seen[key]
            if detail(text) > detail(captions[index]):
                captions[index] = text
            text = ""
            changed = True
        elif text:
            seen[key] = len(captions)
        captions.append(text)
    if not changed:
        return page[0]
    body = " ".join((text + " " if text else "") + stamp[0]
                    for text, stamp in zip(captions, stamps))
    return (page.string[page.start():page.start("caption")] + body
            + page.string[page.end("stamp"):page.end()])


def _crop(image, box, margin=0):
    x, y, u, v = box
    return image[y+margin:v-margin, x+margin:u-margin]


def _screen(image):
    """Require the ribbon, four canvas edges, 4:3 geometry and a stack of small pages."""
    h, w = image.shape[:2]
    if h < 1000 or not 1.65 < w/h < 2:
        return
    b, g, r = cv2.split(image[:h//20, :w//2])
    if np.mean((r > 130) & (g < 120) & (b < 100)) < .55:
        return
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)

    def edges(img):
        p = np.median(img[round(.34*len(img)):round(.66*len(img)):4], axis=0)
        mid = p[3:-3]
        return np.flatnonzero((mid > 140) & (mid < 211)
                              & (mid+10 < p[:-6]) & (mid+10 < p[6:])) + 3

    xs, ys = edges(gray), edges(gray.T)
    if max(len(xs), len(ys)) > 50:
        return
    pages = []
    for x in xs[(xs > .19*w) & (xs < .36*w)]:
        for u in xs[(xs > .76*w) & (xs < .94*w)]:
            for y in ys[(ys > .14*h) & (ys < .22*h)]:
                for v in ys[(ys > .8*h) & (ys < .95*h)]:
                    if abs((u-x)*.75-(v-y)) > 2:
                        continue
                    borders = [(gray,y,v,x,-6), (gray,y,v,u,6), (gray.T,x,u,y,-6), (gray.T,x,u,v,6)]
                    if all(np.mean((img[l:r,k] < 210) & (img[l:r,k] > 130)
                                   & (img[l:r,k+off] > 198) & (img[l:r,k+off] < 238)
                                   & (img[l:r,k+off] > img[l:r,k]+7)) > .67
                           for img,l,r,k,off in borders):
                        pages.append((x,y,u,v))
    if len(pages) != 1:
        return
    strip = gray[:, :round(.17*w)]
    cols = np.flatnonzero((strip[int(.2*h):int(.92*h)] < 202).mean(axis=0) > .55)
    if not 2 <= len(cols) <= 22:
        return
    x, u = cols[0], cols[-1]
    if x > .05*w or u-x < .09*w:
        return
    rows = np.flatnonzero((strip[:, x+6:u-5] < 202).mean(axis=1) > .83)
    rows = rows[rows > .15*h]
    rows = rows[np.diff(rows, prepend=-10) > 4]
    thumbs = [(x,y,u,v) for y,v in zip(rows, rows[1:]) if abs((u-x)*.75-(v-y)) < 6]

    def selected(box):
        page = _crop(image, box, -3)
        red = page[:, :, 2].astype(int)-page[:, :, 0] > 55
        return red[:8].mean(axis=1).max() > .88 and red[-8:].mean(axis=1).max() > .88

    active = [t for t in thumbs if selected(t)]
    if len(thumbs) >= 2 and len(active) == 1:
        return pages[0], thumbs, active[0]


def _mini(image, box):
    page = cv2.cvtColor(_crop(image, box), cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(cv2.resize(page, (248,186), interpolation=cv2.INTER_AREA), (5,5), 1)


def _similarity(page, thumb):
    # Position tolerance is for border widths and resampling only. Never warp the output.
    a, b = page.copy(), thumb.copy()
    a[:32,190:] = b[:32,190:] = 234
    if min(a.std(), b.std()) < 5:
        return 0
    return cv2.matchTemplate(a, b[6:-6,6:-6], cv2.TM_CCOEFF_NORMED).max()


def _same_thumb(a, b):
    """Both rail copies are unobstructed. A new mark, even in a corner, vetoes reuse."""
    core = np.s_[6:-6, 6:-6]
    if min(a[core].std(), b[core].std()) < 5:
        return False
    score = cv2.matchTemplate(a, b[core], cv2.TM_CCOEFF_NORMED).max()
    if score < .97:
        return False
    kernel = np.ones((5, 5), np.uint8)
    return not any(np.any((x[core] < 190) & (cv2.erode(y, kernel)[core] > 217))
                   for x, y in ((a, b), (b, a)))


def _recover_corner(canvas, thumb, x, y):
    """Recover a covered label from the selected thumbnail, never from another slide.

    Join only on blank paper or across two matching vertical callout borders.
    Reject any seam through text, a curve or an arrow.
    """
    h,w = canvas.shape[:2]
    if thumb.shape[1] < .2*w or thumb.shape[0] < .2*h:
        return
    donor = cv2.resize(thumb, (w,h), interpolation=cv2.INTER_LINEAR)
    a,b = (cv2.cvtColor(m, cv2.COLOR_BGR2GRAY) for m in (canvas, donor))
    # Validate native text left of the camera and the unobstructed lower page.
    for rows,cols in ((slice(None,y),slice(0,x)), (slice(y,None),slice(None))):
        one,two = (cv2.GaussianBlur(m[rows,cols],(17,17),4) for m in (a,b))
        if min(one.std(),two.std()) < 6 or cv2.matchTemplate(
                one,two[9:-9,9:-9],cv2.TM_CCOEFF_NORMED).max() < .77:
            return
    if b[:y,x:].min() >= 192:
        return
    for q in range(y+4, min(y+int(.055*h),h-5)):
        if min(a[:q+3,x-7:x].min(),b[:q+3,x-7:x].min()) < 212:
            break
        stripes = []
        for page in (a,b):
            ink = page[q-2:q+3,x:] < 207
            if np.any(ink.any(axis=0) != ink.all(axis=0)):
                break
            stripes.append(np.flatnonzero(ink[0]))
        if len(stripes) != 2:
            continue
        left,right = stripes
        if len(left) or len(right):
            def borders(cols):
                groups = np.split(cols, np.flatnonzero(np.diff(cols)>1)+1)
                if len(groups) == 2 and max(map(len,groups)) <= 10:
                    return np.array([v.mean() for v in groups])
            first,second = borders(left),borders(right)
            if (first is None or second is None or max(abs(first-second)) > 3
                    or first[1]-first[0] < .45*(w-x)):
                continue
        result = canvas.copy()
        result[:q,x:] = donor[:q,x:]
        return result


def _main(image, box, active, recover=False):
    """Clip a camera overlay only when the selected slide confirms blank paper under it."""
    canvas = _crop(image, box, 2)
    h,w = image.shape[:2]
    gray = cv2.cvtColor(image[:h//3], cv2.COLOR_BGR2GRAY)
    cols = np.flatnonzero((gray[:h//8] < 85).all(axis=0))
    if len(cols) < 4 or not .70*w < cols[0] < .83*w:
        return
    p = int(cols[0])
    rows = np.flatnonzero((gray[:, p:] < 85).all(axis=1))
    if len(rows) < 2:
        return
    q = int(rows[-1])+1
    if not (1.6 < (w-p)/q < 2.1 and (gray[:q,p:p+2] < 85).all()
            and (gray[:q,-2:] < 85).all() and (gray[q-2:q,p:] < 85).all()):
        return
    x,y,u,v = box
    if p >= u or q <= y:
        return canvas.copy()
    if p < x+10 or q > v-10 or q <= y+4 or p >= u-4:
        return
    tx,ty,tu,tv = active
    left = tx + int((p-x)*(tu-tx)/(u-x))
    bottom = ty + int((q-y)*(tv-ty)/(v-y))
    under = image[ty+5:bottom+2,left-2:tu-5]
    if (not under.size or under.min() < 218 or image[q:q+7,p-8:u-2].min() < 205
            or image[y+4:q,p-8:p].min() < 205):
        if recover and q-y > 36 and p-x > 50:
            # Editor outlines can include a one-pixel top border and an
            # exclusive bottom edge. Verify both crops with the same gates.
            for upper,lower in ((4,4),(3,2)):
                page = _recover_corner(canvas, image[ty+upper:tv-lower,tx+4:tu-2], p-x-2,q-y-2)
                if page is not None:
                    return page
        return
    result = cv2.cvtColor(canvas, cv2.COLOR_BGR2BGRA)
    result[:q-y-2,p-x-2:] = 0
    return result


def _panels(lecture, matches, pictures, recovered=None):
    """Build an index of visible slides and sidebar items, keyed by *source*."""
    import collections
    sources = collections.defaultdict(list)
    for m in matches:
        pic = pictures.get(int(m['id']))
        if not isinstance(pic, dict) or pic.get("board_mode") != "ppt" or re.search("放大|特写|局部", m['caption']):
            continue
        src = str(pic.get("source_image", "")).replace("\\", "/")
        box = pic.get("bbox_refined") or pic.get("bbox_native")
        if (not re.fullmatch(r"boards/[\w-]+\.png", src) or not isinstance(box, list)
                or len(box) != 4 or not all(isinstance(i, int) for i in box)):
            continue
        sources[src].append((m, box))

    pages, owners, sidebar = {}, {}, {}
    for src, items in sources.items():
        # Decode each full frame once. Only editor captures can be affected.
        try:
            image = cv2.imdecode(np.fromfile(lecture/src, np.uint8), cv2.IMREAD_COLOR)
        except (OSError, cv2.error):
            continue
        if image is None or not (screen := _screen(image)):
            continue
        box, thumbs, active = screen
        view, reference = _mini(image, box), _mini(image, active)
        if _similarity(view, reference) < .71:
            continue
        x,y,u,v = box
        for m, (l,t,r,b) in items:
            if not (0 <= l < r <= image.shape[1] and 0 <= t < b <= image.shape[0]):
                continue
            if x-18 <= l and t >= y-18 and r <= u+18 and b <= v+18:
                owners[m] = src
            elif r <= .18*image.shape[1]:
                # A detector can select the preceding/next page instead of the
                # current one. Demand a complete visible row and a clear winner.
                hits = [a for a in thumbs if (min(a[2],r)-max(a[0],l) > .78*(a[2]-a[0])
                        and min(a[3],b)-max(a[1],t) > .87*(a[3]-a[1]))]
                if len(hits) == 1:
                    target = hits[0]
                elif active in hits and len(hits) == 2:
                    # Two entire pages: only resolve when the other is independently present.
                    target = active
                else:
                    continue
                sidebar[m] = (src, target == active, _mini(image, target),
                              [_mini(image, h) for h in hits if h != target])
        full = _main(image, box, active)
        # A partial right-hand plot can end in the lecturer camera or leave
        # a truncated title. Only rescue such crops, not arbitrary screenshots.
        if full is None and recovered is not None and any(
                owners.get(m) == src and m["file"].endswith(("_context.png", "_slide.png"))
                and .4 < (l-x)/(u-x) < .7 and (r-x)/(u-x) > .92
                and t-y < .22*(v-y) and b-t > .55*(v-y)
                for m,(l,t,r,b) in items):
            full = _main(image, box, active, recover=True)
            if full is not None:
                recovered.add(src)
        pages[src] = (view, reference, full, _crop(image, active, 4).copy())

    def matching(item):
        choices = [name for name, (view, ref, _, _) in pages.items()
                   if _same_thumb(ref, item) and _similarity(view, item) > .71]
        return choices[0] if len(choices) == 1 else None

    for m,(src,is_active,item,others) in sidebar.items():
        target = src if is_active else matching(item)
        if target is None or any(matching(other) not in owners.values() for other in others):
            continue
        owners[m] = target
    return owners, sidebar, pages


def _callouts(frame):
    """Extract the filled rectangular parts of coloured callouts, excluding their arrows."""
    b,g,r = cv2.split(frame.astype(np.int16))
    tint = ((np.sort(np.stack([b,g,r]),axis=0)[1]-np.minimum.reduce((b,g,r)) > 13)
            & (np.minimum.reduce((b,g,r)) > 130))
    regions = cv2.morphologyEx(tint.astype(np.uint8),cv2.MORPH_CLOSE,np.ones((9,9),np.uint8))
    for x,y,w,h,mass in cv2.connectedComponentsWithStats(regions)[2][1:]:
        if mass < .006*tint.size:
            continue
        region = tint[y:y+h,x:x+w]
        ys = np.flatnonzero(region.mean(1) > .53)
        if not len(ys):
            continue
        l,u = ys[0],ys[-1]+1
        xs = np.flatnonzero(region[l:u].mean(0) > .43)
        if not len(xs) or u-l < 30 or xs[-1]-xs[0] < 36:
            continue
        patch = frame[y+l:y+u,x+xs[0]:x+xs[-1]+1]
        if (patch.max(axis=2)<100).sum() > .012*patch.shape[0]*patch.shape[1]:
            yield cv2.GaussianBlur(cv2.resize(patch,(112,88)),(7,7),1.6)


def _repeated_chart(lecture, earlier, later):
    """Require the same multi-colour drawing AND at least three distinct matching labels.

    Only for adjacent verified editor crops where the latter has a recovered
    complete slide. A generic bell shape or the same caption cannot qualify.
    """
    if not all(m["file"].endswith("_context.png") for m in (earlier,later)):
        return False
    try:
        a,b = (cv2.imdecode(np.fromfile(lecture/m["file"],np.uint8),cv2.IMREAD_COLOR)
               for m in (earlier,later))
    except (OSError,cv2.error):
        return False
    if a is None or b is None or min(a.shape[:2]) < 250 or max(a.shape[:2]) > 1800:
        return False
    h,w = a.shape[:2]
    if not (.92 < b.shape[0]/h < 1.10 and .95 < b.shape[1]/w < 1.05):
        return False
    patches, targets = list(_callouts(a)), list(_callouts(b))
    if not (3 <= len(patches) <= len(targets) <= 10):
        return False
    for patch in patches:
        hits = []
        core = patch[6:-6,6:-6]
        for i,target in enumerate(targets):
            score = cv2.matchTemplate(target, core, cv2.TM_CCOEFF_NORMED)
            _,peak,_,(x,y) = cv2.minMaxLoc(score)
            if peak <= .94:
                continue
            nearby = cv2.erode(target,np.ones((3,3),np.uint8))[y:y+core.shape[0],x:x+core.shape[1]]
            if not np.any((core.max(2) < 118) & (nearby.max(2) > 163)):
                hits.append(i)
        if len(hits) != 1:
            return False
        targets.pop(hits[0])
    def colour(m):
        ink = m.copy()
        ink[np.ptp(m,axis=2)<42] = 0
        return cv2.GaussianBlur(ink,(11,11),2)
    chart = colour(a)[h//4:round(.87*h),:round(.97*w)]
    if min((chart[:,:,i]>chart[:,:,2-i]+15.0).sum() for i in (0,2)) < .001*w*h:
        return False
    _,score,_,(x,y) = cv2.minMaxLoc(cv2.matchTemplate(colour(b),chart,cv2.TM_CCOEFF_NORMED))
    if score <= .94:
        return False
    # Reject an extra handwritten value or tick inside otherwise identical plots.
    src = a[h//4:h//4+chart.shape[0],:chart.shape[1]]
    dst = b[y:y+chart.shape[0],x:x+chart.shape[1]]
    missing = (src.min(2) < 130) & (cv2.erode(dst,np.ones((5,5),np.uint8)).min(2) > 170)
    return not np.any(missing[int(.14*h):int(.59*h),w//4:])


def _visible_in_page(root, detail, page):
    """Only accept exact visible pixels. The editor may leave a thin frame."""
    try:
        paths = [(root / name).resolve() for name in (detail, page)]
        if any(path.parent != root / "pictures" for path in paths):
            return False
        crop, full = [cv2.imdecode(np.fromfile(path, np.uint8), cv2.IMREAD_UNCHANGED)
                      for path in paths]
        if any(im is None or im.ndim != 3 or im.dtype != np.uint8 for im in (crop, full)):
            return False
        h, w, channels = crop.shape
        H, W, planes = full.shape
        if (channels != 3 or planes not in (3, 4) or min(h, w) < 140
                or h > H or w > W or h*w > .65*H*W or crop.std() < 12):
            return False
        # Padding is permitted only where the projected frame meets the
        # top/left screen edge. Require flat, neutral margin lines there.
        scores = cv2.matchTemplate(full[:, :, :3], crop[2:, 2:], cv2.TM_CCOEFF_NORMED)
        _, _, _, (i, j) = cv2.minMaxLoc(scores)
        x, y = i-2, j-2
        if x+w > W or y+h > H:
            return False
        for strip in [*crop[:, :max(-x, 0)].transpose(1, 0, 2), *crop[:max(-y, 0), max(-x, 0):]]:
            if strip.min() < 165 or np.ptp(strip) > 12:
                return False
        patch = full[max(0,y):y+h, max(0,x):x+w]
        return ((planes == 3 or np.all(patch[:, :, 3] == 255))
                and np.array_equal(patch[:, :, :3], crop[max(-y,0):, max(-x,0):]))
    except (OSError, ValueError, cv2.error):
        return False


def _merge_page_details(root, tex, pictures):
    """A thumbnail recovery may duplicate a preceding crop of the same slide."""
    if "_page.png}" not in tex:
        return tex
    numbers = re.findall(r"\\textbf\{图 (\d+)\}\\quad", tex)
    if (numbers != [str(i+1) for i in range(len(numbers))]
            or re.findall(r"\\label\{fig:(\d+)\}", tex) != numbers):
        return tex
    # Renumber only known single-number references, never infer ranges,
    # printed exercise numbers, or custom references from nearby prose.
    refs = re.compile(r"(\\textbf\{图 |\\label\{fig:|\\(?:\w*ref\*?)\{fig:|参见图~\{)(\d+)(?=\})")
    if re.search(r"图[\s~{]*[\d一二三四五六七八九十]|fig[:-]\d", refs.sub("", tex)):
        return tex
    crops = {m.end(): m for m in _ART.finditer(tex)}
    removed = set()
    for page in reversed(list(_PAGE_ART.finditer(tex))):
        detail = crops.get(len(tex[:page.start()].rstrip()))
        if not detail or int(detail["n"])+1 != int(page["n"]):
            continue
        a, b = (pictures.get(int(m["id"]), {}) for m in (detail, page))
        if (not a.get("source_image") or a["source_image"] != b.get("source_image")
                or any(p.get("figure_mode") != "ppt-direct" for p in (a,b))
                or not _visible_in_page(root, detail["file"], page["file"])):
            continue
        caption = detail["caption"] + " " + detail["stamp"] + " "
        tex = tex[:detail.start()] + tex[page.start():page.start("caption")] + caption + tex[page.start("caption"):]
        removed.add(int(page["n"]))
    if not removed:
        return tex
    return refs.sub(lambda m: m[1] + str(int(m[2])-sum(i<=int(m[2]) for i in removed)), tex)


def repair(lecture, tex: str) -> str:
    """Replace verified thumbnail crops. Return unmodified TeX for uncertain inputs."""
    lecture = Path(lecture)
    matches = list(_ART.finditer(tex))
    if not matches:
        return _PAGE_ART.sub(_compact_page_caption, tex)
    try:
        raw = json.loads((lecture/"pictures.json").read_text("utf-8-sig"))
        pictures = {int(p["id"]):p for p in raw["pictures"]}
    except (OSError, ValueError, TypeError, KeyError):
        return _PAGE_ART.sub(_compact_page_caption, tex)
    tex = _restore_pages(lecture, tex, matches, pictures)
    return _PAGE_ART.sub(_compact_page_caption, _merge_page_details(lecture.resolve(), tex, pictures))


def _restore_pages(lecture, tex, matches, pictures):
    boxes = [p.get("bbox_native") for p in pictures.values() if isinstance(p,dict)]
    if not any(isinstance(b,list) and len(b)==4 and isinstance(b[2],int)
               and b[2] < 450 for b in boxes):
        return tex
    recovered = set()
    owners, sidebar, pages = _panels(lecture, matches, pictures, recovered)
    affected = {owners[m] for m in sidebar if m in owners} | recovered
    if not affected:
        return tex
    # Only generated labels with a unique sequential number may be renumbered.
    numbers = re.findall(r"\\textbf\{图 (\d+)\}\\quad", tex)
    without_labels = re.sub(r"\\textbf\{图 \d+\}\\quad|\\label\{fig:\d+\}", "", tex)
    merge = (numbers == [str(i+1) for i in range(len(numbers))]
             and re.findall(r"\\label\{fig:(\d+)\}",tex) == numbers
             and not re.search(r"图\s*[\d一二三四五六七八九十]|fig[:-]\d", without_labels))
    replacement, deleted, previous, representative, pointers = {}, set(), {}, {}, {}
    if merge:
        for m,nxt in zip(matches,matches[1:]):
            gap = tex[m.end():nxt.start()]
            if (owners.get(nxt) in recovered and m in owners and len(gap) < 600
                    and not re.search(r"\\(?:chapter|(?:sub)*section|includegraphics)|图中|下图|上图",gap)
                    and _repeated_chart(lecture,m,nxt)):
                owners[m] = owners[nxt]
                representative[m] = nxt
    for m in matches:
        src = owners.get(m)
        if src not in affected:
            continue
        _, _, full, thumb = pages[src]
        if m not in sidebar and (full is None or (src not in recovered and not any(
                owners.get(s) == src and abs(int(m["n"])-int(s["n"])) <= 1 for s in sidebar))):
            continue
        # When the projector hides text, a tightly cropped original thumbnail is
        # preferable to a rail of tiny pages. Never downgrade a full-size crop.
        chosen = full if full is not None else thumb
        name = f"pictures/fig_{representative.get(m, m)['id']}_page.png"
        prior = previous.get(src)
        if merge and prior is not None:
            gap = tex[prior.end():m.start()]
            for old in replacement:
                if old.start() > prior.start() and not replacement[old]:
                    gap = gap.replace(old[0],"",1)
            if (full is not None and len(gap) < 6500 and not re.search(r"\\chapter|\\appendix", gap)
                    and not re.search(r"下图|如下图|如图所示",gap[-100:]) and (
                        re.search(r"\\(?:section|subsection)",gap) or
                        re.search(r"图中|本图|上图",tex[m.end():m.end()+75]))):
                # Same *verified full slide*, not just similar wording. A
                # local pointer preserves the antecedent for the next sentence.
                pointers[m] = (prior["n"], "")
                deleted.add(int(m["n"]))
                continue
            if (len(gap)<1400 and not re.search(r"\\(?:chapter|(?:sub)*section|includegraphics)|图中|下图|上图",gap)
                    and not re.search(r"图中|本图|上图",tex[m.end():m.end()+75])):
                # Keep every retained timestamp and the information from both captions.
                extra = m["caption"].removeprefix("PPT：")
                addition = (" " + extra if extra else "") + " " + m["stamp"]
                replacement[prior] = replacement[prior].replace(
                    r"}\label{fig:", addition + r"}\label{fig:", 1)
                replacement[m] = ""
                deleted.add(int(m["n"]))
                continue
        try:
            ok, pixels = cv2.imencode(".png", chosen)
            if not ok:
                continue
            target = lecture/name
            if target.exists():
                if target.read_bytes() != pixels.tobytes():
                    continue
            else:
                target.write_bytes(pixels.tobytes())
        except (OSError, cv2.error):
            continue
        replacement[m] = m[0].replace(m["file"], name, 1)
        previous[src] = m

    if merge:
        for m in matches:
            later = previous.get(owners.get(m))
            if (later and m not in replacement and m not in sidebar
                    and 1 < int(later["n"])-int(m["n"]) <= 5
                    and 0 < later.start()-m.end() < 4000 and pages[owners[m]][2] is not None
                    and not re.search(r"\\chapter|\\appendix",tex[m.end():later.start()])
                    and not re.search(r"下图|如图所示",tex[max(0,m.start()-80):m.start()])
                    and not re.search(r"图中|上图|本图",tex[m.end():m.end()+80])):
                pointers[m] = (later["n"], m["caption"])
                deleted.add(int(m["n"]))
    # The generated centre environments use manual figure numbers. A plain
    # \ref would pick up the preceding *section* counter instead.
    mapping = {i:str(i-sum(j<i for j in deleted)) for i in range(1,len(numbers)+1)}
    for m,(number,caption) in pointers.items():
        replacement[m] = (r"\noindent " + caption + "参见图~{" + mapping[int(number)]
                          + r"}。\ " + m["stamp"] + "\n")
    for m, value in sorted(replacement.items(), key=lambda item:-item[0].start()):
        tex = tex[:m.start()] + value + tex[m.end():]
    if deleted:
        tex = re.sub(r"(\\textbf\{图 |\\label\{fig:)(\d+)(?=\})",
                     lambda m:m[1]+mapping.get(int(m[2]),m[2]),tex)
    return tex
