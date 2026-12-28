"""投影幕与黑板同屏时，独立跟踪深色板面。仅用清晰可见的空白建立基线。"""
from concurrent.futures import Future

import cv2
import numpy as np


def runs(mask):
    return np.flatnonzero(np.diff(np.r_[0, mask, 0])).reshape(-1, 2)


def layouts(gray):
    """Find stable vertical screen/board splits in the pooled scan, in either order."""
    _, h, w = gray.shape
    if w < 48 or h < 20:
        return []
    mid = gray[:, h//4:h*55//100].mean(1)
    result = []
    for reverse in (False, True):
        m = mid[:, ::-1] if reverse else mid
        lo, hi = w//4, w*3//4
        split = np.argmax(m[:, lo-2:hi-2] - m[:, lo+2:hi+2], axis=1) + lo
        active = ((m[:, w//16:lo].mean(1) > 155) &
                  (m[:, hi:w*15//16].mean(1) < 114))
        for a, b in runs(active):
            if b-a < 4:
                continue
            x = int(np.median(split[a:b]))
            if (np.abs(split[a:b]-x) <= 4).mean() < .65:
                continue
            if m[a:b, x-10:x].mean() - m[a:b, x:x+10].mean() < 52:
                continue
            result.append((int(a), int(b), reverse, x))
    return sorted(result)


def panel(frame, split, reverse):
    """Fit the vertical extent again after the board moves on its rails."""
    h, w = frame.shape[:2]
    left, right = (int(.02*w), w-split-10) if reverse else (split+14, int(.98*w))
    sub = frame[:, left:right]
    b, g, r = cv2.split(cv2.resize(sub, (120, 180)).astype(np.int16))
    green = (g-r > 6) & (g > 35) & (g < 136) & (b-g < 20)
    bands = [(j-i, i, j) for i,j in runs(green.mean(1) > .45)
             if j-i >= 34 and i < 82 and j <= 155]
    if not bands:
        return None
    _, i, j = max(bands)
    y, bottom = int(i*h/180)+6, int(j*h/180)-7
    return (left, y, right, bottom)


def features(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    b,g,r = cv2.split(cv2.blur(img, (15,15)).astype(np.int16))
    visible = ((g-r >= 4) & (g > 35) & (g < 150) & (b-g < 22)).astype('uint8')
    visible = cv2.erode(visible, np.ones((13,13), np.uint8))
    top = cv2.morphologyEx(gray, cv2.MORPH_TOPHAT, np.ones((15,15), np.uint8))
    return (top > 32).astype('uint8') * visible, visible


def align(old, current):
    """Estimate a small camera translation. Reject large unmatched scene changes."""
    if min(old.sum(), current.sum()) < 100:
        return 0, 0
    (dx,dy), score = cv2.phaseCorrelate(old.astype('f'), current.astype('f'))
    if score < .08 or abs(dx) > 55 or abs(dy) > 45:
        return None
    return round(dx), round(dy)


def shift(m, delta):
    return cv2.warpAffine(m, np.float32([[1,0,delta[0]],[0,1,delta[1]]]),
                          (m.shape[1], m.shape[0]), flags=cv2.INTER_NEAREST)


def changes(samples, state):
    """Two observations of each stroke, ignoring people; store only a bounded window."""
    records = []
    k = np.ones((7,7), np.uint8)
    for t, img, rect in samples:
        ink, seen = features(img)
        if state:
            delta = align(state['ref'], ink)
            if delta is None:
                # A pan, erasure or persistent registration failure starts a new baseline.
                state['miss'] = state.get('miss', 0)+1
                if state['miss'] >= 3:
                    state.clear()
                    records.clear()
                continue
            state['miss'] = 0
            for key in ('known','written','last'):
                state[key] = shift(state[key], delta)
        else:
            state.update(known=seen.copy(), written=ink.copy(), last=ink.copy())
        state['ref'] = ink
        stable = ink & cv2.dilate(state['last'], np.ones((3,3),np.uint8))
        added = stable & state['known'] & (1-cv2.dilate(state['written'], k))
        state['written'] |= stable | (ink & (1-state['known']))
        state['known'] |= seen
        state['last'] = ink
        records.append((t, img, rect, added, delta if len(records) else (0,0)))
    if not records:
        return
    mask = np.zeros_like(records[0][3])
    times = []
    for t, img, rect, added, delta in records:
        mask = shift(mask, delta) | added
        if added.sum() >= 15:
            times.append(t)
    if not times:
        return
    # Group nearby strokes, excluding isolated compression noise.
    groups = cv2.dilate(mask, np.ones((35,55),np.uint8))
    for contour in cv2.findContours(groups,cv2.RETR_EXTERNAL,cv2.CHAIN_APPROX_SIMPLE)[0]:
        x,y,w,h = cv2.boundingRect(contour)
        local = mask[y:y+h,x:x+w]
        count = int(local.sum())
        if count < 180:
            continue
        # Select the clearest actual observation, never fabricate missing strokes.
        best = None
        target = mask.copy()
        target[:y] = target[y+h:] = 0
        target[:,:x] = target[:,x+w:] = 0
        for t, img, rect, added, delta in reversed(records):
            ink, _ = features(img)
            score = int((target & cv2.dilate(ink,k)).sum())
            if best is None or score > best[0]:
                X,Y,W,H = cv2.boundingRect(target)
                best = score,t,img,rect,max(0,X-22),max(0,Y-18),X+W+22,Y+H+18
            target = shift(target, (-delta[0],-delta[1]))
        score,t,img,rect,x,y,X,Y = best
        if score < .65*count:
            continue
        X,Y = min(X,img.shape[1]),min(Y,img.shape[0])
        yield min(times[0],t), t, img[y:Y,x:X], rect, (x,y,X,Y), count


def collect(sc, read, size, read_many=None):
    gray, ts = sc['gray'], sc['t']
    width, height = size
    memory = {}
    for a,b,reverse,x in layouts(gray):
        split = round(x*width/gray.shape[2])
        state = memory.setdefault(reverse,{})
        if state and (ts[a]-state['end'] > 600 or abs(split-state['split']) > width*.05):
            state.clear()
        batch = []
        def flush():
            for start,t,img,rect,box,count in changes(batch,state):
                l,top,r,bot = rect
                scale = (r-l)/840, (bot-top)/420
                coords = [round((v*scale[i%2]+(l,top)[i%2])*960/width)
                          for i,v in enumerate(box)]
                # Return to native resolution for OCR and downstream bbox mapping.
                img = cv2.resize(img, (max(1, round(img.shape[1]*scale[0])),
                                       max(1, round(img.shape[0]*scale[1]))))
                yield dict(t_start=max(float(ts[a]),start-8), t_done=t, t_picked=t,
                           rect=coords, cells=count, mode='classroom',
                           cause='mixed_delta', board_id=-2 if reverse else -1,
                           screen_side='right' if reverse else 'left', split=x/gray.shape[2],
                           change_window=[float(ts[a]),float(ts[b-1])]), img
            batch.clear()
        last = -1e9
        indices = []
        for i in range(a, b):
            t = float(ts[i])
            if t-last >= 3.9 or i == b-1:
                indices.append(i)
                last = t
        frames = read_many(indices) if read_many else map(read, indices)
        for i, frame in zip(indices, frames, strict=True):
            t = float(ts[i])
            if frame is None:
                continue
            rect = panel(frame, split, reverse)
            if not rect:
                continue
            l,top,r,bot = rect
            img = cv2.resize(frame[top:bot,l:r],(840,420))
            batch.append((t,img,rect))
            if len(batch) >= 9:
                yield from flush()
        yield from flush()
        if state:
            state.update(end=float(ts[b-1]),split=split)


def inset_motion(sc, cal):
    """Small-camera motion is a time cue only. Do not infer handwriting from motion."""
    box = cal.get("pip_box")
    if not box or not cal.get("size"):
        return []
    g, t = sc["gray"], sc["t"]
    h,w = g.shape[1:]
    x,y,X,Y = [round(v * (w,h)[i%2]/cal["size"][i%2]) for i,v in enumerate(box)]
    patch = g[:,y+1:Y-1,x+1:X-1]
    if min(patch.shape[1:]) < 4 or len(t)<3:
        return []
    diff = np.abs(np.diff(patch.astype(np.int16),axis=0))
    changes = (diff > 16).mean((1,2))
    return [[float(t[a]),float(t[b])] for a,b in runs((changes>.025)&(changes<.45)) if b-a>=2]


def extra_pages(sc, cal, read, pages, read_many=None):
    """Pair each delta with a simultaneous PPT, using an existing page if possible."""
    width,height = cal["size"]
    motion = inset_motion(sc, cal)
    generated = []
    for index,(row,img) in enumerate(collect(sc, read, cal["size"], read_many)):
        t = row["t_picked"]
        row["stem"] = f"delta_{index:04d}"
        row["image"] = "boards/"+row["stem"]+".png"
        row["keep"] = True
        if motion:
            row["inset_motion"] = [m for m in motion if row["t_start"]-30 <= m[1] <= t]
        # 同屏几何和书写增量不依赖初版页。仅在首次配对时等到去重及幕布过滤结束。
        if isinstance(pages, Future):
            pages = pages.result()
        slide = next((p for p in pages if p.get("mode")=="ppt" and any(
            a<=t<=b for a,b in (p.get("time_spans") or [[p["t_start"],p["t_done"]]]))), None)
        if not slide:
            frame = read(int(np.searchsorted(sc["t"], t)))
            if frame is not None:
                x = round(width*row["split"])
                l,r = (0,x) if row["screen_side"]=="left" else (width-x,width)
                # Locate bright screen edges separately from the dark chalkboard.
                screen = frame[:,l:r]
                bright = (cv2.cvtColor(screen,cv2.COLOR_BGR2GRAY)>145).mean(1)>.60
                bands = [(b-a,int(a),int(b)) for a,b in runs(bright) if b-a>height*.22]
                if bands:
                    _,y,Y = max(bands)
                    screen = screen[y:Y]
                    thumb = cv2.resize(cv2.cvtColor(screen,cv2.COLOR_BGR2GRAY),(96,60))
                    for ref,old in reversed(generated[-3:]):
                        if 0<=t-old['t_done']<=60 and cv2.absdiff(ref,thumb).mean()<3:
                            slide=old
                            old['t_done']=t
                            break
                    if not slide:
                        stem = f"projection_{index:04d}"
                        slide = dict(stem=stem,image="boards/"+stem+".png",mode="ppt",
                                     board_id=-3,cause="mixed_projection",keep=True,
                                     t_start=row["t_start"],t_done=t,t_picked=t,
                                     rect=[round(v*960/width) for v in (l,y,r,Y)])
                        generated.append((thumb,slide))
                        yield slide,screen
        if slide:
            row["slide"]=slide["image"]
        yield row,img


def _transport_stream(video):
    """按实际封装识别 188 字节 TS 包。部分下载的课程文件沿用 mp4 扩展名。"""
    try:
        with open(video, "rb") as stream:
            header = stream.read(188*5)
    except (OSError, TypeError):
        return False
    return len(header) == 188*5 and header[::188] == b"\x47"*5


def _advance_panel(decoder, seconds, fps):
    """仅在相邻短间隔内顺序解码。帧号或时间戳不符时交给原有的独立定位。"""
    target = int(seconds*fps + .5)
    pos = decoder.get(cv2.CAP_PROP_POS_FRAMES)
    if not (0 < pos <= target and target-pos < 5*fps and pos == int(pos)):
        return None
    for _ in range(target-int(pos)):
        if not decoder.grab():
            return None
    ok, frame = decoder.read()
    if (ok and decoder.get(cv2.CAP_PROP_POS_FRAMES) == target+1
            and abs(decoder.get(cv2.CAP_PROP_POS_MSEC) - 1000*target/fps) <= 1):
        return frame
    return None


def video_pages(video, sc, cal, pages):
    if sc.get("gray") is None or not len(sc["gray"]) or not layouts(sc["gray"]):
        return
    import os
    from concurrent.futures import ThreadPoolExecutor

    def seek(decoder, i):
        decoder.set(cv2.CAP_PROP_POS_MSEC, float(sc["t"][i])*1000)
        ok, frame = decoder.read()
        return frame if ok else None

    cap = cv2.VideoCapture(str(video))
    def read(i):
        return seek(cap, i)

    # 每个解码器同时只处理一组。在主线程按原顺序处理增量，保留跨帧状态。
    decoders = []
    try:
        workers = os.getenv("BOARDSCAN_READERS")
        if os.getenv("BOARDSCAN_PANEL_READERS") == "6" and workers == "3":
            w, h = cal.get("size", (0, 0))
            if 0 < w*h <= 1920*1080:
                workers = "6"
        if workers in ("2", "3", "6") and hasattr(cv2, "CAP_PROP_N_THREADS"):
            for _ in range(int(workers)):
                try:
                    decoder = cv2.VideoCapture(str(video), cv2.CAP_FFMPEG, [cv2.CAP_PROP_N_THREADS, 3])
                except cv2.error:
                    break
                if not decoder.isOpened():
                    decoder.release()
                    break
                decoders.append(decoder)
        n = len(decoders)
        if n < 2:
            yield from extra_pages(sc, cal, read, pages)
            return
        # 长课 TS 反复定位需在缺少索引的码流里搜索。仅在原有的六路 CPU 档启用
        # 短组连续读取，每路最多暂存 4 张原图。帧率异常、超高清和普通 MP4 沿用逐帧定位。
        fps = cal.get("fps") or 0
        w, h = cal.get("size", (0, 0))
        sequential = (n == 6 and 0 < w*h <= 1920*1080 and 0 < fps <= 30
                      and _transport_stream(video)
                      and all(abs(c.get(cv2.CAP_PROP_FPS)-fps) < 1e-5 for c in decoders))

        def read_group(decoder, indices):
            frames = []
            for i in indices:
                frame = None
                if frames and frames[-1] is not None:
                    try:
                        frame = _advance_panel(decoder, float(sc["t"][i]), fps)
                    except cv2.error:
                        pass
                if frame is None:
                    try:
                        frame = seek(decoder, i)
                    except cv2.error:
                        pass
                frames.append(frame)
            return frames

        with ThreadPoolExecutor(max_workers=n) as pool:
            def read_many(indices):
                size = min(4, max(1, len(indices)//n)) if sequential else 1
                groups = [indices[i:i+size] for i in range(0, len(indices), size)]
                jobs = [pool.submit(read_group, d, group) for d, group in zip(decoders, groups)]
                for pos, group in enumerate(groups):
                    slot = pos % n
                    frames = jobs[slot].result()
                    if pos+n < len(groups):
                        jobs[slot] = pool.submit(read_group, decoders[slot], groups[pos+n])
                    for i, frame in zip(group, frames, strict=True):
                        yield frame if frame is not None else read(i)
            yield from extra_pages(sc, cal, read, pages, read_many)
    finally:
        for decoder in decoders:
            decoder.release()
        cap.release()
