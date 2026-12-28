"""Recover plots whose board window itself cut through an axis."""
import json
from pathlib import Path
import re

import cv2
import numpy as np


def _chart(frame, board):
    h,w = board.shape[:2]
    H,W = frame.shape[:2]
    if not (0.22*H<h<0.85*H and .25*W<w<.85*W):
        return None
    # Require the actual board pixels at native resolution, not a similar title.
    score = cv2.matchTemplate(frame,board,cv2.TM_CCOEFF_NORMED)
    _,peak,_,(x,y) = cv2.minMaxLoc(score)
    if peak < .965:
        return None
    b,g,r = cv2.split(frame.astype(np.int16))
    axes = (b-r>60)&(g-r>65)&(g>135)&(b>135)
    def edges(s):
        ids = np.flatnonzero(s)
        if ids.size:
            return [int(part.mean()) for part in np.split(ids,np.where(np.diff(ids)>1)[0]+1)
                    if len(part)>=2]
        return []
    xs,ys=edges(axes.sum(0)>.55*h),edges(axes.sum(1)>.48*w)
    if len(xs)!=2 or len(ys)!=2:
        return None
    left,right=xs
    top,bottom=ys
    width,height=right-left,bottom-top
    if not (.55*w<width<1.3*w and .6*h<height<2.5*h
            and x<=left<x+w and top<y<bottom-.35*h and bottom<y+h
            and min(x+w,right)-left>.8*width):
        return None
    if min(*(axes[a,left:right].mean() for a in ys),
           *(axes[top:bottom,a].mean() for a in xs)) < .91:
        return None
    a,c=left-round(.19*width),top-round(.017*height)
    e,f=right+round(.05*width),bottom+round(.2*height)
    if a<0 or c<0 or e>W or f>H:
        return None
    panel=frame[c:f,a:e]
    if np.median(panel[::4,::4])>65:
        return None
    return panel


def repair(lecture,tex):
    if '散点' not in tex or not (lecture/'boards.json').is_file():
        return tex
    try:
        manifest=json.loads((lecture/'boards.json').read_bytes())
        video=lecture / Path(manifest['video']).name
        if not video.is_file() or video.suffix.lower()!='.mp4':
            return tex
        pics=json.loads((lecture/'pictures.json').read_bytes())['pictures']
        for pic in pics:
            name=pic.get("image","")
            if (not pic.get('_is_window') or not re.fullmatch(r'pictures/fig_\d+\.png',name)
                    or '散点' not in (pic.get('caption') or '')):
                continue
            match=re.search(r'(?m)^\\includegraphics[^\n]*\{('+re.escape(name[:-4])+r'(?:_slide|_context)?\.png)\}\n[^\n]*散点[^\n]*\n\\end\{center\}\n+(.*)$',tex)
            if not match:
                continue
            file=pic['source_image'].replace('\\','/')
            if not re.fullmatch(r'boards/[\w-]+\.png',file):
                continue
            times=[r['t_picked'] for r in manifest['boards'] if r['image']==file]
            if len(times)!=1 or not isinstance(times[0],(int,float)):
                continue
            raw=cv2.imdecode(np.fromfile(str(lecture/file),np.uint8),1)
            if raw is None:
                continue
            cap=cv2.VideoCapture(str(video))
            try:
                cap.set(cv2.CAP_PROP_POS_MSEC,times[0]*1000)
                ok,frame=cap.read()
            finally:
                cap.release()
            panel=_chart(frame,raw) if ok else None
            if panel is None:
                continue
            path=name[:-4]+'_axes.png'
            target=lecture/path
            data=cv2.imencode('.png',panel)[1].tobytes()
            if target.exists() and target.read_bytes()!=data:
                continue
            if not target.exists():
                target.write_bytes(data)
            # Numeric bounds read on the smaller, truncated view are unreliable.
            new=match[0].replace(match[1],path)
            new=re.sub(r'(图中横轴为能量)（刻度 [^）]+）(，纵轴为概率)（刻度 [^）]+）',r'\1\2',new)
            tex=tex[:match.start()]+new+tex[match.end():]
    except (OSError,KeyError,TypeError,ValueError,cv2.error):
        return tex
    return tex
