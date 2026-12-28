"""Restore a diagram covered by a later PPT answer panel using the same slide in the source video."""
from __future__ import annotations

import json
import math
from pathlib import Path


def _overlay(frame, pic):
    """Look for a flat, colored rectangle containing text inside the expanded diagram."""
    import cv2
    import numpy as np
    h, w = frame.shape[:2]
    box = pic.get("bbox_refined") or pic.get("bbox_native")
    if not box or len(box) != 4:
        return
    x,y,r,b = map(int, box)
    if not (0 <= x < r <= w and 0 <= y < b <= h and r-x >= 160 and b-y >= 80):
        return
    crop = frame[y:b,x:r]
    color = ((np.ptp(crop, axis=2) > 28) & (crop.min(2) > 45)).astype("uint8")
    if color.mean() < .1:
        return
    _, _, stats, _ = cv2.connectedComponentsWithStats(color)
    i,j,d,e,count = map(int, max(stats[1:], key=lambda row: row[4]))
    if not (.18*color.size <= d*e <= .83*color.size and count > .58*d*e and min(d,e) >= 60):
        return
    region = crop[j:j+e,i:i+d]
    fill = region[color[j:j+e,i:i+d] > 0][::5].astype("int16")
    if (np.abs(fill - np.median(fill, axis=0)).max(1) < 16).mean() < .78:
        return
    text = cv2.cvtColor(region, cv2.COLOR_BGR2GRAY) < 118
    if text.mean() < .025 or (text.mean(1) > .10).sum() < .1*e:
        return
    return (x,y,r,b), (x+i,y+j,x+i+d,y+j+e)


def _matches(original, candidate, box, panel):
    """Require unchanged heading and visible graph, plus strokes crossing the former overlay."""
    import cv2
    import numpy as np
    x,y,r,b = box
    u,v,s,t = panel
    if candidate.shape != original.shape or y < 48:
        return False
    under = candidate[v:t,u:s]
    if (np.ptp(under, axis=2) > 28).mean() > .025:
        return False
    ink = [(cv2.cvtColor(im, cv2.COLOR_BGR2GRAY)<155).astype("uint8") for im in (original,candidate)]
    visible = np.zeros(ink[0].shape, np.uint8)
    visible[y:b,x:r] = 1
    visible[max(0,v-5):t+5, max(0,u-5):s+5] = 0
    for a, other in (ink, ink[::-1]):
        missing = a & (1 - cv2.dilate(other, np.ones((5,5),np.uint8)))
        for src, diff in ((a[:y-4],missing[:y-4]), (a*visible,missing*visible)):
            pixels = int(src.sum())
            if pixels < 200 or diff.sum() > .06*pixels:
                return False
    # Do not replace a colored background with an empty or incomplete animation step.
    graph = ink[1][y:b,x:r]
    if not .002 < graph[v-y:t-y,u-x:s-x].mean() < .12:
        return False
    _, labels, stats, _ = cv2.connectedComponentsWithStats(graph)
    inside = set(np.unique(labels[v-y+6:t-y-6,u-x+6:s-x-6]))
    outside = set(np.unique(labels[visible[y:b,x:r] == 1]))
    return any(max(stats[k,2:4]) >= .30*min(graph.shape) for k in (inside & outside) - {0})


def uncovered_diagram(lecture: Path, frame, pic):
    """Return an unaltered BGR crop from a verified earlier build, or None on doubt."""
    if (frame is None or frame.ndim != 3 or frame.shape[2] != 3
            or pic.get("board_mode") != "ppt" or not pic.get("source_image")):
        return None
    # A colored legend or later data series must not be removed as an answer.
    anchor = str(pic.get("anchor_text") or "")
    info = pic.get("refine") or {}
    if not ((isinstance(info, dict) and info.get("role") == "题设")
            or any(hint in anchor for hint in ("思考", "求证", "问题", "？", "?"))):
        return None
    import cv2
    try:
        detected = _overlay(frame, pic)
        if not detected:
            return None
        box, panel = detected
        lecture = Path(lecture).resolve()
        manifest = json.loads((lecture/"boards.json").read_text("utf8"))
        src = str(pic["source_image"]).replace("\\","/")
        boards = [q for q in manifest["boards"] if q.get("mode")=="ppt"
                  and str(q.get("image")).replace("\\","/")==src]
        if len(boards) != 1:
            return None
        board = boards[0]
        start = float(board["t_start"])
        times = [float(a) for a,b in board["time_spans"] if 0 <= a < start-4 and start <= b]
        if len(times) != 1 or not math.isfinite(start):
            return None
        video = (lecture / manifest["video"]).resolve()
        if (not video.is_relative_to(lecture) or not video.is_file()
                or video.suffix.lower() not in {".mp4",".mov",".mkv",".m4v",".webm"}):
            return None
        left, top, right, bottom = map(int, board["rect"])
        h,w = frame.shape[:2]
        if min(left,top)<0 or right<=left or bottom<=top:
            return None
        scale = w/(right-left)
        if scale not in (1,2) or h!=(bottom-top)*scale:
            return None
        ox,oy = int(left*scale), int(top*scale)
        x,y,r,b = box
        cap = cv2.VideoCapture(str(video))
        try:
            if not cap.isOpened():
                return None
            first = times[0]
            for delta in (2, 8, 24):
                if first+delta >= start-1 or not cap.set(cv2.CAP_PROP_POS_MSEC, (first+delta)*1000):
                    continue
                ok, raw = cap.read()
                if not ok:
                    continue
                earlier = raw[oy:oy+h, ox:ox+w]
                if _matches(frame, earlier, box, panel):
                    # Add a small margin when the OCR crop only just encloses axis labels.
                    return earlier[max(0,y-8):b+8, max(0,x-8):r+8].copy()
        finally:
            cap.release()
    except (cv2.error, OSError, ValueError, TypeError, IndexError, KeyError, OverflowError, AttributeError):
        return None
