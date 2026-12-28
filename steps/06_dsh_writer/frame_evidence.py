"""Recover frame-transform evidence lost between the two OCR passes.

Only touch attributed prose and captions. Raw OCR is never interpolated into TeX.
"""
from __future__ import annotations

import json
import re
from pathlib import Path


_STAMP = re.compile(r"\\tsmarkcopy\{((?:\d+:)?\d{1,2}:\d{2})\}\{")
_FIG = re.compile(r"\\includegraphics(?:\[[^\n]*?\])?\{(?:[^{}\n]+/)?fig_(\d+)(?:_\w+)?\.\w+\}")
_QUESTION = re.compile(r"辨析|错误|不正确|不成立吗|说法|误区|判断|是否|假设|假如|[?？“”「」]|反例|原话|哪一|并非|不是指向")
_POSITION = r"\vec{r}=\vec{R}+\vec{r}'"
_SPEED = r"\vec{v}=\vec{u}+\vec{v}'"
_ACCEL = r"\vec{a}=\vec{a}_0+\vec{a}'"


def _rows(path: Path, key: str) -> list:
    try:
        data = json.loads(path.read_text(encoding="utf-8-sig"))
    except (OSError, ValueError):
        return []
    rows = data.get(key) if isinstance(data, dict) else None
    return [r for r in rows if isinstance(r, dict)] if isinstance(rows, list) else []


def _formula(s: str) -> str:
    return re.sub(r"\s+", "", s).replace(r"\overrightarrow", r"\vec").replace("_{0}", "_0")


def _seconds(stamp: str) -> int:
    h, m, s = ("0:" + stamp).split(":")[-3:]
    return int(h)*3600 + int(m)*60 + int(s)


def _restore_position(lines: list[str], n: int, before: str) -> None:
    # Confirm both neighbouring identities and notation in the SAME display.
    if not all(f in _formula(before) for f in (_POSITION, _SPEED, _ACCEL)):
        return
    context = "".join(lines[max(0, n-16):n+1])
    if ("位矢" not in lines[n] or r"\vec{R}" not in context
            or _QUESTION.search(context) or r"\vec{r}" in _formula(context)
            or re.search(r"转动|旋转|反向相加", context)):
        return
    if n+4 >= len(lines) or lines[n+1].strip() != r"\[" or lines[n+4].strip() != r"\]":
        return
    speed, accel = map(_formula, lines[n+2:n+4])
    if speed in (_SPEED + r",\qquad", _SPEED + r",\quad") and accel.rstrip(".,") == _ACCEL:
        lines[n+2] = _POSITION + r",\qquad " + lines[n+2]


def _rotation(line: str) -> str:
    # Scope the edit to the rotation clause: never change a preceding
    # gravitational acceleration or the Sun's acceleration of Earth's centre.
    if re.search("赤道|万有引力|重力|卫星|公转|并不|不一定", line):
        return line
    line, count = re.subn(r"(地球自转[^。；]{0,25}圆周运动[，,](?:具有|有))指向地心的(?:向心)?加速度",
                          r"\1垂直指向地球自转轴的向心加速度", line)
    if not count:
        return line
    return re.sub(r"自转加速度约为(?=[^。]{0,15}3[.]4[^。]{0,20}cm/s)", "赤道处的自转加速度约为", line)


def _projectile(line: str) -> str:
    if "飞行物" in line or "卫星轨道" in line:
        line = line.replace("就不能只在地面系中观察其运动", "就不宜再把地面系直接视为惯性系")
    line = re.sub(r"(为(?:了)?考虑地球自转，)必须(?:把|以)地心作?为参考系", r"\1可选取不随地球自转的地心系", line)
    if "地球绕太阳" in line and "飞行轨迹" in line:
        line = re.sub(r"地心系也?不再适用，因为地球向太阳运动会影响飞行轨迹",
                      "地心系的公转加速度可能不可忽略", line)
        line = re.sub(r"此时需要以太阳中心为参考系才能准确分析", "此时宜选用日心系来分析飞行轨迹", line)
    return line


def _caption(text: str, frame: str) -> str:
    if frame == "launch":
        if "地心系" in text:
            return re.sub(r"绿色(?:箭头|曲线)表示(?:物体|飞行物)沿虚线轨道运动", "绿色曲线表示飞行物从地面出发的轨迹", text)
        return text.replace("日心系示意图，显示地球绕太阳运动的轨迹。",
                            "日心系示意图，展示从地球发射的飞行物的轨迹。")
    if frame == "translation":
        return text.replace("两个相对运动的惯性系", "两个相对平动的参考系")
    return text


def repair(lecture: Path, tex: str) -> str:
    """Corroborate the stamped sentence or the embedded picture on its own slide."""
    if not any(k in tex for k in ("地球自转", "伽利略变换", "地心系", "日心系", "位矢")):
        return tex
    root = Path(lecture)
    first = {str(r.get("image", "")).replace("\\", "/"): str(r.get("text", ""))
             for r in _rows(root / "ocr.pass1.json", "lines") if r.get("keep", True)}
    timeline, sources = [], {}
    for s in _rows(root / "fuse.json", "sections"):
        boards = s.get("boards")
        if not isinstance(boards, list) or len(boards) != 1 or not isinstance(s.get("blocks"), list):
            continue
        key = str(boards[0]).replace("\\", "/")
        ocr, speech = ("".join(str(b.get("text", "")) for b in s["blocks"] if isinstance(b, dict)
                               and str(b.get("src", "")).startswith(kind)) for kind in ("ocr:", "asr:"))
        if "地面系" in ocr and "自转" in ocr and "圆周运动" in speech and "地球表面" in speech:
            frame = "rotation"
        elif all(k in ocr for k in ("近似惯性系", "发射飞行物", "地心系", "日心系")) and "飞行" in speech:
            frame = "launch"
        elif ("伽利略变换" in ocr and "位矢" in speech and "相对" in speech
              and _ACCEL in _formula(ocr) and _SPEED in _formula(ocr)):
            frame = "translation"
        else:
            continue
        start, end = s.get("t_start"), s.get("t_end")
        if isinstance(start, (int, float)) and isinstance(end, (int, float)) and start < end:
            timeline.append((start, end, frame, key))
            sources[key] = frame
    if not timeline:
        return tex
    pictures = {str(r.get("id")): sources.get(str(r.get("source_image", "")).replace("\\", "/"))
                for r in _rows(root / "pictures.json", "pictures")
                if r.get("figure") and not r.get("reference_only")}
    lines = tex.splitlines(keepends=True)
    for i, line in enumerate(lines):
        if _QUESTION.search(line) or line.lstrip().startswith("%"):
            continue
        if i and r"\textbf{图" in line:
            match = _FIG.search(lines[i-1])
            if match:
                lines[i] = _caption(line, pictures.get(match[1].lstrip("0")) or "")
            continue
        stamps = list(_STAMP.finditer(line))
        for j in reversed(range(len(stamps))):
            stamp = stamps[j]
            t = _seconds(stamp[1])
            evidence = [(f, k) for a, b, f, k in timeline if a <= t < b]
            if len(evidence) != 1:
                continue
            frame, key = evidence[0]
            if frame == "translation":
                _restore_position(lines, i, first.get(key, ""))
            else:
                a = stamp.end()
                b = stamps[j+1].start() if j+1 < len(stamps) else len(line)
                func = _rotation if frame == "rotation" else _projectile
                line = line[:a] + func(line[a:b]) + line[b:]
        lines[i] = line
    return "".join(lines)
