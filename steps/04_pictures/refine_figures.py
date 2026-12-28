r"""refine_figures.py —— ④b 手绘图精修：补全裁框、粉笔转纸面、配说明、找所配板书、TikZ 重绘。

为什么
======
④ 切出来的图是板面原像素（data/2 的 1/x 图只有 118×112），绿底、糊、边上还带着
半行正文（「例 (0,1)」「解」）；⑤ 只知道图在哪块板上，节里随便找个时间插到节末，
⑥ 原样 ``\includegraphics`` 一张绿色小方块。本步对每张图做四件事：

1. **补全裁框**（确定性）：④ 的框常把刻度标签、曲线端点切掉一截。把**穿过框边**
   的粉笔连通域整个收进来（只在四周 25% 的余量里长）。
   最初让视觉模型给紧框坐标——实测不可靠：数轴图上它把 0、½、⅓、1 的刻度标签
   全裁掉了，另一张反而把旁边正文框了进来。模型说「不是图」时再问一次，
   **两次都说不是才去掉**（单问一次时同一张数轴图三次里有一次被判非图；
   而被手和板擦挡掉大半的图不去掉，讲义里就是一团看不懂的笔画）。
2. **配说明 + 找锚点**：一句话说明画了什么（只描述看得见的东西），并从这块板的 OCR
   文字里**原样抄出**这幅图配的那一行 —— ⑤ 用它把图插到那一行所在的节，⑥ 插到行文里。
3. **粉笔转纸面**（纯 OpenCV，确定性）：减板面背景、软阈值、放大，出白底黑线的
   ``fig_XXXX_clean.png``，印在讲义上比绿底清楚得多。
4. **TikZ 重绘**（``--tikz`` 才开，默认关）：模型按图重画；代码先离线编译，编不过就扔；
   编过的再渲染成图，和原图并排给模型**复核**，说不像就扔。讲义里重绘图永远和原图
   并排、标「重绘」，不替代原图。
   默认关的原因（data/2 三张图实测）：三张重绘全被复核拒掉，而且拒得对——数轴把
   0、½、⅓、1 画成了 0、½、1 三个空心点，1/x 图编了 $f(x_0)$ 标注还压在曲线上，
   开集图丢了虚线和区间括号。被拒的渲染留在 ``logs/figure_refine/`` 备查。

任何一步失败都退回原样（原裁片、无说明、无重绘），不阻断流水线。

用法
====
    python steps/04_pictures/refine_figures.py <V> [--tikz] [--think] [--workers 4]

读写 ``<V>/pictures.json``（原地加字段：``image_clean``、``bbox_refined``、
``caption``、``anchor_text``、``tikz``、``refine``），图写进 ``<V>/pictures/``。
"""
from __future__ import annotations

import argparse
import base64
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

_COMMON = str(Path(__file__).resolve().parents[1] / "common")
if _COMMON not in sys.path:
    sys.path.insert(0, _COMMON)
import cv_image_io

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "03_ocr"))
sys.path.insert(0, str(HERE.parent / "06_dsh_writer"))
from slide_context import chart_row_box, complete_diagram_box, framed_plot_box, overlaps_neighbor

CROP_PAD = 0.25          # 候选框四周多看一圈（相对边长），标签常在框外
CROP_UPSCALE = 3.0       # 给模型看的裁片放大倍数
CLEAN_SCALE = 4          # 纸面图放大倍数（板面原像素太小，直接印会糊）
REFINE_FIELDS = (
    "image_clean", "image_redraw", "image_redraw_score", "bbox_refined",
    "caption", "anchor_text", "tikz", "tikz_svg", "diagram_type",
    "figure_source", "figure_mode",
)
REDRAW_MAX_SIDE = 1400       # 重绘图最大边长（足够高清打印，防止 7MB+ PDF 膨胀）
REDRAW_PNG_MAX_BYTES = 200_000  # 压缩 PNG 超 200KB 时改存高质量 JPEG（瘦身 5-8x）


def save_compressed_redraw(v: Path, stem: str, bgr: np.ndarray,
                           max_side: int = REDRAW_MAX_SIDE) -> str:
    """将出版级重绘图按打印清晰度压缩落盘，返回相对 v 的路径。"""
    img = bgr
    h, w = img.shape[:2]
    long_side = max(h, w)
    if max_side > 0 and long_side > max_side:
        scale = max_side / float(long_side)
        img = cv2.resize(
            img,
            (max(1, int(round(w * scale))), max(1, int(round(h * scale)))),
            interpolation=cv2.INTER_AREA,
        )
    png_rel = f"pictures/{stem}_redraw.png"
    png_path = v / png_rel
    png_path.parent.mkdir(parents=True, exist_ok=True)
    cv_image_io.imwrite(str(png_path), img, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    if png_path.is_file() and png_path.stat().st_size > REDRAW_PNG_MAX_BYTES:
        jpg_rel = f"pictures/{stem}_redraw.jpg"
        jpg_path = v / jpg_rel
        ok = cv_image_io.imwrite(str(jpg_path), img, [cv2.IMWRITE_JPEG_QUALITY, 90])
        if ok and jpg_path.is_file() and jpg_path.stat().st_size < png_path.stat().st_size:
            png_path.unlink(missing_ok=True)
            return jpg_rel
        jpg_path.unlink(missing_ok=True)
    return png_rel


def select_redraw_targets(pics: list[dict], workdir: Path,
                          mae_thresh: float = 10.0) -> set[int]:
    """重绘前按物理板组做轻量视觉去重：同板重复手绘图只选最清晰一帧送去生图/TikZ。

    与 ⑤ figures._dedup_pictures 采用相同的 64×64 灰度 MAE≤10 判据，避免同图重复调
    Image API 白花钱（未选中的同图仍走 VLM 说明与纸面清洁，⑤ 去重时自动继承重绘产物）。
    """
    selected: set[int] = set()
    groups: dict[str, list[tuple[int, dict, np.ndarray | None, float]]] = {}
    for idx, pic in enumerate(pics):
        if pic.get("board_mode") == "ppt":
            selected.add(idx)
            continue
        src = str(pic.get("source_image") or "")
        grp = re.sub(r"_s\d+$", "", Path(src).stem) if src else f"__solo_{idx}"
        img_p = workdir / str(pic.get("image") or "")
        thumb = None
        quality = 0.0
        if img_p.is_file():
            g = cv_image_io.imread(str(img_p), cv2.IMREAD_GRAYSCALE)
            if g is not None and g.size > 0:
                thumb = cv2.resize(g, (64, 64), interpolation=cv2.INTER_AREA).astype(np.float32)
                lap = float(cv2.Laplacian(g, cv2.CV_64F).var())
                quality = lap * float((g.shape[0] * g.shape[1]) ** 0.5)
        groups.setdefault(grp, []).append((idx, pic, thumb, quality))

    for items in groups.values():
        clusters: list[list[tuple[int, dict, np.ndarray | None, float]]] = []
        for item in items:
            _, _, th, _ = item
            placed = False
            if th is not None:
                for cl in clusters:
                    ref_th = cl[0][2]
                    if ref_th is not None and float(np.abs(th - ref_th).mean()) <= mae_thresh:
                        cl.append(item)
                        placed = True
                        break
            if not placed:
                clusters.append([item])
        for cl in clusters:
            best = max(cl, key=lambda x: (x[3], -x[0]))
            selected.add(best[0])
    return selected
TIKZ_PREAMBLE = (r"\documentclass[11pt]{ctexart}" "\n"
                 r"\usepackage{amsmath,amssymb,tikz}" "\n"
                 r"\pagestyle{empty}" "\n" r"\begin{document}" "\n")

REFINE_PROMPT = """第一张图是一整块黑板，红框标出了程序找到的一个「手绘图」候选。
第二张图是这个候选放大后的样子（四周多留了一圈）。

这块板的文字（OCR，可能有错）：
{ocr}

请判断并输出 JSON：
1. "is_figure"：红框里是不是**手绘的图形**（坐标图、数轴、几何图、示意图、韦恩图等）。
   只有文字/公式、或空白黑板、或人；或者图被人/手/板擦挡住大半、看不出画了什么 → false。
2. "caption"：一句中文说明图上画了什么（≤30 字）。只写看得见的内容，不推断、不评价。
   数学记号用 $...$。
3. "anchor"：从上面的板书文字里**原样抄一段**（10~40 字），是这幅图所配的那一行/那道例题；
   找不到就填 ""。
4. "figure_source"：判断红框里图形的主体来源，填 "ppt" 或 "hand_drawn"：
   - 主体是电脑排版的电子图/PPT插图/印刷图/照片（即使老师在上面手写圈画了几笔注释）→ "ppt"；
   - 主体是人手绘制的图形（黑板粉笔、白板/平板白底手绘、纸面手绘）→ "hand_drawn"。
5. "redraw_need"：仅当简单几何/坐标示意图线条清晰、文字可读且无需重建时填 "clear_simple"；复杂图、模糊图及不确定时填 "review"。
{tikz_rule}
只输出 JSON，不要解释。"""

# 课件来源由本地分支固定为 ppt，无需模型再分类。保留图注、锚点和否决标准。
PPT_REFINE_PROMPT = """图一是 PPT 红框定位，图二是特写。仅输出 JSON。
"is_figure"：红框里是否为值得进讲义的图（坐标、曲线、几何、示意、流程图、图表等）。纯文字、表格、目录、二维码、界面截图、空白为 false。
"caption"：仅描述图二可见内容。图一和 OCR 仅供定位，框外的公式、相邻子图、口头结论不得写进图注。待求量不等于图中已有标记，勿把指示光点当作固定标注。看清坐标轴、曲线再描述。箭头起止或两端主体不全、子图被切断或混入其他分组时只写主题，不推断方向或数量。中文一句≤30字，数学用 $...$。
"anchor"：从以下 OCR 原样摘录所属标题或对应条目（10~40字），找不到填 ""。OCR 可能有错：
{ocr}
"""

TIKZ_RULE = """4. "tikz"：用 TikZ 把这幅图**照原样**重画：`\\begin{tikzpicture}...\\end{tikzpicture}`，
   宽不超过 6cm。只画图上真有的东西（曲线形状、虚线、端点开闭、刻度与标签位置都照着画），
   不添加图上没有的元素；标签用数学模式，用 below/left/above right 等放在线旁，
   **标签之间、标签与线条都不许重叠**。只用 TikZ 基本命令（\\draw \\node \\fill plot circle，
   不要 \\usetikzlibrary）。图太复杂画不像就填 ""。
"""

VERIFY_PROMPT = """第一张图是黑板上的手绘图，第二张是根据它重画的图。
请核对重画图是否**忠实**：曲线/线段的形状与走向、端点和标注的位置、虚实线、数量
（几条线、几个点）是否一致。手绘的歪斜、粗细不算差异；多画了、少画了、画反了、
标注错了才算。另外，重画图里**标注互相重叠、文字压在线上**也算不合格。
只输出 JSON：{"faithful": true/false, "issues": "不一致之处，没有填空串"}"""


# ─────────────────────────────────────────────── 图像处理（确定性）

def pad_box(box, w: int, h: int, pad: float = CROP_PAD) -> list[int]:
    x0, y0, x1, y1 = [int(v) for v in box]
    px = int(round((x1 - x0) * pad)) + 6
    py = int(round((y1 - y0) * pad)) + 6
    return [max(0, x0 - px), max(0, y0 - py), min(w, x1 + px), min(h, y1 + py)]


def chalk_to_paper(crop: np.ndarray, scale: int = CLEAN_SCALE) -> np.ndarray:
    """粉笔板书 → 白底黑线：放大后减去大尺度背景，按亮度差软阈值。

    板面背景（绿/黑、光照不匀）用大核中值滤波估计；粉笔比背景亮，差值归一化到
    99.5 分位后做软阈值，低于 18% 的雾（擦除残影、压缩噪声）直接归零。
    """
    g = cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)
    g = cv2.resize(g, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    k = int(31 * scale / 2) * 2 + 1
    bg = cv2.medianBlur(g, k).astype(np.float32)
    ink = np.clip(g.astype(np.float32) - bg, 0, None)
    hi = float(np.percentile(ink, 99.5))
    ink = np.clip(ink / max(hi, 1.0), 0, 1)
    ink = np.clip((ink - 0.18) / 0.6, 0, 1)
    ink = cv2.GaussianBlur(ink, (0, 0), 0.8)
    return (255 * (1 - ink)).astype(np.uint8)


def parse_json(text: str) -> dict | None:
    t = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    t = re.sub(r"^```(?:json)?\s*|\s*```$", "", t)
    m = re.search(r"\{.*\}", t, re.S)
    if not m:
        return None
    # 单反斜杠的 theta、frac 等恰好是合法 JSON 转义，等到解析失败才处理会丢字。
    # 只识别完整 TeX 命令，保留 JSON 换行、Unicode 以及已转义的双反斜杠。
    source = re.sub(r"\\\\|\\(?:theta|tau|tan|times|to|triangle|text|tfrac|frac|forall|"
                    r"beta|bar|begin|boldsymbol|bot|big|rho|right|rightarrow|rm|nu|nabla|neq|notin)"
                    r"(?![A-Za-z])", lambda x: x[0] if x[0] == "\\\\" else "\\" + x[0], m[0])
    try:
        v = json.loads(source)
    except json.JSONDecodeError:
        # 视觉模型有时在 caption 或 anchor 内直接写单反斜杠的 TeX。
        # 只修复数学转义，不拼接截断的 JSON，也不改写已有的双反斜杠。
        repaired = re.sub(r'\\\\|\\(?!u[0-9a-fA-F]{4})(?:[A-Za-z]{2,}|[{}(),;!])',
                          lambda x: x[0] if x[0] == "\\\\" else "\\" + x[0], m[0])
        try:
            v = json.loads(repaired)
        except json.JSONDecodeError:
            return None
    return v if isinstance(v, dict) else None


def full_figure_box(values, original, width, height, neighbors=()):
    """Accept only nearby expansions containing the detected figure."""
    if not isinstance(values, list) or len(values) != 4 or not all(
            type(x) in (float, int) and 0 <= x <= 1000 for x in values):
        return None
    x, y, r, b = original
    a, c, d, e = [round(u * size / 1000) for u, size in zip(values, (width, height)*2)]
    if (a > x+6 or c > y+6 or d < r-6 or e < b-6 or
            max(x-a, y-c, d-r, e-b) < 3 or d-a > 1.8*(r-x) or e-c > 1.8*(b-y)):
        return None
    rect = [max(0,min(x,a)-5), max(0,min(y,c)-5), min(width,max(r,d)+5), min(height,max(b,e)+5)]
    return None if overlaps_neighbor(original, rect, neighbors) else rect


def grow_box(board: np.ndarray, box, pad: float = CROP_PAD) -> list[int]:
    """把穿过框边的粉笔笔画整个收进来（只在 pad_box 的余量里长），返回新框。

    墨迹按 chalk_to_paper 的口径（scale=1）取，3×3 膨胀把粉笔断笔连上；
    一个连通域至少 1/4 在原框里、又伸出框外，就把框扩到包住它——但整个连通域
    必须落在余量区里（伸到余量外的是成行正文或别的东西，不收）。
    data/2 数轴图：只要求「相交」时把下一行正文一个字一个字全收了进来。
    """
    H, W = board.shape[:2]
    ob = [int(v) for v in box]
    pb = pad_box(ob, W, H, pad)
    region = board[pb[1]:pb[3], pb[0]:pb[2]]
    if region.size == 0:
        return ob
    ink = (chalk_to_paper(region, scale=1) < 128).astype(np.uint8)
    ink = cv2.dilate(ink, np.ones((3, 3), np.uint8))
    n, _, stats, _ = cv2.connectedComponentsWithStats(ink, connectivity=8)
    rw, rh = region.shape[1], region.shape[0]
    bx0, by0, bx1, by1 = ob[0] - pb[0], ob[1] - pb[1], ob[2] - pb[0], ob[3] - pb[1]
    nx0, ny0, nx1, ny1 = bx0, by0, bx1, by1
    for i in range(1, n):
        x, y, w, h, area = [int(v) for v in stats[i]]
        if area < 6:
            continue
        iw = max(0, min(x + w, bx1) - max(x, bx0))
        ih = max(0, min(y + h, by1) - max(y, by0))
        inside = x >= bx0 and y >= by0 and x + w <= bx1 and y + h <= by1
        # 至少 1/4 在框里才算「被框边切断」的笔画；只擦到框边的是旁边正文行的字
        if inside or iw * ih < 0.25 * w * h:
            continue
        if x <= 0 or y <= 0 or x + w >= rw or y + h >= rh:
            continue            # 碰到余量边：是更大的东西（正文行），不收
        nx0, ny0 = min(nx0, x), min(ny0, y)
        nx1, ny1 = max(nx1, x + w), max(ny1, y + h)
    return [pb[0] + nx0, pb[1] + ny0, pb[0] + nx1, pb[1] + ny1]


def board_ocr_lines(v: Path, source_image: str) -> list[str]:
    """并行精修时终稿可能还未写完。此时使用同一板图的首轮，忽略上次采集的旧记录。"""
    board = v / source_image
    name = board.stem + ".board_ocr.json"
    first, final = v / "board_ocr_pass1" / name, v / "board_ocr" / name
    try:
        minimum = board.stat().st_mtime_ns if board.is_file() else 0
        if first.is_file():
            minimum = max(minimum, first.stat().st_mtime_ns)
    except OSError:
        return []
    # 提图提前时，终稿目录里可能是上一轮的识别结果。
    for p in ((first,) if os.getenv("L2T_FIGURE_FIRST_ONLY") == "1" else (final, first)):
        try:
            if p.stat().st_mtime_ns < minimum:
                continue
            doc = json.loads(p.read_text(encoding="utf-8"))
            if isinstance(doc, dict) and isinstance(doc.get("regions"), list):
                break
        except (OSError, ValueError):
            continue
    else:
        return []
    out = []
    for r in doc.get("regions") or []:
        for ln in str(r.get("text") or r.get("latex") or "").split("\n"):
            ln = ln.strip()
            if not ln or ln.startswith(("\\documentclass", "\\usepackage", "\\begin{document}",
                                        "\\end{document}")):
                continue
            out.append(ln)
    return out


# ─────────────────────────────────────────────── TikZ 校验

def find_tectonic() -> str | None:
    repo_bin = Path(__file__).resolve().parents[2] / "tools" / "bin" / (
        "tectonic.exe" if os.name == "nt" else "tectonic"
    )
    for c in (os.environ.get("TECTONIC"), str(repo_bin),
              str(Path.home() / "bin" / "tectonic"), shutil.which("tectonic")):
        if c and Path(c).is_file():
            return c
    return None


def clean_tikz(code: str) -> str | None:
    code = (code or "").strip()
    m = re.search(r"\\begin\{tikzpicture\}.*?\\end\{tikzpicture\}", code, re.S)
    if not m:
        return None
    code = m.group(0)
    # 不许拉库、不许读写文件、不许改全局
    if re.search(r"\\(usetikzlibrary|input|include|write|immediate|openout|def|"
                 r"newcommand|renewcommand|catcode|usepackage)\b", code):
        return None
    return code


def compile_tikz(code: str, tectonic: str, workdir: Path) -> Path | None:
    """离线编一页只含这幅 TikZ 的 PDF，成功返回 PDF 路径。"""
    tex = workdir / "fig.tex"
    tex.write_text(TIKZ_PREAMBLE + code + "\n\\end{document}\n", encoding="utf-8")
    try:
        r = subprocess.run([tectonic, "--only-cached", "-c", "minimal", tex.name],
                           cwd=workdir, capture_output=True, timeout=120)
    except (OSError, subprocess.TimeoutExpired):
        return None
    pdf = workdir / "fig.pdf"
    return pdf if r.returncode == 0 and pdf.is_file() else None


def render_pdf(pdf: Path, dpi: int = 200) -> np.ndarray | None:
    try:
        import pymupdf as fitz
    except ImportError:
        try:
            import fitz  # type: ignore
        except ImportError:
            return None
    doc = fitz.open(str(pdf))
    page = doc[0]
    # 裁到内容（页面大半是空白）
    rect = None
    for b in page.get_drawings():
        rect = b["rect"] if rect is None else rect | b["rect"]
    for b in page.get_text("blocks"):
        r = fitz.Rect(b[:4])
        rect = r if rect is None else rect | r
    clip = (rect + (-6, -6, 6, 6)) if rect is not None else None
    pix = page.get_pixmap(dpi=dpi, clip=clip)
    img = np.frombuffer(pix.samples, dtype=np.uint8).reshape(pix.h, pix.w, pix.n)
    return cv2.cvtColor(img, cv2.COLOR_RGB2BGR if pix.n == 3 else cv2.COLOR_RGBA2BGR)


# ─────────────────────────────────────────────── 模型调用

def _data_url(img: np.ndarray) -> str:
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 90])
    if not ok:
        raise RuntimeError("JPEG 编码失败")
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode("ascii")


def ask(client, prompt: str, images: list[np.ndarray], max_tokens: int) -> dict | None:
    content = [{"type": "text", "text": prompt}]
    content += [{"type": "image_url", "image_url": {"url": _data_url(im)}} for im in images]
    text, usage = client.chat([{"role": "user", "content": content}], max_tokens=max_tokens)
    v = parse_json(text)
    if v is None:
        raise ValueError("回答不是 JSON（completion %s tok）：%r"
                         % (usage.get("completion_tokens"), (text or "")[-160:]))
    return v


def redraw_cache_path(folder, raw, client, mode):
    import hashlib
    key = hashlib.sha256(repr(("accepted-v1", raw.shape, raw.dtype.str,
                              getattr(client, "model", ""), getattr(client, "size", ""),
                              mode)).encode())
    key.update(raw.tobytes())
    return folder.parent / ".redraw-cache" / (key.hexdigest() + ".png")


def cached_redraw(path, compute):
    """同课程精确像素匹配，仅保存复核通过的生图。跨进程锁由系统在退出时释放。"""
    import contextlib
    with contextlib.ExitStack() as stack:
        try:
            path.parent.mkdir(exist_ok=True, parents=True)
            lock = stack.enter_context(path.with_suffix(".lock").open("a+b"))
            lock.seek(0)
            if os.name == "nt":
                import msvcrt
                msvcrt.locking(lock.fileno(), msvcrt.LK_LOCK, 1)
            else:
                import fcntl
                fcntl.flock(lock, fcntl.LOCK_EX)
            if path.is_file():
                decoded = cv_image_io.imread(str(path))
                if decoded is not None and decoded.size:
                    return decoded, None
        except OSError:
            return None, compute()
        result = compute()
        if result.accepted and result.backend == "image" and result.image_bgr is not None:
            try:
                ok, data = cv2.imencode(".png", result.image_bgr)
                if ok:
                    with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
                        tmp.write(data.tobytes())
                    Path(tmp.name).replace(path)
            except (cv2.error, OSError):
                pass
        return None, result


def _slide_locator(board, ctx, box, ratio):
    """识别到编辑器时只裁定位图的界面外框，保留完整幻灯片与红框的原有像素。"""
    try:
        from board_ocr import slide_view
    except ImportError:  # 兼容未带编辑窗口检测的独立精修环境。
        return ctx

    slide = slide_view(board)
    if slide is board or slide.strides != board.strides or not np.shares_memory(slide, board):
        return ctx
    # slide_view 返回原矩阵的切片。用行、列步长还原其左上角，避免在定位图重复检测。
    top, offset = divmod(slide.ctypes.data - board.ctypes.data, board.strides[0])
    left = offset // board.strides[1]
    right, bottom = left + slide.shape[1], top + slide.shape[0]
    if box[0] < left or box[1] < top or box[2] > right or box[3] > bottom:
        return ctx
    return ctx[max(0, round(top*ratio)-2):round(bottom*ratio)+2,
               max(0, round(left*ratio)-2):round(right*ratio)+2]


def _retry_locator(board, ctx, box, padded, ocr, pic, v):
    """复问空板候选时，仅省去与三倍特写重复的定位图插值。始终保留两张图和第二次判断。"""
    if (os.getenv("L2T_GPU_ECONOMY") != "1" or pic.get("board_mode") != "classroom"
            or pic.get("source") != "window+merge" or ocr != ["[?]"]):
        return ctx
    h, w = board.shape[:2]
    x, y, r, b = box
    if (not (180 <= h <= 480 and 2*h <= w <= 5*h and w >= 480 and 0 <= x < r <= w and 0 <= y < b <= h)
            or (r-x)*(b-y) < .55*w*h or (padded[2]-padded[0])*(padded[3]-padded[1]) < .97*w*h):
        return ctx
    # 不拿 [?] 单独当证据。核对本轮板图像素，旧记录或首轮缺失时保留原有放大定位图。
    try:
        import hashlib
        first = v / "board_ocr_pass1" / (Path(pic["source_image"]).stem + ".board_ocr.json")
        doc = json.loads(first.read_bytes())
        if (doc.get("classroom_bgr_sha256") != hashlib.sha256(board.tobytes()).hexdigest()
                or [s.get("text") for s in doc["regions"]] != ["[?]"]):
            return ctx
    except (AttributeError, KeyError, OSError, TypeError, ValueError):
        return ctx
    blue, green, red = cv2.split(board[y:b, x:r].astype(np.int16))
    if np.mean((green-red >= 8) & (green-blue >= 1) & (green <= 80)) < .85:
        return ctx
    gradient = cv2.morphologyEx(green, cv2.MORPH_GRADIENT, np.ones((7, 7), np.uint8))
    if gradient[20:-20, 30:-30].max() > 28:
        return ctx
    locator = board.copy()
    cv2.rectangle(locator, (x, y), (r-1, b-1), (0, 0, 255), 2)
    return locator


def refine_one(client, v: Path, pic: dict, *, tikz: bool, tectonic: str | None,
               max_tokens: int, tikz_k: int = 2, tikz_rounds: int = 2,
               tikz_mode: str = "critic", image_redraw: bool = False,
               redraw_mode: str = "hybrid", img_client=None,
               fallback_img_client=None, critic_vlm_client=None,
               image_rounds: int = 2, other_boxes=()) -> dict:
    """精修一张图，返回要并进 pic 的字段（失败的部分不出现）。"""
    board = cv_image_io.imread(str(v / pic["source_image"]))
    if board is None:
        return {"refine": {"error": "读不到板图 %s" % pic["source_image"]}}
    H, W = board.shape[:2]
    ob = [int(x) for x in pic["bbox_native"]]
    audit: dict = {}
    out: dict = {}

    is_ppt = pic.get("board_mode") == "ppt"
    verified_plot = None
    if is_ppt and pic.get("source") == "trained-diagram":
        from editor_panels import editor_obstruction, recover_pip_plot
        obstacle = editor_obstruction(board, ob)
        if obstacle == "pip":
            try:
                verified_plot = recover_pip_plot(board, ob)
            except (ImportError, ValueError, cv2.error):
                verified_plot = None
        if verified_plot is not None:
            view,ob = verified_plot
            board = board.copy()
            board[ob[1]:ob[3],ob[0]:ob[2]][view[:,:,3]==0] = 255
        elif obstacle:
            # 仍保留整页和原始框供检索，不把编辑器侧栏或视频浮窗当作可印的图。
            return {"figure": False, "refine": {"reference_only": True,
                    "editor_obstruction": obstacle, "rejected": "课件编辑器缩略栏或视频小窗侵入"}}
    hd_slide = is_ppt and os.getenv("L2T_GPU_ECONOMY") == "1" and min(W,H) >= 1000
    if hd_slide:
        # 仅缩略定位图。特写、OCR 行、原始坐标和最终嵌入的图仍使用原图。
        ratio = min(1., 960/max(W, H))
        ctx = cv2.resize(board, None, fx=ratio, fy=ratio, interpolation=cv2.INTER_AREA)
        x1, y1, x2, y2 = [round(c*ratio) for c in ob]
        cv2.rectangle(ctx, (x1, y1), (x2-1, y2-1), (0, 0, 255), 2)
        locator = _slide_locator(board, ctx, ob, ratio)
        dy, dx = divmod(locator.ctypes.data - ctx.ctypes.data, ctx.strides[0])
        origin = (dx // ctx.strides[1], dy)
        ctx = locator
    else:
        ctx = board.copy()
        cv2.rectangle(ctx, (ob[0], ob[1]), (ob[2] - 1, ob[3] - 1), (0, 0, 255), 2)
        ctx = cv2.resize(ctx, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    # PPT 定位图已包含整页。特写严格使用实际插图范围，避免图注引用邻图或框外公式。
    pb = ob if is_ppt else pad_box(ob, W, H)
    crop = board[pb[1]:pb[3], pb[0]:pb[2]]
    # 保留框选的全图与局部特写；课件大图不重复插值到超出原始整页。
    # 位图课件保留原始分辨率，小图仍放大，避免把整张大图插值到超过常规放映页。
    scale = min(CROP_UPSCALE, max(1., 1120/max(crop.shape[:2]))) if hd_slide else CROP_UPSCALE
    if scale > 1:
        crop = cv2.resize(crop, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    ocr = board_ocr_lines(v, pic["source_image"])
    # TikZ 重绘已拆为独立 Critic 闭环（tikz_critic.py），避免与 is_figure/caption/anchor 争抢注意力
    # 只在查找锚点的提示里消除完全相同的重复行，保留首现顺序和所有原文。下游仍用完整 OCR。
    anchor_lines = dict.fromkeys(ocr[:60]) if is_ppt else ocr[:60]
    prompt = (PPT_REFINE_PROMPT if is_ppt else REFINE_PROMPT).format(
        ocr="\n".join(anchor_lines) or "（无）",
        tikz_rule="")
    prompt += ('\n只描述图中能确定的关系，不将可见刻度当成坐标范围或函数极限。若为图，另给 role（题设、结构、数据、装饰四选一，纯背景、头像或标志才算装饰），'
               'complete（布尔，原框是否包含必要的轴、标签和连线），不完整时给 full_box '
               '（第一张全图上完整图形的最小外框 [左,上,右,下]，宽高各归一至1000，含必要标注，不含周围正文）。')
    prompt += '\n若 is_figure 为 false，仅返回 {"is_figure":false}。数学公式中的反斜杠请按 JSON 规则双写。'
    box = grow_box(board, ob)
    if box != ob:
        out["bbox_refined"] = box
    ans = None
    for attempt in range(2):            # 回答偶尔不是 JSON（思考把预算吃光），再问一次
        try:
            ans = ask(client, prompt, [ctx, crop], max_tokens)
        except Exception as exc:                        # noqa: BLE001
            audit["error"] = "精修调用失败：%s" % exc
        if ans:
            audit.pop("error", None)
            break
    if ans:
        audit["answer"] = {k: ans.get(k) for k in ("is_figure", "caption", "anchor")}
        # 说「不是图」时再问一次，两次都说不是才否决：同一张数轴图单问一次时
        # 三次运行里有一次说不是；而 data/2 整课里被手和板擦挡掉大半的那张，
        # 不否决就会印出一团看不懂的笔画
        if ans.get("is_figure") is False:
            audit["model_says_not_figure"] = True
            retry_ctx = _retry_locator(board, ctx, ob, pb, ocr, pic, v)
            if retry_ctx is not ctx:
                audit["retry_locator"] = "native"
            try:
                again = ask(client, prompt, [retry_ctx, crop], max_tokens)
            except Exception:                           # noqa: BLE001
                again = None
            if again and again.get("is_figure") is False:
                out["figure"] = False
                audit["rejected"] = "两次都判为非图（遮挡/空板/纯文字）"
            elif again and again.get("is_figure") is True:
                audit["initial_answer"] = audit["answer"]
                ans = again
                audit["answer"] = {k: ans.get(k) for k in ("is_figure", "caption", "anchor")}
        cap = str(ans.get("caption") or "").strip()
        if cap:
            # 字数要求约束的是说明文字。按 TeX 源码长度截断会切掉单位、花括号或结束定界符。
            out["caption"] = cap
        anc = str(ans.get("anchor") or "").strip()
        if anc:
            out["anchor_text"] = anc

    if verified_plot is not None:
        # 必须同时通过原页几何和实际特写的完整性核验。失败时不回退到含视频的原裁片。
        if (ans and ans.get("is_figure") is True and ans.get("complete") is True
                and ans.get("role")!="装饰" and out.get("caption")):
            rel = f"pictures/{Path(pic['image']).stem}_context.png"
            try:
                if cv_image_io.imwrite(str(v / rel),view):
                    audit.update(complete=True,role=ans.get("role"),pip_blank_verified=True)
                    out.update(figure=True,bbox_refined=ob,image_clean=rel,figure_source="ppt",
                               figure_mode="ppt-direct",refine=audit)
                    return out
            except (OSError,cv2.error):
                pass
        audit.update(reference_only=True,editor_obstruction="pip",rejected="小窗遮挡图未通过完整性复核或保存失败")
        return {"figure":False,"refine":audit}
    if ans and ans.get("is_figure") is True:
        audit["role"] = ans.get("role")
        audit["complete"] = ans.get("complete")
        if ans.get("role") == "装饰":
            audit["rejected"] = "仅装饰，无教学信息"
            out.update(figure=False, refine=audit)
            return out
        if ans.get("complete") is False:
            values = ans.get("full_box")
            if hd_slide and isinstance(values, list) and len(values) == 4 and all(
                    type(x) in (float, int) and 0 <= x <= 1000 for x in values):
                values = [min(1000, (u * dim + 1000 * off) / (ratio * size))
                          for u, dim, off, size in zip(values, (ctx.shape[1],ctx.shape[0])*2,
                                                      origin*2, (W,H)*2)]
            # A model can correctly report a severed curve yet omit its coordinates.
            rect = chart_row_box(board, ob, out.get("caption")) if is_ppt else None
            if is_ppt and not rect:
                rect = complete_diagram_box(board, ob, other_boxes)
            if not rect:
                rect = full_figure_box(values, ob, W, H, other_boxes)
            if is_ppt and rect:
                rect = framed_plot_box(board, rect, out.get("caption")) or rect
            if rect:
                box = rect
                out["bbox_refined"] = rect
                audit["restored"] = rect
            else:
                audit["reference_only"] = True
    # 根据视觉判别结果确定 figure_source（不再盲信上游 board_mode）
    ans_src = str((ans or {}).get("figure_source") or "").strip().lower()
    if is_ppt:
        figure_source = "ppt"
    elif ans_src in ("ppt", "hand_drawn"):
        figure_source = ans_src
    else:
        figure_source = "ppt" if is_ppt else "hand_drawn"
    out["figure_source"] = figure_source

    stem = Path(pic["image"]).stem
    if figure_source == "ppt":
        # PPT 截图绝不做手绘重建；开启 image_redraw/ppt 清理时，按方案 C 仅抹除边缘多余文字
        out["figure_mode"] = "ppt-direct"
        trim = []
        if (is_ppt and pic.get("source") == "trained-diagram"
                and (ans or {}).get("is_figure") is True and other_boxes):
            from ppt_edge_clean import distinct_panel
            panel = distinct_panel(board, ob, out.get("caption"), other_boxes, clipped=trim)
            if panel:
                box = panel
                audit["panel"] = panel
                audit.pop("restored", None)
                out["bbox_refined"] = panel
        if audit.get("restored") or audit.get("panel"):
            from ppt_edge_clean import context_crop
            rel = f"pictures/{stem}_context.png"
            try:
                written = cv_image_io.imwrite(str(v / rel), context_crop(board, box, trim))
            except (OSError, cv2.error):
                written = False
            if written:
                if audit.get("panel"):
                    audit.pop("reference_only", None)
                out.update(image_clean=rel, refine=audit)
                return out
            audit["reference_only"] = True
        # Axis ticks, formulae and legend entries are evidence even at the edges.
        chart = re.search("分布|曲线|坐标|横轴|纵轴|公式|函数|图例|刻度", str(out.get("caption")))
        if (not chart and image_redraw and os.environ.get("L2T_PPT_CLEAN") == "1"
                and out.get("figure") is not False):
            import ppt_cleaner

            ppt_crop = board[ob[1]:ob[3], ob[0]:ob[2]]
            judge = critic_vlm_client or client
            clean_res = ppt_cleaner.clean_ppt_stray_text(
                judge, ppt_crop, img_client=img_client, max_tokens=min(max_tokens, 1024),
            )
            audit["ppt_clean"] = clean_res.to_audit()
            if clean_res.modified:
                clean_rel = "pictures/%s_ppt_clean.png" % stem
                cv_image_io.imwrite(str(v / clean_rel), clean_res.image_bgr)
                out["image_clean"] = clean_rel
                out["figure_mode"] = "ppt-cleaned"
                audit["tikz"] = "PPT 擦除 %d 处多余文字（%s）" % (len(clean_res.regions), clean_res.method)
            else:
                audit["tikz"] = "PPT 原图保留（无多余文字）"
        if (is_ppt and pic.get("source") == "trained-diagram" and not out.get("image_clean")
                and (ans or {}).get("is_figure") is True):
            # 保留原始检测框、裁片和证据链。只把原页上的完整取景作为优先插图。
            from ppt_edge_clean import context_caption, context_crop, ppt_context_box, question_context
            question = question_context(board, ob, out.get("caption"), out.get("anchor_text"), ocr, other_boxes)
            clipped = []
            rect = question[0] if question else ppt_context_box(board, ob, out.get("caption"), ocr, other_boxes,
                                                                clipped=clipped)
            if rect:
                if not question:
                    out["caption"] = context_caption(out["caption"], ocr, ob, rect)
                rel = f"pictures/{stem}_context.png"
                try:
                    if cv_image_io.imwrite(str(v / rel), context_crop(board,rect,clipped)):
                        out.update(image_clean=rel, bbox_refined=rect)
                        if question:
                            out["caption"] = question[1]
                        audit["ppt_context"] = rect
                        audit.pop("reference_only", None)
                except (OSError, cv2.error):
                    audit["ppt_context_error"] = "补全图保存失败，沿用原始裁片"
        out["refine"] = audit
        return out

    if audit.get("reference_only"):
        out.update(refine=audit)
        return out

    # 纸面图：按（收紧后的）框裁，四周留 4px
    fb = [max(0, box[0] - 4), max(0, box[1] - 4), min(W, box[2] + 4), min(H, box[3] + 4)]
    raw_tight = board[fb[1]:fb[3], fb[0]:fb[2]]
    # 暗底黑板做粉笔转白底；白底平板/白板手绘直接保留浅底原图避免反色失真
    raw_gray = cv2.cvtColor(raw_tight, cv2.COLOR_BGR2GRAY) if raw_tight.ndim == 3 else raw_tight
    paper = chalk_to_paper(raw_tight) if float(np.median(raw_gray)) < 150.0 else raw_tight.copy()
    clean_rel = "pictures/%s_clean.png" % stem
    cv_image_io.imwrite(str(v / clean_rel), paper)
    out["image_clean"] = clean_rel

    if (image_redraw and (ans or {}).get("redraw_need") == "clear_simple"
            and ans.get("is_figure") is True and min(raw_gray.shape) >= 100
            and cv2.Laplacian(raw_gray, cv2.CV_64F).var() >= 50):
        audit["tikz"] = "清晰简单图，保留清洁原图"
        out["refine"] = audit
        return out

    if image_redraw and out.get("figure") is not False:
        import diagram_redraw
        import tikz_critic

        asr_ctx = tikz_critic.load_asr_context(
            v,
            pic.get("t_start") if pic.get("t_start") is not None else pic.get("t_first"),
            pic.get("t_done") if pic.get("t_done") is not None else pic.get("t_picked"),
        )
        path = redraw_cache_path(v, raw_tight, img_client, redraw_mode)
        cached, res = cached_redraw(path, lambda: diagram_redraw.redraw_diagram(
            client,
            paper,
            raw_tight,
            mode=redraw_mode,
            img_client=img_client,
            fallback_img_client=fallback_img_client,
            critic_vlm_client=critic_vlm_client,
            tectonic=tectonic,
            ocr_lines=ocr,
            asr_context=asr_ctx,
            caption=out.get("caption") or str(pic.get("caption") or ""),
            board_mode=str(pic.get("board_mode") or ""),
            auto_classify_source=False,
            tikz_k=tikz_k,
            tikz_rounds=tikz_rounds,
            image_rounds=image_rounds,
            max_tokens=max_tokens,
        ))
        if cached is not None:
            out["image_redraw"] = save_compressed_redraw(v, stem, cached)
            audit["tikz"] = "复用已通过复核的相同图片"
            out["refine"] = audit
            return out
        audit["diagram_redraw"] = res.to_audit()
        if res.diagram_type and res.diagram_type != "unknown":
            out["diagram_type"] = res.diagram_type
        if res.skipped:
            audit["tikz"] = "跳过（%s）" % (res.skip_reason or res.diagram_type)
        elif res.accepted and res.backend == "image" and res.image_bgr is not None:
            redraw_rel = save_compressed_redraw(v, stem, res.image_bgr)
            out["image_redraw"] = redraw_rel
            best_img = res.best_image_candidate
            if best_img is not None:
                out["image_redraw_score"] = round(float(best_img.total_score), 3)
            audit["tikz"] = "生图重绘通过（%s，score=%.2f，修补 %d 轮）" % (
                res.diagram_type, best_img.total_score if best_img else 0.0, res.rounds_used
            )
        elif res.accepted and res.backend == "tikz" and res.tikz_result and res.tikz_result.tikz_code:
            syn = res.tikz_result
            rel = "pictures/%s.tikz" % stem
            (v / rel).write_text(syn.tikz_code + "\n", encoding="utf-8")
            if syn.render_bgr is not None:
                cv_image_io.imwrite(str(v / ("pictures/%s_tikz.png" % stem)), syn.render_bgr)
            if syn.svg_text:
                svg_rel = "pictures/%s_tikz.svg" % stem
                (v / svg_rel).write_text(syn.svg_text, encoding="utf-8")
                out["tikz_svg"] = svg_rel
            out["tikz"] = rel
            best = syn.best_candidate
            audit["tikz"] = "TikZ 通过复核（%s，score=%.2f，修补 %d 轮）" % (
                syn.diagram_type, best.total_score if best else 0.0, syn.rounds_used
            )
        else:
            best_img = res.best_image_candidate
            reason = (
                "；".join(best_img.issues[:2]) if (best_img and best_img.issues)
                else (best_img.error[:120] if (best_img and best_img.error) else "未达质量门槛")
            )
            audit["tikz"] = "回退原图（score=%.2f）：%s" % (
                best_img.total_score if best_img else 0.0, reason[:160]
            )
            rej = v / "logs" / "figure_refine"
            rej.mkdir(parents=True, exist_ok=True)
            if best_img and best_img.image_bgr is not None:
                cv_image_io.imwrite(str(rej / ("%s_redraw_rejected.png" % stem)), best_img.image_bgr)
            (rej / ("%s_redraw_trace.json" % stem)).write_text(
                json.dumps(res.to_audit(), ensure_ascii=False, indent=2), encoding="utf-8"
            )
    elif tikz and out.get("figure") is not False:
        if not tectonic:
            audit["tikz"] = "找不到 tectonic，跳过重绘"
        else:
            import tikz_critic

            asr_ctx = tikz_critic.load_asr_context(
                v,
                pic.get("t_start") if pic.get("t_start") is not None else pic.get("t_first"),
                pic.get("t_done") if pic.get("t_done") is not None else pic.get("t_picked"),
            )
            syn = tikz_critic.synthesize_tikz(
                client,
                paper,
                raw_tight,
                tectonic=tectonic,
                ocr_lines=ocr,
                asr_context=asr_ctx,
                caption=out.get("caption") or str(pic.get("caption") or ""),
                k_candidates=tikz_k,
                max_rounds=tikz_rounds,
                mode=tikz_mode,
                max_tokens=max_tokens,
            )
            audit["tikz_critic"] = syn.to_audit()
            if syn.diagram_type and syn.diagram_type != "unknown":
                out["diagram_type"] = syn.diagram_type
            if syn.skipped:
                audit["tikz"] = "跳过（%s）" % (syn.skip_reason or syn.diagram_type)
            elif syn.accepted and syn.tikz_code:
                rel = "pictures/%s.tikz" % stem
                (v / rel).write_text(syn.tikz_code + "\n", encoding="utf-8")
                if syn.render_bgr is not None:
                    cv_image_io.imwrite(str(v / ("pictures/%s_tikz.png" % stem)), syn.render_bgr)
                if syn.svg_text:
                    svg_rel = "pictures/%s_tikz.svg" % stem
                    (v / svg_rel).write_text(syn.svg_text, encoding="utf-8")
                    out["tikz_svg"] = svg_rel
                out["tikz"] = rel
                best = syn.best_candidate
                audit["tikz"] = "通过复核（%s，score=%.2f，修补 %d 轮）" % (
                    syn.diagram_type, best.total_score if best else 0.0, syn.rounds_used
                )
            else:
                best = syn.best_candidate
                reason = (
                    "；".join(best.issues[:2]) if (best and best.issues)
                    else (best.compile_error[:120] if (best and best.compile_error) else "未达质量门槛")
                )
                audit["tikz"] = "回退原图（score=%.2f）：%s" % (
                    best.total_score if best else 0.0, reason[:160]
                )
                rej = v / "logs" / "figure_refine"
                rej.mkdir(parents=True, exist_ok=True)
                if best and best.render_bgr is not None:
                    cv_image_io.imwrite(str(rej / ("%s_tikz_rejected.png" % stem)), best.render_bgr)
                if best and best.tikz_code:
                    (rej / ("%s_rejected.tikz" % stem)).write_text(best.tikz_code + "\n", encoding="utf-8")
                (rej / ("%s_critic_trace.json" % stem)).write_text(
                    json.dumps(syn.to_audit(), ensure_ascii=False, indent=2), encoding="utf-8"
                )
    out["refine"] = audit
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="④b 手绘图精修（补框/纸面/说明/锚点/Critic 闭环 TikZ 重绘）")
    ap.add_argument("workdir")
    ap.add_argument("--pictures", default="pictures.json")
    ap.add_argument("--tikz", action="store_true", help="启用 Critic 闭环 TikZ/SVG 重绘（编译沙箱+视觉审稿把关）")
    ap.add_argument("--tikz-k", type=int, default=2, help="首轮 Best-of-K 候选数量（默认 2）")
    ap.add_argument("--tikz-rounds", type=int, default=2, help="Critic/编译器驱动最大修补轮数（默认 2）")
    ap.add_argument("--tikz-mode", choices=("critic", "ir_bestk", "single"), default="critic",
                    help="TikZ 模式：critic（完整方案二）/ ir_bestk / single（单次直出基线）")
    ap.add_argument("--image-redraw", action="store_true",
                    help="启用独立生图 API（image_api_config.json）+ ASR + Critic 闭环出版级重绘")
    ap.add_argument("--redraw-mode", choices=("hybrid", "image", "tikz"), default="hybrid",
                    help="重绘路由模式：hybrid（数轴/函数走TikZ，物理/几何走生图API）/ image / tikz")
    ap.add_argument("--image-rounds", type=int, default=2,
                    help="生图重绘 Critic 驱动最大修补轮数（默认 2：支持局部微调与切换互补模型）")
    ap.add_argument("--image-api-config", default=None,
                    help="独立生图 API 配置文件路径（默认 steps/04_pictures/image_api_config.json）")
    ap.add_argument("--api-model", default=None)
    ap.add_argument("--workers", type=int, default=4)
    # 默认关思考：data/2 实测开思考 3 分钟、1/x 图两次都把 12k token 预算想光回空串；
    # 关思考 30 秒，三张图的说明与锚点都对
    ap.add_argument("--think", action="store_true")
    args = ap.parse_args(argv)

    v = Path(args.workdir).resolve()
    pj = v / args.pictures
    if not pj.is_file():
        print("没有 %s，跳过" % pj)
        return 0
    doc = json.loads(pj.read_text(encoding="utf-8"))
    pics = [p for p in doc.get("pictures") or []
            if isinstance(p, dict) and p.get("image") and p.get("source_image")
            and p.get("bbox_native")]
    if not pics:
        pj.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        print("pictures.json 里没有需要精修的图，跳过")
        return 0

    from api_base import APIClient, load_api_config
    cfg = load_api_config()
    if args.api_model:
        cfg["model"] = args.api_model
    if not args.think:
        cfg["extra_body"] = {**(cfg.get("extra_body") or {}),
                             "thinking": {"type": "disabled"}, "enable_thinking": False}
    client = APIClient(cfg)
    tectonic = find_tectonic() if args.tikz else None
    img_client = None
    fallback_img_client = None
    critic_vlm_client = None
    if args.image_redraw:
        print("④b 生图重绘已从流水线移除，自动关闭生图重绘，仅执行 VLM 复核与图注精修")
        args.image_redraw = False
    max_tokens = 12000 if args.think else 4096

    redraw_targets = (
        select_redraw_targets(pics, v)
        if (args.image_redraw or args.tikz)
        else set(range(len(pics)))
    )
    skipped_dup_redraw = len(pics) - len(redraw_targets)
    if skipped_dup_redraw > 0:
        print("④b 重绘前同板去重：跳过 %d 张重复手绘图（避免重复调生图 API）" % skipped_dup_redraw)

    by_source = {}
    for pic in pics:
        by_source.setdefault(pic["source_image"], []).append(pic)

    def _one(idx_pic):
        idx, pic = idx_pic
        allow_redraw = idx in redraw_targets
        others = [p["bbox_native"] for p in by_source[pic["source_image"]] if p is not pic]
        try:
            return pic, refine_one(
                client, v, pic, tikz=(args.tikz and allow_redraw), tectonic=tectonic,
                max_tokens=max_tokens, tikz_k=args.tikz_k,
                tikz_rounds=args.tikz_rounds, tikz_mode=args.tikz_mode,
                image_redraw=(args.image_redraw and allow_redraw),
                redraw_mode=args.redraw_mode,
                img_client=img_client, fallback_img_client=fallback_img_client,
                critic_vlm_client=critic_vlm_client, image_rounds=args.image_rounds,
                other_boxes=others,
            )
        except Exception as exc:                        # noqa: BLE001
            return pic, {"refine": {"error": "精修异常：%s" % exc}}

    with ThreadPoolExecutor(max_workers=max(1, args.workers)) as pool:
        results = list(pool.map(_one, list(enumerate(pics))))
    n_tikz = n_redraw = n_rej = n_box = 0
    for pic, upd in results:
        # 幂等：先清掉上一次精修写的字段（含早期版本写过的 figure=false 否决）
        for k in REFINE_FIELDS:
            pic.pop(k, None)
        if (pic.get("refine") or {}).get("rejected"):
            pic.pop("figure", None)
        pic.pop("refine", None)
        pic.update(upd)
        a = upd.get("refine") or {}
        n_tikz += bool(upd.get("tikz"))
        n_redraw += bool(upd.get("image_redraw"))
        n_rej += upd.get("figure") is False
        n_box += bool(upd.get("bbox_refined"))
        print("  %s  %s%s  框%s  重绘：%s%s" % (
            Path(pic["image"]).stem, "✗ 去掉（两次判非图） " if upd.get("figure") is False
            else "(模型疑非图，复问后保留) " if a.get("model_says_not_figure") else "",
            upd.get("caption") or "（无说明）",
            "已补全" if upd.get("bbox_refined") else "原样",
            a.get("tikz", "—"), ("  ⚠️ " + a["error"]) if a.get("error") else ""))
    # 主画布与缩略图的判定需要同页所有候选的精修结果，不能在线程内提前丢弃。
    from editor_panels import reconcile_editor_plots
    for group in by_source.values():
        if len(group)<2:
            continue
        before = sum(p.get("figure") is False for p in group)
        try:
            reconcile_editor_plots(v, group)
        except (OSError, cv2.error, ValueError) as exc:
            print("  ⚠️ 课件缩略图复核失败，沿用原裁片：%s" % exc)
        n_rej += sum(p.get("figure") is False for p in group) - before
    doc["refined"] = True
    pj.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    print("④b 精修 %d 张：补全框 %d、去掉非图 %d、TikZ 通过 %d、生图重绘通过 %d（VLM %d 次 / Image API %d 次）"
          % (len(pics), n_box, n_rej, n_tikz, n_redraw,
             client.usage["requests"], img_client.usage["requests"] if img_client else 0))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
