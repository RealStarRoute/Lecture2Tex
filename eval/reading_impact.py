"""按人工标注计算实际阅读版 PDF 受影响的正文高度占比。

标注格式 [页码, 上边缘, 下边缘, 问题索引]。页码从 1 开始，索引从 0 开始，
坐标为从未旋转页面顶端向下的 PDF 点数。标注须含受影响的解释和每个跨页部分。
同页重叠高度只计一次。阅读用时、图和未排版的漏题无法用正文高度推断。
"""
import math
import re
from hashlib import sha256


def height(intervals):
    end = total = 0
    for a, b in sorted(intervals):
        total += max(0, b - max(a, end))
        end = max(end, b)
    return total


_PROSE = re.compile(r"[\u3400-\u9fff]|[A-Za-z]{4,}(?:\s+[A-Za-z]{3,}|$)")
_OPERATORS = tuple("=≈≡≠≤≥⇒⇔→+−×÷")


def _fraction_bars(page):
    """只取较短的细横线，后续还要验证分子、分母和横线的对齐关系。"""
    for drawing in page.get_cdrawings():
        if (drawing["type"] != "s" or len(drawing["items"]) != 1
                or drawing["items"][0][0] != "l" or drawing["width"] > 1.5):
            continue
        left, top, right, bottom = drawing["rect"]
        if top == bottom and 2 < right-left < page.rect.width * .4:
            yield left, top, right


def _continued(above, below, bars):
    """只连接有分数线或运算符续行依据的相邻公式行。"""
    end = max(line[3] for line in above)
    start = min(line[1] for line in below)
    size = min(end-min(line[1] for line in above), max(line[3] for line in below)-start)
    if start-end > .9 * size:
        return False
    a, b = ("".join(line[4] for line in sorted(row)).strip() for row in (above, below))
    if _PROSE.search(a) or _PROSE.search(b):
        return False
    if a.endswith(_OPERATORS) or (b.startswith(_OPERATORS) and any(op in a for op in _OPERATORS)):
        return True
    for left, y, right in bars:
        if end-1 <= y <= start+1 and all(
                any(left-2 <= x0 and x1 <= right+2 and abs((x0+x1-left-right)/2) < 3
                    for x0, _, x1, _, _ in row) for row in (above, below)):
            return True
    return False


def _reading_units(page, lines):
    # TeX 可把同一公式的上下限、分式和等号拆开。组合后仍只统计原行框并集，不计行间空白。
    rows = []
    for line in sorted(lines, key=lambda item: item[1]):
        _, top, _, bottom, text = line
        if rows:
            prev = rows[-1]
            start, end = prev[0][1], max(item[3] for item in prev)
            common = min(end, bottom) - top
            # 高大的数学符号可能局部压到上一行的正文行框。
            prose = _PROSE.search(text) or any(_PROSE.search(item[4]) for item in prev)
            if common >= (.85 if prose else .35) * min(end-start, bottom-top):
                prev.append(line)
                continue
        rows.append([line])
    bars = list(_fraction_bars(page))
    units = []
    for i, row in enumerate(rows):
        if not i or not _continued(rows[i-1], row, bars):
            units.append([])
        units[-1].extend((item[1], item[3]) for item in row)
    return units


def _measure(pdf, review, *, gpu_local=False):
    import pymupdf
    data = pdf.read_bytes()
    if review["pdf_sha256"] != sha256(data).hexdigest():
        raise ValueError("阅读标注与个人版 PDF 不一致")
    issues, bands = review["issues"], review["areas"]
    if not isinstance(issues, list) or not all(isinstance(x, str) and x.strip() for x in issues):
        raise ValueError("缺少阅读问题说明")
    if not isinstance(bands, list):
        raise ValueError("缺少范围")
    total = affected = center_affected = 0
    marked = set()
    rectangles = set()
    pages = []
    unmeasurable = []
    impact = [0.0] * len(issues)
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        reviewed = review["reviewed_pages"]
        if reviewed != list(range(1, len(doc)+1)) or not all(type(p) is int for p in reviewed):
            raise ValueError("未逐页复核")
        for band in bands:
            if not isinstance(band, (tuple, list)) or len(band) != 4:
                raise ValueError("标注格式不正确")
            page, lo, hi, index = band
            if not (type(page) is int and 1 <= page <= len(doc)
                    and type(index) is int and 0 <= index < len(issues)
                    and type(lo) in (int, float) and type(hi) in (int, float)
                    and math.isfinite(lo) and math.isfinite(hi)
                    and 0 <= lo < hi <= doc[page-1].rect.height):
                raise ValueError("标注越界")
        for number, page in enumerate(doc, 1):
            if page.rotation:
                raise ValueError("请先统一页面旋转方向")
            lines = []
            for block in page.get_text("dict", flags=0)["blocks"]:
                for line in block.get("lines", []):
                    text = "".join(span["text"] for span in line["spans"]).strip()
                    left, top, right, bottom = line["bbox"]
                    if (40 < top < page.rect.height-39 and bottom > top
                            and text and not re.fullmatch(r"\[[0-9:]+\]", text)):
                        lines.append((left, top, right, bottom, text))
            if not lines:
                unmeasurable.append(number)
            intervals = [(item[1], item[3]) for item in lines]
            total += height(intervals)
            local = [band for band in bands if band[0] == number]
            if not local:
                continue
            units = _reading_units(page, lines)
            hit = []
            centers = []
            by_issue = {}
            for n, lo, hi, index in local:
                centers.extend((a, b) for a, b in intervals if lo <= (a+b)/2 < hi)
                overlap = []
                for unit in units:
                    start, end = unit[0][0], max(b for _, b in unit)
                    # 保留原有行中心命中，并允许窄标注指向局部字形或分数线。
                    if (any(lo <= (a+b)/2 < hi for a, b in unit)
                            or start <= (lo+hi)/2 < end):
                        overlap.extend(unit)
                if not overlap:
                    raise ValueError("标注未覆盖正文，请检查页码与位置")
                rectangles.add((n, min(a for a, _ in overlap), max(b for _, b in overlap), index))
                marked.add(index)
                hit.extend(overlap)
                by_issue.setdefault(index, []).extend(overlap)
            if hit:
                pages.append(number)
            for index, ranges in by_issue.items():
                impact[index] += height(ranges)
            center_affected += height(centers)
            affected += height(hit)
    if total <= 0 or marked != set(range(len(issues))):
        raise ValueError("缺少正文或未定位的错误")
    fraction = affected / total
    pct = round(100*fraction, 3)
    limit = 3 if gpu_local else 5
    omissions, serious = review.get("omissions"), review.get("serious_errors")
    complete = review.get("coverage_verified") is True and omissions == [] and not unmeasurable
    return dict(reading_impact_pct=pct, reading_limit_pct=limit, reading_issues=len(issues),
                line_center_impact_pct=round(100*center_affected/total, 3),
                reading_impact_scope="已排版正文的受影响高度并集占比，图另审，未排版的缺漏单列",
                reading_omissions=len(omissions) if isinstance(omissions, list) else None,
                reading_serious_errors=len(serious) if isinstance(serious, list) else None,
                reading_impact_complete=complete, unmeasurable_pages=unmeasurable,
                affected_pages=pages,
                # 共用段落分别计入各问题，总占比跨问题去重。
                issue_impact=[dict(issue=name, pct=round(100*h/total,3))
                              for name, h in zip(issues, impact)],
                reading_ok=(fraction < limit/100 and pct < limit and complete and serious == [])), rectangles


def measure(pdf, review, *, gpu_local=False):
    return _measure(pdf, review, gpu_local=gpu_local)[0]


def annotate(pdf, review, output, *, gpu_local=False):
    """Save an independent, annotated audit copy. Never touch the published file."""
    import pymupdf
    result, rectangles = _measure(pdf, review, gpu_local=gpu_local)
    data = pdf.read_bytes()
    if sha256(data).hexdigest() != review["pdf_sha256"]:
        raise ValueError("复核期间 PDF 已变更")
    with pymupdf.open(stream=data, filetype="pdf") as doc:
        for page, lo, hi, index in sorted(rectangles):
            sheet = doc[page-1]
            margin = min(31, sheet.rect.width / 10)
            note = sheet.add_rect_annot((margin, lo, sheet.rect.width-margin, hi))
            note.set_info(title=f"#{index+1}", content=review["issues"][index])
            note.set_colors(stroke=(.8,.1,.05),fill=(1,.72,.3))
            note.set_opacity(.22)
            note.update()
        with output.open("xb") as f:
            f.write(doc.tobytes())
    return result
