"""只根据相邻、完整的输运公式核对标量分量与对称取样的符号。"""
import re


_DISPLAY = re.compile(r"(?m)^[ \t]*\\\[[ \t]*\r?\n((?:[^\n]{1,400}\n){1,12}?)[ \t]*\\\][ \t]*\r?$")
_PROTECTED = ("example", "problem", "exercise", "verbatim", "quote", "quotation", "lstlisting")
_UNSAFE = re.compile(
    r"\\(?:begin|end|chapter|(?:sub)*section|paragraph)\b|\\[\[\]]|[?？%]|错误|有误|误写|反例|"
    r"辨析|是否|不成立|不正确|不能|不应|不可|不要|禁止|并非|不是|原文|原式|照录|题设|引用|"
    r"反驳|判断|正误|勿将|按原|逐字|抄录|抄写|误用|改错|有向差|"
    r"各向异性|张量|二维|三维|多维|省略|简写|右(?:侧)?减左|向左为正")
_SYMBOL = r"(?:[a-zA-Z]|\\(?:lambda|ell|rho|varepsilon|epsilon|phi|theta|mu|delta))"
_ATOM = rf"(?:{_SYMBOL}|\\bar\{{{_SYMBOL}\}})"
_SAMPLES = re.compile(
    rf"(?P<flux>[A-Za-z])=(?P<coef>{_ATOM}|\\frac\{{{_ATOM}\}}\{{[1-9]\d?\}})\["
    rf"(?P<field>{_ATOM}|\((?:{_ATOM}){{1,3}}\))_\{{(?P<center>(?P<axis>[xyz])=(?P=axis)_0)-(?P<step>{_ATOM})\}}"
    r"-(?P=field)_\{(?P=center)\+(?P=step)\}\]")
_VECTOR = re.compile(r"(?m)^[ \t]*(\\vec(?:[ \t]*\{j\}|[ \t]+j))(?=[ \t]*=)")


def _math(value):
    """只为比较规范化排版。所有改动按原文偏移写入。"""
    value = re.sub(r"\\(?:overline|bar)\s*(?:\{(" + _SYMBOL + r")\}|(" + _SYMBOL + r"))",
                   lambda m: r"\bar{" + (m[1] or m[2]) + "}", value)
    value = re.sub(r"\\mathrm(?:\{d\}|\s+d)", "d", value)
    value = re.sub(r"\\[dt]frac\b", r"\\frac", value)
    value = re.sub(r"\\(?:left|right|[bB]igg?)(?=[\[\]()|])", "", value)
    return re.sub(r"\\(?:q?quad\b|cdot\b|[,;:!])|\s+", "", value).rstrip(".,，。;；")


def _intro(text, display):
    return text[max(0, display.start()-500):display.start()].rstrip().split("\n")[-1]


def _adjacent(text, displays, i, count):
    """每两个公式间只允许一行说明，可有排版空行。"""
    if i < count:
        return False
    for k in range(i-count, i):
        gap = text[displays[k].end():displays[k+1].start()].strip()
        if not gap or "\n" in gap or len(gap) > 500 or _UNSAFE.search(gap):
            return False
    return True


def _component(text, displays, i, intro, tail):
    display = displays[i]
    vector = _VECTOR.search(display[1])
    if not vector:
        return None
    rhs = _math(display[1][vector.end(1):])
    match = re.fullmatch(r"=-\\sigma\\frac\{dU\}\{d([xyz])\}", rhs)
    if not match:
        return None
    axis = match[1]
    axes = re.findall(r"([xyz])(?:\\\)|\$)?\s*(?:轴|方向|分量)", intro + tail)
    if any(a != axis for a in axes):
        return None
    diffusion = rf"j_n=-D\frac{{d\rho}}{{d{axis}}}"
    siblings = _math(display[1][:vector.start()])
    if siblings:
        # 成对给出时须逐项点名。单凭附近有一条扩散式，不能推断电流的方向。
        if (siblings != diffusion or not re.search(r"扩散通量|质量流密度", intro)
                or "电流密度" not in intro or "分别" not in intro
                or not re.search(r"电导|电势", intro)):
            return None
    else:
        # 三种输运律分段写时，必须有连续两条标量律，且每条都沿同一轴。
        if (not _adjacent(text, displays, i, 2)
                or not all(word in intro for word in ("电势", "电荷", "电流"))
                or _UNSAFE.search(_intro(text, displays[i-2]))
                or "扩散" not in _intro(text, displays[i-1])
                or _math(displays[i-1][1]) != diffusion
                or _math(displays[i-2][1]) != rf"h=-\kappa\frac{{dT}}{{d{axis}}}"):
            return None
    offset = display.start(1)
    return offset + vector.start(1), offset + vector.end(1), "j_" + axis


def _difference(text, displays, i, intro, tail):
    """C[f(x₀−a)−f(x₀+a)] 的导数项为 −C f′(x₀) Δx，仅在 Δx 明定为 2a 时采用。"""
    if not _adjacent(text, displays, i, 1):
        return None
    prior = displays[i-1]
    samples = _SAMPLES.fullmatch(_math(prior[1]))
    if not samples:
        return None
    lead = _intro(text, prior)
    if _UNSAFE.search(lead) or not re.search("通量|流密度", lead):
        return None
    flux, coef, field, center, axis, step = samples.groups()
    context = _math(intro + "\n" + tail)
    delta = r"\Delta" + axis
    size = delta + "=2" + step
    if context.count(delta) != 1 or not any(s in context for s in (rf"\({size}\)", "$"+size+"$")):
        return None
    # 取样量、评价点、系数及末式各因子必须相同。若 Δx 是有向差，或已把
    # 负号写入括号、导数、步长中，这个完整等式不会匹配。
    term = coef + rf"\frac{{d{field}}}{{d{axis}}}|_{{{center}}}"
    display = displays[i]
    if _math(display[1]) != flux + r"\approx" + term + delta + "=-" + term + "2" + step:
        return None
    prefix = re.match(r"\s*" + flux + r"\s*\\approx\b\s*", display[1])
    if prefix:
        pos = display.start(1) + prefix.end()
        return pos, pos, "-"
    return None


def reconcile_kinetics(text):
    """在本章明确给出模型和等式时核对薄层计数、质量标度。"""
    rows = text.split("\n")
    for i, row in enumerate(rows):
        if "扫过截面" not in row and "正比于" not in row:
            continue
        if _UNSAFE.search(row) or re.search(r"\\tsmark|原话|老师|课件|板书|课堂|题目|设问|若说|[“”]", row):
            continue
        before = "\n".join(rows[:i])
        if any(before.rfind(r"\begin{"+env+"}") > before.rfind(r"\end{"+env+"}") for env in _PROTECTED):
            continue
        near = before[-1500:]
        formulas = re.sub(r"\\,|\s+", "", near)
        if (r"N=\frac16n\overlinev\DeltaS\Deltat" in formulas
                and re.search(r"(?:分为|分成)\s*(?:六|6|\\\(6\\\))\s*(?:组|个方向)", near)
                and re.search(r"除以\s*(?:六|6|\\\(6\\\))", row)):
            rows[i] = re.sub(r"(n\\overline\s*v\\Delta\s*S\\Delta\s*t\\\)\s*是)全部方向分子在\s*"
                             r"\\\(\\Delta\s*t\\\)\s*内扫过截面\s*\\\(\\Delta\s*S\\\)\s*的数目",
                             r"\1截面一侧厚度为 \\(\\overline v\\Delta t\\) 的薄层内所有方向分子的总数", row)
        if (r"\kappa=\frac13\rho\overlinev\overline\lambda\frac{C_{V,\mathrmm}}{M}" in formulas
                and r"\eta=\frac13\rho\overlinev\overline\lambda" in formulas
                and r"\rho=m_0n" in formulas and r"\pid^2n" in formulas
                and not re.search("混合气|多组分|量子|液体|非理想", near)):
            rows[i] = re.sub(
                r"(?:在相同温度下，)?(?:黏|粘)度与导热系数都正比于\s*\\\(T\^\{1/2\}\\\)"
                r"(?:（定数密度时）)?，且都正比于\s*\\\(m_0\^\{1/2\}d\^\{-2\}\\\)。",
                lambda _: (r"在分子间碰撞主导的硬球模型下，若摩尔热容相同且视为常量，则"
                           r"\(\eta\propto\sqrt{m_0T}/d^2\)，而 \(\kappa=\eta C_{V,\mathrm m}/M\)，"
                           r"故 \(\kappa\propto\sqrt{T/m_0}/d^2\)。"), row)
    return "\n".join(rows)


def repair(text: str) -> str:
    if r"\vec" not in text and r"\Delta" not in text:
        return text
    displays = list(_DISPLAY.finditer(text))
    edits = []
    for i, display in enumerate(displays):
        if r"\vec" in display[1] and r"\sigma" in display[1]:
            check = _component
        elif r"\approx" in display[1] and r"\Delta" in display[1]:
            check = _difference
        else:
            continue
        intro = _intro(text, display)
        tail = text[display.end():display.end()+500].removeprefix("\n").split("\n", 1)[0]
        if (_UNSAFE.search(intro + "\n" + tail)
                or any(text.rfind(r"\begin{" + env + "}", 0, display.start()) >
                       text.rfind(r"\end{" + env + "}", 0, display.start()) for env in _PROTECTED)):
            continue
        change = check(text, displays, i, intro, tail)
        if change:
            edits.append(change)
    for start, end, replacement in reversed(edits):
        text = text[:start] + replacement + text[end:]
    return text
