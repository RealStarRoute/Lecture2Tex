"""根据同一推导中的完整公式和物理前提核对输运关系。"""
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
        start = len(before) + int(i > 0)
        if _disputed(text, start, start+len(row)):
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


_HEADING = re.compile(r"(?m)^[ \t]*\\(chapter|(?:sub)*section|paragraph)\*?\{([^\n]*)")
_DEBATE = re.compile(
    r"错误|有误|误区|反例|辨析|判断|是否|正误|改错|纠错|说法|找错|反驳|不成立|不正确|"
    r"质疑|驳斥|原文|原式|引用|照录|逐字|抄录|原话|题设|课堂原|指出问题|"
    r"误写|不对|有问题|不合理|不一定|不应|并非|不能|思考题|选择题|是非题|练习|[“”「」？?%]")
_MARK = r"(?:\\tsmarkcopy\{[0-9:]+\}\{)?"


def _disputed(text, start, end):
    """辨析题的标题、上下文也属于保护范围，不能只检查公式本行。"""
    if any(text.rfind(r"\begin{"+env+"}", 0, start) > text.rfind(r"\end{"+env+"}", 0, start)
           for env in _PROTECTED):
        return True
    # 在小节里另开“推导”等子标题时，仍须继承上级的辨析标志。
    active = {}
    for m in _HEADING.finditer(text, 0, start):
        level = {"chapter": 0, "section": 1, "subsection": 2, "subsubsection": 3}.get(m[1], 4)
        active = {k: v for k, v in active.items() if k < level}
        active[level] = m[2]
    before = text[:start].rstrip().rsplit("\n", 2)[-2:]
    after = text[end:].lstrip().split("\n", 1)[0]
    if _HEADING.match(after):
        after = ""
    return bool(_DEBATE.search("\n".join([*active.values(), *before, text[start:end], after])))


def _prepare_collision_examples(text):
    """给 numeric_evidence 恢复可识别的 SI 标记和解题标题，不在此处猜数值。

    仅收同题连续四个带符号式、代入和结果的等式。原有验算器仍须验证
    题给值、量纲、舍入和末尾复述，再一次性更新整组数字并记录日志。
    """
    if "平均碰撞次数" not in text or "平均自由程" not in text:
        return text
    example = re.compile(
        r"(?m)^[ \t]*\\begin\{example\}\s*(?P<problem>[^\n]{1,600})\s*\\end\{example\}\s*"
        r"(?P<label>(?:\\tsmarkcopy\{[0-9:]+\}\{)?(?:\\noindent\s*)?\\textbf\{解[：:]\})\}?[ \t]*\r?\n")
    formulas = (r"\bar{v}=\sqrt{\frac{8RT}{\piM}}=", r"n=\frac{p}{k_BT}=",
                r"\bar{\lambda}=\frac{1}{\sqrt{2}\pid^2n}=", r"\bar{Z}=\frac{\bar{v}}{\bar{\lambda}}=")
    changes = []
    for m in example.finditer(text):
        if not all(w in m["problem"] for w in ("平均碰撞次数", "平均自由程", "直径")):
            continue
        pos = m.end()
        for prefix in formulas:
            d = _DISPLAY.match(text, pos)
            if not d or d[1].count("=") != 3 or not _math(d[1]).startswith(prefix):
                break
            pos = d.end() + 1
        else:
            stop = text.find("\n", pos)
            stop = len(text) if stop < 0 else stop
            if (not re.fullmatch(_MARK + r"(?:故|所以|因此)?\s*\\\([^\n]{1,160}平均碰撞次数[^。\n]+次。?\}?\s*",
                                 text[pos:stop])
                    or _disputed(text, m.start(), stop)
                    or re.search(r"实验|测量|容器|器壁|修正|混合|比较|其他|有效直径", text[m.start():stop])):
                continue
            # 只规范数学环境里带显式空格的单位，保留原时戳及数字。
            part = text[m.start():m.end("label")] + "平均速率为" + text[m.end("label"):stop]
            part = re.sub(r"(?<=[0-9}])\\text\{ +([msK])\}(?=\\\))", r"\\,\\mathrm{\1}", part)
            changes.append((m.start(), stop, part))
    for start, end, new in reversed(changes):
        text = text[:start] + new + text[end:]
    return text


_DIFFUSION = r"D=\frac{1}{3}\bar{v}\bar{\lambda}"


def _model_relation(model, relation):
    # 不把 D∝1/n²、D∝1/n+… 等式的前缀当作 D∝1/n。
    return bool(re.search(r"(?:^|\\\(|\\\[|\$|[,，])" + re.escape(relation)
                          + r"(?=$|\\\)|\\\]|\$|[,，.。;；])", model))



_COMPARISON = re.compile(
    _MARK + r"(?P<condition>相同温度下|同温下|温度相同时)，(?:分子量|分子质量|摩尔质量)(?:较)?小的气体"
    r"\s*\\\(\\(?:overline|bar)\s*(?:\{v\}|v)\\\)\s*(?:较)?大，扩散(?:较|更)?快[；，。]")
_SOLID = re.compile(
    _MARK + r"(?P<claim>固体(?:的)?导热(?:性)?由晶格振动(?:（声子）)?(?:的输运)?决定)[，。]")


def _transport_conditions(text):
    """为有局部证据的结论补足适用范围；不推断具体实验的控制变量。"""
    if "扩散" not in text and "晶格振动" not in text and r"D\propto" not in text:
        return text
    edits = []
    for line in re.finditer(r"(?m)^[ \t]*(?P<body>[^\n]{1,1000})$", text):
        row = line["body"]
        solid = _SOLID.match(row)
        comparison = _COMPARISON.match(row)
        theory = re.fullmatch(_MARK + r"(?P<lead>理论给出|理论预言)[：:]?\}?\s*", row)
        if not (solid or comparison or theory) or _disputed(text, line.start(), line.end()):
            continue
        prior = text[:line.start()].rstrip()
        recent = prior[max(prior.rfind(r"\section{"), len(prior)-2600, 0):]
        if solid:
            # 只缩小到原文紧接着讨论的绝缘晶体；不拿金属或未知材料举例。
            material = re.match(r"[^。]{0,80}。(?:\}\\tsmarkcopy\{[0-9:]+\}\{)?"
                                r"(金刚石|绝缘晶体|钻石)中", row[solid.end()-1:])
            if (not material or "金属" in row
                    or re.search("仅|只靠|完全|电子|报道|传言|猜想|假设|假定|可能", row)):
                continue
            m, key = solid, "claim"
            change = f"在{material[1]}中，热量主要通过晶格振动（声子）传递"
        elif comparison:
            # 由 D=vλ/3 只能在相同 λ 下直接由速率比较 D。
            start = prior.rfind(r"\[")
            prev = _DISPLAY.fullmatch(prior, prior.rfind("\n", 0, start)+1) if start >= 0 else None
            local = recent[max(0, recent.rfind(r"\subsection{"), len(recent)-400):] + row
            if (not prev or _math(prev[1]) != _DIFFUSION or _DEBATE.search(local)
                    or re.search(r"自由程|截面|直径|混合|多组分|量子|非理想|容器|器壁|\\(?:ne|neq)\b", local)):
                continue
            m, key = comparison, "condition"
            change = "在温度和平均自由程都相同时"
        else:
            display = _DISPLAY.match(text, line.end()+1)
            if not display or not re.fullmatch(
                    r"(?:\\(?:eta|kappa)\\proptoT\^\{1/2\},)*D\\proptoT\^\{3/2\}", _math(display[1])):
                continue
            # 本节必须明列 D 与 n 的关系，并且有刚球假设；只限定理论项。
            tail = text[display.end():display.end()+600].split(r"\subsection{")[0].split(r"\section{")[0]
            model = _math(recent)
            required = (_DIFFUSION, r"\bar{\lambda}\propto1/n", r"D\propto1/n")
            if (not all(_model_relation(model, relation) for relation in required)
                    or not re.search(r"(刚|硬)球(?:模型|假设)", recent + tail)
                    or _DEBATE.search(re.sub(r"(?m)^%%FIG\d+%%\s*$", "", recent + tail))
                    or re.search(r"定压|定容|等容|等压|压强(?:保持)?不变|定(?:数)?密度|密度(?:不变|固定)|"
                                 r"固定(?:数密度|密度|体积)|混合|多组分|非理想|拒绝|不采用|不满足|不适用",
                                 recent + tail)):
                continue
            m, key = theory, "lead"
            change = "定压下，" + theory["lead"]
        edits.append((line.start("body")+m.start(key), line.start("body")+m.end(key), change))
    for start, end, replacement in reversed(edits):
        text = text[:start] + replacement + text[end:]
    return text


def _second_moment(text):
    """A relation between second moments implies one between RMS speeds only.

    Require an independent mean-speed derivation immediately afterwards.
    Preserve its result; never infer a mean from a second moment.
    """
    if "相对速率" not in text or r"\overline{" not in text:
        return text
    pattern = re.compile(
        r"(?P<second>\\overline\{(?P<x>[a-z])\^2\}=2\\overline\{(?P<y>[a-z])\^2\}),"
        r"(?:(?P=second),)?\\bar\{(?P=x)\}(?:\\approx|=)"
        r"(?P<rms>\\sqrt\{\\overline\{(?P=x)\^2\}\}=\\sqrt\{2\}\\sqrt\{\\overline\{(?P=y)\^2\}\})"
        r"(?:\\approx\\sqrt\{2\}\\bar\{(?P=y)\})?")
    def fix(m):
        found = pattern.fullmatch(_math(m[1]))
        if not found or found["x"] == found["y"]:
            return m[0]
        intro = text[:m.start()].rstrip().split("\n")[-1]
        after = text[m.end():m.end()+450]
        tail = after.partition("与上式一致")[0]
        if ("统计平均" not in intro or "相对速率分布" not in tail
                or len(tail) == len(after) or _UNSAFE.search(intro)
                or _UNSAFE.search(tail.replace(r"\[","").replace(r"\]",""))
                or _disputed(text, m.start(), m.end()+len(tail))):
            return m[0]
        x, y = found["x"], found["y"]
        if (r"\bar{"+x+r"}=\sqrt{2}\bar{"+y+"}") not in _math(tail):
            return m[0]
        return ("\\[\n" + found["second"] + ",\\qquad\n" + found["rms"] +
                ".\n\\]\n这是均方根速率的关系。平均速率之比还需由分布求出。")
    return _DISPLAY.sub(fix, text)


def _evaporation_rate(text):
    """Reconcile the initial rate with the derived mass loss and the lifetime in the same example."""
    if "蒸发" not in text:
        return text
    for_example = re.compile(r"(?s)\\begin\{example\}.*?(?=\\(?:begin\{example\}|(?:sub)*section\{)|\Z)")
    def reconcile(m):
        question, sep, solution = m[0].partition(r"\end{example}")
        if (not sep or "蒸发速率" not in question or "蒸发完" not in question
                or not re.search("试证|求证|证明", question)
                or re.search(r"辨析|错误|反例|质疑|是否|修正|正误|[?？]|凝结", m[0])):
            return m[0]
        compact = lambda line: re.sub(r"\s|\\[,;!]", "", line).replace(r"\dfrac", r"\frac")
        # Do not infer a sign from the density subscripts alone. Require the
        # initial rate, the differential identity and the lifetime denominator.
        derivation = compact(solution[:2300])
        for match in re.finditer(r"蒸发速率为\s*\\\(([A-Za-z])=4\\pi\s*D\((\\rho(?:_\w|_\\infty)?)\s*-\s*"
                                 r"(\\rho(?:_\w|_\\infty)?)\)([A-Z])\\\)", question):
            rate, far, near, radius = match.groups()
            if far == near:
                continue
            diff = "(" + near + "-" + far + ")"
            factor = rate + r"=4\piD" + diff
            if (factor + radius in derivation and r"-\frac{dm}{dt}=" + factor + radius.lower() in derivation
                    and "{2D" + diff + "}" in compact(question)):
                question = question[:match.start(2)] + near + "-" + far + question[match.end(3):]
                break
        return question + sep + solution
    return for_example.sub(reconcile, text)


def _debye_modes(block):
    """态密度只数模式。必须看到每模平均能量乘同一 D(ω)，不动带占据数的定义。"""
    if ("声子数" not in block or re.search(r"占据|占有|激发数|不是|不等于|并不|不应|不能[^。\n]{0,20}声子数", block)
            or not re.search(r"\\int_0\^\{?\\omega_D\}?\\frac\{\\hbar\\omega\}"
                             r"\{e\^\{\\hbar\\omega/\(?(?:k_B|k_\{B\})T\)?\}-1\}"
                             r"D\(\\omega\)d\\omega", _math(block))):
        return block
    # 保留原句、时间戳及所有公式，仅限直接定义，不能替换后面真实的声子数。
    block = re.sub(r"(\\\(D\(\\omega\)\\\)\s*(?:称为|为|是)态密度[，,]\s*(?:为|即|表示)"
                   r"单位体积[、，]单位频率(?:间隔)?内的)声子数(?:目)?(?=[；。，])",
                   r"\1振动模式数", block)
    return re.sub(r"(\\\(D\(\\omega\)(?:\\,|\s)*d\\omega\\\)\s*(?:为|是|表示)单位体积内频率在"
                  r"\s*\\\(\\omega\s*\\sim\s*\\omega\s*\+\s*d\\omega\\\)\s*内的)"
                  r"声子数(?:目)?(?=[；。，])", r"\1振动模式数", block)


def _heat_capacity_basis(text):
    """按同一节态密度和粒子数的定义核对热容尺度，不跨题或替换变量定义。"""
    if "热容" not in text:
        return text
    boundary = re.compile(r"(?m)(^\\(?:chapter|(?:sub)*section|paragraph)\*?\{[^\n]*\n|"
                          r"\\(?:begin|end)\{(?:" + "|".join(_PROTECTED + ("center", "figure")) + r")\})")
    parts = boundary.split(text)
    depth = offset = 0
    for i in range(0, len(parts), 2):
        head = parts[i-1] if i else ""
        depth += int(head.startswith(r"\begin")) - int(head.startswith(r"\end"))
        block = parts[i]
        start = offset + len(head)
        offset = start + len(block)
        if (depth or "热容" not in block or len(block) > 4500
                or _disputed(text[:start], start, start)
                or re.search(r"错误|反例|故意|辨析|误写|是否|判断|原文|原式|题设|引述|引用|正误|"
                             r"不成立|不正确|误区|有误|改错|纠错|[“”「」]|不要|不应|不能(?:写|说|推导|得到|求得)|"
                             r"并非|[?？%]|\\(?:begin|end)\{(?:theorem|proof|definition)\}", head+block)):
            continue
        subject = head + block
        flat = _math(subject)
        if ("杜隆" in subject and "珀蒂" in subject and "3R" in flat
                and re.search(r"3k_\{?B\}?", flat)):
            # 三维晶格高温经典极限按原子计数。避免误改讨论反例或每摩尔化合物的文字。
            block = re.sub(r"故所有晶体的分子热容为\s*(\\\(\s*3\s*k_\{?B\}?\s*\\\))，"
                           r"摩尔热容为\s*(\\\(\s*3\s*R\s*\\\))",
                           r"故在高温经典极限下，每个原子的晶格热容为 \1，按一摩尔原子计为 \2", block)
        if ("单原子" in subject and "爱因斯坦" in subject
                and re.search(r"\\\(N\\\)(?:为|是|表示)总(?:分子|原子|粒子)数", flat)
                and re.search(r"C(?:_[Vv])?\(T\)(?:=[^。；]{1,130}?)?=3Nk_\{?B\}?", flat)
                and not re.search(r"单位体积|数密度|/V|\}\{V\}|V\^\{?-1|体积为|除以体积|归一化|不是|不应", flat)):
            block = re.sub(r"((?:推导出?|求得|得到)单原子(?:晶体|固体)的)体积比热容([为。，：])",
                           r"\1总热容\2", block)
        # 只有积分、上下极限都指同一个 C_v，并明确 n 是数密度时才统一因子。
        if ("德拜" in subject and "单位体积" in subject and "态密度" in subject
                and re.search(r"\\\(n\\\)(?:为|是|表示)(?:分子|原子|粒子|粒子数|原子数|分子数|数)密度", flat)
                and not re.search(r"总热容|整个样品|总(?:分子|原子|粒子)?数|改用|乘以体积|[改换]为|"
                                  r"摩尔热容|/V|\}\{V\}|V\^\{?-1|不是|不应|不成立", flat)):
            basis = re.search(r"(C_[vV])=9nk_\{?B\}?[^。；]{0,100}?\\int", flat)
            if not basis:
                continue
            block = _debye_modes(block)
            match = re.search(r"(?:高温极限|T\s*\\gg\s*\\theta_\{?D\}?)[^\n]{0,125}?热容(?:趋于|趋近于?|为)(?:定值)?\s*"
                              r"\\\(\s*3\s*(?P<high>N)\s*k_\{?B\}?\s*\\\)[^\n]{0,115}?"
                              r"(?:\s*\\item\s*)?(?:低温极限|(?:当\s*)?\\\(T\s*\\ll\s*\\theta_\{?D\}?)"
                              r"[^\n]{0,120}?\n\s*\\\[\s*" + re.escape(basis[1]) +
                              r"\s*(?:\\approx|\\sim|=)\s*\\(?:d?frac)\{12\\pi\^4\s*"
                              r"(?P<low>N)\s*k_\{?B\}?\}\{5\}[^\n]*?\\theta_\{?D", block)
            if match and re.search(re.escape(basis[1]) + r"=9nk_\{?B\}?.{0,100}?\\int",
                                   _math(block[:match.start()])):
                for field in ("low", "high"):
                    j = match.start(field)
                    block = block[:j] + "n" + block[j+1:]
        parts[i] = block
    return "".join(parts)


_RADIATIVE_COMPARISON = re.compile(
    r"(?:由于)?(?:热)?辐射的?热流密度(?:通常|一般)(?:较小|很小)，"
    r"(?:一般|常规)散热问题中(?:不优先考虑(?:热)?辐射|首先考虑热传导)。")
_MEMORY = re.compile(
    r"(?:获取(?:并|与|和)(?:记录|处理)信息(?:时|的过程本身是熵增过程，))"
    r"小妖的记忆熵(?:降低|减小)(?:而|，)环境熵增加(?:，因为小妖在做计算，并非不耗能量)?。")


def _thermal_claims(text):
    """按定义核对有明确物理对象的陈述。保留原时间戳、条件、实验观测与引文。"""
    if not any(s in text for s in ("热流密度", "记忆熵", "守恒量", "熵增过程")):
        return text
    changes = []
    laws = [m for m in _DISPLAY.finditer(text)
            if re.fullmatch(r"[qQ]=\\(?:var)?epsilon\\sigmaT\^(?:4|\{4\})", _math(m[1]))]
    for row in re.finditer(r"(?m)^[^\n]{1,1800}$", text):
        line = row[0]
        if not any(s in line for s in ("热流密度", "记忆熵", "守恒量", "熵增过程")):
            continue
        # Restrict this exception to the affirmative double negative within a full memory claim.
        checked = text
        if "并非不耗能量" in line and _MEMORY.search(line):
            checked = text[:row.start()] + line.replace("并非不耗能量", "处理消耗能量") + text[row.end():]
        if _disputed(checked, row.start(), row.end()) or re.search(
                r"\\(?:begin|end|section|subsection)\b|假设|反设|题设|故意|可能有误|有人认为|原文|若认为", line):
            continue
        def whole(m):
            prefix = line[:m.start()]
            return not prefix or bool(re.search(r"(?:[。！？]|\\tsmarkcopy\{[\d:]+\}\{)$", prefix))
        new = line
        # Keep emitted flux separate from net heat exchange. Emissivity and a fourth
        # power law are not enough to rank modes without a convection coefficient.
        if "热流密度" in line and _RADIATIVE_COMPARISON.search(line):
            preceding = [law for law in laws if 0 <= row.start()-law.end() < 1600]
            if preceding:
                neighborhood = text[preceding[-1].end():row.end()]
                if ("发射率" in neighborhood and "辐射" in neighborhood
                        and len(re.findall(r"\\section\{", neighborhood)) <= 1
                        and not re.search(r"实测|实验条件|给定|强制对流|本装置|本例|自然对流", line)):
                    def compare(m):
                        if not whole(m):
                            return m[0]
                        if "首先考虑" in m[0]:
                            return "散热设计中应按具体工况比较导热、对流和净辐射，不能只凭发射功率判断主次。"
                        return ("上式给出发射功率密度。净辐射还取决于环境温度及辐射交换条件，"
                                "与对流相比的大小还取决于对流换热系数。")
                    new = _RADIATIVE_COMPARISON.sub(compare, line)
        elif ("记忆熵" in line and re.search("麦克斯[韦威]妖", line) and "擦除" in line
              and not re.search("初态|已知比特|条件熵|相关性|反馈|量子|可逆测量", line)):
            new = _MEMORY.sub(lambda m: (
                "记录和擦除须分开讨论。例如，初态确定的记忆位忠实记录一个等概率比特后，"
                "其自身的信息熵从零增至一比特；减少的是已知记录后对被测量的不确定性。"
                if whole(m) else m[0]), line)
        elif "守恒量" in line:
            # Require all three conjugate pairs in the same derivation. Do not change unrelated conservation laws.
            pairs = (("能量", "温度", "1/T", "E"), ("体积", "压强", "p/T", "V"),
                     ("粒子数", "化学势", r"\mu/T", "N"))
            if all("交换" + x + "，守恒量为" + y in line and
                   sign + "=" in _math(line) and r"\partialS/\partial" + var in _math(line)
                   for x,y,sign,var in pairs):
                new = new.replace("相互作用与守恒量的对应关系", "相互作用与平衡条件的对应关系")
                for x,y,_,_ in pairs:
                    new = new.replace(f"交换{x}，守恒量为{y}", f"交换{x}，平衡时双方{y}相等")
        elif ("熵增过程" in line and "可逆绝热" in line and "孤立系统" in line
              and "熵增加原理" in text[row.end():row.end()+450]
              and not re.search("开放|非孤立|吸热|放热|反例|自发性", line)):
            new = re.sub(r"凡涉及不可逆(?:或混乱度提升)?的过程，都是熵增过程。",
                         lambda m: "孤立系统发生不可逆过程时，总熵增加。" if whole(m) else m[0], line)
        if new != line:
            changes.append((row.start(), row.end(), new))
    for start, end, new in reversed(changes):
        text = text[:start]+new+text[end:]
    return text


_CARNOT_PERCENT = re.compile(
    r"卡诺(?:热机|循环)?(?:的)?(?:理论)?效率(?:可达|可达到|为)?(?:大?约|近似)(?:为)?\s*"
    r"(?:\\\(|\$)?\s*(?P<number>\d{1,2}(?:\.\d{1,2})?)\s*\\%(?:\\\)|\$)?(?=[，,。；;}\s]|$)")
_TEMP_VALUE = r"(-?\d{1,4}(?:\.\d{1,3})?)"
_TEMPERATURE = re.compile(
    r"T_([a-zA-Z0-9])(?:=|\\sim|\\approx)" + _TEMP_VALUE + r"(K|℃|°C)"
    r"(?:[（(]约?" + _TEMP_VALUE + r"K[)）])?")


def _carnot_percent(row, prior):
    """两温度同句、明确效率定义和上下标方向。摄氏值与附注的约数须相容。"""
    claims = list(_CARNOT_PERCENT.finditer(row))
    if len(claims) != 1:
        return row
    claim = claims[0]
    source = re.split("[。；;]", row[:claim.start()])[-1]
    source = re.sub(r"\\[(),! ]|\$|\s+", "", source)
    source = re.sub(r"\\mathrm\{([CK])\}", r"\1", source)
    source = re.sub(r"\^(?:\{\\circ\}|\\circ)", "°", source)
    source = re.sub(r"T_\{(\w)\}", r"T_\1", source)
    temps = list(_TEMPERATURE.finditer(source))
    if len(temps) != 2 or temps[0][1] == temps[1][1] or source.count("T_") != 2:
        return row
    if not re.fullmatch(r"[，,、和与及]+", source[temps[0].end():temps[1].start()]):
        return row
    if not re.fullmatch(r"[，,]?(?:此时|时|则)?(?:其|该)?(?:理论上)?", source[temps[1].end():]):
        return row
    values = []
    for _, value, unit, rounded in (t.groups() for t in temps):
        k = float(value) + (0 if unit == "K" else 273.15)
        approx = float(rounded) if rounded else k
        if k <= 0 or abs(k - approx) > .04*k:
            return row
        values.append((k, approx))
    hot, cold = temps[0][1], temps[1][1]
    law = re.sub(r"T_\{(\w)\}", r"T_\1", _math(prior))
    if not re.search(r"\\eta(?:_(?:[cC]|\{(?:[cC]|\\text\{可逆\})\}))?=1-"
                     + re.escape(rf"\frac{{T_{cold}}}{{T_{hot}}}") + r"(?:[.,，。；;]|\\\]|\\\)|\$|$)", law):
        return row
    eta, rounded_eta = (100 * (1 - lo / hi) for hi, lo in zip(*values))
    reported = float(claim["number"])
    # 同时容忍温度和效率的近似值。两种换算都偏离 3 个百分点以上才动原稿。
    if not 1 <= eta <= 99 or min(eta, rounded_eta)-3 <= reported <= max(eta, rounded_eta)+3:
        return row
    return row[:claim.start("number")] + f"{eta:.0f}" + row[claim.end("number"):]


def _carnot_cycles(text):
    if "卡诺" not in text:
        return text
    edits = []
    # 时间分包标记不属于正文。仅在判断上下文时遮蔽，所有字符位置保持不变。
    context = re.sub(r"(?m)^%(?= packets: \d+-\d+\s*$)", " ", text)
    context = re.sub(r"实际循环并非(?=(?:完全)?卡诺循环)", "实际循环不同", context.replace(r"\%", "  "))
    for row in re.finditer(r"(?m)^[^\n]{1,1200}$", text):
        line = row[0]
        if "卡诺" not in line or "效率" not in line or r"\%" not in line:
            continue
        if (_disputed(context, row.start(), row.end())
                or re.search(r'\\(?:begin|end|item|caption)|假设|有人|误认为|误以为|宣称|声称|引述|板书|"', line)):
            continue
        prior = re.split(r"\\(?:chapter|(?:sub)*section)\b", text[max(0, row.start()-1200):row.start()])[-1]
        fixed = _carnot_percent(line, prior)
        if fixed != line:
            edits.append((row.start(), row.end(), fixed))

    # 只补全夹在“带符号的两个热温比相加为零”和“可逆闭合积分为零”之间的孤立单项。
    displays = list(_DISPLAY.finditer(text))
    for i in range(1, len(displays)-1):
        prev, item, limit = displays[i-1:i+2]
        term = re.fullmatch(r"\\frac\{\\deltaQ_([ijk])\}\{T_\1\}", _math(item[1]))
        if not term or not _adjacent(text, displays, i+1, 1):
            continue
        intro = _intro(text, item)
        link = text[item.end():limit.start()]
        if not (re.search(r"微小卡诺循环.*(?:每个|每一|各)(?:微小|小)(?:卡诺)?循环(?:都|均)?有[：:]?\}?\s*$", intro)
                and re.search(r"求和.*极限.*可逆循环", link)
                and _math(limit[1]) in (r"\oint_{\text{可逆}}\frac{\deltaQ}{T}=0", r"\oint\frac{\deltaQ}{T}=0")):
            continue
        if (item.start()-prev.end() > 800 or _disputed(context, item.start(), limit.end())
                or _DEBATE.search(text[prev.end():item.start()])
                or not re.search(r"(?:^|[,，;；])\\frac\{Q_(\w)\}\{T_\1\}\+\\frac\{Q_((?!\1)\w)\}\{T_\2\}=0$", _math(prev[1]))):
            continue
        fixed = re.sub(r"(?:将|把)(?:由)?有限个卡诺循环组成的可逆循环(?:分割|分解)为无限个微小卡诺循环",
                       "用一系列微小卡诺循环逼近任意可逆循环", intro)
        start = text.rfind(intro, 0, item.start())
        if fixed != intro:
            edits.append((start, start+len(intro), fixed))
        idx = term[1]
        formula = rf"\sum_{{{idx}=1}}^{{2}}\frac{{\delta Q_{idx}}}{{T_{idx}}}=0"
        edits.append((item.start(1), item.end(1), re.sub(
            r"^(\s*).*?([.,，。;；]?\s*)$", lambda m: m[1]+formula+m[2], item[1], flags=re.S)))
    for a, b, replacement in sorted(edits, reverse=True):
        text = text[:a] + replacement + text[b:]
    return text


def repair(text: str) -> str:
    text = _carnot_cycles(text)
    text = _heat_capacity_basis(_thermal_claims(text))
    text = _evaporation_rate(_second_moment(text))
    text = _prepare_collision_examples(text)
    text = _transport_conditions(text)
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
                or _disputed(text, display.start(), display.end())):
            continue
        change = check(text, displays, i, intro, tail)
        if change:
            edits.append(change)
    for start, end, replacement in reversed(edits):
        text = text[:start] + replacement + text[end:]
    return text
