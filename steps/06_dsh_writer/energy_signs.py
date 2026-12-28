"""核对机械能和自由能的正负号，并按原始板书和口述恢复遗漏的微观热功推导。"""
from __future__ import annotations

import re
from fractions import Fraction

from keypoints import _ROW
from thermal_evidence import repair_signs


_DISPLAY = re.compile(r"\\\[(?P<body>[^\[\]%]{1,120})\\\]|\$\$(?P<dollars>[^$%]{1,120})\$\$")
_DEFINITION = re.compile(r"G=(?:(?:H-TS|F\+[pP]V)=)?[EU](?:\+[pP]V-TS|-TS\+[pP]V)[,.，。]?")
_HEADING = re.compile(r"\\(?:chapter|(?:sub)*section|paragraph)\*?\{[^{}\n]*\}")
_PROTECTED = re.compile(r"\\(begin|end)\{(quote|quotation|verbatim|exercise|problem|example|lstlisting)\*?\}")
_GUARD = re.compile(
    r"反例|辨析|错|不对|误写|误区|口误|反向|(?<!可)逆过程|输出功|可用功|对外|最大功|负功|符号约定"
    r"|老师|教师|教授|课堂|原话|原文|讲者|课件|板书|转述|有人|同学|引述|引用|[“”「」‘’？?%\"]"
    r"|习题|练习|例题|思考|证明|作业|题目|题干|判断|选择题|填空|试问|是否|假设|若|如果|并非|不是|不应|不能|不要"
    r"|\\(?:verb|item|texttt)\b"
)
_TERM = r"(?:[pP]\s*(?:\\,)?\s*V|T\s*(?:\\,)?\s*S)"
_INLINE = rf"(?:\\\(\s*{_TERM}\s*\\\)|\$\s*{_TERM}\s*\$|{_TERM})"
_PART = (
    r"(?:(?:排开|排除|挤开|排挤)(?:周围)?(?:环境|大气|空气|空间|体积)(?:物质)?(?:所需|所做|需要)的"
    r"|(?:周围)?(?:环境|热浴|热源)(?:在[恒定等]温(?:条件)?下)?(?:自发|免费|所|可)?(?:提供|供给|给予|赋予)(?:系统)?的)?"
    rf"[ \t]*{_INLINE}[ \t]*(?:功|能量|热量|项)?"
)
_OP = r"(?:加上|加进|计入|减去|扣除|扣去)"
_WORK = r"(?:(?:需要|所需|所要)(?:做|作|付出)的(?:功|能量)|所需的?功)"
_PAIR = re.compile(
    rf"(?P<noun>{_WORK}|吉布斯自由能)"
    rf"(?P<both>(?:还?要|需|应)?(?:同时|一并)?{_OP}(?:两项[：:]|(?=排开|挤开|热浴|热源|环境)))?"
    rf"(?P<label1>一是|第一项是|(?:其中)?一项[是为]|既要|既|先要|要|需|应)?(?P<op1>{_OP})?(?P<first>{_PART})(?P<suffix1>(?:要|需|应)?{_OP})?"
    r"(?P<sep>[，,；;和与][ \t]*)"
    rf"(?P<label2>二是|第二项是|另一项[是为]|又要|又|还要|再|然后)?(?P<op2>{_OP})?(?P<second>{_PART})(?P<suffix2>(?:要|需|应)?{_OP})?"
    r"(?=[。．.，,；;：:}\s]|$)"
)
_INTERNAL = re.compile(r"(?:(?:系统|体系)(?:自身|本身|固有)?的?)?内能[ \t]*"
                       r"(?:\\\(\s*[EU]\s*\\\)|\$\s*[EU]\s*\$|[EU])")
_COST = rf"(?:{_INTERNAL.pattern}|{_PART})"
_THREE = re.compile(
    rf"{_WORK}(?:还?要|需|应)?(?:同时|一并)?{_OP}[两三]项[：:]\s*"
    rf"(?:第?一(?:项)?[是为])(?P<a>{_COST})[，,；;]\s*"
    rf"(?:第?二(?:项)?[是为])(?P<b>{_COST})[，,；;]\s*"
    rf"(?:第?三(?:项)?[是为])(?P<c>{_COST})(?=[。．.}}]|$)"
)


def _three_costs(match, body):
    """从同一 G 定义核对基准内能、排开环境的支出和热浴供热，三种角色各一次。"""
    terms = {}
    for part in match.groups():
        if _INTERNAL.fullmatch(part):
            key = "E" if "E" in part else "U"
        elif "V" in part and not re.search("供|予", part):
            key = "pV" if "p" in part else "PV"
        elif "S" in part and not re.search("排|挤", part):
            key = "TS"
        else:
            return match[0]
        if key in terms or key not in body:
            return match[0]
        terms[key] = part.strip()
    if "TS" not in terms or not ({"E", "U"} & terms.keys()):
        return match[0]
    energy = terms.get("E") or terms["U"]
    pressure = terms.get("pV") or terms["PV"]
    return ("若以空系统为内能、体积和熵的零点并按可逆过程计算，所需的非体积输入功等于"
            + energy + "，加上" + pressure + "，减去" + terms["TS"])


def _correct(pair: re.Match) -> str:
    parts = [pair["first"], pair["second"]]
    pressure = ["V" in part for part in parts]
    if pressure[0] == pressure[1]:
        return pair[0]
    for part, pv in zip(parts, pressure):
        if (("排" in part or "挤" in part) and not pv) or (("供" in part or "予" in part) and pv):
            return pair[0]
    ops = [pair["op1"], pair["op2"]]
    suffixes = [pair["suffix1"], pair["suffix2"]]
    if any(suffixes):
        # 后置的两个动词已正确，只将冲突的总述改成中性措辞。
        if (pair["both"] and pair["both"][-1] in "：:" and not any(ops) and all(suffixes)
                and all(op.endswith(("加上", "加进", "计入")) == pv for op, pv in zip(suffixes, pressure))):
            return pair[0].replace(pair["both"], "涉及两项修正" + pair["both"][-1], 1)
        return pair[0]
    if not pair["both"] and not all(ops):
        return pair[0]
    if not pair["both"] and all((op in ("加上", "加进", "计入")) == pv
                                for op, pv in zip(ops, pressure)):
        return pair[0]
    signs = ["加上" if pv else "减去" for pv in pressure]
    if pair["both"] and pair["both"][-1] not in "：:":
        if any(ops) or pair["label1"] or pair["label2"]:
            return pair[0]
        return pair["noun"] + "应在内能基础上" + signs[0] + parts[0] + "，" + signs[1] + parts[1]
    intro = "涉及两项修正" + pair["both"][-1] if pair["both"] else ""
    return (pair["noun"] + intro + (pair["label1"] or "") + signs[0] + parts[0]
            + pair["sep"] + (pair["label2"] or "") + signs[1] + parts[1])


_SUM = re.compile(r"(吉布斯自由能|吉布斯函数)(?:是|等于)焓(?:与|和)亥姆霍兹自由能的(?:叠加|加和|和)(?=[：:。])")
_USEFUL = re.compile(
    r"(?:^|(?<=[，,。；;：:}]))(?:则|此时)?[ \t]*(?:焓\s*)?(?:焓|\\\(\s*H\s*\\\)|\$\s*H\s*\$)\s*"
    r"(?:就是|是|等于)(?:可用功|有用功|(?:可以|能够|可)?(?:重新)?(?:恢复|回收|收回)的[、，,]?"
    r"(?:可资)?利用(?:来)?[做作]有用功的能量)(?=[。；;，,])"
)
_HEAT = re.compile(
    r"(?:\\\(\s*TS\s*\\\)|\$\s*TS\s*\$)\s*这一项[，,](?P<claim>它是环境(?:所)?(?:提供|赋予)的能量)(?=。)"
)
_NOTE_GUARD = re.compile(
    r"反例|辨析|错|不对|不正确|不成立|误写|误区|口误|原话|原文|引用|引述|老师|教师|课件|板书|有人|同学"
    r"|习题|练习|例题|思考|作业|题目|题干|判断|选择题|填空|试问|是否|[“”「」‘’？?%\"]|\\(?:verb|item|texttt)\b"
    r"|绝热|[定恒等]容|开口|开放|不可逆|稳流|仅当|熵变为零|等熵|符号约定|前提|有误|并非事实|是误"
    r"|教授|讲者|转述|课堂(?:上)?(?:说|称|引述)|假定|假若|假如|假设|反驳|质疑|并不成立"
)
_SCOPE_END = re.compile(r"\\(?:chapter|(?:sub)*section|paragraph)\b|\\(?:begin|end)\b|G\s*=|%")


def _fixed_tp(s):
    return bool(re.search("[定恒等]温", s) and re.search("[定恒等]压", s)
                and not re.search(r"(?:非|不)[定恒等][温压]|[定恒等]容|绝热|不可逆", s))


def _definition_notes(text, equation, before):
    """同节同定义后的两种直接等同。保护条件、质疑、原话及其他过程。"""
    if "吉布斯" not in before and not _fixed_tp(before):
        return
    start = equation.end()
    stop = _SCOPE_END.search(text, start, start + 1400)
    end = stop.start() if stop else min(len(text), start + 1400)
    for row in re.finditer(r"[^\r\n]+", text[start:end]):
        value = row[0]
        if not ("亥姆霍兹" in value or "有用功" in value or "可用功" in value):
            continue
        offset = start + row.start()
        # “免费”仅作名称释义，其余引号仍保护整段。连看前后文，拒绝质疑或题设。
        scope = before + text[start:offset] + value + text[offset+len(value):end].lstrip()[:48].partition("。")[0]
        if _NOTE_GUARD.search(scope.replace("“免费”", "")):
            continue
        for pattern in (_SUM, _USEFUL):
            matches = list(pattern.finditer(value))
            if len(matches) != 1:
                continue
            match = matches[0]
            lead = value[:match.start()].rpartition("。")[2]
            if re.search("不|并非|假设|若|如果|假如|只有|除非", lead):
                continue
            if pattern is _SUM:
                result = match[1] + "可由内能加上压力与体积的乘积、再减去温度与熵的乘积得到"
            elif re.search("(?<!可)逆过程", lead) or _fixed_tp(lead):
                result = (r"不能直接把焓 \(H\) 当作可回收的有用功。"
                          r"对只与单一热浴换热的封闭系统，在恒温恒压下，非体积输出功的上限为"
                          r" \(-\Delta G\)，可逆时达到该上限")
                heat = _HEAT.search(value, 0, match.start())
                if heat and not re.search("假|若|如果|并非|除非|只有", value[:heat.start()].rpartition("。")[2]):
                    yield (offset + heat.start("claim"), offset + heat.end("claim"),
                           r"其中 \(S\) 是系统的熵。等温可逆时，系统吸热为 \(Q=T\Delta S\)，若初态熵为零，则 \(Q=TS\)")
            else:
                continue
            yield offset + match.start(), offset + match.end(), result


_DIMENSION = re.compile(
    r"(?:\\\(\s*T\s*S\s*\\\)|\$\s*T\s*S\s*\$)\s*(?:这?一项[，,]\s*它)?(?:是|为|对应|等于)"
    r"(?P<heat>(?:(?:环境|系统|体系|热源)(?:所)?(?:吸收?|放出|提供|交换)的)?热量?)"
    r"(?:与|和)(?:系统的?)?熵的(?:乘积|积)(?=[；;。])"
)


def _dimension_edits(text, start):
    """由 G 的定义检查同一节的量纲，热量与熵相乘不可能是能量。"""
    stop = _SCOPE_END.search(text, start, start + 1400)
    end = stop.start() if stop else min(len(text), start + 1400)
    area = text[start:end]
    for m in _DIMENSION.finditer(area):
        previous, _, line = area[:m.start()].rpartition("\n")
        tail = area[m.end():].partition("\n")[0]
        context = re.sub(r"“(?:免费|[A-Za-z]+(?: [A-Za-z]+){0,2})”", "", line + tail)
        if (_NOTE_GUARD.search(context) or re.search(r"并非$|不$|假设|若说|如果说|能否|质疑|不妥|课堂(?:上)?说|转述", line)
                or _NOTE_GUARD.search(previous.rstrip().rpartition("\n")[2])):
            continue
        yield start + m.start("heat"), start + m.end("heat"), r"热力学温度 \(T\)"


# 只有独立陈述和邻接的定义、积分或极限能互证时才改，不能从裸关键词猜方向。
_BUILD_WORK = re.compile(
    rf"(?:{_WORK}|所需的?输入功|需要的?输入功)(?:是|为)?(?:最多|最大)(?=。)"
)
_ZERO_ENTROPY = re.compile(
    r"由[ \t]*\\\(\s*dS\s*=\s*\\delta\s*Q\s*/\s*T\s*\\\)[，,]"
    r"(?:取|以)零温为零熵基准[，,](?:可得|得到?|求得)绝对熵"
)
_LOW_T = re.compile(
    r"(?:充分)?低温(?:区|下|时|极限下)[，,]?德拜(?:模型的?)?曲线(?:位于|在)"
    r"爱因斯坦(?:模型的?)?曲线(?:下方|之下)(?=[，,。])"
)
_QUESTION = re.compile(
    r"辨别|反驳|命题判断|反证|待核实|不妥|不成立|不合理|正确与否|正确吗|说法|如下观点|请问|能否|指出问题|"
    r"若说|如果说|并非|不能说|不应|不该|不是说|误认为|举例|题解|请选择|原题|错误选项|^\\item\[|\\verb\b"
)


def _preceding_gibbs(context):
    """仅允许同一自由能定义延续到名称、用途等子标题，遇到其他 G 定义即停。"""
    for eq in reversed(list(_DISPLAY.finditer(context))):
        body = re.sub(r"\s+|\\[,!; ]", "", eq["body"] or eq["dollars"])
        if not body.startswith("G="):
            continue
        between = context[eq.end():]
        return (_DEFINITION.fullmatch(body)
                and all("自由能" in h[0] for h in _HEADING.finditer(between))
                and not _PROTECTED.search(between)
                and not re.search(r"辨析|反例|错误|误区|题干|引用|练习|判断|例题|作业|质疑", between))
    return False


def _thermo_relations(text):
    """保留行数、时间戳、公式和图注。定义只在同节生效，列举 TS 时另查最近的 G 定义。"""
    if not any(key in text for key in ("自由能", "绝对熵", "德拜")):
        return text
    edits = []
    active = []
    heading, section = "", 0
    titles = {}
    for line in re.finditer(r"[^\r\n]+", text):
        row, start, end = line[0], line.start(), line.end()
        if _PROTECTED.search(row):
            for env in _PROTECTED.finditer(row):
                if env[1] == "begin":
                    active.append(env[2])
                elif active and active[-1] == env[2]:
                    active.pop()
            continue
        if active:
            continue
        title = _HEADING.search(row)
        if title:
            heading, section = row, end
            kind = title[0].partition("{")[0].rstrip("*")
            level = {r"\chapter": -1, r"\paragraph": 10}.get(kind, kind.count("sub"))
            titles = {k: v for k, v in titles.items() if k < level}
            titles[level] = row
            continue
        if not any(key in row for key in ("乘积", "熵的积", "最多", "最大", "热量为", "零熵基准", "德拜")):
            continue
        before = text[max(section, start-2000):start]
        after = text[end:end+480]
        stop = _HEADING.search(after)
        if stop:
            after = after[:stop.start()]
        # 标题标明辨析、前一行引述、后一行提出反驳时均须保留原话。
        nearby = before.rstrip().rpartition("\n")[2] + "\n" + after.lstrip().partition("\n")[0]
        nearby = re.sub(r"(?m)^\s*%%FIG\d+%%\s*$", "", nearby)
        if re.match(r"\s*\\item\s", row):
            nearby = re.sub(r"绝热|[等定恒]容", "", nearby)
        guard = "\n".join(titles.values()) + "\n" + nearby + "\n" + row
        guard = re.sub(r"“(?:免费|自由能)”|(?m:^[ \t]*\\item(?=\s))", "", guard)
        if _NOTE_GUARD.search(guard) or _QUESTION.search(guard):
            continue
        if ("熵的" in row and re.match(r"\s*\\item\s", row) and "自由能" in heading
                and re.search(r"\\begin\{(?:enumerate|itemize)\}", before)
                and not re.search(r"\\end\{", before)
                and _preceding_gibbs(text[max(0, start-1400):start])):
            for m in _DIMENSION.finditer(row):
                prefix = re.split(r"[。：；]", row[:m.start()])[-1]
                if not re.search("假如|假定|如果|若|假说|不|可能|猜测|并非", prefix):
                    edits.append((start+m.start("heat"), start+m.end("heat"), r"热力学温度 \(T\)"))
        if "亥姆霍兹" in heading + before:
            formula = r"\\\[\s*F\s*=\s*[EU]\s*-\s*T\s*S\s*[,，.。]?\s*\\\]"
            if re.search(formula, before) and not re.search("逆过程|输出|对外|非等温|不等温|比较|相比|开放|不可逆", row):
                for m in _BUILD_WORK.finditer(row):
                    clause = re.split(r"[。；：{]", row[:m.start()])[-1]
                    if (re.fullmatch(r"(?:将|把|制备|建立|形成)[^，,。]{0,42}(?:系统|体系)[^，,。]{0,32}[，,]", clause)
                            and re.search(r"[等恒定]温", clause) and not re.search(r"假|若|如果|不|消灭|移出|取出", clause)):
                        edits.append((start+m.start(), start+m.end(),
                                      r"按封闭系统只与单一恒温热浴换热的模型，给定与热浴等温的始末态时，外界输入的总功满足"
                                      r" \(W_{\mathrm{in}}\geq\Delta F\)，可逆时取最小值"))
            if (re.match(formula, after.lstrip()) and re.search(r"什么也没有|空系统|初态熵为零", row)
                    and not re.search("不可逆|可逆|初态熵不为零", row)):
                heat = re.search(r"这个热量为(?=\s*\\\(\s*T\s*\\Delta\s*S\s*=\s*T\s*S\s*\\\))", row)
                if heat and not re.search(r"若|假如|不是|不一定", row[:heat.start()]):
                    edits.append((start+heat.start(), start+heat.end(),
                                  "按等温可逆过程计算并取初态熵为零，系统的吸热量为"))
        zero = _ZERO_ENTROPY.search(row)
        if zero and not re.search("一级相变|潜热|取极限|下限|残余熵", before[-250:] + row + after):
            compact = re.sub(r"\s+", "", after)
            if (compact.startswith(r"\[S_{\text{绝对}}=\int_{T=0}^{")
                    and r"\frac{\deltaQ}{T}" in compact.partition(r"\]")[0]
                    and "完美晶体" in after and "非简并" in after and re.search("(?<!不)可逆", after)):
                edits.append((start+zero.start(), start+zero.end(),
                              r"对基态非简并的完美晶体取零温熵为零。沿可逆路径由 \(dS=\delta Q_{\mathrm{rev}}/T\) 积分，"
                              r"下限按 \(T\to0^+\) 取极限。若经过一级相变，积分中须包括相变熵"
                              r" \(Q_{\mathrm{rev,tr}}/T_{\mathrm{tr}}\)（系统吸热为正）。由此得绝对熵"))
        low = _LOW_T.search(row)
        if low and "热容" in heading + row and not re.search("态密度|频谱|归一化|经缩放|画反|误差", row):
            # 比较 T→0+ 的渐近阶，不把结论外推到给定的有限温区。
            compact = re.sub(r"\s+|\\(?:left|right)", "", before)
            if (re.search(r"C_[vV](?:\(T\))?=3(?:N?k_B|R)", compact)
                    and r"\frac{\theta_E^2}{T^2}\frac{e^{\theta_E/T}}{(e^{\theta_E/T}-1)^2}" in compact
                    and r"(\frac{T}{\theta_D})^3\int_0^{\theta_D/T}\frac{x^4e^x}{(e^x-1)^2}" in compact
                    and re.search(r"(?:^|[。；]|\{)$", row[:low.start()])
                    and not re.search(r"\d+\s*(?:\\\s*)?(?:K|\\mathrm\{K\})|温区|若|如果|可能", row[low.end():].partition("。")[0])):
                edits.append((start+low.start(), start+low.end(),
                              r"充分低温时，德拜热容按 \(T^3\) 趋零，高于指数衰减的爱因斯坦热容"))
    for start, end, value in sorted(edits, reverse=True):
        text = text[:start] + value + text[end:]
    return text


_MECH_FORMULA = re.compile(r"\\\[([^\[\]%]{1,420})\\\]")
_MECH_SKIP = re.compile(
    r"反例|辨析|错误|错解|口误|误写|有误|不成立|不正确|不对|误区|质疑|不妥|原文|原话|板书|"
    r"课件|老师|教授|教师|引述|引用|讲者|同学|课堂|判断|练习|作业|题干|试问|是否|思考|"
    r"符号约定|另取|反向|近似|估算|[？?%“”「」]|\\(?:verb|item|texttt)\b")
_SUBSCRIPT = r"[A-Za-z](?:_[a-zA-Z0-9]{1,3})?"


def _mech_math(raw):
    # 仅用于核对。真正替换时仍用原稿中的符号、字体命令和间距。
    raw = re.sub(r"\\mathrm\s+([a-zA-Z])(?=[}\s,.，。+\-=]|$)", r"\1", raw)
    value = re.sub(r"\\(?:left|right)(?![a-zA-Z])|\\[,!; ]|\s+", "", raw)
    value = re.sub(r"\\(?:mathrm|text)\{([a-zA-Z0-9]{1,3}|重|弹)\}", r"\1", value)
    value = re.sub(r"([_^])\{([a-zA-Z0-9]{1,3}|重|弹)\}", r"\1\2", value)
    value = re.sub(r"\\[dt]?frac(?:12|\{1\}\{2\})", "½", value)
    return value.replace(r"\Delta", "Δ").rstrip(".,，。")


def _mech_protected(text, pos, end, *, allow=None, local=False):
    headings = list(_HEADING.finditer(text, 0, pos))
    start = headings[-1].start() if headings else max(0, pos - 350)
    if local:
        # 自成一段的定义只回看相邻引语或题设。更早的插图可能含无关引号。
        if headings and _MECH_SKIP.search(headings[-1][0]):
            return True
        previous = text[start:pos].rstrip().rpartition("\n")[2]
        if _MECH_SKIP.search(previous) and not re.fullmatch(r"%%FIG\d+%%", previous.strip()):
            return True
        start = pos
    after = text[end:end+120].lstrip().partition("。")[0].partition("\n")[0]
    if re.fullmatch(r"% packets: [0-9-]+\r?", after):
        after = ""
    region = text[start:end]
    if allow:
        region = allow.sub("", region)
    if (_MECH_SKIP.search(region) or _MECH_SKIP.search(after) or _PROTECTED.search(text[start:end])
            or _HEADING.search(text, pos, end)):
        return True
    depth = 0
    for match in _PROTECTED.finditer(text, 0, start):
        depth += 1 if match[1] == "begin" else -1
    return depth != 0


def _work_chain(text, previous, eq, definition=None):
    """由 L+C=K 和 C=-P 复原移项 L=K-C=K+P，支持中间项抄反或重复。"""
    sides = eq[1].split("=")
    if len(sides) not in (3, 4):
        return
    left, moved, plus, *total = map(_mech_math, sides)
    if not re.fullmatch(_SUBSCRIPT + r"\+" + _SUBSCRIPT, left):
        return
    pair = re.fullmatch(rf"(Δ{_SUBSCRIPT})\+(Δ{_SUBSCRIPT})", plus)
    if not pair or pair[1] == pair[2] or moved not in (plus, pair[1]+"-"+pair[2]):
        return
    if total and not re.fullmatch("Δ" + _SUBSCRIPT, total[0]):
        return
    gap = text[previous.end():eq.start()]
    if (len(gap) > 320 or "移项" not in gap or _mech_protected(text, previous.start(), eq.end())
            or not re.search("功能原理|机械能|势能|保守内力功", text[max(0, previous.start()-240):eq.start()])):
        return
    work, sep, change = previous[1].partition("=")
    terms = work.split("+")
    if not sep or _mech_math(change) != pair[1] or len(terms) != 3:
        return
    rest = [_mech_math(t) for t in terms]
    for term in left.split("+"):
        if term not in rest:
            return
        rest.remove(term)
    cost = rest[0]
    if not re.fullmatch(_SUBSCRIPT, cost) or cost in left.split("+"):
        return
    target = cost + "=-" + pair[2]
    inline = [d for d in re.findall(r"\\\(([^()]{1,96})\\\)", gap) if "=" in d]
    definitions = [_mech_math(d) for d in inline]
    if gap.count("=") != len(inline):
        return
    if (not definitions and definition is not None and previous.start() - definition.end() < 200
            and not _mech_protected(text, definition.start(), eq.end())
            and "=" not in text[definition.end():previous.start()]):
        definitions = [_mech_math(definition[1])]
    if definitions != [target]:
        return
    raw = next(t.strip() for t in terms if _mech_math(t) == cost)
    offset = eq.start(1) + len(sides[0]) + 1
    sign = "+" if moved == plus else "-"
    prefix, _, right = sides[1].partition(sign)
    suffix = right.strip()
    if "\n" in raw or "\n" in suffix or not suffix.startswith(r"\Delta"):
        return
    begin = offset + len(prefix)
    yield begin, begin + 1 + len(right.rstrip()), "-" + right[:len(right)-len(right.lstrip())] + raw


_DIFFERENCE_QUOTES = re.compile(r"“(?:初态减末态|末态减初态)”")


def _potential_order(text, previous, eq):
    """从两式独立验证 A_ab=−(U_b−U_a)=U_a−U_b，只校正明确同序的文字。"""
    left = _mech_math(previous[1])
    intro = re.match(r"([AW])_([a-zA-Z0-9])([a-zA-Z0-9])=", left)
    if not intro or intro[2] == intro[3] or eq.start()-previous.end() > 640:
        return
    name, first, last = intro.groups()
    work = name + "_" + first + last
    for potential in ("E_p", "U", "V"):
        base = potential if "_" in potential else potential + "_"
        a, b = base + first, base + last
        if (left == work+"=-("+b+"-"+a+")=-Δ"+potential
                and _mech_math(eq[1]) == a+"-"+b+"="+work):
            break
    else:
        return
    gap = text[previous.end():eq.start()]
    if (_mech_protected(text, previous.start(), eq.end(), allow=_DIFFERENCE_QUOTES)
            or re.search("并非|不是|不能|不等于|假设|假如|同时|改用|误解|相反数|[=]", gap)):
        return
    claim = re.compile(
        r"\\\(\s*"+first+r"\s*\\\)\s*[、和与]\s*\\\(\s*"+last+r"\s*\\\)\s*两点的势能之差"
        r"等于(?:质点|物体)由\s*\\\(\s*"+first+r"\s*\\\)\s*点(?:移动|运动)?到\s*\\\(\s*"
        +last+r"\s*\\\)\s*点(?:的)?过程中保守力(?:所)?做(?:的)?功(的负值)(?=[：:。])")
    matches = list(claim.finditer(gap))
    order = re.search(r"(?:这里|此处|上式中)(势能之差取)“初态减末态”", gap)
    if len(matches) != 1 or not order or order.end() >= matches[0].start():
        return
    start = previous.end()
    cut = matches[0].start(1)
    yield start+cut, start+matches[0].end(1), ""
    yield start+order.start(1), start+order.end(1), "计算保守力的功时，势能之差取"


def _spring_shift(text, gravity, elastic, combined):
    """同一平衡位置取势能零点。用独立平衡式检查两种势能的一次项是否相消。"""
    match = re.fullmatch(r"(?:E_p\^重|E_pg|U_g)=([mM](?:_[a-zA-Z0-9])?g)(Δ?[a-z])", _mech_math(gravity[1]))
    if not match:
        return
    weight, move = match.groups()
    spring = re.fullmatch(r"(?:E_p\^弹|E_pe|U_e)=(½([kK])\(([a-z]_0)\+"
                          + move + r"\)\^2-½\2\3\^2)", _mech_math(elastic[1]))
    if not spring or not re.fullmatch(r"(?:E_p|U)=" + re.escape(weight + move + "+" + spring[1]),
                                      _mech_math(combined[1])):
        return
    _, stiffness, initial = spring.groups()
    if move[-1] in (stiffness, weight[0], "g") or initial[0] in (stiffness, weight[0], "g"):
        return
    lead = len(text[:gravity.start()].rstrip())
    start = text.rfind("\n", 0, lead) + 1
    intro = text[start:lead]
    mid = text[gravity.end():elastic.start()]
    tail = text[elastic.end():combined.start()]
    if (combined.end() - start > 1100 or _mech_protected(text, start, combined.end())
            or not all(word in intro for word in ("平衡", "压缩量", "零点", "位移", "重力势能为"))
            or "弹性势能" not in mid or "压缩量" not in mid or "总势能" not in tail
            or re.search("向下|朝下|下移|下降|压缩为负|伸长为正|向上.{0,4}为负|取负|上负", intro + mid + tail)):
        return

    def inline(s):
        return [_mech_math(t) for t in re.findall(r"\\\(([^()]{1,64})\\\)", s)]

    if inline(intro) != [initial, move] or inline(mid) != [initial + "+" + move]:
        return
    # 允许相邻节继续推导，但只认同一弹簧、质量与平衡压缩量，且总势能确已消去一次项。
    following = text[combined.end():combined.end()+2100]
    balance = (stiffness + initial + "=" + weight, weight + "=" + stiffness + initial)
    target = _mech_math(combined[1]).partition("=")[0] + "=½" + stiffness + move[-1] + "^2"
    witness = []
    for proof in _MECH_FORMULA.finditer(following):
        witness.append(_mech_math(proof[1]))
        if witness[-1] == target:
            following = following[:proof.end()]
            break
    else:
        return
    headings = _HEADING.findall(following)
    if (len(witness) < 2 or witness[-2] not in balance or len(headings) > 2
            or any(not re.search("势能|平衡", h) or re.search("例|题", h) for h in headings)
            or re.search(r"\\(?:begin|end)\{", following)
            or _MECH_SKIP.search(re.sub(r"(?m)^% packets: [0-9-]+\r?$", "", following))):
        return
    # 同时更正压缩量的文字、弹性势能和总势能。缺少任意一处都不改。
    signs = []
    for start_pos, part in ((gravity.end(), mid), (elastic.start(1), elastic[1]),
                            (combined.start(1), combined[1])):
        hits = [m for m in re.finditer(r"[a-z]_(?:0|\{0\})\s*(\+)\s*(?:\\Delta\s*)?[a-z]", part)
                if _mech_math(m[0]) == initial + "+" + move]
        if len(hits) != 1:
            return
        signs.append(start_pos + hits[0].start(1))
    for pos in signs:
        yield pos, pos+1, "-"
    if "向上" not in intro and not re.search("向上.{0,4}为正", mid):
        pos = start + intro.rindex("重力势能为")
        yield pos, pos, "以竖直向上为正，"


_RADIAL_CONTEXT = re.compile(r"(?m)^[ \t]*%%FIG[0-9]+%%[ \t]*\r?$|考察(?:万有)?引力是否")
_VECTOR_TOKEN = r"\\(?:vec|mathbf|boldsymbol)\s*(?:\{[a-zA-Z]\}|[a-zA-Z])"


def _radial_math(raw):
    value = re.sub(r"\\mathrm\s*(?:\{d\}|d)", "d", raw)
    value = re.sub(_VECTOR_TOKEN, lambda m: "@"+m[0].rstrip("}")[-1], value)
    return _mech_math(value).replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")


def _radial_angle(text, force, dot, trig, projected, result):
    """由负径向力、正号的功点积和负号的径向投影共同确定夹角属于力和位移。"""
    law = re.fullmatch(r"@([a-zA-Z])=-([A-Za-z]?\\frac\{[a-zA-Z'0-9_]{1,12}\})\{([rR])\^3\}@\3",
                       _radial_math(force[1]))
    if not law or law[1] == law[3] or result.end()-force.start() > 1900:
        return
    f, scale, r = law.groups()
    size = scale+"{"+r+"^2}"
    move = "d@"+r
    norm = "|"+move+"|"
    work = re.fullmatch(r"(d[AW])=@"+f+r"\\cdot"+move+"="+re.escape(size)
                        +r"\\cos(\\(?:alpha|theta|varphi|phi))"+re.escape(norm), _radial_math(dot[1]))
    if not work or _radial_math(result[1]) != work[1]+"=-"+size+"d"+r:
        return
    angle = work[2]
    supplement = r"\cos(\pi-"+angle+")"
    if (_radial_math(trig[1]) != supplement+r"=-\cos"+angle
            or _radial_math(projected[1]) != "d"+r+"="+norm+supplement+"=-"+norm+r"\cos"+angle
            or _mech_protected(text, force.start(), result.end(), allow=_RADIAL_CONTEXT)):
        return
    intro = text[force.end():dot.start()]
    middle = text[dot.end():trig.start()]
    if "引力" not in middle or re.search("另设|另记|改记|改用|并非|不是|误解|假如|如果|倘若|假设", intro+middle):
        return
    # 文字同时把两个互补角对调，才联动修改两句。原式、角标及时间戳保持不动。
    vector = r"\\\(\s*("+_VECTOR_TOKEN+r")\s*\\\)"
    displacement = r"\\\(\s*((?:\\mathrm\s*(?:\{d\}|d)|d)\s*"+_VECTOR_TOKEN+r")\s*\\\)"
    measured = r"\s*的夹角(?:记|设)?为\s*\\\(\s*"+re.escape(angle)+r"\s*\\\)"
    start = re.search(r"元位移\s*"+displacement+r"\s*[，,]?(?:它|其)?与(位矢)\s*"+vector+measured, intro)
    second = re.search(displacement+r"\s*与\s*"+vector+measured+r"\s*[，,](?:故|因此|则)\s*"
                       +vector+r"\s*与\s*"+displacement+r"\s*的夹角为\s*\\\(\s*\\pi\s*-\s*"
                       +re.escape(angle)+r"\s*\\\)", middle)
    if (not start or not second or _radial_math(start[1]) != move or _radial_math(start[3]) != "@"+r
            or list(map(_radial_math, second.groups())) != [move, "@"+r, "@"+f, move]):
        return
    yield force.end()+start.start(2), force.end()+start.end(2), "引力"
    yield force.end()+start.start(3), force.end()+start.end(3), second[3]
    yield dot.end()+second.start(2), dot.end()+second.end(2), second[3]
    yield dot.end()+second.start(3), dot.end()+second.end(3), second[2]


_ENERGY_CHANGE = re.compile(
    r"(?:^|(?<=[。；;：:{}]))(?:只要|当)?(?:(?:物体|体系|系统)(?:的)?)?状态(?:发生)?(?:变化|改变|不同)(?:时)?[，,]"
    r"(?:它的|其|该系统的|系统的)?(?P<energy>总能量|机械能|动能|势能|能量|内能)"
    r"(?P<change>(?:也)?(?:就|便)?(?:必然|必定|一定|总是)?(?:会|将)?(?:随之|相应)?(?:发生)?(?:改变|变化|不同))(?=。)")
_ENERGY_LIMIT = re.compile(
    r"单调|一一对应|单射|可逆映射|仅有|唯一变量|限制|特例|本例|此例|本题|本过程|该过程|上述过程|"
    r"已知|假设|设定|限定|若|如果|仅当|恒定|固定|不变|升温|降温|升高|降低|给定|特定|"
    r"其实|并非|不一定|未必|不意味着|不代表|如下|反驳|纠正|更正|不严谨|不准确|不总是")
_CLOSED_STATE = re.compile(
    r"闭合(?:路径|曲线|回路)的(?:始末点|起点[与和]终点)(?:相同|重合|一致)[，,](?:而|且)?"
    r"保守力(?:做)?的功只(?:与始末位置有关|取决于始末位置)[，,]"
    r"(?P<extra>(?:始末状态|初末状态)(?:没有变化|相同|不变|一致)[，,])(?=功(?:自然|必然|就|因而)?为零)")
_PATH_CLAIM = re.compile(
    r"(?:始末点|起点[与和]终点|起终点)(?:都|均)?(?:相同|一致)(?:[，,]?而|[，,]但)"
    r"(?:路径|路线|轨迹)不同时[，,](?:所经过的)?(?:路程|弧长|路径长度|轨迹长度)\s*"
    r"\\\(\s*(?P<length>[sSlL](?:_(?:\{[a-zA-Z0-9]{1,2}\}|[a-zA-Z0-9]))?)\s*\\\)\s*"
    r"(?P<first>(?:就|也)?(?:必然|必定|一定)?不同)[，,](?:滑动)?摩擦力(?:所)?做的功"
    r"(?P<second>(?:就|也)?(?:必然|必定|一定)?不同)(?=。)")
_PATH_CONTEXT = re.compile(r"(?m)^[ \t]*%%FIG[0-9]+%%[ \t]*\r?$|摩擦力(?:\s*\$[^$\r\n]{1,55}\$)?反向")
_SPECIFIC_PATH = re.compile(
    r"图中|这两|两条|所示|一条|另[一外]|具体|本题|两种路线|长短|更长|更短|最短|绕行|若|假设|已知|"
    r"大小变化|变力|不恒定|不相等|不等长|[0-9]米|仅限|限定|周期运动|速度不变|假定|不严谨|不准确")


def _state_function_edits(text):
    """单值性只保证同态同值。只在无附加条件的状态函数定义中限制其逆命题。"""
    if "状态" not in text or not any(term in text for term in ("单值函数", "状态函数", "始末态", "始末状态")):
        return
    for row in re.finditer(r"(?m)^[^\r\n]{1,1200}(?=\r?$)", text):
        if "状态" not in row[0] or _ENERGY_LIMIT.search(row[0]):
            continue
        claims = list(_ENERGY_CHANGE.finditer(row[0]))
        if len(claims) != 1:
            continue
        claim = claims[0]
        quantity = claim["energy"]
        statement = row[0][:claim.start()]+row[0][claim.end():]
        if not re.search(quantity+r"(?:是|为|作为)(?:(?:物体|系统|体系|或|的|状态){1,8})?(?:单值函数|状态函数)"
                         r"|"+quantity+r"(?:的)?变化只(?:与始末状?态有关|取决于始末状?态)[，,]与(?:中间)?过程无关", statement):
            continue
        headings = list(_HEADING.finditer(text, 0, row.start()))
        intro = text[:row.start()].rstrip().rpartition("\n")[2]
        if (_ENERGY_LIMIT.search(intro) or (headings and _ENERGY_LIMIT.search(headings[-1][0]))
                or _mech_protected(text, row.start(), row.end(), local=True)):
            continue
        if claim[0].startswith("只要"):
            yield row.start()+claim.start(), row.start()+claim.start()+2, "即使"
        start, end = claim.span("change")
        yield row.start()+start, row.start()+end, "未必不同" if claim["change"].endswith("不同") else "未必改变"


def _path_edits(text, eq):
    """路径闭合只保证位置复现。不同曲线也可等长，恒定滑动摩擦力做功只取决于路程。"""
    start = eq.end()
    bound = _HEADING.search(text, start, start+620)
    tail = text[start:bound.start() if bound else start+620]
    tail = tail.partition(r"\[")[0]
    if not ("闭合" in tail or "不同" in tail):
        return
    headings = list(_HEADING.finditer(text, 0, eq.start()))
    begin = max(eq.start()-720, headings[-1].start() if headings else 0)
    def protected(match):
        end = text.find("\n", start+match.end())
        return _mech_protected(text, eq.start(), len(text) if end < 0 else end, allow=_PATH_CONTEXT)

    formula = _radial_math(eq[1])
    if formula.startswith(r"\oint"):
        if not re.fullmatch(r"\\oint(?:_[a-zA-Z])?@F(?:_\{\\(?:text|mathrm)\{保\}\})?\\cdotd@[rx]=0", formula):
            return
        match = _CLOSED_STATE.search(tail)
        if (match and not _SPECIFIC_PATH.search(tail[:match.end()])
                and not re.search("相空间|状态空间|周期运动|速度不变|热力学循环", text[begin:start+match.end()])
                and not protected(match)):
            yield start+match.start("extra"), start+match.end("extra"), ""
        return
    claim = _PATH_CLAIM.search(tail)
    if not claim or _SPECIFIC_PATH.search(text[begin:eq.start()]):
        return
    length = _mech_math(claim["length"])
    sides = formula.split("=")
    if (not re.fullmatch(r"[AW](?:_[fF])?", sides[0])
            or not re.fullmatch(r"-(?:\\mu[mM]g|F_[fF])"+length, sides[-1])
            or any(not side.startswith(r"\int") for side in sides[1:-1])):
        return
    if protected(claim) or _SPECIFIC_PATH.search(tail[:claim.end()]):
        return
    for group, replacement in (("first", "可能不同"), ("second", "也可能不同")):
        a, b = claim.span(group)
        yield start+a, start+b, replacement


_GEOMETRY_SKIP = re.compile(
    r"并非|并不|不是|不应|不成立|不准确|不严谨|误解|误认为|有误|其实|反驳|假设|假如|若说|如果说|"
    r"有人|原题|例题|习题|选择题|辨析|改取|换用|重新选|改为|另一个|误以为|不关于|不能由|[「」『』‘’\"]")
_AXIS_CLAIM = re.compile(
    r"(?:由|根据|利用)(?:于)?[^，。；：{}$\\\r\n]{0,18}关于\s*(?:\\\(|\$)?\s*(?P<axis>[xy])\s*(?:\\\)|\$)?\s*"
    r"轴(?:的对称性|对称)[，,](?:可知|故|因此|所以|有)?\s*(?:\\\(|\$)\s*(?P<zero>[xy])"
    r"\s*_\s*(?P<index>\{[cCG]\}|[cCG])\s*=\s*0\s*(?:\\\)|\$)(?=[。，,；;}\r\n]|$)")


def _geometry_discussion(text, start, end):
    """题目、引语的提示可能独占一行，质疑也可能紧接在时间戳或句号后。"""
    lead = text[:start].rstrip().rpartition("\n")[2]
    if text[text.rfind("\n", 0, start)+1:start].strip():
        lead = lead.rpartition("。")[2]
    if _MECH_SKIP.search(lead) or _GEOMETRY_SKIP.search(lead):
        return True
    tail = text[end:end+140].lstrip("。} \t\r\n")
    sentence = tail.partition("。")[0].partition("\n")[0]
    return _GEOMETRY_SKIP.search(sentence) or re.search(r"错|不对|是否|正确吗|[？?」”]", sentence)


def _centroid_edits(text):
    """已知平面图形的几何轴和该轴上的非零质心坐标，才可辨别哪一处轴名写反。"""
    if "对称" not in text or "质心" not in text:
        return
    for claim in _AXIS_CLAIM.finditer(text):
        if claim["axis"] != claim["zero"]:
            continue
        headings = list(_HEADING.finditer(text, 0, claim.start()))
        start = max(claim.start()-1800, headings[-1].start() if headings else 0)
        context = text[start:claim.start()]
        if ("质心" not in context or not re.search("均匀|均质|匀质", context)
                or re.search(r"[非不](?:均匀|均质|匀质|对称)|变密度|分段|[多两]个(?:物体|图形|半圆|系统)|组合|挖去|切去|三维", context)):
            continue
        # 题设可以说明材料是否均匀，但选轴和计算须同属题外的解答。
        boundary = list(_PROTECTED.finditer(context))
        begin = start + (boundary[-1].end() if boundary else 0)
        if headings:
            begin = max(begin, headings[-1].end())
        scope = text[begin:claim.start()]
        if (_mech_protected(text, begin, claim.end(), local=True, allow=_PATH_CONTEXT)
                or _GEOMETRY_SKIP.search(context+claim[0])
                or _geometry_discussion(text, start, claim.end())):
            continue
        # 直接声明对称轴，或由圆心及半圆占据的半平面确定。单凭某个分量为零不能反推对称性。
        plain = re.sub(r"\\[()]|\$|\s+", "", scope)
        axes = {a or b for a, b in re.findall(r"对称轴(?:选|取)?为([xy])轴|以([xy])轴为对称轴", plain)}
        sides = set()
        if re.search("圆心(?:位于|在|为)原点|以圆心为原点", plain):
            for base, side in re.findall(r"半圆(?:弧|盘|形)?(?:位于|在)([xy])轴([左右上下])(?:侧|方)", plain):
                if (base == "y") != (side in "左右"):
                    axes.clear()
                    break
                sides.add(side)
                axes.add("x" if base == "y" else "y")
        if len(axes) != 1 or len(sides) > 1:
            continue
        axis = axes.pop()
        other = "y" if axis == "x" else "x"
        index = claim["index"].strip("{}")
        # 最近的独立结果必须是确定非零的几何长度倍数，拒绝只有积分定义或未定系数。
        values = list(_MECH_FORMULA.finditer(scope))
        if not values or len(scope)-values[-1].end() > 90:
            continue
        final = _mech_math(values[-1][1])
        number = r"[1-9][0-9]?"
        denominator = rf"(?:{number}|(?:{number})?\\pi)"
        length = r"[RraLhHb]"
        value = re.fullmatch(axis + "_" + index + r"=(-?)(?:"
                             rf"\\[dt]?frac\{{{number}\}}\{{{denominator}\}}{length}"
                             rf"|\\[dt]?frac\{{(?:{number})?{length}\}}\{{{denominator}\}}"
                             rf"|(?:{number}|½)?{length}(?:/{denominator})?)", final)
        if not value or (sides and bool(value[1]) != bool(sides & {"左", "下"})):
            continue
        group = "zero" if claim["axis"] == axis else "axis"
        yield claim.start(group), claim.end(group), other if group == "zero" else axis


_SPIN_CLAIM = re.compile(
    r"(?P<body>地球|球体|行星|星球)表面(?:上)?(?:的)?(?:各点|各个点|所有点)?"
    r"(?P<motion>随(?:着)?(?P=body)自转(?:而)?[做作](?:匀速)?圆周运动)[，,]"
    r"(?:因而|因此|故|所以)?(?:都|均)?(?:有|具有)指向(?P<center>地心|球心)的(?:向心)?加速度(?=。)")


def _spin_edits(text):
    """只核对明确随球体自转做圆周运动的一般论述。引力、公转和赤道特例不适用。"""
    if "自转" not in text or "圆周运动" not in text:
        return
    for claim in _SPIN_CLAIM.finditer(text):
        if claim["center"] == "地心" and claim["body"] != "地球":
            continue
        start = text.rfind("\n", 0, claim.start()) + 1
        before = text[start:claim.start()].rstrip()
        previous = text[:start].rstrip().rpartition("\n")[2]
        # 前一句的课堂归因只保护引述。后续独立的量级估算可以保留原样。
        sentence = re.split("[。；]", before)[-1]
        if (_mech_protected(text, claim.start(), claim.end(), local=True)
                or _MECH_SKIP.search(sentence) or _GEOMETRY_SKIP.search(sentence)
                or re.search("赤道|两极|极点|纬度|反例|老师说|引用|请判断|错误|课件|思考|[“「%]", previous+before)
                or _geometry_discussion(text, claim.start(), claim.end())):
            continue
        yield claim.start(), claim.end(), (
            claim["body"]+"表面除两极外的各点"+claim["motion"]
            +"，向心加速度垂直指向自转轴，两极处由自转产生的加速度为零")


_AXIAL_ANGLE = re.compile(
    r"万有引力\s*(?:\\\([^，。；\n]{1,40}\\\)\s*)?指向地心[，,](?:惯性)?离心力垂直于(?:地球)?自转轴向外。"
    r"(?:\}\s*\\tsmarkcopy\{[\d:]+\}\{)?\s*(?P<both>二者|两者)的?夹角为\s*"
    r"\\\(\s*\\pi\s*-\s*(?P<lat>\\(?:varphi|phi|lambda|theta))\s*\\\)")


def _latitude_edits(text):
    """纬度同时包含正负两半球时，两力夹角取非定向角，零矢量处无夹角。"""
    if not all(word in text for word in ("自转轴", "夹角", "纬度", "两极")):
        return
    for claim in _AXIAL_ANGLE.finditer(text):
        lat = claim["lat"]
        begin = max(0, claim.start()-720)
        intro = text[begin:claim.start()]
        match = re.search(r"纬度(?:记)?为\s*\\\(\s*"+re.escape(lat)+r"\s*\\\)", intro)
        if not match or "到自转轴的距离" not in intro[match.end():]:
            continue
        equations = [_mech_math(m[1]) for m in _MECH_FORMULA.finditer(intro, match.end())]
        if not equations or not re.fullmatch(r"[a-z]=[A-Z]\\cos"+re.escape(lat), equations[0]):
            continue
        after = text[claim.end():claim.end()+550]
        poles = re.search(r"两极(?:处)?\s*\\\(\s*"+re.escape(lat)
                          +r"\s*=\s*\\pm\s*(?:\\[dt]?frac\{\\pi\}\{2\}|\\pi\s*/\s*2)\s*\\\)", after)
        if not poles:
            continue
        start = begin+match.start()
        end = claim.end()+poles.end()
        trend_start = end
        trend = re.search(r"(?:重量|重力(?:的大小)?)随(纬度)增大而增大", text[trend_start:trend_start+125])
        if trend:
            end += trend.end()
        headings = list(_HEADING.finditer(text, 0, start))
        if (_mech_protected(text, start, end) or _GEOMETRY_SKIP.search(text[start:end])
                or _geometry_discussion(text, headings[-1].start() if headings else start, end)
                or re.search(r"北半球|南半球|有向角|定向角|仅考虑|只考虑|绝对值|北纬|南纬|除两极", text[begin:end])):
            continue
        yield claim.start("both"), claim.start("both"), "除两极外，"
        yield claim.start("lat"), claim.end("lat"), r"\lvert"+lat+r"\rvert"
        if trend:
            yield trend_start+trend.start(1), trend_start+trend.end(1), "纬度的绝对值"


_OPEN_RANGE = re.compile(
    r"(?P<name>[a-zA-Z](?:_[a-zA-Z0-9])?)(?P<sign>[<>])"
    r"(?P<value>-?(?:\d{1,10}(?:\.\d{1,10})?|½|\\[dt]?frac\{[0-9]{1,10}\}\{[1-9][0-9]{0,9}\}))")
_EXTREMUM = re.compile(
    r"(?P<left>(?P<symbol>[a-zA-Z])\s*_\s*\{\s*(?:(?P<sub>[a-zA-Z0-9])\s*,\s*)?\\(?P<op>min|max)\s*\})\s*=")
_DISCRETE = re.compile(r"整数|整倍数|离散|取整|步长|精度|分辨率|舍入|进位|有效数字|保留|近似|估计|取值表|限制在|另有|还需满足|至少取")
_DEMAND = re.compile(r"按“[^“”！？。]{1,24}”的要求")


def _boundary_prompt(text, headings):
    if not headings:
        return False
    lead = text[:headings[-1].start()].rstrip().rpartition("\n")[2]
    return lead.rstrip("}").endswith(("：", ":")) and (_MECH_SKIP.search(lead) or _GEOMETRY_SKIP.search(lead))


def _affine_boundary(expression, name):
    """复算形如 A±B(x±C) 与零的严格比较，返回开半轴方向和精确端点。"""
    match = re.fullmatch(r"(?:Δ=)?(-?\d{1,10})([+-][1-9]\d{0,9})\("
                         +re.escape(name)+r"([+-]\d{1,10})\)([<>])0", expression)
    if not match:
        return None
    constant, slope, shift = map(int, match.group(1, 2, 3))
    lower = (match[4] == ">") == (slope > 0)
    return ">" if lower else "<", -Fraction(constant, slope)-shift


def _strict_boundary(text, proof, solved, conclusion):
    """严格可行域、独立端点复算和同名极值三者对应时，改为下确界或上确界。"""
    lhs = _EXTREMUM.match(conclusion[1].lstrip())
    interval = _OPEN_RANGE.fullmatch(_mech_math(solved[1]))
    if not lhs or not interval or conclusion.end()-proof.start() > 820:
        return
    name = lhs["symbol"]+("_"+lhs["sub"] if lhs["sub"] else "")
    lower = interval["sign"] == ">"
    if name != interval["name"] or lhs["op"] != ("min" if lower else "max"):
        return
    value = interval["value"]
    rhs = re.sub(r"\\(?:mathrm|text)\{[a-zA-Z0-9./^ -]{1,25}\}\s*[.。]?\s*$", "",
                 conclusion[1].split("=", 1)[1])
    if _mech_math(rhs) != value:
        return
    fraction = re.sub(r"\\[dt]?frac\{(\d+)\}\{(\d+)\}", r"\1/\2", value).replace("½", "1/2")
    if _affine_boundary(_mech_math(proof[1]), name) != (interval["sign"], Fraction(fraction)):
        return
    gap = text[solved.end():conclusion.start()]
    adjective, bound, op = ("最小", "下确界", r"\inf") if lower else ("最大", "上确界", r"\sup")
    caption = re.search(adjective+r"(?P<quantity>加速度|速度|速率|角速度|距离|长度|高度|时间|质量|温度|压强|压力|功率|电压|电流)为(?=[：:}\s]*$)", gap)
    if not caption or not re.search("应取严格不等式|必须严格|等号不能取|不能取等号|不含端点", gap):
        return
    headings = list(_HEADING.finditer(text, 0, proof.start()))
    start = max(headings[-1].start() if headings else 0, proof.start()-1600)
    follow = text[conclusion.end():conclusion.end()+120].lstrip()
    if (_boundary_prompt(text, headings) or _DISCRETE.search(text[start:conclusion.end()]) or _GEOMETRY_SKIP.search(gap)
            or (not _HEADING.match(follow) and _geometry_discussion(text, proof.start(), conclusion.end()))
            or _mech_protected(text, proof.start(), conclusion.end(), local=True, allow=_DEMAND)
            or not re.search("解得|等价于|解为|化为", text[proof.end():solved.start()])):
        return
    yield solved.end()+caption.start(), solved.end()+caption.end(), (
        caption["quantity"]+"没有"+adjective+"值，其"+bound+"为")
    start = conclusion.start(1)+len(conclusion[1])-len(conclusion[1].lstrip())
    yield start, start+lhs.end("left"), op+" "+name


_PAIRED_ROOT = re.compile(
    r"\\sqrt\{\\frac\{([A-Za-z])\(([^(){}+-]+)-([^(){}+-]+)\)\}"
    r"\{([^(){}]+)\(([^(){}+-]+)\+([^(){}+-]+)\)\}\}")
_SYMBOL = r"(?:[a-zA-Z]|\\(?:mu|nu|omega|Omega|alpha|beta|phi|theta|varphi))"


def _projected_limit(equations, scope, p, q, coefficient, load, factor, unknown):
    """uP-vQ = K z², uQ+vP = L。以正的公因子约去 K,L 中的质量。"""
    product = re.escape(unknown+"^2"+factor)+"|"+re.escape(factor+unknown+"^2")
    for first, second in zip(equations, equations[1:]):
        match = re.fullmatch(r"([A-Za-z])"+re.escape(p)+r"-([A-Za-z])"+re.escape(q)
                             +r"=([mM]?)(?:"+product+r")", first)
        if not match:
            continue
        normal, tangent, mass = match.groups()
        if second != normal+q+"+"+tangent+p+"="+mass+load:
            continue
        names = (normal, tangent, mass, load, factor[0], coefficient, unknown)
        if len(set(names)) != len(names) or set(names) & {p, q, p[4:] or p}:
            continue
        limit = coefficient+normal
        criterion = "|"+tangent+r"|\leq"+limit
        inline = {_mech_math(m) for m in re.findall(r"\\\(([^()]+)\\\)", scope)}
        if (criterion in inline or ("最大静摩擦力" in scope and tangent+"="+limit in inline
                                    and tangent+"=-"+limit in inline)):
            return "|"+tangent+r"|\leq "+coefficient+" "+normal, mass


def _paired_boundary(text, formulas, i):
    """检查分式界限。只有未除系数的原不等式成立时，零分母才意味着无有限上界。"""
    bound = formulas[i]
    def compact(s):
        return _mech_math(s).replace(r"\dfrac", r"\frac").replace(r"\tfrac", r"\frac")

    sides = re.split(r"\\leq?", compact(bound[1]))
    if len(sides) != 3 or not re.fullmatch(_SYMBOL, sides[1]):
        return
    lower, unknown, upper = sides
    parts = _PAIRED_ROOT.fullmatch(lower)
    if not parts or upper != lower.translate(str.maketrans("+-", "-+")):
        return
    load, p, mu_q, factor, q, mu_p = parts.groups()
    coefficient = mu_q.removesuffix(q)
    if not re.fullmatch(_SYMBOL, coefficient) or mu_q != coefficient+q or mu_p != coefficient+p:
        return
    if not re.fullmatch(r"[A-Za-z](?:"+re.escape(p)+"|"+re.escape(q)+")?", factor):
        return
    # 下界分子 P−μQ 与上界分母 Q−μP 的零点须和文中的两个独立条件一致。
    angle = p[4:]
    if re.fullmatch(_SYMBOL, angle) and {p, q} == {r"\sin"+angle, r"\cos"+angle}:
        ratio, reciprocal = r"\tan"+angle, r"\cot"+angle
        if p.startswith(r"\cos"):
            ratio, reciprocal = reciprocal, ratio
        domain = rf"0<{angle}<\pi/2"
    elif re.fullmatch(r"[a-zA-Z]{2}", p+q) and p != q:
        ratio, reciprocal = rf"\frac{{{p}}}{{{q}}}", rf"\frac{{{q}}}{{{p}}}"
        domain = p+","+q+">0"
    else:
        return
    end = _HEADING.search(text, bound.end(), bound.end()+650)
    tail = text[bound.end():end.start() if end else bound.end()+650]
    row = re.match(r"\s*([^\n\r]{1,620})", tail)
    if not row or "上界" not in row[1] or "分母为零" in row[1]:
        return
    conditions = [compact(m) for m in re.findall(r"\\\(([^()]+)\\\)", row[1])]
    limits = [p+"-"+mu_q+"<0", coefficient+">"+ratio,
              q+"-"+mu_p+"<0", coefficient+">"+reciprocal]
    if conditions[:4] != limits or not re.search(r"上界(?:不存在|无限制|不受限制)|无有限上界", row[1]):
        return
    headings = list(_HEADING.finditer(text, 0, bound.start()))
    start = max(bound.start()-2000, headings[-1].end() if headings else 0)
    scope = text[start:bound.start()]
    if (_boundary_prompt(text, headings) or _mech_protected(text, start, bound.end(), local=True, allow=_PATH_CONTEXT)
            or _GEOMETRY_SKIP.search(scope+row[1])
            or re.search(r"引用|引述|原话|老师|教师|反例|误区|辨析|错误|不对|[“”「」？?%]", row[1])):
        return
    equations = [compact(eq[1]) for eq in formulas[max(0,i-9):i] if eq.start() >= start]
    if not all(unknown+"^2="+root[6:-1] in equations for root in (lower, upper)):
        return
    projection = _projected_limit(equations, scope, p, q, coefficient, load, factor, unknown)
    if not projection:
        return
    reason, mass = projection
    positive = ",".join(filter(None, (mass, load, factor[0])))
    # 在同一说明之后补充验算，不更改课堂归因或时间戳，不把分式在分母为零时的值当作无穷。
    suffix = re.search(r"。(?P<close>\}?)[ \t]*$", row[1])
    if not suffix:
        return
    offset = bound.end()+row.start(1)+suffix.start("close")
    inequality = factor+"("+q+"-"+coefficient+" "+p+")"+unknown+r"^2\leq "+load+"("+p+"+"+coefficient+" "+q+")"
    note = (rf"按原式核对，在 \({domain}\) 且 \({positive}>0\) 时，"
            rf"由 \({reason}\) 得 \({inequality}\)。"
            rf"当 \({coefficient}={reciprocal}\) 时，上界分母为零，原不等式恒成立，故无有限上界。"
            rf"当 \({coefficient}>{ratio}\) 时，下界根式内的分子为负、分母仍为正，非负解的下界取零。")
    if angle.isalpha():
        note = re.sub(r"(\\(?:sin|cos|tan|cot))(?="+angle+r")", r"\1 ", note)
    yield offset, offset, note


def _mechanical_energy(text):
    radial = "夹角" in text and "引力" in text
    path = any(term in text for term in ("闭合", "摩擦力"))
    bounds = any(term in text for term in (r"\min", r"\max", "上界"))
    if not radial and not path and not bounds and not any(term in text for term in ("势能", "功能原理", "机械能", "保守内力功", "状态", "质心", "自转")):
        return text
    formulas = list(_MECH_FORMULA.finditer(text))
    edits = list(_state_function_edits(text))
    edits.extend(_centroid_edits(text))
    edits.extend(_spin_edits(text))
    edits.extend(_latitude_edits(text))
    springs = "弹簧" in text
    for i, eq in enumerate(formulas):
        if bounds and r"\le" in eq[1] and eq[1].count(r"\sqrt") == 2:
            edits.extend(_paired_boundary(text, formulas, i))
        if bounds and i >= 2 and (r"\min" in eq[1] or r"\max" in eq[1]):
            edits.extend(_strict_boundary(text, formulas[i-2], formulas[i-1], eq))
        if path and any(key in eq[1] for key in (r"\int", r"\oint", r"\mu", "F_")):
            edits.extend(_path_edits(text, eq))
        if i and r"\Delta" in eq[1] and "+" in eq[1]:
            edits.extend(_work_chain(text, formulas[i-1], eq, formulas[i-2] if i >= 2 else None))
        if i and "-" in eq[1] and r"\Delta" in formulas[i-1][1]:
            edits.extend(_potential_order(text, formulas[i-1], eq))
        if radial and i >= 4 and "-" in eq[1] and "cos" in formulas[i-1][1]:
            edits.extend(_radial_angle(text, *formulas[i-4:i+1]))
        if springs and i + 2 < len(formulas) and "g" in eq[1]:
            edits.extend(_spring_shift(text, eq, formulas[i+1], formulas[i+2]))
    for start, end, new in sorted(edits, reverse=True):
        text = text[:start] + new + text[end:]
    return text


def _immersion_units(block, equations):
    """质量、排水量均须用体积。只在后文已有相同的单位面积方程时补共同因子。"""
    if (not all(word in block for word in ("密度", "液体", "浮力", "浸入", "质量", "重力"))
            or re.search(r"截面|线密度|面密度|单位面积|变径|锥形|不均匀|非均匀", block)):
        return block
    # 允许前序修补只恢复了一部分 S。逐式比较，不能全局替换积分中的密度。
    rhs = r"=g(\rhol-\rho'x)"
    reduced = r"\rholv\frac{dv}{dx}" + rhs
    values = [_mech_math(m[1]) for m in equations]
    if values.count(reduced) != 1:
        return block
    i = values.index(reduced)
    before = [v.replace(r"\rhoS", r"\rho").replace(r"\rho'S", r"\rho'") for v in values[:i]]
    accel = r"\frac{dv}{dt}"
    if (len(before) < 3 or not re.fullmatch(r"F(?:_[a-zA-Z])?=\\rho'xg", before[0])
            or before[1:3] != ["m" + accel + rhs, r"\rhol" + accel + rhs]):
        return block
    intro = block[:equations[0].start()]
    end = equations[2].end()
    forces = block[len(intro):end]
    transition = block[end:equations[i].start()]
    clean = re.sub(r"\\rho'?\s*S(?=\s+[lx]\b)", "", block[:end])
    if ("S" in clean or "S" in block[end:] or intro.count("设") != 1 or not re.search(r"设[^。]{0,16}浸入", intro)
            or transition.count("代入运动方程得") != 1):
        return block
    expanded = re.sub(r"(\\rho'?)\s+(?=[lx]\b)", r"\1 S ", forces)
    normal = _mech_math(expanded)
    # 浮力、质量、重力各一项；未代入和已代入质量的方程分别含两项和三项。
    if (normal.count(r"m=\rhoSl") != 1 or normal.count(r"重力为\(\rhoSlg\)") != 1
            or normal.count(r"\rhoSl") != 5 or normal.count(r"\rho'Sx") != 3):
        return block
    intro = intro.replace("设", r"设恒定横截面积为 \(S\)，", 1)
    transition = transition.replace("代入运动方程得", r"代入运动方程并约去两侧的 \(S\)，得")
    tail = block[equations[i].start():]
    if values[-1].startswith(r"v=\sqrt{") and "根号内" in tail:
        tail = tail.replace(r"量纲为速度平方，与 \(v\) 的量纲一致",
                            r"量纲为速度平方，开方后与 \(v\) 的量纲一致")
    return intro + expanded + transition + tail


def _tension_change(block, equations):
    """切向平衡给出张力降，微分及积分给出有向增量，三者必须互相印证。"""
    if ("静摩擦" not in block or "张力" not in block
            or re.search(r"递增|增大方向|滑动摩擦|动摩擦|减少量|下降量", block)):
        return block
    values = [_mech_math(m[1]) for m in equations]
    loss = r"F_T-F_T'=\mu_sF_Td\theta"
    delta = r"dF_T=-\mu_sF_Td\theta"
    if values.count(loss) != 1 or values.count(delta) != 1:
        return block
    i, j = values.index(loss), values.index(delta)
    if j != i+1 or r"F_TB=F_TAe^{-\mu_s\theta}" not in values[j+1:]:
        return block
    a, b = equations[i].end(), equations[j].start()
    middle = block[a:b]
    tension = r"F_(?:\{\\mathrm\{T\}\}|\{T\}|T)"
    definition = re.compile(
        rf"(记\s*\\\((?:\\mathrm\{{d\}}|d)\s*{tension}\s*=\s*)"
        rf"({tension})(\s*-\s*)(\2')(?=\\\)\s*为[^。\n]{{0,15}}张力的变化量)")
    middle = definition.sub(r"\1\4\3\2", middle)
    block = block[:a] + middle + block[b:]
    if not re.search(r"临界|即将|将要|刚要|极限|恰要", block) and "绳子整体静止" in block:
        block = block.replace("绳子整体静止", "下文只讨论绳子即将滑动的临界状态，"
                              "各接触处静摩擦力均达到最大值，取张力递减方向为包角正向。绳子整体静止", 1)
        block = block.replace("该式表明张力沿", "在上述临界状态下，张力沿")
    return block


def _force_units(text):
    if "浮力" not in text and "静摩擦" not in text:
        return text
    starts = [0, *(m.start() for m in _HEADING.finditer(text)), len(text)]
    for a, b in reversed(list(zip(starts, starts[1:]))):
        block = text[a:b]
        if ("浮力" not in block and "静摩擦" not in block) or _GUARD.search(block) or _PROTECTED.search(block):
            continue
        equations = list(_MECH_FORMULA.finditer(block))
        if "浮力" in block and "静摩擦" not in block:
            block = _immersion_units(block, equations)
        elif "静摩擦" in block and "浮力" not in block:
            block = _tension_change(block, equations)
        text = text[:a] + block + text[b:]
    return text


def _thermal_boundaries(text):
    """Cross-check stated constraints and adjacent equations without changing disputed claims."""
    if not re.search("绝热|热库|热导|热传|热容|热平衡|热力学|熵变", text):
        return text
    units = re.split(r"(?=\\(?:sub)*section\{)",text)
    for i,unit in enumerate(units):
        if re.search("判断正误|错误示范|找出错误|以下说法|辨析|以下哪项|反例",unit):
            continue
        if "第一定律" in unit and "可逆体积功" in unit:
            unit = unit.replace("第一定律还指出过程量如何由状态量写出，例如可逆体积功",
                                "仅凭第一定律不能分别确定热和功。另由力学关系可得可逆体积功")
            unit = unit.replace("第二定律通过热平衡定义温度这一状态量",
                                "热力学第零定律为建立经验温标提供依据")
        if "绝热" in unit:
            unit = unit.replace("对孤立系统或绝热系统，系统与外界没有能量交换。",
                                "孤立系统不与外界交换能量或物质。绝热只排除传热，仍可通过做功交换能量。")
            unit = unit.replace("孤立或绝热系统内部发生不可逆过程时，熵增加",
                                "孤立系统或封闭绝热系统内发生不可逆过程时，熵增加")
            unit = unit.replace("但绝热自由膨胀中温度不变", "但理想气体绝热自由膨胀时内能不变，故温度不变")
            unit = re.sub(r"(?<!可逆)绝热过程满足(?= \\\(pV\^\\gamma=\\text\{常量\}\\\)，等温过程满足)",
                          "对定量、热容比恒定的理想气体，可逆绝热过程满足",unit)
        if "热库" in unit and "T_A" in unit and "T_B" in unit:
            # Preserve the adopted direction of Q. Repair only if the evaluated
            # integral uses the opposite sign to the integrand in the same chain.
            unit = re.sub(r"(\\Delta S_\{\\text\{热库\}\}\s*=\s*\\int_i\^f\\frac\{\\delta Q\}\{T\}\s*"
                          r"=\s*\\int_i\^f\\frac\{)(C_p\\,(?:\\mathrm )?dT\}\{T_B\})"
                          r"(?=\s*=\\frac\{1\}\{T_B\}\\bigl\[-C_p\(T_B-T_A\))",r"\1-\2",unit)
        if "界面热导" in unit and r"J=(G/A)\Delta T" in unit and "热流密度" in unit:
            unit = re.sub(r"(?m)^J=G(?=\\Delta T,\\qquad Q=\\frac\{\\Delta T\}\{R\}=G\\Delta T,)",
                          r"J=(G/A)",unit)
            unit = unit.replace(r"\(G\) 为界面热导，", r"\(G\) 为界面总热导，")
        if "导热系数" in unit and "线性变化" in unit and "内热源" not in unit:
            unit = unit.replace(r"若 \(k\) 为常数，则一维传热下物体内部温度线性变化。",
                                r"等截面平板内一维稳态导热时，若无内热源且 \(k\) 为常数，则温度沿厚度线性变化。")
            unit = unit.replace("一维稳态导热中，若导热系数","无内热源的一维稳态导热中，若导热系数")
        if (r"\left(n+\frac12\right)\hbar\omega" in unit
                and r"\bar\varepsilon=\frac{\hbar\omega}{e^{\hbar\omega/(k_BT)}-1}" in unit
                and "零点能" not in unit):
            unit = unit.replace("单个振子的平均能量为",
                                r"以下能量均扣除与温度无关的零点能 \(\hbar\omega/2\)（每个振子），这不改变热容。单个振子的平均热激发能为")
        units[i] = unit
    return "".join(units)


def _statistical_scope(text):
    """Keep volume-dependent weights distinct from probabilities; check binomial modes."""
    if "分子" not in text:
        return text
    parts = re.split(r"(?=\\(?:sub)*section\{)", text)
    for i, part in enumerate(parts):
        if re.search("辨析|判断正误|错误示范|反例|找出错误|是否成立|下列说法|不等体积|体积不等",part):
            continue
        math = re.sub(r"\s|\\[,;!]", "", part).replace(r"\dfrac", r"\frac")
        if (all(k in math for k in (r"W_1=cV",r"W=(W_1)^N=(cV)^N",r"S=k\lnW"))
                and "理想气体" in part and "等温" in part and "比例系数" in part):
            part = re.sub(r"1\s*个分子出现的热力学概率(?=\s*\\\(W_1\\\))",
                          "单分子的统计权重（热力学概率）",part)
            part = re.sub(r"(\\\(N\\\)\s*个分子)同时在体积\s*\\\(V\\\)\s*中出现的概率为",
                          r"\1在体积 \\(V\\) 中的统计权重（未归一化）为",part)
        if ("两室" in part and "全退回" in part and r"\frac{1}{2^N}" in math
                and "N-n" in math and not re.search("不等概|不等可能|非独立|相互作用",part)):
            part = re.sub(r"最概然分布对应\s*\\\(n=N/2\\\)。",
                          lambda _: r"在独立、等可能分配下，\(P(n)=\binom{N}{n}2^{-N}\)。"
                          r"由 \(P(n+1)/P(n)=(N-n)/(n+1)\)，偶数 \(N\) 时峰在 \(N/2\)，"
                          r"奇数 \(N\) 时 \((N-1)/2\) 与 \((N+1)/2\) 并列。",part)
            part = re.sub(r"关系曲线在\s*\\\(n=N/2\\\)\s*处呈现极尖锐的峰值；"
                          r"\\\(N\\\)\s*越大，峰越窄，偏离最概然分布的概率越小。",
                          lambda _: r"曲线在中心附近达到峰值。分子数涨落的标准差为 \(\sqrt{N}/2\)，"
                          r"占比 \(n/N\) 的标准差为 \(1/(2\sqrt N)\)，随 \(N\) 增大变窄的是相对分布。",part)
            part = part.replace("系统内部发生的过程总是由概率小的宏观状态向概率大的宏观状态进行",
                                "孤立宏观系统从低概率状态出发，极可能转向高概率的宏观状态")
        parts[i] = part
    return "".join(parts)


def repair(text: str) -> str:
    """核对机械能和自由能中的符号，保留引语和题设。"""
    text = repair_signs(text)
    text = _thermal_boundaries(_statistical_scope(_thermo_relations(_mechanical_energy(_force_units(text)))))
    if "G" not in text or "V" not in text:
        return text
    edits = []
    for equation in _DISPLAY.finditer(text):
        body = re.sub(r"\s+|\\[,!; ]", "", equation["body"] or equation["dollars"])
        if not _DEFINITION.fullmatch(body):
            continue
        # 只处理上一行完整说明。时间戳可把说明和“于是定义”分别包起来。
        end = len(text[:equation.start()].rstrip())
        start = text.rfind("\n", 0, end) + 1
        row = text[start:end]
        headings = list(_HEADING.finditer(text, 0, start))
        before = text[headings[-1].start() if headings else max(0, start-240):start]
        active = []
        for env in _PROTECTED.finditer(text, 0, start):
            if env[1] == "begin":
                active.append(env[2])
            elif active and active[-1] == env[2]:
                active.pop()
        if active or _PROTECTED.search(row):
            continue
        if not _NOTE_GUARD.search(row) and not _GUARD.search(before.split("\n", 1)[0]):
            edits.extend(_dimension_edits(text, equation.end()))
        if body.startswith("G=H-TS="):
            intro = text[max(0, start-len(before)-80):start-len(before)].rstrip().split("\n")[-1]
            if not _NOTE_GUARD.search(intro):
                edits.extend(_definition_notes(text, equation, before + row))
        triple = bool(re.search(r"第三项[是为]|三[是为]", row))
        matches = list((_THREE if triple else _PAIR).finditer(row))
        if len(matches) != 1:
            continue
        pair = matches[0]
        if triple and re.search("计入三项|初态|初始|起始|已有|原有|有误|不成立|假定", row):
            continue
        compact = re.sub(r"\s+|\\,", "", pair[0])
        if ("pV" in compact) != ("pV" in body) or ("PV" in compact) != ("PV" in body):
            continue
        if (triple or "吉布斯" not in before + row) and not _fixed_tp(row):
            continue
        tail = re.sub(r"\\tsmarkcopy\{[\d:]+\}\{|[{}\s。．.，,：:]", "", row[pair.end():])
        tail = re.sub(r"（Gibbs(?:freeenergy|function)）", "", tail)
        tail = re.sub(r"^由焓\\\(H=E\+pV\\\)与亥姆霍兹自由能\\\(F=E-TS\\\)叠加(?=定义吉布斯)", "", tail)
        if not re.fullmatch(r"(?:于是|因此|由此)?(?:定义(?:吉布斯(?:自由能(?:或吉布斯函数)?|函数))?|得到)?|即", tail):
            continue
        # 后面的独立句可能会转入讨论输出功，但紧接公式的质疑必须保留。
        following, _, later = text[equation.end():equation.end()+(180 if triple else 100)].partition("。")
        scope = before + text[start:equation.end()] + following
        # 新时间戳另起的条件句不限定前一句。仍查其整句是否提出质疑。
        if triple:
            later = re.sub(r"^\s*}\s*\\tsmarkcopy\{[\d:]+\}\{(?:如果|若)", "", later.partition("。")[0])
            if _NOTE_GUARD.search(later):
                continue
        # 下段推导新物理量的“可以证明”不限定已经结束的定义句，仍保留反驳类保护。
        later = re.sub(r"^(\s*\n\s*对[^。？\n]{1,24}，)可以证明(?=化学势|熵|热容|压强|温度)", r"\1", later)
        later = re.sub(r"(\n\s*)可以证明[，,](?=[^。？\n]{0,24}化学势)", r"\1", later)
        if (_GUARD.search(scope) or _NOTE_GUARD.search(row) or _QUESTION.search(scope) or _HEADING.search(row)
                or any(token not in ("输出功", "不能") for token in _GUARD.findall(later))):
            continue
        corrected = _three_costs(pair, body) if triple else _correct(pair)
        if corrected != pair[0]:
            edits.append((start + pair.start(), start + pair.end(), corrected))
    for start, end, value in sorted(edits, reverse=True):
        text = text[:start] + value + text[end:]
    return text


_ENERGY = re.compile(
    r"(?P<total>[EU])=(?P<sum>\\sum_(?P<i>[ijk]))(?P<level>E_(?P=i))"
    r"(?:\\overline\{n\}_(?P=i)=(?P=sum)(?P=level))?"
    r"(?P<f>f_(?P=i)|f_\{(?:MB|FD|BE)(?:/(?:MB|FD|BE)){0,2}\}|f)"
)
_ARROWS = re.compile(
    r"热量流入(?:系统)?(?:arrow|→|\\rightarrow)统计分布(?:变化)?(?:\\uparrow|↑)?"
    r"能级(?:变化)?(?:arrow|←|\\leftarrow)外界对系(?:统做功)?"
)
_SKIP = re.compile(r"错误|有误|反例|不对|并非|不是|不成立|不适用|练习|题目|作业|跳过|不讲|不展开|不要|[?？]")


def _compact(row):
    row = re.sub(r"\s+|\\[,!; ]|\$", "", row.replace(r"\mathrm{d}", "d"))
    return re.sub(r"_\{([ijk])\}", r"_\1", row).rstrip("。，.,")


def _micro_paragraph(board, speech):
    """按同板行序核对乘积求导，辨认箭头时另需同一时段的语音支持。"""
    if any(_SKIP.search(row) for _, row in board.values()):
        return
    for n, (time, row) in board.items():
        energy = _ENERGY.fullmatch(re.sub(r"^(?:系统的?)?内能[：:]", "", _compact(row)))
        if not energy or n + 1 not in board or n + 2 not in board:
            continue
        dt, derivative = board[n + 1]
        at, arrows = board[n + 2]
        if max(abs(dt - time), abs(at - time)) > 8 or not _ARROWS.fullmatch(_compact(arrows)):
            continue
        if (_compact(arrows).endswith("外界对系") and n + 3 in board
                and not re.fullmatch(r"(?:系统变化变化)?统做功", _compact(board[n + 3][1]))):
            continue
        total, summation, level = energy["total"], energy["sum"], energy["level"]
        occ = energy["f"] if "{" not in energy["f"] else "f"
        left, right = f"{summation} {level} d{occ}", f"{summation} {occ} d{level}"
        if _compact(derivative) != _compact(f"d{total}={left}+{right}"):
            continue
        if any(k != n + 1 and _compact(line).startswith(f"d{total}=") and r"\sum" in line
               for k, (_, line) in board.items()):
            continue
        # 两列 OCR 可能截断“外界对系[统做功]”，只在讲解另有明确的做功方向时才可补全。
        nearby = "".join(msg for t, msg in speech if abs(t - time) <= 8)
        if (_SKIP.search(nearby) or not re.search(r"外界(?:对系统)?[做作]功", nearby)
                or not re.search(r"统计分布的?变化", nearby) or not re.search(r"热量的?流[动入]", nearby)):
            continue
        # 统一显示能级下标。所有量和两项的先后顺序均来自已逐项验证的两行原式。
        sub = f'f_{energy["i"]}'
        left, right = left.replace(occ, sub), right.replace(occ, sub)
        meaning = "平均占据数" if r"\overline{n}" in energy[0] else "分布函数值"
        yield time, rf"""从微观看，记能级 \({level}\) 的{meaning}为 \({sub}\)。系统的内能为
\[
{total} = {summation} {level} {sub}.
\]
对每一项按乘积法则求微分，得到
\[
d{total} = {left} + {right}.
\]
在这一描述下，第一项来自统计分布的变化，对应热量流入系统。第二项来自能级的变化，对应外界对系统做功。"""


def restore_micro(text: str, source: str) -> str:
    """只处理本章完全未写的推导，使用紧随其后的板书标题定位，交给后续时间戳步骤对齐。"""
    if re.search(r"能级|占据|统计分布|\\sum|∑|\\tsmarkcopy|微观(?:解释|解读)", text):
        return text
    _, marker, core = source.rpartition("本章完整证据")
    core = core.split("\nEND", 1)[0]
    if not marker or "统计分布" not in core or r"\sum" not in core:
        return text
    boards, speech = {}, []
    for t, b, n, u, body in _ROW.findall(core):
        if u:
            speech.append((float(t), body))
        else:
            rows = boards.setdefault(b, {})
            if int(n) in rows and rows[int(n)][1] != body:
                return text
            rows[int(n)] = float(t), body
    candidates = [item for board in boards.values() for item in _micro_paragraph(board, speech)]
    if len(candidates) != 1:
        return text
    time, paragraph = candidates[0]
    # 匹配下一块板书的题名，避免将同名段落或全讲索引当作插入点。
    titles = [re.sub(r"（\*?了解）$", "", row.strip()).split("：")[-1] for board in boards.values()
              for n, (t, row) in board.items() if n == 1 and 0 < t - time <= 25 and not _SKIP.search(row)]
    anchors = [m for m in re.finditer(r"(?m)^\\subsection\{([^{}\n]{4,})\}", text)
               if m[1] in titles]
    if len(anchors) != 1:
        return text
    pos = anchors[0].start()
    previous = text[max(0, pos - 900):pos].rsplit(r"\subsection", 1)[-1]
    if not re.search(r"热量|传热", previous) or _SKIP.search(previous) or _PROTECTED.search(previous):
        return text
    return text[:pos] + paragraph + "\n\n" + text[pos:]


def restore_spoken_derivation(tex, gaps):
    """仅对语音已明确给出乘积、两项含义及方向的缺口做乘积求导，并保留联动时间。"""
    matches = [g for g in gaps if {"内能", "统计分布", "能级"} <= set(g["terms"])]
    if len(matches) != 1 or r"\tsmarkcopy{" not in tex:
        return tex
    g = matches[0]
    speech = re.sub(r"[\s，,。]", "", "".join(g["evidence"]))
    # A spoken check-in after a statement is not a negation of the following explanation.
    speech = re.sub(r"(?:是不是|等于什么)[?？]", "", speech)
    if (not g["after_line"] or _SKIP.search(speech) or re.search(r"相反|反过来|并非|并不|没有|不一定|错误", speech)
            or not re.search(r"内能.{0,14}(?:[eEε]i[nN]i|能级.{0,6}(?:占据数|粒子数))", speech)
            or not re.search(r"相乘|乘积", speech)
            or not re.search(r"热量流入系统.{0,16}(?:统计|占据)分布.{0,6}变化", speech)
            or not re.search(r"外界对系统[做作]功.{0,24}能级.{0,6}变化", speech)):
        return tex
    lines = tex.split("\n")
    pos = g["after_line"]
    if not 0 < pos < len(lines):
        return tex
    # Do not splice a display, a caption, a list or an example. Require the next section boundary.
    while pos < len(lines) and (not lines[pos].strip() or lines[pos].strip() == r"\end{center}"):
        pos += 1
    if pos >= len(lines) or not re.match(r"\\(?:sub)*section\{", lines[pos]):
        return tex
    prior = "\n".join(lines[:pos])
    if re.search(r"\\sum.{0,60}(?:epsilon|ε)|能级|占据数", prior[-1500:]):
        return tex
    environments = re.findall(r"\\(begin|end)\{([^{}]+)\}", prior)
    if sum((1 if k == "begin" else -1) for k,e in environments if e != "document") != 0:
        return tex
    h, sec = divmod(int(g["t_span"][0]), 3600)
    minute, sec = divmod(sec, 60)
    stamp = (f"{h}:" if h else "") + f"{minute:02d}:{sec:02d}"
    paragraph = rf"""\tsmarkcopy{{{stamp}}}{{从微观看，记能级 \(\varepsilon_i\) 上的平均占据数为 \(n_i\)。内能 \(E=\sum_i n_i\varepsilon_i\)，由乘积法则}}
\[
 dE=\sum_i\varepsilon_i\,dn_i+\sum_i n_i\,d\varepsilon_i .
\]
在这里讨论的准静态模型中，吸热使统计分布改变，对应第一项；外界做功改变能级，对应第二项。"""
    return "\n".join(lines[:pos]+[paragraph, ""]+lines[pos:])
