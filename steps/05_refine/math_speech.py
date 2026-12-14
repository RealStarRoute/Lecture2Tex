"""保守解析口述等式。只输出受限语法，保留上下标歧义及原话。"""

from __future__ import annotations

import re

_DIGIT = str.maketrans("零〇一二两三四五六七八九", "001223456789")
_SYM = r"(?:[A-Za-z](?:下标\d|的?平方|的?立方|的?转置|\d)?){1,4}"
_COEFF = r"(?:\d+分之\d+|\d+)(?:(?:倍的|倍|乘以|乘|的)(?=[a-zA-Z]))?"
_TERM = rf"(?:{_COEFF}(?:{_SYM})?|{_SYM})"
_SIDE = rf"-?{_TERM}(?:[+\-]{_TERM}){{0,5}}"
_EQ = re.compile(
    rf"(?<![a-zA-Z0-9+.*/^\-])({_SIDE})(?:也|就|是|就会|应该|要|恒|都)?(?:等于|=)({_SIDE})(?![a-zA-Z0-9+*/^\-]|[.点]\d|分之|倍|乘|除|次方|平方|立方|转置|的(?:\d+次方|平方|立方|转置))"
)
_NEG = re.compile(
    r"并不|不等于|不成立|不是|写错|错了|反例|不应该|不要写|不对|是否|是不是|能否|对不对|假如|还是说"
)


def _render(part: str, upper=False) -> str:
    part = re.sub(r"(?<=\d)的(?=[a-zA-Z])", "", part)
    part = re.sub(r"(\d+)分之(\d+)", lambda m: r"\frac{" + m[2] + "}{" + m[1] + "}", part)
    part = re.sub("倍的|倍|乘以|乘|(?<=\\d)的(?=[a-zA-Z])", "", part)
    part = re.sub(r"([a-zA-Z])下标(\d)", r"\1_{\2}", part)
    part = re.sub(r"([a-zA-Z])(\d)", r"\1^{\2}" if upper else r"\1_{\2}", part)
    return re.sub(
        "的?转置", r"^{\\mathsf{T}}", re.sub("的?立方", "^{3}", re.sub("的?平方", "^{2}", part))
    )


def equations(text):
    for clause in re.split(r"[，、,。；;\n]", text):
        compact = re.sub(r"\s+", "", clause).translate(_DIGIT)
        compact = re.sub("加上|加", "+", re.sub("减去|减|负", "-", compact))
        compact = re.sub("等于(?:这个|那个)", "等于", compact)
        compact = re.sub(r"(?<=[A-Za-z0-9])乘以?(?=[a-zA-Z])", "", compact)
        compact = re.sub(r"-的(?=[a-zA-Z])", "-", compact)
        for m in _EQ.finditer(compact):
            if re.search(r"(?<!\d)0+分之", m[0]) or (
                m.start() and compact[m.start() - 1] in "除乘次分"
            ):
                continue
            if not re.search("[a-zA-Z]", m[0]):
                continue
            expr = m[1] + "=" + m[2]
            options = list(dict.fromkeys([_render(expr), _render(expr, True)]))
            if not all(re.fullmatch(r"[a-zA-Z0-9+={}_^\\\-]+", v) for v in options):
                continue
            yield dict(
                quote=clause.strip(),
                latex=options[0],
                alternatives=options[1:],
                caution=bool(
                    _NEG.search(clause) or re.search("吗|么|呢|[？?]", compact[m.end() :])
                ),
            )


def notation(text):
    """记录没有等号的符号和不确定关系，仅供审计，不直接当作定理。"""
    compact = re.sub(r"\s+", "", text).translate(_DIGIT)
    for m in re.finditer(r"([Rr])([23])|([a-zA-Z])的?转置|([a-zA-Z]\d)乘以?([a-zA-Z]\d)", compact):
        if m[1]:
            choices = [r"\mathbb{R}^{" + m[2] + "}", _render(m[0]), _render(m[0], True)]
        elif m[3]:
            choices = [_render(m[0])]
        else:
            choices = [_render(m[4] + m[5]), _render(m[4] + m[5], True)]
        yield {
            "literal": m[0],
            "options": list(dict.fromkeys(choices)),
            "caution": bool(re.search("不一定|不等于|不成立|反例|写错", text)),
        }


def statements(items):
    """仅跨短暂停顿连接被 ASR 切开的未完表达式。"""
    result = []
    for i, u in enumerate(items):
        text = u.text
        end = u.end
        if (
            i + 1 < len(items)
            and 0 <= items[i + 1].start - u.end <= 1.5
            and re.search(r"(?:等于|加上|减去|分之|乘以)\s*$", text)
        ):
            text += items[i + 1].text
            end = items[i + 1].end
        for eq in equations(text):
            result.append(dict(eq, start=u.start, end=end))
    return result


def canonical(text):
    """仅消除排版差异，保留大小写、负号、下标与幂。"""
    s = re.sub(r"\\(?:left|right|displaystyle|,|;|!|quad|qquad)", "", text)
    s = re.sub(r"\^\{\\(?:mathsf|mathrm)\{T\}\}", "^T", s)
    s = re.sub(r"\\[dt]frac", r"\\frac", s)
    s = re.sub(r"\\frac\s*\{(\d+)\}\s*\{(\d+)\}", r"(\1/\2)", s)
    s = re.sub(r"([_^])\{([a-zA-Z0-9]+)\}", r"\1\2", s)
    return re.sub(r"\s+|\$|\\[\[\]()]", "", s).replace("−", "-")


def visual_equations(text):
    # 只取完整的简明关系，禁止从错误分式、反例、不等式中截取子串。
    text = re.sub(
        r"\\(?:begin|end)\{(?:array|cases|aligned|matrix|align\*?)\}(?:\{[clr]+\})?", "\n", text
    )
    for line in re.split(r"\n|\\\\|[,，;；]", text.replace("&", "")):
        s = canonical(line).strip("。.")
        if re.fullmatch(r"[+\-a-zA-Z0-9_^()*/]+=[+\-a-zA-Z0-9_^()*/]+", s):
            yield s


def diff(left, right):
    def parts(s):
        return re.findall(r"[A-Za-z]|[_^]\d+|\d+|[=+\-*/()]", s)

    a, b = parts(left), parts(right)
    fields = []
    for label, pat in (
        ("变量", r"[a-zA-Z]"),
        ("上下标", r"[_^]"),
        ("系数", r"\d"),
        ("运算符", r"[=+\-*/()]"),
    ):
        if [x for x in a if re.match(pat, x)] != [x for x in b if re.match(pat, x)]:
            fields.append(label)
    if not fields and a != b:
        fields.append("符号顺序")
    return fields
