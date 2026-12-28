"""Qualify unguarded thermodynamic assertions in expository prose."""
from math import sqrt
import re


_START = r"(?:^|(?<=[。；])|\\tsmarkcopy\{[\d:]+\}\{)[ \t]*"
_CLAIM = re.compile(
    _START + r"(?:"
    r"(?P<state>系统状态(?:发生)?变化时，?内能(?:将|必然|一定会)发生变化。)"
    r"|(?P<energy>理想气体只有分子动能，)(?=内能只(?:是温度的单值函数|与温度有关))"
    r"|(?P<degrees>刚性多原子(?:气体|分子))(?=\s*\\\(i\s*=\s*6\\\)[，,]\s*"
    r"\\\(\\gamma\s*=\s*1\.33\\\)[。；])"
    r"|(?P<path>实际气体过程介于等温过程与绝热过程(?:二者)?之间。)"
    r"|(?P<kinetic>理想气体(?:的)?内能(?:为|是)(?:气体中)?所有分子的平均动能的总和。)"
    r"|(?P<poly>多原子分子)(?=(?:（[^（）\n。；]{1,90}）)?\s*\\\(i\s*=\s*6\\\)[。；])"
    r"|(?P<levels>粒子数很多时，能量取分立值，对应一系列能级；)"
    r"|(?P<variable>在确定条件下，一个变量以确定的、不相同的概率取各种不同的值，称这个变量为随机变量。)"
    r")", re.M
)
_REPLACEMENTS = {
    "state": "系统状态改变时内能未必改变，例如一定量理想气体等温膨胀时内能不变。",
    "energy": ("理想气体忽略分子间相互作用势能，刚性模型只计分子动能，"
               "考虑振动时还须计入分子内振动势能。对一定量、组成不变的理想气体，"),
    "path": ("部分换热的膨胀过程可能介于等温和绝热两条曲线之间，"
             "但等压吸热膨胀等过程可超出这一范围。"),
    "kinetic": "在刚性分子模型中，理想气体的内能为各分子平均动能之和，计入振动时还须加上平均振动势能。",
    "poly": "非线性多原子分子",
    "levels": "若单粒子能量取分立值，可按各能级统计粒子数；",
    "variable": "随机变量是把试验结果映射到数值的可测函数，不同取值可以有相同的概率。",
}
_PROTECTED = re.compile(
    r"判断|错误|误区|误说|反例|是否|下列|假设|设问|说法|不成立|有误|不正确|[？?「」“”]|"
    r"\\(?:begin|end)\{(?:example|question|verbatim|lstlisting|minted)\}"
)

# Require the complete ordered question and two matching solution headers.
# This keeps an isolated temperature from another exercise out of the answer.
_TEMP = r"\\\(t\s*=\s*(-?\d{1,3})\^\\circ\\mathrm\{C\}\\\)"
_GAPS = re.compile(
    r"^\\begin\{problem\}\s*(?:例[\d.-]+[ \t]*)?(?:试)?求氮气分子的平均平动动能和方均根速率，设\s*"
    r"\\begin\{enumerate\}(?:\[[^\n]*\])?\s*"
    + (r"\\item\s*在温度\s*" + _TEMP + r"\s*时[；。]\s*") * 3
    + r"\\end\{enumerate\}\s*\\end\{problem\}\s*"
    r"\\tsmarkcopy\{[\d:]+\}\{\\noindent\\textbf\{解：\}氮气摩尔质量\s*"
    r"\\\(M=(?P<mass>28(?:\.0+)?)\\times10\^\{-3\}\\ \\mathrm\{kg/mol\}\\\)，"
    r"热力学温度\s*\\\(T=t\+273\\ \\mathrm\{K\}\\\)。\}\s*"
    r"(?P<second>\\tsmarkcopy\{[\d:]+\}\{（2）" + _TEMP +
    r"，\\\(T=(\d+)\\ \\mathrm\{K\}\\\)：\})", re.M
)


def _complete_first_temperature(tex):
    def insert(m):
        first, second, third, _, _, t2, k2 = m.groups()
        first, second, third = map(int, (first, second, third))
        if (len({first, second, third}) != 3 or min(first, second, third) <= -273
                or int(t2) != second or int(k2) != second + 273):
            return m[0]
        tail = tex[m.end():m.end()+700]
        third_header = re.match(
            r"(?P<calc>(?:\s*\\\[[^\[\]%]{1,240}\\\]){2})\s*"
            r"\\tsmarkcopy\{[\d:]+\}\{（3）" + _TEMP + r"，\\\(T=(\d+)\\ \\mathrm\{K\}\\\)", tail)
        if not third_header or int(third_header[2]) != third or int(third_header[3]) != third + 273:
            return m[0]
        calc = third_header["calc"]
        if not all(s in calc for s in (r"1.38\times10^{-23}", r"3\times8.31\times",
                                       r"28\times10^{-3}", r"\sqrt{\frac{3RT}{M}}")):
            return m[0]
        kelvin = first + 273
        speed = sqrt(3 * 8.31 * kelvin / (float(m['mass']) * 1e-3))
        coeff, exponent = f"{1.5 * 1.38e-23 * kelvin:.2e}".split("e")
        answer = (
            rf"（1）\(t={first}^\circ\mathrm{{C}}\)，\(T={kelvin}\ \mathrm{{K}}\)，"
            rf"\(\overline{{\varepsilon}}_k=\frac{{3}}{{2}}kT\approx {coeff}\times10^{{{int(exponent)}}}\ \mathrm{{J}}\)，"
            rf"\(v_{{\mathrm{{rms}}}}=\sqrt{{3RT/M}}\approx {speed:.0f}\ \mathrm{{m/s}}\)。"
        )
        gap = "\r\n\r\n" if "\r\n" in m[0] else "\n\n"
        return m[0][:m.start("second")-m.start()] + answer + gap + m["second"]
    return _GAPS.sub(insert, tex)


def repair(tex: str, lecture=None) -> str:
    """Keep all TeX delimiters, time links and quantitative work intact."""
    def replace(m):
        prefix = tex[tex.rfind("\n", 0, m.start()) + 1:m.start()]
        local = tex[max(0, m.start()-100):m.start()].rsplit("\n\n", 1)[-1]
        local += tex[m.start():m.end()+75].split("\n\n", 1)[0]
        if "%" in prefix or _PROTECTED.search(local):
            return m[0]
        field = m.lastgroup
        if field == "poly":
            if "刚性" not in prefix:
                return m[0]
            # Only qualify named examples that are known to be nonlinear.
            examples = re.match("（([^）]+)）", tex[m.end():m.end()+100])
            if examples:
                names = re.sub(r"\\mathrm|[{}\\()_\s等]", "", examples[1])
                known = {"水", "水分子", "甲烷", "氨", "H2O", "CH4", "NH3"}
                if not set(re.split("[、,，]", names)).issubset(known):
                    return m[0]
        if field == "degrees":
            new = "刚性非线性" + m[field][2:]
        else:
            new = _REPLACEMENTS[field]
        return m[0][:m.start(field)-m.start()] + new

    return _complete_first_temperature(_CLAIM.sub(replace, tex))
