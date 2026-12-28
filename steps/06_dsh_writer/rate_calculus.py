"""Conservative corrections to Maxwell speed-density examples."""
import re


_SPLIT = re.compile(r"(?=\\(?:chapter|(?:sub)*section|paragraph)\*?\{|\\end\{document\})")
_SKIP = re.compile(r"反例|误以为|错误示范|辨析|判断正误|改错|引述|原文|verbatim|lstlisting|minted|\\begin\{quote\}")
_D = r"(?:\\mathrm\{d\}|\\text\{d\}|d)"
_DEF = re.compile(_D + r"N(?:\(v\))?=Nf\(v\)" + _D + r"v(?![a-zA-Z_])")
_COUNT_DEF = re.compile(_D + r"N(?=\s*=\s*N\s*f\(v\)(?:\s|\\[,;!])*" + _D + r"v(?![a-zA-Z_]))")
# The differential alone can be confused with a substitution to cumulative
# counts. Use a count measure on the speed axis wherever the limits are speeds.
_COUNT = re.compile(
    r"(?P<head>\\int_\{v_?\d+\}\^\{(?:v_?\d+|\\infty)\}"
    r"(?:\s|\\[,;!]|v|E_?\w|\\[dt]?frac(?:12|\{1\}\{2\})|m_?\d|v\^2)*"
    r"(?:\\[dt]?frac\{)?)(?P<dn>" + _D + r"N)(?=\s*(?:[},.，。=;]|\\\]|$))", re.M)
_DENSITY = re.compile(
    r"速率位于\s*\\\(v\\\)\s*附近单位速率区间内的分子数占总分子数的(?:百分比|百分率|比例)。")
# This cancellation is confined to a complete scalar equality inside a
# Maxwell normalization proof. Do not globally replace Gaussian prefactors.
_BAD_FACTOR = re.compile(
    r"(?P<head>=\s*4\\pi\s*(?:\\cdot\s*)?\\[dt]?frac\{1\}\{)"
    r"\(2\\pi\)(?=\^\{(?:\\frac(?:32|\{3\}\{2\})|3/2)\}\}\s*"
    r"(?:\\cdot\s*)?\\[dt]?frac\{\\sqrt(?:\\pi|\{\\pi\})\}\{4\}\s*"
    r"=\s*1\s*[.,。]?\s*\\\])")


def repair(tex: str) -> str:
    if "速率" not in tex:
        return tex
    units = _SPLIT.split(tex)
    for i, unit in enumerate(units):
        if "速率" not in unit or "f(v)" not in unit or _SKIP.search(unit):
            continue
        compact = re.sub(r"\s+|\\[,;!]", "", unit)
        if ("归一" in unit and r"\sqrt\pi" in compact and r"\int_0" in compact
                and re.search(r"2\\pik(?:_B)?T", compact) and r"\frac32" in compact):
            unit = _BAD_FACTOR.sub(lambda m: m["head"] + r"\pi", unit)
        if ("分子数" in unit and _DEF.search(compact)
                and not re.search(r"N\(v\)\s*=(?!\\int)|dN/dt", unit)):
            unit, changed = _COUNT.subn(lambda m: m[0] + "(v)", unit)
            if changed:
                unit = _COUNT_DEF.sub(lambda m: m[0] + "(v)", unit)
        if ("分子数" in unit and re.search(r"f\(v\)" + _D + r"v=\\[dt]?frac\{" + _D + r"N\}\{N\}", compact)):
            unit = _DENSITY.sub(
                lambda _: r"\(f(v)\) 是速率 \(v\) 处的概率密度，区间内的分子数占比为该区间上的密度积分。",
                unit)
        units[i] = unit
    return "".join(units)


def _signal_solution(section: str) -> str:
    """Two inertial twins sending and immediately reflecting light signals."""
    if "回信" not in section or _SKIP.search(section):
        return section
    # Only inspect the statement for the initial conditions. A solution can
    # contain incorrect ages, elapsed times and even an erroneous gamma.
    stem, sep, _ = section.partition(r"\begin{enumerate}")
    if not sep or re.search(r"折返|返航|加速|减速|延迟|等待|中途|相距|非光速|不同速|提前|停留", section):
        return section
    flat = re.sub(r"\\tsmarkcopy\{[^{}]*\}\{|\\[()]|[\s$}]", "", stem)
    age = re.search(r"(?:兄弟|双胞胎|双生子)(?:二人|两人)?(?:均为|都是|同为)(\d{1,3})岁", flat)
    speed = re.search(r"哥哥乘飞船以(?:速度)?(?:v=)?(0\.\d+)c(?:匀速)?离开地球[，,]弟弟留在地球", flat)
    send = re.search(r"各自在自己(\d{1,3})岁时向对方发(?:一封)?电报[，,]收到对方电报后立即回信", flat)
    if not (age and speed and send and "以光速" in section and "哥哥收到弟弟回信" in section):
        return section
    initial, sent = int(age[1]), int(send[1])
    beta = float(speed[1])
    if not (0 < initial < sent and 0 < beta < 1):
        return section
    # Use a stated exact radical only when its decimal agrees with the stem.
    radical = re.search(r"v\s*=\s*\\d?frac\{\\sqrt\{?(\d{1,5})\}?\}\{(\d{1,5})\}c", section)
    if radical:
        if not int(radical[2]):
            return section
        exact = int(radical[1]) ** .5 / int(radical[2])
        if exact >= 1 or abs(exact - beta) > .5 * 10 ** (2 - len(speed[1])):
            return section
        beta = exact
    dt = sent - initial
    gamma = (1 - beta**2) ** -.5
    first = dt * gamma * (1 + beta)
    # In the reflected problem the light travels two equal distances.
    leg = beta * dt / (1 - beta)
    final = sent + 2 * leg
    if abs(final - (initial + first / ((1 - beta) * gamma))) > 1e-7:
        return section

    def fmt(n):
        return f"{n:.2f}".rstrip("0").rstrip(".")

    section = section.replace(
        r"\(t_0\) 为哥哥发报到弟弟回信期间哥哥飞行的时间",
        rf"\(t_0\) 为兄弟分离至弟弟回信的地球时间，\(t_0=\gamma({sent}-{initial})(1+v/c)\approx {fmt(first)}\) 年",
    )
    if "分离至弟弟回信的地球时间" in section:
        section = section.replace(
            r"直接在地球系计算较繁，且所得为地球时间，需除以 \(\gamma\) 才得哥哥的固有时。",
            rf"哥哥收到回信时的年龄为 \({initial}+(t_0+t)/\gamma\approx {fmt(final)}\) 岁。",
        )
    if "角色互换" not in section or "弟弟发报后" not in section:
        return section
    # Never replace across a timestamp boundary, environment or sentence.
    def fix_age(m):
        if int(m[1]) != sent or not re.search(rf"{initial}\s*\+\s*{sent}\s*/", m[0]):
            return m[0]
        return (rf"此时在地球系中，弟弟 \({sent}\) 岁，分离以来经过 \({dt}\) 年，"
                rf"哥哥的年龄为 \({initial}+{dt}/\gamma\approx {fmt(initial + dt/gamma)}\) 岁。")

    section = re.sub(r"此时哥哥在弟弟\s*\\\((\d+)\\\)\s*岁时为[^。\n]{1,180}。", fix_age, section)

    def fix_leg(m):
        if not re.search(rf"ct\s*=\s*v\s*\(\s*{sent}\s*\+\s*t\s*\)", m[0]):
            return m[0]
        return (rf"设单程地球时间为 \(t\)，以年计，\(ct=v({dt}+t)\)，"
                rf"故 \(t={dt}v/(c-v)\approx {fmt(leg)}\) 年，往返约 \({fmt(2 * leg)}\) 年。"
                rf"弟弟收到回信时为 \({sent}+2t\approx {fmt(final)}\) 岁。"
                rf"由对称性，原题中哥哥收到回信时也约为 \({fmt(final)}\) 岁。")

    revised = re.sub(r"设单程地球时间为[^。\n]{1,250}收到回信时[^。\n]{1,80}。", fix_leg, section)
    if revised != section:
        revised = re.sub(r"课堂口述[“”‘’一二三四五六七八九十百零、\d]{1,45}等数值与上述计算不符，待核。",
                         "计算光程应从发信时两人已有的间距出发，不能把年龄当作飞行时间。", revised)
    return revised if re.findall(r"\\ts\w+\{[^{}]*\}", section) == re.findall(r"\\ts\w+\{[^{}]*\}", revised) else section


def repair_signal_times(tex: str) -> str:
    return "".join(_signal_solution(part) for part in _SPLIT.split(tex))
