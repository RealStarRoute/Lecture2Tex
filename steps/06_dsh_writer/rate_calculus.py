"""Check speed-density examples and standard relativistic transformations."""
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



def _inverse_transform(section):
    """Recover the standard-configuration derivation when v reversal was applied to x."""
    if (_SKIP.search(section) or not all(x in section for x in (
            "洛伦兹变换的推导", "坐标轴平行", "原点重合", "光速不变",
            r"t'=a_{21}(-x)+a_{22}t",
            r"x'=\gamma(x-vt)", r"1+a_{11}^2+a_{12}a_{21}=0"))):
        return section
    a = section.find(r"\[")
    b = section.find(r"\tsmarkcopy", section.index(r"x'=\gamma(x-vt)"))
    if a < 0 or b < a or re.search(r"\\(?:begin|end|includegraphics|label|input)", section[a:b]):
        return section
    marks = list(dict.fromkeys(re.findall(r"\\tsmarkcopy\{[\d:]+\}", section[a:b])))
    if len(marks) < 4:
        return section
    return section[:a] + rf"""\[
x'=a_{{11}}x+a_{{12}}t,\qquad t'=a_{{21}}x+a_{{22}}t .
\]
{marks[0]}{{沿 \(K'\) 原点的世界线 \(x=vt\) 有 \(x'=0\)，故 \(a_{{12}}=-va_{{11}}\)。}}
{marks[len(marks)//3]}{{沿正、负两个方向发出的光均满足 \(x=\pm ct,\ x'=\pm ct'\)。分别代入得}}
\[
a_{{11}}(c-v)=c(a_{{22}}+ca_{{21}}),\qquad
a_{{11}}(c+v)=c(a_{{22}}-ca_{{21}}).
\]
{marks[len(marks)*2//3]}{{两式相加、相减得到 \(a_{{22}}=a_{{11}}\)，\(a_{{21}}=-va_{{11}}/c^2\)。由空间各向同性，系数 \(a_{{11}}\) 对 \(v\) 为偶函数。逆变换将 \(v\) 换为 \(-v\)，故}}
\[
x=a_{{11}}(x'+vt')=a_{{11}}^2(1-v^2/c^2)x .
\]
{marks[-1]}{{取 \(v\to0\) 时趋于 \(1\) 的正根，得到 \(a_{{11}}=\gamma=(1-v^2/c^2)^{{-1/2}}\)，从而}}
\[
x'=\gamma(x-vt),\qquad y'=y,\qquad z'=z,\qquad t'=\gamma(t-vx/c^2).
\]
""" + section[b:]


def _round_trip(section):
    """Resolve a contradictory two-method solution for a single inertial signal problem."""
    stem, sep, solution = section.partition(r"\end{problem}")
    if (not sep or stem.count(r"\item") != 2 or r"\begin{" in solution
            or re.search(r"\\(?:includegraphics|input|label|paragraph|end\{)", solution)
            or not all(x in solution for x in ("对称性", "追及", "回电"))
            or not re.search(r"ct_2\s*=\s*v\s*\([^)]*\+\s*t_2\s*\)", solution)):
        return section
    flat = re.sub(r"\\[()]|[\s$]", "", stem)
    # Restrict to a single unambiguous problem. No extra assumptions after the questions.
    m = re.search(
        r"\\begin\{problem\}双胞胎兄弟均为(\d{1,2}|[一二三四五六七八九]?十)岁。"
        r"哥哥以v=(0\.\d{1,6})c相对地球上的弟弟匀速远离，弟弟留在地球。"
        r"两人约定：各自在自己(\d{1,2}|[一二三四五六七八九]?十)岁时向对方发出电报，"
        r"收到对方电报后立即回电。(?:设哥哥寿命足够长，)?电报以光速传播。求："
        r"\\begin\{enumerate\}(?:\[[^\]]+\])?\\item弟弟收到哥哥电报时，弟弟多少岁？"
        r"(?:弟弟回电中写自己多少岁？)?\\item哥哥收到弟弟回电时，哥哥自己多少岁？\\end\{enumerate\}$", flat)
    if not m:
        return section

    def years(s):
        if s.isdecimal():
            return int(s)
        return 10 if s == "十" else 10 * "零一二三四五六七八九".index(s[0])

    initial, sent = years(m[1]), years(m[3])
    beta = float(m[2])
    if not (0 < initial < sent and 0 < beta < 1):
        return section
    dt = sent - initial
    gamma = (1 - beta**2)**-.5
    receive = gamma * dt * (1 + beta)
    catch = receive / (1 - beta)
    leg = beta * dt / (1 - beta)
    age = initial + catch / gamma
    if abs(age - (sent + 2 * leg)) > 1e-7:
        return section

    def mark(part, text):
        tag = re.search(r"\\tsmarkcopy\{[\d:]+\}", part)
        return tag[0] + "{" + text + "}" if tag else text

    # Keep the original problem and attach each argument to its audio cue.
    def cue(word):
        pos = solution.find(word)
        start = solution.rfind(r"\tsmarkcopy", 0, pos)
        return solution[start:] if pos >= 0 and start >= 0 else ""

    parts = [
        mark(solution, rf"\noindent\textbf{{解：}}以分离为时间零点，时间用年计。令 \(\beta={m[2]}\)，"
             rf"\(\gamma=1/\sqrt{{1-\beta^2}}\)。哥哥发报时自身经过 \({dt}\) 年，地球系中经过 \({dt}\gamma\) 年。"),
        mark(cue("收到电报"), "电报返回地球还需走完发报时的距离，因此弟弟收到电报时的地球时间和年龄为"),
        rf"\[ t_0={dt}\gamma(1+\beta)\approx {receive:.2f},\qquad {initial}+t_0\approx {initial+receive:.2f}\ \text{{岁}}. \]",
        "弟弟立即回电，写的就是此时的年龄。以下计算保留未舍入的时间。",
        mark(cue("对称性"), rf"\textbf{{对称性验算。}}在哥哥的惯性系中，发报时弟弟已远离 \({dt}\beta\) 光年。"
             rf"设信号追上弟弟需 \(u\) 年，则 \(cu=v({dt}+u)\)。回电返回发信点，走过相同距离，故返回也用 \(u\) 年。"),
        rf"\[ u=\frac{{{dt}\beta}}{{1-\beta}}\approx {leg:.2f},\qquad {sent}+2u\approx {age:.2f}\ \text{{岁}}. \]",
        mark(cue("追及"), r"\textbf{地球系复核。}设回电追上哥哥时距分离已过 \(T\) 年，则 \(c(T-t_0)=vT\)。"
             rf"换算成哥哥自己的年龄为 \({initial}+T/\gamma={initial}+t_0/[\gamma(1-\beta)]\approx {age:.2f}\) 岁。"),
    ]
    return stem + sep + "\n\n" + "\n".join(parts) + "\n\n"


def _clock_scope(section):
    """Qualify ambiguous clock comparisons; keep the original timing cues."""
    if _SKIP.search(section):
        return section
    if "哥哥" in section and "弟弟" in section and "变速运动" in section:
        section = section.replace(
            "变速运动等效为引力场作用，引力场导致时间变慢，故哥哥的时间变慢。",
            r"忽略引力，在弟弟的惯性系中比较两次相遇间的固有时：哥哥经历的时间为"
            r" \(\int\sqrt{1-v(t)^2/c^2}\,\mathrm{d}t\)，小于弟弟经历的坐标时间。")
        section = section.replace("结论：谁做变速运动，谁的时间相对变慢。",
                                  "年龄差由整段世界线决定，不能只比较加速度。")
        section = section.replace("若改为弟弟乘飞船追赶哥哥并与之相遇",
                                  "若哥哥始终惯性运动，改由弟弟乘飞船追赶并与哥哥再次相遇")
        section = section.replace("关键在于谁的参考系发生变化：参考系一旦变化，就引入引力效应，谁参考系变了谁就变慢。",
                                  "在平直时空中，连接这两个相遇事件的惯性世界线具有最长的固有时。")
    if "外星人" in section and "回光" in section:
        section = section.replace(r"对应弟弟时间 \(1\) 小时，两者对齐。",
                                  r"对应弟弟时间 \(1\) 小时，故外星人的钟还需拨快 \(1\) 小时才能对齐。")
    if "相对论" in section:
        section = section.replace("仍满足牛顿力学的动量定理和能量定理。",
                                  r"动量定理和动能定理仍可写成 \(\mathrm d\mathbf p=\mathbf F\,\mathrm dt\)"
                                  r" 和 \(\mathrm dE_k=\mathbf F\cdot\mathrm d\mathbf x\)，其中须使用相对论动量和动能。")
        section = section.replace("非惯性运动（变速运动）可等效为引力场，引力场导致时空弯曲，例如时间变慢。",
                                  "加速系中的惯性效应与均匀引力局部等效，单纯改变参考系不会产生时空曲率。")
    if "与动尺收缩矛盾" in section and "同一时刻" in section:
        section = section.replace(r"由洛伦兹变换}" + "\n" + r"\[" + "\n" + r"x'_1=(x_1-vt)",
                                  r"先看一个误区：若错误地选取原系同时的两个事件，由洛伦兹变换得到}" + "\n" + r"\[" + "\n" + r"x'_1=(x_1-vt)")
    return section

def repair_signal_times(tex: str) -> str:
    parts = []
    for section in _SPLIT.split(tex):
        if not _SKIP.search(section):
            section = _inverse_transform(section)
            section = _clock_scope(_round_trip(section))
            if "曳引系数" in section and r"u'_x=\pm c/n" in section:
                section = section.replace(
                    r"=\pm\left[\frac{c}{n}\pm v\left(1-\frac{1}{n^2}\right)\right]",
                    r"\simeq \pm\frac{c}{n}+v\left(1-\frac{1}{n^2}\right)")
        parts.append(_signal_solution(section))
    return "".join(parts)
