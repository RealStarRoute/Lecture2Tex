"""Local consistency checks for classical gas models and weighted populations."""
import json
import re
from collections import Counter
from fractions import Fraction
from itertools import combinations, combinations_with_replacement
from math import comb, log, pi, prod
from pathlib import Path


_BOUNDARY = re.compile(r"\\(?:chapter|(?:sub)*section|paragraph)\*?\{")
_CAUTION = re.compile(r"误区|误解|误以为|反例|错误|不成立|辨析|判断正误|指出问题|原话|引文|不正确|下列说法")
_START = r"(?:^|(?<=[。；：])|(?<=\}\{))"
_HALF = r"\\[dt]?frac(?:12|\{1\}\{2\})"
_THREE_HALVES = r"\\[dt]?frac(?:32|\{3\}\{2\})"


def append_assignments(tex: str, lecture) -> str:
    """Restore numbered references from explicitly labelled slides, never infer deadlines or ranges."""
    end = re.search(r"(?m)^[ \t]*\\end\{document\}\s*\Z", tex)
    if not lecture or not end:
        return tex
    try:
        source = json.loads((Path(lecture) / "fuse.json").read_bytes())
    except (OSError, ValueError, TypeError):
        return tex
    if not isinstance(source, dict) or not isinstance(source.get("sections"), list):
        return tex
    # A second projector may still show the previous lecture's last slide
    # throughout recap. Do not promote it to today's homework on OCR alone.
    sections = [s for s in source["sections"] if isinstance(s,dict) and isinstance(s.get("blocks"),list)]
    def spoken(section):
        return "".join(str(b.get("text","")) for b in section["blocks"]
                       if isinstance(b,dict) and b.get("kind")=="speech")
    def announced(section):
        return re.search(r"(?:本次|本节|今天|这次|这个是|布置|课后)(?:的)?作业",spoken(section))
    recap_end = 0
    if any(announced(s) for s in sections[len(sections)*2//3:]):
        for i,section in enumerate(sections[:len(sections)//2]):
            if re.fullmatch(r"上(?:节|次)课(?:内容)?复习",str(section.get("title","")).strip()):
                recap_end = i
    excluded = set()
    for section in sections[:recap_end]:
        if announced(section) or "作业" in spoken(section):
            continue
        for b in section["blocks"]:
            if (isinstance(b,dict) and b.get("kind")=="text" and b.get("text")=="作业"
                    and b.get("time_quality")=="interpolated" and str(b.get("src")).startswith("ocr:")):
                excluded.add(id(b))
    existing = re.sub(r"(?m)%.*$", "", tex[:end.start()]).split(r"\begin{document}")[-1]
    existing = re.sub(r"\\[()]|\$|\s+", "", existing)
    seen = set(re.findall(r"(?<![\d.])\d{1,2}-\d{1,3}(?![\d.])",
                          existing.replace("–", "-").replace("－", "-")))
    additions = []
    for section in source["sections"]:
        if not isinstance(section, dict) or not isinstance(section.get("blocks"), list):
            continue
        boards = {}
        for b in section["blocks"]:
            if (isinstance(b, dict) and b.get("kind") == "text" and isinstance(b.get("text"), str)
                    and str(b.get("src")).startswith("ocr:") and isinstance(b.get("board"), str)
                    and b["board"] and b["text"].strip()):
                boards.setdefault(b["board"], []).append(b)
        for blocks in boards.values():
            lines = [re.sub(r"\s+", "", b["text"]) for b in blocks]
            homework = re.fullmatch(r"(?:课后|本次)?作业[：:]?", lines[0])
            if id(blocks[0]) in excluded or (not homework and "预习" not in lines[0]):
                continue
            if re.search(r"不必|不做|不用|无需|不要求|取消|选做|上次|上节|更正|作废|[?？]", "".join(lines)):
                continue
            stamp = blocks[0].get("t")
            if type(stamp) not in (int, float) or not 0 <= stamp < 86400:
                continue
            h, rem = divmod(int(stamp), 3600)
            anchor = (f"{h}:" if h else "") + f"{rem//60:02}:{rem%60:02}"
            numbers = []
            for line in (lines[1:] if homework else []):
                m = re.fullmatch(r"[•·●\-]([1-9]\d?)[-–－]([1-9]\d{0,2})", line)
                if not m:
                    break
                number = "-".join(m.groups())
                if number not in seen:
                    numbers.append(number)
                    seen.add(number)
            parts = ["课件所列作业题号：" + "、".join(numbers) + "。"] if numbers else []
            # Only a bounded, plain-text reading instruction immediately followed
            # by an explicit reference. No raw OCR markup enters the document.
            for lead, ref in zip(lines, lines[1:]):
                if (re.fullmatch(r"(?:建议)?(?:课下|课后)?(?:提前)?预习(?:补充)?(?:参考)?讲义(?:（在教学网上）)?", lead)
                        and re.fullmatch(r"[\u4e00-\u9fff]{0,30}讲义(?:（[\u4e00-\u9fff]{1,8}）)?的?\d{1,2}(?:\.\d{1,2}){0,2}小?节", ref)
                        and ref not in existing):
                    parts.append(lead + "：" + ref + "。")
                    existing += ref
            if parts:
                additions.append(rf"\tsmarkcopy{{{anchor}}}{{{''.join(parts)}}}")
    if not additions:
        return tex
    headings = re.findall(r"(?m)^\s*\\(?:sub)*section\*?\{([^{}]+)\}", tex[:end.start()])
    if not headings or not re.fullmatch(r"(?:课后)?作业(?:与预习)?", headings[-1]):
        additions.insert(0, r"\subsection{作业与预习}" if headings else r"\section{作业与预习}")
    newline = "\r\n" if "\r\n" in tex else "\n"
    return tex[:end.start()].rstrip("\r\n") + (newline*2).join(["", *additions, ""]) + tex[end.start():]


def _compact(text):
    return re.sub(r"\s+|\\[,;!]", "", text)


def _qualify_examples(line, before):
    """Restrict local repairs to declarative examples with explicit model evidence."""
    if (re.search(r"[“”「」?？]|原文|引用|改错|质疑|反驳|\\(?:caption|label|item|includegraphics)\b", line)
            or re.search(r"\\begin\{(?:quote|quotation|problem|exercise|question)\}", before[-500:])):
        return line
    if ("多原子" in line and "刚性" in before + line and "自由度" in before + line
            and "双原子" in before + line and not re.search("假设|近似作|模型简化", line)):
        line = re.sub(_START + r"多原子(?=(?:刚性|刚体)?分子\s*\\\(i\s*=\s*6\\\))",
                      "非线性多原子", line)
    if ("分子间" in line and "振动" in line and not re.search(
            r"无振动|忽略振动|不考虑振动|刚性|冻结|不计振动|分子内势能", line)):
        line = re.sub(_START + r"(气体的内能是(?:气体中)?所有分子的热运动动能)"
                      r"和分子间相互作用势能的总和(?=。)",
                      r"\1、分子内振动势能和分子间相互作用势能的总和", line)
    if ("热容" in before + line and "非线性" in line and "线性分子" not in line
            and not re.search(r"弯曲|激发态|非线性构型|假定|假设|分子内振动", line)):
        # Compare against the correct rigid limit without changing any observed value.
        line = re.sub(
            r"(非线性多原子(?:刚体|刚性)分子(?:按理论)?应为\s*\\\(3R\\\))，而\s*"
            r"(\\\(\\mathrm\{CO_(?:2|\{2\})\}\\\)|CO₂|二氧化碳)(?=\s*为\s*\d+\.\d+)",
            lambda m: m[1] + "。" + m[2] + r" 为线性分子，刚体极限为 \(5R/2\)。"
            + r"实测值以 \(R\) 为单位，" + m[2], line)
    if ("硬币" in line and "峰值归一" in line and "峰宽变窄" in line and
            not re.search(r"相对|占比|比例|标准差|有偏|不公平|N_?\{?1\}?/N|横轴归一", line)):
        # Keep the raw count axis for a single trial size. Compare widths only
        # after rescaling the horizontal axis, not just the peak height.
        if re.search(r"横轴为正面(?:朝上)?的硬币数(?:目)?\s*\\\(N_(?:1|\{1\})\\\)", line):
            line = line.replace("峰宽变窄", r"按正面占比 \(N_1/N\) 比较时相对峰宽变窄")
            line = re.sub(r"均以\s*\\\(N/2\\\)\s*为中心", lambda _: r"按占比均以 \(1/2\) 为中心", line)
            line = line.replace("，宽度随", "，相对宽度随")
    return line


def _classical_heat(line, before, after):
    """Keep the rigid-molecule and constant heat capacity assumptions visible."""
    if not re.search(r"多原子|法拉第|内能只|内能仅|于是|可得|得到|因此", line):
        return line
    if (_CAUTION.search(before + after[:160]) or re.search(
            r"反驳|质疑|原文|下列|改错|判断|引述|\\begin\{(?:quote|quotation)\}", before + line)
            or re.search(r"[?？“”「」]|\\(?:caption|label)\b", line)):
        return line
    if "法拉第" in line:
        # Only correct a direct assertion, not induction examples about storing
        # electrical energy in the magnetic field of a driven circuit.
        return re.sub(
            r"(^\s*(?:\\item\s+|\\tsmarkcopy\{[\d:]+\}\{)?(?:\d{4}\s*年[，,]\s*)?"
            r"法拉第发现(?:了)?电磁感应(?:现象)?)[，：]电能转(?:化|换)为磁能(?=[；。]\}?\s*$)",
            r"\1：穿过回路的磁通量变化会产生感应电动势，发电机可据此将机械能转化为电能", line)
    prior, following = _compact(before), _compact(after)
    if "多原子" in line:
        if (r"\begin{array}" in prior and r"\text{气体}&i&\gamma" in prior
                and r"\text{刚性双原子气体}&5&" in prior and following.startswith(r"\end{array}")
                and re.fullmatch(r"\\text\{刚性多原子气体\}&6&\\[dt]?frac(?:\{8\}\{6\}|\{4\}\{3\})"
                                 r"(?:\\approx1\.33)?(?:\\\\)?", _compact(line))):
            return line.replace("刚性多原子气体", "非线性刚性多原子气体")
        return line

    def normalize(text):
        return (text.replace(r"\mathrm{d}", "d").replace(r"\mathrm{m}", "m")
                .replace(r"\dfrac", r"\frac"))

    prior, following = normalize(prior), normalize(following)
    cv = r"\frac{m}{M}C_{V,m}"
    if ("等体" in prior and "理想气体" in prior + following[:180]
            and "能量均分" in following[:180]
            and following.startswith(r"\[dE=" + cv + r"dT,\qquadE=" + cv + r"T.\]")
            and not re.search(r"热容(?:不变|恒定|为常)|零点|热容随|变热容|C_\{V,m\}\(T\)", prior)):
        return re.sub(_START + r"(?:于是|因此|可得|得到)(?=\}?\s*$)",
                      "若定体摩尔热容可视为常数，并选取内能零点使积分常数为零，则", line)
    if ("理想气体" in line and prior.endswith(r"\[dE=" + cv + r"dT\]")
            and following.startswith((r"\[E=\frac{m}{M}\frac{i}{2}RT.\]", r"\[E=\frac{m}{M}\frac{i}{2}RT\]"))
            and not re.search(r"刚性|振动|分子内势能", before + line)):
        return re.sub(
            _START + r"理想气体分子间无势能，内能[只仅]计分子动能，(?:因此|所以)一定量的理想气体"
            r"其?内能只(?:是温度的单值函数|取决于温度)：",
            "固定组成和物质的量时，理想气体内能只取决于温度。分子间无相互作用势能，"
            "但分子内部可有振动势能。若按经典刚性分子模型只计平动与转动动能，则", line)
    return line


def _gas(line, before, after):
    if "温度" in line and "动能" in line and re.search(
            _THREE_HALVES + r"k(?:_B)?T", _compact(before)):
        # A temperature is proportional to mean translational kinetic energy.
        if re.search(r"温度的?(?:不同|各种)?[“\"]?定义", line):
            line = re.sub(r"(?<=[；：])(?:物体|气体)内部大量分子热运动的(?:平动)?动能统计平均值(?=[。；])",
                          "在经典理想气体中，温度是分子平均平动动能的量度", line)
    if ("寒风" in line and "风大" in line and "温度" in line and "风速" in after
            and "热运动" in after):
        line = re.sub(r"风柔[，,]?表示温度低，即空气分子的速度小",
                      "天气寒冷意味着温度低，空气分子的热运动速率较小", line)

    # Three rotational modes require a non-linear rigid molecule.
    if "多原子" in line and "刚性" in before + line and "双原子" in before:
        if ("自由度" in before and re.search(r"^\\text\{多原子(?:刚性)?分子[：:]?\}i=6\b",
                                          _compact(line))) or (
                re.search(r"摩尔定[体容]热容|C_\{?V\}?\^", before)
                and re.match(r"3R&\\text\{多原子刚性分子\}", _compact(line))):
            line = line.replace(r"\text{多原子", r"\text{非线性多原子", 1)

    if "内能" in line and "刚性" in after and "振动" in after:
        line = re.sub(_START + r"理想气体的?内能[：为](?:气体中)?所有分子的?平均动能的?总和。",
                      "刚性分子理想气体的内能为各分子平均动能之和。若计入振动，还须包括分子内的平均振动势能。", line)
    if "振动" in line and "自由度" in line and "理想气体" in before:
        # A preceding E=(m/M)E_0 establishes extensive E. A bare RT expression
        # followed by an itemized set of per-mole values needs its own scope.
        prior = _compact(before)
        following = _compact(after)
        if (re.search(r"E=\\[dt]?frac\{m\}\{M\}E_\{?0\}?", prior)
                and re.match(r"\\\[E=" + _HALF + r"RT\(t\+r\+2s\)[.,，。]?\\\]", following)
                and re.search(r"\\begin\{(?:itemize|enumerate)\}", following)
                and not re.search(r"摩尔|mol|物质的量|质量为|公斤|千克|kg", prior.rsplit("E=", 1)[-1] + line)):
            line = re.sub(_START + r"设(?=平动[、，]转动[、，和]振动自由度)",
                          "以下各例取一摩尔理想气体。设", line)
    return line


def _statistics(line, before):
    if "最概然" in line and "硬币" in before + line:
        context = before + line
        if (re.search(r"(?:每个|所有|各)(?:具体)?序列(?:出现的(?:可能性|概率)相同|等可能)"
                      r"|独立[^。]*?(?:公平|均匀)硬币|公平硬币[^。]*?独立", context)
                and not re.search(r"偏硬币|不公平|有偏|不独立|并非|未必|相关性|条件概率|宏观区间", context)):
            line = re.sub(r"(\\\([Nn]\s*\\(?:to|rightarrow)\s*\\infty\\\)\s*时)"
                          r"几乎必然(?:观测|观察)到最概然的?结果(?=。)",
                          r"\1正面比例几乎必然趋于一半，但恰好命中众数的概率反而趋于零", line)

    if "质点" in line and "质心" in before + line:
        prior = _compact(before)
        if (re.search(r"m_i=(?:m_0n_i|n_im_0)", prior)
                and re.search(r"\\[dt]?frac\{n_i\}\{\\sum_(?:([ijk])n_\1|\{([ijk])\}n_\2)\}\\\]$", prior)
                and not re.search(r"拆成|分解为|视作|等质量质点|小质点|随机抽样权重", before)):
            line = re.sub(r"在全部质点中任取一个，(?=它处于第)",
                          "从全部单位质量份额中等概率抽取一份，", line)
    return line


def _positive_product(expr):
    """Exact prime and variable powers for positive gas-law factors only."""
    if re.search(r"\d(?:\s|\\cdot|\\,)+\d", expr):
        raise ValueError
    expr = re.sub(r"\\(?:(?:left|right|cdot)(?![a-zA-Z])|,)", " ", expr)
    tokens = re.findall(r"\\[a-zA-Z]+|[1-9]\d*|m_0|k_B|\S", expr)
    if len(tokens) > 180:
        raise ValueError
    pos = 0
    powers = {}

    def take():
        nonlocal pos
        if pos >= len(tokens):
            raise ValueError
        pos += 1
        return tokens[pos-1]

    def single(scale):
        token = take()
        if token in ("{", "("):
            end = "}" if token == "{" else ")"
            atom(scale)
            while pos < len(tokens) and tokens[pos] != end:
                atom(scale)
            take()
        elif token in (r"\frac", r"\dfrac", r"\tfrac"):
            for multiplier in (scale, -scale):
                if pos >= len(tokens) or tokens[pos] != "{":
                    raise ValueError
                single(multiplier)
        elif token == r"\sqrt":
            single(scale / 2)
        elif token in ("m", "m_0", "k", "k_B", "T", r"\pi"):
            powers[token] = powers.get(token, 0) + scale
        elif token.isdigit() and len(token) <= 3:
            value = int(token)
            if value < 1:
                raise ValueError
            for factor in range(2, value + 1):
                while value % factor == 0:
                    powers[factor] = powers.get(factor, 0) + scale
                    value //= factor
        else:
            raise ValueError

    def atom(scale):
        nonlocal pos
        before = powers.copy()
        single(scale)
        if pos >= len(tokens) or tokens[pos] != "^":
            return
        pos += 1
        exp = take()
        if exp == "{":
            exp = ""
            while (part := take()) != "}":
                exp += part
        if not re.fullmatch(r"-?[1-9](?:/[1-9])?", exp):
            raise ValueError
        for symbol in powers:
            old = before.get(symbol, 0)
            powers[symbol] = old + (powers[symbol] - old) * Fraction(exp)

    if not tokens:
        raise ValueError
    while pos < len(tokens):
        atom(Fraction(1))
    return {k: v for k,v in powers.items() if v}


def _speed_moment_steps(tex):
    """Correct a single wrong pi factor only when both independent endpoints agree."""
    if "速率" not in tex or r"\pi" not in tex:
        return tex

    def check(match):
        block = match[0]
        parts = match[1].split("=")
        if len(parts) != 4 or r"\pi" not in parts[1] or r"\pi" not in parts[2]:
            return block
        lhs = re.sub(r"\s+", "", parts[0])
        if lhs not in (r"\barv", r"\overline{v^2}", r"\overline{v^{2}}",
                       r"\int_0^\inftyf(v)\,\mathrmdv"):
            return block
        if _CAUTION.search(tex[max(0, match.start()-420):match.end()]):
            return block
        try:
            left = _positive_product(parts[1])
            if left != _positive_product(parts[3].strip().rstrip(".,，。")):
                return block
            middle = parts[2]
            if left == _positive_product(middle):
                return block
            candidates = []
            for m in re.finditer(r"\\sqrt(?:\\pi|\{(?:2)?\\pi\})", middle):
                candidate = middle[:m.start()] + r"\pi^{3/2}" + middle[m.end():]
                if left == _positive_product(candidate):
                    candidates.append(candidate)
            if len(candidates) == 1:
                parts[2] = candidates[0]
                return "\\[" + "=".join(parts) + "\\]"
        except ValueError:
            pass
        return block
    return re.sub(r"(?m)^\\\[([^\[\]%]{1,900})\\\]", check, tex)


def _spin_counts(n, e):
    """Check the multiplicity formula against an independent enumeration of spin orbitals."""
    if not (2 <= n <= 9 and 2 <= e <= 9):
        return None
    patterns = {}
    for levels in combinations_with_replacement(range(e+1), n):
        if sum(levels) != e:
            continue
        sizes = Counter(levels)
        if max(sizes.values()) <= 2:
            patterns[levels] = prod(comb(2,k) for k in sizes.values())
    resolved = Counter()
    for slots in combinations(range(2*(e+1)), n):
        # Slots 2i and 2i+1 have energy iE and opposite spin projections.
        levels = tuple(slot//2 for slot in slots)
        if sum(levels) == e:
            resolved[levels] += 1
    if not patterns or patterns != resolved:
        return None
    return patterns


def _spin_probability(line, before):
    """Keep the equal-pattern classroom answer, identifying its probability measure."""
    if "对应概率" not in line or "泡利限制" not in before:
        return line
    context = _compact(before)
    params = re.findall(r"考虑\\\(([2-9])\\\)个粒子、总能量\\\(([2-9])E\\\)、能级间距为\\\(E\\\)",context)
    if (len(params)!=1 or _CAUTION.search(before)
            or re.search(r"自旋|简并|磁场|塞曼|极化|额外|不等权|只取|反例|\\(?:label|verb)\b",before)):
        return line
    n,e = map(int,params[0])
    if (rf"\(\sum_in_i={n}\)、\(\sum_iin_i={e}\)" not in context
            or r"每个能级\(n_i\le2\)" not in context):
        return line
    patterns = _spin_counts(n,e)
    if not patterns or not 2<=len(patterns)<=6 or len({r.count(0) for r in patterns})!=1:
        return line
    k = len(patterns)
    if (rf"满足泡利限制的\({k}\)种方案中，能量为\(0\)的粒子数均为\({next(iter(patterns)).count(0)}\)" not in context):
        return line
    avg = Fraction(sum(r.count(1) for r in patterns),k)
    prob = avg/n
    count = sum(patterns.values())
    weighted = Fraction(sum(r.count(1)*w for r,w in patterns.items()), n*count)
    old = rf"能量为 \(1\) 的能级上平均粒子数为 \({avg}\)，对应概率 \({prob}\approx {float(prob):.3f}\)。"
    if weighted == prob or line.count(old)!=1:
        return line
    text = (rf"按课堂约定，令这 \({k}\) 种能级占据方案等可能，则能量为 \(E\) 的平均占据数为 \({avg}\)，"
            rf"对应 \(p(E)={prob}\approx {float(prob):.3f}\)。"
            rf"若每级有两个等能自旋态且不限制总自旋投影，单个方案对应 \(\prod_i\binom{{2}}{{n_i}}\) 个微观态。"
            rf"若这 \({count}\) 个微观态等可能，则 \(p(E)={weighted}\)，而 \(p(0)\) 不变。")
    return line.replace(old,text)


_POWER_ASSERTION = re.compile(
    r"(?:^|(?<=[。？])|(?<=\}\{))改变(?:系数)?\s*\\\(\\alpha\\\)\s*不(?:影响|改变)"
    r"(?:结果|平均值|平均能量的形式)[；，]改变幂次\s*\\\(n\\\)\s*(?:则)?"
    r"(?:会改变(?:结果|平均值)|结果改变)(?:[；，](?:但)?(?:相应的?|此时)积分会变得复杂)?。")
_OVERLAP_ASSERTION = re.compile(
    _START + r"(?:(?:全同)?量子粒子|同种全同粒子)因(?:波粒二象性、)?波函数(?:交叠|重叠)而不可分辨"
    r"(?:：同种粒子的两个个体不能靠“身份”区分|：同类粒子不能逐个编号区分)?(?=[：。，])")
_ACTIVATION_FACTOR = r"\exp(-\frac{E_A}{k_BT})"


def _activation_math(text):
    return (_compact(text).replace(r"\displaystyle", "").replace(r"\left", "")
            .replace(r"\right", "").replace(r"k_{\mathrmB}", "k_B").replace("kT", "k_BT"))


_POS = r"\d{1,8}(?:\.\d{1,9})?"
_MG = rf"({_POS})(?:\\times10\^{{(-?\d{{1,2}})}})?\\times({_POS})"
_RT = rf"({_POS})\\times({_POS})"


def _barometric_result(line, before):
    """Recalculate only explicit numerical substitutions, never infer units or a pressure."""
    if (not re.match(r"^\s*\\approx",line) or not re.search("气压|海拔|等温大气",before)
            or re.search(r"反例|质疑|引述|判断|错误|原文|改错|\\begin\{(?:quote|quotation)\}",before)):
        return line
    tail = _compact(before).rsplit(r"\[",1)[-1]
    numeric = re.fullmatch(
        rf"\\frac\{{Mgz\}}\{{RT\}}=\\frac\{{{_MG}\\times({_POS})\}}\{{{_RT}\}}",tail)
    if numeric:
        shown = re.fullmatch(
            rf"\s*\\approx\s*\\frac\{{({_POS})\}}\{{({_POS})\}}\s*\\approx\s*({_POS})[.,]?\s*",line)
        if not shown:
            return line
        mass,power,g,z,r,t = numeric.groups()
        numerator = float(mass)*10**int(power or 0)*float(g)*float(z)
        denominator = float(r)*float(t)
        if not (0<numerator<1e8 and denominator>0 and
                round(denominator,7)==float(shown[2])):
            return line
        # Avoid changing a factor if a downstream exponent would still disagree.
        digits = len(shown[3].partition(".")[2])
        if round(numerator/denominator,digits)!=float(shown[3]):
            return line
        places = len(shown[1].partition(".")[2])
        corrected = f"{numerator:.{places}f}"
        if float(corrected)>0 and float(corrected)!=float(shown[1]):
            return line[:shown.start(1)]+corrected+line[shown.end(1):]
        return line
    inverse = re.fullmatch(
        rf"[zh]\\approx\\frac\{{{_RT}\}}\{{{_MG}\}}\\ln\\frac\{{1\}}\{{({_POS})\}}",tail)
    shown = re.fullmatch(rf"\s*\\approx\s*({_POS})\s*\\,\s*\\mathrm\{{m\}}[.,]?\s*",line)
    if not inverse or not shown or r"\frac{RT}{Mg}\ln\frac{p_0}{p}" not in _compact(before):
        return line
    r,t,mass,power,g,ratio = inverse.groups()
    mg = float(mass)*10**int(power or 0)*float(g)
    if not (0<float(ratio)<1 and mg>0 and float(r)>0 and float(t)>0):
        return line
    height = -float(r)*float(t)/mg*log(float(ratio))
    if height>=1e7 or abs(height-float(shown[1]))<=max(.5,.001*height):
        return line
    places = len(shown[1].partition(".")[2])
    return line[:shown.start(1)]+f"{height:.{places}f}"+line[shown.end(1):]


def _thermal_scope(line, before, after):
    """Qualify model assumptions without changing questions, equations or anchors."""
    local = before[-430:] + line + after[:180]
    if (re.search(r"质疑|引用|反驳|原文|判断|并非|说法|\\(?:caption|verb)\b|\\begin\{(?:quote|quotation)\}", local)
            or _CAUTION.search(local)
            or re.search(r"\\(?!tsmarkcopy\b)\w+\{[^{}]*\}\{(?:改变|量子|全同|同种|这|前已)", line)):
        return line
    if "改变幂次" in line and _POWER_ASSERTION.search(line):
        context = _compact(before[-300:] + line)
        if ("能量均分" in context and re.search(
                r"(?:\\\[|\\\()E=\\alphaq\^(?:n|\{n\})[,.]?(?:\\\]|\\\))", context)
                and not re.search(r"归一化|正偶|半轴|区间|边界|截断|量子|定义域|取值范围|[“”]", local)):
            line = _POWER_ASSERTION.sub(lambda _: (
                r"取 \(\alpha>0\)，令 \(q\) 遍及实轴且 \(n\) 为正偶数，或取 \(q\ge 0\) 且 \(n>0\)。"
                r"在经典热平衡下，对独立项按 \(dq\) 积分，分部积分给出"
                r" \(\langle q E'(q)\rangle=n\langle E\rangle=k_BT\)，"
                r"故平均值为 \(k_BT/n\)，与 \(\alpha\) 无关。"), line)
    if ("不可分辨" in line and re.search(r"全同粒子|泡利不相容|费米子", line + after[:350])
            and not re.search(r"交换对称|交换效应|反对称|[？?]", local)):
        line = _OVERLAP_ASSERTION.sub(
            "交换全同粒子的标签不改变物理状态，即使波包分离也不可分辨；波函数交叠程度影响交换效应的显著性", line)

    # Do not infer the tail of a general density solely from its exponential factor.
    if ("能量分布归一化" in line and "杂质原子" in before[-600:]
            and not re.search(r"前因子|假定|假设|纯指数|隧穿|[？?“”]",local)
            and _activation_math(before[-500:]).endswith(
                r"\[P(E>E_A)=\frac{\int_{E_A}^{\infty}n_EdE}{N}=A"+_ACTIVATION_FACTOR+r".\]")):
        line = line.replace(
            r"这里 \(A\) 为与能量分布归一化有关的常数。",
            r"上式将指数因子提出，前因子 \(A\) 还可依赖温度和势垒。"
            r"非负能量服从归一化纯指数分布时，\(A=1\)。")
        line = line.replace("该式表明越过势垒的概率随激活能增大而指数减小，随温度升高而指数增大",
                            "若前因子近似不变，越垒概率随激活能增大而指数减小，随温度升高而增大")
    if "概率" not in line or re.search(r"前因子|近似|假定|假设|常态密度|纯指数|势垒穿透|隧穿|[？?“”]", local):
        return line
    if "正比于" in line and "杂质原子" in before[-600:]:
        tail = _activation_math(before[-600:])
        integral = r"=\frac{\int_{E_A}^{\infty}n_EdE}{N}="
        if (tail.count(r"\[P(E>E_A)=") == 1 and integral in tail
                and not _CAUTION.search(tail) and r"\]" not in tail.split(r"\[P(E>E_A)=")[1][:-2]):
            for prefix, condition in (
                ("A", r"提出指数项后，前因子 \(A\) 可随温度和势垒变化。仅在 \(A\) 近似恒定时，"),
                ("", r"若非负能量服从归一化纯指数分布，上式最后一步成立。在此前提下，"),
            ):
                if tail.endswith(integral + prefix + _ACTIVATION_FACTOR + r".\]"):
                    line = re.sub(_START + r"这[一]?概率正比于(?=\s*\\\(e\^\{-E_A/)",
                                  lambda _: condition + "该概率才正比于", line)
    if "越过势垒的概率" in line:
        rate = _activation_math(after[:720])
        if (rate.startswith(r"\[P(E>E_A)=A" + _ACTIVATION_FACTOR + r",\]")
                and r"P(E>E_A)=f_0A" + _ACTIVATION_FACTOR in rate
                and "尝试频率" in rate and "杂质原子" in rate):
            line = re.sub(_START + r"前已(?:由能量分布)?得到越过势垒的概率(?=\}?\s*$)",
                          "若沿跳跃方向的尝试按平衡分布取样，且能量超过势垒即成功，"
                          "则可用能量达标的比例估计单次越垒概率", line)
    return line


def _finite_boson_mean(unit, zeros, n):
    """Reconcile a grouped sum only if both printed enumerations agree with the source."""
    k = len(zeros)
    flat = _compact(unit)
    seq = re.findall(r"\\\[([0-9,;]+(?:\\q?quad[0-9,;]+)*)\.\\\]", flat)
    if (len(seq) != 1 or re.findall(r"\d+", seq[0]) != list(map(str, zeros))
            or re.findall(r"(\d+)\\cdot\\frac1\{(\d+)\}", flat) != [(str(z), str(k)) for z in zeros]):
        return unit
    grouped = re.search(
        rf"\\bar\s*n_0=\\frac1\{{{k}\}}\\bigl\[\d+(?:(?:\\times|\+)\d+)*\\bigr\](\s*)"
        rf"=\\frac\{{[\d+]+\}}\{{{k}\}}=\\frac\{{(\d{{1,6}})\}}\{{{k}\}}=(\d{{1,3}}\.\d{{1,8}})\.", unit)
    if not grouped:
        return unit
    mean, old = Fraction(sum(zeros), k), Fraction(grouped[3])
    if mean == old or old*k != int(grouped[2]) or Fraction(str(float(mean))) != mean:
        return unit
    a, b = str(float(mean)), grouped[3]
    conflict = rf"课堂给出的结果为 \({a}\)，与逐项求和所得 \({b}\) 不一致，此处数值待核。"
    branch = (rf"按课堂数值 \(\bar n_0={a}\)，有 \(p(0)={a}/{n}\approx{float(mean/n):.3f}\)；"
              rf"按逐项求和所得 \(\bar n_0={b}\)，则为 \(p(0)={b}/{n}={float(old/n)}\)。")
    if unit.count(conflict) != 1 or unit.count(branch) != 1:
        return unit
    terms = [(c, z) for z, c in Counter(zeros).items() if z]
    products = "+".join(rf"{c}\times{z}" if c > 1 else str(z) for c,z in terms)
    sums = "+".join(str(c*z) for c,z in terms)
    result = (rf"\bar n_0=\frac1{{{k}}}\bigl[{products}\bigr]" + grouped[1]
              + rf"=\frac{{{sums}}}{{{k}}}=\frac{{{sum(zeros)}}}{{{k}}}={a}.")
    return (unit.replace(grouped[0], result)
            .replace(conflict, rf"逐项求和与分组计算一致，均为 \({a}\)。")
            .replace(branch, rf"因此 \(p(0)={a}/{n}\approx{float(mean/n):.3f}\)。"))


def _finite_spin_example(unit, n, e, k):
    if r"对费米子，每个能级最多允许 \(2\) 个粒子。" not in unit:
        return unit
    patterns = _spin_counts(n, e)
    if not patterns or len({row.count(0) for row in patterns}) != 1:
        return unit
    size, weight = len(patterns), sum(patterns.values())
    equal = Fraction(sum(row.count(1) for row in patterns), n*size)
    spin = Fraction(sum(row.count(1)*w for row,w in patterns.items()), n*weight)
    probability = rf"对能量为 \(E\) 的能级，课堂给出 \(p(E)\approx{float(equal):.3f}\)。"
    summary = (rf"对可分辨粒子，同一总能量下的微观状态数为 \({comb(n+e-1,n-1)}\)；"
               rf"不可分辨的玻色子为 \({k}\) 种；再要求泡利不相容的费米子为 \({size}\) 种。")
    if (equal == spin or unit.count(probability) != 1 or unit.count(summary) != 1
            or rf"占据方案只有 \({size}\) 种" not in unit):
        return unit
    return (unit.replace(probability,
                         rf"若这 \({size}\) 种能级占据方案等可能，则 \(p(E)={equal}\approx{float(equal):.3f}\)。"
                         r"若每级有两个等能自旋态且不限制总自旋投影，每种方案对应 \(\prod_i\binom{2}{n_i}\) 个微观态。"
                         rf"若这 \({weight}\) 个微观态等可能，则 \(p(E)={spin}\)，而 \(p(0)\) 不变。")
            .replace(summary, rf"同一总能量下，可分辨粒子的能量分配有 \({comb(n+e-1,n-1)}\) 种，"
                     rf"玻色子与费米子的能级占据方案分别有 \({k}\) 和 \({size}\) 种。"))


def _finite_probabilities(unit, totals):
    """Identify an adjacent recap by the complete level axis and all nonzero-level probabilities."""
    if "上述计数例子" not in unit or "玻色–爱因斯坦分布" not in unit:
        return unit
    axis = ",".join(map(str, range(len(totals))))
    series = re.search(r"课堂给出的各能级概率数值为：能量 \\\(" + axis +
                       r"\\\) 处依次为 \\\(([\d.,]+)\\\)。", unit)
    if not series:
        return unit
    values = series[1].split(",")
    if len(values) != len(totals) or not all(re.fullmatch(r"0\.\d{1,8}", x) for x in values):
        return unit
    probs = [Fraction(x, sum(totals)) for x in totals]
    if (abs(Fraction(values[0])-probs[0]) > Fraction(1,100)
            or any(abs(Fraction(x)-y) > Fraction(1,2000) for x,y in zip(values[1:], probs[1:]))):
        return unit
    exact = ",".join(map(str, totals))
    return unit.replace(series[0], rf"按上述玻色子等概率占据方案，能量 \(0,E,\ldots,{len(totals)-1}E\) "
                        rf"处的概率依次为 \(({exact})/{sum(totals)}\)。")


def _finite_example(tex, lecture):
    if not lecture or "每种方案等可能" not in tex or "占据方案" not in tex:
        return tex
    from occupation_validation import _counting_source
    source = _counting_source(lecture)
    if not source or not source[-1]:
        return tex
    n, e, rows, _, _, _ = source
    if not (2 <= n <= 9 and 2 <= e <= 9):
        return tex
    levels = [a for a in combinations_with_replacement(range(e+1), n) if sum(a) == e]
    if sorted(rows) != sorted(tuple(a.count(j) for j in range(e+1)) for a in levels):
        return tex
    zeros = sorted((r[0] for r in rows), reverse=True)
    units = re.split(r"(?m)(?=^\\(?:chapter|(?:sub)*section|paragraph)\*?\{|^\\end\{document\})", tex)
    unsafe = re.compile(r"%|\\(?:begin|end)\{(?:verbatim|lstlisting|minted)\}|极化|简并|磁场|自旋|反问|[？?]|不等权|变式")
    for i, unit in enumerate(units):
        if (_CAUTION.search(unit) or unsafe.search(unit)
                or rf"考虑 \({n}\) 个粒子分布在总能量为 \({e}E\) 的能级上，能级间隔为 \(E\)" not in unit
                or rf"占据方案共有 \({len(rows)}\) 种，每种方案等可能" not in unit
                or "对玻色子，每个能级上的粒子数没有限制" not in unit
                or rf"\sum_in_i={n},\qquad\sum_in_i\varepsilon_i={e}E" not in _compact(unit)):
            continue
        units[i] = _finite_spin_example(_finite_boson_mean(unit, zeros, n), n, e, len(rows))
        if i+1 < len(units) and units[i+1].startswith(r"\subsection{"):
            recap = units[i+1]
            if not unsafe.search(recap) and not _CAUTION.search(recap):
                units[i+1] = _finite_probabilities(recap, list(map(sum, zip(*rows))))
    return "".join(units)


def _entropy_conditions(tex):
    """Keep questions and timestamps intact. Constrain conclusions to their worked example."""
    if "负温度" not in tex and "熵增" not in tex:
        return tex
    units = re.split(r"(?m)(?=^\\(?:chapter|(?:sub)*section|paragraph)\*?\{|^\\end\{document\})", tex)
    for i, unit in enumerate(units):
        if (_CAUTION.search(unit) or re.search(r"(?m)^[ \t]*%(?!%FIG)|verbatim|lstlisting|minted|反问|下列说法",unit)):
            continue
        compact = _compact(unit)
        if ("粒子数反转" in unit and "能级必须有上限" in unit
                and r"\frac{N_1}{N_0}=e^{-\frac{2\varepsilon}{kT}}" in compact):
            unit = unit.replace("结果与前述一致：粒子数反转态相当于负温度状态。",
                                "在本例中，两能级系统内部达到统计平衡且粒子数反转时，温度为负。")
            unit = unit.replace("负温度只出现在粒子数反转的非稳定状态所对应的短暂平衡态中，条件非常特殊。",
                                "反转本身不足以保证温度有定义；与外界交换能量时，负温状态的寿命取决于耦合强弱。")
        if ("熵增加原理" in unit and "能量守恒" in unit and "温度随能量转移变化" in unit
                and r"\frac{dE_1}{dt}+\frac{dE_2}{dt}=0" in compact
                and r"\frac{dS}{dt}=\left(\frac1{T_1}-\frac1{T_2}\right)\frac{dE_1}{dt}>0" in compact
                and not re.search("负温|外界做功|持续非零|强制|逆向|反向传热|制冷",unit)):
            unit = unit.replace(r"设能量 \(\Delta E\) 从高温物体 1 转移到低温物体 2，则",
                                r"设两个正温物体仅交换热量，能量 \(\Delta E>0\) 从高温物体 1 转移到低温物体 2，则")
            unit = unit.replace("大于初态熵，故总熵不减，且在不平衡态向平衡态演化时严格增加。",
                                "不小于初态熵。沿途的熵变还须由热流方向判断。")
            unit = unit.replace("若温度随能量转移变化，总熵对时间的导数为",
                                "若两物体各自保持内部平衡，温度随换热变化，总熵对时间的导数为")
            unit = re.sub(r"(\\left\(\\frac1\{T_1\}-\\frac1\{T_2\}\\right\)\\frac\{dE_1\}\{dt\})>0\.",
                          r"\1\\ge 0.",unit)
            unit = unit.replace(r"温度定义为导数关系 \(1/T=dS/dE\)，才能符合温度高的地方向温度低的地方转移能量。",
                                r"当 \(T_1>T_2>0\) 且热量自发从 1 流向 2 时，\(dE_1/dt<0\)，故熵增率为正；"
                                "热平衡时净热流为零，等号成立。")
        if ("熵增" in unit and "聚合物" in unit and "多原子分子分解" in unit
                and r"\begin{enumerate}" in unit and r"\end{enumerate}" in unit):
            unit = re.sub(r"\\noindent\\textbf\{解：\}包括：(?=\}?\s*\\begin\{enumerate\}[^\n]*\n\\item 增加粒子数)",
                          r"\\noindent\\textbf{解：}以下情形在相应条件下可增加熵：",unit)
            unit = re.sub(r"(?m)^\\item (?:线性聚合物分子折叠|拉直的柔性聚合物链松弛到多种卷曲构象)；$",
                          r"\\item 拉直的柔性链松弛到多种卷曲构象时，聚合物构象熵可增大；"
                          "若折叠成少数特定构象，链的构象熵反而可减小，须另计环境熵；", unit)
            unit = unit.replace(r"\item 增加粒子能量；",r"\item 在正温区固定体积和粒子数，增加内能；")
            unit = unit.replace(r"\item 其他使系统更加无序、粒子更多、能量更多、分解更复杂、体积更大的操作。",
                                r"\item 其他使等概率可达微观态数增多的操作。")
            unit = re.sub(r"(\\noindent\\textbf\{解：\})上述操作都使系统更加无序："
                          r"(?:粒子数增多|能量增多|体积变大|分子分解|、){3,12}等，均导致熵增。",
                          r"\1应比较约束下可达的微观态数，不能只看粒子数或体积。"
                          r"由 \\((\\partial S/\\partial E)_{V,N}=1/T\\)，固定体积和粒子数时，"
                          "增加内能使正温体系熵增、负温体系熵减。",unit)
            if "哪一个更基本" in unit:
                unit = unit.replace("熵比温度更基本：先有熵，后有温度。",
                                    "按本课统计力学的推导，先由微观态数定义熵，再由熵对内能的偏导定义温度。")
            if "能否把熵" in unit:
                unit = unit.replace("热质说在历史上有过长期争论；若热具有质量，则需符合牛顿定律，可用牛顿定律去解热传导或热系统，这是一个开放问题。",
                                    "课堂借历史上的热质说提出这一类比，留作讨论。熵在不可逆过程中会产生，不能一般地当作守恒量。")
        units[i] = unit
    return "".join(units)


def repair(tex: str, lecture=None) -> str:
    """Limit each check to the same subsection. Preserve timestamps and line numbers."""
    lines = _speed_moment_steps(_finite_example(_entropy_conditions(tex), lecture)).splitlines(keepends=True)
    out = []
    section = 0
    previous = 0
    verbatim = False
    for i, line in enumerate(lines):
        if _BOUNDARY.match(line.lstrip()):
            previous = section
            section = i
        if re.search(r"\\begin\{(?:verbatim|lstlisting|minted)\}", line):
            verbatim = True
        if verbatim:
            if re.search(r"\\end\{(?:verbatim|lstlisting|minted)\}", line):
                verbatim = False
                section = i + 1
            out.append(line)
            continue
        if ("微观态" in line or "拟合" in line) and not (
                "%" in line or _CAUTION.search(line) or re.search(r'[“「]|\\(?:verb|label|caption)\b', line)):
            if "能级" in line and "蓝色圆点" in line:
                line = line.replace("{能级示意图中，纵轴", "{课堂投影的能级示意图中，纵轴")
            if "图中横轴为能量" in line and "红色曲线" in line and "f_{MB}" in line:
                line = line.replace("{图中横轴为能量", "{课堂投影的拟合图中横轴为能量")
            if "能级分布示意" in line and "微观态数" in line:
                line = line.replace("图中给出若干能级分布示意，每个分布下方标注其微观态数",
                                    "课堂投影列出若干能级分布，并标注各自对应的微观态数")
        if ("归一化概率分布图" in line and "硬币" in "".join(lines[max(section,i-8):i])
                and "相对峰宽" in "".join(out[-8:]) and r"\label{fig:" in line):
            line = line.replace("曲线在 $N/2$ 处变窄", "正面占比的分布在 $1/2$ 附近变窄")
        if (not re.search(r"动能|风柔|多原子|振动|峰宽变窄|最概然|质点|抛物线近似|忽略自旋|计入自旋|对应概率|改变幂次|不可分辨|正比于|越过势垒的概率|能量分布归一化|^\s*\\approx|法拉第|于是|因此|可得|得到", line)
                or "%" in line or r"\verb" in line or _CAUTION.search(line)
                or re.search(r"[“「].*(?:最概然|风柔|质点|理想气体内能|抛物线近似|忽略自旋|对应概率).*[”」]", line)):
            out.append(line)
            continue
        before = "".join(s for s in lines[max(section, i-45):i] if "%" not in s)[-1800:]
        after = _BOUNDARY.split("".join(s for s in lines[i+1:i+29] if "%" not in s), 1)[0][:1300]
        if not (_CAUTION.search(before[-240:]) or _CAUTION.search(after[:60])):
            if i>0 and "%" not in lines[i-1]:
                line = _barometric_result(line,before)
            line = _qualify_examples(line, before)
            line = _classical_heat(line, before, after)
            line = _gas(line, before, after)
            line = _statistics(line, before)
            line = _thermal_scope(line, before, after)
            if not re.search(r"\\(?:caption|includegraphics|label)\b|自旋极化|塞曼|磁场",line):
                line = line.replace(
                    r"对任意势能曲线 \(V(x)\)，在极小值 \(x_0\) 附近可作抛物线近似，从而把势能写成平方项形式。",
                    r"若势能 \(V(x)\) 在极小点 \(x_0\) 附近二阶连续可导且 \(V''(x_0)>0\)，"
                    r"则可作抛物线近似：\(V(x)\approx V(x_0)+\tfrac12 V''(x_0)(x-x_0)^2\)。")
                line = line.replace(
                    r"势能曲线 \(V(x)\) 在 \(x_0\) 处有极小值；在极小值附近可作平方项近似（抛物线近似），从而应用能量均分定理。",
                    r"设势能 \(V(x)\) 在极小点 \(x_0\) 附近二阶连续可导。若 \(V''(x_0)>0\)，"
                    r"则小振幅下可作抛物线近似，经典热平衡时可对该平方项应用能量均分定理。"
                    r"若二阶导数为零（如 \(V=x^4\) 在原点），须检查更高阶项。")
                if "泡利不相容" in before+line:
                    if not re.search(r"[“「]|简并", line):
                        line = line.replace(
                            r"若只计能量而计入自旋，则对给定能量 \(E\)，最多可有 \(2\) 个粒子占据，分别对应自旋向上与自旋向下。",
                            r"若能量 \(E\) 只对应一个空间轨道，且仅有自旋向上、向下两个等能单粒子态，则该能级最多容纳两个费米子。")
                    line = line.replace(
                        r"若只计能量而忽略自旋，则一个能量 \(E\) 上最多有 \(2\) 个粒子，分别取自旋向上与自旋向下两个单粒子态。",
                        r"若能量 \(E\) 只对应一个空间轨道，且仅有自旋向上、向下两个等能单粒子态，则该能级最多容纳两个费米子。")
                if "对应概率" in line and i-previous<=90:
                    line = _spin_probability(line,"".join(lines[previous:i]))
        out.append(line)
    return "".join(out)


def repair_sampling(tex, lecture):
    """Restore a spoken sampling qualification and check fully substituted RMS speeds."""
    from decimal import Decimal, localcontext

    if "少数" not in tex and "方均根速率" not in tex:
        return tex

    def spoken_sampling(stamp):
        if not lecture or not re.fullmatch(r"(?:\d{1,3}:)?\d{1,2}:\d{2}", stamp):
            return False
        t = sum(int(x)*60**i for i,x in enumerate(reversed(stamp.split(":"))))
        try:
            rows = json.loads((Path(lecture)/"asr.json").read_bytes())["segments"]
            nearby = "".join(r["text"] for r in rows if abs(float(r["start"])-t) <= 90)
        except (OSError, KeyError, ValueError, TypeError, OverflowError):
            return False
        return bool(re.search(r"(?:少数|几个)分子.{0,36}温度.{0,70}时间.{0,12}平均.{0,24}"
                              r"(?:长|久).{0,70}(?:也可以|也能).{0,10}温度", nearby)
                    and not re.search(r"(?:不能|不可能|不能够).{0,8}(?:时间平均|得到温度)", nearby))

    def sample(answer):
        if not spoken_sampling(answer["stamp"]):
            return answer[0]
        return (answer["head"] + "仅凭少数分子的瞬时速度，不能可靠地确定宏观温度。"
                + answer["next"] + "若系统处于稳定平衡，且时间采样能代表平衡分布，也可以用足够长的时间平均估计温度。}")

    # Require the actual numerical substitution, SI units, independently declared
    # molar mass and the nearest matching temperature. Never infer an intended gas.
    speed = re.compile(
        r"\\sqrt\{\\frac\{3\\times(?P<R>8\.31[0-9]{0,5})\\times(?P<T>\d{1,4}(?:\.\d{1,3})?)\}"
        r"\{(?P<mass>\d{1,3}(?:\.\d{1,4})?\\times10\^\{-3\})\}\}"
        r"(?P<eq>\s*=\s*)(?P<val>[1-9]\.\d{1,4})\\times10\^\{(?P<power>[1-4])\}"
        r"(?=\\,\\mathrm\{m/s\}[.,]?\s*\\\])")

    def checked_value(m):
        before = m.string[:m.start()]
        temperatures = re.findall(r"T=(\d+(?:\.\d+)?)\\,\\mathrm\{K\}",before)
        masses = re.findall(r"M=([^{}\s]+\\times10\^\{-3\})\\,\\mathrm\{kg/mol\}",before)
        if (not temperatures or temperatures[-1] != m["T"] or masses != [m["mass"]]
                or r"\sqrt{\frac{3RT}{M}}" not in before
                or r"\sqrt{\overline{v^2}}" not in before[-150:]):
            return m[0]
        mass = Decimal(m["mass"].split("\\")[0])/1000
        temp = Decimal(m["T"])
        if not mass or not temp:
            return m[0]
        with localcontext() as ctx:
            ctx.prec = 32
            value = (3*Decimal(m["R"])*temp/mass).sqrt().scaleb(-int(m["power"]))
            rounded = value.quantize(Decimal(m["val"]))
        if not 1 <= rounded < 10 or rounded == Decimal(m["val"]):
            return m[0]
        start, end = m.span("val")
        return m.string[m.start():start] + str(rounded) + m.string[end:m.end()]

    units = re.split(r"(?m)(?=^\\(?:chapter|(?:sub)*section|paragraph)\*?\{|^\\end\{document\})",tex)
    for i, unit in enumerate(units):
        if (_CAUTION.search(unit) or re.search(r"(?m)^[ \t]*%(?!%| packets:)|verbatim|lstlisting|minted|引述|反问",unit)):
            continue
        if ("真空" in unit and "分子" in unit and "温度" in unit and "时间平均" not in unit):
            unit = re.sub(
                r"(?P<head>\\tsmarkcopy\{(?P<stamp>[\d:]+)\}\{)"
                r"对(?:个别|单个)分子或少数(?:几个)?分子，说它有温度是没有意义的。"
                r"(?P<next>\}\\tsmarkcopy\{[\d:]+\}\{)"
                r"只有当分子数足够多时，统计平均值才有确定意义，涨落才相对较小。}", sample, unit)
            if "时间采样能代表平衡分布" in unit:
                unit = re.sub(r"\}\{没有。\}(?=\\tsmarkcopy\{[\d:]+\}\{温度是大量气体分子热运动的集体表现)",
                              "}{不能仅据瞬时状态判断。}",unit,count=1)
        if "方均根速率" in unit and "摩尔质量" in unit and unit.count(r"\begin{example}") <= 1:
            unit = speed.sub(checked_value,unit)
        units[i] = unit
    return "".join(units)


def repair_forces(tex: str, lecture) -> str:
    """Keep pair-force components distinct and recover explicit thermal lecture evidence."""
    if "先增后减" in tex:
        units = re.split(r"(?m)(?=^\\(?:sub)*section\*?\{)", tex)
        for i, unit in enumerate(units):
            if (all(term in unit for term in ("分子间", "斥力", "合力", "极小值"))
                    and re.search(r"伦纳德[-– ]?琼斯势|Lennard[-– ]Jones|LJ\s*势", unit, re.I)
                    and not _CAUTION.search(unit) and not re.search(r"反常|非单调|屏蔽|振荡|verbatim", unit)):
                units[i] = re.sub(
                    r"(引力\s*(?:\\\(F_?\{?2\}?\\\)|\$F_?\{?2\}?\$)?\s*(?:位于第四象限，)?其?绝对值随\s*"
                    r"(?:\\\(r\\\)|\$r\$|距离)\s*增大(?:而)?)先增后减(?=并趋于零[；，。])",
                    r"\1单调减小", unit)
        tex = "".join(units)
    if not lecture or r"\tsmarkcopy{" not in tex:
        return tex
    try:
        source = json.loads((Path(lecture) / "fuse.json").read_bytes())
    except (OSError, TypeError, ValueError):
        return tex
    if not isinstance(source, dict) or not isinstance(source.get("sections"), list):
        return tex
    boards, speech = {}, []
    for section in source["sections"]:
        if not isinstance(section, dict) or not isinstance(section.get("blocks"), list):
            continue
        for b in section["blocks"]:
            if not isinstance(b, dict) or not isinstance(b.get("text"), str):
                continue
            if (b.get("kind") == "text" and str(b.get("src")).startswith("ocr:")
                    and isinstance(b.get("board"), str) and b["board"]):
                boards.setdefault(b["board"], []).append(b)
            elif b.get("kind") == "speech" and type(b.get("t")) in (int, float) and 0 <= b["t"] < 86400:
                speech.append((b["t"], b["text"]))

    def stamp(second):
        h, rem = divmod(int(second), 3600)
        return (f"{h}:" if h else "") + f"{rem//60:02}:{rem%60:02}"

    def elapsed(clock):
        return sum(int(q)*60**i for i,q in enumerate(reversed(clock.split(":"))))

    if "体积热容" not in tex and "热容" in tex:
        # Only recover a paired order-of-magnitude comparison, never treat
        # isolated or homophonous ASR numerals as a trustworthy exponent.
        scale = r"(?:乘[以的]?|×)(?:十的六次方|10\^?6|是六十方)"
        for t, phrase in speech:
            if "体积热容" not in phrase:
                continue
            window = "".join(s for u, s in speech if t-15 <= u <= t+35)
            if (not re.search(r"致密|dense", window, re.I)
                    or not re.search(r"体积热容.{0,14}(?:二|2)" + scale, window)
                    or not re.search(r"水.{0,18}(?:四点二|4\.2)" + scale, window)
                    or not re.search(r"立方|m³|m\^3", window)
                    or re.search(r"不对|纠正|应该改|不是|说错", window)):
                continue
            for m in re.finditer(r"(?m)^\\tsmarkcopy\{(\d{2,3}:\d\d|\d{1,2}:\d\d:\d\d)\}\{热容[^\n]*", tex):
                seconds = elapsed(m[1])
                if not t < seconds < t+120:
                    continue
                pre = tex[:m.start()]
                prev = re.findall(r"\\tsmarkcopy\{(\d{1,3}:\d\d(?::\d\d)?)\}", pre)
                if prev and elapsed(prev[-1]) >= t:
                    continue
                note = (r"许多致密材料的体积热容约为 \(2\times10^6\,\mathrm{J/(m^3\cdot K)}\)，"
                        r"水的体积热容约为 \(4.2\times10^6\,\mathrm{J/(m^3\cdot K)}\)。")
                if re.search(r"水.{0,24}热容.{0,14}氢键", window):
                    note += "水较高的热容与氢键有关。"
                tex = pre + rf"\tsmarkcopy{{{stamp(t)}}}{{{note}}}" + "\n\n" + tex[m.start():]
                break
            if "体积热容" in tex:
                break

    # A standalone exercise on its own slide may lose its bullet during OCR.
    # A worked example with the same number is not an assignment.
    end = re.search(r"(?m)^\\end\{document\}\s*\Z", tex)
    if end and "作业" not in tex:
        refs = []
        for blocks in boards.values():
            content = "\n".join(b["text"].strip() for b in blocks)
            match = re.fullmatch(r"(?:课后|本次)?作业[：:]?\s+[•·●\-]?\s*([1-9]\d?)\s*[-–－]\s*([1-9]\d{0,2})(?:\n\d{1,3})?", content)
            t = blocks[0].get("t")
            if match and type(t) in (int, float) and 0 <= t < 86400:
                refs.append((stamp(t), "-".join(match.groups()), blocks[0]["board"]))
        if len(refs) == 1:
            when, ref, image = refs[0]
            # A short-lived slide may be visible only at the actual capture
            # timestamp, not at the interpolated OCR line timestamp.
            try:
                meta = json.loads((Path(lecture) / "boards.json").read_bytes())
            except (OSError, TypeError, ValueError):
                meta = {}
            if isinstance(meta, dict) and isinstance(meta.get("boards"), list):
                for item in meta["boards"]:
                    if isinstance(item, dict) and item.get("image") == image:
                        captured = item.get("t_picked")
                        if type(captured) in (int, float) and 0 <= captured < 86400:
                            when = stamp(captured)
                        break
            pos = end.start()
            # Prefer a standalone paragraph immediately before the next topical heading.
            for m in re.finditer(r"(?m)^\\(?:sub)*section\*?\{[^{}\n]+\}\s*\n(?=\\tsmarkcopy\{(\d{1,3}:\d\d(?::\d\d)?)\})", tex):
                if 0 < elapsed(m[1])-elapsed(when) < 150:
                    prev = re.findall(r"\\tsmarkcopy\{(\d{1,3}:\d\d(?::\d\d)?)\}", tex[:m.start()])
                    if prev and elapsed(prev[-1]) <= elapsed(when):
                        pos = m.start()
                        break
            tex = tex[:pos] + rf"\tsmarkcopy{{{when}}}{{课件所列作业题号：{ref}。}}" + "\n\n" + tex[pos:]
    return tex


def _recover_gas_temperature(tex, lecture):
    """Recover a missing leading subquestion only from a complete local OCR prompt."""
    if not lecture or "求氮气分子" not in tex or "方均根速率" not in tex:
        return tex
    try:
        rows = json.loads((Path(lecture)/"ocr.json").read_bytes()).get("lines", [])
    except (OSError, ValueError, AttributeError):
        return tex
    if not isinstance(rows, list):
        return tex
    prompts = set()
    for row in rows:
        source = str(row.get("text", "")) if isinstance(row,dict) else ""
        if not re.search(r"求氮气分子的?平均平动动能和方均根速率", source):
            continue
        temps = re.findall(r"t=(-?\d{1,3})\^\\circ\\mathrm\{C\}",re.sub(r"\\[, ]|\s","",source))
        if len(temps)==3 and len(set(temps))==3:
            prompts.add(tuple(map(int,temps)))
    if len(prompts)!=1:
        return tex
    first, second, third = prompts.pop()
    section = re.compile(
        r"\\begin\{example\}\s*求氮气分子在下列温度下的平均平动动能和方均根速率：\s*"
        r"\\begin\{enumerate\}\s*(?P<questions>[^%]{1,160}?)\\end\{enumerate\}"
        r"(?P<constants>[^%]{1,180}?)\\end\{example\}\s*"
        r"\\tsmarkcopy\{[\d:]+\}\{\\noindent\\textbf\{解：\}\}\s*"
        r"\\begin\{enumerate\}\s*(?P<answers>[^%]{1,1200}?)\\end\{enumerate\}")
    matches = list(section.finditer(tex))
    if len(matches)!=1 or not 100 <= first+273 <= 1000:
        return tex
    hit = matches[0]
    constants = _compact(hit["constants"])
    if not (r"M=28\times10^{-3}" in constants and r"\mathrm{kg/mol}" in constants
            and re.search(r"R=8\.31(?!\d)",constants) and r"1.38\times10^{-23}" in hit["answers"]):
        return tex
    if hit["questions"].count(r"\item")!=2 or hit["answers"].count(r"\item")!=2:
        return tex
    temperatures = re.findall(r"\\item 温度 \\\(t=(-?\d+)\\,\^\\circ\\mathrm C\\\)",hit["questions"])
    kelvins = re.findall(r"\\item \\\(T=(\d+)\\ \\mathrm K\\\)",hit["answers"])
    if list(map(int,temperatures))!=[second,third] or list(map(int,kelvins))!=[second+273,third+273]:
        return tex
    T = first+273
    mantissa, exponent = f"{1.5*1.38e-23*T:.2e}".split("e")
    speed = (3*8.31*T/.028)**.5
    question = rf"\item 温度 \(t={first}\,^\circ\mathrm C\)；"
    answer = (rf"\item \(T={T}\ \mathrm K\)，"
              rf"\(\overline{{\varepsilon}}_k=\frac{{3}}{{2}}kT\approx{mantissa}\times10^{{{int(exponent)}}}\ \mathrm J\)，"
              rf"\(v_{{\mathrm{{rms}}}}=\sqrt{{3RT/M}}\approx{speed:.0f}\ \mathrm{{m/s}}\)。")
    newline = "\r\n" if "\r\n" in tex else "\n"
    q, ans = hit.start("questions"), hit.start("answers")
    return tex[:q]+question+newline+tex[q:ans]+answer+newline+tex[ans:]


def _repeat_transport_pair(tex):
    """Keep earlier time-linked derivations when chapter overlap repeats both PDEs."""
    if "传热方程" not in tex or r"\begin{verbatim" in tex:
        return tex
    display = re.compile(r"(?m)^\\\[\n((?:[a-zA-Z0-9\\_,.{}^ +*/()=-]{1,160}\n){1,6})\\\]")
    matches = list(display.finditer(tex))
    for i in reversed(range(3,len(matches)-1)):
        a,b,friction,c,d = matches[i-3:i+2]
        if (c[1]!=a[1] or d[1]!=b[1] or d.end()-a.start()>2000 or
                r"C\frac{\partial T}{\partial t}" not in c[1] or
                r"\frac{\partial C}{\partial t}" not in d[1] or
                r"\kappa" not in c[1] or "=D" not in d[1] or
                not re.fullmatch(r"\s+",tex[friction.end():c.start()]) or
                not re.fullmatch(r"\s+",tex[c.end():d.start()])):
            continue
        bridge = tex[b.end():friction.start()]
        if (bridge.count(r"\section{")!=1 or "摩擦、传热与扩散" not in bridge or
                r"\vec{x}" not in friction[1] or not bridge.endswith("：}\n") or
                re.search(r"\\(?:label|tag|begin|end|def|input|write)|反例|错误|更正",bridge)):
            continue
        anchors = re.findall(r"\\tsmarkcopy\{([\d:]+)\}",bridge)
        if len(anchors)>=2 and len(set(anchors))==1:
            tex = (tex[:c.start()]+"传热和扩散方程见前节。\n"+tex[d.end():].lstrip("\n"))
    return tex


def _cycle_explanations(tex):
    """Short derivations from the local definitions, without inventing lecture timestamps."""
    units = re.split(r"(?=^\\(?:sub)*section\{)",tex,flags=re.M)
    for i,part in enumerate(units):
        if not part.startswith(r"\subsection{") or _CAUTION.search(part) or r"\begin{verbatim}" in part:
            continue
        note = ""
        if (part.startswith(r"\subsection{广延量与强度量}") and "密度是强度量" in part
                and "两份" not in part and "加倍" not in part):
            note = r"例如，合并两份等量、同温同压的同种平衡气体，忽略界面效应，体积、熵与内能加倍，温度、压强和密度不变。"
        elif (part.startswith(r"\subsection{准静态过程与状态图}") and "弛豫" in part
              and "砝码" not in part):
            note = "例如，逐粒移去活塞上的小砝码，每次等气体弛豫后再继续，可逼近准静态膨胀；一次卸去全部负载则不满足这一条件。"
        elif ("绝热线、等温线" in part.partition("\n")[0] and "等温线满足" in part
              and r"pV=\text{常量}" in part and r"Q=\Delta E+A" in tex and r"\ln" not in part):
            note = (r"一定量理想气体沿等温线准静态膨胀，仅有体积功时，\(\Delta E=0\)，故" "\n"
                    r"\[ Q=A=\int_{V_1}^{V_2}p\,\mathrm dV"
                    r"=\frac{m}{M}RT\ln\frac{V_2}{V_1}. \]")
        if note and note not in part and r"\end{document}" not in part:
            units[i] = part.rstrip()+"\n\n"+note+"\n\n"
    return "".join(units)


def _heat_flow_language(line):
    """Make reservoir conventions explicit only when the transfers are specified."""
    if re.search(r"原文|原话|引述|引文|举错|误区|辨析|判断|反例|错误|[？?“”]|\\verb",line):
        return line
    if "温度" in line and "传导" in line and "高温" in line:
        line = re.sub(
            r"历史上曾用\s*\\\(1/T\\\)\s*的形式定义温度，目的是使热量从高温处流向低温处、"
            r"温度传导的方向与温度高低一致。",
            lambda _: r"在正温区，热量自发地从高温物体传向低温物体。若用逆温 \(1/T\) 表示，"
                      r"同一热流便是从逆温较小处流向逆温较大处。",line)
    if "热电联产" in line and "供暖" in line and "利用率" not in line:
        line = re.sub(r"(热电联产(?:装置利用余热供暖)?，)(?:效率|甚至)?(?=(?:能达|可达))",
                      r"\1计入有效供热后的总能量利用率",line)
    if all(k in line for k in (r"无功冷机",r"将热量 \(Q\) 从低温热源",r"传向高温热源",
                               r"对外做功 \(A\)",r"\(Q_1=Q\)",r"放出热量 \(Q_2=Q_1-A\)")):
        line = line.replace(r"低温热源净放出热量 \(Q-Q_2=Q-(Q_1-A)=A\)",
                            r"低温热源向冷机放出 \(Q\)，从热机收回 \(Q_2\)，"
                            r"其净吸热为 \(Q_2-Q=(Q_1-A)-Q=-A\)，即净放热 \(A\)")
    return line


def _efficiency_percentage(line, lead):
    """Recompute an explicit numerical Carnot substitution, keeping the stated inputs."""
    if "卡诺效率" not in lead or _CAUTION.search(lead) or any(s in lead for s in ("原文","引述","？","“")):
        return line
    match = re.fullmatch(
        r"(\s*\\eta(?:_(?:c|C|\{[cC]\}))?\s*=\s*1\s*-\s*\\[dt]?frac"
        r"\{([1-9]\d{0,5})\}\{([1-9]\d{0,5})\}\s*\\approx\s*)"
        r"(\d{1,3}(?:\.\d{1,3})?)(\s*\\%[.,，。]?\s*)",line)
    if not match:
        return line
    cold,hot = int(match[2]),int(match[3])
    if cold>=hot:
        return line
    actual = Fraction(100*(hot-cold),hot)
    places = len(match[4].partition(".")[2])
    if abs(actual-Fraction(match[4])) <= Fraction(1,2*10**places):
        return line
    return match[1]+f"{float(actual):.{max(1,places)}f}"+match[5]


def repair_basics(tex, lecture=None):
    """Qualify physical definitions without editing quotations or independent formulas."""
    out = []
    protected = False
    if r"A=Q_1-Q_2" in tex and "热机示意图" in tex:
        tex = re.sub(r"(?m)^(\\\\\[2pt\]\{\\small\\textbf\{图 \d+\}\\quad PPT：热机示意图：)"
                     r"热量 \$Q_1\$ 从高温热源流向低温热源，对外做功 \$A\$。",
                     lambda m:m[1]+"从高温热源吸热 $Q_1$，向低温热源放热 $Q_2$，对外做功 $A$。",tex)
    tex = re.sub(r"(由包含微观状态数[多少]的宏观状态向包含微观状态数[多少]的宏观状态进行)，即\1。",r"\1。",tex)
    tex = _repeat_transport_pair(tex)
    tex = _cycle_explanations(tex)
    lines = tex.splitlines(keepends=True)
    for pos,line in enumerate(lines):
        if re.search(r"\\begin\{(?:verbatim|lstlisting|minted|quote|quotation)\}",line):
            protected = True
        if not protected and not line.lstrip().startswith("%"):
            line = _heat_flow_language(line)
        if (not protected and pos>=2 and pos+1<len(lines) and lines[pos-1].strip()==r"\["
                and lines[pos+1].strip()==r"\]" and r"\%" in line):
            line = _efficiency_percentage(line,lines[pos-2])
        if not protected and not (_CAUTION.search(line) or re.search(r"[%?？“”]|\\verb|原文|引述",line)):
            if "单位间隔内的概率" in line:
                line = re.sub(r"(概率密度(?:表示|描述))单位间隔内的概率",
                              r"\1概率对区间长度的局部变化率",line)
                line = line.replace(r"\(\rho(x)\) 表示随机变量取值在 \(x\) 附近单位间隔内的概率",
                                    r"\(\rho(x)\) 表示 \(x\) 处累积分布函数的导数（在可导处）")
            if ("按平动、转动、振动自由度分别记为" in line
                    and re.match(r"\s*\\\[\s*E=\\frac\{1\}\{2\}RT\(t\+r\+2s\)","".join(lines[pos+1:pos+4]))):
                line = line.replace("按平动、转动、振动自由度分别记为",
                                    "对一摩尔理想气体，将平动、转动、振动自由度分别记为")
            if "质心" in line and "欧拉角" in line and "姿态" in line:
                line = re.sub(
                    r"\\\(\\theta\\\)\s*为\s*\\\(OC\\\)\s*与[^。{}]{1,65}夹角，"
                    r"\\\(\\varphi\\\)\s*为\s*\\\(OC\\\)\s*在[^。{}]{1,80}夹角，"
                    r"\\\(\\psi\\\)\s*为绕质心轴的转角。",
                    lambda _: r"前两个角给出随体轴的方向，第三个角表示绕该轴的转动。"
                    r"质心的位置矢量 \(OC\) 不能确定刚体的姿态。",line)
            if "理想气体内能" in line and "平均动能的总和" in line and "振动" not in line:
                line = re.sub(
                    _START + r"理想气体内能是气体中所有分子的平均动能的总和。",
                    "理想气体忽略分子间相互作用势能。刚性分子模型中内能为各分子平均动能之和，"
                    "计入振动时还需加上分子内的平均振动势能。",line)
            if "理想气体" in line and ("振动" in line or "平均动能的总和" in line):
                line = re.sub(_START + r"气体的内能是气体中所有分子的热运动动能和分子间相互作用势能的总和。",
                              "气体的内能包括分子热运动动能、分子内势能和分子间相互作用势能。",line)
            if "事件" in line and "互斥" not in line:
                line = re.sub(_START + r"(?:且)?所有可能发生的事件的概率总和等于\s*\\\(1\\\)。",
                              "以下取两两互斥且并集为整个样本空间的一组事件，其概率之和为 1。",line)
        out.append(line)
        if re.search(r"\\end\{(?:verbatim|lstlisting|minted|quote|quotation)\}",line):
            protected = False
    return _recover_gas_temperature("".join(out), lecture)


def _history_slide(lecture):
    if not lecture:
        return False
    try:
        src = json.loads((Path(lecture) / "fuse.json").read_bytes())
    except (OSError, TypeError, ValueError):
        return False
    if not isinstance(src, dict) or not isinstance(src.get("sections"), list):
        return False
    for sec in src["sections"]:
        if not isinstance(sec, dict) or not isinstance(sec.get("blocks"), list):
            continue
        boards = {}
        for b in sec["blocks"]:
            if (isinstance(b, dict) and str(b.get("src")).startswith("ocr:")
                    and isinstance(b.get("board"), str) and b["board"] and isinstance(b.get("text"), str)):
                boards.setdefault(b["board"], []).append(b["text"])
        for lines in boards.values():
            compact = _compact("".join(lines))
            if (all(x in compact for x in ("历史上的科研发展顺序", "逻辑顺序", "先推导出能量分布",
                                           "再推论得到速度和速率分布", "mv^2", "E=E_k+E_p"))
                    and not _CAUTION.search(compact)):
                return True
    return False


def _canonical_context(tex, lecture):
    """Use the explicit formula and its own scale, never replace a coefficient in isolation."""
    vp = r"v_(?:p|\{(?:\\mathrm\s*)?p\})"
    space = r"(?:\s|\\,)*"
    ratio = re.compile(
        r"\\sqrt\{\\[dt]?frac\s*(?:4\s*\\pi|\{4\}\s*\{\\pi\}|32|\{3\}\s*\{2\})\}"
        + space + rf"(?P<unit>{vp})\s*\\approx\s*(?P<n>[0-9]\.[0-9]{{2,4}})"
        + space + r"(?P=unit)(?=\s*(?:[,.;，。]|\\(?:qquad|quad|\]|\))|$))", re.M
    )
    history = re.compile(
        r"历史上的科研发展顺序为：先由\s*(\\\(E_k=\\[dt]?frac12mv\^2\\\))\s*得到动能，"
        r"再拓展为\s*(\\\(E=E_k\+E_p\\\))，最后到速度分布。"
    )
    limits = re.compile(r"(?<=这两个条件，)平均粒子数分布与概率分布即由此确定。")
    norm = re.compile(r"在温度固定时，粒子数增多只改变归一化常数，不改变负指数曲线的形状")
    interval = re.compile(r"只有有限区间才有非零概率。")
    edits = []
    for pattern in (ratio, history, limits, norm, interval):
        for m in pattern.finditer(tex):
            before = _BOUNDARY.split(tex[max(0, m.start()-900):m.start()])[-1]
            after = _BOUNDARY.split(tex[m.end():m.end()+120])[0]
            if (_CAUTION.search(before[-100:] + after) or "%" in before.rsplit("\n", 1)[-1]
                    or re.search(r"判断|有误|质疑|正确吗|对吗|原文|错误", before[-100:] + after)):
                continue
            if pattern is ratio:
                if "速率" not in before and "基准" not in before:
                    continue
                value = (4/pi if r"\pi" in m[0] else 3/2)**0.5
                if abs(value-float(m["n"])) > 0.01:
                    edits.append((*m.span("n"), f"{value:.3f}"))
                continue
            if pattern is interval:
                if ("单点" not in before[-90:] or "概率为零" not in before[-50:]
                        or "速率" not in before or "f(v)" not in before):
                    continue
                replacement = "区间概率由速率密度在该区间上的积分给出，无界区间也可有非零概率。"
            elif pattern is history:
                if "逻辑顺序" not in after or not _history_slide(lecture):
                    continue
                replacement = (f"课件按科研发展顺序，先由速度分布中的 {m[1]} 识别动能，"
                               f"再推广到总能量 {m[2]}。")
            elif pattern is limits:
                source = _compact(before)
                if not all(x in source for x in (r"N=\sum_iN_i", r"E=\sum_i\varepsilon_iN_i", "能级")):
                    continue
                replacement = "平均粒子数分布与概率分布还取决于各种允许情形的统计权重。"
            else:
                if not all(x in before for x in ("概率", "拟合", "归一化常数", "可分辨粒子")):
                    continue
                replacement = ("在经典独立粒子模型中，固定温度和能级时，单粒子概率的归一化常数与粒子数无关，"
                               "各能级的平均占据数则与总粒子数成正比")
            edits.append((*m.span(), replacement))
    for start, end, replacement in sorted(edits, reverse=True):
        tex = tex[:start] + replacement + tex[end:]
    return tex


def repair_canonical(tex: str, lecture=None) -> str:
    """Distinguish per-state weights and per-particle marginals from aggregate events."""
    tex = _canonical_context(tex, lecture)
    if "状态区间" not in tex and "被粒子占据" not in tex:
        return tex
    energy = r"\\(?:var)?epsilon"
    weight = re.compile(
        _START + r"(?:在温度为\s*\\\(T\\\)\s*的平衡态下，)?经典正则系综的粒子按微观状态"
        r"(?:（如速度、位置）)?的分布，(?:即)?在某一?状态区间(?:内)?的粒子数"
        rf"(?:与该状态区间内一个粒子的能量\s*\\\(({energy})\\\)\s*有关，且)?与\s*"
        rf"(?P<factor>\\\(e\^\{{-(?P<var>{energy})/(?:\(kT\)|kT)\}}\\\))\s*成正比。", re.M
    )
    occupied = re.compile(
        _START + r"对某(?:一|个)?粒子而言，具有能量值?\s*"
        rf"(?P<level>\\\({energy}_i\\\))\s*的概率，或(?:者说)?该(?:能量（能级）|能级)"
        r"被粒子占据(?:（填充）)?的概率为(?=\}?\s*\\\[\s*[pP]_i\s*=\s*"
        r"\\[dt]?frac\{\\(?:bar|overline)\{[nN]_i\}\}\{N\}\s*[,，.。]?\s*\\\])", re.M
    )

    def correct(m):
        prev = tex[max(0, m.start()-180):m.start()]
        following = _BOUNDARY.split(tex[m.end():m.end()+140], 1)[0]
        if (_CAUTION.search(prev + following) or
                re.search(r"质疑|误说|反驳|是否|假设|判断|说法|举例说明|\\begin\{(?:verbatim|question)\}", prev) or
                re.search(r"对吗|正确吗|[？?]|不对|有误", following) or
                "%" in prev.rsplit("\n", 1)[-1]):
            return m[0]
        if m.re is weight:
            if m[1] and m[1] != m["var"]:
                return m[0]
            return (f"经典正则系综中，单粒子在相空间中的概率密度与 {m['factor']} 成正比。"
                    "求某一区间的平均粒子数需对该区间积分并乘以总粒子数。按能量分组时还要计入态密度。")
        return ("能级上至少有一个粒子的概率与单粒子的能量概率一般不同。"
                f"随机选取一个粒子，其能量为 {m['level']} 的概率为")

    # Match against the same source to keep the local caution checks independent.
    edits = [(m.start(), m.end(), correct(m)) for pattern in (weight, occupied)
             for m in pattern.finditer(tex)]
    for start, end, replacement in sorted(edits, reverse=True):
        tex = tex[:start] + replacement + tex[end:]
    return tex
