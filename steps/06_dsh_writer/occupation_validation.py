"""Verify occupation counts and qualify unsupported statistical assumptions."""

from collections import Counter
from fractions import Fraction
from math import comb, factorial, prod
from pathlib import Path
import json
import re


_TITLE = re.compile(r"(?m)^\\subsection\{[^{}\n]*玻色子[^{}\n]*平均占据数[^{}\n]*\}")
_LEVELS = re.compile(
    r"设能级为\s*\\\(0,\s*E,\s*2E,\s*\\(?:dots|ldots),\s*(\d{1,2})E\\\)，"
    r"([一二两三四五六七八九十]|\d{1,2})个粒子总能量为\s*\\\((\d{1,2})E\\\)")
_GROUP = re.compile(r"\\\(n_0=(\d+)\\\)\s*有\s*\\\((\d+)\\\)\s*个(?:方案)?")
_STAMP = re.compile(r"\\tsmarkcopy\{[0-9:]+\}")


def _histogram(n, energy):
    """One nondecreasing list per occupation. No permutation or spin weights."""
    def visit(first, left, total, zeros):
        if left == 1:
            if total >= first:
                yield zeros + (total == 0)
            return
        for e in range(first, total // left + 1):
            yield from visit(e, left - 1, total - e, zeros + (e == 0))

    return Counter(visit(0, n, energy, 0))


def _verified_prefix(stem):
    matches = _LEVELS.findall(stem)
    if len(matches) != 1 or re.search(r"额外约束|不等间距|不等权|简并度|错误示例|辨析|反例", stem):
        return None
    top, number, energy = matches[0]
    n = int(number) if number.isdigit() else "〇一二三四五六七八九十".index(number.replace("两", "二"))
    if not (2 <= n <= 10 and 3 <= int(energy) <= int(top) <= 20):
        return None
    flat = re.sub(r"\s+", "", stem)
    if (not re.search(r"\\sum_in_i=" + str(n) + r"(?!\d)", flat)
            or not re.search(r"\\sum_in_i\\varepsilon_i=" + energy + "E", flat)
            or not re.search(r"玻色子：只计各能级上的占据数[^。\n]*不计粒子排列[^。\n]*无上限", stem)):
        return None
    return n, int(energy)


def _correct(stem, text):
    """Repair the connected calculation or leave the entire section untouched."""
    params = _verified_prefix(stem)
    if not params or re.search(r"反例|故意|错误示例|辨析|非等权|不等权|简并度|判断正误|\\begin\{verbatim\}", text):
        return text
    n, energy = params
    hist = _histogram(n, energy)
    count = sum(hist.values())
    weighted = sum(k*v for k, v in hist.items())
    if not (2 <= count <= 80 and
            rf"在 \({count}\) 个等权占据方案中，统计能量为 \(0\) 的能级上的粒子数 \(n_0\)" in text
            and rf"占据方案共 \({count}\) 个" in stem):
        return text
    groups = list(_GROUP.finditer(text))
    keys = [int(m[1]) for m in groups]
    old = [int(m[2]) for m in groups]
    if (keys != sorted(hist, reverse=True)
            or any(text[a.end():b.start()] != "，" for a,b in zip(groups,groups[1:]))
            or old == [hist[k] for k in keys] or sum(old) >= count):
        return text
    if any(v > hist[k] for k,v in zip(keys, old)):
        return text

    # The damaged expansion must reproduce the damaged table, and the independently
    # enumerated mean must reproduce the cited value. Never "fix" a source by fiat.
    expansion = re.search(
        r"\\bar n_0&=\\frac1\{(\d{1,2})\}\\bigl\(([\d+&\\\squad]{1,800})\\bigr\)\.", text)
    mean = re.search(r"\\bar n_0=\\frac\{(\d+)\}\{(\d+)\}=(\d+\.\d+)\.", text)
    claim = re.search(r"课件给出\s*\\\(\\bar n_0=(\d+\.\d+)\\\)，与逐项复算的\s*"
                      r"\\\((\d+\.\d+)\\\)\s*不符，该数值待核。", text)
    if not expansion or not mean or not claim or int(expansion[1]) != count or int(mean[2]) != count:
        return text
    parts = re.split(r"\\\\\s*&\\quad", expansion[2])
    if any(not re.fullmatch((r"\+" if idx else "") + r"\d+(?:\+\d+)*", part)
           for idx, part in enumerate(parts)):
        return text
    expected = [k for k,v in zip(keys, old) for _ in range(v)]
    if ([int(v) for v in re.findall(r"\d+", expansion[2])] != expected
            or int(mean[1]) != sum(expected) or mean[3] != claim[2]
            or Fraction(claim[1]) != Fraction(weighted, count)
            or Fraction(mean[3]) != Fraction(sum(expected), count)):
        return text

    summary = re.search(r"逐行求和：第一行\s*[^。\r\n]{1,600}，故", text)
    aside = re.search(r"若用复算值\s*\\\((\d+\.\d+)\\\)，则\s*\\\(p\(0\)=(\d+\.\d+)/(\d+)"
                      r"=(\d+\.\d+)\\\)。", text)
    if (not summary or not aside or aside[1] != aside[2] or aside[1] != mean[3]
            or int(aside[3]) != n or Fraction(aside[4])*n != Fraction(aside[1])
            or not re.fullmatch(r"逐行求和：(?:第[一二三四五六七八九十]+行\s*"
                                r"\\\([\d+=\s\\times]+\\\)，)+总和\s*\\\([\d+=]+\\\)，故", summary[0])):
        return text
    bad_sum = "+".join(map(str, old)) + "=" + str(sum(old))
    intro = rf"与 \({count}\) 不符，故上述分组计数待核；以下按课件给出的逐项求和复算。"
    reference = rf"课件所列 \({count}\) 项为"
    if not (all(text.count(v) == 1 for v in (bad_sum, intro, reference, expansion[0],
                                             summary[0], mean[0], claim[0], aside[0]))
            and re.search(r"(?m)^" + re.escape(bad_sum) + r"[,，.]?\r?$", text)
            and groups[-1].end() < text.index(bad_sum) < text.index(intro)
            < text.index(reference) < expansion.start() < summary.start()
            < mean.start() < claim.start() < aside.start()):
        return text

    # Keep every navigation anchor and the surrounding prose in their original order.
    result = _GROUP.sub(lambda m: m[0][:m.start(2)-m.start()] + str(hist[int(m[1])])
                        + m[0][m.end(2)-m.start():], text)
    result = result.replace(bad_sum, "+".join(str(hist[k]) for k in keys) + "=" + str(count))
    result = result.replace(intro, rf"与 \({count}\) 个占据方案一致。")
    terms = [str(k) for k in keys for _ in range(hist[k])]
    size = max(5, (len(terms)+len(parts)-1)//len(parts))
    newline = "\r\n" if "\r\n" in text else "\n"
    packed = (r"\\" + newline + r"&\quad+").join(
        "+".join(terms[j:j+size]) for j in range(0, len(terms), size))
    result = result.replace(expansion[0], expansion[0].replace(expansion[2], packed), 1)
    calculation = "+".join(rf"{k}\times {hist[k]}" for k in keys)
    result = result.replace(summary[0], rf"按各组的占据数加权求和：\({calculation}={weighted}\)，故", 1)
    result = result.replace(mean[0], rf"\bar n_0=\frac{{{weighted}}}{{{count}}}={claim[1]}.", 1)
    result = result.replace(claim[0], rf"复算结果与课件给出的 \(\bar n_0={claim[1]}\) 一致。", 1)
    p = Fraction(weighted, count*n)
    result = result.replace(aside[0], rf"即 \(p(0)=\frac{{{p.numerator}}}{{{p.denominator}}}\)。", 1)
    return result if _STAMP.findall(result) == _STAMP.findall(text) else text


_UNIT = re.compile(r"(?m)(?=^\\(?:sub)*section\*?\{|^\\end\{document\})")
_GUARD = re.compile(
    r"反例|反驳|辨析|判断正误|错误|误区|有误|举例说明|是否正确|下列说法|不成立|原话|原文|不正确|不妥"
    r"|\\begin\{(?:verbatim|lstlisting|quote|quotation|minted)\}|\\verb\b")
_SENTENCE = r"((?<=。)|^|\\tsmarkcopy\{[0-9:]+\}\{)"
_FACTORIAL = re.compile(
    _SENTENCE + r"微观状?态(?:的)?(?:数目|总数|数量|数)(?:以|呈|按)阶乘(?:形式|的形式|级)?增长"
    r"(?:，数量(?:极其|非常|十分)?巨大)?。", re.M)
_GAUSS = re.compile(
    _SENTENCE + r"(?:上述|该)?积分(?:的)?(?:计算|求解)?(?:使用|采用|用到|利用|需要用到)高斯积分"
    r"(，可查表)?。", re.M)
_ENERGY_INTEGRAL = re.compile(
    r"\\intA?e\^\{(?:-E/\(k(?:_B)?T\)|-\\frac\{E\}\{k(?:_B)?T\}|-\\betaE)\}dE")
_WEALTH = re.compile(
    _SENTENCE + r"(?:按最概然分布的方法，)?(?:以人数与(?:钱数|金额|财富)为两个约束条件，)?"
    r"求(?:出)?(?:对应的?)?微观状?态数的(?:极大值|最大值)，(?:即可|就能|就可以)(?:得到|确定|求出)"
    r"(?:平衡时的?|平衡态下的?|最终的?)?财富分布。", re.M)


def _qualify_statistics(unit):
    """Only amend a standalone assertion under evidence in the same logical unit."""
    if not any(word in unit for word in ("阶乘", "高斯积分", "财富分布")):
        return unit
    if _GUARD.search(unit) or re.search(r"(?m)^[^\n%]*%[^\n]*(?:阶乘|高斯积分|财富分布)", unit):
        return unit

    # A multinomial coefficient contains factorials but need not grow as N!.
    # Do not interfere with explicit permutation models or conditional examples.
    if ("宏观" in unit and "统计" in unit
            and not re.search(r"排列|置换|交换位置|全异|互异|一一对应|[a-zA-Z0-9}]\s*!|假设|若|当.+时", unit)):
        unit = _FACTORIAL.sub(
            lambda m: m[1] + "微观态计数常用到阶乘，微观态数的增长速度取决于可用状态和约束。", unit)

    # Look for the actual variable of integration, not just the word "energy".
    # A Gaussian integral is appropriate after switching to a velocity component.
    if "玻尔兹曼因子" in unit and "态密度" in unit and "归一化" in unit:
        def explain_integral(m):
            before = unit[:m.start()]
            integral = before.rfind(r"\int")
            start = before.rfind(r"\[", 0, integral)
            if integral < 0 or start < 0 or r"\]" not in before[integral:] or m.start() - start > 900:
                return m[0]
            context = re.sub(r"\s+|\\[,;!]", "", before[start:])
            context = context.replace(r"\mathrm{d}", "d").replace(r"_{B}", "_B")
            if (not _ENERGY_INTEGRAL.search(context) or
                    r"\int" in _ENERGY_INTEGRAL.sub("", context) or
                    re.search(r"换元|变换|速度|速率|高斯|平方|二次|代换|令", context)):
                return m[0]
            return (m[1] + "这里对能量的指数积分可直接求出。对速度分量积分时，二次指数项对应高斯积分"
                    + ("，可查表。" if m[2] else "。"))
        unit = _GAUSS.sub(explain_integral, unit)

    # Synchronous random transfers do not imply a uniform stationary measure.
    # State a conditional counting argument without choosing a bankruptcy rule.
    if (unit.count("财富分布") == 2 and re.search(r"每人随机(?:给|转给|支付给)另", unit)
            and re.search(r"人数.{0,8}守恒", unit) and re.search(r"(?:钱数|金额|财富).{0,8}守恒", unit)
            and "最概然" in unit and not re.search(
                r"负债|借贷|透支|非负|余额|没钱|破产|为零|等概|等可能|等概率|均匀|假设|前提|若允许|如果允许", unit)):
        unit = _WEALTH.sub(
            lambda m: m[1] + "还须说明余额不足时如何交易。若余额非负，且满足两个守恒条件的个人余额分配等可能，"
            "则对应微观状态数最多的财富分布就是最概然分布。", unit)
    return unit


def _bound_fluctuation(unit, flat):
    # A mean absolute deviation controls a second moment from below, not above.
    if not all(t in flat for t in (
            "MB", r"n_i=n_{i0}(1+\delta_i)", r"|\delta_i|\ll1",
            r"\sum_in_{i0}\delta_i=0", r"\sum_i\varepsilon_in_{i0}\delta_i=0")):
        return unit
    given = re.search(
        r"取\s*\\\(N\s*=\s*10\^\{(\d{1,2})\}\\\)[、，]\s*(?:平均相对偏离\s*)?"
        r"\\\(\\overline\{\|\\delta\|\}\s*=\s*10\^\{-(\d{1,2})\}\\\)，(?:按上述展开计算得|则)", unit)
    ratio = re.search(
        r"(?m)^\\frac\{W\}\{W_0\}\s*\\sim\s*e\^\{-(\d+)\}\s*\\approx\s*10\^\{-\d+\}\.(?=\r?\n\\\])", unit)
    if not given or not ratio or not 0 < ratio.start()-given.end() < 500:
        return unit
    power = int(given[1])-2*int(given[2])
    if not 1 <= power <= 9 or int(ratio[1]) not in (10**power, 10**power//2):
        return unit
    bound = 10**power//2
    middle = unit[given.end():ratio.start()]
    if middle.strip().lstrip("}").strip() != r"\[":
        if (not re.fullmatch(
                r"\}?\\\[\\frac12\\sum_in_\{i0\}\\delta_i\^2\\sim\\frac12N\\overline\{\\delta\^2\}"
                r"\\ge\\frac12N\\bigl\(\\overline\{\|\\delta\|\}\\bigr\)\^2"
                rf"=\\frac12\\times10\^\{{{given[1]}\}}\\times10\^\{{-{2*int(given[2])}\}}={bound},"
                r"\\\]\\tsmarkcopy\{[\d:]+\}\{故\}\\\[", "".join(middle.split()))):
            return unit
        middle = middle.replace(r"\sim", "=")
    lead = given[0][:given[0].rindex("，")] + "，若按平衡占据数加权，由均方不小于绝对值平均的平方，在二阶近似下"
    inequality = (r"\ln\frac{W}{W_0}\approx-\frac12\sum_i n_{i0}\delta_i^2"
                  r"\le -\frac12 N\bigl(\overline{|\delta|}\bigr)^2"
                  rf"=-{bound},\qquad \frac{{W}}{{W_0}}\lesssim e^{{-{bound}}}.")
    return unit[:given.start()] + lead + middle + inequality + unit[ratio.end():]


def _distribution_limits(unit):
    if _GUARD.search(re.sub(r"MB\s*统计(?:对[^。，\n]{1,25})?不成立，必须考虑量子统计", "", unit)) or re.search(
            r"负温|高阶修正|指数阶|仅保留主项|反证|假说|引文|[“”]|(?m:^[^%\n]+%|^%(?! packets:))", unit):
        return unit
    flat = "".join(re.sub(r"(?m)^%.*$", "", unit).split()).replace(r"_{\mathrmB}", "_B")
    # Check the sign convention explicitly. Fugacity is the reciprocal.
    if (flat.replace(r"B=1\)", "").count("B=") == 1 and "化学势" in flat and
            re.search(r"B=\\exp\(-\\mu/k(?:_B)?T\)", flat) and "玻色" in flat):
        unit = re.sub(
            r"(粒子数守恒的玻色(?:子)?系统，)\s*\\\(B\s*<\s*1\\\)，即\s*\\\(\\mu\s*<\s*0\\\)。",
            lambda m: m[1] + r"若以基态为能量零点，则 \(\mu\le 0\)，当 \(\mu<0\) 时 \(B>1\)。", unit)
    if (r"\Deltax\lld" in flat and r"\frac{N}{V}\frac{\hbar^3}{8(mk_BT)^{3/2}}\ll1" in flat.replace(r"\right)", "")
            and "平均间距" in unit and "MB" in unit):
        unit = re.sub(
            r"；高压或强关联气体不满足(?:此条件|稀薄条件)(?:，MB\s*分布不适用)?。",
            "；高压或强关联时需另检验稀薄条件与理想气体近似。", unit)
        unit = re.sub(
            r"(把\s*\\\(\\Delta x\\\)\s*的下界与\s*\\\(d\\\)\s*比较，\\\(\\Delta x\\ll d\\\)\s*)相当于",
            lambda m: m[1] + "要求", unit)
    if ("可分辨" in unit and r"W=\frac{N!}{N_1!(N-N_1)!}" in flat
            and r"N_1=N/2" in flat and r"\lnW_{\max}\approx" in flat and r"N\ln2" in flat):
        # Keep the logarithmic estimate and state the Stirling prefactor when
        # exponentiating. An exercise asking for the leading term keeps its aim.
        unit = re.sub(
            r"(求证\s*\\\(W_\{\\max\}\\approx\s*e\^\{N\\ln\s*2\}\\\))。",
            lambda m: m[1] + "（仅比较指数阶）。", unit)
        unit = re.sub(
            r"(?m)(^|\\qquad\s*)W_\{\\max\}\\approx\s*e\^\{N\\ln\s*2\}\.(?=\r?\n\\\])",
            lambda m: m[1] + r"W_{\max}\approx\frac{2^N}{\sqrt{\pi N/2}}.", unit)
    return _bound_fluctuation(unit, flat)


_MB_COMPARISON = re.compile(
    _SENTENCE + r"(?:这一|上述|该)结果与(?:前面|此前)?(?:由|从)麦克斯韦(?:速率|速度)?分布(?:得到|导出|推出)的能量分布(?:完全)?一致"
    r"(?:[；，]除“各微观状?态等概率”这一假设外，其余均由推导得到)?。", re.M)


def _scope_mb_derivation(unit):
    """Separate state weights from energy probabilities in a classical derivation."""
    if ("能级" not in unit and "能量分布" not in unit) or _GUARD.search(unit):
        return unit
    if re.search(r"不可分辨|不能分辨|费米|玻色|自旋|负温|反证|待核|例题|思考题|题设|[?？]|"
                 r"\\begin\{(?:example|problem|exercise)\}|(?m:^[^%\n]+%|^%(?! packets:))", unit):
        return unit
    flat = "".join(re.sub(r"(?m)^%.*$", "", unit).split()).replace(r"_{B}", "_B")
    # Only annotate a standalone multinomial, not a factor of a weighted product.
    if ("可分辨" in unit and "能级" in unit and "最概然" in unit
            and not re.search(r"简并|单态|单粒子态|态密度|同一能级内交换|g_i|[“”]", unit)):
        displays = list(re.finditer(r"(?m)^\\\[\s*W\s*=[^\[]*?\\\](?=[ \t]*\r?$)", unit))
        if len(displays) == 1:
            display = displays[0]
            body = "".join(display[0][2:-2].split())
            count = re.fullmatch(
                r"W=(?:\\frac\{N!\}\{[nN]_1![nN]_2!(?:[nN]_3!)?\\cdots(?:[nN]_[in]!(?:\\cdots)?)?\}=)?"
                r"\\frac\{N!\}\{\\prod(?:_i|_\{i=1\}\^\{n\})([nN]_i)!\}[,.]?", body)
            # Exclude extra interaction energies or additional populations.
            end = r"(?=[.,;，。；]|\\[)\]])"
            energy = count and re.search(
                r"E=\\sum_i((?:\\varepsilon|\\epsilon|E)_i)" + count[1] + end, flat)
            if energy and re.search(r"N=\\sum_i" + count[1] + end, flat):
                note = (r"此式按非简并能级计数，以下极值推导也沿用此条件。若能级 \(i\) 有 \(g_i\) 个单粒子态，"
                        rf"固定各能级人数时，微观态数还须乘 \(\prod_i g_i^{{{count[1]}}}\)，"
                        rf"相应的能级平衡权重为 \(g_i e^{{-\beta {energy[1]}}}\)，归一化时对这些权重求和。")
                pos = display.end()
                unit = unit[:pos] + ("\r\n" if "\r\n" in unit else "\n") + note + unit[pos:]
    # Require the multiplier convention and both normalized formulas in this
    # same unit. Do not interpret a thermodynamic proof or an actual density.
    comparison = _MB_COMPARISON.search(unit)
    if (comparison and "拉格朗日" in unit and not re.search(r"态密度|熵|简并|[一二]维", flat)
            and flat.count(r"\beta=") == 1 and r"\beta=\frac{1}{k_BT}" in flat
            and not re.search(r"[“”]", _MB_COMPARISON.sub("", unit))
            and _has_normalized_weights(flat)):
        unit = _MB_COMPARISON.sub(
            lambda m: m[1] + r"这里得到的是单态相对权重。能量约束的乘子 \(\beta\) 与温度的关系"
            r"来自热力学。连续能量的概率密度还要计入态密度 \(g(E)\)，即 \(p(E)\propto g(E)e^{-\beta E}\)。"
            r"例如三维自由粒子的平动动能满足 \(p(E)\propto\sqrt{E}\,e^{-\beta E}\)。", unit)
    return unit


def _has_normalized_weights(flat):
    for energy in (r"\varepsilon_i", r"\epsilon_i", "E_i"):
        for n in ("n_i", "N_i"):
            if all(rf"\frac{{{n}}}{{N}}=\frac{{e^{{-{x}}}}}{{\sum_ie^{{-{x}}}}}" in flat
                   for x in (r"\beta" + energy, energy + "/(k_BT)")):
                return True
    return False


def repair_distribution_limits(tex: str) -> str:
    """Check statistical limits only under their local definitions and constraints."""
    if re.search(r"\\begin\{(?:verbatim|lstlisting|quote|quotation|minted)\}", tex):
        return tex
    return "".join(_scope_mb_derivation(_distribution_limits(u)) for u in _UNIT.split(tex))


def repair(tex: str) -> str:
    """Qualify statistical statements and correct verifiable Bose table omissions."""
    for title in reversed(list(_TITLE.finditer(tex))):
        start = title.end()
        end = re.search(r"(?m)^\\(?:sub)?section\*?\{|^\\end\{document\}", tex[start:])
        stop = start + end.start() if end else len(tex)
        previous = max(tex.rfind("\\subsection{", 0, title.start()), tex.rfind("\\section{", 0, title.start()), 0)
        fixed = _correct(tex[previous:title.start()], tex[start:stop])
        tex = tex[:start] + fixed + tex[stop:]
    return "".join(_qualify_statistics(unit) for unit in _UNIT.split(tex))


def _partitions(n, energy):
    def parts(low, k, left):
        if k == 1:
            if left >= low:
                yield (left,)
            return
        for i in range(low,left//k+1):
            for tail in parts(i,k-1,left-i):
                yield (i,)+tail
    return list(parts(0,n,energy))


def comparison(n, energy):
    """Exact, finite example. Fermion rows count configurations, not spin multiplicities."""
    def probabilities(rows):
        counts = Counter(v for row in rows for v in row)
        return [Fraction(counts[i],len(rows)*n) for i in range(energy+1)]
    bose = _partitions(n,energy)
    fermi = [r for r in bose if max(Counter(r).values())<=2]
    if not fermi:
        return None
    mb = [Fraction(comb(energy-i+n-2,n-2),comb(energy+n-1,n-1)) for i in range(energy+1)]
    return len(bose),len(fermi),(mb,probabilities(bose),probabilities(fermi))



def _counting_source(lecture):
    """A tick label every other row is not a restriction to even energy."""
    try:
        source = json.loads((Path(lecture)/"fuse.json").read_bytes())
        pages = {}
        for section in source["sections"]:
            for b in section["blocks"]:
                if str(b.get("src")).startswith("ocr:") and b.get("board"):
                    pages.setdefault(b["board"], []).append(re.sub(r"\s+|\$", "", b["text"]))
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return
    models = set()
    for lines in pages.values():
        page = "".join(lines)
        for a,b,c in re.findall(r"(?<!\d)(\d{1,2})排[，,](\d)个人[，,](\d)张票[，,]规则[：:]一张票向上挪一排",page):
            if (2 <= int(b) <= 9 and 3 <= int(c) <= 9 and int(a)==int(c)+1
                    and all(any(re.match(rf"^{i}E(?!\d)",v) for v in lines) for i in range(int(a)))):
                models.add((int(b),int(c)))
    if len(models)!=1:
        return
    n,e = models.pop()
    rows = [tuple(s.count(i) for i in range(e+1)) for s in _partitions(n,e)]
    weights = [factorial(n)//prod(factorial(k) for k in row) for row in rows]
    total = comb(n+e-1,n-1)
    if len(rows)>24 or sum(weights)!=total:
        return
    quantum = False
    verified = False
    for lines in pages.values():
        page = "".join(lines)
        if (f"前面的例子：{n}个粒子分布在{e}E" in page and "只组合不排列" in page
                and "对能级上的粒子数没有限制" in page and "每个能级上最多允许有2个粒子" in page):
            quantum = True
        if f"{n}个可分辨粒子分布在{e}E" in page and f"总共有{total}个微观态" in page:
            counts = [int(s[1:-1]) for s in lines if re.fullmatch(r"\(\d{1,6}\)",s)]
            if Counter(counts)==Counter(weights):
                verified = True
    if verified:
        return n,e,rows,weights,total,quantum


def _count_table(rows, weights):
    # Two independent columns of complete occupation vectors keep the table compact.
    half = (len(rows)+1)//2
    entries = ["("+",".join(map(str,r))+f") & {w}" for r,w in zip(rows,weights)]
    if len(rows)%2:
        entries.append(" & ")
    return "\n".join([r"\begin{array}{cr|cr}",
                      r"(n_0,\ldots,n_{"+str(len(rows[0])-1)+r"}) & W & (n_0,\ldots,n_{"
                      +str(len(rows[0])-1)+r"}) & W\\ \hline"]+
                     [a+" & "+b+r"\\" for a,b in zip(entries,entries[half:])]+[r"\end{array}"])


def _labelled_counts(unit,n,e,rows,weights,total):
    if r"\text{占据方案}" not in unit:
        return unit
    table = re.search(r"\\begin\{array\}\{c\|c\}\s*\\text\{占据方案\} & \\text\{(?:排列数|微观态数)\}"
                      r"\\\\ \\hline\s*((?:\([\d,]+\) & \d+\\{0,2}\s*)+)\\end\{array\}",unit)
    addition = re.search(r"(?m)^(\d+(?:\+\d+)+)="+str(total)+r"\.\r?$",unit)
    if not table or not addition or addition.start()<table.end():
        return unit
    listed = re.findall(r"\(([\d,]+)\) & (\d+)",table[1])
    if (not all(re.fullmatch(r"\d(?:,\d)*",s) and sum(map(int,s.split(",")))==n for s,_ in listed)
            or "+".join(w for _,w in listed)!=addition[1] or sum(int(w) for _,w in listed)==total):
        return unit
    ticket = rf"有 \({e+1}\) 排座位，记为 \(0E,1E,\dots,{e}E\)，有 \({n}\) 个人，另有 \({e}\) 张票。"
    even = ",".join(["0"]+[f"{i}E" for i in range(2,e+1,2)])
    statement = rf"\({n}\) 个可分辨粒子分布在 \({e}E\) 总能量上，能级为 \({even}\)。"
    if ticket not in unit and (e%2 or statement not in unit):
        return unit
    intro = re.search(r"按各(?:排人数|能级上的粒子数)从高到低列出占据方案，并计算(?:每种方案)?对应的(?:排列数|微观态数)：",unit)
    if not intro:
        return unit
    lead = (rf"令 \(n_i\) 为能量 \(iE\) 上的人数，满足 \(\sum_i n_i={n}\)、\(\sum_i i n_i={e}\)。"
            rf"枚举非负整数解，各方案权重为 \(W={n}!/\prod_i n_i!\)：")
    if ticket in unit:
        result = _count_table(rows,weights)
        summation = rf"\sum W=\binom{{{n+e-1}}}{{{n-1}}}={total}."
    else:
        lead = lead.replace("人数","粒子数").replace("：","。按权重合并相同计数：")
        hist = sorted(Counter(weights).items())
        result = (r"\begin{array}{c|"+"r"*len(hist)+"}\nW & "+" & ".join(str(w) for w,c in hist)
                  +r"\\ \hline"+"\n"+r"\text{方案数} & "+" & ".join(str(c) for w,c in hist)+"\n"+r"\end{array}")
        summation = "+".join(rf"{c}\times {w}" for w,c in hist)+f"={total}."
    return (unit.replace(table[0],result,1).replace(addition[0],summation,1)
            .replace(intro[0],lead,1).replace(statement,statement.replace(even,rf"0,E,\ldots,{e}E"))
            .replace(r"\subsection{"+_CN[n]+"粒子"+_CN[e]+"能级模型的微观态计数}",
                     r"\subsection{"+_CN[n]+"粒子"+_CN[e+1]+"能级模型的微观态计数}"))


_CN = "零一二三四五六七八九十"

def _quantum_counts(unit, avg, n, e, rows, weights, total):
    """Rewrite the two linked worked examples together, retaining all existing time anchors."""
    if e%2 or e<4:
        return
    fermi = [r for r in rows if max(r)<=2]
    nb,nf = len(rows),len(fermi)
    if not 1<=nf<=6:
        return
    even = ",".join(["0"]+[f"{i}E" for i in range(2,e+1,2)])
    levels = rf"0,E,\ldots,{e}E"
    top = e//2
    variables = ",".join(f"n_{i}" for i in range(top+1))
    short = variables.rsplit(",",1)[0]
    full = rf"n_0,n_1,\ldots,n_{e}"
    # A reviewer may have recomputed just the labelled count on the incorrect
    # half-size grid. Only undo that local change when the summary and slides agree.
    if rf"可分辨粒子计排列，共 \({total}\)" in avg:
        unit = unit.replace(rf"总微观状态数为 \({comb(n+top-1,n-1)}\)",rf"总微观状态数为 \({total}\)")
    if not all(v in unit for v in (
            rf"设{_CN[n]}个粒子分布在能级 \({even}\) 上，总能量为 \({e}E\)",
            rf"总微观状态数为 \({total}\)",rf"共 \({nb}\) 种占据方案",
            "每个能级最多容纳两个粒子",rf"共 \({nf}\) 种，故费米子情形共有",
            rf"记各能级上的粒子数为 \({variables}\)",rf"占据数方案 \(({short})\)")):
        return
    if not all(v in avg for v in ("对上述玻色子情形",rf"每种概率为 \(1/{nb}\)",
                                  rf"每种概率为 \(1/{nf}\)",r"E_i=iE","四种能级的概率之和为")):
        return
    system = rf"\sum_{{i=0}}^{{{top}}}n_i={n},\qquad \sum_{{i=0}}^{{{top}}}2iE\,n_i={e}E,"
    expanded = "+".join(variables.split(","))+f"={n},"+r"\qquad n_1"+"".join(
        f"+{i}n_{i}" for i in range(2,top+1))+f"={top}."
    conclusion = re.search(r"第二式右端为 \\\("+str(top)+r"\\\)，故 [^。\n]{1,130}。",unit)
    old_table = re.search(r"\\begin\{array\}\{c\|c\}\s*\("+re.escape(short)+
                          r"\)&\\text\{方案数\}\\\\ \\hline\s*((?:\([\d,]+\)&1\\{0,2}\s*)+)\\end\{array\}",unit)
    old_list = re.search(r"(?m)^\([\d,]+\)(?:,\\qquad \([\d,]+\))+,?$",unit)
    if (system not in unit or expanded not in unit or not conclusion or not old_table or not old_list
            or old_table[1].count("&1")!=nb or old_list[0].count("(")!=nf):
        return
    # Enumerate all columns, including the highest occupied level even if its index
    # is not among the abbreviated vectors printed in the damaged derivation.
    result = (unit.replace(old_table[0], _count_table(rows,[1]*nb))
              .replace(even,levels).replace(variables,full).replace("("+short+")","("+full+")")
              .replace(system,rf"\sum_{{i=0}}^{{{e}}}n_i={n},\qquad \sum_{{i=0}}^{{{e}}}iE\,n_i={e}E,")
              .replace(expanded,rf"n_0+\cdots+n_{e}={n},\qquad n_1+2n_2+\cdots+{e}n_{e}={e}.")
              .replace(conclusion[0],rf"能级间隔为 \(E\)，课件图中仅标出偶数刻度。若最高能级有一个粒子，其余粒子都在零能级。")
              .replace("由约束方程逐一列出占据数方案",r"记每个方案的权重为 \(W=1\)，由约束方程逐一列出占据数方案")
              .replace("（计入自旋）","（课堂模型只限制人数，不另计自旋排列）")
              .replace(old_list[0],r"\begin{gathered}"+r",\\".join("("+",".join(map(str,r))+")" for r in fermi)+r".\end{gathered}")
              .replace(rf"故费米子情形共有 \({nf}\) 个微观状态",rf"故此处按 \({nf}\) 种允许的占据方案等权计算"))
    mean = re.search(r"(?m)^\\begin\{aligned\}\n\\overline\{n\}_0=(?:[\d\s&{}.+\\=]|cdot|frac){1,1200}\\end\{aligned\}",avg)
    probs = re.search(r"(?m)^p\(E_i\)(?:&[0-9.]+)+$",avg)
    if not mean or not probs or probs[0].count("&")!=e+1:
        return
    count = sum(r[0] for r in rows)
    dist = comparison(n,e)[2][1]
    terms = "+".join(rf"{freq}\times {i}" for i,freq in sorted(Counter(r[0] for r in rows).items()) if i)
    avg = (avg.replace(mean[0],rf"\overline{{n}}_0=\frac{{{terms}}}{{{nb}}}"
                       rf"=\frac{{{count}}}{{{nb}}}\approx {count/nb:.4f}.")
           .replace(probs[0],"p(E_i)&"+"&".join(f"{float(v):.4f}" for v in dist))
           .replace("这些概率随能量增大而下降","这些概率随能量增大总体下降"))
    avg = re.sub(r"(?m)^p\(0\)=\\frac\{\\overline\{n\}_0\}\{\d\}=.*$",
                 lambda m: rf"p(0)=\frac{{{count}}}{{{n*nb}}}\approx {float(dist[0]):.4f}." if m.start()<avg.index("对费米子情形") else m[0],avg)
    pairs = list(re.finditer(
        r"能量为 \\\((?:0|\d*E)\\\) 的能级上的平均粒子数为(\}?\n\\\[\n)"
        r"\\overline\{n\}_(\d)=[^\n]+(\n\\\]\n(?:\\tsmarkcopy\{[\d:]+\}\{)?故\}?\n\\\[\n)p\([^\n]+",avg))
    if [int(m[2]) for m in pairs]!=list(range(4)):
        return
    for m in reversed(pairs):
        i = int(m[2])
        label = ["0","E","2E","3E"][i]
        vals = [r[i] for r in fermi]
        new = (rf"能量为 \({label}\) 的能级上的平均粒子数为"+m[1]+
               rf"\overline{{n}}_{i}=\frac{{{'+'.join(map(str,vals))}}}{{{nf}}},"+m[3]+
               rf"p({label})=\frac{{{sum(vals)}}}{{{n*nf}}}\approx {sum(vals)/(n*nf):.4f}.")
        avg = avg[:m.start()]+new+avg[m.end():]
    totals = [sum(r[i] for r in fermi) for i in range(e+1)]
    check = re.search(r"四种能级的概率之和为(\}?\n\\\[\n)[^\n]+=1\.",avg)
    if not check:
        return
    left = ",".join(map(str,totals))
    avg = (avg.replace(check[0],"汇总全部能级，概率之和为一："+check[1]+
                       rf"(p_0,\ldots,p_{e})=\frac{{1}}{{{n*nf}}}({left}),\qquad \sum_i p_i=1.")
           .replace("再要求泡利不相容，只剩","再限制每级最多两个且不另计自旋排列，只剩"))
    return result,avg


def _slide_multiplicities(unit,n,e,rows,weights,total):
    """Parentheses below a slide diagram show W, not an occupation vector."""
    if (f"{n}个可分辨粒子" not in unit or rf"总能量为 \({e}E\)" not in unit
            or rf"总共有 \({total}\) 个微观态" not in unit):
        return unit
    seq = re.search(r"(?m)^\(\d+\)(?:,\s*\\? *\(\d+\))+\.$",unit)
    if not seq or Counter(map(int,re.findall(r"\d+",seq[0])))!=Counter(weights):
        return unit
    summary = "+".join(rf"{k}\times {w}" for w,k in sorted(Counter(weights).items()))
    if len(summary)>120:
        summary = rf"\binom{{{n+e-1}}}{{{n-1}}}"
    if r"\text{占据方案（各能级粒子数）}" in unit:
        table = re.search(r"\\begin\{array\}\{c\|c\}\s*\\text\{占据方案（各能级粒子数）\}\s*&\s*"
                          r"\\text\{微观态数\}\\\\\s*\\hline\s*((?:\([\d,]+\)\s*&\s*\d+\\\\\s*)+)"
                          r"\\vdots\s*&\s*\\vdots\s*\\end\{array\}",unit)
        same = rf"\(({n})\) 表示{n}个粒子均在 \(0E\) 或某能级，具体能量分配见板书。"
        if (not table or table.end()>seq.start() or not e%n or same not in unit
                or not re.match(rf"\({n}\)\s*&\s*{n}\\\\",table[1])
                or rf"{e+1}排座位，编号 \(0E,1E,\dots,{e}E\)，{n}个人，{e}张票" not in unit
                or "一张票向上挪一排" not in unit or "板书给出的各情形计数为：" not in unit):
            return unit
        rule = (rf"令 \(n_i\) 为第 \(i\) 排人数。由 \(\sum n_i={n}\)、\(\sum i n_i={e}\)"
                rf" 枚举非负整数解，权重为 \(W={n}!/\prod n_i!\)。")
        unit = (unit.replace(table[0],_count_table(rows,weights),1)
                .replace(same,rf"\(({n})\) 表示有 \({n}\) 种排列，如一人在第 \({e}\) 排、其余在第零排时，可任选一人坐在最高排。")
                .replace("板书给出的各情形计数为：","将板书中的计数按相同权重合并：")
                .replace("按粒子数在各能级上的分配，逐一列出占据方案并计数。",rule)
                .replace("票得……（规则文字残缺，按板书与图示，","用完全部票（")
                .replace("分布示例：纵轴为能量 ","分布示例：纵轴标出的能量刻度为 ")
                .replace(rf"部分方案如 \(({n})\) 表示有",rf"课件标注的 \(({n})\) 表示有"))
    elif ("各占据方案及微观态数为：" in unit and "下方标注该方案对应的微观态数" in unit
          and rf"能级为 \(0E\) 至 \({e}E\)" in unit):
        unit = unit.replace("各占据方案及微观态数为：","按相同微观态数分组，分别以方案数乘每种方案的微观态数：")
    else:
        return unit
    return unit.replace(seq[0],rf"\sum W={summary}={total}.",1)


def _grouped_ground_mean(unit,n,rows,weights,total):
    if rf"在 \({total}\) 个微观态中，按各占据方案对应的微观态数加权" not in unit:
        return unit
    expr = re.search(r"\\begin\{aligned\}\s*\\overline\{n\}_0\s*&=([^=]+?)&=(\d+\.\d+)\.\s*\\end\{aligned\}",unit)
    if not expr:
        return unit
    terms = re.sub(r"\\\\\s*&\\quad|\s","",expr[1]).removesuffix(r"\\").split("+")
    expected = [rf"{r[0]}\left(\frac{{{w}}}{{{total}}}\right)" for r,w in zip(rows,weights)]
    if Counter(terms)!=Counter(expected):
        return unit
    prob = re.search(r"(?m)^p\(0\)=\\frac\{"+re.escape(expr[2])+r"\}\{"+str(n)+r"\}=(\d+\.\d+)\.$",unit)
    hist = Counter()
    for r,w in zip(rows,weights):
        hist[r[0]] += w
    weighted = sum(i*w for i,w in hist.items())
    frac = Fraction(weighted,total*n)
    if (not prob or prob.start()<expr.end() or abs(Fraction(expr[2])-n*frac)>=Fraction(1,1000)
            or abs(Fraction(prob[1])-frac)>=Fraction(1,1000)):
        return unit
    sums = "+".join(rf"{i}\cdot {hist[i]}" for i in sorted(hist,reverse=True) if i)
    mean = rf"\overline{{n}}_0=\frac{{{sums}}}{{{total}}}=\frac{{{weighted}}}{{{total}}}\approx {weighted/total:.4f}."
    chance = rf"p(0)=\frac{{\overline{{n}}_0}}{{{n}}}=\frac{{{frac.numerator}}}{{{frac.denominator}}}\approx {float(frac):.4f}."
    return (unit.replace(expr[0],mean,1).replace(prob[0],chance,1)
            .replace("按各占据方案对应的微观态数加权",r"将相同 \(n_0\) 的方案合并，按微观态数加权"))


def _weighted_mean(unit,n,rows,weights,total):
    """Replace an exact equality to a truncated quotient only after proving each term."""
    if "按各占据方案" not in unit or rf"全部 \({total}\) 个微观态等概率出现" not in unit:
        return unit
    terms = re.findall(r"(\d)\\left\(\\frac\{(\d+)\}\{(\d+)\}\\right\)",unit)
    if Counter(terms)!=Counter((str(r[0]),str(w),str(total)) for r,w in zip(rows,weights)):
        return unit
    m = re.search(r"(?m)^=(\d+\.\d+)\.\n\\end\{aligned\}",unit)
    weighted = sum(r[0]*w for r,w in zip(rows,weights))
    if not m or abs(Fraction(m[1])-Fraction(weighted,total))>=Fraction(1,1000):
        return unit
    p = re.search(r"(?m)^p\(0\)=\\frac\{\\overline\{n\}_0\}\{"+str(n)+
                  r"\}=\\frac\{"+re.escape(m[1])+r"\}\{"+str(n)+r"\}=\d+\.\d+\.$",unit)
    if not p:
        return unit
    return (unit.replace(m[0],rf"=\frac{{{weighted}}}{{{total}}}\approx {weighted/total:.4f}."+"\n"+r"\end{aligned}")
            .replace(p[0],rf"p(0)=\frac{{\overline{{n}}_0}}{{{n}}}=\frac{{{weighted}}}{{{total*n}}}\approx {weighted/(total*n):.4f}."))


def _ground_group_totals(unit,n,rows):
    """Correct the redundant particle-total column only after verifying the other three."""
    header = r"\(n_0\) & 方案数 & 该组对 \(n_0\) 的贡献 & 该组对总粒子数的贡献 \\"
    if unit.count(header)!=1 or rf"满足两约束的占据方案共 \({len(rows)}\) 个" not in unit:
        return unit
    prefix,tail = unit.split(header)
    body = re.match(r"\n\\midrule\n((?:[^\n]+\n)+?)\\midrule\n(合计 [^\n]+)\n\\bottomrule",tail)
    if not body:
        return unit
    hist = Counter(r[0] for r in rows)
    lines = body[1].splitlines()
    labels = sorted(hist,reverse=True)
    if len(lines)!=len(labels):
        return unit
    replacements = []
    for label,line in zip(labels+[None],lines+[body[2]]):
        fields = line.split(" & ")
        count = len(rows) if label is None else hist[label]
        zeros = sum(r[0] for r in rows) if label is None else label*count
        if (len(fields)!=4 or fields[:3]!=["合计" if label is None else rf"\({label}\)",
                                         rf"\({count}\)",rf"\({zeros}\)"]
                or not re.fullmatch(r"\\\(\d+\\\) \\\\",fields[3])):
            return unit
        replacements.append(" & ".join(fields[:3]+[rf"\({n*count}\) \\"]))
    corrected = "\n".join(replacements[:-1])+"\n"+r"\midrule"+"\n"+replacements[-1]
    return prefix+header+tail[:body.start(1)]+corrected+tail[body.end(2):]


def _spin_count_summary(unit,n,e,rows,total):
    """Keep the slide's row count distinct from a spin-resolved state count."""
    if ("费米子" not in unit or "玻色子" not in unit
            or re.search(r"自旋|磁场|塞曼|轨道简并|偏振|极化|待核|错误|不正确|质疑|[?？]",unit)):
        return unit
    allowed = [r for r in rows if max(r)<=2]
    if not allowed:
        return unit
    compact = re.sub(r"\s+|\\,","",unit)
    indexed = (re.search(re.escape(rf"\sum_{{i=0}}^{{{e}}}n_i={n}")+r"(?![\d.+\-*/])",compact)
               and re.search(re.escape(rf"\sum_{{i=0}}^{{{e}}}in_i={e}")+r"(?![\d+\-*/]|\.\d)",compact))
    spaced = (rf"能级间距\(E\)，能级为\(0,E,2E,\dots,{e}E\)" in compact
              and rf"\sum_in_i={n},\qquad\sum_in_iiE={e}E.\]" in compact)
    if spaced:
        unit = _ground_group_totals(unit,n,rows)
    if (not (indexed or spaced) or not re.search("每个能级最多(?:容纳)?两个粒子",unit)
            or rf"占据方案只有 \({len(allowed)}\) 个" not in unit):
        return unit
    old = (rf"可分辨粒子有 \({total}\) 个微观态，不可分辨玻色子有 \({len(rows)}\) 个，"
           rf"费米子只有 \({len(allowed)}\) 个。")
    alternate = (rf"三种情形的状态数分别为：可分辨粒子 \({total}\) 个，不可分辨玻色子 \({len(rows)}\) 个，"
                 rf"再加泡利不相容限制的费米子 \({len(allowed)}\) 个。")
    if unit.count(old)+unit.count(alternate)!=1:
        return unit
    # With two available spin states, only singly occupied levels contribute
    # a choice. State this as a separate conditional count, not a new weighting
    # of the classroom occupancy model.
    weights = [prod(comb(2,k) for k in r) for r in allowed]
    spin_count = sum(weights)
    summary = (rf"可分辨粒子有 \({total}\) 个微观态；只计能级占据方案，玻色子有 \({len(rows)}\) 种，"
               rf"费米子有 \({len(allowed)}\) 种。若每级恰含两个等能自旋态且不限制总自旋投影，"
               rf"每种费米占据方案对应 \(\prod_i\binom{{2}}{{n_i}}\) 个微观态，合计 \({spin_count}\) 个。")
    if alternate in unit:
        prob = Fraction(sum(r[1] for r in allowed),n*len(allowed))
        spin_prob = Fraction(sum(r[1]*w for r,w in zip(allowed,weights)),n*spin_count)
        phrase = rf"能级 \(E\) 上的平均粒子数给出 \(p(E)\approx{float(prob):.3f}\)。"
        if unit.count(phrase)!=1 or len({r[0] for r in allowed})!=1:
            return unit
        unit = (unit.replace(phrase,rf"按课堂约定对占据方案等权，\(p(E)={prob}\approx{float(prob):.3f}\)。")
                .replace("量子粒子不可分辨时只组合不排列，同一组占据数只算一个状态。",
                         "以下先只计能级占据方案，不将同一方案中的粒子排列另计。")
                .replace("费米子要求每个能级最多两个粒子。","本例限制每个能级最多容纳两个费米子。"))
        summary += rf"若这些微观态等可能，则 \(p(E)={spin_prob}\)，而 \(p(0)\) 不变。"
    return (unit.replace(old,summary).replace(alternate,summary)
            .replace(rf"若粒子不可分辨，则只计组合、不计排列，微观态数减少为 \({len(rows)}\)。",
                     rf"若只计各能级的占据数，不区分粒子且不限每级人数，则有 \({len(rows)}\) 种占据方案。")
            .replace("若再要求粒子为费米子，则每个能级最多容纳两个粒子",
                     "对费米子，本例规定每个能级最多容纳两个粒子"))


def _sparse_count_table(unit,n,e,rows,weights,total):
    """Resolve a single missing occupation against both integer constraints and the slide."""
    if "占据方案 & 微观态数" not in unit or re.search(
            r"不可分辨|简并|至多|至少|额外|假设改|变式|判断|\\begin\{(?:proof|problem|exercise)\}",unit):
        return unit
    table = re.search(r"\\begin\{center\}\s*\\begin\{tabular\}\{c\|c\}\s*"
                      r"占据方案 & 微观态数\\\\\s*\\hline\s*([^%]+?)\\end\{tabular\}\s*\\end\{center\}",unit)
    if not table:
        return unit
    prefix = re.sub(r"\s+", "", unit[:table.start()])
    if not all(token in prefix for token in (
            rf"\({n}\)个可分辨粒子分布在\({e+1}\)个能级",
            rf"总能量固定为\({e}E\)",
            rf"\sum_{{i=0}}^{{{e}}}N_i={n},\qquad\sum_{{i=0}}^{{{e}}}iN_i={e}.",
            rf"\frac{{{n}!}}{{N_0!N_1!\cdotsN_{e}!}}")):
        return unit
    correct = dict(zip(rows,weights))
    listed = []
    for line in table[1].strip().splitlines():
        row = re.fullmatch(r"\\\((N_\d=\d(?:,\\? *N_\d=\d)*)\\\)\s*&\s*\\\((\d{1,6})\\\)(?:\\\\|[?？])?",line.strip())
        if not row:
            return unit
        vector = [0]*(e+1)
        seen = set()
        for i,k in re.findall(r"N_(\d)=(\d)",row[1]):
            if int(i)>e or i in seen:
                return unit
            vector[int(i)] = int(k)
            seen.add(i)
        listed.append(tuple(vector))
    missing = correct.keys()-set(listed)
    if (len(listed)!=len(rows) or len(missing)!=1 or set(listed[:-1])!=correct.keys()-missing
            or listed[-1] in correct):
        return unit
    listed[-1] = next(iter(missing))
    ordered = [correct[r] for r in listed]
    # Only replace the complete numeric derivation; leave other explanations untouched.
    tail = unit[table.end():]
    prob = re.search(r"(?m)^P_0=\\frac\{\\overline\{n\}_0\}\{N\}\s*"
                     r"=\\frac\{[\d.]+\}\{"+str(n)+r"\}\\approx[\d.]+\s*\\\]",tail)
    if not prob:
        return unit
    tail = tail[:prob.end()]
    displays = list(re.finditer(r"\\\[\s*(.*?)\s*\\\]",tail,re.S))
    if len(displays)!=6:
        return unit
    groups = {i:[w for r,w in zip(listed,ordered) if r[0]==i] for i in range(n-1,-1,-1)}
    weighted = sum(i*sum(ws) for i,ws in groups.items())
    p = Fraction(weighted,n*total)
    # Check an independent labelled-particle count before publishing either probability.
    if p != Fraction(comb(n+e-2,n-2),total):
        return unit
    note = re.search(r"上表最后一行需按约束核对：若 \\\(N_\d=\d\\\)，则总能量为 \\\(\d+E\\\)，不满足 \\\(\d+E\\\)。",tail)
    detail = re.search(r"其中 (?:\\\(N_0=\d\\\) 的方案有 \\\(\d+\\\) 种，对应 \\\([\d,]+\\\) 个微观态[；。])+",tail)
    sequence = rf"满足 \(\sum N_i={n}\)、\(\sum iN_i={e}\) 的方案共 \({len(rows)}\) 种，其微观态数依次为"
    if (not note or not detail or sequence not in tail or rf"在 \({total}\) 个微观态等概率" not in tail
            or "加权和" not in tail or not re.fullmatch(r"[\d,\\ .]+",displays[0][1])
            or not all(re.fullmatch(r"(?:\\Omega=)?[\d+]+=\d+\.",displays[i][1]) for i in (1,3))
            or not all(re.fullmatch(r"\\begin\{aligned\}(?:[\d\s&+.=(){}]|\\(?:left|right|approx|cdot|frac|quad|\\|overline\{n\}_0))+\\end\{aligned\}", displays[i][1])
                       for i in (2,4))
            or r"\overline{n}_0" not in displays[4][1]):
        return unit
    counts = sorted(Counter(ordered).items())
    sums = "+".join(rf"{i}\cdot {sum(ws)}" for i,ws in groups.items() if i and ws)
    values = [
        (r"\begin{array}{c|"+"r"*len(counts)+"}W & "+" & ".join(str(w) for w,k in counts)
         +r"\\ \hline\text{方案数} & "+" & ".join(str(k) for w,k in counts)+r"\end{array}"),
        r"\Omega="+"+".join(rf"{k}\cdot {w}" for w,k in counts)+f"={total}.",
        rf"\sum N_0W={sums}={weighted}.",
        rf"\sum W=\binom{{{n+e-1}}}{{{n-1}}}={total}.",
        rf"\overline{{n}}_0=\frac{{{weighted}}}{{{total}}}\approx {weighted/total:.4f}.",
        rf"P_0=\frac{{\overline{{n}}_0}}{{{n}}}=\frac{{{p.numerator}}}{{{p.denominator}}}\approx {float(p):.4f}.",
    ]
    for match,value in reversed(list(zip(displays,values))):
        tail = tail[:match.start(1)]+value+tail[match.end(1):]
    last = ",".join(rf"N_{i}={k}" for i,k in enumerate(listed[-1]) if k)
    tail = (tail.replace(note[0],rf"例如 \({last}\) 且其余占据数为零时，有 \({ordered[-1]}\) 种排列。")
            .replace(sequence,sequence.replace("其微观态数依次为",r"按权重 \(W\) 统计各组方案数："))
            .replace(detail[0],r"按 \(N_0\) 从大到小分组，各组的微观态数依次为 \("+
                     ",".join(str(sum(ws)) for ws in groups.values())+r"\)。"))
    array = _count_table(listed,ordered).replace("n_","N_")
    return unit[:table.start()]+"\\[\n"+array+"\n\\]"+tail+unit[table.end()+prob.end():]


def _sum_assignments(unit, n, e, total):
    """One multinomial counts assignments to fixed levels, not all allowed occupancies."""
    if ("可分辨粒子" not in unit or "分配方案数" not in unit or
            re.search(r"固定占据|给定占据|是否|反例|辨析|错误|判断正误", unit)):
        return unit
    formula = re.compile(r"(?m)^([ \t]*)(\\frac\{" + str(n) +
                         r"!\}\{n_0!\\,n_1!\\cdots\})=" + str(total) + r"(?=[.,]?\s*\\\])")
    found = list(formula.finditer(unit))
    if len(found) != 1:
        return unit
    m = found[0]
    context = re.sub(r"\s|\\,", "", unit[m.end():m.end()+250])
    if not all(x in context for x in (rf"\sum_in_i={n}\)", rf"\sum_iin_i={e}\)")):
        return unit
    prefix = rf"\sum_{{\substack{{\sum_i n_i={n}\\\sum_i i n_i={e}}}}}"
    return unit[:m.start(2)] + prefix + unit[m.start(2):]


def repair_counting(tex, lecture):
    """Reject ungrounded counts only for the repeated, explicitly linked slide example."""
    if not lecture or not any(s in tex for s in (r"\text{占据方案","种占据方案","占据方案只有","占据方案共","占据方案 & 微观态数")):
        return tex
    data = _counting_source(lecture)
    if not data:
        return tex
    n,e,rows,weights,total,quantum = data
    normalized = tex.replace("\r\n","\n")
    units = re.split(r"(?m)(?=^\\(?:sub)*section\*?\{)",normalized)
    blocked = re.compile(r"反例|错误示范|判断正误|假如|另设|额外约束|不等权|非等权|\\begin\{(?:quote|verbatim|lstlisting|minted)\}")
    for i,unit in enumerate(units):
        if not blocked.search(unit):
            units[i] = _labelled_counts(unit,n,e,rows,weights,total)
            units[i] = _sum_assignments(units[i],n,e,total)
            units[i] = _sparse_count_table(units[i],n,e,rows,weights,total)
            units[i] = _slide_multiplicities(units[i],n,e,rows,weights,total)
            units[i] = _grouped_ground_mean(units[i],n,rows,weights,total)
            units[i] = _weighted_mean(units[i],n,rows,weights,total)
            if quantum:
                units[i] = _spin_count_summary(units[i],n,e,rows,total)
    if quantum:
        for i,unit in enumerate(units[:-2]):
            if ("种占据方案" in unit and "平均粒子数按能量的分布" in units[i+1]
                    and not blocked.search(unit+units[i+2])):
                pair = _quantum_counts(unit,units[i+2],n,e,rows,weights,total)
                if pair:
                    units[i],units[i+2] = pair
    result = "".join(units)
    if result==normalized or _STAMP.findall(tex)!=_STAMP.findall(result):
        return tex
    return result.replace("\n","\r\n") if "\r\n" in tex else result


def complete_table(tex):
    """Supply a skipped worked comparison only under matching discrete assumptions."""
    titles = list(_TITLE.finditer(tex))
    if len(titles)!=1 or "各能级概率（按占据方案等权）" in tex:
        return tex
    start = titles[0].start()
    stem = tex[max(0,tex.rfind(r"\subsection{",0,start)):start]
    params = _verified_prefix(stem)
    after = tex[start:]
    anchor = "其余能级的概率由同样方法得到"
    if (not params or params[1]>9 or after.count(anchor)!=1
            or "每个能级至多两个粒子" not in stem or "等权占据方案" not in after
            or re.search(r"反例|待核|不等权|自旋简并|\\begin\{tabular",after[:after.index(anchor)])):
        return tex
    n,energy = params
    data = comparison(n, energy)
    if not data:
        return tex
    nb,nf,values = data
    if not (rf"占据方案共 \({nb}\) 个" in stem and rf"占据方案只有 \({nf}\) 个" in stem):
        return tex
    pos = tex.find('\n',start+after.index(anchor))
    if pos<0:
        return tex
    table = [r"\noindent\textbf{各能级概率（按占据方案等权）}　可分辨粒子按编号分配向量等权；玻色子和费米子按课堂简化模型对允许的占据方案等权，费米子每级至多两个，不另计自旋排列。",
             r"\begin{center}",r"\small",r"\begin{tabular}{l"+"r"*(energy+1)+"}",
             r"\toprule",r"能量 \(iE\) & "+" & ".join(map(str,range(energy+1)))+r" \\",r"\midrule"]
    for label,series in zip(("可分辨粒子","玻色子","费米子"),values):
        table.append(label+" & "+" & ".join(f"{float(x):.4f}" if x else "0" for x in series)+r" \\")
    table.extend([r"\bottomrule",r"\end{tabular}",r"\end{center}"])
    return tex[:pos]+"\n"+"\n".join(table)+tex[pos:]
