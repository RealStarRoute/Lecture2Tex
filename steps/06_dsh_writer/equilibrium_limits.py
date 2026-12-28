"""Check local limit descriptions against explicit statistical physics equations."""
import re


_SCOPE = re.compile(r"(?m)(?=^\\(?:chapter|(?:sub)*section|paragraph)\*?\{)")
_ENERGY = r"(?:\\(?:var)?epsilon(?:_i)?|E)"
_MU = r"(?:E_(?:F|\{\s*(?:\\mathrm\s*)?\{?F\}?\})|\\mu)"
_BE = r"(?:BE|玻色(?:[-–—]?爱因斯坦)?)\s*(?:曲线|分布)"
_START = r"(?m)(?:^|(?<=[。；])|(?<=\}\{))[ \t]*"
_LEFT = re.compile(
    _START + rf"(?P<label>{_BE})(?:位于最上方，)?在\s*"
    rf"\\\(\s*(?P<e>{_ENERGY})\s*<\s*(?P<mu>{_MU})\s*\\\)\s*"
    r"(?:区域|时|一侧)(?:指数因子小于\s*\\\(1\\\)，分母可趋于零，故平均占据数可|急剧上升并|向上)?"
    r"趋[于向]无穷大(?:，并非有限值)?(?=[。；])")
_ORIGIN = re.compile(
    _START + r"BE\s*曲线在\s*\\\(E\s*=\s*0\\\)\s*处取有限值\s*\\\(\d+(?:\.\d+)?\\\)"
    r"(?:\s*并随\s*\\\(E\\\)\s*增大单调下降)?；"
    r"MB\s*曲线在\s*\\\(E\s*=\s*0\\\)\s*处大于\s*\\\(\d+(?:\.\d+)?\\\)"
    r"(?:\s*并更快下降)?(?=[。；])")
_ZERO = re.compile(
    _START + r"(?P<connect>因此\s*|故\s*)?\\\((?:E|x)\s*=\s*0\\\)\s*处(?:对应|为)"
    r"(?:“比正无穷大温度更高”的)?(?:负|正)无穷大温度(?=[，。；])")


def _flat(source):
    # Only for matching evidence, never emit this normalized TeX.
    source = re.sub(r"(?m)(?<!\\)%.*$", "", source)
    source = re.sub(r"\s+|\\(?:left|right|[!,])", "", source)
    source = re.sub(r"\\mathrm\{([A-Za-z]+)\}", r"\1", source)
    source = re.sub(r"_\{(?:\\mathrm)?([FBi])\}", r"_\1", source)
    return source.replace(r"\dfrac", r"\frac").replace(r"\varepsilon", r"\epsilon")


def _statistics(unit, flat):
    if (r"f_{FD}(E)=\frac{1}{e^{(E-E_F)/(k_BT)}+1}" in unit
            and r"\overline n(E_F)=\frac{1}{e^{0}+1}=\frac12" in unit
            and not re.search(r"反例|误区|错误|辨析|是否|[?？]|\\verb|%",unit)):
        for description in ("占据概率为一半，即该能级上的占据概率为一半",
                            r"平均占据数为 \(\frac12\)，即该能级的平均占据数为一半"):
            unit = unit.replace(r"在 \(E_F\) 处"+description+"。",
                                r"在 \(T>0\) 时，能量为 \(E_F=\mu(T)\) 的单粒子态只能空着或被一个电子占据，"
                                r"其平均占据数等于该态的占据概率，均为 \(1/2\)。")
    # Verify both the denominator and the sign convention. The zero-energy
    # exception for BE requires a separate nonconserved-particle assumption.
    law = re.search(
        r"\\frac\{1\}\{\\exp\(\\frac\{(?:\\epsilon(?:_i)?|E)-(?P<mu>E_F|\\mu)\}"
        r"\{k(?:_B)?T\}\)\+\\eta\}", flat)
    if not law or not re.search(r"-1&\(BE\)", flat) or re.search(
            r"负温|T(?:<|\\lt)0|反例|误区|错误|辨析|是否|[?？]", flat):
        return unit

    # A chemical potential in the unified law is not a Fermi level for
    # bosons. A per-state occupancy also has no inverse-energy dimension.
    if (law["mu"] == "E_F" and "0&(MB)" in flat and "1&(FD)" in flat
            and "平均" in unit and r"\frac{\epsilon_i-E_F}{kT}" in flat):
        unit = unit.replace(r"统一写成含费米能级 \(E_{\mathrm F}\) 的式子",
                            r"统一写成下式，课件用 \(E_{\mathrm F}\) 表示各体系的化学势 \(\mu\)，"
                            r"仅对费米体系称费米能级")
        if ("各分布均正比于玻尔兹曼因子" in unit and "态密度" not in unit
                and not re.search("概率密度|常数态密度|假定|反例", unit)):
            unit = unit.replace(
                r"f_{\mathrm{MB}}(E)=\frac{1}{\int e^{-E/kT}\,dE}\,e^{-E/kT}\propto e^{-E/kT}",
                r"f_{\mathrm{MB}}(E)=e^{(\mu-E)/(kT)}\propto e^{-E/kT}")
            if r"f_{\mathrm{MB}}(E)=e^{(\mu-E)/(kT)}" in unit:
                unit = unit.replace("各分布均正比于玻尔兹曼因子",
                                    r"单态平均占据数正比于玻尔兹曼因子，求能量概率密度还需乘态密度再归一化")

    def direction(match):
        e, mu = match["e"], match["mu"]
        if _flat(mu) != law["mu"]:
            return match[0]
        return (rf"{match['label']}在正温下要求 \({e}>{mu}\)，"
                rf"当 \({e}\to {mu}^{{+}}\) 时分母趋于 \(0^{{+}}\)，平均占据数趋于无穷大")

    unit = _LEFT.sub(direction, unit)
    if "0&(MB)" in flat and "+1&(FD)" in flat:
        # One thermal energy is not a small-occupation criterion.
        unit = re.sub(
            _START + rf"三条曲线在\s*\\\((?P<e>{_ENERGY})\s*>\s*(?P<mu>{_MU})\+kT\\\)"
            r"\s*的高能区趋于重合。",
            lambda m: (rf"在高能极限 \({m['e']}-{m['mu']}\gg kT\) 下，三条曲线趋于重合。"
                       if _flat(m["mu"]) == law["mu"] else m[0]), unit)
    if (r"0&(MB)" in flat
            and re.search(r"\\frac\{1\}\{B\\exp\((?:\\epsilon(?:_i)?|E)/k(?:_B)?T\)\+\\eta\}", flat)
            and re.search(r"BE分布中(?:如果|若)?粒子数不守恒，则\\\(" +
                          re.escape(law["mu"]) + r"=0\\\)", flat)
            and not re.search(r"B(?:>|<|\\ne)1|B=\d*[2-9]", flat)):
        unit = _ORIGIN.sub(lambda _: (
            r"粒子数不守恒时，BE 曲线取 \(B=1\)，在 \(E\to 0^{+}\) 时发散；"
            r"MB 曲线在 \(E=0\) 处取有限值 \(1/B\)（此处用 MB 自身的参数），随能量增大而下降"), unit)
    return unit


def _two_levels(unit, flat):
    if (r"x=\frac{E}{N\epsilon}" not in flat
            or r"(1-x)\ln(1-x)+(1+x)\ln(1+x)" not in flat):
        return unit
    # Only the exact entropy plot. Keep local quadratic approximations.
    unit = re.sub(
        r"(PPT：熵[^。\n]{0,40}随能量[^。\n]{0,28}变化的)倒抛物线(?=，峰值)",
        lambda m: m[0] if re.search(r"近似|附近|展开", m[0]) else m[1] + "凹曲线", unit)
    if (re.search(r"(?:\\frac1T|\\frac\{1\}\{T\}|1/T)="
                  r"\\frac\{k(?:_B)?\}\{2\\epsilon\}\\ln\\frac\{1-x\}\{1\+x\}", flat)
            and not re.search("反例|误区|错误|辨析|是否", unit)):
        def at_zero(m):
            before = _flat(unit[max(0, m.start()-320):m.start()])
            if all(t in before for t in (r"T\to+\infty", r"T\to-\infty")):
                return r"\(E=0\) 处 \(1/T=0\)，仅在从高能侧逼近时有 \(T\to-\infty\)"
            return ((m["connect"] or "") +
                    r"\(E=0\) 处 \(1/T=0\)，从低能侧和高能侧逼近时，"
                    r"\(T\) 分别趋于 \(+\infty\) 和 \(-\infty\)")

        unit = _ZERO.sub(at_zero, unit)
    return unit


def repair(tex: str) -> str:
    parts = _SCOPE.split(tex)
    for i, part in enumerate(parts):
        if not re.search(r"反例|误写|错误|辨析|判断正误|\\verb|\\begin\{(?:minted|lstlisting|verbatim)\}|(?m:^\s*%(?! packets:))",part):
            if "量子粒子" in part and "费米子" in part and "玻色子" in part:
                part = part.replace("量子粒子不可分辨，原因是波粒二象性：波函数交叠时无法区分粒子。",
                                    "全同量子粒子不可分辨：交换标签不改变物理态。波函数交叠会使交换效应显著，异种粒子仍可区分。")
                part = part.replace("因此对不可分辨粒子只作组合、不作排列。",
                                    "计数时，单纯交换全同粒子的标签不产生新微观态。")
            if "BE" in part and "MB" in part and ("FD" in part or "费米" in part) and "分布" in part:
                part = part.replace("MB 分布介于两者之间。",
                                    r"仅当比较相同的 \(x=(E-\mu)/(k_BT)>0\) 时，才可直接由分母得到 "
                                    r"\(f_{\rm FD}<f_{\rm MB}<f_{\rm BE}\)。")
                part = part.replace("MB 曲线介于其间。",
                                    "若各体系的化学势不同，MB 曲线与 FD 曲线可以相交。")
            if "负温度" in part and "“觉者”" in part:
                part = part.replace("“觉者”：能量越少越愿意给予，曲线斜率为负。",
                                    "“觉者”：熵随能量增加而下降，转出少量能量会使自身熵增大。")
                part = part.replace("对“觉者”系统，能量越少越愿意给予。",
                                    "对“觉者”系统，熵随能量增大而减小。")
                part = part.replace("“觉者”能量越少越愿意给予，“正常人”能量越高越愿意给予。",
                                    r"“觉者”的熵斜率为负，“正常人”的为正。初始热流由负温方流向正温方，使两方熵都增大；斜率异号时不能达到内点热平衡。")
                if "热平衡" in part and "守财奴" in part:
                    part = part.replace("若其温度始终低于对方则持续索取能量，直至把对方能量吸光，不能形成稳定平衡。",
                                        r"若其温度较低则起初吸热。总能量固定时，同温点的总熵二阶导数为 "
                                        r"\(-(1/C_++1/C_-)/T^2\)。若两方热容满足 \(0<C_+<|C_-|\) 且 \(C_-<0\)，则该点局部稳定。")
                    part = part.replace("两个“守财奴”系统同样无法平衡；一个持续给予、一个持续索取，也无法平衡。",
                                        "若两方热容均为负，则同温内点是总熵极小点，热平衡不稳定。")
            if "分子动能的统计平均值" in part and "能量量纲" in part and "方均根" not in part:
                part = part.replace(r"\frac{1}{2}mv^2=\frac{3}{2}kT.",
                                    r"\frac{1}{2}m\langle v^2\rangle=\frac{3}{2}kT.")
            if "不确定性原理" in part and r"\Delta p_x\,\Delta x" in part and "理想气体" in part:
                part = part.replace(r"对理想气体，热运动满足",
                                    r"在气体静止系中，\(\langle p_x\rangle=0\)。按经典均分定理估算热运动尺度，")
                part = part.replace(r"\frac{p_x^2}{2m}=E_k=\frac{1}{2}k_{\mathrm B}T",
                                    r"\frac{(\Delta p_x)^2}{2m}=\frac{\langle p_x^2\rangle}{2m}=\frac{1}{2}k_{\mathrm B}T")
                part = part.replace(r"其中 \(\lambda=h/p_x\)，而 \(p_x^2/(2m)=k_{\mathrm B}T/2\)",
                                    r"取典型动量 \(\Delta p_x=\sqrt{mk_{\mathrm B}T}\)，对应波长为 \(h/\Delta p_x\)")
            if "负热容" in part and "负温度" in part and "斜率" in part:
                part = part.replace("它与上述类比中的负斜率情形不同。",
                                    r"固定体积和粒子数时，熵对能量的斜率为 \(1/T\)，负斜率正对应负温度。"
                                    r"负热容则表示能量增加时温度下降，二者不能混同。")
            if "单态平均占据数" in part and "BE" in part and "FD" in part:
                part = part.replace("三种分布函数（$BE$、$MB$、$FD$）随能量变化的概率曲线",
                                    "三种分布函数（$BE$、$MB$、$FD$）随能量变化的平均占据数曲线")
        if not re.search(r"\\(?:verb|begin\{(?:lstlisting|minted|verbatim))|反例|辨析|误写|错误|[?？%]", part.split(r"\begin{remark}")[0]):
            if "等温大气" in part and "分子数密度" in part:
                part = part.replace("分子动能一定，只需考虑重力势能的变化",
                                    "各高度分子的动能分布相同，比较数密度时只需考虑重力势能的变化")
            if "双势阱" in part and r"E_A=U_{A^*}-U_A" in part:
                part = part.replace(r"势垒高度为 \(U_{A^*}\)",r"顶部势能为 \(U_{A^*}\)")
                if r"U_A=U_B" in part:
                    part = part.replace("从亚稳态经不稳定态到另一稳态的过程","从一个势阱经过渡态进入等深势阱的过程")
                if r"\int_{E_A}^{\infty}n_E" in part and r"=A\exp\!\left(-\frac{E_A}{kT}\right)" in part:
                    part = part.replace(r"按能量分布的杂质原子数密度，\(A\) 为归一化常数。",
                                        r"按能量分布的杂质原子数密度。\(A\) 是从尾积分中提出指数因子后的前因子，"
                                        r"可随温度和势垒变化。若非负能量服从归一化纯指数分布，则 \(A=1\)。")
                    if "尝试频率" not in part:
                        part = part.replace("而不是单位时间的跳跃频率。",
                                        r"而不是单位时间的跳跃频率。在独立尝试模型中，跳跃频率等于尝试频率乘以单次成功概率。")
            if "费米能级" in part and "FD" in part:
                part = part.replace(r"对常见金属，\(E_F\cong2.0\ \mathrm{eV}\)。",
                                    r"这里以 \(E_F\cong2.0\ \mathrm{eV}\) 为例，具体数值因材料而异。")
        parts[i] = part
        if not any(word in part for word in ("BE", "两能级", "玻色", "f_{FD}")):
            continue
        flat = _flat(part)
        if "BE" in flat or "f_{FD}" in part:
            part = _statistics(part, flat)
        if "两能级" in flat:
            part = _two_levels(part, flat)
        parts[i] = part
    return "".join(parts)
