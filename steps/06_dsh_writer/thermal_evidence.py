"""Short sign and stability checks for the writer, scoped to the current lecture chapter."""
from __future__ import annotations

import re


def guidance(text: str) -> str:
    """Return verification hints, never an answer key or extra lecture material."""
    core = text.rpartition("本章完整证据")[2]
    core = re.split(r"(?m)^END\s*$", core, maxsplit=1)[0]
    entropy = "熵" in core
    contact = bool(re.search(r"热平衡|热接触|热交换|热传递|传热|能量转移|热物体|温度相等", core))
    negative_t = bool(re.search(r"负(?:的)?(?:绝对)?温度(?!系数|传感)|负温态|(?:粒子数|布居)反转", core)
                      and (entropy or contact or re.search(r"正温度|两能级|能级.{0,5}上[限界]", core)))
    negative_c = bool(re.search(r"负(?:的)?(?:比热容|热容量?)|(?:比热容|热容)为负", core))
    sign = negative_t or negative_c or (entropy and contact)
    hints = []
    if sign:
        hints.append("固定各自V,N、孤立两系只交换热时，记g=∂S/∂E=1/T。若微量q>0从1给2，"
                     "则dE₁=−q，dE₂=+q，dS总=(g₂−g₁)q。自发放热方g较小；沿用题设正方向。")
        if re.search(r"慷慨|贪婪|吝啬|给予意愿", core):
            hints.append("类比按斜率g核对；若g随E增大而减小，则E越高越倾向放热，勿把吸收与给出颠倒。")
    if negative_t:
        hints.append("负温看g<0，跨正负温不按T数值排序。沿曲线dT/dE=−S″/g²；"
                     "初始热流不能推出能量耗尽或寿命。")
    if negative_c or (sign and re.search(r"稳定.{0,4}平衡|平衡.{0,4}稳定", core)):
        hints.append("等温仅为内点驻值条件。等温处S总″=−(1/C₁+1/C₂)/T²"
                     "（有限非零定容热容与温度），负则局部稳定，正则不稳，零另判。负热容不等于负温。")
    if entropy and re.search(r"熵增(?:加)?原理|熵.{0,20}单调|单调.{0,20}熵|熵.{0,10}永不减少", core):
        hints.append("末态熵最大不证明过程单调；逐步核对孤立系dS总≥0，变温时积分，平衡允许取等。")
    if sign and re.search(r"分子.{0,6}动能.{0,6}平均|平均(?:平动)?动能|方均根速率", core):
        hints.append("经典三维分子平均平动动能是m⟨v²⟩/2=3kT/2，非瞬时值。")
    if not hints:
        return ""
    return "仅核对本章已有推导，保留原题和开放问题，不补答案。"+"".join(hints)


# A negative slope and a decreasing slope are different pieces of evidence.
# Never infer the latter (heat capacity sign) from the former (temperature sign).
_PROTECTED = re.compile(
    r"\\(begin|end)\{(?:problem|exercise|example|question|quote|quotation|verbatim|"
    r"lstlisting|figure|table|center|choices|enumerateQuestions)\*?\}")
_EXCLUDE = re.compile(
    r"[？?]|判断正误|是否|不正确|不成立|错误|误区|谬误|辨析|反例|误写|作业|请选择|"
    r"并非|不应|不是|假设|若认为|有人|老师|讲者|原话|引述|反驳|以下说法|下列说法|选择题|"
    r"不一定|未必|不可据此|不能说|不可说|不能认为|错误地|不意味着|原命题|说法如下|判断下列|"
    r"\\(?:caption|verb|texttt|includegraphics|label)\b|「|『|“[^”]*越[^”]*”")
_HEADER = re.compile(r"\s*\\((?:sub)*section)\*?\{([^}]*)")
_SLOPE = re.compile(r"(?<![A-Za-z0-9+-])(?:1/T=dS/dE|dS/dE=1/T)(?![A-Za-z_0-9^+*/-])")
_FALL = re.compile(r"斜率(?:1/T)?随(?:能量|E)(?:增大|增加|升高)而?(?:逐渐)?(?:减小|降低|递减)")
_RISE = re.compile(r"斜率(?:1/T)?随(?:能量|E)(?:增大|增加|升高)而?(?:逐渐)?(?:增大|提高|递增)"
                   r"|随(?:能量|E)增加而上升且斜率逐渐增大")
_ALIAS = re.compile(r"“([\u4e00-\u9fff]{1,10})”")
_GIVE = r"(?:越愿意(?:给予|给出|放热)|(?:给出|给予|释放)(?:能量)?的意愿越强)"


def _math(s: str) -> str:
    """Normalize witnesses only. Do not reconstruct TeX from normalized text."""
    s = re.sub(r"\\(?:left|right|[,!;()])|\s+|\$", "", s).replace(r"\dfrac", r"\frac")
    s = re.sub(r"\\frac(?:1|\{1\})(?:T|\{T\})", "1/T", s)
    return s.replace(r"\frac{dS}{dE}", "dS/dE").replace(r"\frac{\partialS}{\partialE}", "dS/dE")


def _witness_rows(rows):
    depth = 0
    excluded_level = None
    for line in rows:
        row = re.split(r"(?<!\\)%", line, 1)[0]
        protected = depth > 0
        for edge in _PROTECTED.finditer(row):
            protected = True
            depth = max(0, depth + (1 if edge[1] == "begin" else -1))
        title = _HEADER.match(row)
        if title and not protected:
            if excluded_level is None or len(title[1]) <= excluded_level:
                excluded_level = len(title[1]) if _EXCLUDE.search(title[2]) else None
        yield "" if protected or excluded_level or _EXCLUDE.search(row) else row


def _branches(rows):
    """Bind curvature to a single named curve, never to a neighbouring example."""
    negative, decreasing, increasing, positive = set(), set(), set(), set()
    for i, line in enumerate(rows):
        names = _ALIAS.findall(line)
        if len(set(names)) != 1:
            continue
        name = names[0]
        # Only an immediately following continuation of the same paragraph.
        span = line[line.index("“" + name + "”"):]
        if _HEADER.match(line):
            continue
        for more in rows[i+1:i+11]:
            if not more.strip():
                continue
            if _HEADER.match(more) or not re.search(r"(?:^|\{)(?:图中曲线|其曲线|该曲线)", more):
                break
            span += more.split("。", 1)[0].split("“", 1)[0]
            break
        span = _math(span)
        if re.search(r"斜率为负|dS/dE<0|T<0", span):
            negative.add(name)
        if re.search(r"斜率为正|dS/dE>0|T>0|随能量增加而上升", span):
            positive.add(name)
        if _FALL.search(span):
            decreasing.add(name)
        if _RISE.search(span):
            increasing.add(name)
    return (negative & decreasing) - increasing - positive, increasing - decreasing, positive - negative


def _fix_direction(m):
    """A hotter donor has a smaller 1/T. On a decreasing negative branch its E is larger."""
    part = m[0]
    part = re.sub(r"(\\\(T\\\)\s*)越小，?(?=" + _GIVE + ")", r"\1越接近 \\(0^-\\)，", part)
    part = re.sub(r"能量越少(?=" + _GIVE + ")", "能量越多", part)
    return re.sub(r"(能量越多越愿意(?:给予|给出)，即\s*\\\(T\\\)\s*)越小", r"\1越大", part)


def _repair_region(rows, start, end, context):
    proof = _math("\n".join(context))
    if not _SLOPE.search(proof):
        return
    additive = (re.search(r"(?:E_2=E-E_1|dE_1=-dE_2)(?![+\-])", proof)
                and re.search(r"S=S_1\(E_1\)\+S_2\(E_2\)(?![+\-])", proof))
    equilibrium = additive and re.search(r"最大熵分布|总熵取极大|平衡态是熵最大|平衡时总熵最大", proof)
    analogy = (re.search(r"1/T(?:对应|表示|即)(?:贪婪或)?吝啬度", proof)
               and re.search(r"给出能量的意愿|能量的意愿越强", proof)
               and not re.search(r"1/T(?:对应|表示|即)慷慨度", proof))
    negative, convex, positive = _branches(context) if analogy and equilibrium else (set(), set(), set())
    rate = re.search(r"\\frac\{dS\}\{dt\}=[^\n.。]{1,160}\\frac\{dE_[12]\}\{dt\}>0", proof)
    inversion = ("两能级" in proof and "T<0" in proof and "T>0" in proof
                 and "N_0<N_1" in proof and "N_0>N_1" in proof and "上限" in proof)
    kinetic = (re.search(r"分子动能的统计平均|分子平均平动动能", proof)
               and re.search(r"自由度平均动能为kT/2", proof)
               and not re.search(r"均根|根均方|v_(?:rms|\\mathrm)|特征速率", proof))
    for i in range(start, end):
        row = rows[i]
        if not row or _HEADER.match(row):
            continue
        if kinetic and re.search(r"转化(?:为能量|因子)|平均平动动能", row):
            row = re.sub(r"(\\d?frac\{1\}\{2\}m)v\^2(?=\s*=\s*\\d?frac\{3\}\{2\}kT\\\))",
                         r"\1\\overline{v^2}", row)
        if equilibrium and "若把" in row and re.search(r"若把1/T换成T，", _math(row)):
            row = re.sub(r"则能量将?从高温处流向低温处(?=，与常识相反)",
                         "则自发传热将从新温标数值较小处流向较大处", row)
        if equilibrium and "负热容" in proof and not re.search(r"正热容|严格凹|均为凹|斜率(?:均|都)递减|均为正", row):
            row = re.sub(r"(若(?:两者|两系统)(?:在某个能量分配处)?斜率相等，)则(?:可|能|必然|一定)形成稳定热平衡",
                         r"\1则只得到内点驻值条件，稳定还要求总熵在此取局部极大", row)
            for name in convex:
                row = re.sub(rf"两个“{name}”(系统)?能否(?:稳定)?平衡(?:还)?(?:需看|取决于)具体曲线(?:，不能仅由类比断言)?(?=[。；])",
                             f"两个“{name}”的熵曲线斜率都严格递增，等温内点是总熵极小点，因而不稳定", row)
                row = re.sub(rf"若与(“([\u4e00-\u9fff]+)”)接触，{name}不断索取，\2不断给予，难以在某个点稳定平衡",
                             r"若与\1接触，能否稳定平衡须检验等温处总熵是否取局部极大", row)
                if name in positive and f"“{name}”" in row:
                    for other in negative:
                        row = re.sub(rf"若与“{other}”(?:热)?接触，一方(?:不断|持续)给予、另?一方(?:不断|持续)索取，也?难(?:以)?平衡",
                                     f"若与“{other}”接触，初始热流由负温方流向正温方，后续须跟踪两边斜率", row)
        if analogy:
            row = re.sub(r"(斜率\s*\\\(\\d?frac\{dS\}\{dE\}=\\d?frac(?:1|\{1\})(?:T|\{T\})\\\)\s*类比)慷慨程度",
                         r"\1吝啬程度", row)
            if "吝啬度" in row:
                row = re.sub(r"温度越高，?越(?:贪婪|吝啬)(?=[，。；])", r"越热，\\(1/T\\) 越小，越不贪婪", row)
        for name in negative:
            if f"“{name}”" not in row:
                continue
            row = re.sub(rf"“{name}”(?:(?!\\tsmarkcopy)[^“。]){{0,120}}", _fix_direction, row)
            if any(f"“{other}”" in row for other in positive):
                row = re.sub(r"(?:二者|两者)(?:热)?接触时，(?:一方持续给予、另一方持续接受，难以形成稳定平衡；)?"
                             r"(?:若一方不断索取而另一方不断给予，)?最终会把能量(?:吸光|耗尽)",
                             "二者接触之初负温一方向正温一方放热，不能由初始热流断言最终耗尽能量", row)
        if rate and equilibrium:
            row = re.sub(r"(大于初态熵|平衡态是熵最大的分布|平衡时熵最大)，(?:故|所以|因此)(?:从不平衡态到平衡态的演化中)?(?:系统)?总熵单调(?:递增|增加)",
                         r"\1。自发传热时由瞬时熵增率为正可知总熵递增，达到平衡时熵增率为零", row)
        if inversion and "粒子数反转" in row and not re.search(r"耦合|弛豫|寿命|本实验", row):
            row = re.sub(r"负温度(?:只出现在|只能是)粒子数反转(?:态|这种非稳定系统)"
                         r"(?:，是(?:极特殊、极罕见情形下的)?(?:一种)?|的)(?:亚稳平衡态|短暂平衡态中(?:，是特殊情形)?)",
                         "这里的粒子数反转对应负温度，仅凭布居关系不能判断该状态的寿命", row)
        if inversion and "1/T=(dS/dE)_{V,N}" in proof and "都会导致熵增" in row:
            row = row.replace("能量多起来、", "正温下固定体积和粒子数增加能量、")
        rows[i] = row


def repair_signs(text: str) -> str:
    """Require explicit thermal identities in this or an adjacent thermal section."""
    if "熵" not in text or "温度" not in text:
        return text
    lines = text.splitlines(keepends=True)
    rows = list(_witness_rows(lines))
    edges = [0] + [i for i, line in enumerate(lines) if i and re.match(r"\s*\\section\*?\{", line)] + [len(rows)]
    regions = [bool(re.search(r"热接触|热平衡|负温度|热容|熵增|温度定义", "".join(rows[a:b])))
               for a, b in zip(edges, edges[1:])]
    proof = rows.copy()
    for j, active in enumerate(regions):
        if active:
            lo = edges[j-1] if j and regions[j-1] else edges[j]
            hi = edges[j+2] if j+1 < len(regions) and regions[j+1] else edges[j+1]
            _repair_region(rows, edges[j], edges[j+1], proof[lo:hi])
    return "".join(row + line[len(old):] for line, old, row in zip(lines, proof, rows))


# Additional checks apply only to complete author statements. Never edit the
# example or the lecturer's questions, even if a neighbouring answer is wrong.
_STAMP = re.compile(r"(\\tsmarkcopy\{[\d:]+\}\{)([^\n]*?)(\})(?=\\tsmarkcopy|[ \t\r]*$)")
_NO_ASSERTION = re.compile(
    r"若非|无法判断|辨别|反问|提问|题设|题目|判断题|试判断|试问|能否|为何|为什么|会不会|"
    r"哪些|哪一|可以吗|如何|难道|下列|判定正误|误解|误认为|其实|如下说法|有同学|开玩笑|"
    r"以下命题|不一定|不必然|不总是|命题为假|原文|引用|某人认为|反驳|可否")
_DONATION = re.compile(
    r"“([\u4e00-\u9fff]{1,8})”(?:模型|系统)?的?(?:熵[-—]能关系|曲线)[^。]{0,20}"
    r"熵随能量(?:增加|增大)而?减小，(?:曲线向下凹，)?斜率的?绝对值随能量(?:增加|增大)而?增大")
_CONTACT = re.compile(
    r"(?:若|当)与另(?:一|一个|一正热容)系统热接触(?:时)?，"
    r"([\u4e00-\u9fff]{1,8})系统能量越高越倾向于索取，另一方不断给出能量，"
    r"二者难以在有限能量处达到斜率相等的稳定平衡；\1系统会持续吸收能量直至对方能量耗尽(?:或自身达到能量上限)?。")
_DEPLETION = re.compile(
    r"(([\u4e00-\u9fff]{1,8})系统能量减少时熵增加，([\u4e00-\u9fff]{1,8})系统能量增加时熵也增加，总熵增加)；"
    r"\2系统持续给出能量直至能量下限，难以与\3系统在有限能量处达到稳定平衡。")
_FOLD = r"(?:线性)?(?:聚合物|高分子)(?:分子|链)?(?:的)?(?:折叠|卷曲)"
_INCREASE = re.compile(
    r"(?:(?:粒子数|能量|体积)(?:增多|增大|增加)|(?:多原子)?分子分解|、|和|以及|" + _FOLD +
    r"){1,20}等?(?:都|均|一定)(?:会|能)?(?:使系统更加无序，从而)?(?:导致|使|引起)(?:系统)?熵增(?:加)?。")



_KINETIC_EXAMPLE = (r"\\\(\\d?frac\{1\}\{2\}m(?:v\^2|\\overline\{v\^2\})"
                    r"\s*=\s*\\d?frac\{3\}\{2\}kT\\\)")
_ENERGY_SCALE = re.compile(
    r"若\s*\\\(S\\\)\s*的定义中不乘以\s*\\\(k\\\)，则\s*\\\(T\\\)\s*将具有能量的量纲，"
    r"可用\s*\\\(T\\\)\s*来标度能量；此时\s*" + _KINETIC_EXAMPLE +
    r"\s*中的\s*\\\(k\\\)\s*应理解为把温度转化为能量的因子。")
_CONVERSION = re.compile(
    r"例如\s*" + _KINETIC_EXAMPLE + r"\s*中，\\\(k\\\)\s*相当于把温度转化为能量的因子"
    r"(?:；否则内能与温度将具有同一单位)?。")
_EQUIPARTITION = re.compile(
    r"(\\item\s+分子动能的统计平均值的量度：在经典近似下，"
    r"\\\(\\overline\{\\varepsilon_k\}=\\d?frac\{i\}\{2\}kT\\\)，)"
    r"每个二次型自由度平均动能为\s*\\\(kT/2\\\)，其中\s*\\\(i\\\)\s*为二次型自由度数。")
_RATE = re.compile(r"\\d?frac\{dS\}\{dt\}\s*(?:=\\left\(\\frac\{1\}\{T_2\}-\\frac\{1\}\{T_1\}\\right\)\\frac\{dE_2\}\{dt\})?(?:>|\\geq?)\s*0[.。]?")
_ENERGY_SUM = r"\frac{dE_1}{dt}+\frac{dE_2}{dt}=0"
_ENTROPY_SUM = (r"\frac{dS}{dt}=\frac{dS_1}{dE_1}\frac{dE_1}{dt}"
                r"+\frac{dS_2}{dE_2}\frac{dE_2}{dt}")


def _qualify_rate(rows, i, a):
    """Require the two balance equations and a standalone conclusion."""
    if i-a < 10 or not _RATE.fullmatch(rows[i].strip()):
        return
    proof = _math("".join(rows[i-10:i]))
    if (not re.fullmatch(r"\\tsmarkcopy\{[\d:]+\}\{(?:故|因此|所以|代入得)\}", rows[i-2].strip())
            or rows[i-1].strip() != r"\[" or rows[i+1].strip() != r"\]"
            or _ENERGY_SUM not in proof or _ENTROPY_SUM not in proof
            or re.search(r"不可逆|有限温差|非零热流|严格|正在传热|外界做功", proof)):
        return
    rows[i-2] = re.sub(r"\{(?:故|因此|所以|代入得)\}",
                       lambda _: r"{结合自发传热方向，能量由 \(1/T\) 较小的一侧流向较大的一侧。热平衡时取等号：}",
                       rows[i-2])
    rows[i] = _RATE.sub(lambda _: r"\frac{dS}{dt}=\left(\frac1{T_2}-\frac1{T_1}\right)"
                        r"\frac{dE_2}{dt}\ge 0.", rows[i])


def _entropy_statement(s, context, names, local):
    if len(s) > 380 or _NO_ASSERTION.search(s):
        return s
    if (_ENERGY_SUM in local and _ENTROPY_SUM in local and re.fullmatch(
            r"温度的定义\s*\\\(\\d?frac\{1\}\{T\}=\\d?frac\{dS\}\{dE\}\\\)\s*保证了能量从高温处向低温处转移。", s)):
        return r"由热力学第二定律和温度定义可知，两正温系统自发传热时，能量由高温处向低温处转移。"
    if "分子动能" in local and not re.search(r"均根|根均方|v_(?:rms|\\mathrm)|特征速率", local):
        if _ENERGY_SCALE.fullmatch(s):
            return (r"若改用无量纲熵 \(S_*=S/k\)，则相应的温度具有能量量纲："
                    r"\(\Theta=(\partial S_*/\partial E)_{V,N}^{-1}=kT\)，其中 \(T\) 为热力学温度。")
        if _CONVERSION.fullmatch(s):
            return (r"例如三维经典气体中分子的平均平动动能为 \(\tfrac12m\overline{v^2}=\tfrac32 kT\)，"
                    r"\(k\) 将温度转换为能量尺度。")
    if "负温度" in context:
        for name in names:
            s = re.sub(rf"(对“{name}”，|{name}模型中)能量越少越愿意给予。$",
                       r"\1能量越高，熵曲线的斜率越负，越倾向于给出能量。", s)
        draining = _DEPLETION.fullmatch(s)
        if (draining and draining[2] in names and draining[2] + "系统S(E)斜率为负，T<0" in local
                and draining[3] + "系统T>0" in local):
            return draining[1] + "。两边温度异号时不能达到内点热平衡，最终状态还取决于可达能量范围和两条熵曲线。"
        if (re.fullmatch(r"能级必须有上限才能出现负温度状态；若能级无上限，(?:粒子可不断占据更高能级，)?"
                         r"(?:则)?无法(?:形成|实现)(?:粒子数|布居)反转。", s) and "两能级" in context):
            return "若能谱无上界，负温度的玻尔兹曼权重随能量增长，不能在全谱上归一化。这不排除部分能级间出现非平衡布居反转。"
        if ("热接触" in local and "T_1<0" not in local and "T_2<0" not in local and re.fullmatch(
                r"(?:因|因为|由于)\s*\\\(T_1\s*>\s*T_2\\\)，(?:有|可得)\s*"
                r"\\\((?:\\d?frac\{1\}\{T_2\}\s*>\s*\\d?frac\{1\}\{T_1\}|1/T_2>1/T_1)\\\)，(?:故|所以)", s)):
            return r"在两系统均为正温的情形下，" + s
    contact = _CONTACT.fullmatch(s)
    if (contact and "负热容" in local and contact[1] + "系统的S(E)斜率递增" in local
            and "热平衡" in context and "最大熵" in context):
        return (r"与其他系统热接触时，负热容本身不能决定能量流向或稳定性。"
                r"等温内点处，若温度和定容热容均有限且非零，则总熵对能量分配的二阶导数为"
                r" \(- (1/C_1+1/C_2)/T^2\)。它为负时局部稳定，为正时不稳定，为零时需另判。")
    if ("熵增加原理" in context and re.fullmatch(
            r"从(?:不平衡|非平衡)态到平衡态的演化过程中，系统总熵单调(?:增加|递增)，因为平衡态是熵最大的分布。", s)):
        return "孤立宏观系统自发趋于平衡时，热力学第二定律给出总熵不减。仅凭平衡态熵最大，不能推出过程的单调性。"
    if re.search(_FOLD, local) and "熵增" in local:
        if re.fullmatch(r"使系统熵增加(?:（无序性或混乱度变大）)?的方式包括：", s):
            return "下列变化在适当条件下可使熵增加："
        if re.search(_FOLD, s) and _INCREASE.fullmatch(s):
            return (r"应比较约束下可达的微观态数。固定体积和粒子数时，正温区增加能量使熵增加，负温区则相反。"
                    r"拉直的聚合物链松弛为多种卷曲构象时，构象熵可增加；若折叠成少数特定构象，链的构象熵反而可能减小。"
                    r"局部熵减与孤立体系总熵不减并不矛盾。")
        if re.fullmatch(r"其他可能操作包括加压[、和或]加(?:温|热)等，需结合具体系统判断。", s):
            return "加压或升温能否增熵？需要结合具体过程判断。例如理想气体可逆等温压缩时气体熵减，可逆绝热压缩时熵不变。"
        if s.startswith("上述操作分别通过") and s.endswith(r"从而由 \(S=k\ln W\) 使熵增加。"):
            return s.replace("上述操作分别通过", "若这些变化通过", 1).replace("，从而由", "，则由", 1)
    return s



def _falling_branch(lines, lecture):
    """Only classify a single connected, steepening descending S(E) trace."""
    if lecture is None:
        return False
    from pathlib import Path
    text = "".join(lines)
    match = re.match(r"\s*\\begin\{center\}\s*\\includegraphics(?:\[[^\]\n]*\])?"
                     r"\{pictures/([\w.-]+\.png)\}.*?\\end\{center\}", text, re.S)
    if not match or re.search(r"rotate|angle|reflect|trim|scale", match[0].split("pictures/")[0]):
        return False
    try:
        import cv2
        import numpy as np
        from PIL import Image
    except (ImportError, OSError):
        return False
    try:
        root = Path(lecture).resolve()
        path = (root/"pictures"/match[1]).resolve(strict=True)
        if path.parent != root/"pictures" or path.name != match[1] or not path.is_file():
            return False
        with Image.open(path) as im:
            if im.format != "PNG" or im.width * im.height > 3_000_000 or im.mode != "RGB":
                return False
            ink = (np.asarray(im.convert("L")) < 100).astype("uint8")
    except (OSError, RuntimeError, ValueError, Image.DecompressionBombError):
        return False
    h,w = ink.shape
    _, labels, bounds, _ = cv2.connectedComponentsWithStats(ink)
    # Require axes to the left and below the trace, not a border or diagonally oriented text.
    candidates = [(idx,x,y,dx,dy) for idx,(x,y,dx,dy,n) in enumerate(bounds[1:],1)
                  if x > w*.15 and dx > w*.42 and dy > h*.19 and dx > 70]
    if len(candidates) != 1:
        return False
    idx,x,y,dx,dy = candidates[0]
    if (ink[:, :x].sum(0).max() < .5*h or not ink[y+dy:].size or ink[y+dy:].sum(1).max() < .6*w):
        return False
    rows,cols = np.where(labels[:,x:x+dx]==idx)
    ys = np.bincount(cols,weights=rows)/np.bincount(cols)
    steps = np.diff([q.mean() for q in np.array_split(ys,6)])
    return bool(np.all(steps>0) and np.all(np.diff(steps)>0) and steps[-1]>2*steps[0])


def _conditional_claim(s, context, local, curves):
    if "分子动能" in local and re.fullmatch(r"若\s*\\\(S\\\)\s*的定义中不乘以\s*\\\(k\\\)，则\s*"
            r"\\\(T\\\)\s*将具有能量的量纲，可用\s*\\\(T\\\)\s*来标度能量，温度与能量在数值上使用同一单位。",s):
        return r"若改用无量纲熵 \(S_*=S/k\)，相应的能量温标为 \(\Theta=(\partial S_*/\partial E)_{V,N}^{-1}=kT\)，下式 \(T\) 仍为热力学温度。"
    if ("贪婪" in context and "1/T" in context and "给出能量" in context
            and re.fullmatch(r"从“?贪婪/吝啬度”?角度理解：温度越高越“?贪婪”?，负温度对应比正无穷温度还“热”的状态。",s)):
        return r"按此类比，\(1/T\) 越小越不“贪婪”。负温度系统的 \(1/T<0\)，比任何正温度系统都“热”。"
    if ("两能级" in context and "负温度" in context and re.fullmatch(
            r"\\\(N_0<N_1\\\)\s*即粒子数反转态，相当于负温度状态；这种状态只出现在与外界隔离的有限能级系统的平衡态中，是极为特殊的。",s)):
        return r"本题两能级系统内平衡时，\(N_0<N_1\) 对应负温度。外界泵浦也能产生非平衡布居反转，不能仅凭局部反转推断全系统温度。"
    if "负温度" in context and curves:
        for name in curves:
            if re.fullmatch(rf"对于“{name}”，能量越少越愿意给予，即\s*\\\(T\\\)\s*越小；能量越多，给予的意愿越低，\\\(T\\\)\s*越大。",s):
                return rf"对“{name}”，应直接比较斜率 \(1/T\)，斜率越小越倾向给出能量。"
            if re.fullmatch(rf"“{name}”一侧能量越少越愿意给出，能量越多越不愿给出；“[^”]+”一侧能量越多越愿意给出。",s):
                return rf"“{name}”一侧的斜率为负，正温一侧的斜率为正，所以初始热流从负温一侧流向正温一侧。"
        if re.fullmatch(r"其\s*\\\(S\\\)-\\\(E\\\)\s*曲线随能量增加而下降，斜率为负，且斜率随能量增加而增大（曲线下凹）。",s):
            if len(curves)==1 and all(curves.values()):
                return r"图中 \(S(E)\) 随能量增加而下降且斜率越来越负，故 \(1/T\) 递减，放热倾向增强。"
            return r"\(S(E)\) 随能量增加而下降，斜率为负。要判断放热倾向如何变化，还须比较各点的斜率。"
        if re.fullmatch(r"将两条\s*\\\(S\(E\)\\\)\s*曲线画在一起比较斜率：若一方持续给出、另一方持续索取，[^。]{1,60}最终一方能量被吸光。",s):
            return r"在两条曲线的斜率始终异号的区间内，无法在内点热平衡。是否到达能量边界还取决于两条熵曲线的范围。"
    if "负热容" in context and "最大熵" in context:
        pair = re.fullmatch("若与“([^”]+)”热接触，([^，]+)一侧不断索取能量，越索取其温度越低、越难满足，最终把对方的能量吸光，不能形成稳定平衡。",s)
        if pair and "“"+pair[1]+"”（正热容）" in context and "“"+pair[2]+"”（负热容）" in context:
            return (r"负热容与正热容系统仅交换热时，不能断言一方必然吸光对方的能量。"
                    r"等温内点处，若温度和定容热容均有限且非零，总熵对能量分配的二阶导数为"
                    r" \(-(1/C_1+1/C_2)/T^2\)，负时局部稳定，正时不稳定，零时须另判。")
        normal = re.fullmatch("两个“([^”]+)”系统接触时，一方给出能量后温度降低、给出意愿增强，另一方接受能量后温度升高、接受意愿减弱，二者可以在某点达到平衡。",s)
        if normal and "“"+normal[1]+"”（正热容）" in context:
            return s.replace("给出意愿增强","给出意愿减弱")
    if "熵增" in local and "分解" in local:
        if re.fullmatch("这些操作的共同点是使系统更加无序、粒子更多、能量更高、结构更复杂或体积更大，从而导致熵增。",s):
            return "判断熵变须在给定约束下比较可达微观态数，不能仅凭粒子数、能量或体积的变化下结论。"
        if re.fullmatch("加压通常使体积减小，不利于熵增；加温使粒子能量增大，有利于熵增。",s):
            return "加压、升温能否增熵？需看具体过程。例如理想气体可逆绝热压缩时压力和温度都升高，熵却不变。"
    return s


def qualify_entropy(text: str, lecture=None) -> str:
    """Check complete timed statements against local independent witnesses."""
    if "熵" not in text or "温度" not in text:
        return text
    lines = text.splitlines(keepends=True)
    # A separate remark on nonuniqueness does not negate the kinetic-energy
    # example. Mask just that word during witness filtering, not in the output.
    witnesses = _witness_rows(re.sub("并非(?=唯一)", "不只", line) for line in lines)
    proof = [line[:len(clean)] for line, clean in zip(lines, witnesses)]
    edges = [0] + [i for i, row in enumerate(lines) if i and re.match(r"\s*\\section\*?\{", row)] + [len(lines)]
    edited = proof.copy()
    for j, (a, b) in enumerate(zip(edges, edges[1:])):
        chapter = "".join(proof[a:b])
        if not re.search(r"熵|负温度|热平衡", chapter):
            continue
        context = _math("".join(proof[edges[max(j-1,0)]:edges[min(j+2,len(edges)-1)]]))
        if not _SLOPE.search(context):
            continue
        names = set(_DONATION.findall(context))
        curves = {}
        for k in range(a, b):
            if "斜率为负" in proof[k] and "曲线随能量增加而下降" in proof[k]:
                name = re.search(r"对于“([^”]{1,8})”，能量越少越愿意给予",proof[k])
                if name:
                    curves[name[1]] = _falling_branch(lines[k+1:k+10], lecture)

        for i in range(a, b):
            row = proof[i]
            if not row.strip() or _NO_ASSERTION.search(row) or len(row) > 3000:
                continue
            if re.search(r"(?:试判断|反例|说法|错误|误区|辨析|是否正确|引述|提问|问题|试问|原话|假设|题设|例外)[^。\n]{0,42}\}?\s*$",
                         lines[i-1] if i else ""):
                continue
            if not row.startswith((r"\item", r"\tsmarkcopy")):
                if (row.strip() == r"每个被激发的二次型自由度平均动能为 \(kT/2\)。"
                        and "分子动能" in "".join(proof[max(i-8,a):i])):
                    edited[i] = row.replace("每个被激发的二次型自由度平均动能为", r"这里 \(i\) 只计动能中被激发的独立二次项，每项平均贡献")
                if i+1 < b and "热接触" in context:
                    _qualify_rate(edited, i, a)
                continue
            local = _math("".join(proof[max(i-28,a):min(i+14,b)]))
            if row.startswith(r"\item"):
                if ("热平衡" in context and "若直接令T=dS/dE" in _math(row)
                        and "与常识相反" in row):
                    edited[i] = re.sub(r"则能量会从高\s*\\\(T\\\)\s*处流向低\s*\\\(T\\\)\s*处",
                                       "则自发传热会从新温标数值较小处流向较大处", row)
                if "使系统熵增加" in local:
                    edited[i] = re.sub(r"^\\item\s+"+_FOLD+r"：折叠后构象数增多，熵增大。$",
                                       lambda _: r"\item 拉直的柔性链自由卷曲时构象熵可增加；若折叠为特定构象，构象熵反而可能降低。",edited[i])
                    if "负温度" in context:
                        edited[i] = edited[i].replace("增加粒子能量：粒子运动速率增大，速度矢量分布范围扩大，熵增大。","增加能量：固定体积和粒子数，正温区熵增，负温区熵减。")
                    edited[i] = edited[i].replace("多原子分子分解：分解后粒子数增多、结构更复杂，熵增大。","多原子分子分解：若可达微观态数增多，则熵增大。")

                if re.search("使系统熵增加|使熵增加|增熵方式", local) and re.fullmatch(r"\\item\s+" + _FOLD + "[；。]",row.strip()):
                    edited[i] = re.sub(_FOLD, "拉直的柔性聚合物链松弛到多种卷曲构象", row)
                if _EQUIPARTITION.fullmatch(row.strip()):
                    edited[i] = _EQUIPARTITION.sub(
                        lambda m: m[1] + r"其中 \(i\) 仅计动能中的独立二次项，每项贡献 \(kT/2\)。", row)
                continue
            def edit(m):
                statement = _entropy_statement(m[2], context, names, local)
                return m[1] + _conditional_claim(statement, context, local, curves) + m[3]
            edited[i] = _STAMP.sub(edit, row)
        for i in range(a, b):
            if edited[i] != proof[i]:
                lines[i] = edited[i] + lines[i][len(proof[i]):]
    return "".join(lines)
