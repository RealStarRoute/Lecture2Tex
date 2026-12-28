"""Reconcile a repeated money-transfer exercise with the actual slide.

An exchange process and a maximum-entropy estimate are different models.
Never infer the transition kernel or a bankruptcy rule from conservation.
"""
from __future__ import annotations

import json
from pathlib import Path
import re


_SPLIT = re.compile(r"(?m)(?=^[ \t]*\\(?:sub)*section\*?\{)")
_EACH = r"每(?:个)?人随机(?:转给|给|支付给)另(?:外)?一(?:个)?人"
_ONE = r"随机(?:选|挑)(?:出|取)?一(?:个)?人(?:转给|给|支付给)另(?:外)?一(?:个)?人"
_STEM = re.compile(
    r"(?<![\d.])([1-9]\d*)人[，,。；]每(?:个)?人(?:初始|起初)?(?:持有|有|拥有)?([1-9]\d*)元"
    r"[，,。；]每(分钟|秒|轮|天)(?P<rule>" + _EACH + "|" + _ONE + r")([1-9]\d*)元"
    r"[^？?\n]{0,70}财富分布[^？?\n]{0,25}[？?]")
_GUARD = re.compile(
    r"反例|假设|错误|误区|不正确|是否|辨析|变式|改为|另一种|不妨|若改|如果|不允许|"
    r"负债|借贷|透支|余额|破产|非负|等概|等可能|等概率|最大熵|均匀分布|"
    r"\\(?:verb|label|ref|includegraphics|caption)\b|\\begin\{(?:quote|verbatim|lstlisting|proof|table)")
_STAMP = re.compile(r"\\tsmarkcopy\{((?:\d+:)?\d+:\d{2})\}")
_CONCLUSION = re.compile(
    r"(?:即|就|便)(?:可)?(?:得(?:到)?|求得)(?:平衡态?时?的?)?财富分布。(?=\}(?:\s|$))")
_CHAIN = re.compile(
    r"(?m)^(?P<t1>\\tsmarkcopy\{[\d:]+\})\{(?P<claim>[^{}\n。？]{1,110})\}"
    r"(?P<open>\s*\\\[\s*)(?P<first>[^\n]+?)"
    r"(?P<middle>\s*\\\]\s*\\tsmarkcopy\{[\d:]+\})\{(?P<norm>[^{}\n。？]+)\}"
    r"(?P<next>\s*\\\[\s*)(?P<second>[^\n]+?)(?=\s*\\\])")


def _flat(text):
    return re.sub(r"\\[(),!;]|\s+|\$", "", text)


def _key(m):
    return m[1], m[2], m[3], m[5]


def _slides(lecture):
    """Join split OCR rows on one board only. Speech may abbreviate the rule."""
    try:
        sections = json.loads((Path(lecture)/"fuse.json").read_bytes())["sections"]
        for section in sections:
            boards = {}
            for row in section["blocks"]:
                if (row.get("kind") == "text" and row.get("board")
                        and str(row.get("src")).startswith("ocr:")):
                    boards.setdefault(row["board"], []).append(row)
            for rows in boards.values():
                source = _flat("".join(row["text"] for row in rows))
                if _GUARD.search(source):
                    continue
                for stem in _STEM.finditer(source):
                    yield _key(stem), stem["rule"], float(section["t_start"]), float(section["t_end"])
    except (OSError, ValueError, AttributeError, TypeError, KeyError):
        return


def _normalized(chain):
    """Change only the two linked formulas, retaining each time anchor."""
    first, norm, second, claim = (_flat(chain[name]) for name in ("first","norm","second","claim"))
    idx = re.fullmatch(r"P_([a-z])\\proptoe\^\{-\\beta([a-z])_\1\}[,.，。]?", first)
    if not idx:
        return None
    i, w = idx.groups()
    if (f"第{i}人" not in claim or f"{w}_{i}" not in claim or "财富" not in claim
            or "正比于" not in claim or not re.search("玻尔兹曼|玻尔茨曼", claim)
            or not re.fullmatch(rf"(?:再)?(?:由|利用|根据)归一化(?:条件)?\\sum_{i}P_{i}=1(?:可)?得[：:]?", norm)
            or not re.fullmatch(rf"P_{i}=\\(?:d|t)?frac\{{e\^\{{-\\beta{w}_{i}\}}\}}"
                                rf"\{{\\sum_([a-z])e\^\{{-\\beta{w}_\1\}}\}}[.,，。]?", second)):
        return None
    return (chain["t1"] + r"{题目还需说明余额不足时的转账规则。若另作最大熵估计，"
            r"令 \(\mathcal{S}\) 为允许的非负离散余额集合，在给定平均财富的条件下，"
            r"随机抽取一人，其余额为 \(x\) 的概率满足：}"
            + chain["open"] + r"p(x)\propto e^{-\beta x},\quad x\in\mathcal{S}."
            + chain["middle"] + r"{对余额取值归一化，参数由人均财富确定。此估计并非仅凭守恒即可推出的稳态律。}"
            + chain["next"] + r"p(x)=\frac{e^{-\beta x}}{\sum_{y\in\mathcal{S}}e^{-\beta y}},"
            r"\qquad \sum_{x\in\mathcal{S}}x\,p(x)=\frac{W}{N}.")


def _balance_groups(unit, stem):
    """Repair a person/occupation indexing conflict only as a complete derivation.

    The OCR supplies population and initial balances, never a transition law.
    Keep the two displays, five timed statements and any preceding discussion.
    """
    displays = list(re.finditer(r"\\\[(.*?)\\\]", unit, re.S))
    if len(displays) != 2:
        return None
    first, second = displays
    flat = _flat(first[1])
    # n_i explicitly defined in yuan, but summed to the number of people.
    eq = re.fullmatch(r"\\sum_([a-z])n_\1=N=(\d+)[,，](?:\\q?quad)?"
                      r"\\sum_\1E_\1n_\1=E[.,，。]?", flat)
    if not eq or eq[2] != stem[1] or max(len(stem[1]), len(stem[2]), len(stem[5])) > 8:
        return None
    i = eq[1]
    # Ensure the next equation really uses those same symbols, not a
    # different exercise or an independently specified allocation process.
    factor = rf"e^{{-E_{i}/(kT)}}"
    prefix = rf"\frac{{n_{i}}}{{N}}=\frac{{{factor}}}"
    target = re.escape(prefix) + r"\{\\sum_([a-z])e\^\{-E_\1/\(kT\)\}\}"
    if not re.fullmatch(target, _flat(second[1]).replace(r"\dfrac", r"\frac").rstrip(",.，。")):
        return None
    stamps = list(_STAMP.finditer(unit))
    if len(stamps) < 5:
        return None
    a, b, c, d, e = stamps[-5:]
    if not (a.end() < first.start() < first.end() < b.start() < c.start()
            < second.start() < second.end() < d.start() < e.start()):
        return None
    intervals = [(a.end(), first.start()), (b.end(), c.start()), (c.end(), second.start()),
                 (d.end(), e.start()), (e.end(), len(unit.rstrip()))]
    bodies = [unit[start:end].rstrip() for start, end in intervals]
    if any(not re.fullmatch(r"\{[^\n%]+\}", text) or text.count("{") != text.count("}")
           for text in bodies):
        return None
    definition, meaning, hint, analogy, conclusion = (_flat(s[1:-1]) for s in bodies)
    if (not re.fullmatch(rf"设第{i}人(?:拥有|持有|有)n_{i}元[，,](?:则|有)", definition)
            or not re.fullmatch(rf"其中E_{i}为第{i}人(?:持有|拥有)(?:一|1)元所对应的“?能量”?，E为总“?能量”?。", meaning)
            or not re.fullmatch(r"(?:按|根据|由)(?:前面|前述)?(?:已得的)?平衡分布(?:结果)?[，,：:]", hint)
            or not re.fullmatch(r"(?:即)?(?:处于某一状态的)?粒子数正比于玻尔[兹茨]曼因子" + re.escape(factor) + "。", analogy)
            or unit[first.end():b.start()].strip() or unit[second.end():d.start()].strip()):
        return None
    n, amount = int(stem[1]), int(stem[2])
    total = n * amount
    if (n < 2 or amount < int(stem[5]) or not re.fullmatch(
            rf"[^。；？]{{1,65}}平均(?:钱数|财富)相同，总(?:钱数|财富){n}\\times{amount}={total}元"
            rf"(?:平均分给{n}人)?，(?:平均每人|人均){amount}元[；，]分布围绕(?:该)?平均值涨落"
            rf"(?:，并非每人严格等于{amount}元)?。", conclusion)):
        return None

    replacements = [
        rf"按余额分组，设余额为 \(E_{i}\) 元的人数为 \(n_{i}\)，则",
        rf"其中 \(W\) 是总钱数，人均余额恒为 \(W/N={amount}\) 元。",
        "若只考虑非负余额，以初始金额加减转账额的整数倍分组，在总额范围内按给定均值作最大熵估计，则各组概率为",
        rf"其中 \(\beta\) 由 \(\sum_{i} E_{i}p_{i}=W/N\) 确定。这是玻尔兹曼形式的估计。",
        "实际稳态还取决于余额不足时的处理和转账顺序。仅凭守恒不能推断均分或涨落大小。",
    ]
    edits = [(start, start + len(body), "{" + new + "}")
             for (start, _), body, new in zip(intervals, bodies, replacements)]
    j = "j" if i != "j" else "k"
    for display, formula in [
        (first, rf"\sum_{i} n_{i}=N={n},\qquad \sum_{i} E_{i}n_{i}=W={total}."),
        (second, rf"p_{i}=\frac{{e^{{-\beta E_{i}}}}}{{\sum_{j} e^{{-\beta E_{j}}}}}."),
    ]:
        if len(display[1].strip().splitlines()) != 1:
            return None
        s = display.start(1) + len(display[1]) - len(display[1].lstrip())
        edits.append((s, s+len(display[1].strip()), formula))
    for start, end, new in sorted(edits, reverse=True):
        unit = unit[:start] + new + unit[end:]
    return unit


def _clock(value):
    return sum(int(v)*60**n for n,v in enumerate(value.split(":")[::-1]))


def _stamp(t):
    h, rem = divmod(int(t), 3600)
    return (f"{h}:" if h else "") + f"{rem//60:02}:{rem%60:02}"


def _gap(tex, start, end):
    stamps = list(_STAMP.finditer(tex))
    pairs = [(a,b) for a,b in zip(stamps, stamps[1:])
             if start-90 <= _clock(a[1]) < start and end <= _clock(b[1]) <= end+90]
    return pairs[0] if len(pairs) == 1 else None


def _confirmed_question(lecture):
    """Copy a whole exercise only when both OCR readings and a spoken cue agree."""
    def question(source):
        match = re.fullmatch(r"思考题[:：]?[•·]?(?P<q>[\u4e00-\u9fff0-9，,。；]{10,110}[？?])\d{0,3}",
                             re.sub(r"\s+", "", source))
        if match and _STEM.search(match["q"]) and not _GUARD.search(match["q"]):
            return match["q"]

    candidates = []
    try:
        for section in json.loads((Path(lecture)/"fuse.json").read_bytes())["sections"]:
            blocks = section["blocks"]
            rows = [b for b in blocks if b.get("kind") != "speech"]
            if not rows or not all(b.get("kind") == "text" and b["src"].startswith("ocr:")
                                   and b["board"] == rows[0]["board"] for b in rows):
                continue
            q = question("".join(b["text"] for b in rows))
            board = rows[0]["board"]
            if not q or not re.fullmatch(r"boards/[\w-]+\.png", board):
                continue
            start, end = float(section["t_start"]), float(section["t_end"])
            t = float(rows[0]["t"])
            if not (0 <= start <= t <= end and end-start < 300 and not section.get("unknown_time")
                    and rows[0].get("time_quality") == "unit"
                    and any(b["src"].startswith("asr:") and "思考题" in b["text"]
                            and abs(float(b["t"])-t) <= 10 for b in blocks)):
                continue
            path = Path(lecture)/"board_ocr_pass1"/(Path(board).stem+".board_ocr.json")
            first = "".join(r["text"] for r in json.loads(path.read_bytes())["regions"])
            if question(first) == q:
                speech = [(float(b["t"]), b["text"]) for b in blocks
                          if b["src"].startswith("asr:") and b.get("kind") == "speech"
                          and t <= float(b["t"]) <= end]
                candidates.append((q, start, end, int(t), speech))
    except (OSError, ValueError, AttributeError, TypeError, KeyError, OverflowError):
        return None
    return candidates[0] if len(candidates) == 1 else None


def _restore_question(tex, lecture):
    # Paraphrases, partially written questions or worked answers must not be duplicated.
    if re.search(r"财富|钱币|钱数|转账|余额|金额|给另|每人.{0,20}元|随机.{0,20}元", _flat(tex)):
        return tex
    candidate = _confirmed_question(lecture)
    if not candidate:
        return tex
    q, start, end, t, _ = candidate
    gap = _gap(tex, start, end)
    if not gap:
        return tex
    a, b = gap
    between = tex[a.end():b.start()]
    # Don't split a formula, environment, heading, comment or unfinished sentence.
    if (not re.fullmatch(r"\{[^%\r\n]{1,300}[。！？]\}\s*", between)
            or re.search(r"\\(?:begin|end)\{", between)
            or between.count("{") != between.count("}")
            or tex[:a.start()].rsplit("\n", 1)[-1].strip()
            or not tex[b.end():].startswith("{")):
        return tex
    before = tex[:a.start()]
    if (before.count(r"\begin{")-before.count(r"\end{") != int(r"\begin{document}" in before)
            or len(re.findall(r"(?<!\\)\\\[", before)) != len(re.findall(r"(?<!\\)\\\]", before))):
        return tex
    after = tex[b.start():]
    # Preserve the subject of the interrupted explanation explicitly.
    if tex[b.end():].startswith("{它"):
        subject = re.search(r"称为([\u4e00-\u9fff]{2,12})。\}\s*$", between)
        if not subject:
            return tex
        after = b[0]+"{"+subject[1]+tex[b.end()+2:]
    nl = "\r\n" if "\r\n" in tex else "\n"
    exercise = rf"\noindent\textbf{{思考题。}}\tsmarkcopy{{{_stamp(t)}}}{{{q}}}"
    return tex[:b.start()].rstrip()+nl*2+exercise+nl*2+after


def _relocate_exchange(tex, lecture):
    """Recover a misplaced exercise only when its entire erroneous solution is identifiable."""
    if r"\begin{problem}" not in tex or len(_STEM.findall(_flat(tex))) != 1:
        return tex
    candidate = _confirmed_question(lecture)
    if not candidate:
        return tex
    q, start, end, t, speech = candidate
    gap = _gap(tex, start, end)
    if not gap:
        return tex
    a, b = gap
    # Require a vacant subsection boundary, not an arbitrary jump in a paragraph.
    boundary = re.fullmatch(r"\{[^%\r\n]{1,250}[。！]\}\s+(\\subsection\{[^{}%\n]+\})\s+",
                            tex[a.end():b.start()])
    if not boundary:
        return tex
    insert = a.end()+boundary.start(1)
    m = re.search(
        r"(?m)^(?P<title>\\subsection\{思考题[：:][\u4e00-\u9fff]{0,14}财富分布\})\s*"
        r"\\begin\{problem\}\s*(?P<body>[^{}%\r\n]+)\s*\\end\{problem\}\s*"
        r"(?P<solution>[^%]{1,1500}?)\s*(?=^% packets:|^\\(?:sub)?section\{)", tex)
    if (not m or m.start() <= b.start() or _GUARD.search(m[0])
            or _flat(m["body"]).replace("。","，") != q.replace("。","，")):
        return tex
    times = [_clock(x) for x in _STAMP.findall(m["solution"])]
    if len(times) != 7 or min(times) <= end+90 or max(times)-min(times) > 8:
        return tex
    stem = _STEM.search(q)
    if max(map(len, _key(stem))) > 8:
        return tex
    n, amount = int(stem[1]), int(stem[2])
    if n < 2 or amount < int(stem[5]):
        return tex
    # Only the contradictory chain defining n_i in yuan but summing it to a headcount.
    solution = _flat(_STAMP.sub("", m["solution"]))
    chain = (
        r"\{\\noindent\\textbf\{解：\}\}"
        r"\{(?:题设未给时间，须理解为)?时间足够长、交换(?:非常)?充分，系统达到平衡态"
        r"(?:；若只经过几分钟或十几分钟，则未必达到平衡态)?。\}"
        r"\{(?:平衡态下可沿用前述方法：)?总财富守恒，总人数守恒。\}"
        r"\{设第([a-z])人(?:拥有|持有|有)n_\1元，则\}\\\[\\sum_\1n_\1=N=" + str(n)
        + r",\\q?quad\\sum_\1E_\1n_\1=E=" + str(n) + r"\\times" + str(amount)
        + "=" + str(n*amount) + r"\.\\\]\{按(?:与前述相同的)?拉格朗日乘子法，平衡分布满足\}"
        r"\\\[\\d?frac\{n_\1\}\{N\}=\\d?frac\{e\^\{-\\betaE_\1\}\}\{\\sum_\1e\^\{-\\betaE_\1\}\},\\\]"
        r"\{其中E_\1为第\1份财富对应的能量。\}\{由此得到(?:平衡态下的)?财富分布形式。\}")
    if not re.fullmatch(chain, solution):
        return tex
    spoken = " ".join(line for _,line in speech)
    if not re.search(r"时间足够长.{0,40}交换.{0,30}平衡态.{0,180}守恒.{0,90}人数", spoken):
        return tex
    discussion = next(moment for moment,line in speech if "时间足够长" in line)
    nl = "\r\n" if "\r\n" in tex else "\n"
    exercise = nl.join([
        m["title"], "", r"\begin{problem}", rf"\tsmarkcopy{{{_stamp(t)}}}{{{m['body']}}}",
        r"\end{problem}", "",
        rf"\tsmarkcopy{{{_stamp(discussion)}}}{{课堂讨论的是长时间充分交换后的平衡情形。"
        rf"设第 \(i\) 人持有 \(x_i\) 元，人数为 \({n}\)，总财富满足 "
        rf"\(\sum_{{i=1}}^{{{n}}} x_i={n*amount}\) 元。"
        r"仅凭这两个守恒条件不能确定财富分布，还需明确余额不足时如何转账。}", "", ""])
    return tex[:insert]+exercise+tex[insert:m.start()]+tex[m.end():]


def repair_wealth(tex: str, *, lecture) -> str:
    if "财富分布" not in tex or "随机" not in tex:
        return _restore_question(tex, lecture)
    tex = _relocate_exchange(tex, lecture)
    slides = list(_slides(lecture))
    units = _SPLIT.split(tex)
    for pos, unit in enumerate(units):
        if ("财富分布" not in unit or _GUARD.search(unit)
                or re.search(r"(?m)^(?!% packets:).*%", unit)):
            continue
        stems = list(_STEM.finditer(_flat(unit)))
        if len(stems) != 1:
            continue
        stem = stems[0]
        times = [_clock(t) for t in _STAMP.findall(unit)]
        rules = {rule for key, rule, start, end in slides if key == _key(stem)
                 and times and all(start-2 <= t <= end+2 for t in times)}
        if len(rules) != 1 or not re.fullmatch(_EACH, next(iter(rules))):
            continue
        if not re.fullmatch(_EACH, stem["rule"]):
            if unit.count(stem["rule"]) != 1:
                continue
            new = unit.replace(stem["rule"], next(iter(rules)))
        else:
            new = unit
        flat = _flat(new)
        if "人数守恒" not in flat or not re.search("(?:钱数|财富|金额)守恒", flat):
            continue
        if '涨落' in new:
            grouped = _balance_groups(new, stem)
            if grouped:
                units[pos] = grouped
                continue
        chains = list(_CHAIN.finditer(new))
        if len(chains) == 1 and "总人数N=" in flat and "总财富W=" in flat:
            chain = chains[0]
            replacement = _normalized(chain)
            if replacement and not re.search(r"P_|w_|微观状态数|归一化", new[chain.end():]):
                units[pos] = new[:chain.start()] + replacement + new[chain.end():]
        elif ("最概然" in new and "微观状态数" in new and not chains
              and len(_CONCLUSION.findall(new)) == 1 and not re.search(r"\\\[|\\begin\{align", new)):
            units[pos] = _CONCLUSION.sub(
                "可在非负余额分配等可能的假设下估计最概然财富分布。实际稳态还取决于余额不足时的转账规则。", new)
    return "".join(units)
