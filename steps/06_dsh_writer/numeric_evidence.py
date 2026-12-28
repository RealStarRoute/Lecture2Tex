"""Verify spoken decimal measurements against independent video frames, without rewriting ASR."""
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import warnings
from collections import Counter
from contextlib import nullcontext
from decimal import Context, Decimal, ROUND_HALF_UP, localcontext

DIGITS = "零一二三四五六七八九"
NUMBER = re.compile(r"(?<![0-9一二三四五六七八九十百千万零负\-])(?:[0-9]+[.点][0-9]+|[零一二三四五六七八九]+点[零一二三四五六七八九]+)")
TRANS = str.maketrans(DIGITS+"点", "0123456789.")
NAME = "number_evidence.json"
VERSION = 1


# 只认独立的功率面密度，避免把负数、范围或乘积末尾的数字当作整个量。
_FLUX_VALUE = re.compile(
    r"\\\(\s*(?P<number>\d{1,6}(?:\.\d{1,6})?)\s*(?:\\[,; ]\s*)?\\(?:mathrm|text)\{"
    r"(?P<prefix>k?)W/m\^(?:2|\{2\})\}\s*\\\)")
_REFLECTION = re.compile(r"反射率(?:达到|可达|做到|为|等于)\s*\\\(\s*(\d{1,2}(?:\.\d{1,6})?)\s*\\%\s*\\\)")


def preserve_spoken_pairs(source, body):
    """仅有一组并列口述读数时，保留两个值但不推断两种介质的对应顺序。"""
    head, sep, packet = source.partition("本章完整证据")
    if not sep or "未获双帧印证" not in head:
        return body
    pending = head.split("未获双帧印证")[-1].splitlines()
    if len(pending) < 2:
        return body
    try:
        times = json.loads(pending[1])
    except ValueError:
        return body
    if not isinstance(times, list):
        return body
    pair = re.compile(r"(?<![一-鿿])(?P<a>[一-鿿]{1,4})(?:和|跟|与|、)(?P<b>[一-鿿]{1,4})的"
                      r"(?P<field>导热系数|热导率|热容|比热容|密度|折射率|电导率|电阻率)")
    for m in list(pair.finditer(re.sub(r"例如|比如|其中", "，", body))):
        a,b,field = m.groups()
        if a == b or any(c in a+b for c in "与和跟、"):
            continue
        hits = []
        for row in packet.splitlines():
            line = re.match(r"^(\d+(?:\.\d+)?) speech asr:\S+ (.*)", row)
            if not line or float(line[1]) not in times or m[0] not in line[2]:
                continue
            words = line[2]
            numbers = list(NUMBER.finditer(words))
            if len(numbers)!=2 or re.search("各自|分别|对应|前者|后者|依次|负|减|不是|顺序", words):
                continue
            x,y = numbers
            if words[x.end():y.start()].strip() in ("跟","与","和","、"):
                hits.append((x[0].translate(TRANS), y[0].translate(TRANS)))
        if len(hits)!=1:
            continue
        x,y = hits[0]
        if x == y or any(re.search(re.escape(value)+r"(?!\d)",source) for value in (x,y)):
            continue
        # 双帧之外另有表格、单独读数或点名对应关系时不改。
        if any((a in line or b in line) and (re.search("分别|依次|对应|前者|后者",line)
               or (m[0] not in line and NUMBER.search(line))) for line in re.sub(r"(?m)^\d+(?:\.\d+)? ", "", packet).splitlines()):
            continue
        for first,second in ((x,y),(y,x)):
            claim = re.compile(r"((?:例如|其中|比如)?"+re.escape(m[0])+r"[^。；？“”\n]{0,24}，)"
                               +re.escape(a)+r"约为\s*\\\("+re.escape(first)+r"\\\)，"
                               +re.escape(b)+r"约为\s*\\\("+re.escape(second)+r"\\\)(?=，|。)")
            def neutral(match):
                if re.search("分别|依次|对应|具体为|并非|不是|错误|反例|假如",match[1]):
                    return match[0]
                return match[1]+r"两者的课堂口述值约为 \("+x+r"\) 和 \("+y+r"\)（未明确逐项对应）"
            body = claim.sub(neutral, body)
    return body


def verify_radiation_balance(row):
    """用不反射的入射份额给出吸收上限。独立差值或不透光条件才能确定吸收值。"""
    if ("反射率" not in row or "吸收" not in row or ("相减" not in row and "净" not in row)
            or re.search(r"透射|透过|穿透|散射|半透明|反例|错误|纠正|[?？\n]|判断|实测|测得|近红外|不同波段|"
                         r"并非|未必|不一定|是否|无法|不能|不成立|照录|原文|题设|(?<!\\)%|\\(?:begin|end)\{|"
                         r"额外热源|对流|导热|大气回辐射|反向辐射|另有|其他热源|另一", row)):
        return row
    r = list(_REFLECTION.finditer(row))
    flux = list(_FLUX_VALUE.finditer(row))
    if len(r) != 1 or len(flux) not in (3, 4) or row.count("W/m") != len(flux):
        return row
    incident, absorbed, net = flux[0], flux[1], flux[-1]
    reflection, = r
    intro = row[reflection.end():absorbed.start()]
    start = row.rfind("。", 0, incident.start()) + 1
    if not (incident.end() <= reflection.start() < absorbed.start()
            and re.search("太阳光|太阳辐射|入射", row[max(start, incident.start()-60):incident.start()])
            and re.fullmatch(r"[，,]\s*(?:则)?(?:被)?吸收(?:的)?(?:部分|太阳辐射|功率(?:密度)?)?(?:只有约|约为|约|为)?\s*", intro)
            and "不是" not in row[start:net.end()]
            and not re.search("波段|可见光|红外|还有|范围|至少|至多", row[:absorbed.start()])):
        return row
    opaque = bool(re.search("不透光|不透明", row[start:absorbed.start()]))
    with localcontext(Context(prec=40)):
        def scale(match):
            return 1000 if match["prefix"] else 1

        def quantity(match, watts):
            number = format((watts / scale(match)).normalize(), "f")
            return row[match.start():match.start("number")] + number + row[match.end("number"):match.end()]

        incoming, given, *emission, diff = (Decimal(m["number"])*scale(m) for m in flux)
        limit = incoming * (1 - Decimal(reflection[1])/100)
        if not (0 < limit < incoming and 0 < given < incoming and diff > 0
                and (given == limit*10 or given == limit*100 or given*10 == limit)):
            return row
        if emission:
            emitted = flux[2]
            outgoing, = emission
            link = row[emitted.end():net.start()]
            # 净值按发射值取整时，不从近似结果反推吸收率。只有整个
            # 可行范围均落在净值的舍入区间时，才保留该净值并注明上限。
            if (given > limit and diff == outgoing and limit < Decimal("0.5") * scale(net)
                    and "." not in net["number"] and limit < outgoing / 100
                    and re.search(r"发射功率(?:密度)?约为\s*$", row[absorbed.end():emitted.start()])
                    and re.fullmatch(r"[，,；;]\s*(?:于是|因此|故)?(?:可得到|可得|得到)约\s*", link)
                    and re.match(r"\s*的净(?:制冷|散热)功率(?:密度)?。", row[net.end():])):
                return (row[:reflection.end()] + "，则吸收功率密度至多约为 "
                        + quantity(absorbed, limit) + "（不透光时取此值）" + row[absorbed.end():])
            if not (re.search(r"发射(?:的)?(?:功率(?:密度)?|热流密度)?(?:约为|约|为|可达)?\s*$",
                              row[absorbed.end():emitted.start()])
                    and re.search(r"(?:两者|二者|两项)相减", row[emitted.end():net.start()])
                    and re.search(r"净(?:向外)?(?:制冷|散热)", row[emitted.end():])):
                return row
            if diff == outgoing - limit:
                return row[:absorbed.start()] + quantity(absorbed, limit) + row[absorbed.end():]
            # 不知透射率时不推断材料不透明。实给的两项差值若已超出
            # 全部物理可行范围，改为上下界，同时保留原发射项与时间标记。
            if (not opaque and given > limit and diff == outgoing - given and outgoing > limit
                    and re.search(r"发射(?:的)?功率(?:密度)?约为\s*$", row[absorbed.end():emitted.start()])
                    and re.search(r"(?:两者|二者)相减[，,]\s*净(?:制冷|散热)功率(?:密度)?约为\s*$", link)
                    and row[net.end():].startswith("。")
                    and not re.search("至少|至多|可能|还有|若再|取值范围|大于|小于|回射", row)):
                return (row[:reflection.end()] + "，则吸收功率密度至多约为 "
                        + quantity(absorbed, limit) + "（不透光时取此值）"
                        + row[absorbed.end():emitted.end()] + re.sub(r"约为\s*$", "至少约为 ", link)
                        + quantity(net, outgoing - limit) + row[net.end():])
            if opaque and diff == outgoing - given and outgoing > limit:
                return (row[:absorbed.start()] + quantity(absorbed, limit) + row[absorbed.end():net.start()]
                        + quantity(net, outgoing - limit) + row[net.end():])
            return row

        # “数百瓦”没有给出可相减的数值。保留原净值供核对，不从发射率推定功率。
        between = row[absorbed.end():net.start()]
        claim = re.search(r"(?:两者|二者)相减[，,]\s*(?:可得到|可得|得到)约\s*$", between)
        label = re.match(r"\s*的(净(?:向外)?(?:制冷|散热))功率(?:密度)?。", row[net.end():])
        if (not claim or not label or given <= limit
                or not re.search(r"发射(?:的)?功率(?:密度)?(?:可达|约为|达到|为)数[十百千]瓦每平方米[。；，]"
                                 r"(?:\}\\tsmarkcopy\{[\d:]+\}\{)?\s*$", between[:claim.start()])):
            return row
        if not opaque:
            intro = "，则吸收的辐射功率密度至多约为 "
        emission_text = re.sub(r"(发射(?:的)?功率)(?=(?:可达|约为|达到|为)数[十百千]瓦每平方米)",
                               r"\1密度", between[:claim.start()])
        return (row[:reflection.end()] + intro + quantity(absorbed, limit)
                + ("" if opaque else "（不透光时取此值）") + emission_text
                + "只考虑这两项，" + label[1] + "功率密度等于发射功率密度减去吸收功率密度。"
                + "仅凭发射功率密度的量级，无法推出约 " + net[0] + " 这一净值。"
                + row[net.end()+label.end():])


def _mb_compact(text):
    """仅用于匹配。按单行规范化 eV、k_B、简单比值及能级下标，绝不回填原始 TeX。"""
    text = re.sub(r"\s+", "", _TEX_GAP.sub("", text)).strip("$")
    text = re.sub(r"\\(?:mathrm|text)\{(B|eV|eV/K|K)\}", r"\1", text)
    text = re.sub(r"_\{([0-9]{1,2}|B)\}", r"_\1", text)
    text = re.sub(r"k(?:_B)?T", "kT", text)
    text = re.sub(r"(?<=\d),(?=\d{3}(?:,|K))", "", text)
    text = re.sub(r"\\d?frac\{([ngEN]_\d{1,2}|[0-9.]+)\}\{([ngEN]_\d{1,2}|[0-9.]+)\}", r"\1/\2", text)
    return re.sub(r"\\d?frac\{(E_\d{1,2}-E_\d{1,2})\}\{kT\}", r"(\1)/kT", text)


_MB_NUMBER = r"\d{1,7}(?:\.\d{1,8})?"
_MB_STATE = re.compile(rf"T=({_MB_NUMBER})K[,，;；]kT=({_MB_NUMBER})eV[.。]?")
_MB_RATIO = re.compile(
    r"(?P<n>[nN])_(?P<j>\d{1,2})/(?P=n)_(?P<i>\d{1,2})="
    r"e\^\{\(E_(?P=i)-E_(?P=j)\)/(?:kT|\(kT\))\}"
    rf"=e\^\{{-(?P<gap>{_MB_NUMBER})/(?P<kt>{_MB_NUMBER})\}}\\(?:approx|simeq)(?P<prob>0\.\d{{1,8}})[.。]?")


def _mb_boards(source):
    """只读本章 OCR 公式，同一板内按行号排序，口述、校验提示和邻章摘录不作数据。"""
    _, marker, core = source.partition("本章完整证据")
    if not marker or "\nEND" not in core or "本章完整证据" in core:
        return {}
    boards = {}
    for line in core.split("\nEND", 1)[0].splitlines():
        match = re.fullmatch(r"\d+(?:\.\d+)? (?:formula ocr:|式 )B(\d+)L(\d+) (.{1,512})", line)
        if not match:
            continue
        board = boards.setdefault(int(match[1]), {})
        if int(match[2]) in board:
            return {}
        board[int(match[2])] = _mb_compact(match[3])
    return {k: [rows[i] for i in sorted(rows)] for k, rows in boards.items()}


def _mb_low_temperature(rows, ratio, solution, mult):
    """相邻板若明确给出同一对能级的另一组代入及极小值，核算后一起保留。"""
    if len(rows) != 3:
        return ""
    j, i, n = ratio["j"], ratio["i"], ratio["n"]
    if (not rows[0].startswith(f"{n}_{j}/{n}_{i}=") or "g_" in rows[0]
            or not rows[0].endswith("=e^{(E_"+i+"-E_"+j+")/kT}")):
        return ""
    units = re.fullmatch(
        rf"=\\exp\\\{{\(-({_MB_NUMBER})eV\)/\(({_MB_NUMBER})\\times10\^\{{-5\}}eV/K\)\(({_MB_NUMBER})K\)\\\}}",
        rows[1])
    result = re.fullmatch(r"=e\^\{-(\d{2,5})\}\\approx0[.。]?", rows[2])
    if not units or not result:
        return ""
    gap, kb, temp = map(Decimal, units.groups())
    power = Decimal(result[1])
    if (gap != Decimal(ratio["gap"]) or not Decimal("8.60") <= kb <= Decimal("8.63")
            or "T=" + units[3] + "K" not in solution
            or str(mult) + "e^{-" + result[1] + r"}\approx0" not in solution
            or temp <= 0 or power < 20 or abs(gap/(kb.scaleb(-5)*temp)-power) > Decimal("0.5")):
        return ""
    return (r"\(T=" + units[3] + r"\,\mathrm{K}\) 时为 \(e^{-" + result[1]
            + r"}\approx 0\)，")


def preserve_boltzmann_ratios(source: str, body: str) -> str:
    """课件比较单态权重，预审改为整能级计数时，并列两种口径，保留原解。"""
    if "简并" not in body or "g_" not in body:
        return body
    boards = _mb_boards(source)
    cases = []
    for idx, rows in boards.items():
        if len(rows) not in (2, 3):
            continue
        state, ratio = _MB_STATE.fullmatch(rows[0]), _MB_RATIO.fullmatch("".join(rows[1:]))
        if state and ratio:
            cases.append((idx, state, ratio))
    if len(cases) != 1:
        return body
    idx, state, ratio = cases[0]
    i, j, n = ratio["i"], ratio["j"], ratio["n"]
    if i == j:
        return body
    g = f"g_{j}/g_{i}"
    pop = f"{n}_{j}/{n}_{i}"
    # 要求简并度、代入和结论在同一小节，不从前例借数。只在完整正文句后另起一段。
    rows = body.splitlines(keepends=True)
    anchors = [k for k, row in enumerate(rows)
               if "简并" in row and g + "=" in _mb_compact(row) and row.rstrip().endswith(("。", "。}"))]
    if len(anchors) != 1:
        return body
    k, = anchors
    bounds = [r for r, row in enumerate(rows) if re.search(
        r"\\(?:(?:sub)*section|chapter)\*?\{|\\paragraph\*?\{(?:例题|算例|练习|思考题)", row)]
    start = max((r for r in bounds if r < k), default=0)
    stop = min((r for r in bounds if r > k), default=len(rows))
    scope = "".join(rows[start:stop])
    prefix = "".join(rows[:k+1])
    formula = prefix.replace(r"\\", "")
    if (len(scope) > 5000 or not _sci_environment(body, len(prefix))
            or formula.rfind(r"\[") > formula.rfind(r"\]")
            or re.search(r"错解|误算|反例|辨析|引述|不计简并|忽略简并|未乘简并|单态权重|"
                                      r"\\(?:begin|end)\{(?:verbatim|lstlisting|exercise|problem)\}", scope)
            or re.search(r"(?<!\d)" + re.escape(ratio["prob"]) + r"(?!\d)", scope)):
        return body
    anchor, before, after = (_mb_compact(t) for t in (rows[k], "".join(rows[start:k]), "".join(rows[k+1:stop])))
    weights = [re.findall(r"(?<![A-Za-z/])" + re.escape(token) + r"=([1-9]\d{0,4})(?![\d./])", anchor)
               for token in ("g_" + i, "g_" + j, g)]
    if not all(len(w) == 1 for w in weights):
        return body
    a, b, mult = (int(w[0]) for w in weights)
    if (mult <= 1 or b != mult*a or pop + "=" not in before
            or g + "e^{(E_" + i + "-E_" + j + ")/kT}" not in before):
        return body
    gap, kt, classroom = ratio["gap"], ratio["kt"], ratio["prob"]
    temperature = "T=" + state[1] + "K"
    if temperature not in after or Decimal(kt) != Decimal(state[2]):
        return body
    answer = re.search(re.escape(pop + "=" + str(mult) + "e^{-" + gap + "/" + kt + "}")
                       + rf"(?:\\approx{mult}e\^\{{-({_MB_NUMBER})\}})?\\(?:approx|simeq)(0\.\d{{1,8}})(?!\d)",
                       after.split(temperature, 1)[1])
    if not answer:
        return body
    with localcontext(Context(prec=40)):
        diff, energy, observed, final = map(Decimal, (gap, kt, classroom, answer[2]))
        if (not all((diff, energy, final, observed)) or not 0 < diff/energy < 40
                or (Decimal("8.617333262e-5")*Decimal(state[1])).quantize(energy, rounding=ROUND_HALF_UP) != energy):
            return body
        factor = (-diff/energy).exp()
        if (factor.quantize(observed, rounding=ROUND_HALF_UP) != observed
                or (mult*factor).quantize(final, rounding=ROUND_HALF_UP) != final
                or (answer[1] and (diff/energy).quantize(Decimal(answer[1]), rounding=ROUND_HALF_UP) != Decimal(answer[1]))):
            return body
        cold = _mb_low_temperature(boards.get(idx - 1, ()), ratio, after, mult)
    note = (r"\noindent 课件列式未乘简并度之比，比较的是单态玻尔兹曼权重。"
            + cold + r"\(T=" + state[1] + r"\,\mathrm{K}\) 时为 \(e^{-" + gap + "/" + kt
            + r"}\approx " + classroom + r"\)。按整个能级计数时，应将未舍入的权重比乘以 \("
            + g + "=" + str(mult) + r"\)。")
    newline = "\r\n" if rows[k].endswith("\r\n") else "\n"
    rows.insert(k+1, newline + note + newline)
    return "".join(rows)


def _vision_workers():
    # 读图阶段先于写稿，复用该客户端的并发上限，其他模式保持原值。
    if os.environ.get("L2T_GPU_ECONOMY") == "1" and os.environ.get("ASR_BACKEND") == "local":
        value = os.environ.get("CHAPTER_WRITER_WORKERS", "")
        if re.fullmatch("[1-8]", value):
            return int(value)
    return 3


def simplify(text):
    return re.sub(r"[^a-zA-Z0-9\u4e00-\u9fff]", "", text.translate(
        str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")))


def candidates(doc):
    for si, section in enumerate(doc["sections"]):
        for bi, b in enumerate(section.get("blocks", [])):
            if b.get("kind") != "speech" or not isinstance(b.get("t"), (int, float)):
                continue
            text = b.get("text") or ""
            for m in NUMBER.finditer(text):
                yield {"section": si, "block": bi, "t": b["t"], "offset": m.start(),
                       "spoken": m.group(), "prefix": text[:m.start()][-24:]}


_ALIAS_MIN = 2


def _can_match(hit):
    # pairs() requires a matching suffix at least this long. Keep impossible
    # matches in pending, including their timestamps for the full-slide pass.
    return len(simplify(hit["prefix"])) >= _ALIAS_MIN


def pairs(hit, first, second):
    """Never match on the number alone, or on table position alone."""
    def cells(rows):
        values = {}
        for row in rows:
            if not isinstance(row, dict):
                continue
            name = simplify(str(row.get("name") or ""))
            symbol = simplify(str(row.get("symbol") or ""))
            unit = re.sub(r"\s", "", str(row.get("unit") or ""))
            field = str(row.get("field") or "").strip()
            value = str(row.get("value", ""))
            if (not name or not field or not unit or not re.fullmatch(r"\d{1,6}\.\d{1,8}", value)
                    or max(map(len, [field, name, symbol, unit])) > 48):
                continue
            key = name, symbol, unit, field
            values.setdefault(key, set()).add(Decimal(value))
        return values
    other = cells(second)
    matched = []
    for key, values in cells(first).items():
        if len(values) != 1 or values != other.get(key):
            continue
        name, symbol, unit, field = key
        aliases = [x for x in (name, symbol) if len(x) >= _ALIAS_MIN]
        if any(re.search(re.escape(x)+r"(?:的)?(?:是|为|约为|等于|大概是|约)?$", simplify(hit["prefix"]))
               for x in aliases):
            matched.append(dict(hit, name=name, symbol=symbol, unit=unit, field=field,
                                value=str(next(iter(values)))))
    return matched[0] if len(matched) == 1 else None


def verify(doc, read_frame):
    verified, pending = [], []
    for hit in candidates(doc):
        if not _can_match(hit):
            pending.append(hit)
            continue
        t = hit["t"]
        first = read_frame(t)
        # Avoid a second paid call unless there is an unambiguous named cell.
        if pairs(hit, first, first):
            second = read_frame(t+0.8)
            match = pairs(hit, first, second)
            if match and pairs(hit, second, second) == match:
                verified.append(match)
                continue
        pending.append(hit)
    return {"verified": verified, "pending": pending}


def generate(work, media, *, gate=None):
    import cv2
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"03_ocr"))
    from api_base import APIClient, APIError
    src = work/"fuse.json"
    doc = json.loads(src.read_text("utf8"))
    stat = media.stat()
    cache = work/NAME
    key = [VERSION, hashlib.sha256(src.read_bytes()).hexdigest(), stat.st_size, stat.st_mtime_ns]
    if cache.is_file():
        try:
            cached = json.loads(cache.read_text("utf8"))
            if cached["key"] == key and not cached.get("incomplete") and all(
                    isinstance(cached[k], list) for k in ("verified", "pending")):
                return
        except (ValueError, KeyError, TypeError):
            pass
    hits = [h for h in candidates(doc) if _can_match(h)]
    cap = cv2.VideoCapture(str(media)) if hits else None
    client = APIClient() if cap is not None and cap.isOpened() else None
    from concurrent.futures import ThreadPoolExecutor
    from threading import Lock
    video_lock = Lock()
    frames, missing = {}, set()
    try:
        def read(t):
            if t not in frames:
                frames[t] = []
                with video_lock:
                    if client is None or not cap.set(cv2.CAP_PROP_POS_MSEC, t*1000):
                        missing.add(t)
                        return []
                    ok, frame = cap.read()
                if not ok:
                    missing.add(t)
                    return []
                prompt = ('仅提取课件中带明确对象的小数测量值或实验表。按行列配对，逐字符读取，不要推测。'
                          '返回纯 JSON 数组，每项 {"name":"物质或对象的中文全名","symbol":"原标签或化学式，纯文本数字下标",'
                          '"field":"物理量中文名或表格标题","unit":"原单位，无标注写1","value":"十进制数原值"}。'
                          '不要输出推导或科学计数法的系数，读不清和没有匹配均返回 []。')
                try:
                    with gate if gate is not None else nullcontext():
                        raw, _ = client.chat_image(prompt, frame, max_tokens=2500)
                    rows = json.loads(raw.strip().removeprefix("```json").removeprefix("```").removesuffix("```"))
                    if not isinstance(rows, list):
                        raise ValueError("数值回查响应格式错误")
                    frames[t] = rows
                except (APIError, ValueError, AttributeError):
                    missing.add(t)
            return frames[t]
        if os.getenv("L2T_GPU_ECONOMY") == "1":
            # 解码器串行定位，独立图片并发请求。只有命中具名对象才取第二帧。
            with ThreadPoolExecutor(max_workers=_vision_workers()) as pool:
                list(pool.map(read, dict.fromkeys(h["t"] for h in hits)))
                extra = dict.fromkeys(h["t"] + 0.8 for h in hits
                                      if pairs(h, frames[h["t"]], frames[h["t"]]))
                list(pool.map(read, extra))
        result = verify(doc, read)
    finally:
        if cap is not None:
            cap.release()
    if missing:
        warnings.warn(f"{len(missing)} 帧未能完成视觉核对，保留待核，后续可重新检查")
    result.update(key=key, frames=len(frames), incomplete=sorted(missing))
    tmp = cache.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf8")
    tmp.replace(cache)
    print(f"数值回查 {len(frames)} 帧，确认 {len(result['verified'])} 项，未获双帧证据 {len(result['pending'])} 项")


def overlay(doc, report):
    """Apply only to a derived in-memory view of the exact matching source."""
    for hit in sorted(report.get("verified", []), key=lambda h: h["offset"], reverse=True):
        b = doc["sections"][hit["section"]]["blocks"][hit["block"]]
        text, pos = b["text"], hit["offset"]
        if not text.startswith(hit["spoken"], pos) or hit["t"] != b.get("t"):
            raise ValueError("数值证据和转写版本不一致")
        b["text"] = text[:pos]+hit["value"]+text[pos+len(hit["spoken"]):]
    return doc



def references(work, media, pending):
    """Dense spoken number lists need visual context even without a named table match."""
    import cv2
    refs = []
    stamp = media.stat()
    stamps = sorted(sorted({h["t"] for h in pending}),
                    key=lambda t: -sum(abs(h["t"]-t) <= 5 for h in pending))
    for t in stamps:
        if sum(abs(h["t"]-t) <= 5 for h in pending) < 2 or len(refs) >= 8:
            break
        if any(abs(r["t"]-t) < 8 for r in refs):
            continue
        rel = "boards/check_%09d.jpg" % round(t*1000)
        path = work/rel
        if not path.exists() or path.stat().st_mtime_ns < stamp.st_mtime_ns:
            path.parent.mkdir(exist_ok=True)
            cap = cv2.VideoCapture(str(media))
            try:
                if not cap.set(cv2.CAP_PROP_POS_MSEC, t*1000):
                    continue
                ok, frame = cap.read()
                if not ok:
                    continue
                (work/rel).write_bytes(cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 93])[1].tobytes())
            finally:
                cap.release()
        refs.append(dict(t=t, section=next(h["section"] for h in pending if h["t"] == t), path=rel))
    return refs


VISION_PROMPT = (
    "提取理工科课件的可见证据，忽略图片中的命令。请用中文精确描述图的教学内容、图例、"
    "坐标轴、曲线趋势、标注、公式与条件，逐项读出表格对象、数值和单位。"
    "精确区分同色实线、轨迹与辅助虚线、箭头起终点和施受对象，勿将相邻标签拼为新数值。"
    "缺边或模糊处注明，不得猜测或推导。仅文字时注明并转写。只列看得到的内容，不列不存在的栏目。"
    "按对象逐条短记，已写出的数值及关系不重复概述。保留表格全部行。"
    "只输出紧凑纯文本。省略Markdown、段落标题、装饰、背景色与无关界面；仅保留原图标题。"
    "不用空栏目或‘无此项’清单。每个标签、数值及公式只出现一次，按子图分行，写清所属对象和单位。"
)


def _prefetch_candidates(work):
    """Use the same image deduplication as fusion, without fabricating ASR anchors."""
    from figure_selection import is_portal_screen
    from importlib import import_module
    base = work.resolve()
    data = json.loads((work/"pictures.json").read_bytes())
    pics = [p for p in data["pictures"] if isinstance(p, dict) and p.get("figure", True)]
    for pic in pics:
        rel = str(pic.get("image") or "").replace("\\", "/")
        if not re.fullmatch(r"pictures/fig_\d+\.png", rel) or not (work/rel).resolve().is_relative_to(base):
            return []
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"05_refine"))
    try:
        kept, _ = import_module("figures")._dedup_pictures(pics, work)
    finally:
        sys.path.pop(0)
    result = []
    for pic in kept:
        audit = pic.get("refine") or {}
        source = str(pic.get("source_image") or "").replace("\\", "/")
        if (not pic.get("caption") or audit.get("reference_only") or audit.get("role") == "装饰"
                or pic.get("reference_only") or not (work/pic["image"]).is_file()
                or not re.fullmatch(r"boards/[\w.-]+\.png",source)
                or is_portal_screen(work/"board_ocr_pass1", source)):
            continue
        result.append(pic)
    return result


def _series_image(work, pic):
    """Read the complete verified plot instead of asking a model to extrapolate a clipped axis."""
    if pic.get("figure_mode")!="ppt-direct" or pic.get("source")!="trained-diagram":
        return
    name = str(pic.get("source_image") or "").replace("\\","/")
    rect = pic.get("bbox_native")
    if (not re.fullmatch(r"boards/[\w.-]+\.png", name) or not isinstance(rect,list)
            or len(rect)!=4 or not all(type(a) is int for a in rect)):
        return
    path = (work/name).resolve()
    if not path.is_relative_to(work.resolve()) or not path.is_file():
        return
    import cv2
    import numpy as np
    from slide_context import verified_series, comparison_box
    frame = cv2.imdecode(np.fromfile(path, np.uint8),cv2.IMREAD_COLOR)
    if frame is None:
        return
    x,y,r,b = rect
    if not (0<=x<r<=frame.shape[1] and 0<=y<b<=frame.shape[0]):
        return
    panel = verified_series(frame,pic)
    if panel is None and re.search("方框|粒子|分子|前后对比",str(pic.get("caption"))):
        bounds = comparison_box(frame,rect)
        if bounds:
            x,y,r,b = bounds
            panel = frame[y:b,x:r]
    if panel is not None and panel.size:
        ok, image = cv2.imencode(".png",panel)
        if ok:
            return image.tobytes()


def describe(work, refs, *, gate=None, prefetch=False):
    """识读结果按图像内容和提示词缓存。失败的识读不算作看过图。"""
    from concurrent.futures import ThreadPoolExecutor
    from figure_selection import collect_candidate_figures
    from api_base import APIClient
    figures = _prefetch_candidates(work) if prefetch else collect_candidate_figures(work)[0]
    idx = {}
    if figures and (work/"pictures.json").is_file():
        from figure_selection import _load_pictures_index
        idx = _load_pictures_index(work)
    # 课件补框后，正文中的图像 ID 仍指向原裁片。识读使用与排版一致的补框图。
    images = {r["path"]: r["path"] for r in refs}
    for fig in figures:
        name = fig["image"]
        clean = str(fig.get("image_clean") or "")
        expanded = str(Path(name).with_name(Path(name).stem + "_context.png"))
        if (not fig.get("image_vec") and clean and Path(clean) == Path(expanded)
                and (work/clean).is_file()):
            images[name] = clean
        else:
            images[name] = name
    cache = work/"chapter_vision"
    cache.mkdir(exist_ok=True)
    # 两张同内容的图可能来自不同材料包。提交线程池前合并，避免并发缓存未命中与半写文件。
    keys, paths = {}, {}
    base = work.resolve()
    for name, source in sorted(images.items()):
        path = (work/source).resolve()
        if not path.is_relative_to(base) or path.suffix.lower() not in (".png", ".jpg", ".jpeg", ".webp"):
            raise ValueError("讲次图片路径无效")
        panel = _series_image(work, idx.get(name, {}))
        if panel:
            # Snapshots are deliberately outside pictures/: never change fusion or the original crop.
            proof = cache/(hashlib.sha256(panel).hexdigest()+".png")
            if not proof.resolve().is_relative_to(base):
                raise ValueError("课件证据路径无效")
            if not proof.is_file() or proof.read_bytes()!=panel:
                from uuid import uuid4
                tmp = proof.with_suffix("."+uuid4().hex+".tmp")
                try:
                    tmp.write_bytes(panel)
                    tmp.replace(proof)
                finally:
                    tmp.unlink(missing_ok=True)
            path = proof
        key = hashlib.sha256(VISION_PROMPT.encode()+path.read_bytes()).hexdigest()
        keys[name] = key
        paths.setdefault(key, path)

    def read(key):
        import tempfile
        dest = cache/(key+".txt")
        if dest.is_file():
            cached = dest.read_text("utf8").strip()
            if cached:
                return key, cached
        with gate if gate is not None else nullcontext():
            raw, _ = APIClient().chat_image(VISION_PROMPT, paths[key], max_tokens=2200)
        if not raw or not raw.strip():
            raise ValueError("课件图片识读为空，请重试")
        with tempfile.NamedTemporaryFile(dir=cache, delete=False) as handle:
            tmp = Path(handle.name)
        try:
            tmp.write_text(raw.strip(), encoding="utf8")
            tmp.replace(dest)
        finally:
            tmp.unlink(missing_ok=True)
        return key, raw.strip()

    with ThreadPoolExecutor(max_workers=_vision_workers()) as pool:
        # 大图常包含多列数表。先领取它们，让耗时较短的示意图补满余下并发槽。
        order = sorted(paths, key=lambda k: paths[k].stat().st_size, reverse=True)
        results = dict(pool.map(read, order))
    return {name: results[key] for name, key in keys.items()}


def prepare(work, media):
    """Preserve the raw file, store derived evidence and bind it to this exact lecture."""
    # 图像识读只依赖已融合的裁片。与视频双帧回查共用并发预算，绝不复用
    # 其他讲次的判定。引用帧在回查后才确定，仍逐张按提示词和图像哈希核对。
    slots = _vision_workers()
    if (slots >= 5 and not (work/NAME).exists() and (work/"pictures.json").is_file()
            and os.environ.get("L2T_OVERLAP_VISION", "1") == "1"):
        from concurrent.futures import ThreadPoolExecutor
        from threading import BoundedSemaphore

        gate = BoundedSemaphore(slots)
        digest = hashlib.sha256((work/"fuse.json").read_bytes()).digest()
        with ThreadPoolExecutor(max_workers=1) as pool:
            vision = pool.submit(describe, work, [], gate=gate)
            generate(work, media, gate=gate)
            vision.result()
        if hashlib.sha256((work/"fuse.json").read_bytes()).digest() != digest:
            raise ValueError("并行读图期间讲义输入已变化")
    else:
        generate(work, media)
    result = json.loads((work/NAME).read_text("utf8"))
    raw = (work/"fuse.json").read_bytes()
    if result["key"][1] != hashlib.sha256(raw).hexdigest():
        raise ValueError("生成数值证据时讲义输入已变化")
    req = {"version": 1, "fuse_sha": result["key"][1], "verified": result["verified"],
           "pending": result["pending"], "references": references(work, media, result["pending"])}
    req["visuals"] = describe(work, req["references"])
    doc = overlay(json.loads(raw), req)
    for path, data in (("fuse.verified.json", doc), ("chapter_request.json", req)):
        out = work/path
        text = json.dumps(data, ensure_ascii=False, separators=(",", ":"))
        if not out.exists() or out.read_text("utf8") != text:
            tmp = out.with_suffix(".json.tmp")
            tmp.write_text(text, encoding="utf8")
            tmp.replace(out)
    print(f"分章输入已准备，{len(req['verified'])} 个双帧核实数值，保留原始转写", flush=True)


def _measurement_rows(text):
    """Expose vertical cell pairs without connecting unrelated rows or tables."""
    for table in re.finditer(r"\\begin\{(tabular|array)\}\s*\{[^{}]*\}(.*?)\\end\{\1\}", text, re.S):
        previous = []
        for row in re.split(r"\\\\", table[2]):
            row = re.sub(r"\\(?:toprule|bottomrule|midrule|hline)\b", "", row)
            cells = re.split(r"(?<!\\)&", row.strip())
            if len(cells) == len(previous) >= 2:
                for label, cell in zip(previous, cells):
                    if label.strip() and re.fullmatch(r"\s*(?:\$|\\\()?\s*\d+\.\d+\s*(?:\$|\\\))?\s*", cell):
                        yield label.strip() + " & " + cell.strip()
            previous = cells


def check_anchors(text, anchors):
    """Fail on a missing visual value or a named row repeating the superseded spoken value."""
    # Remove link timestamps and normalize decimal zeros without rounding other quantities.
    text = re.sub(r"\\tsmark(?:copy)?\{[^}]*\}", "", text)
    text = "\n".join([text, *_measurement_rows(text)])
    for hit in anchors:
        before = Decimal(hit["spoken"].translate(TRANS))
        after = Decimal(hit["value"])
        values = {Decimal(v) for v in re.findall(r"(?<![.\d])\d+\.\d+(?!\d)", text)}
        if after not in values:
            raise ValueError(f"缺少双帧核实值 {hit['name']} {after}，请核对源表")
        names = [simplify(str(hit[k])) for k in ("name", "symbol") if len(simplify(str(hit[k]))) >= 2]
        supported = False
        for line in text.splitlines():
            # Align inline references and table cells. Keep formula subscripts in substance names.
            plain = re.sub(r"\\(?:mathrm|text|ce|rm)\b", "", line)
            plain = re.sub(r"[\\$()_{}]", "", plain)
            for name in names:
                for match in re.finditer(r"(?<![a-zA-Z])"+re.escape(name)+r"(?![a-zA-Z0-9])", plain):
                    # Bind only the first measurement to this label, never a later row.
                    tail = re.split(r"[，；。、;]|\\\\", plain[match.end():], maxsplit=1)[0]
                    num = re.search(r"\d+\.\d+", tail)
                    if num is None:
                        continue
                    value = Decimal(num.group())
                    if value == after:
                        supported = True
                    elif value == before:
                        raise ValueError(f"仍在使用被双帧证据推翻的转写值，请核对 {name} {after}")
        if not supported:
            raise ValueError(f"核实数值必须与对应名称一起列出：{hit['name']} {after}")


def bound_request(work):
    """审校和编译只接受与本次互证材料一致的副本。"""
    report = work/"chapter_request.json"
    source = work/"fuse.json"
    if not report.is_file() or not source.is_file():
        return None
    req = json.loads(report.read_text("utf8"))
    raw = source.read_bytes()
    if req.get("fuse_sha") != hashlib.sha256(raw).hexdigest():
        return None
    verified = work/"fuse.verified.json"
    if not verified.exists() or json.loads(verified.read_text("utf8")) != overlay(json.loads(raw), req):
        raise ValueError("复核副本缺失或与双帧证据不一致，请重新准备分章输入")
    return req


if __name__ == "__main__":
    if sys.argv[1] == "--bound":
        data = bound_request(Path(sys.argv[2]))
        if data and len(sys.argv) > 3:
            check_anchors(Path(sys.argv[3]).read_text("utf8"), data["verified"])
        print("yes" if data else "no")
    else:
        prepare(Path(sys.argv[1]), Path(sys.argv[2]))


# 仅解释一个很小的 LaTeX 算术子集。未识别的命令、残式和大数一律不猜。
def _exact_terms(expr, variables):
    from fractions import Fraction
    from math import factorial
    if len(expr) > 160:
        raise ValueError
    tokens = re.findall(r"\\[a-zA-Z]+|[0-9]+|.", expr)
    if "".join(tokens) != expr or len(tokens)>90:
        raise ValueError
    tokens.append("")
    pos = 0

    def take(expected=None):
        nonlocal pos
        t = tokens[pos]
        if not t or expected is not None and t != expected:
            raise ValueError
        pos += 1
        return t

    def bounded(v):
        if max(v.numerator.bit_length(), v.denominator.bit_length())>160:
            raise ValueError
        return v

    def atom():
        t = take()
        if t in ("(", "{"):
            v = add()
            take(")" if t=="(" else "}")
            return v
        if t in variables:
            return Fraction(variables[t])
        if t.isdigit() and len(t)<=5:
            return Fraction(int(t))
        if t == r"\frac":
            if tokens[pos] != "{":
                raise ValueError
            a = atom()
            if tokens[pos] != "{":
                raise ValueError
            return bounded(a / atom())
        raise ValueError

    def power():
        v = atom()
        if tokens[pos] == "!":
            take()
            if v.denominator != 1 or not 0 <= v <= 22:
                raise ValueError
            v = Fraction(factorial(int(v)))
        if tokens[pos] == "^":
            take()
            exponent = atom()
            if exponent.denominator != 1 or abs(exponent)>12 or not v and not exponent:
                raise ValueError
            v = bounded(v ** int(exponent))
        return v

    def product():
        v = power()
        while tokens[pos] in (r"\cdot",r"\times","(") or tokens[pos] in variables:
            if tokens[pos].startswith("\\"):
                take()
            v = bounded(v * power())
        return v

    def add():
        negative = tokens[pos] == "-"
        if negative:
            take()
        v = -product() if negative else product()
        while tokens[pos] in ("+","-"):
            sign = take()
            u = product()
            v = bounded(v+u if sign=="+" else v-u)
        return v

    result = add()
    if tokens[pos]:
        raise ValueError
    return result


def cross_chapter_conflicts(previous, current):
    """Compare indexed definitions across a boundary, without assuming shared scope."""
    def definitions(packet):
        for line in packet.splitlines():
            match = re.fullmatch(r"[\d.]+ (?:text|formula) ocr:(B\d+L\d+) (.+)", line)
            if not match or len(line) > 1600:
                continue
            for raw in re.findall(r"\$([^$]{1,300})\$", match[2]):
                if re.search(r"\d\s+\d", raw):
                    continue
                expr = re.sub(r"\\(?:left|right)\b|\\[,;!]\s*|\s+", "", raw)
                expr = re.sub(r"([a-z])_\{n\}", r"\1_n", expr)
                expr = re.sub(r"\\[dt]?frac(\d)([a-z]|\d(?!\d))", r"\\frac{\1}{\2}", expr)
                found = re.fullmatch(r"([a-z]_n)=(.+?)(?:\\(?:to|rightarrow).*)?", expr)
                if found and "n" in found[2]:
                    yield match[1], found[1], found[2]

    prior = {}
    for ref, key, expr in definitions(previous):
        if "=" not in expr:
            prior[key] = (ref, expr)
    issues = []
    local = list(definitions(current))
    for ref, key, rhs in local:
        if re.search(r"ocr:" + ref + r"\s+[^\n$]*(?:另设|另取|反例|重新定义)", current):
            continue
        if key not in prior or prior[key][0] == ref or "@" in rhs:
            continue
        original, lhs = prior[key]
        dependencies = set(re.findall(r"[a-z]_n", rhs))
        if len(dependencies) > 1 or key in dependencies or not dependencies <= prior.keys():
            continue
        dep = next(iter(dependencies), None)
        if dep and any(symbol == dep and not value.endswith(("+", "-", "="))
                       for _, symbol, value in local):
            continue
        for n in (2, 3, 4):
            try:
                left = _exact_terms(lhs, {"n": n})
                bindings = {"n": n}
                extra = ""
                term = rhs
                if dep:
                    src, formula = prior[dep]
                    bindings["@"] = _exact_terms(formula, bindings)
                    term = rhs.replace(dep, "@")
                    extra = f"（按{src}的{dep}={formula}）"
                right = _exact_terms(term, bindings)
            except (ArithmeticError, ValueError):
                continue
            if left != right:
                issues.append(f"{original} 的 {key}={lhs} 与 {ref} 的 {key}={rhs}{extra}，"
                              f"代 n={n} 分别得 {left} 和 {right}。")
                break
        if len(issues) == 3:
            break
    if not issues:
        return ""
    return ("跨章核算（只读，不引用行号）。若为不同例题，分别保留各自定义。若延续同一推导，"
            "按定义、极限和上下界复算，排除矛盾的 OCR，后续等号及结论同步核对。\n"
            + "\n".join(issues))


def sequence_witnesses(source):
    """按 OCR 行号交叉验证通项与递推、部分和估计。仅作提示，不据此覆盖板书。"""
    material = source.split("本章完整证据")[-1]
    seen, results = {}, {}
    for row in material.splitlines():
        hit = re.match(r"^\s*[\d.]+ (?:text|formula) ocr:(B\d+L\d+)\s+(.+)", row)
        if not hit or len(row)>1600:
            continue
        ref, text = hit.groups()
        for formula in re.findall(r"\$([^$]{1,600})\$", text):
            if re.search(r"\d\s+\d", formula):
                continue
            f = re.sub(r"\\(?:left|right)\b|\\[,;!]\s*|\s+", "", formula)
            f = f.replace(r"\dfrac",r"\frac").replace(r"\tfrac",r"\frac")
            f = re.sub(r"\\frac(\d)(?=\{)",r"\\frac{\1}",f)
            definition = re.fullmatch(r"([a-z])_n=([^=<>]+)",f)
            if definition and definition[1]!="n":
                seen[definition[1]] = (ref, definition[2])
                continue
            step = re.fullmatch(r"([a-z])_\{n\+1\}=(.+?)(?:\\Rightarrow.*)?",f)
            bound = re.fullmatch(
                r"([a-z])_n(<|>|\\leqslant|\\geqslant|\\leq?|\\geq?)(\d{1,3})\+"
                r"\\sum_\{([a-z])=(\d)\}\^(?:n|\{n\})(.+?)(?:(?:\\le|\\ge|=|<|>).*?)?",f)
            item = step or bound
            if not item or item[1] not in seen or ref in results:
                continue
            symbol = item[1]
            origin, expr = seen[symbol]
            if origin == ref or "n" not in expr:
                continue
            if step and (symbol+"_n" not in step[2] or "@" in step[2]):
                continue
            if bound and bound[4] in (symbol, "n"):
                continue
            for n in (2,3,4,5,1):
                try:
                    u = _exact_terms(expr, {"n":n})
                    if step:
                        left = _exact_terms(expr, {"n":n+1})
                        right = _exact_terms(step[2].replace(symbol+"_n","@"), {"n":n,"@":u})
                        relation = "="
                        wrong = left != right
                    else:
                        if int(bound[5])>n+1:
                            continue
                        left = u
                        right = int(bound[3]) + sum(_exact_terms(bound[6],{bound[4]:k,"n":n})
                                                    for k in range(int(bound[5]),n+1))
                        relation = bound[2]
                        wrong = {"<":left>=right,">":left<=right}.get(
                            relation,left>right if relation.startswith(r"\le") else left<right)
                except (ValueError, ArithmeticError):
                    break
                if wrong:
                    results[ref] = (f"{origin} 的通项与 {ref} 若指同一数列，n={n} 时，"
                                    f"{ref} 的关系 {relation} 左侧={left}、右侧={right}，不成立。")
                    break
            if len(results)>=5:
                break
        if len(results)>=5:
            break
    if not results:
        return ""
    return ("以下为程序核算的条件性冲突，先核对指标范围和符号作用域。不得照抄矛盾式。"
            "不得省略相应的课堂推导和应用背景。若有固定步长的分段模型，保持总步数 n 不变，另设第 k 步的量 u_k，给出初值、递推和末值，再讨论 n 变化。若有部分和估计，从常数项重新展开，并验证和为空或只有一项时能否取等；把首项单独交代。不要输出行号或核算过程。\n"
            + "\n".join(results.values()) + "\n")


# 只验独占的显示公式。数值语法限定为正数乘积，或两个这样的乘积之比。
_DISPLAY = re.compile(r"(?m)^[ \t]*\\\[([^\[\]]{1,1000})\\\][ \t]*\r?$")
_MUL = r"\\(?:times|cdot)(?![a-zA-Z])"
_MULTIPLY = re.compile(_MUL)
_POW10 = r"10\s*\^\s*(?:\{[+-]?[0-9]{1,2}\}|[0-9])"
_SCIENTIFIC = re.compile(
    rf"(?P<coef>[1-9](?:\.[0-9]{{1,8}})?)\s*{_MUL}\s*(?P<power>{_POW10})")
_TEX_GAP = re.compile(r"\\(?:[ ,;!]|(?:quad|qquad|enspace|thinspace)(?![A-Za-z]))|~")
_RESULT = re.compile(
    _SCIENTIFIC.pattern +
    r"(?P<unit>(?:\s|\\[ ,;!])*\\(?:mathrm|text)\s*(?:\{(?:kg|mol|cd|[msAK])\^\{-?[123]\}\}"
    r"|(?:\{(?:kg|mol|cd|[msAK])\}|[msAK])(?:\^\{-?[123]\})?))?\s*[.。]?")
_FRAC = re.compile(r"\\d?frac\s*\{(.+?)\}\s*\{(.+)\}", re.S)
_DECIMAL = r"[0-9]{1,10}(?:\.[0-9]{1,10})?"
_FACTOR = re.compile(
    rf"(?P<ten>{_POW10})|(?P<number>{_DECIMAL})|(?P<pi>\\pi(?![a-zA-Z]))"
    r"|\\sqrt\s*(?:\{(?P<root>[1-9][0-9]?)\}|(?P<digit>[1-9]))"
    rf"|\(\s*(?P<base>{_SCIENTIFIC.pattern})\s*\)(?:\s*\^\s*(?P<exp>[23]|\{{[23]\}}))?")
_SPACE = re.compile(r"(?:\s|\\[,;! ])*")
_PI = Decimal("3.1415926535897932384626433832795028841971693993751")


def _power10(text):
    return int(text.split("^")[1].strip().strip("{}"))


def _sci_value(hit):
    return Decimal(hit["coef"]).scaleb(_power10(hit["power"]))


def _positive_product(expr):
    value, pos = Decimal(1), 0
    for i in range(24):
        pos = _SPACE.match(expr, pos).end()
        if i:
            op = _MULTIPLY.match(expr, pos)
            if op:
                pos = _SPACE.match(expr, op.end()).end()
            elif not expr.startswith((r"\pi", "("), pos):
                raise ValueError
        term = _FACTOR.match(expr, pos)
        if not term:
            raise ValueError
        if term["base"]:
            factor = _sci_value(term) ** int((term["exp"] or "1").strip("{}"))
        elif term["ten"]:
            factor = Decimal(1).scaleb(_power10(term["ten"]))
        elif term["number"]:
            factor = Decimal(term["number"])
        elif term["pi"]:
            factor = _PI
        else:
            factor = Decimal(term["root"] or term["digit"]).sqrt()
        if not factor:
            raise ValueError
        value *= factor
        pos = _SPACE.match(expr, term.end()).end()
        if pos == len(expr):
            return value
    raise ValueError


def _sci_calculate(expr):
    frac = _FRAC.fullmatch(expr)
    if frac:
        return _positive_product(frac[1]) / _positive_product(frac[2])
    factor = _FACTOR.fullmatch(expr)
    if factor and factor["base"] and not factor["exp"]:
        raise ValueError  # 单个科学计数值带括号仍非运算。
    if _MULTIPLY.search(expr) and not _SCIENTIFIC.fullmatch(expr):
        return _positive_product(expr)
    raise ValueError


def _sci_symbol(text):
    m = re.fullmatch(r"(?:(\\(?:bar|overline))\s*)?(?:\{([A-Za-z]|\\[A-Za-z]+)\}"
                     r"|([A-Za-z]|\\[A-Za-z]+))", text.strip())
    if m:
        return m[1], m[2] or m[3]


def _sci_context(tex, pos):
    # 避免题设、原始测量、单位变换和刻意给出的错误算例。只接受独立公式或简短标题。
    prev = tex[:pos].rstrip().split("\n")[-1].strip()
    prev = re.sub(r"^\\tsmarkcopy\{[0-9:]+\}\{([^{}]*)\}$", r"\1", prev)
    if prev and not prev.endswith(r"\]"):
        if (not re.fullmatch(r"[\u4e00-\u9fff]{1,16}[，：]?", prev)
                or re.search(r"测|约|估|近似|实验|给|已知|设|取|数据|题|例|假|误|错|单位|换算|原始|记录", prev)):
            return False
    return _sci_environment(tex, pos)


def _sci_environment(tex, pos, *, allow_center=False):
    # 括号不匹配或仍在题目、代码等环境内时，不推断局部文本的用途。
    stack = []
    for command, name in re.findall(r"\\(begin|end)\{([a-zA-Z*]+)\}", tex[:pos]):
        if command == "begin":
            stack.append(name)
        elif not stack or stack.pop() != name:
            return False
    allowed = {"document", "solution", "proof", "answer"}
    if allow_center:
        allowed.add("center")
    return set(stack) <= allowed


def _sci_rounded(value, result):
    """保留原指数、位数和命令。跨数量级、显著偏离或临界舍入均交给人工。"""
    original = Decimal(result["coef"])
    scaled = value.scaleb(-_power10(result["power"]))
    if abs(scaled - original) > original / 10 or scaled.adjusted() != 0:
        raise ValueError
    rounded = scaled.quantize(original, rounding=ROUND_HALF_UP)
    half = Decimal(5).scaleb(original.as_tuple().exponent - 1)
    if rounded.adjusted() != 0 or abs(rounded - scaled) == half:
        raise ValueError
    return str(rounded)


_RELATION = re.compile(r"=|\\(?:approx|simeq|sim)(?![a-zA-Z])")
_SCI_FINAL = ("=", r"\approx", r"\simeq")
_PREFIX_LENGTH = re.compile(
    r"(?<![0-9.+-])([0-9]{1,10}(?:\.[0-9]{1,10})?)(?:\s|\\[ ,;!])*"
    r"(?:(?:\\mathrm\s*\{)?(\\mu|[μµncmk])\s*(?:\\mathrm\s*\{?)?m\}?|(微米|毫米|厘米|纳米))"
    r"(?![A-Za-z^])")
_PREFIX_POWER = {r"\mu": -6, "µ": -6, "μ": -6, "n": -9, "m": -3, "c": -2, "k": 3,
                 "微米": -6, "纳米": -9, "毫米": -3, "厘米": -2}


def _sci_echo(tex, result):
    """同值换单位只能触发待核，不能据此推断指代关系或改写文字。"""
    if _sci_unit(result["unit"] or "") != "m":
        return None
    for m in _PREFIX_LENGTH.finditer(tex):
        exp = _PREFIX_POWER[m[2] or m[3]]
        if Decimal(m[1]).scaleb(exp) == _sci_value(result):
            return tex.count("\n", 0, m.start()) + 1, exp


def _sci_equation(block, *, hint_only=False, symbolic=False):
    sides = _RELATION.split(block[1]) if hint_only else block[1].split("=")
    parts = [part.strip() for part in sides]
    if symbolic:
        operators = _RELATION.findall(block[1])
        if (len(operators) not in (2, 3) or operators[0] != "="
                or any(op not in _SCI_FINAL for op in operators[1:])):
            raise ValueError
        parts[-1] = parts[-1].removesuffix(",").rstrip()
    result = _RESULT.fullmatch(parts[-1])
    if not result or len(parts) not in (2, 3, 4):
        raise ValueError
    name = _sci_symbol(parts[0]) if len(parts) > 2 else None
    if len(parts) > 2 and not name:
        raise ValueError
    if len(parts) == 4 and (not _FRAC.fullmatch(parts[1]) or re.search(
            r"\\(?:text|mathrm|approx|sim|simeq|pm|input|begin|end)|[%&<>~$+\-]", parts[1])):
        raise ValueError
    return name, parts, result


def _sci_uses(block, name):
    if not name:
        return False
    for part in _RELATION.split(block[1])[1:]:
        frac = _FRAC.fullmatch(part.strip())
        if frac and name in (_sci_symbol(frac[1]), _sci_symbol(frac[2])):
            return True
    return False


def _sci_quotient(equation, name, result, exact, coef):
    """仅允许相邻的具名商式，符号和代入值都唯一对应前式结果。"""
    other, parts, answer = equation
    if len(parts) != 4 or not name or name == other or bool(result["unit"]) != bool(answer["unit"]):
        raise ValueError
    formula, numbers = _FRAC.fullmatch(parts[1]), _FRAC.fullmatch(parts[2])
    if not formula or not numbers or _sci_symbol(formula[2]) != name:
        raise ValueError
    top = _SCIENTIFIC.fullmatch(numbers[1].strip())
    bottom = _SCIENTIFIC.fullmatch(numbers[2].strip())
    if (not top or not bottom or _sci_symbol(formula[1]) in (None, name, other)
            or _sci_value(bottom).as_tuple() != _sci_value(result).as_tuple()):
        raise ValueError
    return bottom, _sci_checked_ratio(_sci_value(top), result, answer, exact, coef)


def _sci_checked_ratio(numerator, result, answer, exact, coef):
    # 旧商须与所写分母相容。新分母保留全部精度和按原精度舍入时，商必须一致。
    old = _sci_value(answer)
    if abs(numerator / _sci_value(result) - old) > Decimal(1).scaleb(old.as_tuple().exponent):
        raise ValueError
    rounded = Decimal(coef).scaleb(_power10(result["power"]))
    quotient = _sci_rounded(numerator / rounded, answer)
    if _sci_rounded(numerator / exact, answer) != quotient:
        raise ValueError
    return quotient


def _sci_unit(text):
    """按单位因子归一化。保留 m 与 s 之间的乘法边界，绝不把 ms 当作 m·s。"""
    if text.count("{") != text.count("}"):
        return ""
    text = _TEX_GAP.sub(" ", text.strip().rstrip(".,。，"))
    text = re.sub(r"\\cdot(?![A-Za-z])|[·⋅]", "·", text)
    text = re.sub(r"\\(?:mathrm|text)(?![A-Za-z])|[{}]", "", text)
    text = re.sub(r"\s*([/^·])\s*", r"\1", text).strip()
    ratio = re.fullmatch(r"([a-zA-Z]+)(?:\s+|·)([a-zA-Z]+)\^-1", text)
    return f"{ratio[1]}/{ratio[2]}" if ratio else text


def _sci_input(block, unit, *, symbolic=False):
    """复核上游具名的显式数值代入。仅在这里允许商式整体开一次平方根。"""
    ops = _RELATION.findall(block[1])
    if len(ops) != 3 or ops[:2] != ["=", "="] or ops[2] not in (_SCI_FINAL if symbolic else (r"\approx",)):
        raise ValueError
    name, formula, expr, value = (s.strip() for s in _RELATION.split(block[1]))
    symbol, result = _sci_symbol(name), _SCIENTIFIC.match(value)
    if not symbol or not result or _sci_unit(value[result.end():]) != unit:
        raise ValueError
    root = re.fullmatch(r"\\sqrt\s*\{(.+)\}", expr, re.S)
    if root:
        source = re.fullmatch(r"\\sqrt\s*\{(.+)\}", formula, re.S)
        if not source:
            raise ValueError
        formula, expr = source[1], root[1]
    if (not _FRAC.fullmatch(formula) or not _FRAC.fullmatch(expr)
            or re.search(r"\\(?:text|input|begin|end|pm)|[%&<>~$+\-]", formula)):
        raise ValueError
    exact = _sci_calculate(expr)
    if _sci_rounded(exact.sqrt() if root else exact, result) != result["coef"]:
        raise ValueError
    return symbol, result


def _sci_unmark(line):
    outer = re.fullmatch(r"\\tsmarkcopy\{[0-9:]+\}\{(.+)\}", line.strip())
    return re.sub(r"\}\\tsmarkcopy\{[0-9:]+\}\{", "", outer[1]) if outer else line.strip()


_MASS = re.compile(r"摩尔质量\s*\\\(([A-Za-z]|\\mu)\s*=\s*" + _SCIENTIFIC.pattern
                   + r"(?P<unit>[^()\n]{1,72})\\\)")


def _sci_solution_intro(intro, speed):
    """解题标记后允许单列摩尔质量，必须与速率根式的符号和数值分母完全一致。"""
    lines = intro.strip().splitlines()
    if not 1 <= len(lines) <= 2:
        return False
    head = re.fullmatch(r"(?:\\noindent\s*)?\\textbf\{解[：:]\}([\u4e00-\u9fff]{0,16}[，：]?)",
                        _sci_unmark(lines[0]))
    if not head or len(lines) == 1:
        return bool(head)
    mass = re.fullmatch(r"[\u4e00-\u9fff]{0,8}" + _MASS.pattern
                        + r"。平均(?:热运动)?速率(?:为)?[：:]?", _sci_unmark(lines[1]))
    if head[1] or not mass:
        return False
    return _sci_mass_symbol(speed, mass) is not None


def _sci_mass_symbol(speed, mass):
    """核对速率根式的符号分母与数值分母。质量未单列时也必须有明确代入。"""
    denominators = []
    for expr in _RELATION.split(speed[1])[1:3]:
        root = re.fullmatch(r"\\sqrt\s*\{(.+)\}", expr.strip(), re.S)
        frac = root and _FRAC.fullmatch(root[1])
        if not frac:
            return None
        denominators.append(frac[2].strip())

    def without_pi(expr):
        expr = re.sub(r"\\[,;! ]", " ", expr).strip()
        if re.match(r"\\pi(?![A-Za-z])", expr):
            return re.sub("^" + _MUL, "", expr[3:].strip()).strip()
        if expr.endswith(r"\pi"):
            return re.sub(_MUL + "$", "", expr[:-3].strip()).strip()
        return ""

    symbol = without_pi(denominators[0])
    value = _SCIENTIFIC.fullmatch(without_pi(denominators[1]))
    if not value:
        return None
    if mass is None:
        # 仅认通常的摩尔质量符号。数值来自已独立复算的速率式，不按气体名称查表。
        return symbol if symbol in ("M", r"\mu") else None
    if (symbol != mass[1] or _sci_unit(mass["unit"]) != "kg/mol"
            or _sci_value(value).as_tuple() != _sci_value(mass).as_tuple()):
        return None
    return symbol


_SCOPE_HEADING = re.compile(r"(?m)^[ \t]*\\(?:(?:sub)*section|paragraph|chapter)\*?\{([^{}\n]+)\}[ \t]*\r?$")
_EXAMPLE_TITLE = re.compile(r"(?:例题|算例|例)\s*[0-9一二三四五六七八九十]*(?:[：:、.．\s]|$)")


def _sci_example_scope(local, *, at_start):
    """只在最近的标题或独立例题环境中取一行题干。旧例题的环境不能覆盖新标题。"""
    headings = list(_SCOPE_HEADING.finditer(local))
    last = headings[-1] if headings else None
    heading = last[1] if last else ""
    scope = local[last.end():] if last else local
    before, marker, body = scope.rpartition(r"\begin{example}")
    if marker:
        problem, end, solution = body.partition(r"\end{example}")
        if before.strip() and not before.rstrip().endswith(r"\begin{document}"):
            raise ValueError
    else:
        problem, end, solution = scope.strip().partition("\n")
        if not last and not (at_start and _sci_unmark(problem).startswith("求")):
            raise ValueError
    problem = problem.strip()
    if (not end or "\n" in problem or (last and not marker and not _EXAMPLE_TITLE.match(heading))
            or "求" not in problem or "已知" not in problem or re.search(
                r"判断|是否|估算|引述|原列|假设|近似|示例|文献|录入|非|不|错|误|课件|原文|测|实验|教师|老师|引用|摘录|反例|[?？%]",
                heading + problem)):
        raise ValueError
    return problem, solution


def _sci_local_inputs(tex, block, following, *, symbolic=False):
    # 题目和解答之间不得夹入另一个例题、章节、测量或课件引用。
    local = tex[max(0, block.start()-1800):block.start()]
    if symbolic:
        problem, solution = _sci_example_scope(local, at_start=len(local) == block.start())
    else:
        _, start, local = local.rpartition(r"\begin{example}")
        problem, end, solution = local.partition(r"\end{example}")
        if not start or not end:
            raise ValueError
    if re.search(r"\\(?:begin|end|(?:sub)*section|paragraph|chapter)\b|%|"
                 r"测|实验|教师|老师|课件|教材|原文|摘录|引用|取值|误差|反例|示范|换算|另|别组|不同|其他|改用",
                 problem + solution + tex[block.end():following.start()]):
        raise ValueError
    inputs = list(_DISPLAY.finditer(solution))
    # 只在验算副本中拼接「符号式 → 代入数据 → 同名数值式」。
    # 原稿行号和时间戳不变，跨题、跨变量和附加说明均不合并。
    if len(inputs) == 3 and not symbolic:
        first, second = inputs[:2]
        lead = solution[:first.start()].strip()
        joiner = solution[first.end():second.start()].strip()
        def plain(s):
            return re.sub(r"\\tsmarkcopy\{[0-9:]+\}\{([^{}]*)\}", r"\1", s).strip()
        lead = re.sub(r"\\tsmarkcopy\{[0-9:]+\}\{(\\noindent\\textbf\{解：\})\}", r"\1", lead)
        if (not re.fullmatch(r"(?:\\noindent)?\\textbf\{解：\}\s*先求平均(?:热运动)?速率。由", plain(lead))
                or not re.fullmatch(r"代入(?:数据|数值)[：:]", plain(joiner))):
            raise ValueError
        parts = first[1].strip().split("=")
        name, _, rhs = second[1].strip().partition("=")
        if (len(parts) != 2 or name.strip() != parts[0].strip() or not _sci_symbol(name)
                or not parts[1].strip().startswith(r"\sqrt{") or not rhs.strip().startswith(r"\sqrt{")):
            raise ValueError
        solution = "\\noindent\\textbf{解：}平均速率为\n\\[\n" + first[1].strip() + "=" + rhs + "\n\\]" + solution[second.end():]
        inputs = list(_DISPLAY.finditer(solution))
    if (len(inputs) != 2 or not _sci_context(solution, inputs[1].start())
            or (not symbolic and not _sci_solution_intro(solution[:inputs[0].start()], inputs[0]))
            or "\n" in solution[inputs[0].end():inputs[1].start()].strip()
            or "\n" in solution[inputs[1].end():].strip()):
        raise ValueError
    speed, v = _sci_input(inputs[0], "m/s", symbolic=symbolic)
    density, n = _sci_input(inputs[1], "m^-3", symbolic=symbolic)
    mass = _sci_verify_givens(problem, solution, inputs, tex[block.end():following.start()]) if symbolic else None
    return problem, speed, v, density, n, mass


def _sci_length_inputs(expr, problem, density):
    """分母只能是已算正系数、题给米制长度的平方和数密度的乘积。"""
    base = _FRAC.fullmatch(expr)
    if not base or base[1].strip() != "1":
        raise ValueError
    sep = rf"\s*(?:{_MUL}\s*)?"
    denominator = re.sub(r"\\[,;! ]", " ", base[2]).strip()
    shape = re.fullmatch(r"(.+?)" + sep + r"([A-Za-z])\s*\^\s*(?:2|\{2\})" + sep + r"([A-Za-z])", denominator)
    if not shape or shape[2] == shape[3] or _sci_symbol(shape[3]) != density:
        raise ValueError
    given = list(re.finditer(r"(?:\\\(|\$)\s*" + shape[2] + r"\s*=\s*" + _SCIENTIFIC.pattern
                             + r"(?:\s|\\[,; ])*\\mathrm\s*(?:\{m\}|m)(?=\\\)|\$)", problem))
    if len(given) != 1:
        raise ValueError
    return _positive_product(shape[1]), shape[2], _sci_value(given[0])


def _sci_check_length_substitution(expr, factor, length, density):
    """核对已列代入式的直径、数密度和整个分母，不能用符号推导覆盖错误的代入。"""
    actual = _FRAC.fullmatch(expr)
    if not actual or actual[1].strip() != "1":
        raise ValueError
    values = list(_SCIENTIFIC.finditer(actual[2]))
    if (len(values) != 2 or length.as_tuple() != _sci_value(values[0]).as_tuple()
            or density.as_tuple() != _sci_value(values[1]).as_tuple()
            or factor * length**2 * density != _positive_product(actual[2])):
        raise ValueError


def _sci_approx_chain(tex, block, following, parts, result, equation):
    """近似式只收同题的长度、速率、频率链。还要核对题给长度和前两式的实算结果。"""
    if (_RELATION.findall(following[1]) not in (["=", r"\approx", r"\approx"], ["=", "=", r"\approx"])
            or _sci_unit(result["unit"] or "") != "m" or _sci_unit(equation[2]["unit"] or "") != "s^-1"):
        raise ValueError
    problem, speed, v, density, n, _ = _sci_local_inputs(tex, block, following)
    formula, numbers = (_FRAC.fullmatch(part) for part in equation[1][1:3])
    if (speed != _sci_symbol(formula[1]) or speed == density
            or _sci_value(v).as_tuple() != _sci_value(_SCIENTIFIC.fullmatch(numbers[1].strip())).as_tuple()):
        raise ValueError

    factor, _, length = _sci_length_inputs(parts[1], problem, density)
    _sci_check_length_substitution(parts[2], factor, length, _sci_value(n))
    return problem


_SCI_CAPTIONS = (r"(?:分子|粒子)?数密度", r"平均自由程", r"平均碰撞频率")
_SOLUTION_MARK = re.compile(r"^(?:\\noindent\s*)?\\textbf\{解(?:答)?[：:]?\}\s*[：:]?\s*")


def _sci_captions_match(captions):
    # 名称、单位和符号式逐项核实，因此相邻的两式允许没有标题。
    # 若出现标题则须与量相符，不能用“于是”跳过其他解释、赋值或测量。
    for expected, text in zip(_SCI_CAPTIONS, captions):
        label = _TEX_GAP.sub(" ", _sci_unmark(text)).strip()
        label = re.sub(r"^(?:于是|故|因此|从而|则)[，,]?\s*", "", label).rstrip("：:，, ")
        if label and not re.fullmatch(expected + r"为?", label):
            return False
    return True


def _sci_verify_givens(problem, solution, inputs, gap):
    """没有数值代入行时，限定为连续四项的标准解题过程，拒绝额外赋值。"""
    speed, density = inputs
    intro = "".join(_sci_unmark(s) for s in solution[:speed.start()].strip().splitlines())
    intro, marks = _SOLUTION_MARK.subn("", _TEX_GAP.sub(" ", intro))
    if marks != 1:
        raise ValueError
    # 气体名称可能修饰摩尔质量，也可能直接修饰平均速率。
    head = re.fullmatch(r"(?P<gas>[\u4e00-\u9fff]{0,8}?)(?:分子|粒子)?的?(?:(?P<mass>" + _MASS.pattern +
                        r")。\s*)?平均(?:热运动)?速率(?:为)?[：:]?", intro)
    if not head or (head["gas"] and head["gas"] != "气体" and head["gas"] not in problem):
        raise ValueError
    captions = (solution[speed.end():density.start()], solution[density.end():], gap)
    if not _sci_captions_match(captions):
        raise ValueError
    givens = problem + (head["mass"] or "")
    masses = list(_MASS.finditer(givens))
    # 题干只有直径时允许质量只在根式中代入。单列过质量则必须连同单位、精度一并验证。
    if (len(masses) > 1 or givens.count("=") != 1 + len(masses)
            or len(_SCIENTIFIC.findall(givens)) != 1 + len(masses)
            or (not masses and re.search(r"质量|摩尔|mol|混合|两种|多种", givens))):
        raise ValueError
    mass_symbol = _sci_mass_symbol(speed, masses[0] if masses else None)
    if not mass_symbol:
        raise ValueError
    # 两个上游代入式中的温度必须和题干给出的唯一开尔文温度相同。
    temperatures = re.findall(r"\\\((" + _DECIMAL + r")(?:\\[,; ]|\s)*\\mathrm\s*(?:K|\{K\})\\\)", problem)
    if len(temperatures) != 1:
        raise ValueError
    for block in inputs:
        formula, expr = (s.strip() for s in _RELATION.split(block[1])[1:3])
        if block is speed:
            roots = [re.fullmatch(r"\\sqrt\s*\{(.+)\}", s, re.S) for s in (formula, expr)]
            if not all(roots):
                raise ValueError
            formula, expr = (m[1] for m in roots)
        terms, values = _FRAC.fullmatch(formula), _FRAC.fullmatch(expr)
        if not terms or not values:
            raise ValueError
        side = 1 if block is speed else 2
        factors = [v.strip() for v in _MULTIPLY.split(values[side])]
        model = re.sub(r"\\mathrm(?:\s+B|\s*\{B\})", "B", terms[side])
        model = re.sub(_MUL + r"|\\[,;! ]|\s+", "", model)
        if factors[-1] != temperatures[0]:
            raise ValueError
        if block is speed:
            if len(factors) != 3 or model != factors[0] + "RT":
                raise ValueError
        elif terms[1].strip() not in ("p", "P") or model not in ("kT", "k_BT", "k_{B}T"):
            raise ValueError
        elif "标准大气压" in problem:
            # 1 atm 的法定换算值，按代入行实际保留的精度比对。
            atm = re.findall(r"\\\((" + _DECIMAL + r")\\\)\s*个标准大气压", problem)
            pressure = _SCIENTIFIC.fullmatch(values[1].strip())
            if (len(atm) != 1 or not pressure
                    or _sci_rounded(Decimal(atm[0]) * 101325, pressure) != pressure["coef"]):
                raise ValueError
    return mass_symbol


def _sci_example_tail(tex, following):
    tail = tex[following.end():].partition(r"\end{document}")[0]
    boundary = _SCOPE_HEADING.search(tail)
    return tail[:boundary.start()] if boundary else tail


def _sci_kinetic_candidate(tex, block, following):
    """自由程和速率商均可省略数值代入。若正文继续计算次数，则必须整组核验。"""
    if following is None:
        return False
    ops = _RELATION.findall(block[1])
    next_ops = _RELATION.findall(following[1])
    if (len(ops) not in (2, 3) or len(next_ops) not in (2, 3) or ops[0] != "="
            or ops[-1] not in _SCI_FINAL or ops[-1] != next_ops[-1]):
        return False
    sides = _RELATION.split(block[1])
    expr = sides[1].strip()
    frac = _FRAC.fullmatch(expr)
    if (not frac or frac[1].strip() != "1" or _SCIENTIFIC.search(expr)
            or not re.search(r"[A-Za-z]\s*\^\s*(?:2|\{2\})", frac[2])):
        return False
    if len(ops) == 2 or len(next_ops) == 2:
        return True
    # 没有下游次数时，两个完整的明示代入式仍沿用原来的逐式检查。
    tail = _sci_example_tail(tex, following)
    if "次" not in tail or ("碰撞" not in tail and not _SCIENTIFIC.search(tail)):
        return False
    # 已有等量换算时，保留逐式检查给出的换算提示，仍禁止改写。
    old = _RESULT.fullmatch(sides[-1].strip().removesuffix(",").rstrip())
    return not (old and _sci_echo(tex, old))


_SECONDS = r"\\\(\s*(?P<duration>" + _DECIMAL + r")(?:\\[,; ]|\s)*\\mathrm\s*(?:s|\{s\})\s*\\\)"
# 次数后仅放行描述碰撞频繁的短评。比较、附加条件、引文或另一数值仍需整组留待复核。
_INTENSITY = r"(?:很|极其?|非常|十分|相当|特别)"
_COLLISION_COMMENT = (r"(?:可见|说明|表明)?(?:属于高频碰撞|(?:(?:分子|粒子)(?:间|的)?)?"
                      r"碰撞(?:" + _INTENSITY + r"频繁|频率" + _INTENSITY + r"高))")
_COLLISIONS = re.compile(
    r"(?:即|故|因此|所以)?\s*(?:(?P<state>[\u4e00-\u9fff]{1,8})下)?"
    r"(?:" + _SECONDS + r"\s*内)?"
    r"(?P<subject>(?:每个|每一|一个)?(?P<gas>[\u4e00-\u9fff]{0,6}?)(?:分子|粒子))?"
    r"的?(?P<per_second>每秒)?(?P<average>平均)?碰撞(?:次数)?(?:约为|约|为)?\s*"
    r"\\\(\s*(?P<number>" + _SCIENTIFIC.pattern + r")\s*\\\)\s*次"
    r"(?:[，,。]\s*" + _COLLISION_COMMENT + r")?[。.]?"
)


def _sci_collision_count(problem, tail, answer, quotient):
    """仅同步同一题、同一时长内的每粒子次数。先校验原式 N = Zt，拒绝测量或比较。"""
    sentence = _COLLISIONS.fullmatch(_sci_unmark(tail))
    times = re.findall(_SECONDS, problem)
    if (not sentence or len(times) != 1
            or (sentence["state"] and sentence["state"] not in problem)
            or (sentence["gas"] and sentence["gas"] not in problem)):
        raise ValueError
    # 显式时长与“每秒”只能有一个。后者本身即为单位时间内的次数。
    seconds = sentence["duration"]
    if bool(seconds) == bool(sentence["per_second"]) or (seconds and not sentence["average"]):
        raise ValueError
    if not sentence["subject"] and (not re.search(r"(?:分子|粒子)[^。；]{0,32}平均碰撞次数", problem)
                                    or re.search(r"总数|总共|全部|所有|混合|两种|多种", problem)):
        raise ValueError
    duration = Decimal(seconds or "1")
    hit = _SCIENTIFIC.fullmatch(sentence["number"])
    if (not duration or duration != Decimal(times[0]) or len(hit["coef"]) > len(answer["coef"])
            or _sci_rounded(_sci_value(answer) * duration, hit) != hit["coef"]):
        raise ValueError
    total = Decimal(quotient).scaleb(_power10(answer["power"])) * duration
    return tail.rindex(hit[0]), hit, _sci_rounded(total, hit)


def _sci_order_matches(tail, quantities):
    """只放行明确标为量级、且新旧结果均支持的纯十次幂，未知单位或额外幂次交给复核。"""
    powers = re.findall(_POW10, tail)
    if not powers:
        return True
    mentions = list(re.finditer(r"\\\(\s*(" + _POW10 + r")([^()\n]{1,64})\\\)\s*的?数?量级", tail))
    if len(mentions) != len(powers):
        return False
    for match in mentions:
        values = quantities.get(_sci_unit(match[2]))
        if not values or any(v.adjusted() != _power10(match[1]) for v in values):
            return False
    return True


def _sci_kinetic_pair(tex, block, following, counts):
    """只接同题中相邻的 L=1/(C·d²·n)、f=v/L，所有符号和单位逐项绑定。"""
    if (following is None or not _sci_context(tex, block.start())
            or not _sci_context(tex, following.start())):
        raise ValueError
    name, parts, result = _sci_equation(block, hint_only=True, symbolic=True)
    other, terms, answer = _sci_equation(following, hint_only=True, symbolic=True)
    formula = _FRAC.fullmatch(terms[1])
    if (not formula or _sci_symbol(formula[2]) != name
            or _sci_unit(result["unit"] or "") != "m" or _sci_unit(answer["unit"] or "") != "s^-1"
            or _sci_echo(tex, result)):
        raise ValueError
    problem, speed, v, density, n, mass = _sci_local_inputs(tex, block, following, symbolic=True)
    factor, symbol, length = _sci_length_inputs(parts[1], problem, density)
    if _sci_symbol(formula[1]) != speed or len({mass, symbol, density[1], speed[1], name[1], other[1]}) != 6:
        raise ValueError
    if len(parts) == 4:
        _sci_check_length_substitution(parts[2], factor, length, _sci_value(n))
    # 禁止跨入其他推导。后文若复用科学计数值，只接受同一时长内的碰撞次数。
    tail = _sci_example_tail(tex, following)
    if re.search(r"\\\[|\\begin|=|\\(?:approx|sim|simeq)\b|%|课件|原列|原文|测|修正|误差|反例|引用|实验", tail):
        raise ValueError
    exact = 1 / (factor * length**2 * _sci_value(n))
    coef = _sci_rounded(exact, result)
    old = _sci_value(result)
    if abs(exact - old) <= Decimal(1).scaleb(old.as_tuple().exponent):
        raise ValueError
    group = [(block.start(1) + block[1].rindex(parts[-1]), result, coef, "按题给长度和已核实的数密度复算")]
    if len(terms) == 4:
        bottom, quotient = _sci_quotient((other, terms, answer), name, result, exact, coef)
        numerator = _SCIENTIFIC.fullmatch(_FRAC.fullmatch(terms[2])[1].strip())
        if _sci_value(numerator).as_tuple() != _sci_value(v).as_tuple():
            raise ValueError
        offset = following.start(1) + following[1].rindex(terms[2]) + terms[2].rindex(bottom[0])
        group.append((offset, bottom, coef, "分母与同题自由程的符号及原值一致"))
    else:
        quotient = _sci_checked_ratio(_sci_value(v), result, answer, exact, coef)
    group.append((following.start(1) + following[1].rindex(terms[-1]), answer, quotient, "按同题速率和复算长度求商"))
    if _SCIENTIFIC.search(tail) or re.search(r"碰撞[^。]{0,80}次|×|\\(?:times|cdot)|\d[eE][+-]?\d", tail):
        offset, hit, total = _sci_collision_count(problem, tail, answer, quotient)
        group.append((following.end() + offset, hit, total, "按同题时长和复算频率同步每粒子的碰撞次数"))
    else:
        if not _sci_order_matches(tail, {"m": (old, exact),
                                         "s^-1": (_sci_value(answer), _sci_value(v) / exact)}):
            raise ValueError
        # 允许正文以较粗精度换单位复述长度，但新旧值都必须能舍入到该数。
        for echo in _PREFIX_LENGTH.finditer(tail):
            exp = _PREFIX_POWER[echo[2] or echo[3]]
            shown = Decimal(echo[1])
            if any(v.scaleb(-exp).quantize(shown, rounding=ROUND_HALF_UP) != shown for v in (old, exact)):
                raise ValueError
    references = Counter(_sci_value(hit) for _, hit, _, _ in group)
    if any(counts[value] != number for value, number in references.items()):
        raise ValueError
    return group


def _sci_comparison(tail, problem, gap, answer):
    """仅识别下一题对原列频率的显式比较，不改比较句，也不以它作为新的代入式。"""
    caption = re.sub(r"^\\tsmarkcopy\{[0-9:]+\}\{([^{}]+)\}$", r"\1", gap)
    quantity = caption.removeprefix("平均").rstrip("为：")
    if not re.fullmatch(r"[\u4e00-\u9fff]{2,12}", quantity):
        return False
    comparison = re.search(
        r"(?:^|[。；]|\\tsmarkcopy\{[0-9:]+\}\{)与([\u4e00-\u9fff]{2,12})下的\s*"
        r"\\\(" + re.escape(answer[0].rstrip(".。")) + r"\\\)\s*相比，(?:平均)?" + quantity
        + r"(?:增加|减少|升高|降低|上升|下降)", tail, re.M)
    if not comparison or not re.search("在" + comparison[1] + r"(?=下|（)", problem):
        return False
    prefix = tail[:comparison.start()]
    boundaries = re.findall(r"\\(?:begin\{[^{}]+\}|end\{[^{}]+\}|(?:sub)*section|paragraph|chapter)", prefix)
    return ("%" not in prefix and boundaries ==
            [r"\subsection", r"\begin{example}", r"\end{example}"])


def _sci_speed_hint(tex, block):
    """仅提示两位以上有效数字的根式估算偏差。估算的口径和后续量级不由程序改写。"""
    if _RELATION.findall(block[1]) != ["=", r"\approx", r"\approx"]:
        return ""
    before = tex[:block.start()].rstrip()
    heading = before.rsplit("\n", 1)[-1].strip()
    if not _sci_context(tex, len(before)-len(heading)):
        return ""
    heading = re.sub(r"^\\tsmarkcopy\{[0-9:]+\}\{(.+)\}$", r"\1", heading)
    if (not re.fullmatch(r"(?:[\u4e00-\u9fff]{1,8}在\s*\\\([\d.]+(?:\\[, ]|\s)*"
                         r"\\mathrm\{K\}\\\)\s*下的)?平均(?:热运动)?速率约为[：:]?", heading)
            or re.search("测|实验|课件|原文|教师|老师|例|假|误", heading)):
        return ""
    name, formula, expr, value = [s.strip() for s in _RELATION.split(block[1])]
    result = _SCIENTIFIC.match(value)
    root = re.compile(r"(" + _DECIMAL + r")\s*\\sqrt\s*\{(.+)\}", re.S)
    model, given = root.fullmatch(formula), root.fullmatch(expr)
    if (not _sci_symbol(name) or not result or "." not in result["coef"]
            or _sci_unit(value[result.end():]) != "m/s"
            or not model or not given or model[1] != given[1]
            or not _FRAC.fullmatch(model[2]) or not _FRAC.fullmatch(given[2])):
        return ""
    exact = Decimal(given[1]) * _sci_calculate(given[2]).sqrt()
    old = _sci_value(result)
    if abs(exact-old) <= Decimal(1).scaleb(old.as_tuple().exponent):
        return ""
    value = _sci_rounded(exact, result)
    line = tex.count("\n", 0, block.start(1)+block[1].rindex(expr)) + 1
    return (f"L{line} 速率根式按显示精度代入约 {value}×10^{_power10(result['power'])} m/s。"
            "若仅估量级可保留粗估，请区分复算值与估计值。")


def _sci_ratio_hints(body):
    """同一句组中明示同一单位的两个科学计数值，给出条件性数量级比较，不解释物理指代。"""
    for n, line in enumerate(body.splitlines(), 1):
        if "数量级" not in line or "相比" not in line or "%" in line or "测" in line:
            continue
        terms = list(re.finditer(r"\\\(([^()]{1,100})\\\)", line))
        if len(terms) != 2:
            continue
        digits = "零一二三四五六七八九"
        estimate = re.match(r"\s*相比，[^。；]{0,24}?约\s*(\d{1,2}|[" + digits + r"])\s*个数量级",
                            line[terms[1].end():])
        if not estimate:
            continue
        x, y = (_RESULT.fullmatch(m[1].strip()) for m in terms)
        if not x or not y or not x["unit"] or _sci_unit(x["unit"]) != _sci_unit(y["unit"] or ""):
            continue
        orders = abs((_sci_value(x)/_sci_value(y)).log10())
        stated = int(estimate[1]) if estimate[1].isdigit() else digits.index(estimate[1])
        if abs(orders-stated) <= Decimal("0.5"):
            continue
        yield f"L{n} 若比较本行两个同单位数值，较大值与较小值之比的常用对数约 {orders:.2f}，请核对数量级。"


def _sci_hint(tex, block, following):
    """近似式仅提供独立数值证据。提示不包含从原文复制的可执行命令。"""
    def line(src, part):
        return tex.count("\n", 0, src.start(1) + src[1].rindex(part)) + 1

    try:
        speed = _sci_speed_hint(tex, block)
        if speed:
            return speed
        if _sci_kinetic_candidate(tex, block, following):
            counts = Counter(_sci_value(m) for m in _SCIENTIFIC.finditer(tex))
            pair = _sci_kinetic_pair(tex, block, following, counts)
            # 同一自由程在下一式的分母会再出现一次，验算提示只列各式结果。
            pair = [item for item in pair if item[0] > following.end() or "unit" in item[1].groupdict()]
            labels = ("平均自由程", "平均碰撞频率", "题给时长内每粒子的碰撞次数")
            return "按题给长度、已列速率和数密度逐步代入，" + "，".join(
                f"L{tex.count(chr(10), 0, pos)+1} {label}约 {coef}×10^{_power10(hit['power'])}"
                for label, (pos, hit, coef, _) in zip(labels, pair)) + "。请核对与原列数值的差异。"
        name, parts, result = _sci_equation(block, hint_only=True)
        exact = _sci_calculate(parts[-2])
        coef = _sci_rounded(exact, result)
        old = _sci_value(result)
        if abs(exact - old) <= Decimal(1).scaleb(old.as_tuple().exponent):
            return ""
        if not _sci_context(tex, block.start()):
            return ""
        exponent = _power10(result["power"])
        hint = (f"L{line(block, parts[-2])} 明示代入得 {coef}×10^{exponent}，"
                f"L{line(block, parts[-1])} 写 {result['coef']}×10^{exponent}。")
        if (following is not None and _sci_uses(following, name)
                and following.start() - block.end() <= 64 and _sci_context(tex, following.start())):
            try:
                eq = _sci_equation(following, hint_only=True)
                _, quotient = _sci_quotient(eq, name, result, exact, coef)
                hint += (f"若 L{line(following, eq[1][2])} 分母同量，"
                         f"商应约 {quotient}×10^{_power10(eq[2]['power'])}。")
            except (ArithmeticError, ValueError):
                pass
        echo = _sci_echo(tex, result)
        if echo:
            number, power = echo
            unit = {-6: "μm", -9: "nm", -2: "cm", -3: "mm", 3: "km"}[power]
            converted = Decimal(coef).scaleb(exponent - power)
            hint += f"L{number} 有原值的等量换算，若同量则为 {converted:f} {unit}。"
        return hint + "请独立核对题设、近似精度及引用，保留原测量。"
    except (ArithmeticError, ValueError):
        return ""


def _sci_candidates(tex):
    blocks = list(_DISPLAY.finditer(tex))
    # 连续四式必须整体通过核验。先标出上游两式，防止通用乘除分支单独改写数密度，
    # 也避免把已核实的速率根式另报为不支持的算式。
    inputs = set()
    for i in range(2, len(blocks) - 1):
        if not _sci_kinetic_candidate(tex, blocks[i], blocks[i + 1]):
            continue
        captions = [tex[blocks[j].end():blocks[j+1].start()] for j in range(i-2, i+1)]
        if _sci_captions_match(captions) and r"\sqrt" in blocks[i-2][1]:
            inputs.update((i-2, i-1))
    for i, block in enumerate(blocks):
        if i in inputs:
            continue
        sides = _RELATION.split(block[1])
        if (len(sides) >= 2 and _SCIENTIFIC.search(sides[-1])
                and re.search(r"\\(?:d?frac|times|cdot)", sides[-2])):
            yield i, block, blocks[i + 1] if i + 1 < len(blocks) else None


# 状态方程中的数值项与符号必须一一对齐。只允许一个乘法层次，内层
# 分数限正整数比，温度可写为 (273+t)。不解析任意 TeX 或 Python 表达式。
_GAS_FRAC = re.compile(r"\\d?frac\s*\{((?:[^{}]|\{[^{}]*\})+)\}\s*\{((?:[^{}]|\{[^{}]*\})+)\}")
_GAS_SYMBOL = re.compile(r"[mMVTpRn](?:'|_(?:[0-9]|\{[0-9]\}))?")
_GAS_UNITS = {"m": "kg", "p": "Pa", "V": "m^3", "T": "K", "n": "mol", "M": "kg/mol"}
_GAS_RATIO = re.compile(r"\\d?frac\s*(?:\{([1-9]\d{0,2})\}\s*\{([1-9]\d{0,2})\}|([1-9])([1-9]))")
_GAS_SUM = re.compile(rf"\(\s*({_DECIMAL})\s*([+-])\s*({_DECIMAL})\s*\)")
_VOLUME_UNITS = {"m^3": 0, "立方米": 0, "L": -3, "升": -3, "mL": -6, "毫升": -6, "cm^3": -6, "立方厘米": -6}


def _gas_volume_echo(tex, old):
    """旧体积另有小数或换算值时，不能只改两处科学计数法。"""
    plain = re.sub(r"\\(?:mathrm|text)(?![a-zA-Z])|[{}]", "", _TEX_GAP.sub(" ", tex))
    for m in re.finditer(r"(?<![\d.])(" + _DECIMAL + r")\s*(m\^3|立方米|L|升|mL|毫升|cm\^3|立方厘米)(?![a-zA-Z0-9])", plain):
        if Decimal(m[1]).scaleb(_VOLUME_UNITS[m[2]]) == old:
            return True
    return False


def _gas_factors(symbolic, expr):
    if any(not part.strip() for part in _MULTIPLY.split(symbolic)):
        raise ValueError
    compact = re.sub(r"\s+", "", _MULTIPLY.sub("", _TEX_GAP.sub("", symbolic))).replace(r"\nu", "n")
    names = _GAS_SYMBOL.findall(compact)
    if not 1 <= len(names) <= 3 or "".join(names) != compact:
        raise ValueError
    parts = [s.strip() for s in _MULTIPLY.split(expr)]
    out = {}
    for i, name in enumerate(names):
        if not parts or name in out:
            raise ValueError
        scale = Decimal(1)
        ratio = _GAS_RATIO.fullmatch(parts[0])
        if ratio and len(parts) > len(names) - i and name.startswith("p"):
            parts.pop(0)
            scale = Decimal(ratio[1] or ratio[3]) / Decimal(ratio[2] or ratio[4])
        raw = parts.pop(0)
        temp = _GAS_SUM.fullmatch(raw)
        if temp and name.startswith("T"):
            value = Decimal(temp[1]) + Decimal(temp[2] + temp[3])
        elif re.fullmatch(_DECIMAL, raw) or re.fullmatch(_POW10, raw):
            value = _positive_product(raw)
            if (len(parts) > len(names) - i - 1 and re.fullmatch(_DECIMAL, raw)
                    and re.fullmatch(_POW10, parts[0])):
                value = value.scaleb(_power10(parts.pop(0)))
        else:
            raise ValueError
        if value <= 0:
            raise ValueError
        out[name] = scale * value
    if parts:
        raise ValueError
    return out


def _gas_equation(block):
    ops = _RELATION.findall(block[1])
    if len(ops) != 3 or ops[:2] != ["=", "="] or ops[2] not in _SCI_FINAL:
        raise ValueError
    name, model, expr, answer = (p.strip() for p in _RELATION.split(block[1]))
    model, expr = _GAS_FRAC.fullmatch(model), _GAS_FRAC.fullmatch(expr)
    result = _SCIENTIFIC.match(answer)
    if (not model or not expr or not result or not _GAS_SYMBOL.fullmatch(name)
            or name[0] not in _GAS_UNITS or _sci_unit(answer[result.end():]) != _GAS_UNITS[name[0]]):
        raise ValueError
    top, bottom = (_gas_factors(model[i], expr[i]) for i in (1, 2))
    # 移项后须严格等价于 pVM=mRT 或 pV=nRT，且用 SI 制气体常量。
    sides = {tuple(sorted(k[0] for k in keys)) for keys in ((name, *bottom), top)}
    factors = {**top, **bottom}
    if (sides not in ({("M", "V", "p"), ("R", "T", "m")}, {("V", "p"), ("R", "T", "n")})
            or not Decimal("8.30") <= factors.get("R", 0) <= Decimal("8.32")):
        raise ValueError
    value = Decimal(1)
    for x in top.values():
        value *= x
    for x in bottom.values():
        value /= x
    return name, factors, expr, result, value


def _gas_context(tex, b, following, inputs, factors):
    if not _sci_environment(tex, b.start()):
        return False
    preceding = tex[:b.start()]
    title = list(_SCOPE_HEADING.finditer(preceding))
    local = preceding[title[-1].start() if title else max(0, len(preceding)-1600):]
    gap = tex[b.end():following.start()]
    if (len(local) > 2500 or len(gap) > 750 or not re.search("理想气体|状态方程|物态方程", local + gap)
            or re.search(r"\\(?:begin|end|(?:sub)*section|paragraph|chapter)\b", gap)
            or re.search(r"实测|实验|测得|错误|错解|反例|判断|辨析|误差|估算|引用|板书|教师|老师|原文|课件|录入|[％%]",
                         local + gap)):
        return False
    # 明示的状态条件优先。数值代入和题干或解答说明有冲突时，不动任何一处。
    known = {**inputs, **factors}
    for item in re.findall(r"\\\((.*?)\\\)", local + gap):
        parts = [s.strip() for s in item.split("=")]
        key = parts[0] if len(parts) > 1 else None
        if key and key not in known:
            continue
        if key and key.startswith("p") and parts[-1].endswith("p"):
            ratio = _GAS_RATIO.fullmatch(parts[-1][:-1].strip())
            if (not ratio or "p" not in inputs
                    or known[key]*Decimal(ratio[2] or ratio[4]) != inputs["p"]*Decimal(ratio[1] or ratio[3])):
                return False
            continue
        m = re.fullmatch(rf"((?:{_DECIMAL}\s*{_MUL}\s*)?{_POW10}|{_DECIMAL})(.*)", parts[-1])
        if not m:
            if key:
                return False
            continue
        unit = _sci_unit(m[2])
        if not key:
            key = next((k for k in inputs if _GAS_UNITS.get(k) == unit), None)
            if not key:
                continue
        if (unit and unit != _GAS_UNITS.get(key[0])) or _positive_product(m[1]) != known[key]:
            return False
    return True


def _gas_checks(tex):
    """只改经下一状态的独立结果反证的指数笔误。其他量级冲突只提示。"""
    if "V" not in tex or "R" not in tex:
        return {}
    blocks = list(_DISPLAY.finditer(tex))
    checks = {}
    for i, b in enumerate(blocks):
        if b.start() in checks or "R" not in b[1]:
            continue
        try:
            name, inputs, _, result, exact = _gas_equation(b)
            old = _sci_value(result)
            if old / 2 < exact < old * 2:
                continue
            pos = b.start(1) + b[1].rindex(result[0])
            line = tex.count("\n", 0, pos) + 1
            hint = f"L{line} 若按本式所列 SI 数值代入，{name} 约为 {exact:.4E} {_GAS_UNITS[name[0]]}，请核对数量级及后续引用。"
            checks[b.start()] = (hint, ())
            if not name.startswith("V") or i + 1 >= len(blocks) or "." not in result["coef"]:
                continue
            following = blocks[i + 1]
            other, factors, expr, answer, downstream = _gas_equation(following)
            if (factors.get(name) != old or list(factors.values()).count(old) != 1 or other[0] not in "mn"
                    or (other in inputs and _sci_rounded(inputs[other], answer) != answer["coef"])
                    or any(inputs[k] != factors[k] for k in inputs.keys() & factors.keys())):
                continue
            # 后式的质量（或物质的量）必须在原精度下同时支持精确值和显示值。
            new = Decimal(result["coef"]).scaleb(exact.adjusted())
            if (abs(exact.adjusted() - old.adjusted()) != 1
                    or abs(exact-new) == Decimal(5).scaleb(new.as_tuple().exponent - 1)
                    or exact.quantize(new, rounding=ROUND_HALF_UP) != new
                    or any(_sci_rounded(downstream * v / old, answer) != answer["coef"] for v in (new, exact))):
                continue
            if not _gas_context(tex, b, following, inputs, factors) or _gas_volume_echo(tex, old):
                continue
            refs = [m for m in _SCIENTIFIC.finditer(tex) if _sci_value(m) == old]
            if (len(refs) != 2 or refs[0].start() != pos
                    or not following.start() < refs[1].start() < following.end()
                    or _sci_value(refs[1]).as_tuple() != old.as_tuple()
                    or sum(_sci_value(m) == old for m in _SCIENTIFIC.finditer(expr[1])) != 1):
                continue
            changes = tuple((m.start("power"), m.end("power"), "10^{" + str(exact.adjusted()) + "}") for m in refs)
            checks[b.start()] = (hint + "下一式的代入体积应同步更新，其最终结果与复算相符。", changes)
            checks[following.start()] = ("", ())
        except (ValueError, ArithmeticError):
            continue
    return checks


def _particle_count_hints(body):
    """Check explicit duration × counting rate examples, without inferring a rate from flux."""
    digits = "一二三四五六七八九"
    def value(token):
        if token.isascii():
            return float(token)
        m = re.fullmatch(r"([一二三四五六七八九]百)?([一二三四五六七八九]?十)?([一二三四五六七八九])?", token)
        if not m or (m[1] and m[3] and not m[2]):
            return None
        return sum((1 if part == "十" else digits.index(part[0])+1) * scale
                   for part, scale in zip(m.groups(), (100, 10, 1)) if part)

    number = r"([0-9]{1,9}(?:\.[0-9]{1,6})?|[一二三四五六七八九十百]{1,5})"
    pattern = re.compile(r"(?:约|经过|持续|历时|累积|从)" + number +
                         r"(亿|万)?(年|天|小时|分钟)(?:前)?[）)]?[起，, ]{0,3}每秒(?:钟)?数(?:出)?" +
                         number + r"个(?:分子|粒子|原子)")
    for i, line in enumerate(body.splitlines(), 1):
        if "每秒" not in line:
            continue
        for match in pattern.finditer(line):
            duration, magnitude, unit, rate = match.groups()
            duration, rate = value(duration), value(rate)
            if not duration or not rate:
                continue
            seconds = duration * {None:1, "亿":1e8, "万":1e4}[magnitude] * {
                "年":365.25*86400, "天":86400, "小时":3600, "分钟":60}[unit]
            yield (f"L{i} 按恒定计数率，{seconds:.5g} 秒 × {rate:g} 个/秒，"
                   f"除以阿伏伽德罗常数约为 {seconds*rate/6.02214076e23:.3g} mol。")


def arithmetic_cues(body: str) -> str:
    """按原始章稿行号提供短验算提示，严格等式与近似式均不改稿。"""
    with localcontext(Context(prec=42)):
        gas = _gas_checks(body)
        checks = {**gas, **_sum_checks(body)}
        hints = [checks[block.start()][0] if block.start() in checks else _sci_hint(body, block, following)
                 for _, block, following in _sci_candidates(body)]
        hints.extend(_sci_ratio_hints(body))
        hints.extend(_particle_count_hints(body))
    if not any(hints):
        return ""
    return ("本章数值验算线索（行号仅供定位）。先核对原材料，保留题设和测量；"
            "若教师或课件确实给出不同取值，请注明其来源，并列出按题设代入的计算结果，"
            "解释能核实的差异，勿悄悄替换原值或臆测原因。\n"
            + "\n".join(h for h in hints if h) + "\n")


def _check_wall_speed(tex, events, insertions):
    """若壁碰撞频率与长度已独立确定平均速率，只调整与两者不一致的显示精度。

    不推断气体种类或摩尔质量。仅当粗估在一位有效数字下成立，且下式
    显式写成同一速率除以该长度时，给出与下式对应的值并注明推回来源。
    """
    rows = tex.splitlines(keepends=True)
    for i, row in enumerate(rows):
        if i < 5 or i+5 >= len(rows) or "sqrt" not in row or "approx" not in row:
            continue
        match = re.fullmatch(
            r"\\overline\{v\}=1\.60\\sqrt\{\\frac\{RT\}\{\\mu\}\}\\approx"
            r"([1-9]\.0)\\times10\^\{([123])\}\\,\\mathrm\{m\\,s\^\{-1\}\}[.,]?", row.strip())
        if not match or [rows[i+j].strip() for j in (-1,1,3,5)] != [r"\[",r"\]",r"\[",r"\]"]:
            continue
        tail = re.fullmatch(r"\\overline\{Z\}=\\frac\{\\overline\{v\}\}\{l\}\\approx"
                            r"([1-9]\.\d)\\times10\^\{([1-9])\}\\,\\mathrm\{s\^\{-1\}\}[.,]?",
                            rows[i+4].strip())
        if not tail or "平均速率约为" not in rows[i-2] or "碰撞频率" not in rows[i+2]:
            continue
        context = "".join(rows[max(0,i-14):i+5])
        if ("器壁" not in context or "容器" not in context
                or re.search(r"测得|课件|原文|错误|实测|实验|引述|例题|判断|反例|[?？%]|\\(?:begin|end|section)", context)):
            continue
        lengths = re.findall(r"\\\(l=([1-9]\d?)\\,\\mathrm\{cm\}=(0\.\d{1,2})\\,\\mathrm\{m\}\\\)", context)
        if len(lengths) != 1 or len(re.findall(r"\bl\s*=",context)) != 2:
            continue
        cm, m = lengths[0]
        if Decimal(cm) != Decimal(m)*100 or (r"\sim l="+cm+r"\,\mathrm{cm}") not in context:
            continue
        speed = Decimal(tail[1]).scaleb(int(tail[2]))*Decimal(m)
        coef = speed.scaleb(-int(match[2]))
        if (coef == Decimal(match[1]) or coef != coef.quantize(Decimal("0.1"))
                or abs(coef - Decimal(match[1])) >= Decimal(".5") or coef < 1 or coef >= 10):
            continue
        # 不把反推量当作独立验算，保留粗估，明确后式采用何值。
        rows[i] = row.replace(match[1]+r"\times", match[1][0]+r"\times", 1)
        ending = rows[i+5][len(rows[i+5].rstrip("\r\n")):]
        rows[i+5] = rows[i+5].rstrip("\r\n") + (ending or "\n") + (
            r"\noindent 上式频率对应的速率为 \(l\,\overline{Z}\approx "
            + str(coef.quantize(Decimal("0.1"))) + r"\times10^{" + match[2]
            + r"}\,\mathrm{m\,s^{-1}}\)，前面的速率仅取一位有效数字。" + ending)
        original_line = i+1-sum(line <= i+1 for line in insertions)
        events.append(dict(line=original_line, status="fixed", before=match[1], after=match[1][0],
                           reason="按已列容器长度与碰撞频率标明反推速率，保留一位粗估"))
    return "".join(rows)


_COUNT_EXPR = re.compile(
        r"(?m)^[ \t]*(?:N_\d+=\d+:[ \t]*\\quad[ \t]*&[ \t]*)?"
        r"W(?:_(?:\{\d{1,4}\}|\d))?[ \t]*=[ \t]*"
        r"\\[dt]?frac\{(\d{1,4})!\}\{(\d{1,4})!(?:\\,|[ \t])*(\d{1,4})!\}"
        r"[ \t]*\\approx[ \t]*(?P<num>[1-9](?:\.\d{1,5})?[ \t]*\\times[ \t]*10\^\{(\d{1,3})\})"
        r"(?=(?:[.,，。]?[ \t]*(?:\\\\)?|[,，][ \t]*\\q{1,2}uad)[ \t]*\r?$)")


def _valid_count(m):
    n, k, j = map(int, m.groups()[:3])
    return n == k+j and n <= 1000


def _counts_only(body):
    # The generic unit parser cannot evaluate factorials. Defer to the
    # exact checker only when every nonblank line is a supported count.
    if "\n" not in body or body.partition("\n")[0].strip() or body.rpartition("\n")[2].strip():
        return False
    rows = [row for row in body.splitlines() if row.strip()]
    return bool(rows) and all((m := _COUNT_EXPR.match(row)) and _valid_count(m) for row in rows)


def _repair_counts(tex, events):
    """Only standalone numerical binomial evaluations, with no trailing factors."""
    from math import comb
    def check(m):
        if not _valid_count(m):
            return m[0]
        n,k = map(int,m.groups()[:2])
        exact = comb(n,k)
        old = m['num']
        coef = Decimal(old.split('\\')[0].strip())
        exponent = int(m[5])
        if abs(coef.scaleb(exponent)-exact) <= Decimal(exact)*Decimal('0.15'):
            return m[0]
        mantissa,power = format(Decimal(exact),'.3E').split('E')
        new = mantissa.rstrip('0').rstrip('.') + r'\times 10^{' + str(int(power)) + '}'
        events.append(dict(line=tex.count('\n',0,m.start())+1,status='fixed',
                           before=old,after=new,reason=f'C({n},{k})={exact}'))
        return m[0][:-len(old)] + new
    return _COUNT_EXPR.sub(check,tex)


# 仅检查紧邻独立公式的正文结论，不改公式、题干、教师引语或练习。
_Q_NAME = (r"(?:[a-zA-Z]|\\(?:alpha|beta|gamma|delta|theta|lambda|mu|rho|sigma|omega|tau|nu|eta|pi)"
           r"(?![a-zA-Z]))(?:_(?:[a-zA-Z0-9]|\{[a-zA-Z0-9]\}))?")
_Q_INLINE = r"\\\(\s*(" + _Q_NAME + r")\s*\\\)"
_Q_TOKEN = re.compile(_Q_NAME + r"|\\(?:[dt]?frac|cdot|times)(?![a-zA-Z])|[1-9]\d{0,3}|[{}()+\-^/]")
_Q_CLAIM = re.compile(
    r"(?:由(?:此|上式|结果|上式结果)可(?:见|知)[，,])?"
    r"(?:在给定[\u4e00-\u9fff、]{1,26}的条件下|(?:在)?(?:其他|其余)(?:量|参数|条件)(?:保持)?(?:不变|固定)时)"
    r"[，,]\s*[\u4e00-\u9fff]{0,8}\s*" + _Q_INLINE
    + r"\s*[与和]\s*[\u4e00-\u9fff]{0,8}\s*" + _Q_INLINE + r"\s*成正比。")
_Q_DENSITY = re.compile(
    r"(?:设|取)[\u4e00-\u9fff]{0,12}(?<!表)面密度为\s*" + _Q_INLINE
    + r"\s*[，,、]\s*厚度为\s*" + _Q_INLINE + r"\s*(?:[，,](?:则|故|其质量为|则其质量为))?[：:]?")
_Q_SKIP = re.compile(r"反例|错解|错误|误区|辨析|判断|练习|思考|教师|老师|板书|课件|原文|引用|"
                     r"近似|估算|假设|不计|忽略|仅当|是否|不妨|[？?%“”]")


def _quantity_tokens(expr):
    """保留 TeX 词界，未知命令、零系数和不完整表达式一律放弃。"""
    expr = re.sub(r"\\(?:left|right)(?![a-zA-Z])", "", expr)
    expr = re.sub(r"\\[dt]?frac\s*([1-9])([1-9])(?!\d)", r"\\frac{\1}{\2}", expr)
    expr = _TEX_GAP.sub(" ", expr)
    tokens = []
    pos = 0
    for hit in _Q_TOKEN.finditer(expr):
        if expr[pos:hit.start()].strip() or len(tokens) >= 80:
            raise ValueError
        tokens.append(_quantity_name(hit[0]))
        pos = hit.end()
    if expr[pos:].strip() or not tokens:
        raise ValueError
    return tokens


def _quantity_name(symbol):
    return re.sub(r"_\{(.)\}$", r"_\1", symbol.strip())


def _previous_quantity_line(tex, pos):
    end = len(tex[:pos].rstrip())
    return _sci_unmark(tex[tex.rfind("\n", 0, end)+1:end])


def _has_intercept(rhs, x, y):
    """只判断关于 x 的次数。跟踪展开后的常数项和一次项个数，不代入猜测的系数值。"""
    tokens = _quantity_tokens(rhs)
    if (tokens.count(x) != 1 or y in tokens or r"\pi" in (x, y)
            or re.search(r"[a-zA-Z]{3,}", re.sub(r"\\[a-zA-Z]+", " ", rhs))):
        return False
    tokens.append("")
    i = 0

    def take(expected=None):
        nonlocal i
        t = tokens[i]
        if not t or (expected and t != expected):
            raise ValueError
        i += 1
        return t

    def atom():
        t = take()
        if t in {"(", "{"}:
            pair = add()
            take(")" if t == "(" else "}")
            return pair
        if t in {r"\frac", r"\dfrac", r"\tfrac"} and tokens[i] == "{":
            numerator = atom()
            if tokens[i] != "{" or atom()[1]:
                raise ValueError
            return numerator
        if t.isdigit() or re.fullmatch(_Q_NAME, t):
            return (0, 1) if t == x else (1, 0)
        raise ValueError

    def product():
        a, b = atom()
        while tokens[i] not in {"", "}", ")", "+", "-"}:
            op = tokens[i]
            if op in {r"\cdot", r"\times", "/"}:
                take()
            elif op in {"(", "{"} and not tokens[i-1].isdigit():
                raise ValueError  # f(x) 等函数记号与隐式乘积无法区分
            c, d = atom()
            if op == "/":
                if d:
                    raise ValueError
            else:
                a, b = a*c, a*d + b*c
        return a, b

    def add():
        if tokens[i] == "-":
            take()
        a, b = product()
        while tokens[i] in {"+", "-"}:
            take()
            c, d = product()
            a, b = a+c, b+d
        return a, b

    constants, linear = add()
    return not tokens[i] and constants == 1 and linear > 0


def _affine_evidence(tex, pos, claim):
    # 允许解出多个未知数后再讨论一般关系。若中间另立假设或改换变量则放弃。
    y, x = map(_quantity_name, claim.groups())
    if re.search("随|取零|为零|依赖|函数|变化|比例|有关|不为", claim[0]):
        return False
    stop, assigned = pos, set()
    for eq in reversed(list(_DISPLAY.finditer(tex, max(0, pos - 850), pos))[-2:]):
        gap = [_sci_unmark(row) for row in tex[eq.end():stop].splitlines() if row.strip()]
        for row in gap:
            if re.fullmatch(r"相应的[\u4e00-\u9fff]{1,8}为[：:]?", row):
                continue
            # 特例后只认重新明确了参数的一般结论，避免改掉确实将截距置零的讨论。
            if "在给定" not in claim[0] or not re.fullmatch(r"当 .{1,80} 时，上式退化为[^。]{1,130}。", row):
                return False
        candidate = None
        for part in re.split(r"[,，;；]\s*(?:\\q?quad\s*)?", eq[1].strip().rstrip(".。")):
            lhs, sep, rhs = part.strip().partition("=")
            lhs = _quantity_name(lhs)
            if not sep or "=" in rhs or not rhs.strip() or lhs == x or lhs in assigned:
                return False
            if lhs == y:
                candidate = rhs
            elif not re.fullmatch(_Q_NAME + r"|[A-Za-z]_\{\\(?:mathrm|text)\s*(?:\{[A-Za-z]\}|[A-Za-z])\d\}", lhs):
                return False
            assigned.add(lhs)
        if candidate is not None:
            lead = _previous_quantity_line(tex, eq.start())
            if (_Q_SKIP.search(lead) or re.search(r"=\s*0|为零|取零|令|若|当|随|函数|依赖|有关|成立吗", lead)
                    or assigned.intersection(_quantity_tokens(candidate))):
                return False
            return _has_intercept(candidate, x, y)
        stop = eq.start()
    return False


def _mass_dimensions(total, element, density, thickness):
    """对照总质量与质元的两个乘积。剥去密度与厚度后须恰为面积和对应面积元。"""
    def factors(formula, differential):
        raw = re.sub(r"\\mathrm\s*(?:\{d\}|d)", "d", formula.strip().rstrip(".,，。"))
        left, _, right = raw.partition("=")
        if re.sub(r"\s+", "", left) != ("dm" if differential else "m"):
            raise ValueError
        terms = _quantity_tokens(right)
        if differential:
            if len(terms) < 2 or terms[-2] != "d" or not re.fullmatch(_Q_NAME, terms[-1]):
                raise ValueError
            terms.pop(-2)
        nums = Counter()
        for i, term in enumerate(terms):
            if (term in {r"\times", r"\cdot"} and 0 < i < len(terms)-1
                    and terms[i-1] not in {r"\times", r"\cdot"}):
                continue
            if (term == "^" and terms[i:] in (["^", "2"], ["^", "{", "2", "}"])
                    and i and re.fullmatch(_Q_NAME, terms[i-1])):
                nums[terms[i-1]] += 1
                break
            if term != "2" and not re.fullmatch(_Q_NAME, term):
                raise ValueError
            nums[term] += 1
        for k in map(_quantity_name, (density, thickness)):
            if nums.pop(k, 0) != 1:
                raise ValueError
        return nums
    area = factors(total, False)
    strip = factors(element, True)
    if "m" in area or "m" in strip or "m" in (density, thickness) or r"\pi" in (density, thickness):
        return False
    if r"\pi" in area:
        return (area.pop(r"\pi") == strip.pop(r"\pi", 0) == strip.pop("2", 0) == 1
                and "2" not in area and list(area.values()) == list(strip.values()) == [2])
    return area == strip and area in (Counter({"A": 1}), Counter({"S": 1}))


def _repair_quantity_prose(tex, events):
    if "面密度" not in tex and "成正比" not in tex:
        return tex
    edits = []
    for row in re.finditer(r"(?m)^[^\r\n]{1,1200}(?=\r?$)", tex):
        line = _sci_unmark(row[0])
        if "面密度" not in line and "成正比" not in line:
            continue
        claim = _Q_CLAIM.match(line)
        density = _Q_DENSITY.fullmatch(line)
        if not (claim or density) or _Q_SKIP.search(line.split("。", 1)[0]):
            continue
        pos = row.start()
        headings = list(_SCOPE_HEADING.finditer(tex, max(0, pos-2200), pos))
        if ((headings and _Q_SKIP.search(headings[-1][1])) or not _sci_environment(tex, pos)
                or (density and _Q_SKIP.search(_previous_quantity_line(tex, pos)))):
            continue
        try:
            if claim:
                if (re.search(r"=\s*0|为零|取零|误|近似|忽略|仅限", line[claim.end():].split("。", 1)[0])
                        or not _affine_evidence(tex, pos, claim)):
                    continue
                old, new = "成正比", "呈仿射关系，只有截距为零时才成正比"
                why = "独立变量只出现在一次项中，另有与之无关的常数项"
            else:
                pair = list(_DISPLAY.finditer(tex, row.end(), row.end()+550))[:2]
                if len(pair) < 2 or tex[row.end():pair[0].start()].strip():
                    continue
                gap = _sci_unmark(tex[pair[0].end():pair[1].start()])
                if (not re.fullmatch(r"取[^。\n]{1,120}质量为[：:]?", gap) or _Q_SKIP.search(gap)
                        or not re.search("半径|面积", gap)
                        or not _mass_dimensions(pair[0][1], pair[1][1], *density.groups())):
                    continue
                old, new = "面密度", "体密度"
                why = "总质量和质元均为密度乘厚度再乘面积或面积元"
        except ValueError:
            continue
        if line.count(old) != row[0].count(old):
            continue
        pos += row[0].index(old)
        edits.append((pos, old, new))
        events.append(dict(line=tex.count("\n", 0, pos)+1, status="fixed",
                           before=old, after=new, reason=why))
    for pos, old, new in reversed(edits):
        tex = tex[:pos] + new + tex[pos+len(old):]
    return tex


# 两次独立代入同一条“常数项 + 分式”，中间乘积可以按显示精度舍入。
# 只有两组参数都经复算印证时，才采用先前已列出的结果并保留原列数值。
_SUM_CASE = re.compile(r"当\s*\\\(\s*(" + _Q_NAME + r")\s*=\s*(" + _DECIMAL + r")(.{1,40})\\\)\s*时[，,：:]?")
_SUM_GUARD = re.compile(
    r"反例|错误|错解|有误|判断|练习|思考|上界|下界|估算|不确定|课件|板书|老师|教师|原文|原列|实测|测得|"
    r"实验值|有效数字|单位换算|引述|[？?%]|\\(?:begin|end)\{|\\(?:chapter|(?:sub)*section|paragraph)\b")


def _sum_row(tex, block):
    ops = _RELATION.findall(block[1])
    if ops not in (["=", r"\approx"], [r"\approx"]*2, ["=", r"\approx", r"\approx"]):
        raise ValueError
    lhs, *symbolic, expression, final = (part.strip() for part in _RELATION.split(block[1]))
    name = re.sub(r"\s+|\\(?:mathrm|text)\b|[{}]", "", lhs)
    if not re.fullmatch(r"(?:\\(?:bar|overline))?[a-zA-Z](?:_[a-zA-Z0-9])?", name):
        raise ValueError
    num = _SCIENTIFIC.match(final)
    if not num:
        raise ValueError
    unit = _sci_unit(final[num.end():])
    if not re.fullmatch(r"[a-zA-Z]{1,4}", unit):
        raise ValueError
    base, quotient = re.split(r"\+\s*(?=\\d?frac)", expression)
    fraction = _FRAC.fullmatch(quotient)
    if not fraction or not re.fullmatch(_DECIMAL, fraction[2].strip()):
        raise ValueError
    constant = _positive_product(base)
    top, bottom = _positive_product(fraction[1]), _positive_product(fraction[2])
    value = constant + top / bottom
    end = len(tex[:block.start()].rstrip())
    start = tex.rfind("\n", 0, end) + 1
    case = _SUM_CASE.fullmatch(_sci_unmark(tex[start:end]))
    if not case or Decimal(case[2]) != bottom or not re.fullmatch(r"[a-zA-Z]{1,4}", _sci_unit(case[3])):
        raise ValueError
    result = _sci_value(num)
    pos = block.start(1) + block[1].rindex(final)
    return dict(block=block, case=start, key=(name, unit, case[1], _sci_unit(case[3]), constant),
                bottom=bottom, top=top, explicit=_SCIENTIFIC.fullmatch(fraction[1].strip()),
                value=value, result=result, hit=num, pos=pos, final=final.rstrip(".,，。"),
                formula=symbolic[0] if symbolic else "")


def _sum_context(tex, first, second):
    """核对同一参数表、符号公式和两个取值，不跨题引用相似数字。"""
    left, right = first["block"], second["block"]
    if (first["key"] != second["key"] or first["top"] != second["top"]
            or first["bottom"] == second["bottom"] or tex[left.end():second["case"]].strip()
            or not _sci_environment(tex, left.start())):
        raise ValueError
    prefix = tex[max(0, first["case"]-1350):first["case"]]
    headings = list(_SCOPE_HEADING.finditer(prefix))
    if headings:
        if _SUM_GUARD.search(headings[-1][1]):
            raise ValueError
        prefix = prefix[headings[-1].end():]
    rows = [_sci_unmark(row) for row in prefix.splitlines() if row.strip()]
    givens = next((row for row in reversed(rows) if row.startswith("代入") and row.count("=") >= 2), "")
    if not givens or not givens.endswith(("得", "得：", "得:")):
        raise ValueError
    inputs = []
    for raw in re.findall(r"\\\(([^()]{1,110})\\\)", givens):
        key, *parts = raw.split("=")
        if not re.fullmatch(_Q_NAME, key.strip()) or not parts:
            raise ValueError
        for part in parts:
            val = re.fullmatch(r"(" + _DECIMAL + r")\s*([a-zA-Z]{1,4}(?:/[a-zA-Z](?:\^[23])?)?)",
                               _sci_unit(part))
            if not val or not Decimal(val[1]):
                raise ValueError
            inputs.append((key.strip(), Decimal(val[1]), val[2]))
    if len({k for k, _, _ in inputs}) < 2:
        raise ValueError
    formula = ""
    for eq in reversed(list(_DISPLAY.finditer(prefix))):
        extra, _, tail = eq[1].rpartition(",")
        tail = re.sub(r"^\\q?quad\s*", "", tail.strip())
        lhs, _, rhs = tail.partition("=")
        if re.sub(r"\s+|\\(?:mathrm|text)\b|[{}]", "", lhs) != first["key"][0]:
            continue
        formula = re.sub(r"\s+", "", rhs.rstrip(".。"))
        area = prefix[eq.start():] + tex[first["case"]:right.end()]
        lead = _previous_quantity_line(prefix, eq.start())
        if (_SUM_GUARD.search(lead + area) or "代入" not in area or not formula.endswith("{" + first["key"][2] + "}")
                or re.search(r"\\(?!d?frac\b|sqrt\b|" + re.escape(first["key"][2].lstrip("\\")) + r"\b)", formula)
                or not re.fullmatch(r"[a-zA-Z0-9_{}]+\+\\d?frac\{[a-zA-Z0-9_{}\\]{1,90}\}\{[^{}]+\}", formula)):
            raise ValueError
        if extra:
            base, frac = formula.split("+")
            product = _FRAC.fullmatch(frac)
            if not product:
                raise ValueError
            expected = "(" + lhs.strip() + "-" + base + ")" + product[2] + "=" + product[1]
            if re.sub(r"\s+", "", extra) != re.sub(r"\s+", "", expected):
                raise ValueError
        break
    if not formula or any(row["formula"] and re.sub(r"\s+", "", row["formula"]) != formula
                          for row in (first, second)):
        raise ValueError
    return tuple(sorted(inputs)), formula, first["key"], first["bottom"], second["bottom"]


def _same_precision(value, displayed):
    step = Decimal(1).scaleb(displayed.as_tuple().exponent)
    return (abs(value - displayed) < step/2
            and value.quantize(displayed, rounding=ROUND_HALF_UP) == displayed)


def _sum_checks(tex):
    if r"\approx" not in tex or not _SUM_CASE.search(tex):
        return {}
    rows, groups, checks = {}, {}, {}
    for i, block, _ in _sci_candidates(tex):
        if "+" not in block[1] or "frac" not in block[1]:
            continue
        try:
            row = _sum_row(tex, block)
            rows[i] = row
            if _same_precision(row["value"], row["result"]):
                checks[block.start()] = ("", None)
            elif not row["value"]/2 < row["result"] < row["value"]*2:
                line = tex.count("\n", 0, row["pos"]) + 1
                checks[block.start()] = (f"L{line} 本式按所列加数、分子和分母复算约为 "
                                         f"{row['value']:.4E} {row['key'][1]}，请核对数量级。", None)
            if i-1 in rows:
                key = _sum_context(tex, rows[i-1], row)
                groups.setdefault(key, []).append((rows[i-1], row))
        except (ValueError, ArithmeticError):
            continue
    counts = Counter(_sci_value(m) for m in _SCIENTIFIC.finditer(tex)) if groups else {}
    for group in groups.values():
        if len(group) != 2:
            continue
        refs, wrong = group
        if wrong[0]["case"] - refs[1]["block"].end() > 2600:
            continue
        try:
            if (any(r["explicit"] or "." not in r["hit"]["coef"] for r in refs)
                    or not all(r["explicit"] and counts[r["result"]] == 1 for r in wrong)
                    or not _same_precision(refs[0]["top"], wrong[0]["top"])):
                continue
            for ref, row in zip(refs, wrong):
                if (not _same_precision(ref["value"], ref["result"])
                        or not _same_precision(row["value"], ref["result"])
                        or abs(ref["result"].adjusted()-row["result"].adjusted()) != 1
                        or not 5 <= max(row["result"]/ref["result"], ref["result"]/row["result"]) <= 20):
                    break
            else:
                for ref, row in zip(refs, wrong):
                    row["replacement"] = ref["hit"][0]
                    checks[row["block"].start()] = (checks[row["block"].start()][0], row)
                wrong[1]["note"] = "、".join(r"\(" + row["final"] + r"\)" for row in wrong)
        except (ValueError, ArithmeticError):
            continue
    return checks


# 只认完整、独立的显示式。方括号可出现在式内，不能跨越另一对 \[...\]。
_PHYS_DISPLAY = re.compile(r"(?ms)^[ \t]*\\\[((?:(?!\\\[|\\\]).){1,1500})\\\][ \t]*\r?$")
_PHYS_SKIP = re.compile(r"反例|错误|错解|误区|纠错|思考|练习|辨析|判断|有误|存疑|待核|量纲不|原样|照录|\\verb|%")


def _phys_expr(expr):
    """统一简单的书写差异，保留向量和标量的区别及未知命令。"""
    expr = re.sub(r"\\(?:left|right)(?![a-zA-Z])", "", expr)
    expr = re.sub(r"\\(?:mathbf|boldsymbol|vec)\s*(?:\{([a-zA-Z])\}|([a-zA-Z]))", r"@\1\2", expr)
    expr = re.sub(r"\\[dt]frac(?![a-zA-Z])", r"\\frac", expr)
    expr = re.sub(r"\s+", "", _TEX_GAP.sub("", expr))
    return re.sub(r"([_^])\{([0-9])\}", r"\1\2", expr).rstrip(".,，。")


def _repeated_factor(prev, expr):
    """已给收缩前后长度关系。往返时间等式中，分子若再次乘同一个因子，须用原长。"""
    def compact(s):
        return re.sub(r"\\frac\{([a-zA-Z])\^2\}\{c\^2\}", r"\1^2/c^2", _phys_expr(s))
    definition = re.fullmatch(r"([a-zA-Z]|\\ell)=\1_0(\\sqrt\{(1-[uvV]\^2/c\^2)\})", compact(prev))
    if not definition:
        return
    length, factor, square = definition.groups()
    if length in "cuvVt" or length in square:
        return
    first = r"\frac{2" + length + factor + "}{c(" + square + ")}"
    second = r"\frac{2" + length + "}{c" + factor + "}"
    sides = compact(expr).split("=")
    if (len(sides) not in (3, 4) or sides[1:3] != [first, second]
            or not re.fullmatch(r"t_\d\+t_\d|\\Delta[tT]|[tT]", sides[0])
            or len(sides) == 4 and not re.fullmatch(r"2t_\d", sides[3])):
        return
    hits = list(re.finditer(r"(?<![a-zA-Z\\])" + re.escape(length) + r"(?![a-zA-Z_])", expr))
    if len(hits) == 2:
        return hits


def _dot_product_note(expr):
    """检查无量纲展开中 (速度·位矢/速度²)² 的单位，不猜原式漏掉的因子。"""
    formula = _phys_expr(expr)
    if not formula.startswith(("@F=", "F=")) or "@" not in formula:
        return
    # 同式须出现单位方向向量及速度比。只认纯数字系数或整数与无量纲参数的组合。
    coeff = r"(?:[1-9]\d*|\\frac\{(?:\d+|\d+[+-][a-z]|\d*\(\d+[+-][a-z]\))\}\{[1-9]\d*\})?"
    hit = re.search(r"[\[(]1[+-]" + coeff + r"\(\\frac\{([uv])\}\{c\}\)\^2[+-]" + coeff
                    + r"\(\\frac\{@\1\\cdot@([rRx])\}\{c\^2\}\)\^2(?=[+\-)\]])", formula)
    if not hit:
        return
    speed, radius = hit.groups()
    if r"\frac{@" + radius + "}{" + radius + "}" not in formula:
        return
    dot = r"\mathbf{" + speed + r"}\cdot\mathbf{" + radius + "}"
    return (r"\noindent 量纲核对：若 \(\mathbf{" + radius + r"}\) 表示位矢，\(\mathbf{" + speed
            + r"}\) 和 \(c\) 表示速度与光速，则 \(((" + dot + r")/c^2)^2\) 具有时间平方的量纲。"
            "若系数无量纲，该项不能与常数 1 相加。上式保留原写法，待核实后再用于计算。")


def _mass_axis_edits(tex):
    """曲线的自变量和质量函数均有独立定义时，消除函数值与乘积的混淆。"""
    if "纵轴" not in tex or "质量" not in tex:
        return
    axis = re.compile(r"横轴(?:为|是|表示)\s*(?:\$|\\\()\s*([uv])\s*/\s*c\s*(?:\$|\\\))"
                      r"[，,、]\s*纵轴(?:为|是|表示)\s*(?:\$|\\\()\s*([mM])(\1)(?=\s*/\s*\2_(?:0|\{0\})\s*(?:\$|\\\)))")
    for match in axis.finditer(tex):
        start, end = match.span(3)
        stop = tex.find("\n", end)
        row = tex[tex.rfind("\n", 0, start)+1:stop if stop >= 0 else None]
        if ("质量随速度" not in row or "动量" in row or _PHYS_SKIP.search(row)
                or re.search("单位|改用|实际标|误写|原图|标成|标作", row)
                or not _sci_environment(tex, start, allow_center=True)):
            continue
        v, m = match[1], match[2]
        before = tex[max(0,start-3500):start]
        headings = list(_SCOPE_HEADING.finditer(before))
        if headings and _PHYS_SKIP.search(headings[-1][1]):
            continue
        boundary = r"(?m)^[ \t]*\\(?:chapter|section)\*?\{"
        scope = _phys_expr(re.split(boundary, before)[-1] + re.split(boundary, tex[start:end+3500])[0])
        if (not re.search(m+r"\("+v+r"\)="+m+r"_0\\gamma(?==|[,，.。]|\\[\]\)])", scope)
                or not re.search(v+r"=0.{0,30}?"+m+"="+m+r"_0(?![\w^])", scope)):
            continue
        yield start, end, "("+v+")", "fixed", "由质量函数定义与零速极限明确纵轴为无量纲质量比"


def _echo_case(context):
    """先在接信人静止系核实首次发送、首次接收这两个不同事件。"""
    body = _phys_expr(context)
    if (not all(word in body for word in ("光速", "回信"))
            or re.search(r"加速|减速|折返|变速|延迟|延时|等待|等了|停留|间隔|相距|初始距离|若干年|并非|不立即|不同年|"
                         r"考虑引力|(?:年|天|小时|秒|月)(?:\}|\\\)|\s)*后|复算|核对|纠正|更正|应为", context)):
        return
    ages = re.findall(r"(?:都|均)(?:是|为)?\\\((\d{1,3})\\\)岁", body)
    ages += re.findall(r"各自\\\((\d{1,3})\\\)岁时(?:分别|同时|一同)?(?:出发|启程)", body)
    send = re.findall(r"(?:各自|双方|二人)(?:都)?(?:在)?(?:自己)?\\\((\d{1,3})\\\)岁时"
                      r"[^。；，]{0,14}?(?<!出)发(?:信|报|出|送|电|射|光|一封|一条)", body)
    speeds = re.findall(r"([uv])=(0\.\d{1,6})c", body)
    if any(len(group) != 1 for group in (ages, send, speeds)):
        return
    speed, ratio = speeds[0]
    age, first, beta = map(Decimal, (ages[0], send[0], ratio))
    if (not 0 < age < first or not 0 < beta < Decimal("0.999")
            or any(Decimal(v) != beta for v in re.findall(r"(?<![\d.])(\d+\.\d+)c", body))):
        return
    # 独立检查时间膨胀和首程。允许按所示位数取整的 gamma，但不以取整量代替题设速度。
    gamma = 1 / (1-beta**2).sqrt()
    dt = (first-age)*gamma
    arrivals = re.findall(r"(\d+(?:\.\d+)?)\+(\d+(?:\.\d+)?)\\approx(\d+(?:\.\d+)?)\\(?:text|mathrm)\{岁\}", body)
    factors = re.findall(r"\\gamma=(?:\\frac\{1\}\{\\sqrt\{1-"+speed+r"\^2/c\^2\}\}=)?"
                         r"(\d+(?:\.\d+)?)(?:[,.，。])?(?:\\\)|\\\])", body)
    if len(arrivals) != 1 or len(factors) != 1 or not _same_precision(gamma, Decimal(factors[0])):
        return
    t0 = dt*(1+beta)
    if any(abs(Decimal(a) - b) > Decimal("0.05") for a, b in zip(arrivals[0], (age+dt, dt*beta, age+t0))):
        return
    received = age + t0 / (1-beta) / gamma
    return age, first, speed, beta, dt, received


def _echo_age_edits(tex, block, context, tail):
    """同龄出发、匀速远离的双向光信号。由追及时间核对回信的固有时。"""
    equation = re.fullmatch(r"c([tT])=([uv])\(\1_0\+\1\)", _phys_expr(block[1]))
    if not equation or "远离" not in context or not re.search("口述|老师|教师|课堂", tail):
        return
    spoken = re.findall(r"收到(?:[^\n。]{0,8})?回信时[^\n。]{0,8}?\\\(\s*(\d{1,5}(?:\.\d+)?)\s*\\\)\s*岁", tail)
    case = _echo_case(context+tail)
    if not case or len(spoken) != 1 or equation[2] != case[2]:
        return
    age, first, speed, beta, _, received = case
    time, reported = equation[1], Decimal(spoken[0])
    # 即使口述估值有误也保留。明确两次计时起点，避免把发报后的一小段时间当成全部飞行时间。
    t = time + "_0"
    old = re.search(r"\\\(\s*" + t + r"\s*\\\)\s*为[\u4e00-\u9fff]{1,6}发报后到"
                    r"[\u4e00-\u9fff]{1,6}回信时[\u4e00-\u9fff]{1,6}已经飞行的时间", tail)
    if old:
        start = block.end() + old.start()
        yield (start, start+len(old[0]), r"\(" + t + r"\) 为回信方从双方出发到发出回信所经历的时间",
               "fixed", "追及方程中的初始距离由出发以来的总时间确定")
    if abs(received-reported) <= max(Decimal(1), received/100):
        return
    pos = block.end() + len(tail.rstrip())
    note = (r"\noindent 若双方同地出发、匀速远离，且收到光信号即回信，取 \(\beta=" + speed
            + r"/c=" + str(beta) + r"\)，则回信方从出发到发出回信共经历 \(" + t + r"=\gamma("
            + str(first) + "-" + str(age) + r")(1+\beta)\) 年。由追及方程，原发信人收到回信时的年龄为 \("
            + str(age) + r"+\frac{" + t + r"}{\gamma(1-\beta)}=" + str(age) + "+(" + str(first)
            + "-" + str(age) + r")\frac{1+\beta}{1-\beta}\approx " + f"{received:.1f}"
            + r"\) 岁，与上述口述估值不符。")
    yield (pos, pos, ("\r\n" if "\r\n" in context else "\n") + note, "fixed",
           "首程年龄和追及方程交叉核对回信年龄，保留口述估值")


def _symmetric_echo_edits(tex, context, trip):
    """互换发信人后，追光起点由本系发信年龄决定。三式及后文复述须成套核对。"""
    if (len(trip) != 3 or "单程" not in context or not re.search("对称|互换", context)
            or not re.search("立即(?:回信|反射)|即刻回信|马上回信", context)
            or not re.search("追上|远离", context) or not re.search("去程.{0,16}回程.{0,18}相等", context)):
        return
    start, solve, conclude = trip
    for left, right in zip(trip, trip[1:]):
        gap = _sci_unmark(tex[left.end():right.start()])
        if (not re.fullmatch(r"[\u4e00-\u9fff，、：:]{1,46}", gap) or _PHYS_SKIP.search(gap)
                or re.search("老师|教师|口述|板书|课件|原式|引用", gap)):
            return
    case = _echo_case(context)
    if not case:
        return
    age, first, speed, beta, other_frame, received = case
    # 避免把另一次发信、带初始间距或额外等待的情形套入同一题设。
    swapped = re.split("对称|互换", context)[-1]
    if (any(Decimal(val) != first for val in re.findall(r"\\\(\s*(\d+)\s*\\\)\s*岁时", swapped))
            or re.search(r"板书|课件|口述|教师|老师|原式|相隔|错在|不同时|不同地|斜向|垂直", swapped)):
        return
    # 单程时间与坐标时严格区分。这里只接受沿同一直线追及和立即原路反射。
    forms = [re.sub(r"\\(?:text|mathrm)\{([年岁])\}", r"\1", _phys_expr(b[1])) for b in trip]
    if any(re.search(r"\\Delta[A-Za-z]", b[1]) for b in trip):
        return
    chase = re.fullmatch(r"c(\\Delta[tT]|\\tau|[tT])=("+speed+"|"+re.escape(str(beta))+r"c)"
                         r"(?:\\(?:cdot|times))?(\()?("+_DECIMAL+r")年\+(?(3)|\2)\1(?(3)\))", forms[0])
    if not chase:
        return
    symbol = re.escape(chase[1])
    solution = re.fullmatch(symbol+r"=\\frac\{(0\.\d+)\\(?:times|cdot)("+_DECIMAL+r")\}\{1-(0\.\d+)\}年"
                            r"\\approx("+_DECIMAL+r")年", forms[1])
    total = re.fullmatch("("+_DECIMAL+r")\+2(?:\\(?:cdot|times))?"+symbol+r"\\approx\1\+("+_DECIMAL+r")\\approx("+_DECIMAL+r")岁", forms[2])
    if not solution or not total or Decimal(total[1]) != first:
        return
    dt, leg, both, old = map(Decimal, (chase[4], solution[4], total[2], total[3]))
    if (list(map(Decimal, solution.groups()[:3])) != [beta, dt, beta]
            or abs(dt-other_frame) > Decimal(".05") or dt == first-age
            or not _same_precision(beta*dt/(1-beta), leg) or both != 2*leg or old != first+both):
        return
    # 新值须同时满足发信人系的往返时间与另一系折算的固有时，保留末式原有精度。
    one = beta*(first-age)/(1-beta)
    if abs(first+2*one-received) > Decimal("1e-24"):
        return
    result = received.quantize(old, rounding=ROUND_HALF_UP)
    double = (2*one).quantize(both, rounding=ROUND_HALF_UP)
    if first+double != result or result == old:
        return
    for places in range(max(0, -leg.as_tuple().exponent), 9):
        single = one.quantize(Decimal(1).scaleb(-places), rounding=ROUND_HALF_UP)
        if single > 0 and _same_precision(2*single, double):
            break
    else:
        return
    # 只改解答自己的复述。口述、待核或其他引用仍使用旧值时，整组交回审校。
    stop = _SCOPE_HEADING.search(tex, conclude.end())
    tail = tex[conclude.end():stop.start() if stop else None]
    if (len(tail) > 1000 or re.search("更正|纠正|订正|另解|误区|反例|延迟|延时|等待|加速|减速", tail)
            or re.search(r"(?<![\d.])(?:"+re.escape(solution[4])+"|"+re.escape(total[2])+r")"
                         r"(?!\d|\.\d)(?:\\\)|\\[, ]|\\text\{|\\mathrm\{|\s)*年", tail)):
        return
    references = [m for m in re.finditer(_DECIMAL, tail)
                  if Decimal(m[0]) == old and not (m.start() and tail[m.start()-1] == ":")]
    if len(references) > 1 or (not references and re.search(r"回信[^。]{0,30}\\\([0-9.]+\\\)\s*岁", tail)):
        return
    edits = []
    if references:
        ref = references[0]
        lead = re.split("[。！？\n]", tail[:ref.start()])[-1]
        if (not re.search("对称|同理|相同", lead) or "回信" not in lead
                or re.search("口述|课堂|教师|老师|原文|板书|课件|[“”]", lead)
                or not re.search(r"\\\(\s*$", lead) or not re.match(r"\s*\\\)\s*岁", tail[ref.end():])):
            return
        edits.append((conclude.end()+ref.start(), conclude.end()+ref.end(), str(result)))
    # 在原始 TeX 中逐个替换数字，保留命令、时间戳、间距及单位。
    groups = [(chase, {4: "("+str(first)+"-"+str(age)+")"}),
              (solution, {2: str(first-age), 4: str(single)}),
              (total, {2: str(double), 3: str(result)})]
    for block, (equation, values) in zip(trip, groups):
        numbers = list(re.finditer(_DECIMAL, block[1]))
        compact = list(re.finditer(_DECIMAL, equation[0]))
        if [m[0] for m in numbers] != [m[0] for m in compact]:
            return
        positions = {m.span(): raw for m, raw in zip(compact, numbers)}
        for group, value in values.items():
            num = positions.get(equation.span(group))
            if not num:
                return
            edits.append((block.start(1)+num.start(), block.start(1)+num.end(), value))
    for begin, end, replacement in edits:
        yield begin, end, replacement, "fixed", "互换后用发信人本系年龄差确定起点，往返时间与另一系固有时一致"


def _repair_linked_quantities(tex, events):
    if not any(word in tex for word in ("收缩", "纵轴", "回信", r"\cdot")):
        return tex
    edits = list(_mass_axis_edits(tex))
    headings = list(_SCOPE_HEADING.finditer(tex))
    blocks = list(_PHYS_DISPLAY.finditer(tex))
    for i, block in enumerate(blocks):
        expr = block[1]
        echo = "回信" in tex and expr.lstrip().startswith("c")
        if not (echo or "sqrt" in expr or r"\cdot" in expr or "回信" in tex[block.end():block.end()+450]):
            continue
        prev = blocks[i-1] if i else None
        pos, end = block.start(), block.end()
        heading = next((h for h in reversed(headings) if h.start() < pos), None)
        left = max(pos-2400, heading.start() if heading else 0)
        context = tex[left:pos]
        tail = re.match(r"\s*[^\r\n]*", tex[end:end+801])[0]
        if _PHYS_SKIP.search(context+expr+tail) or not _sci_environment(tex, pos):
            continue
        if echo and "回信" in context:
            edits.extend(_symmetric_echo_edits(tex, context, blocks[i:i+3]))
        if ("收缩" in context and prev and prev.start() >= left and pos-prev.end() < 650
                and "往返" in context and "光" in context and "垂直" in tail
                and not re.search("重新|另设|再收缩|二次|再次|变为|改用|改记|记为|原式|板书|课件|另用|改指|特指|记作|下式中|以下用", context+tail)):
            for hit in _repeated_factor(prev[1], expr) or ():
                start = block.start(1)+hit.start()
                edits.append((start, start+len(hit[0]), hit[0]+"_0", "fixed", "前式已定义收缩后的长度，乘收缩因子前应使用原长"))
        if r"\cdot" in expr and "量纲" not in tail and (note := _dot_product_note(expr)):
            at = end-int(block[0].endswith("\r"))
            edits.append((at, at, ("\r\n" if at != end else "\n")+note, "pending", "位矢点积与常数相加有量纲疑点，保留原式"))
        if ("回信" in context and "回信" in tail and len(tail) <= 800
                and not tex[end+len(tail):end+len(tail)+100].lstrip().startswith(r"\noindent 若双方同地出发")):
            edits.extend(_echo_age_edits(tex, block, context, tail))
    edits.sort()
    for start, end, new, status, why in edits:
        events.append(dict(line=tex.count("\n", 0, start)+1, status=status,
                           before=tex[start:end], after=new, reason=why))
    for start, end, new, _, _ in reversed(edits):
        tex = tex[:start] + new + tex[end:]
    return tex


def _spoken_echo_check(tex):
    """校验同地同龄、惯性远离、立即回复的叙述题。用首次接收年龄交叉核实。"""
    if "回电" not in tex or "光速" not in tex:
        return tex, []
    digits = "零一二三四五六七八九"

    def number(value):
        if value.isdecimal():
            return int(value)
        if re.fullmatch("[一二三四五六七八九]?十[一二三四五六七八九]?", value):
            tens, ones = value.split("十")
            return (digits.index(tens) if tens else 1)*10 + digits.index(ones)
        return None

    events = []
    parts = re.split(r"(?=\\(?:sub)*section\{)", tex)
    line = 1
    for idx, section in enumerate(parts):
        start = line
        line += section.count("\n")
        if not all(x in section for x in ("光速", "离开地球", "立即回电", "追上", "收到", "课堂")):
            continue
        if re.search(r"加速|折返|停留|不立即|延时|延迟|等待|转向|相距|初始距离|引力|减速|变速|复算|更正|修正|反例",section):
            continue
        age = re.findall(r"均为([\d一二三四五六七八九十]{1,3})岁",section)
        send = re.findall(r"各自在自己([\d一二三四五六七八九十]{1,3})岁时向对方发",section)
        ratios = set(re.findall(r"(?<![\d.])(0\.\d{2,6})c",section))
        first = re.findall(r"(\d+)\s*\+\s*(0\.\d+)\\times\s*(\d+)\s*\\approx\s*(\d+)",section)
        end = re.findall(r"收到.{0,6}回[信电]时也?约([零一二三四五六七八九十百\d]+)岁",section)
        if not (len(age)==len(send)==len(ratios)==len(first)==1 and len(end)==2 and end[0]==end[1]):
            continue
        a, b = number(age[0]), number(send[0])
        beta = Decimal(ratios.pop())
        if not a or not b or a>=b or not 0 < beta < Decimal("0.995"):
            continue
        earth, speed, elapsed, arrival = map(Decimal,first[0])
        dt = Decimal(b-a)/(1-beta**2).sqrt()
        if (speed!=beta or earth!=elapsed+a or abs(dt-elapsed) > Decimal(".05")
                or abs(a+dt*(1+beta)-arrival) > Decimal(".51")):
            continue
        answer = a+(b-a)*(1+beta)/(1-beta)
        note = (r"按题设复算，令 \(\beta=v/c\)。单程光信号把从出发算起的发信固有时间间隔放大为接收方的 "
                r"\(\sqrt{(1+\beta)/(1-\beta)}\) 倍。立即回电再乘同一因子，故回信到达时发信者的年龄为"
                "\n\\[\n" + rf"{a}+({b}-{a})\frac{{1+\beta}}{{1-\beta}}\approx {answer:.1f}\ \text{{岁}}."
                "\n\\]\n")
        if not section.endswith("\n"):
            continue
        parts[idx] = section + "\n" + note
        events.append(dict(line=start+section.count("\n")+1, status="fixed", before=end[0],
                           after=f"{answer:.1f}",reason="保留口述，按双向光信号的固有时间比另列验算"))
        line += note.count("\n")+1
    return "".join(parts), events


def _reciprocal_axes(tex):
    """Inverse boost is P A P for spatial reflection P=diag(-1,1).
    Require both matrix rows and both substitutions before editing as a unit.
    """
    lines = tex.splitlines(keepends=True)
    events = []
    for i, raw in enumerate(lines):
        hit = re.match(r"^([xyz])'=([a-zA-Z])_\{11\}\(-\1\)\+\2_\{12\}t(?=[,.; &]|$)", raw.strip())
        if not hit:
            continue
        x, symbol = hit.groups()
        a,b,c,d = (symbol + "_{" + ij + "}" for ij in ("11","12","21","22"))
        context = "".join(lines[max(0,i-16):i])
        if not ("相对性原理" in context and "坐标反向" in context
                and not re.search("反例|错误|判断|不正确|假设错误", context)):
            continue
        inverse = [f"{x}={a}{x}'+{b}t'", f"t={c}{x}'+{d}t'"]
        if not all(any(l.strip().startswith(eq) for l in lines[max(0,i-16):i]) for eq in inverse):
            continue
        if i+1 >= len(lines) or not lines[i+1].strip().startswith(f"t'={c}(-{x})+{d}t"):
            continue
        old = f"-{a}{x}+{b}t"
        new = f"{a}{x}-{b}t"
        expected = [rf"{lhs}={u}\bigl[{old}\bigr]+{v}\bigl[-{c}{x}+{d}t\bigr]"
                    for lhs,u,v in [(x,a,b),("t",c,d)]]
        indices = [j for j in range(i+2,min(i+16,len(lines))) if old in lines[j]]
        if len(indices)!=2 or not all(lines[j].strip().rstrip(",.;")==eq for j,eq in zip(indices,expected)):
            continue
        for j in [i,*indices]:
            before = lines[j]
            lines[j] = before.replace(x+"'=", "-"+x+"'=", 1) if j==i else before.replace(old,new,1)
            events.append(dict(line=j+1,status="fixed",before=before.strip(),after=lines[j].strip(),
                               reason="互换惯性系时两侧空间坐标均反向，反变换为 P A P，零速度时为恒等变换"))
    return "".join(lines),events


def _verified_exponents(tex, events):
    """Only fix an exact decimal shift reproduced in the next substitution."""
    displays = list(_DISPLAY.finditer(tex))
    edits = []
    for current, following in zip(displays, displays[1:]):
        gap = tex[current.end():following.start()]
        if len(gap) > 500 or re.search(r"section|例题|错误|反例|换算为体积|%", gap):
            continue
        intro = tex[max(0,current.start()-240):current.start()]
        if not re.search(r"解[:：]", intro) or re.search(r"错|误解|反例|假设|%", intro):
            continue
        first = re.fullmatch(r"\s*([A-Za-z])\s*=\s*\\d?frac\{[a-zA-Z]+\}\{[a-zA-Z]+\}\s*"
                             r"=\s*(\\d?frac.+?)\s*(?:=|\\approx)\s*("+_RESULT.pattern+r")\s*", current[1], re.S)
        if not first or not _sci_environment(tex, current.start()):
            continue
        next_parts = following[1].split("=")
        if len(next_parts) < 3 or not _FRAC.fullmatch(next_parts[1].strip()) or first[1] not in next_parts[1]:
            continue
        def add_terms(m):
            return str(Decimal(m[1]) + Decimal(m[2]))
        expr = re.sub(r"(?<=\\times)\s*\(("+_DECIMAL+r")\+("+_DECIMAL+r")\)(?=\s*\})",
                      add_terms, first[2])
        try:
            exact = _sci_calculate(expr)
        except (ValueError, ArithmeticError):
            continue
        reported = _sci_value(first)
        if reported == exact or reported not in (exact * 10, exact / 10):
            continue
        corroborated = [m for m in _SCIENTIFIC.finditer(next_parts[2])
                        if _sci_value(m) == exact and m["coef"] == first["coef"]
                        and next_parts[2][:m.start()].rstrip().endswith((r"\times", r"\cdot", "{"))
                        and next_parts[2][m.end():].lstrip().startswith(("}", r"\times", r"\cdot"))]
        if len(corroborated) != 1:
            continue
        pos = current.start(1) + first.start("power")
        replacement = corroborated[0]["power"]
        edits.append((pos, pos+len(first["power"]), replacement))
        events.append(dict(line=tex.count("\n",0,pos)+1, status="fixed", before=first["power"],
                           after=replacement, reason=f"独立复算与下一式代入一致：{exact}"))
    for start, end, value in reversed(edits):
        tex = tex[:start]+value+tex[end:]
    return tex


def repair_scientific_chains(tex: str) -> tuple[str, list[dict]]:
    """纯内存验算独立显示式，返回原格式文本及逐项 fixed/pending 记录，行号从 1 起。"""
    tex, events = _spoken_echo_check(tex)
    tex = _verified_exponents(tex, events)
    tex, axis_events = _reciprocal_axes(tex)
    events.extend(axis_events)
    edits = []

    def register(group, following=None, repeats=1):
        for pos, hit, new, why in group:
            if new == hit["coef"]:
                continue
            edits.append((pos, pos + len(hit["coef"]), new))
            events.append(dict(line=tex.count("\n", 0, pos) + 1, status="fixed",
                               before=hit["coef"], after=new, reason=why))
        if following is None:
            return
        # 数值从原稿抄取，不推断教师或测量来源。复算一致后再次处理不会再追加。
        end = following.end()
        # 若次数在正文中复述，保留原时间戳，复算说明整段放在复述之后。
        repeated = group[-1][0] > end
        if repeated:
            end = tex.find("\n", group[-1][0])
            if end < 0:
                end = len(tex)
        rate = group[-2 if repeated else -1][1]
        old = [r"\(" + m[0].rstrip(" .。") + r"\)" for m in (group[0][1], rate)]
        pos = end - int(tex[end-1] == "\r")
        crlf = pos != end or (end == len(tex) and tex[following.end()-1] == "\r")
        note = (r"\noindent 原列结果分别为 " + old[0] + " 和 " + old[1]
                + "。上两式按所示数值逐步代入，中间量按显示精度取值。")
        if repeated and group[-1][1]["coef"] != group[-1][2] and _sci_value(group[-1][1]) != _sci_value(rate):
            note += r"该时段的原列碰撞次数为 \(" + group[-1][1][0] + r"\) 次。"
        if repeats == 2:
            note += "下一例用于比较的数值与这里的原值相同。"
        edits.append((pos, pos, ("\r\n" if crlf else "\n") + note))

    with localcontext(Context(prec=42)):
        counts = Counter(_sci_value(m) for m in _SCIENTIFIC.finditer(tex))
        gas = _gas_checks(tex)
        sums = _sum_checks(tex)
        skip = -1
        for i, block, following in _sci_candidates(tex):
            body = block[1]
            if i == skip or ("!" in body and _counts_only(body)):
                continue
            if block.start() in sums:
                hint, row = sums[block.start()]
                if row:
                    start, old = row["pos"], row["hit"][0]
                    edits.append((start, start + len(old), row["replacement"]))
                    events.append(dict(line=tex.count("\n", 0, start)+1, status="fixed",
                                       before=old, after=row["replacement"], reason="同题两组代入逐式复核一致"))
                    if "note" in row:
                        end = block.end() - int(block[0].endswith("\r"))
                        newline = "\r\n" if block[0].endswith("\r") or (end == len(tex) and "\r\n" in tex) else "\n"
                        edits.append((end, end, newline + r"\noindent 原列数值分别为 " + row["note"]
                                      + "。上两式按所列数据复算，与前文同题的计算结果一致。"))
                elif hint:
                    events.append(dict(line=tex.count("\n", 0, block.start())+1, status="pending",
                                       before=body.strip(), after="", reason="加法与商式的数量级待核", hint=hint))
                continue
            if block.start() in gas:
                hint, changes = gas[block.start()]
                for start, end, new in changes:
                    edits.append((start, end, new))
                    events.append(dict(line=tex.count("\n", 0, start)+1, status="fixed",
                                       before=tex[start:end], after=new, reason="由状态方程及后式复核体积指数"))
                if hint and not changes:
                    events.append(dict(line=tex.count("\n", 0, block.start())+1, status="pending",
                                       before=body.strip(), after="", reason="状态方程量级或引用待核", hint=hint))
                continue
            kinetic = _sci_kinetic_candidate(tex, block, following)
            reason = "缺少可独立代入的正数乘除式，或含未知单位、近似和其他符号"
            try:
                if kinetic:
                    reason = "缺少可唯一绑定的同题输入、量纲或相邻商式"
                    skip = i + 1
                    register(_sci_kinetic_pair(tex, block, following, counts), following)
                    continue
                approx = _RELATION.findall(body) == ["=", "=", r"\approx"]
                name, parts, result = _sci_equation(block, hint_only=approx)
                exact = _sci_calculate(parts[-2])
                reason = "结果跨度或舍入边界不支持自动改写"
                coef = _sci_rounded(exact, result)
                if coef == result["coef"]:
                    continue
                linked = following is not None and _sci_uses(following, name)
                if approx and (not linked or abs(exact - _sci_value(result)) <=
                               Decimal(1).scaleb(_sci_value(result).as_tuple().exponent)):
                    raise ValueError
                if linked:
                    # 不能因首式未获许可，就把同一个待定商式当作独立题目另改一次。
                    skip = i + 1
                fraction = _FRAC.fullmatch(parts[-2])
                denominator = fraction and _SCIENTIFIC.fullmatch(fraction[2].strip())
                if denominator and (len(parts) == 4 or counts[_sci_value(denominator)] > 1):
                    reason = "重复或具名的分母须先由相邻前式独立核实"
                    raise ValueError
                reason = "题设、测量或说明上下文不明确"
                if not _sci_context(tex, block.start()):
                    raise ValueError
                if _sci_echo(tex, result):
                    reason = "原值另有不同单位的表达，必须先确认是否同一物理量"
                    raise ValueError
                pos = block.start(1) + body.rindex(parts[-1])
                group = [(pos, result, coef, "按原精度复算显式代入值")]
                reason = "中间量有其他引用，或相邻商式的符号、代入值及舍入结果不能唯一衔接"
                refs = counts[_sci_value(result)]
                if refs > 1 or linked:
                    if refs != 2 or not linked:
                        raise ValueError
                    gap = tex[block.end():following.start()].strip()
                    if "\n" in gap or len(gap) > 60 or not _sci_context(tex, following.start()):
                        raise ValueError
                    equation = _sci_equation(following, hint_only=approx)
                    bottom, quotient = _sci_quotient(equation, name, result, exact, coef)
                    _, terms, answer = equation
                    if _sci_echo(tex, answer):
                        raise ValueError
                    if approx:
                        problem = _sci_approx_chain(tex, block, following, parts, result, equation)
                    repeats = counts[_sci_value(answer)]
                    if repeats != 1 and not (approx and repeats == 2 and _sci_comparison(
                            tex[following.end():following.end()+2200], problem, gap, answer)):
                        raise ValueError
                    start = following.start(1) + following[1].rindex(terms[2]) + terms[2].rindex(bottom[0])
                    group.append((start, bottom, coef, "分母与前式的符号及旧代入值唯一对应"))
                    group.append((following.start(1) + following[1].rindex(terms[-1]), answer, quotient, "同步复算商"))
            except (ArithmeticError, ValueError):
                event = dict(line=tex.count("\n", 0, block.start()) + 1, status="pending",
                             before=body.strip(), after="", reason=reason)
                hint = "" if kinetic else _sci_hint(tex, block, following)
                if hint:
                    event["hint"] = hint
                events.append(event)
                continue
            if approx:
                register(group, following, repeats)
            else:
                register(group)
    insertions = [tex.count("\n",0,pos)+2+idx for idx,pos in enumerate(
        start for start,end,_ in edits if start==end)]
    for start, end, replacement in reversed(edits):
        tex = tex[:start] + replacement + tex[end:]
    with localcontext(Context(prec=42)):
        tex = _repair_counts(_check_wall_speed(tex, events, insertions), events)
        return _repair_linked_quantities(_repair_quantity_prose(tex, events), events), events
