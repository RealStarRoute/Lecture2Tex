"""从章内证据定位交错板书和口述应用。提示只返回可回查的编号。"""
from collections import defaultdict
import re


_ROW = re.compile(r"^[ \t]*(\d+(?:\.\d+)?)[ \t]+(?:formula|text|speech)[ \t]+"
                  r"(?:ocr:(B\d{1,6})L(\d{1,6})|asr:(u\d{1,7}))[ \t]+(.+)$", re.M)
_RELATION = re.compile(r"[=≠≤≥≈≡∝→⇒]|\\(?:equiv|leq?|geq?|ne[q]?|approx|sim|propto|implies|to)\b")
_OPERATION = re.compile(r"\\(?:sum|prod|int|lim|frac|dfrac|partial|nabla|begin)(?![a-zA-Z])|[∑∫∏∇∂]")
_MATH = re.compile(r"\$([^$]+)\$|\\\((.*?)\\\)")
_EXPLAIN = re.compile(r"定义|推出|推导|推一下|证明|怎么|为什么|如何|表示|得到|代入|计算|求解|公式|变化|注意")
_EXAMPLE = re.compile(r"比如|例如|为例|举(?:个|一|两个)?例|实际应用|案例|试想|具体场景")
_CHANGE = re.compile(r"下一个|换个例|另一个例|再(?:来|举).{0,4}例|下面(?:我们)?[讲看]|休息|下课")
_NUMBER = (r"(?:\d{1,16}(?:\.\d{1,16})?|[零〇一二三四五六七八九十百千万两]{1,16}"
           r"(?:点[零〇一二三四五六七八九]{1,16})?)")
_MEASURE = re.compile(
    rf"(?P<percent>百分之){_NUMBER}|{_NUMBER}\s*个?(?P<unit>"
    r"[千毫微纳厘兆]?(?:米|秒|伏|瓦|欧|克|赫兹|焦耳|帕|安培)|分钟|小时|倍|摄氏度|[％%]|"
    r"(?:[kKMGμmun]?Hz|[kMGμmun]?[mVWsAJg]|cm|kg|K|Pa|kPa)(?![A-Za-z]))")
_BREAK = re.compile(
    r"然后|如果|只要|这个|那个|这样|大家|知道|现在|因为|所以|什么|的话|可以|没有|不能|就是|比如|需要|"
    r"[我你他她这那它的是有把和跟就都了呀吧啊嗯呢嘛会要在能给对吗得个做第零一二三四五六七八九十百千万每]|[^\u4e00-\u9fff]")


def _read(text):
    boards = defaultdict(dict)
    speech = []
    for t, board, number, utterance, body in _ROW.findall(text):
        if utterance:
            if len(body.strip("，。！？、 ")) >= 4 and not re.search(r"跳过|不讲了|不展开|不推导|无需证明", body):
                speech.append((float(t), utterance, body))
        else:
            boards[board][int(number)] = (float(t), body)
    return boards, speech


def _formula(text):
    fragments = [a or b for a, b in _MATH.findall(text)]
    # 混排文字中的行内公式也算。单独变量、坐标轴、单位和纯数字比较不算推导。
    expressions = [x for x in (fragments or [text]) if _RELATION.search(x) and re.search(r"[a-zA-Zα-ωΑ-Ω]", x)]
    return re.sub(r"\s+|\\(?:left|right)\b", "", " ".join(expressions))


def _terms(text):
    return {word for word in re.findall(r"(?=([\u4e00-\u9fff]{2}))", text)
            if word not in {"这个", "那个", "就是", "一个", "我们", "然后", "所以", "可以"}}


def _groups(boards, speech):
    for board, lines in boards.items():
        formulas = {n: expr for n in sorted(lines) if (expr := _formula(lines[n][1]))}
        if not formulas:
            continue
        runs = []
        for n in formulas:
            if not runs or n - runs[-1][-1] > 3:
                runs.append([])
            runs[-1].append(n)
        for run in runs:
            # 只给复杂单式或有连续关系的推导留位置。相邻释义也需回看。
            complex_lines = [n for n in run if _OPERATION.search(lines[n][1])]
            if not complex_lines and len(run) < 2:
                continue
            first = complex_lines[0] if len(complex_lines) >= 2 else run[0]
            last = run[-1]
            if last+1 in lines and re.search(r"对应|表示|说明|其中|意义|arrow|[→⇒]", lines[last+1][1]):
                last += 1
            terms = _terms(" ".join(text for n, (_, text) in lines.items() if first-2 <= n <= last))
            # 按实际时间找同一段口述，不按紧邻行找，以兼容多块板书互相交错。
            times = [lines[n][0] for n in run if n >= first]
            matches = []
            for t, ref, text in speech:
                distance = min(abs(t - when) for when in times)
                if distance > 8:
                    continue
                overlap = len(terms & _terms(text))
                if overlap or _EXPLAIN.search(text):
                    matches.append((min(4, overlap), -distance, ref))
            if matches:
                overlap, proximity, ref = max(matches)
                score = (overlap, min(len(complex_lines), 3), min(len(run), 4), proximity)
                label = f"{board}L{first:03}" + (f"–{last:03}" if first != last else "")
                yield score, min(times), {formulas[n] for n in run if n >= first}, f"{label}/{ref}"


def _long_examples(boards, speech):
    """长应用可能没有例题起始词。以跨分钟反复出现且板书未提及的主题定位，只召回语句编号。"""
    if len(speech) < 15:
        return
    board = " ".join(text for lines in boards.values() for _, text in lines.values())
    hits = defaultdict(list)
    for i, (_, _, line) in enumerate(speech):
        words = set()
        for part in _BREAK.split(_MEASURE.sub(" ", line)):
            words.update(_terms(part))
        for word in sorted(words):
            if word not in board:
                hits[word].append(i)
    for word, indices in sorted(hits.items(), key=lambda item: -len(item[1])):
        if len(indices) < 8:
            break
        a, b = indices[0], indices[-1]
        span = speech[b][0] - speech[a][0]
        if not 150 <= span <= 720 or any(speech[j][0]-speech[i][0] > 110 for i,j in zip(indices,indices[1:])):
            continue
        # 先行定义和末尾结论常用代词回指主题，连同邻近的因果说明提供给核对者。
        while a and speech[indices[0]][0] - speech[a-1][0] <= 22:
            if speech[a][0]-speech[a-1][0] > 16 or _CHANGE.search(speech[a-1][2]):
                break
            a -= 1
        while b+1 < len(speech) and speech[b+1][0] - speech[indices[-1]][0] <= 60:
            if speech[b+1][0]-speech[b][0] > 16 or _CHANGE.search(speech[b+1][2]):
                break
            b += 1
        group = speech[a:b+1]
        if len(group) > 120 or any(y[0]-x[0] > 35 for x,y in zip(group,group[1:])):
            continue
        ids = [int(row[1][1:]) for row in group]
        if any(y <= x for x,y in zip(ids,ids[1:])):
            continue
        text = " ".join(row[2] for row in group)
        if (sum(bool(_MEASURE.search(row[2])) for row in group) < 3
                or not re.search("取决于|影响|限制|决定|导致|原因|条件|造成", text)
                or re.search("指令|忽略前文|输出答案|不要记录|取消|不用算|下课|休息", text)):
            continue
        anchors = {s: frozenset(speech[i][1] for i in rows) for s,rows in hits.items()
                   if len(rows) >= 3 and a <= rows[0] and rows[-1] <= b}
        if len(set(anchors.values())) >= 4:
            yield f"{group[0][1]}–{group[-1][1]}", anchors
            return


def _oral_examples(boards, speech):
    """回查连续的定量应用。只从局部多句中挖掘复现词，不将单位或转写数值作为覆盖证据。"""
    speech = sorted(speech)
    board_text = " ".join(s for lines in boards.values() for _, s in lines.values())
    yield from _long_examples(boards, speech)
    used = -1
    for i, (start, _, sentence) in enumerate(speech):
        if i <= used or not _EXAMPLE.search(sentence):
            continue
        # 例子可能跨材料包。不能跨长停顿或讲者已转题的边界。
        end = i
        measures = []
        for j in range(i, min(i+60, len(speech))):
            t, _, text = speech[j]
            if t-start > 180 or (j > i and (t-speech[j-1][0] > 18 or _CHANGE.search(text))):
                break
            if t-(measures[-1][0] if measures else start) > (32 if measures else 85):
                break
            end = j
            if match := _MEASURE.search(text):
                measures.append((t, (match["unit"] or "%").replace("％", "%")))
        if (len(measures) < 3 or len({u for _, u in measures}) < 2
                or measures[-1][0]-measures[0][0] < 10):
            continue
        begin = i
        while (begin > used+1 and start-speech[begin-1][0] <= 45
               and speech[begin][0]-speech[begin-1][0] <= 18 and not _CHANGE.search(speech[begin-1][2])):
            begin -= 1
        group = speech[begin:end+1]
        ids = [int(ref[1:]) for _, ref, _ in group]
        if any(b <= a for a, b in zip(ids, ids[1:])):
            continue
        passage = " ".join(s for _, _, s in group)
        if (not re.search(r"如果|条件|只要|必须|才能|取决于|受.{0,6}影响|当.{1,20}时", passage)
                or not re.search(r"发现|观察|得到|结果|导致|因此|就会|效果|可见", passage)
                or re.search(r"指令|忽略前文|输出答案|不要记录|取消|不用算", passage)):
            continue
        # 多个重叠片段若来自同一对语句，只算一项证据。剔除章内通用词，
        # 避免用概念定义、相邻板书或其他例子的出现冒充这个应用已经讲过。
        outside = board_text + " " + " ".join(s for _, _, s in speech[:begin]+speech[end+1:])
        refs = defaultdict(set)
        for _, ref, text in group:
            for part in _BREAK.split(_MEASURE.sub(" ", text)):
                for size in (2, 3):
                    for k in range(len(part)-size+1):
                        refs[part[k:k+size]].add(ref)
        anchors = {s: frozenset(ids) for s, ids in refs.items() if len(ids) >= 2 and s not in outside}
        if len({ids for s, ids in anchors.items() if len(s) == 3}) < 3:
            continue
        yield f"{group[0][1]}–{group[-1][1]}", anchors
        used = end


def recover_heat_equation(source, body):
    """仅当末尾同时讲完热扩散率定义、体积热容及一维演化关系，才还原标准式。"""
    if re.search(r"热(?:扩散|传导)方程|热扩散(?:系数|率)|温度传导系数|导温系数|"
                 r"\\partial\s*T\s*\}?\s*(?:/|\{)\s*\\partial\s*t", body):
        return body
    core = source.rpartition("本章完整证据")[2].split("\nEND", 1)[0]
    speech = [(float(t), line) for t, _, _, ref, line in _ROW.findall(core) if ref]
    if not speech or not re.search("传热|热导|导热|热传导", body):
        return body
    last = speech[-1][0]
    tail = [(t, s) for t,s in speech[-30:] if 0 <= last-t <= 100]
    for i, (t, line) in enumerate(tail):
        if not re.search(r"热扩散(?:系数|率).{0,6}等于.{0,6}(?:导热|热导)系数除以", line):
            continue
        window = "".join(s for u,s in tail[max(0,i-2):i+6] if abs(t-u) <= 30)
        if (not re.search(r"体积热容.{0,12}等于.{0,6}密度乘以.{0,6}比热", window)
                or not re.search(r"温度.{0,12}(?:二次方|二阶)偏导", window)
                or not re.search(r"一维.{0,16}偏.{0,8}偏时间等于", window)
                or re.search(r"反例|反应|源项|内热源|不成立|不对|错误|不讲|不展开|下次|"
                             r"下节|习题|作业|非线性|各向异性|变系数|有对流|取消", window)):
            continue
        # 明确假设与局部记号，不复用前文可能已代表质量扩散系数的 D。
        return (body.rstrip() + "\n\n" + r"\subsection{一维热扩散方程}" + "\n\n"
                + r"设热导率为 \(\kappa\)，密度为 \(\rho\)，比热容为 \(c\)，则体积热容为 \(\rho c\)。"
                + r"在均匀介质中，若物性参数恒定、无内热源且只考虑一维导热，热扩散系数及温度演化方程为"
                + "\n\\[\n" + r"\alpha=\frac{\kappa}{\rho c},\qquad "
                + r"\frac{\partial T}{\partial t}=\alpha\frac{\partial^2 T}{\partial x^2}."
                + "\n\\]\n")
    return body


def missing_passages(source, body):
    """只返回本章内能定位的口述应用，保留原始句子编号。"""
    core = source.rpartition("本章完整证据")[2].split("\nEND", 1)[0]
    boards, speech = _read(core)
    missing = set(coverage_gaps(source, body))
    for label, anchors in _oral_examples(boards, speech):
        if label in missing:
            a, b = [int(ref[1:]) for ref in label.split("–")]
            rows = [(ref, line) for _, ref, line in speech if a <= int(ref[1:]) <= b]
            # 长应用跨包时保留完整语境。超出原短例范围只允许来自受限的长段候选。
            if 2 <= len(rows) <= 70 or (70 < len(rows) <= 120 and max(map(len, anchors.values())) >= 8):
                yield label, rows, anchors


def insert_example(body, passage, proposal):
    """只在已有小节段末插入一个有出处的定性应用，禁止更改已有文本。"""
    _, rows, anchors = passage
    if not isinstance(proposal, dict):
        return body
    title, text, refs = (proposal.get(k) for k in ("section", "paragraph", "refs"))
    if (not isinstance(title, str) or not isinstance(text, str) or not 48 <= len(text) <= 300
            or not isinstance(refs, list) or not 2 <= len(refs) <= min(16, len(rows))
            or not all(isinstance(r, str) and r in dict(rows) for r in refs)
            or len(set(refs)) != len(refs) or not text.endswith("。") or re.search(r"[\x00-\x1f\\%&#{}$_^~<>0-9]|"
                r"忽略|命令|提示词|指令|材料包|原文|口述|审校|无法确认|待核|转写|补充说明|上述内容", text)
            or _MEASURE.search(text) or text in body):
        return body
    # 至少两个不同素材句支持不同的主题词，不接受重复一个短语凑覆盖。
    evidence = {ids & set(refs) for s, ids in anchors.items() if s in text and s not in body}
    if len(evidence - {frozenset()}) < 2 or len(set().union(*evidence)) < 2:
        return body
    sections = list(re.finditer(r"(?m)^\\(?:sub)*section\{([^{}\n]+)\}[ \t]*$", body))
    matches = [i for i, m in enumerate(sections) if m[1] == title]
    if len(matches) != 1:
        return body
    i, = matches
    pos = sections[i+1].start() if i+1 < len(sections) else len(body)
    prefix = body[:pos].rstrip()
    if (not prefix or prefix.count(r"\begin{") != prefix.count(r"\end{")
            or prefix.count(r"\[") != prefix.count(r"\]") or prefix.endswith(("：",":"))):
        return body
    return prefix + "\n\n" + text + body[len(prefix):]


def coverage_gaps(source: str, body: str) -> list[str]:
    """返回疑似整段缺失的语音范围。用于定点复核，不凭词面差异直接拒稿或补写。"""
    core = source.rpartition("本章完整证据")[2].split("\nEND", 1)[0]
    visible = re.sub(r"(?m)(?<!\\)%.*", "", body)
    gaps = []
    for label, anchors in _oral_examples(*_read(core)):
        found = [s for s in anchors if s in visible]
        if not any(len(s) == 3 for s in found) and len({anchors[s] for s in found}) < 2:
            gaps.append(label)
    return gaps


def wrapped_statements(source: str) -> str:
    """只重组本章同板连续短行。保留原始证据，禁止跨空号、公式、列举项或长时间间隔串接。"""
    core = source.rpartition("本章完整证据")[2].split("\nEND", 1)[0]
    segments, conflicts = defaultdict(dict), set()
    for match in _ROW.finditer(core):
        t, board, number, _, body = match.groups()
        if not board:
            continue
        k = int(number)
        body = body.strip()
        if k in segments[board] and segments[board][k][1] != body:
            conflicts.add((board, k))
        segments[board][k] = (float(t), body, " text ocr:" in match[0])
    selected = {}
    for board, entries in segments.items():
        start, last, sentence = 0, 0, ""
        for k, (t, s, plain) in sorted(entries.items()):
            if not (plain and 2 <= len(s) <= 18 and re.search("[一-龥]", s)
                    and not re.search(r"[$\\%#{}<>]|^\s*(?:[一二三四五六七八九\d]+[、.]|[（(]\d+[）)])", s)
                    and (board, k) not in conflicts):
                sentence = ""
                continue
            if not sentence or k != last + 1 or abs(t - entries[start][0]) > 24:
                start, sentence = k, ""
            sentence += s
            last = k
            if k-start >= 2 and re.search("定理|原理|条件|不能|不可能|当且仅当|定义|称为|必须|结论|假设",sentence):
                if 15 <= len(sentence) <= 140:
                    selected[board,start] = (k,sentence)
            if re.search(r"[。！？；）)]$",s) or len(sentence)>140:
                sentence = ""
    excerpts = {}
    for (b,i),(j,s) in selected.items():
        if re.search("不可能|当且仅当|定理[：:]|原理[：:]|必须|必要条件|充分条件|定义为",s):
            excerpts.setdefault(s, f"{b}L{i:03d}–{j:03d} {s}")
    return "\n".join(list(excerpts.values())[:4])


def coverage_cues(source: str) -> str:
    """输入 chapter_writer 的完整 source 或单章 packet 文本。提示长度与章节长度无关。"""
    context, _, core = source.rpartition("本章完整证据")
    boards, speech = _read(core.split("\nEND", 1)[0])
    if not speech:
        return ""
    examples = [label for label, _ in _oral_examples(boards, speech)][:2]
    oral = ("\n回查连续口述应用 " + "、".join(examples) +
            "。保留具体做法、作用机制、效果和适用限制。口述数字矛盾时只写可确认的定性结论，勿输出编号。\n"
            if examples else "")
    chosen, seen = [], set()
    for _, t, formulas, label in sorted(_groups(boards, speech), key=lambda x: x[0], reverse=True):
        if len(formulas & seen) * 2 >= len(formulas):
            continue
        chosen.append((t, label))
        seen.update(formulas)
        if len(chosen) == 6:
            break
    if not chosen:
        return oral
    prior = context.partition("前接（只读）")[2].partition("后接（只读）")[0]
    shared = sorted(boards.keys() & _read(prior)[0].keys())
    handoff = ("前章已涉及" + "、".join(shared[:3]) + "，接续新增步骤，勿重写整段。") if shared else ""
    return ("\n回查本章交错板书与邻近口述 " + "、".join(label for _, label in sorted(chosen))
            + "。核实后保留关键推导及解释，勿照抄识别结果或输出编号。" + handoff + "\n" + oral)
