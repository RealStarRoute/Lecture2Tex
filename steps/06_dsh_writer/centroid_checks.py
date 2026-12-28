"""Reconcile centroid examples only when the local equations fix the axes/labels."""
import re


_HEAD = re.compile(r'(?m)^\\(?:sub)*section\*?\{[^\n]*\}|^\\end\{document\}')
_STAMP = re.compile(r'\\tsmarkcopy\{([\d:]+)\}\{')
_EXAMPLE = re.compile(r'\\begin\{example\}(.+?)\\end\{example\}', re.S)
_PROTECT = re.compile(r'反例|纠错|错误|辨析|是否正确|判断正误|误以为|另一种|另解|若改|非均匀|不均匀|'
                      r'\\begin\{(?:verbatim|lstlisting|quote|exercise|question)\}')


def _compact(text):
    text = re.sub(r'\s+|\\(?:[,;!]|left|right|quad|qquad|[()])', '', text)
    return re.sub(r'_\{([12C])\}', r'_\1', text).replace(r'\dfrac', r'\frac')


def _arc(part):
    """The polar parametrization and both centroid components must agree."""
    if '半圆' not in part or '均匀' not in part or _PROTECT.search(part):
        return False
    s = _compact(part)
    return (all(t in s for t in (r'x=R\cos\theta', r'\int_{-\pi/2}^{\pi/2}R\cos\theta',
                                  r'x_C=\frac{\intx', r'y_C=0', r'R^2', r'\lambda'))
            and any(t in s for t in (r'=\frac{2R}{\pi}', r'=\frac{2}{\pi}R'))
            and any(t in s for t in (r'\lambda=m/(\piR)', r'\lambda=\frac{m}{\piR}'))
            and not re.search(r'半圆[盘面]|x_C=0|y=R\\cos|x=R\\sin', s))


def _axes(part):
    part = re.sub(r'(半圆(?:弧)?关于\s*)\\\(y\\\)(\s*轴对称)',
                  lambda m: m[1] + r'\(x\)' + m[2], part)
    return re.sub(r'\\\(x\\\)(\s*轴沿(?:半圆(?:弧)?(?:的)?)?直径(?:方向)?[，,]\s*)'
                  r'\\\(y\\\)(\s*轴垂直于直径)',
                  lambda m: r'\(y\)' + m[1] + r'\(x\)' + m[2], part)


def _merge(first, second):
    """Drop only a bare solution duplicated at a chapter boundary.

    Require an identical prompt, common recording mark, matching integration
    and result, and no unique diagram, reference or extra material to lose.
    """
    one, two = first.splitlines()[0], second.splitlines()[0]
    if not one.startswith(r'\subsection{') or re.sub(r'\{例[：:]\s*', '{', one) != two:
        return
    if not set(_STAMP.findall(first)).intersection(_STAMP.findall(second)):
        return
    examples = _EXAMPLE.findall(second)
    if len(examples) != 1 or r'\includegraphics' not in second:
        return
    q = _compact(examples[0])
    if not q or q not in _compact(first) or '求' not in q:
        return
    # Account for every sentence before removing the shorter duplicate.
    # Retain any unrecognized text, secondary question or additional equation.
    if re.search(r'\\(?:label|ref|includegraphics|footnote|begin|end)\b|%', first):
        return
    # Keep the teacher's change-of-variable tip even if the second example
    # only demonstrates the substitution without explaining why.
    tip = re.search(r'\\tsmarkcopy\{[\d:]+\}\{[^{}\n]{0,110}统一[^{}\n]{0,90}积分变量[^{}\n]{0,40}\}', first)
    if tip and tip[0] not in second:
        start = _STAMP.search(second, second.index(r'\end{example}'))
        if not start:
            return
        second = second[:start.start()] + tip[0] + second[start.start():]
    plain = first[len(one):]
    if tip:
        plain = plain.replace(tip[0], '')
    plain = _STAMP.sub('', plain)
    if plain.count(r'\[') != 2 or plain.count(r'\]') != 2:
        return
    equations = re.findall(r'\\\[(.*?)\\\]', plain, re.S)
    if len(equations) != 2 or _compact(equations[1]).rstrip('.,') != r'x_C=\frac{2R}{\pi}':
        return
    derivation = _compact(equations[0])
    if not derivation.startswith(r'x_C=\frac{\intxdm}{m}'):
        return
    if not re.fullmatch(
            r'(?:\\(?:frac|int|lambda|cdot|sin|cos|theta|pi|bigl|bigr)|[xCdmR2./=_^{}\[\]-])+',
            derivation):
        return
    sentences = re.sub(r'\\\[(.*?)\\\]', '', plain, flags=re.S)
    # Do not silently discard a new inline result, even when there is no
    # explanatory prose around it.
    for expr in re.findall(r'\\\((.*?)\\\)', sentences, re.S):
        if _compact(expr) not in (
                'm', 'R', 'x', 'y', 'dm', 'dl', 'x_C', 'y_C=0', r'x=R\cos\theta',
                r'dl=Rd\theta', r'\theta', r'-\pi/2', r'\pi/2', r'2R/\pi',
                r'\lambda=m/(\piR)', r'dm=\lambdadl'):
            return
    sentences = re.sub(r'\\\(.*?\\\)', '', sentences, flags=re.S)
    sentences = re.sub(r'\\(?:noindent|textbf)|[\s{}]', '', sentences)
    prompt = re.sub(r'\\\(.*?\\\)|\s', '', examples[0])
    if not sentences.startswith(prompt):
        return
    # Only the elementary setup, parametrization and symmetry conclusion
    # may be subsumed. No fuzzy similarity threshold for deleting prose.
    remaining = re.sub(
        r'在铁丝上取一?小段|由线分布|线密度|质量|长度|弧长|设半圆弧?关于轴对称|'
        r'圆心为原点|由对称性|质心位于对称轴上距圆心处|其中|于是|代入|从到|[，。；：解则得故]',
        '', sentences[len(prompt):])
    if not remaining:
        return second


def _boat(part):
    if '船' not in part or _PROTECT.search(part):
        return part
    examples = list(_EXAMPLE.finditer(part))
    if len(examples) != 1:
        return part
    ex = examples[0]
    question, solution = _compact(ex[1]), part[ex.end():]
    # The problem and the coordinate labels are independent. x1 is the
    # child's position here even though m1 denotes the mass of the boat.
    if not (re.search(r'质量为m_1、?长为L的木?船', question)
            and re.search(r'质量为m_2的小孩', question)
            and '从船尾走到船头' in question and '摩擦不计' in question):
        return part
    s = _compact(solution)
    if not all(token in s for token in (
            '初始静止', '不受水平外力', '小孩位于船尾C_1', '船记为C_2',
            '对应横坐标分别为x_1、x_2、x_C', '船向左移动', "x_2-x'_2=d",
            "x'_1-x_1=L-d", "小孩横坐标为x'_1")):
        return part
    # Each pair is (wrong, right); a correct final result in a slide must
    # survive even if the preceding equations used the wrong mass indices.
    pairs = [
        ('m_1x_1+m_2x_2', 'm_2x_1+m_1x_2'),
        ("m_1x'_1+m_2x'_2", "m_2x'_1+m_1x'_2"),
        ("m_2(x_2-x'_2)=m_1(x'_1-x_1)", "m_1(x_2-x'_2)=m_2(x'_1-x_1)"),
        ('m_2d=m_1(L-d)', 'm_1d=m_2(L-d)'),
        ('(m_1+m_2)d=m_1L', '(m_1+m_2)d=m_2L'),
        (r'\frac{m_1}{m_1+m_2}L', r'\frac{m_2}{m_1+m_2}L'),
    ]
    if not all(old in s or new in s for old, new in pairs):
        return part
    # Match entire mathematical expressions. Do not touch unknown uses of
    # either mass, e.g. a second object, a variant or a nonzero current.
    answer = pairs[-1][1]
    allowed = {pairs[2][1], pairs[3][1], answer, 'd='+answer,
               pairs[4][1]+',d='+answer, pairs[4][1], pairs[0][1]+'='+pairs[1][1]}
    for _, weighted in pairs[:2]:
        allowed.add(r'x_C=\frac{' + weighted + '}{m_1+m_2}')
    blocks = re.compile(r'(?<!\\)\\\[(.*?)\\\]|\\\((.*?)\\\)', re.S)
    pieces = []
    end = 0
    for m in blocks.finditer(solution):
        old = _compact(m[1] or m[2] or '').rstrip('.,')
        if 'm_' not in old:
            continue
        new = old
        for wrong, right in pairs:
            new = new.replace(wrong, right)
        if new not in allowed:
            return part
        # Preserve TeX whitespace, command spelling and timestamp anchors.
        digits = re.findall(r'm_([12])', new)
        if len(digits) != len(re.findall(r'm_\s*\{?[12]', m[0])):
            return part
        indices = iter(digits)
        updated = re.sub(r'(m_\s*\{?)[12]', lambda x: x[1]+next(indices), m[0])
        if _compact(updated).replace(r'\[', '').replace(r'\]', '').rstrip('.,') != new:
            return part
        pieces.extend((solution[end:m.start()], updated))
        end = m.end()
    if not pieces or re.search(r'm_\{?[12]', blocks.sub('', solution)):
        return part
    fixed = ''.join(pieces) + solution[end:]
    fixed = re.sub(r"船左端(?=横坐标为\s*\\\(x'_2\\\))", '船的质心', fixed)
    return part[:ex.end()] + fixed


def _topic_support(lecture, part, later):
    """只有当前讲解内容确实为其他主题、而后文明确讲到同一题，才裁掉预览。"""
    import json
    from pathlib import Path
    if not lecture:
        return False
    try:
        rows = json.loads((Path(lecture)/"asr.json").read_bytes())["segments"]
        def nearby(text):
            clocks = [sum(int(v)*60**i for i,v in enumerate(reversed(t.split(':'))))
                      for t in _STAMP.findall(text)]
            lo,hi = min(clocks)-15,max(clocks)+15
            return ''.join(row['text'] for row in rows if lo<=row['start']<=hi)
        a,b = nearby(part),nearby(later)
    except (OSError,ValueError,KeyError,TypeError):
        return False
    return (len(a)>120 and not re.search('船|小孩|质心|小朋友|木筏|划桨',a)
            and re.search('气旋|偏转|科里奥利|斜面|惯性力',a) and
            all(k in b for k in ('船头','船尾','小孩','质心')))


def _match_boat_conventions(parts, lecture):
    """同题的预告未定义质量编号时，沿用后文唯一完整例题的符号。"""
    if sum("小孩" in p and "船" in p for p in parts)!=2:
        return
    earlier,later = [i for i,p in enumerate(parts) if "小孩" in p and "船" in p]
    intro = parts[earlier]
    example = _compact(parts[later])
    if _PROTECT.search(intro+parts[later]) or not all(t in example for t in (
            "质量为m_1、长为L的木船","质量为m_2的小孩","小孩位于船尾C_1",
            "船记为C_2","m_1d=m_2(L-d)",r"d=\frac{m_2}{m_1+m_2}L")):
        return
    if not (re.search(r"船[与—和-]人问题",intro) and "初始水平总动量为零" in intro
            and "两物体组成" in intro and "小船向后" in intro and "小孩相对岸" in intro
            and not re.search(r"质量为|人和船|大小分别|小孩的质量|分别是|\\begin|\\label",intro)):
        return
    math = re.compile(r"\\\[(.*?)\\\]",re.S)
    expected = [
        r"x_C=\frac{m_1x_1+m_2x_2}{m_1+m_2}=\frac{m_1x_1'+m_2x_2'}{m_1+m_2}",
        "m_1x_1+m_2x_2=m_1x_1'+m_2x_2'",
        "m_2(x_2-x_2')=m_1(x_1'-x_1)",
        r"m_2d=m_1(L-d)\Longrightarrowd=\frac{m_1}{m_1+m_2}L"]
    if [_compact(t).rstrip('.,') for t in math.findall(intro)]!=expected:
        return
    if not re.search(r"小船向后移动的距离为d=x_2-x_2'.{0,15}为L-d=x_1'-x_1",_compact(intro)):
        return
    if _topic_support(lecture,intro,parts[later]) and intro.count(r'\tsmarkcopy')==4:
        # 后文已有完整题干、配图和推导，这一段只有同一组方程与错误的课间时标。
        parts[earlier] = ''
        return
    def replace(m):
        return re.sub(r"m_([12])", lambda q:"m_"+str(3-int(q[1])),m[0]).replace("m_2+m_1","m_1+m_2")
    intro = math.sub(replace,intro)
    parts[earlier] = intro.replace("的两物体组成",r"的船和小孩组成，设小孩相对船向前走过的距离为 \(L\)，\(x_1\) 表示小孩的位置，\(x_2\) 表示船的质心位置",1)


def repair(tex, lecture=None):
    """Apply conservative local corrections, preserving unrelated sections."""
    cuts = [0] + [m.start() for m in _HEAD.finditer(tex) if m.start()] + [len(tex)]
    parts = [tex[i:j] for i, j in zip(cuts, cuts[1:])]
    arcs = []
    for i, part in enumerate(parts):
        if "质心" in part and not _PROTECT.search(part):
            if "分布" in part and r"\int" in part:
                part = re.sub(r"不能直接对两个变量积分，(?:须|必须|应)把质量元化为坐标的函数",
                              "可按已知质量分布选取积分变量，把位置和质量元用它表示",part)
            if "重心" in part and "合力" in part:
                part = re.sub(r"重心是地球对物体各部分引力的合力（即重力）的作用点",
                              "重心是物体各部分所受重力的合力作用点",part)
            parts[i] = part
        if _arc(part):
            parts[i] = _axes(part)
            arcs.append(i)
        elif '船' in part:
            parts[i] = _boat(part)
    _match_boat_conventions(parts, lecture)
    for i, j in zip(arcs, arcs[1:]):
        if j != i+2 or not re.fullmatch(r'\\section\{[^{}\n]+\}\s*', parts[i+1]):
            continue
        body, sep, packet = parts[i].partition('% packets:')
        if sep and '\n' in packet.strip():
            continue
        merged = _merge(body, parts[j])
        if merged:
            parts[i] = sep + packet
            parts[j] = merged
    return ''.join(parts)
