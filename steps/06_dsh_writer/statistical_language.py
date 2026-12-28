"""Local consistency checks for probabilities and the derivation of the MB law."""
import json
from pathlib import Path
import re


# The quadratic condition applies to the term being averaged, not to the
# entire Hamiltonian. Only replace complete, affirmative statements about the
# theorem itself. A derivation of <E> = n kT/2 can legitimately require more.
_LAW = r'能(?:量)?均分定理'
_ENERGY = r'(?:(?:整个)?(?:系统|体系|粒子)(?:的)?)?(?:总)?能量'
_SUM = (r'(?:能|可(?:以)?)?(?:写成|表示为|分解为|写为|是|为)'
        r'(?:若干(?:个)?|多个)?(?:相互|彼此)?独立的?(?:平方项|二次项)(?:之和|的和)')
_CLASSIC = r'(?:处于)?经典(?:的)?(?:热)?平衡(?:态)?(?:的)?(?:体系|系统)?'
_SCOPE = re.compile(
    r'^(?P<prefix>\s*(?:\\item\s*)?(?:\\tsmarkcopy\{[\d:]+\}\{)?)'
    rf'(?:{_LAW}适用于{_CLASSIC}[，,](?:且|并且|同时)?{_ENERGY}(?:必须|须|需要){_SUM}'
    rf'|{_LAW}(?:要求|成立的必要条件是|的必要条件是){_ENERGY}(?:必须|须|需要)?{_SUM}'
    rf'|{_LAW}(?:仅|只)适用于{_ENERGY}{_SUM}的(?:经典)?(?:体系|系统)'
    rf'|只有(?:当)?{_ENERGY}{_SUM}时?[，,]?{_LAW}才(?:适用|成立))'
    r'(?P<suffix>[。；.]?\}?\s*)$')
_CORRECT_SCOPE = '经典热平衡时，能量均分定理对独立的平方项逐项适用，不要求总能量全由平方项组成'
_CAUTION = re.compile(r'误区|判断|辨析|习题|试题|反例|纠错|错误|说法|命题|题目|[？?]|'
                      r'\\begin\{(?:example|quote|exercise|question|verbatim|lstlisting)\}')


_BROWNIAN = re.compile(r'布朗运动归(?:因|结)于水分子[^。！？?]{0,26}(?:撞击|碰撞)')
_ENTROPY = re.compile(r'S=k(?:_?\{?B\}?)?\\(?:ln|log)W')
_MARK = re.compile(r'\\tsmarkcopy\{((?:\d{1,3}:)?\d{1,2}:\d\d)\}')


def _history_times(sections):
    """Require both the slide and the explicit spoken explanation for each fact."""
    brownian, entropy = set(), set()
    if not isinstance(sections, list):
        return
    # ASR segments straddling a slide change can land in the next section.
    # Match on the source time, not on the writer's section id.
    slides, speech = [], []
    for section in sections:
        blocks = section.get('blocks') if isinstance(section, dict) else None
        if not isinstance(blocks, list):
            continue
        for block in blocks:
            if not isinstance(block, dict):
                continue
            src, time = str(block.get('src')), block.get('t')
            if not isinstance(time, (int, float)) or not (0 < time < 86400):
                continue
            text = re.sub(r'\s+', '', str(block.get('text')))
            if src.startswith('ocr:') and block.get('board'):
                slides.append((time, text))
            elif src.startswith('asr:') and block.get('kind') == 'speech':
                speech.append((time, text))
    for t, spoken in speech:
        if '布朗运动' not in spoken and '熵' not in spoken:
            continue
        nearby = [text for time, text in slides if abs(time-t) <= 60]
        context = ''.join(text for time, text in speech if 0 <= t-time <= 20)
        if re.search('错误|不对|不能|不是|并非|误以为|[？?]', context):
            continue
        if (_BROWNIAN.search(spoken) and '爱因斯坦' in context
                and any('爱因斯坦' in s and _BROWNIAN.search(s) for s in nearby)):
            brownian.add(int(t))
        if (re.search(r'熵的公式S等于k(?:_?B)?lnW[。！.]?$', spoken)
                and any(_ENTROPY.fullmatch(s.strip('$')) for s in nearby)
                and '玻尔兹曼' in context and any('BOLTZMANN' in s.upper() or '玻尔兹曼' in s for s in nearby)):
            entropy.add(int(t))
    if len(brownian) == len(entropy) == 1:
        a, b = brownian.pop(), entropy.pop()
        if 0 < b-a <= 300:
            return a, b


def _slide_reminders(tex, fuse):
    """仅恢复可逐字核对的课堂提示，在相邻时间锚之间的小节边界插入。"""
    if '热激活' not in tex or '杂质原子' not in tex or '量子' not in tex:
        return tex
    prompts = {}
    for sec in fuse.get("sections", []):
        if not isinstance(sec, dict) or not isinstance(sec.get("blocks"), list):
            continue
        for b in sec['blocks']:
            if not isinstance(b,dict) or not b.get('board') or not str(b.get('src')).startswith('ocr:'):
                continue
            t = b.get('t')
            if not isinstance(t,(int,float)) or not 0 < t < 86400:
                continue
            text = re.sub(r'\s+', '', str(b.get('text'))).strip('（）：•')
            if text == '注：热激活过程的内容见教学网的补充讲义' and '补充讲义' not in tex:
                prompts.setdefault('热激活过程的内容见教学网的补充讲义。',set()).add(int(t))
            if (text == 'MB分布什么时候不成立？'
                    and not re.search(r'(?:MB|玻尔兹曼)分布.{0,12}(?:不成立|失效|不适用)',tex)):
                prompts.setdefault('思考：MB 分布什么时候不成立？',set()).add(int(t))
    def sec(t):
        return sum(int(a)*60**k for k,a in enumerate(reversed(t.split(':'))))
    for note, times in sorted(prompts.items(), key=lambda item:min(item[1])):
        if len(times) != 1:
            continue
        t = next(iter(times))
        positions = []
        for m in re.finditer(r'(?m)^\\subsection\{[^{}\n]*量子[^{}\n]*\}', tex):
            before = tex[max(0,m.start()-1400):m.start()]
            left = _MARK.findall(before)
            right = _MARK.search(tex[m.end():m.end()+600])
            if (left and right and '激活' in before and '补充讲义' in note
                    and left.count(left[-1]) == 1 and len(left) >= 2
                    and sec(left[-2]) == t < sec(left[-1]) <= sec(right[1])
                    and before.rstrip().endswith('。}')):
                mark = list(_MARK.finditer(before))[-1]
                if before[:mark.start()].endswith("。}"):
                    positions.append(m.start()-len(before)+mark.start())
            elif (left and right and '激活' in before and before.rstrip().endswith('。}')
                    and 0 <= t-sec(left[-1]) <= 600 and 0 <= sec(right[1])-t <= 600):
                positions.append(m.start())
        if len(positions)==1:
            stamp = (f'{t//3600}:' if t>=3600 else '') + f'{t//60%60:02}:{t%60:02}'
            pos = positions[0]
            newline = '\r\n' if '\r\n' in tex else '\n'
            tex = tex[:pos] + rf'\tsmarkcopy{{{stamp}}}{{{note}}}' + newline*2 + tex[pos:]
    return tex


def _history_note(tex, fuse):
    if ('熵' in tex or _ENTROPY.search(re.sub(r'\s+', '', tex))
            or re.search(r'布朗运动.{0,90}(?:水分子|碰撞|撞击)|(?:碰撞|撞击).{0,90}布朗运动', tex)):
        return tex
    times = _history_times(fuse.get('sections'))
    if not times:
        return tex
    # Writers can interpolate timestamps for the formulas in a paragraph.
    # Never split the explanation: only insert at a unique subsection break.
    def seconds(stamp):
        parts = list(map(int, stamp.split(':')))
        return sum(v * 60**i for i, v in enumerate(reversed(parts)))

    def stamp(t):
        return (f'{t//3600}:' if t >= 3600 else '') + f'{t//60%60:02}:{t%60:02}'

    first, last = times
    slots = []
    for match in re.finditer(r'(?m)^\\subsection\{', tex):
        pos = match.start()
        before = tex[max(0, pos-1600):pos].rsplit(r'\subsection{', 1)[-1]
        after = tex[pos:pos+480]
        marks = [seconds(t) for t in _MARK.findall(before)]
        following = _MARK.search(after)
        if (marks and following and '玻尔兹曼' in before and before.rstrip().endswith('。}')
                and first-180 <= marks[0] <= first and marks[-1] <= last+45
                and last <= seconds(following[1]) <= last+240):
            slots.append(pos)
    if len(slots) != 1:
        return tex
    pos = slots[0]
    note = (r'\noindent\textbf{物理史补充}\quad '
            rf'\tsmarkcopy{{{stamp(first)}}}{{爱因斯坦把水中悬浮微粒的布朗运动归因于水分子的不断撞击。}}'
            rf'\tsmarkcopy{{{stamp(last)}}}{{玻尔兹曼的熵公式为 \(S=k\ln W\)。}}')
    newline = '\r\n' if '\r\n' in tex else '\n'
    return tex[:pos] + note + newline*2 + tex[pos:]


_STATEMENT = r'(?:^|(?<=。)|(?<=；)|(?<=：)|(?<=\}\{))'
_MB = r'(?:麦克斯韦(?:--?|—)?玻尔兹曼|MB)'


_COUNT = r'[一二两三四五六七八九十]|\d{1,2}'
_FERMI_EXAMPLE = re.compile(
    rf'费米子情形只有({_COUNT})种组合，平均占据数相应改变，例如\s*'
    r'\\\(n=([1-9])\\\)\s*时对应概率为\s*\\\(([1-9])/(\d{1,2})\\approx\s*(0\.\d{2,5})\\\)，'
    r'\\\(n=([1-9])\\\)\s*时为\s*\\\((0\.\d{2,5})\\\)')


def _configuration_probabilities(row, prior):
    """Disambiguate level and population only after reproducing both statistics."""
    m = _FERMI_EXAMPLE.search(row)
    if not m or re.search(r'非等权|不等可能|简并度|自旋加权|按自旋|额外约束|反例|错误', prior+row):
        return row
    def number(s):
        return int(s) if s.isdigit() else '〇一二三四五六七八九十'.index(s.replace('两','二'))

    stem = re.findall(rf'({_COUNT})个?粒子、总能量\s*\\\((\d{{1,2}})E\\\)', prior)
    if (len(stem) != 1 or not re.search(r'每个能级最多(?:两个|2个)粒子', prior)
            or '只保留组合' not in prior or '组合等可能' not in prior):
        return row
    n, energy = number(stem[0][0]), int(stem[0][1])
    if not 2 <= n <= 10 or not 2 <= energy <= 12 or n != int(m[4]):
        return row
    # The preceding table must exhaust the full set of Bose levels. Verify
    # its probabilities to their displayed precision before reusing the scope.
    table = re.search(r'E_i\s*&\s*([\d& ]+)\\\\\s*\\hline\s*p\(E_i\)\s*&\s*([\d.& ]+)\s*\\end\{array\}', prior)
    if not table or table[1].replace(' ', '').split('&') != list(map(str, range(energy+1))):
        return row
    from occupation_validation import comparison
    result = comparison(n, energy)
    if not result or result[1] != number(m[1]):
        return row
    _, bose, fermi = result[2]
    def agrees(token, value):
        token = token.strip()
        return (re.fullmatch(r'0\.\d{2,7}', token) and
                abs(float(token)-float(value)) <= .5*10**(2-len(token)) + 1e-12)
    vals = table[2].split('&')
    if len(vals) != len(bose) or not all(agrees(s, v) for s,v in zip(vals,bose)):
        return row
    if (int(m[6]) != 1 or int(m[2]) != int(m[3]) or fermi[0]*n != int(m[3])
            or not agrees(m[5],fermi[0]) or not agrees(m[7],fermi[1])
            or int(m[2]) > energy or agrees(m[5],fermi[int(m[2])])):
        return row
    terms = '，'.join(rf'\(p({i})={v}\)' for i,v in enumerate(fermi[:3]))
    fix = (f'费米子按每级至多两个粒子、{result[1]} 种占据方案等权的简化模型计数，'
           f'随机选取的粒子落在前三个能级的概率分别为 {terms}')
    return row[:m.start()] + fix + row[m.end():]


def _scope_clarifications(row, prior, following):
    """Keep the hypothesis local to the assertion, including inside timed prose."""
    local = re.split(r'\\(?:sub)*section\{', prior)[-1]
    aside = local.rsplit(r'\end{example}', 1)[-1]
    # A prior classroom question can precede a complete new derivation.
    if '历史上' in row and re.search(r'速度分布律为\}?\s*\\\[', aside):
        aside = aside.rsplit('速度分布律为', 1)[-1]
    if (re.search(r'错误|反例|辨析|判断|引用|原话|误以为|不正确|并非|[“”「」%]|\\verb\b', row)
            or _CAUTION.search(aside)
            or re.search('不正确|不成立|错误|反例', following[:65])):
        return row
    if ('离散' in local and '随机变量' in row and
            re.search(r'\\(?:paragraph|(?:sub)*section)\{离散型?随机变量[。.]?\}\s*$',local)):
        row = re.sub(_STATEMENT+r'取值有限[、且]分立。(?=(?:\}\\tsmarkcopy\{[\d:]+\}\{)?设随机变量)',
                     '取值集合有限或可数无穷。以下讨论有限种取值。', row)
    if '等温大气' in local and '重力势能' in row and '玻尔兹曼' in row+following:
        row = re.sub(_STATEMENT+r'(温度(?:\s*\\\(T\\\)\s*)?一定时)[，,]?动能一定，(?=只需考虑重力势能)',
                     r'\1各高度分子的平均平动动能相同，', row)
    if '速度分布' in local and r'v_x' in local and '动能' in local and '能量' in row:
        row = re.sub(_STATEMENT+r'历史上先(?:得到|推导出)能量分布律?，再由此推出速度[与和]速率分布律?；但(?=从逻辑顺序看，能量比速度更基本)',
                     '从速度分布的指数项可以看出动能的作用。', row)
    if '微观态' in row and '微观态' in local and '总能量守恒' in row:
        row = re.sub(_STATEMENT+r'(?:虽然微观态数目巨大，但)?对有限孤立(?:系统|体系)(?:，?它|，?微观态数目?)是有限的，'
                     r'因为只有满足宏观态条件限制（如总能量守恒、总粒子数守恒）的微观态才可能出现。',
                     '总能量、总粒子数等宏观条件限制可达微观态，但不保证其数目有限。'
                     '在粒子数和可用单粒子态数都有限的离散模型中，微观态数有限。', row)
    if '全同粒子' in following or '泡利不相容' in row:
        row = re.sub(_STATEMENT+r'(?:全同)?量子粒子因(?:波粒二象性、)?波函数交叠而不可分辨(?=[：。])',
                     '全同量子粒子本身不可分辨，波函数显著交叠时交换效应不能忽略', row)
    if '费米子' in row and '平均占据数' in row:
        row = _configuration_probabilities(row, prior)
    if '极小值' in row and '均分定理' in row:
        row = re.sub(_STATEMENT + r'对任意势能曲线\s*\\\(V\(x\)\\\)，在极小值\s*\\\(x_0\\\)\s*附近可作(?:平方项|抛物线|二次)近似',
                     lambda _: r"对光滑势能曲线 \(V(x)\)，在非退化极小值点 \(x_0\)（\(V''(x_0)>0\)）附近可作二次近似", row)
    return row


def _energy_scope(row, local, following):
    """Check affirmative descriptions against their own local counting measure."""
    if re.search(r'不成立|不正确|不是|不能说|不应说|错误|反例|误区|[「“”」%]',row):
        return row
    if '填充' in row and re.search(
            r'P_i=\\frac\{\\overline\{n_i\}\}\{N\}\\\]$', re.sub(r'\s+', '', local)):
        row = re.sub(r'表示对某个粒子而言具有该能量值的概率；若该能级非简并，'
                     r'它也表示该能级被粒子占据（填充）的概率。',
                     '表示随机选取一个粒子时它位于该能级的概率。即使能级非简并，'
                     '这与该能级至少有一个粒子的概率一般也不同。',row)
    if '阶乘' in row and '宏观' in local+row and not re.search(r'排列|全异|互异|每态一个|各占一',local+row):
        row = re.sub(r'微观状?态数(?:是一个巨量，)?随粒子数按阶乘形式增长。',
                     '微观态数通常很大，其增长规律取决于可用状态和宏观约束。',row)
    if '最概然分布' in row and re.search('微观状?态数',local+row) and '粒子数' in row:
        row = row.replace('在平衡态下，系统处于微观状态数最多的分布；',
                          '在平衡态下，微观状态数最多的分布出现的概率最大；')
        row = re.sub(r'(?:粒子数越多，分布越集中，涨落越小，)?最概然分布的概率越接近于?[一1]，'
                     r'其他分布的概率可(?:以)?忽略。',
                     '粒子数越多，占据比例的相对涨落越小。接近一的是峰值附近各方案的总概率，'
                     '单个占据方案的概率未必接近一。',row)
    if ('分布' not in row or r'\]' not in following
            or re.search('态密度|等间距|等间隔|简并度恒定',local[-200:]+row)):
        return row
    # Only a bare Boltzmann weight integrated in energy, not an integral
    # in momentum/velocity or a distribution which already includes g(E).
    formula = re.sub(r'\s+|\\displaystyle|\\,', '', following.split(r'\]',1)[0])
    if re.fullmatch(
            r'\\\[f_\{MB\}\(E\)=\\frac\{A(?P<w>e\^\{-E/(?:kT|\(kT\)|k_BT|\(k_BT\))\})\}'
            r'\{\\intA(?P=w)dE\}(?:=\\frac\{(?P=w)\}\{\\int(?P=w)dE\}'
            r'|=\\frac\{1\}\{\\int(?P=w)dE\}(?P=w))?[,.]?', formula):
        row = row.replace('能量连续时，分布函数写为',
                          r'连续能量的概率密度正比于态密度 \(g(E)\) 与玻尔兹曼因子的乘积。'
                          r'若所考虑能区内 \(g(E)\) 为常数，在该能区归一化得到')
        row = row.replace(r'微观粒子按能量 \(E\) 的分布满足',
                          r'若态密度在积分范围内为常数，能量 \(E\) 的概率密度满足')
    return row


def _distribution_language(row, prior, following):
    """Qualify local claims only when their mathematical context is explicit."""
    local = prior.rsplit(r'\subsection{', 1)[-1]
    if (r'f_{\mathrm{MB}}(E_i)=A' in local and '对离散能级' in row and
            not re.search(r'错误|误认为|反例|[「“”」%]|\\begin\{(?:problem|quote|verbatim|lstlisting)\}',local+row)):
        row = re.sub(r'(?<=\{)对离散能级，\\\(f_\{\\mathrm\{MB\}\}\(E_i\)\\\) 是单个粒子处于能级 \\\(E_i\\\) 的概率；对连续能量，需乘以态密度才能得到能量区间内的粒子数占比。(?=\})',
                     lambda _: r'归一化后，\(f_{\mathrm{MB}}(E_i)\) 给出某一单粒子态的概率，能级概率还要乘简并度。对连续能量，应乘态密度并在所求区间上积分。',row)
    if (_CAUTION.search(local + row) or re.search(r'误认为|并非|反驳|不正确|[「“”」]|%', row)
            or re.search(r'\\begin\{(?:problem|quote|verbatim|lstlisting)\}', local+row)
            or re.search('不正确|不成立|错误|反例', following[:65])):
        return row
    row = _energy_scope(row, local, following)
    # Distinguish probability measures from their densities and angular
    # integrals from solid-angle averages. Keep the lecturer's notation.
    if '随机变量' in row:
        row = row.replace('随机变量按取值方式分为离散型与连续型。','本节讨论离散型与有概率密度的连续型随机变量。')
    if '概率密度函数' in row and r'\rho(x)' in row:
        row = row.replace('概率密度是单位间隔内概率的极限','在密度连续处，概率密度是区间概率除以区间宽度在宽度趋零时的极限')
    if ('单位间隔内的概率' in row and '概率密度' in local
            and r'\rho(x)=\frac{dP(x)}{dx}' in _speed_compact(local).replace(r'\mathrmd','d')
            and r'\rho(x)dx=1' in _speed_compact(following).replace(r'\mathrmd','d')):
        row = re.sub(r'间隔内的概率与间隔(?:宽度)?之比，即单位间隔内的概率。',
                     '间隔内的概率与间隔宽度之比在宽度趋零时的极限（密度连续处）。', row)
    if '微观态' in local + row and '宏观' in row:
        row = re.sub(r'虽然数目巨大，但在有限能量、有限粒子数的孤立系统中它是有限的，因为只有',
                     '在可用单粒子态数和粒子数都有限的离散模型中，微观态总数有限。只有',row)
        if '涨落' in row and '粒子数' in row:
            row = row.replace('系统以最大概率分布为代表，其他分布的概率可以忽略',
                              '宏观占据比例集中于最概然值附近，可忽略的是远离峰值的分布的总概率')
    if ('单位间隔内的概率' in row and r'\rho(x)=\frac{dP(x)}{dx}' in _speed_compact(local)
            and r'\rho(x)dx' in _speed_compact(row)
            and r'\int_{-\infty}^' in following and r'\rho(x)dx=1' in _speed_compact(following)):
        row = re.sub(r'；\\\(\\rho\(x\)\\\)\s*表示随机变量取值在单位间隔内的概率(?:，有时简称分布函数)?。',
                     lambda _: r'。在密度连续处，\(\rho(x)\) 是区间概率与区间宽度之比在宽度趋零时的极限。', row)
    if '直方图' in row:
        row = re.sub(r'(?:(?<=\}\{)|^|(?<=。))随着分槽变窄、变密，直方图轮廓(?:趋于平滑|逐渐接近一条平滑曲线)。',
                     '对平滑的总体密度，分槽变窄时样本量也须充分增大，使各考察槽的期望计数趋于无穷。', row)
        row = row.replace('，直方图趋于平滑曲线，得', '，在样本量充分增大、槽内期望计数趋于无穷的极限下，得')
        row = row.replace('说明分槽无限细化后离散直方图过渡为连续分布曲线。',
                          '对连续密度，随着槽宽趋零且样本量与槽宽的乘积趋于无穷，独立同分布样本的归一化直方图在该点依概率趋于密度值。')
    if '分子速率' in row and '区间' in row:
        row = row.replace('概率与区间宽度之比的极限，即单位速率区间内概率的极限','区间概率与宽度之比在宽度趋零时的极限')
        row = row.replace('速率恰好等于某一值的分子数没有意义，因为分布曲线上一条线没有面积；只有区间才有意义。','对连续速率分布，单点概率为零，区间概率由密度曲线下的面积给出。')
        row = row.replace('附近单位速率区间内的概率密度，即单位速率区间内分子数占总分子数的比率','附近的概率密度，即区间概率除以区间宽度在宽度趋零时的极限')
    if '速率分布' in row and '速度方向' in row:
        row = row.replace(r'对速度方向积分并乘雅可比 \(4\pi v^2\)',r'对立体角积分再乘 \(v^2\)；各向同性时，等价于将速度密度乘以 \(4\pi v^2\)')
    if '球面面积' in row and r'4\pi v^2' in row:
        row = row.replace(r'的球面面积，即速度空间中速率介于 \(v\) 与 \(v+\mathrm dv\) 之间的球壳体积元。',r'的球面面积，乘以厚度 \(\mathrm dv\) 才是速度空间中的球壳体积元。')
    if "泡利不相容" in row and "自旋" in row and "费米子" in row:
        row = row.replace("同种全同粒子因波函数交叠而不可分辨：同种粒子之间不能逐个编号区分。",
                          "全同粒子本质上不可分辨，波函数显著交叠时通常不能忽略交换效应。")
        row = row.replace("一个量子态只能占据一个粒子。", "每个单粒子量子态至多容纳一个费米子。")
        row = row.replace(r"若只计能量而计入自旋，则一个能量 \(E\) 上最多有两个粒子",
                          r"若能级 \(E\) 仅有自旋二重简并，则最多容纳两个费米子")
        row = re.sub(r"一个“量子态”只能占据一个粒子；对于一个能量\s*\\\(E\\\)，最多只能有 2 个粒子占据",
                     "每个单粒子量子态至多容纳一个费米子；若能级仅有自旋二重简并，则最多容纳两个粒子",row)
    if "两谷底等高" in row and "激活能" in row and "势垒" in row:
        row = row.replace("即从亚稳态经不稳态到稳态的过程","即在两个等深势阱之间发生热激活跃迁")
    if '动能一定' in row and '等温大气' in local + row and '重力势能' in local + row:
        row = row.replace('，动能一定，','，各高度分子的平动动能分布相同，')
        row = re.sub(_STATEMENT + r'((?:在重力场中，)?温度(?:\s*\\\(T\\\)\s*)?一定时[，,]?|恒温时[，,]?)'
                     r'(?:每个|单个)?分子(?:的)?动能一定(?=[，。；])',
                     r'\1各高度分子的平均平动动能相同', row)

    if ('被一个粒子占据的概率' in row and '玻尔兹曼' in local
            and re.match(r'\\\[P(?:_i)?=\\frac\{\\overline\{(?:n\}_i|n_i\})\}\{N\}\\propto',
                         re.sub(r'\s+', '', following))):
        row = re.sub(_STATEMENT + r'具有能量\s*\\\(E_i\\\)\s*的状态被一个粒子占据的概率为',
                     lambda _: r'随机选取一个粒子，它处于能量为 \(E_i\) 的指定单粒子态的概率为', row)

    if '概率' in row and re.search(r'P(?:_i)?=\\frac\{\\overline\{n_i\}\}\{N\}\\propto',
                                  re.sub(r'\s+', '', local[-250:])):
        if (r'f_{MB}(E_i)\propto' in re.sub(r'\s+', '',local[-250:])
                and '状态上的平均粒子数' in local and '简并' not in local+row):
            row = re.sub(r'即\s*\\\(P\\\)\s*表示在系统[中里]找到一个具有能量\s*\\\(E_i\\\)\s*的粒子的概率，'
                         r'\\\(f_\{MB\}\\\)\s*为按能量的分布。',
                         lambda _: r'\(P\) 是随机抽取一个粒子时它处于指定单粒子态的概率，'
                         r'\(f_{MB}(E_i)\) 给出单态相对权重。若能级 \(E_i\) 有 \(g_i\) 个等能态，'
                         r'该能级的总概率为 \(g_iP\)，归一化时每个态各计一次。',row)
        row = re.sub(_STATEMENT + r'(?:它|该比值)表示(?:在系统(?:里|中)找到一个具有能量\s*\\\(E_i\\\)\s*的状态的粒子的概率，或)?'
                     r'(?:能量\s*\\\(E_i\\\)\s*的状态|该态|该状态)被粒子占据的概率。',
                     '这是随机选取的粒子处于指定单粒子态的概率，不能等同于该态至少有一个粒子的概率。', row)

    if ('状态区间' in row and r'\frac{n_2}{n_1}=e^{-(E_2-E_1)/kT}' in re.sub(r'\s+', '', following)
            and '简并' not in local+row):
        row = re.sub(_STATEMENT + r'(在温度为\s*\\\(T\\\)\s*的平衡态下，)任何系统的微观粒子'
                     r'(?:按状态(?:（如速度、位置、能量等）)?的分布，即)?在某一状态区间的粒子数'
                     r'(?:与该状态区间内粒子的能量\s*\\\(E\\\)\s*有关，且)?与(?=\s*\\\(e\^\{-E/kT\}\\\) 成正比)',
                     r'\1服从经典玻尔兹曼统计的粒子在能量为 \\(E\\) 的单个状态上的平均占据数与', row)
        row = re.sub(_STATEMENT + r'(对能量分别为\s*\\\(E_1,E_2\\\)\s*的两个状态区间)，粒子数之比为',
                     r'\1，若各区间内能量可视为常数且所含状态数相等，则平均粒子数之比为', row)

    if ('分母中指数项前' in row and '玻色' in row and '费米' in row
            and re.search(r'_\{BE\}.*?-\s*1\}', local)
            and re.search(r'_\{FD\}.*?\+\s*1\}', local)):
        row = re.sub(_STATEMENT + r'两式(?:的区别在于|的差别在于)分母中指数项前的符号：',
                     '两式分母中指数项之后的常数项符号不同：', row)

    if ('速度空间' in local and r'4\pi v^2' in following and r'f(v)\propto' in local):
        row = row.replace(r'\text{分子具有速度 }\vec v\text{ 的概率}', r'\text{速度 }\vec v\text{ 处的概率密度}')
        row = row.replace(r'\text{一个速率 }v\text{ 对应的速度矢量数}', r'\text{半径为 }v\text{ 的球面面积}')
    if '速度空间' in row and r'4\pi v^2' in row:
        row = row.replace('，即同一速率对应的方向数（简并度）。','，是对速度方向积分得到的几何因子。')

    if ("统一写成" in local[-90:] and "三种" in local[-90:]
            and re.fullmatch(r"f_i=\\frac\{1\}\{B\\exp\(\\varepsilon_i/k_BT\)\+1\}[,.]?", row.strip())
            and re.search(r"常数项\s*\\\(\+1\\\)\s*对应 FD，\\\(0\\\)\s*对应 MB，\\\(-1\\\)\s*对应 BE",following)):
        row = row.replace(r"/k_BT)+1}",r"/(k_BT))+\eta}")
    if (r"B\exp(" in local and r"+\eta" in local and
            all(s in local+row for s in ("对应 FD", "对应 MB", "对应 BE"))):
        if r"其中分母中的常数项 \(+1\)" in row:
            row = row.replace("其中分母中的常数项 ",r"其中分母中的常数项 \(\eta\) 取 ")
        if all(s in row for s in ("$FD$", "$BE$", "$MB$")):
            row = row.replace("变化的概率曲线", "变化的平均占据数曲线")
        if ("MB 曲线" in row and "BE 曲线" in row and r"\(B=1\)" in row
                and "图中" in row and "截距为" not in row):
            row = re.sub(r"MB 曲线从纵轴约 ([0-9]+(?:\.[0-9]+)?) 处起始",
                         lambda m: rf"MB 曲线在纵轴的截距为 \(1/B_{{\rm MB}}\)，图示约为 {m[1]}，", row)
        if "高能区" in local and "FD" in row:
            row = row.replace("即经典近似下三条曲线在高能区重合。",
                              "高能区三种分布具有相同的指数衰减形式，前因子未必相同。")
            row = row.replace("在费米能级处 BE 分布等于 1，FD 分布等于",
                              "费米能级不是 BE 分布的特征点，在费米能级处 FD 分布等于")
    # A unified formula does not imply identical fugacities for the plotted gases.
    if (r'B\exp(' in local and r'+\eta' in local and '玻色' in local+row
            and '费米' in local+row and '麦克斯韦' in local+row):
        row = row.replace(r'纵轴为能量态 \(E\) 被占据的概率', r'纵轴表示能量为 \(E\) 的单粒子态的平均占据数')
        if all(name in row for name in ('$BE$', '$MB$', '$FD$')):
            row = row.replace('变化的概率曲线比较', '变化的平均占据数曲线比较')
        row = re.sub(_STATEMENT + rf'({_MB}(?:曲线|分布))(?:位于|介于)两者之间。',
                     r'当三者的 \\(B\\) 和温度均相同且玻色分布分母为正时，\1位于两者之间。', row)
    return row


_HYDROGEN_EXCEPTION = (
    r'精细结构|外场|磁场|电场|塞曼|斯塔克|简并|单态比较|忽略自旋|能级分裂|'
    r'指定(?:的)?(?:单个)?(?:量子|微观)态|只比较单态|亚能级|(?<!原)子能级|非平衡|反例|辨析|错误')
_MB_POPULATION = re.compile(
    r'^\s*(?:\\tsmarkcopy\{[\d:]+\}\{)?(?:按|由|根据)\s*(?:MB|玻尔兹曼)\s*(?:统计)?分布，'
    r'(?:处于|具有)能量\s*\\\((?P<energy>E(?:_i)?)\\\)\s*的(?:原子|粒子)数正比于\s*'
    r'\\\(e\^\{-(?P=energy)/\(k(?:_B|_\{\\mathrm\s*B\})?T\)\}\\\)，(?:于是|故|因此)[：:]?\}?\s*$')


def _level_counting(row, prior, following):
    """Reconcile the local counting convention with the displayed equations."""
    if re.search(r'错误|反例|辨析|误区|[“”%]|\\begin\{(?:quote|verbatim|lstlisting)\}',prior+row):
        return row
    compact = re.sub(r'\s+', '',prior)
    after = re.sub(r'\s+', '',following)
    if ('相消' in row and '求导' in row
            and r'F=N\lnN-\sum_iN_i\lnN_i+\alpha\left(N-\sum_iN_i\right)' in compact
            and r'\frac{\partialF}{\partialN_i}=-\lnN_i-1-\alpha-\beta\varepsilon_i=0' in compact
            and after.startswith(r'\[-\lnN_i-\alpha-\beta\varepsilon_i=0')
            and r'N_i=e^{-\alpha-\beta\varepsilon_i}' in after):
        # No linear term remains in F. Only a shift of the number multiplier
        # can absorb the constant while leaving the later notation intact.
        row = row.replace(r'对 \(-\sum_i N_i\) 求导得 \(-1\)，两项中的常数 \(1\) 与 \(-1\) 相消，故',
                          r'把与 \(i\) 无关的 \(\alpha+1\) 重新记作 \(\alpha\)，得')
    if ('分母是对所有能级求和' in row and '简并' not in prior+row
            and r'\frac{N_i}{N}=\frac{e^{-\varepsilon_i/kT}}{\sum_ie^{-\varepsilon_i/kT}}' in compact):
        row = row.replace('分母是对所有能级求和','这里按非简并能级计数，分母对所有单粒子态求和')
    bare_weight = _MB_POPULATION.fullmatch(row)
    if ('氢原子' in prior and '第一激发态' in prior and '基态' in prior
            and r'E_n=-\frac{13.6}{n^2}' in compact
            and not re.search(_HYDROGEN_EXCEPTION, prior+row)
            and (bare_weight or (r'g_i' in row and '能级上原子数正比于' in row)
                 or r'能级占据数正比于玻尔兹曼因子，同一能级上的公共因子 \(A\) 相消' in row)
            and after.startswith(r'\[\frac{n_2}{n_1}=\frac{Ae^{-E_2/')
            and r'}{Ae^{-E_1/' in after and r'=e^{(E_1-E_2)/' in after
            and not re.search(r'g_[12]',after)):
        if bare_weight:
            # Verify the full single-state Boltzmann quotient before changing
            # what the symbols mean. A weighted population is a different case.
            formula = after.split(r'\]', 1)[0].replace(r'k_{\mathrmB}', 'k_B')
            if not re.fullmatch(
                    r'\\\[\\frac\{n_2\}\{n_1\}=\\frac\{Ae\^\{-E_2/\((?P<kt>k(?:_B)?T)\)\}\}'
                    r'\{Ae\^\{-E_1/\((?P=kt)\)\}\}=e\^\{\(E_1-E_2\)/\((?P=kt)\)\}[.,]?', formula):
                return row
            row = re.sub(r'(?:处于|具有)能量.*?，(?:于是|故|因此)', lambda _:
                         r'能级上原子数正比于 \(g_i e^{-E_i/(k_{\mathrm B}T)}\)，故',row)
        row = row.replace(r'能级占据数正比于玻尔兹曼因子，同一能级上的公共因子 \(A\) 相消',
                          r'能级上原子数正比于 \(g_i e^{-E_i/(k_{\mathrm B}T)}\)，故')
        row = re.sub(r'(能级上原子数正比于[^，。]+)，故',lambda m:m[1]+
                     r'，其中 \(g_i\) 是简并度。下文 \(n_2/n_1\) 先按课堂简化，比较两个指定态的平均占据数。'
                     r'若统计整个能级，未分裂的氢原子能级满足 \(g_n\propto n^2\)，'
                     r'故两个能级的原子总数之比为 \(4n_2/n_1\)。单态之比为',row)
    return row


def _jump_model(tex, fuse):
    """Disambiguate the threshold fraction from a directional jump model."""
    if not all(term in tex for term in ("杂质原子", "E_A", "势垒", "尝试")):
        return tex
    # Require the probability, direction constraint and rate on one original
    # slide. ASR fragments and similar expressions elsewhere are insufficient.
    slides = {}
    sections = fuse.get("sections")
    if not isinstance(sections, list):
        return tex
    for section in sections:
        if not isinstance(section,dict) or not isinstance(section.get("blocks"),list):
            continue
        for b in section["blocks"]:
            if isinstance(b,dict) and b.get("board") and str(b.get("src")).startswith("ocr:"):
                slides.setdefault(b["board"], []).append(str(b.get("text","")))
    def norm(text):
        return re.sub(r"\s+|\\(?:left|right|!|,)|\$","",text).replace(r"k_{\mathrmB}","k").replace("k_B","k")
    factor = r"A\exp(-\frac{E_A}{kT})"
    # OCR 有时给下标和指数中的整个分数套一对冗余花括号。
    def slide_math(text):
        return (norm(text).replace('_{o}', '_o').replace('_{0}', '_0')
                .replace('E_{A}', 'E_A').replace(r'{\frac{E_A}{kT}}', r'\frac{E_A}{kT}'))
    sources = [slide_math(" ".join(rows)) for rows in slides.values()]
    if not any("Probability(E>E_A)="+factor in body and "attemptsalongAB" in body
               and re.search(r"=f_[o0]"+re.escape(factor),body) for body in sources):
        return tex
    rows = tex.splitlines(True)
    for i, row in enumerate(rows):
        if re.search(r"是否|错误|反例|假如|[？?%“”]",row):
            continue
        window = "".join(rows[i:i+11])
        if '并非单次尝试的越垒概率' in row:
            before = norm(''.join(rows[max(0,i-9):i]))
            rate = norm(window)
            if (r'P(E>E_A)=' in before and r'\frac{\int_{E_A}^{\infty}n_EdE}{N}='+factor in before
                    and r'沿\(AB\)方向的尝试频率' in rate
                    and r'\timesP(E>E_A)=f_0'+factor in rate
                    and not re.search(r'反例|误区|错误|\?|？|\\(?:sub)*section', rate.split('=f_0'+factor)[0])):
                row = row.replace(r'其中 \(A\) 为比例常数。',
                                  r'这里 \(A\) 为从尾积分中提出指数项后余下的前因子，可随温度和势垒变化。')
                row = row.replace('该式给出能量超过势垒的杂质原子所占比例，并非单次尝试的越垒概率。',
                                  r'该式给出能量超过势垒的原子比例。若沿 \(AB\) 方向的尝试按平衡分布取样，且能量达标即成功，则可用该比例近似单次成功概率。')
        if "按玻尔兹曼分布，该比例为" in row:
            before = norm("".join(rows[max(0,i-6):i]))
            rate = "="+r"f_0"+factor
            if (r"\frac{\int_{E_A}^{\infty}n_EdE}{N}" in before and "杂质原子" in before
                    and "P(E>E_A)="+factor in norm(window) and rate in norm(window)
                    and r"其中 \(A\) 为与能量分布归一化有关的常数。" in window
                    and not re.search(r"错误|反例|误区|[？?%“”]|\\(?:sub)*section",window)):
                row = row.replace("按玻尔兹曼分布，该比例为",
                                  "按热激活模型，提取玻尔兹曼因子后将该比例写为")
                for j in range(i+1,min(i+11,len(rows))):
                    rows[j] = rows[j].replace(r"其中 \(A\) 为与能量分布归一化有关的常数。",
                        r"前因子 \(A\) 由能量分布的尾积分决定，可随温度和势垒变化。"
                        r"若态密度在整个 \(0\le E<\infty\) 上恒定，则归一化后 \(A=1\)。").replace(
                        "则跳跃频率为尝试频率与每次尝试成功概率之积",
                        "若将沿该方向且能量超过势垒的尝试视为成功，则跳跃频率为")
        if "晶格示意" in row and "图中依次给出" in row:
            labels = re.findall(r"\\quad PPT：([^\n]+?)\\tstamp", "".join(rows[i+1:i+24]))
            if len(labels)>=3 and all("晶格" in c for c in labels[:3]):
                positions = [re.findall(r"\$(A\^\*|A|B)\$",c) for c in labels[:3]]
                if (all(len(c)==1 for c in positions) and sorted(c[0] for c in positions)==["A","A^*","B"]
                        and re.findall(r"\\\((A\^\*|A|B)\\\)",row.split("图中依次给出")[-1])==["A","A^*","B"]):
                    row = re.sub(r"图中依次给出([^{}。\n]+?)\s*的晶格示意。}", r"按图中标注，跃迁依次经过\1。}", row)
        if "="+factor in norm(window) and r"\int_{E_A}^{\infty}n_E" in norm(window):
            row = row.replace(r"能量大于 \(E_A\) 的杂质原子所占比例为",
                              r"能量大于 \(E_A\) 的杂质原子所占比例由尾积分给出。热激活模型将它写成指数因子与前因子 \(A\) 的乘积，\(A\) 可随温度和势垒变化，即")
            row = row.replace("前已由能量分布得到越过势垒的概率","前已由能量分布得到能量超过势垒的概率")
        if ("必要条件而非充分条件" in row and "阿伦尼乌斯" in row and
                "="+factor in norm("".join(rows[max(0,i-8):i]))):
            row = row.replace("该比例是能量超过势垒的原子所占比例，是越过势垒的必要条件而非充分条件",
                              "能量超过势垒只是跃迁的必要条件。上述比例表示满足能量条件的原子占比")
        if (r"沿 \(AB\) 方向尝试" in row and "="+r"f_0"+factor in norm(window)):
            row = row.replace(r"每次尝试成功的概率为 \(P(E>E_A)\)",
                              r"若把沿该方向且能量达标的尝试视为成功，则单次成功概率近似为 \(P(E>E_A)\)")
        rows[i] = row
    return "".join(rows)


_MAXWELL = re.compile(
    r'f\(v\)=4\\pi\(\\frac\{m_0\}\{2\\pikT\}\)\^\{3/2\}'
    r'(?P<front>v\^2)?(?:e\^\{-\\frac\{m_0v\^2\}\{2kT\}\}|\\exp\(-\\frac\{m_0v\^2\}\{2kT\}\))'
    r'(?(front)|v\^2)(?=[.,，。]|\\\]|$)')
_MASS_TERM = re.compile(
    r'(\\[dt]?frac\s*\{\s*)m(?=\s*(?:v\s*\^\s*2\s*)?\}\s*\{\s*2\s*(?:\\pi\s*)?k(?:_B|_\{B\})?\s*T\s*\})')


def _speed_compact(text):
    value = re.sub(r'\\(?:left|right|[,!;])|\s+', '', text)
    return (value.replace(r'\dfrac', r'\frac').replace(r'\tfrac', r'\frac')
            .replace(r'\frac{3}{2}', '3/2').replace(r'^{\infty}', r'^\infty')
            .replace(r'k_{B}', 'k').replace('k_B', 'k').replace('m_{0}', 'm_0'))


def _shell_measure(tex):
    """Keep a single interpretation throughout the isotropic velocity-to-speed derivation."""
    parts = re.split(r'(?m)(?=^\\(?:sub)*section\*?\{)',tex)
    for idx, part in enumerate(parts):
        if ('速度矢量' not in part or '球壳' not in part or '速度空间' not in part
                or '速率' not in part or _CAUTION.search(part)
                or re.search(r'各向异性|非各向同性|并非|反驳|不正确|(?:^|\n)\\verb',part)):
            continue
        expr = _speed_compact(part).replace(r'\mathrmd','d')
        if not all(x in expr for x in (r'4\piv^2dv', r'v^2=v_x^2+v_y^2+v_z^2',
                                        r'f(v)\propto4\piv^2e^{-\frac{mv^2}{2kT}}')):
            continue
        part = part.replace(r'\text{分子具有速度 }\vec v\text{ 的概率}',
                            r'\text{速度 }\vec v\text{ 处的概率密度}')
        part = part.replace(r'“分子具有速度 \(\vec v\) 的概率”乘以“一个速率 \(v\) 的值对应多少个速度矢量 \(\vec v\)”',
                            r'速度概率密度与半径为 \(v\) 的球面面积的乘积')
        part = part.replace(r'\text{一个速率 }v\text{ 的值对应多少个速度矢量 }\vec v',
                            r'\text{半径为 }v\text{ 的球面面积}')
        parts[idx] = part.replace('故一个速率值对应的速度矢量数正比于',
                                  '故各向同性时对速度方向积分产生的几何因子为').replace(
                                      '这一对应关系称为简并：', '这个几何因子描述了方向简并：')
    return ''.join(parts)


def _speed_checks(tex):
    """Use the stated Maxwell distribution, never a global m substitution."""
    if '速率' not in tex:
        return tex
    lines = tex.splitlines(True)
    proof = 0
    start = 0
    for i, row in enumerate(lines):
        if re.match(r'\s*\\(?:sub)*section\*?\{', row):
            start = i
            if re.match(r'\s*\\section\*?\{', row):
                proof = i
        if r'v_p^{-3}' in row and 'f(v)' in row:
            # With z=v/v_p, the dimensional factor is 1/v_p for z², but
            # 1/v_p³ for v². Require both forms and the local normalization.
            left = ''.join(lines[max(start, i-17):i])
            local = left[left.rfind('麦克斯韦'):] if '麦克斯韦' in left else left
            context = _speed_compact(local)
            equation = _speed_compact(''.join(lines[i:i+6])).partition(r'\]')[0].rstrip('.,')
            factor = r'\frac{4}{\sqrt{\pi}}v_p^{-3}'
            expected = rf'f(v)={factor}(\frac{{v}}{{v_p}})^2e^{{-(v/v_p)^2}}={factor}v^2e^{{-(v/v_p)^2}}'
            if (equation == expected and _MAXWELL.search(context)
                    and r'v_p=\sqrt{\frac{2kT}{m_0}}' in context
                    and r'\frac{m_0}{2kT}=\frac{1}{v_p^2}' in context
                    and not _CAUTION.search(local+row)
                    and not re.search(r'[%“”]|\\verb|错误|反例|不成立|有误|判断',left+''.join(lines[i:i+6]))):
                lines[i] = row.replace(r'v_p^{-3}',r'v_p^{-1}',1)
            continue
        if not any(word in row for word in ('只有区间', '只有速率区间', '峰值必然', '峰值一定', '归一')):
            continue
        prior = ''.join(lines[max(start, i-14):i])
        if (_CAUTION.search(prior + row) or re.search(r'[“”「」%]|\\verb\b|并非|不是|误以为', row)):
            continue
        if '非零概率' in row and '速率' in row and '概率密度' in prior + row:
            row = re.sub(r'(概率为零[^。；]{0,40}；)只有(?:速率)?区间才有非零概率(?=。)',
                         r'\1区间概率由密度在该区间上的积分给出', row)
            lines[i] = row
        if '归一' not in row:
            continue
        if '峰值' in row and '温度升高' in prior + row and '速率' in prior + row:
            near = ''.join(lines[max(proof, i-30):i+16])
            near = near.partition('\n\\section{')[0]
            if _MAXWELL.search(_speed_compact(near)) and not re.search(r'混合|质量变化|非麦克斯韦|反例|错误|%', near):
                lines[i] = re.sub(r'由于分布函数满足归一化条件([^。；]{0,100}?)，'
                                  r'(?:分布|曲线)变宽时峰值(?:必然|一定)降低',
                                  r'分布函数满足归一化条件\1。同种气体的麦克斯韦速率分布可写为'
                                  r' \\(f_T(v)=T^{-1/2}g(v/\\sqrt{T})\\)，其中 \\(g\\) 与温度无关，'
                                  r'故宽度正比于 \\(\\sqrt{T}\\)，峰高反比于 \\(\\sqrt{T}\\)',
                                  row)
        if '速率' not in row or '验证' not in row or r'\subsection{' in row:
            continue
        # A normalization proof must reproduce the same mass in its prefactor,
        # exponent, substitution and final Gaussian integral.
        evidence = ''.join(line for line in lines[proof:i] if '%' not in line)
        source = _MAXWELL.search(_speed_compact(evidence))
        if not source:
            continue
        if not re.search(r'(?<![a-zA-Z_])m=Nm_0\b', _speed_compact(''.join(s for s in lines[:i] if '%' not in s))):
            continue
        stop = None
        for j in range(i+1, min(i+48, len(lines))):
            if re.match(r'\s*\\(?:sub)*section\*?\{', lines[j]):
                break
            if re.search(r'=\s*1\s*[.,。]?\s*(?:\\\])?\s*$', lines[j]):
                stop = j + 1
                break
        if not stop:
            continue
        block = ''.join(lines[i:stop])
        if (_CAUTION.search(block) or '%' in block or
                re.search(r'\\\(m\\\)|\\\(m=|另设|改记|记作|约定|令\s*m',
                          _speed_compact(evidence)[source.end():] + block)):
            continue
        expr = _speed_compact(block)
        if (r'\int_0^\inftyf(v)' not in expr or r'4\pi(\frac{m}{2\pikT})^{3/2}' not in expr
                or r'v^2e^{-\frac{mv^2}{2kT}}' not in expr):
            continue
        fixed = _MASS_TERM.sub(r'\g<1>m_0', block)
        # Decline a partial substitution if a bare mass remains elsewhere.
        if not re.search(r'(?<![A-Za-z\\])m(?![A-Za-z_])', fixed):
            lines[i:stop] = fixed.splitlines(True)
    return ''.join(lines)


def _hydrogen_recap(tex):
    """单态比和能级总数比必须分开，跨章节重复推导同样保留此条件。"""
    if '氢原子' not in tex or '第一激发态' not in tex:
        return tex
    parts = re.split(r'(?m)(?=^\\(?:sub)*section\*?\{)',tex)
    for i,unit in enumerate(parts):
        previous = ''.join(parts[:i])[-4500:]
        context = unit if '氢原子' in unit else previous+unit
        if ('氢原子' not in context or '第一激发态' not in unit or '基态' not in unit
                or re.search('外场|电场|磁场|塞曼|斯塔克|精细结构|忽略自旋|反例|错误|辨析|单态比较|忽略简并',context)
                or '简并度' in unit or 'g_2' in unit or 'g_1' in unit):
            continue
        math = re.sub(r'\s+', '', unit).replace(r'k_{\mathrmB}', 'k_B')
        math = math.replace(r'e^{-\frac{10.2}{1.72}}', r'e^{-10.2/1.72}').replace(
            r'e^{\frac{E_1-E_2}{k_BT}}', r'e^{(E_1-E_2)/(k_BT)}')
        if not all(term in math for term in (r'E_1=-13.6', r'-3.40', r'T=300',r'T=20000',
                       r'e^{-10.2/1.72}\approx0.003',r'e^{(E_1-E_2)/(k_BT)}', r'\frac{n_2}{n_1}')):
            continue
        intro = re.findall('由能级比公式|两能级的?[粒原]子数之比为',unit)
        ending = re.findall('该比值约为千分之三。|第一激发态与基态的原子数之比约为千分之三。|(?:即高温下第一激发态与基态的粒子数之比约为千分之三，)?高温下第一激发态的占据概率才显著增大。',unit)
        spectrum = r'E_n\s*=\s*-\\frac\{13\.6\}\{n\^2\}'
        if (len(intro)!=1 or len(ending)!=1 or unit.index(intro[0])>unit.index(ending[0])
                or not (re.search(spectrum,context) or
                        ('氢原子' in unit and re.search(spectrum,previous)
                         and not re.search('外场|电场|磁场|塞曼|斯塔克|精细结构|忽略简并',previous[previous.rfind('氢原子'):])))):
            continue
        unit = unit.replace(intro[0],r'先比较两个指定量子态的平均占据数 \(n_2,n_1\)。未分裂的氢原子能级简并度 \(g_n\propto n^2\)，故能级总占据数比 \(N_2/N_1=4n_2/n_1\)。单态比为')
        unit = unit.replace(ending[0],r'单态比约为千分之三，能级总占据数比 \(N_2/N_1=4e^{-10.2/1.72}\approx0.011\)。')
        unit = re.sub('下(?:基本上所有原子都|几乎全部原子)处于基态，第一激发态(?:并非严格没有，但概率极小|的占据概率极小但不严格为零)。',
                      '下，能级总占据数比仍极小但不为零。',unit)
        unit = unit.replace('只有在高温下才有足够的概率占据激发态能级，否则原子基本停留在基态；','升温使第一激发态相对基态的占据数增大；')
        parts[i]=unit
    return ''.join(parts)


_FLUX_UNIT = r"\,\mathrm{W/m^2}"
_FLUX = re.escape(_FLUX_UNIT)
_SOLAR_BALANCE = re.compile(
    r"太阳辐射热流密度约 \\\((?P<sun>10\^[1-5]|\d{1,6})"+_FLUX+r"\\\)"
    r"(?P<context>[^{}。]{0,35}(?:\\\(10\^[1-5]"+_FLUX+r"\\\))?[，；])"
    r"若表面能反射 \\\((?P<rate>\d{1,2}(?:\.\d{1,3})?)\\%\\\) 的太阳光，"
    r"则吸收约 \\\((?P<heat>\d+(?:\.\d+)?)"+_FLUX+r"\\\)，"
    r"而向外辐射约 \\\((?P<out>\d+(?:\.\d+)?)"+_FLUX+r"\\\)，"
    r"净向外辐射制冷约 \\\((?P<net>\d+(?:\.\d+)?)"+_FLUX+r"\\\)。")


def _solar_balance(m):
    from decimal import Decimal
    incoming = Decimal(10**int(m['sun'][3:]) if '^' in m['sun'] else m['sun'])
    fraction = Decimal(m['rate'])/100
    heat = incoming*(1-fraction)
    net = Decimal(m['out'])-heat
    # A rounded estimate or a different heat budget is not enough evidence.
    if (net <= 0 or heat <= 0 or Decimal(m['heat'])+Decimal(m['net']) != Decimal(m['out'])
            or abs(heat-Decimal(m['heat'])) < max(Decimal("0.1"), heat/10)):
        return m[0]
    fmt = lambda x: format(x.normalize(),'f')
    return (m[0].split('则吸收约')[0] + '忽略透射和其他换热，按所给反射率复算，'
            + rf"吸收约 \({m['sun']}(1-{fmt(fraction)})={fmt(heat)}{_FLUX_UNIT}\)，"
            + rf"净向外辐射约 \({m['out']}-{fmt(heat)}={fmt(net)}{_FLUX_UNIT}\)。")


def _single_excitation(row, section):
    """Disambiguate the total from a one-particle level only with a counting witness."""
    lead = re.search(r'仍以\s*\\\(([2-9]|\d{2})\\\)\s*个粒子分布在\s*\\\((\d+E)\\\)\s*能级为例。', row)
    if not lead:
        return row
    n, energy = lead.groups()
    compact = re.sub(r'\\[()]|\s', '', section)
    totals = re.findall(r'总能量(?:固定)?(?:为|是|=)(\d+E)(?=[，。、；]|$)', compact)
    if (set(totals) != {energy} or not re.search(r'从0E到'+energy+r'(?![a-zA-Z])', compact) or '可分辨' not in compact
            or not re.search(rf'(?<!\d){n}个(?:可分辨)?粒子',compact)):
        return row
    witness = re.sub(r'\\[()]|\s', '', row[lead.end():]).split('。')[0]
    if not re.search(rf'(?:某一|一)个粒子放到{energy}能级上有{n}种选择', witness):
        return row
    return (row[:lead.start()] + rf'仍以 \({n}\) 个粒子总能量为 \({energy}\) 的情形为例，'
            rf'考虑一个粒子处于 \({energy}\) 能级、其余粒子处于零能级的方案。' + row[lead.end():])


def _board_entropy(unit, flat):
    """Infer a two-region board only from the full board AND both exact counts."""
    import math
    if ('不可分辨' not in unit or '总熵' not in unit or '初始时全部' not in unit
            or re.search(r'可重叠|多占|允许重复|熵取最大|总熵先|\\binom', unit)):
        return unit
    pair = re.findall(r'W_\{\\mathrm(?:I|\{II\})\}=\\frac\{(\d{1,6})\\times(\d{1,6})\}\{2\}',flat)
    if len(pair) != 2 or any(int(a)-1 != int(b) for a,b in pair):
        return unit
    a,b = (int(pair[i][0]) for i in range(2))
    if not (2 < a < b and b >= 2*a and
            rf'中间区域\({a}\)个格点，外围区域\({b}\)个格点。有\({a}\)个不可分辨的棋子' in flat
            and rf'\({a+b}\)个格点' in flat):
        return unit
    peak, tie = divmod((a+1)*(b+1),a+b+2)
    if not tie or not 2 < peak < a:
        return unit
    anchor = r'除以 \(2\) 是消除两个棋子先后顺序造成的重复计数。'
    before, sep, after = unit.partition(anchor)
    if not sep or re.search(r'\\ln|总熵|S\s*=',after) or '总熵' not in before:
        return unit
    x,y = math.comb(a,2),math.comb(b,2)
    return (before + anchor + rf'此时 \(S=k\ln({x}\times {y})\approx {math.log(x*y):.2f}k\)。'
            rf'每格至多一枚，移出 \(m\) 枚时 \(W(m)=\binom{{{a}}}{{m}}\binom{{{b}}}{{m}}\)。'
            rf'相邻比 \(W(m+1)/W(m)=({a}-m)({b}-m)/(m+1)^2\) 由大于一变为小于一，'
            rf'故总熵在 \(m={peak}\) 时最大，两区占据率近似相等；继续强制移出则总熵下降。'
            + after.replace('空心正方形图案','棋子分布示意图'))


def _counting_limits(unit):
    if not any(key in unit for key in ('棋子','偏离','硬币')):
        return unit
    if re.search(r'反例|错误|辨析|判断正误|\\begin\{(?:quote|verbatim|lstlisting)\}',unit):
        return unit
    flat = re.sub(r'\s+','',unit)
    if '棋子' in unit:
        unit = _board_entropy(unit,flat)
    if ('硬币' in unit and r'W=\frac{N!}{N_1!(N-N_1)!}' in flat
            and r'\lnW_{\max}\approx' in flat and r'\sqrt' not in flat
            and r'\frac12\ln(2\pin)' in flat):
        unit = unit.replace(r'故 \(W_{\max}\approx e^{N\ln 2}\)。',
                            r'故按指数阶有 \(W_{\max}\approx e^{N\ln 2}\)。保留斯特林对数修正，'
                            r'偶数 \(N\) 时 \(W_{\max}\sim 2^N\sqrt{2/(\pi N)}\)；'
                            r'奇数时，最接近 \(N/2\) 的两个整数并列最大。')
    if (all(key in flat for key in (
            r'n_i=n_{i0}(1+\delta_i)',r'|\delta_i|\ll1',r'\sum_in_{i0}\delta_i=0',
            r'\sum_i\varepsilon_in_{i0}\delta_i=0',r'MB分布',r'\ln\dfrac{W}{W_0}',
            r'N=10^{23}',r'\overline{|\delta|}=10^{-10}',r'\frac{W}{W_0}\sime^{-1000}'))
            and '均方' not in unit and r'\delta_i^2' not in unit):
        anchor = '（留作思考题）。'
        if unit.count(anchor)==1 and '将上述展开代入可得' in unit:
            unit = unit.replace(anchor, anchor +
                r'按单态计数且各占据数很大时，\(\ln n_{i0}=a-b\varepsilon_i\)，'
                r'故由两个约束得 \(\sum_i n_{i0}\delta_i\ln n_{i0}=0\)。'
                r'用斯特林主项并展开至二阶，'
                r'\(\ln(W/W_0)\simeq-\sum_i n_{i0}(1+\delta_i)\ln(1+\delta_i)'
                r'\simeq-\frac12\sum_i n_{i0}\delta_i^2\)。')
            unit = unit.replace('将上述展开代入可得',
                r'若按占据数加权，均方偏差不小于平均绝对偏差的平方，故二阶估计的指数至多为'
                r' \(-500\)。仅凭平均绝对偏差不能唯一确定比值。若另取加权均方偏差'
                r' \(2\times10^{-20}\)，则课堂示例的相对权重为')
            unit = unit.replace('其概率小到几乎不可能出现','该分布相对最概然分布的权重极小')
    return unit


def repair(tex, lecture=None):
    if "微观态" in tex and "分拆" in tex:
        tex = re.sub("程序插槽(?:中|给出)的(?=分拆表|精确概率表)", "", tex)
    tex = ''.join(_counting_limits(s) for s in re.split(r'(?m)(?=^\\(?:sub)*section\*?\{)',tex))
    tex = _shell_measure(_hydrogen_recap(tex))
    rows = tex.splitlines(True)
    for i, row in enumerate(rows):
        if not row.strip() or row.lstrip().startswith('%'):
            continue
        prior = ''.join(rows[max(0,i-21):i]).rsplit(r'\section{',1)[-1]
        following = ''.join(rows[i+1:i+7])
        if re.search('错误|误以为|反例|辨析|不成立|判断正误|是否|[？?]',row):
            continue
        scope = prior[-160:].rsplit(r'\subsection{',1)[-1] + row
        if not re.search(r'误区|反驳|并非|错误|判断|反例|辨析|[「“”」]|(?<!\\)%|\\begin\{(?:quote|verbatim|lstlisting)\}',scope):
            # Heat equivalents in J per small calorie (including historical
            # determinations). Do not touch nutritional Calories, kJ or quoted
            # counterexamples. Keep the source's precision and TeX spacing.
            if "Cal" in row and "热功当量" in row and not re.search("千卡|大卡|食物|营养|kcal|kJ",row):
                row = re.sub(
                    r'(\\\(\s*1\s*(?:\\[ ,;])?\s*(?:\\(?:mathrm|text)\{)?)Cal'
                    r'(?=\}?\s*=\s*[34]\.\d+\s*(?:\\[ ,;])?\s*(?:\\(?:mathrm|text)\{J\}|J)\s*\\\))',
                    r'\g<1>cal', row)
            if '最概然分布' in row and '微观态' in row and '粒子数' in row:
                row = re.sub(r'其他分布(?:的情况)?可以忽略不计(?=。)',
                             '远离峰值的宏观占据比例可忽略，峰值附近仍有许多分布贡献',row)
            if '热平衡' in prior and r'\frac{1}{T}=\frac{dS}{dE}' in prior[-220:]:
                row = re.sub(r'热量从高温(?:物体)?流向低温(?:物体)?，故定义成\s*\\\(1/T\\\)\s*的形式。',
                             lambda _:r'正温下热量自发地从高温流向低温，与熵斜率随温度降低而增大一致。'
                                      r'倒数关系来自固定体积、粒子数时的热力学关系 \(dE=T\,dS\)。', row)
            if "统计" in row and "掷骰子" in row and not re.search(
                    "奇偶|有色|两面骰|特殊|标有|涂色|不均匀|硬币",scope):
                row = re.sub(r"例如掷骰子，掷一次结果不确定，掷[^。{}]{1,25}后，正面与反面出现的比例趋于二分之一。",
                             "例如独立重复投掷公平六面骰子，单次点数不确定，奇数和偶数出现的频率都趋于二分之一。", row)
            if "强度量" in row:
                row = row.replace("在热力学极限前提下，物理量仅有两种：广延量与强度量",
                                  "在热力学极限下，常用体相量按尺度性质分为广延量与强度量")
            if "过程量" in row and "状态量" in row:
                row = row.replace("不同的过程曲线对应不同的过程量",
                                  "同一始末态间沿不同路径，功或热量可以不同")
            if "压缩" in row and "准静态" in row:
                row = row.replace(r"压缩时移动的是面积 \(S\)",r"压缩时移动的是截面积为 \(S\) 的活塞")
                row = row.replace(r"以气体从体积 \(V_1\) 到 \(V_2\) 的压缩为例。",
                                  r"另设 \(V_2<V_1\)，以气体从体积 \(V_1\) 压缩到 \(V_2\) 为例。")
            if '熵增加原理' in row:
                row = row.replace('在绝热或孤立系统中发生的变化永远不会导致熵的减少',
                                  '绝热封闭系统（包括孤立系统）的熵不会减少')
            if '合并后仍为' in row and '强度量' in prior and '合并' in prior:
                row = re.sub(r'^(?P<x>[pT])\+(?P=x)\\neq\s*2(?P=x)\\text\{（合并后仍为 \}(?P=x)\\text\{）\}',
                             lambda m: m['x']+r'_{\text{合并后}}='+m['x'], row)
            if ('太阳辐射热流密度' in row and '净向外辐射' in row
                    and not re.search('透射|半透明|透明体|误差分析',prior[-200:]+row)):
                row = _SOLAR_BALANCE.sub(_solar_balance, row)
        if not re.search(r'误区|反驳|并非|错误|判断|反例|辨析|[「“”」%]|\\begin\{(?:quote|verbatim|lstlisting)\}',prior[-160:]+row):
            if '仍以' in row and '个粒子分布在' in row and r'\section{' not in row:
                section = ''.join(rows[max(0,i-160):i]).rsplit(r'\section{', 1)[-1]
                row = _single_excitation(row, section)
            if ('势能项不可忽略' in row and '动能和势能' in row
                    and re.search(r'e\^\{-E_i/\(k_?BT\)\}', prior[-350:])):
                row = re.sub(r'存在(?:电场或重力场|重力场或电场)时，势能项不可忽略。',
                             '比较不同位置的平衡分布时须考虑势能差；在给定位置，'
                             '只依赖位置的势能因子在速度分布归一化时抵消。', row)
            if '重力场' in row and '等温大气' in row and '分子数密度' in row:
                row = row.replace('，动能一定，只需考虑重力势能的变化',
                                  '，各高度分子的平动动能分布相同，比较密度时只需考虑重力势能的变化')
            if '粒子数' in row and '涨落' in row and '微观状态数' in prior:
                row = re.sub(r'最概然分布的概率接近于一，其他分布的概率可以忽略',
                             '宏观占据比例集中在最概然值附近，远离峰值的概率可以忽略；单个占据方案的概率未必接近一',row)
            if ('平衡态' in row and re.search('玻尔兹曼(?:概率)?因子',prior)
                    and 'propto' in following):
                if (r'P\propto\overlinen\proptoe^{-\frac{E}{kT}}' in re.sub(r'\s+','',following)
                        and '任何系统的微观粒子按状态' in row and '单态权重' in following):
                    row = row.replace('任何系统的微观粒子按状态',
                                      r'对服从经典玻尔兹曼统计的粒子，单态平均占据数为 \(\overline n\)，'
                                      r'从固定的 \(N\) 个粒子中随机取一个，其处于该态的概率为 \(P=\overline n/N\)。按状态')

                row = row.replace('任何系统的微观粒子按状态', '服从经典玻尔兹曼统计的粒子按单粒子态')
        if ('概率总和' in row and not re.search(r'互斥|完备|划分|辨析|反例|判断|错误', prior[-260:]+row)
                and not re.search(r'[“”「」%]', row)):
            equation = re.sub(r'\s+', '', following).replace('_{i}', '_i')
            if re.match(r'\\\[\\sum_iP\(A_i\)=(?:\\frac\{\\sum_iN_\{A_?i\}\}\{N\}=)?1[.,，。]?\\\]', equation):
                row = re.sub(r'^(\s*\\item\s*)(?:各种|所有)可能(?:发生)?的事件的概率总和等于(?=\s*\\\(1\\\))',
                             r'\1对两两互斥且覆盖所有可能结果的事件组，各事件的概率总和等于', row)
        if "最概然分布" in row and "变窄" in row and "比较" in row and "归一" not in row:
            row = re.sub(r"(?:两|三|多)条曲线峰值高度不同，随", "比较相对宽度时可先把各曲线峰值归一，随", row)
        if "杂质原子" in prior and r"\int_{E_A}^{\infty}g(E)" in prior[-160:] and row.startswith(r"=A\exp"):
            row = row.replace(r"=A\exp",r"\approx A\exp",1).replace(
                r"\text{（经典极限下）}",r"\text{（热激活近似，}A=A(T)\text{）}")
        if "量子效应" in row and "稀薄条件" in row:
            row = re.sub(r"高压或强关联气体不满足稀薄条件，MB 分布不适用。",
                         "高压时须重算简并参数；强关联时还须检验理想气体近似。",row)
        if (r"\frac{p_x^2}{2m}" in row and "热运动" in prior[-220:] and "理想气体" in prior[-220:] and
                r"\frac12 k_" in row and r"\sqrt{mk_" in following):
            row = row.replace(r"\frac{p_x^2}{2m}=E_k=",r"\frac{\langle p_x^2\rangle}{2m}=")
        if row.strip().startswith(r"\lambda=\frac{h}{p_x},") and r"\frac{p_x^2}{2m}=\frac12 k_" in row and "气体" in prior:
            row = row.replace(r"\frac{h}{p_x}", r"\frac{h}{|\vec p|}").replace(
                r"\frac{p_x^2}",r"\frac{\langle p_x^2\rangle}")
        if (r"\ln W_{\max}" in prior and r"N_1=N/2" in prior
                and row.strip()==r"W_{\max}\approx e^{N\ln2}."):
            row = row.replace(r"W_{\max}\approx e^{N\ln2}.",
                              r"W_{\max}=e^{N\ln2+o(N)}\qquad\text{（仅保留指数主项）}.")
        if (r"\ge" in prior[-230:] and r"\overline{|\delta|}" in prior[-230:]
                and r"\delta^2" in prior[-230:] and row.startswith(r"\frac{W}{W_0}\sim e^{-")):
            row = row.replace(r"\sim e^{-",r"\lesssim e^{-",1)
        if ("空心正方形图案" in row and r"\textbf{图 " in row
                and re.search(r"取出两个.{0,20}棋子.{0,55}格点", "".join(rows[max(0,i-36):i]).rsplit(r"\subsection{",1)[-1])):
            row = row.replace("空心正方形图案", "棋子分布示意图")
        if "棋子" in row and "总熵先增加" in row and "占据率" not in row:
            row = row.replace("总熵先增加，最后略有降低。","总熵先增加，最后略有降低。对等价格点，最概然分布对应两区占据率近似相同。")
        if '均分定理' in row and _SCOPE.fullmatch(row):
            local = prior.rsplit(r'\subsection{', 1)[-1]
            if not _CAUTION.search(local + following[:100]):
                row = _SCOPE.sub(lambda m: m['prefix'] + _CORRECT_SCOPE + m['suffix'], row)
        if (r'\sum_i P(A_i)=1' in following and r'\sum_i N_{Ai}' in following
                and '概率满足}' in row and not re.search('完备|互斥|划分',prior+row)):
            row = row.replace('概率满足}',r'设 \(A_i\) 两两互斥且覆盖所有可能结果，则概率满足}')
        if ('近似服从正态分布' in row and '独立' in row
                and not re.search(r'方差|误认为|反例|[“”「」%]|不正确', prior[-100:]+row+following[:45])):
            row = re.sub(_STATEMENT + r'大量(?:相互独立且有相同分布|独立同分布)的随机变量(?:的累积|之和)也?近似服从正态分布',
                         '独立同分布且方差有限、非零时，大量随机变量之和近似服从正态分布',row)
        # TeX can wrap one product across lines. Stop at a blank line, a
        # new display, another equality, or an intervening prose statement.
        if "propto" in row or "成正比" in row:
            local = prior.rsplit(r"\subsection{",1)[-1]
            formula = re.sub(r"\\[,!;]|[ \t]", "", local)
            supported = re.search(
                r"f\(v\)=4\\pi(?:[^=\\\n。$%]|\\[^\[\]]){0,140}?\n?"
                r"e\^\{-\\frac\{m_0v\^2\}\{2kT\}\}v\^2(?=[.,，。\n]|\\\]|$)", formula)
            if ((supported or _MAXWELL.search(_speed_compact(local)))
                    and not _CAUTION.search(local)
                    and not re.search(r"错误|反例|并非|不是|不与|不成|[「“”」%]",(row + following[:70]).replace('“最概然”','最概然'))):
                row = re.sub(r'\\\(f\(v\)\\propto\s*v\^2\\\)\s*且\s*\\\(f\(v\)\\propto\s*e\^\{-v\^2\}\\\)',
                             lambda _:r'\(f(v)\propto v^2 e^{-m_0v^2/(2kT)}\)',row)
                row = re.sub(r'\\\(f\(v\)\\\)\s*与\s*\\\(v\^2\\\)\s*成正比[，,]\s*(?:同时|又)?与\s*'
                             r'\\\(e\^\{-v\^2\}\\\)\s*成正比',
                             lambda _:r'\(f(v)\) 与 \(v^2\) 和 \(e^{-m_0v^2/(2kT)}\) 的乘积成正比',row)
        if "微观态" in prior and "最概然分布" in row:
            row = re.sub(r"最概然分布（宏观态数(?:目)?最多的分布）",
                         "最概然分布（对应微观态数最多的分布）", row)
        if "概率" in row and "占据" in row:
            match = re.search(r'(?<![A-Za-z_])(P(?:_i)?)=\\frac\{\\overline\{n_i\}\}\{N\}',
                              re.sub(r'\s+', '', prior[-220:]))
            if match and "粒子" in row:
                row = re.sub(r'\\\(' + re.escape(match[1]) +
                             r'\\\) 表示[^{}。]{1,60}粒子的概率，也可理解为[^{}。]{1,50}被粒子(?:（分子）)?占据或填充的概率。',
                             lambda _: rf'\({match[1]}\) 是随机选取的粒子处于指定状态的概率，并非该状态至少有一个粒子的概率。', row)
        if (r'P_i=\frac{\overline{n_i}}{N}' in prior[-220:] and '概率' in row):
            row = row.replace('即该能级被粒子占据（填充）的概率。',
                              '这是随机选取一个粒子时它位于该能级的概率，并非该能级至少有一个粒子的概率。')
            if r'\text{单态}' in prior[-220:]:
                row = row.replace(r'\(P\) 表示在系统中找到一个具有能量 \(E_i\) 的状态的粒子的概率，也可理解为能量 \(E_i\) 的状态被粒子占据或填充的概率。',
                                  r'\(P_i\) 是随机选取的粒子处于指定单粒子态的概率。能级若有 \(g_i\) 个等能态，其总概率为各态概率之和。')
        # Differentiate -(n log n - n) with N held fixed. Require matching
        # multiplier signs AND the subsequent solution in the same convention.
        compact = re.sub(r'\s+', '',prior)
        if (r'-\sum_i\left(n_i\lnn_i-n_i\right)' in compact
                and r'+\alpha\left(N-\sum_in_i\right)+\beta\left(E-\sum_iE_in_i\right)' in compact
                and r'\lnn_i=-\alpha-\betaE_i' in re.sub(r'\s+','',following)
                and r'\partial' in compact and re.fullmatch(r'-\\ln\s*n_i\s*-\s*1\s*-\s*\\alpha\s*-\s*\\beta\s*E_i\s*=\s*0[.,]?',row.strip())):
            row = re.sub(r'-\s*1\s*-','-',row,count=1)
        row = _scope_clarifications(row, prior, following)
        population = '数正比于' in row and _MB_POPULATION.fullmatch(row)
        if '相消' in row or '能级' in row or population:
            # 题设常被例题列表和两行能量计算隔开。仅向前追到本题，外场等限定也要一并带入。
            context = prior
            if '能级占据数正比于玻尔兹曼因子' in row or population:
                context = ''.join(rows[max(0,i-60):i])
                context = re.split(r'\\(?:chapter|(?:sub)*section|paragraph)\*?\{',context)[-1]
            row = _level_counting(row, context, following)
        if "高温下才有足够的概率占据激发态能级。" in row:
            example = "".join(rows[max(0,i-60):i]).rsplit(r"\subsection{",1)[-1]
            if (r"两个能级的原子总数之比为 \(4n_2/n_1\)" in example
                    and r"T=20000" in prior and r"e^{-10.2/1.72}\approx0.003" in compact
                    and "氢原子" in example and "反例" not in example):
                row = re.sub(r"(?:温度升高时，高能级的占据数增加，低能级的占据数相应减少；)?(?:只有在|因此)?"
                             r"高温下才有足够的概率占据激发态能级。",lambda _:
                                  r"计入简并度后，室温下的能级总占据数之比仍近于零，"
                                  r"在 \(20000\,\mathrm K\) 时约为 \(4e^{-10.2/1.72}\approx 0.011\)。",row)
        row = _distribution_language(row, prior, following)
        if (r'\int_{E_A}^{\infty}n_E\,dE}{N}' in prior[-220:] and '杂质原子' in prior):
            row = row.replace(r'\(n_E\) 为能量概率密度',r'\(n_E\) 是单位能量区间内的粒子数，\(n_E/N\) 才是能量概率密度')
        if '正态分布最早由 Gauss 在研究测量误差时得到' in row:
            row = row.replace('正态分布最早由 Gauss 在研究测量误差时得到','Gauss 在研究测量误差时使用了正态分布')
        if r'4\pi v^2\,dv' in row and '速度空间' in row:
            row = row.replace(r'概率元 \(d^3v\) 换成',r'对方向积分后，速度空间体积元 \(d^3v\) 换成')
        if r'4\pi v^2' in following or r'v_x^2+v_y^2+v_z^2' in following:
            row = row.replace(r'分子具有速度 \(\vec v\) 的概率正比于',r'分子在速度 \(\vec v\) 处的概率密度正比于')
            row = row.replace(r'\text{速度 }\vec v\text{ 的概率}',r'\text{速度 }\vec v\text{ 处的概率密度}')
        rows[i]=row
    tex = _speed_checks(''.join(rows))
    if lecture is not None and '玻尔兹曼' in tex:
        try:
            fuse = json.loads((Path(lecture) / 'fuse.json').read_bytes())
        except (OSError, ValueError):
            return tex
        if isinstance(fuse, dict):
            return _history_note(_slide_reminders(_jump_model(tex, fuse), fuse), fuse)
    return tex
