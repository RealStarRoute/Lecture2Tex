"""上下确界与最小值方向的离线验算，使用合成片段。"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import review_policy as policy
import re
from review_policy import compact


# 只读、完整的同一题目。反例、纠错演示和条件被截断的片段不能当成原文断言。
_LIMIT_BOUNDARY = re.compile(r"\\(?:(?:sub)*section|paragraph|item|(?:begin|end)\{(?:problem|example|exercise|proof|theorem)\*?\})")
_LIMIT_CAUTION = re.compile(r"错误|错例|不对|不成立|不能|不应|反例|判断|是否|误写|假设下式|反设|反证|矛盾|不妨假设|[？?]")
_LIMIT_SYMBOL = r"(?:[A-Za-z]|\\(?:alpha|beta|gamma|lambda|theta|xi|delta|eta|epsilon|varepsilon))"


def _limit_notation(s):
    # 消除排版差别，不合并多位数字，不把左右括号和集合分隔符混同。
    s = re.sub(r"\\tsmark(?:copy)?\{[\d:]+\}", "", s)
    s = compact(s.replace(r"\ ", "").replace(r"\qquad", ""))
    s = s.replace(r"\(", "").replace(r"\)", "").replace(r"\mathbb{Q}", r"\mathbbQ")
    s = s.replace(r"\leq", "≤").replace(r"\le", "≤").replace(r"\geq", "≥").replace(r"\ge", "≥")
    return re.sub(r"([\^_])\{(" + _LIMIT_SYMBOL + r"|0)\}", r"\1\2", s)


def _limit_proof(rows, pos, formula, source_lines):
    """只验算有明确底数范围的幂定义，以及有证据表明两界不同的最小值。"""
    if len(formula) > 600 or re.search(r"\d\s+\d", formula):
        return ""
    expr = _limit_notation(formula).rstrip(".,，。")[2:-2].rstrip(".,，。")
    if r"\sup" not in expr and expr.count("≤")+expr.count("≥") != 2:
        return ""
    before, after = [], []
    for direction, out in ((-1, before), (1, after)):
        for k in range(1, 25):
            i = pos + direction*k
            if not 0 <= i < len(rows):
                break
            # 分块时纯空白行可被略去。只跨越原文能证明为空的间隙。
            a, b = sorted((rows[i]["line"], rows[i-direction]["line"]))
            if b-a != 1 and (not 1 <= a < b <= len(source_lines)
                             or any(s.strip() for s in source_lines[a:b-1])):
                break
            text = rows[i]["text"].split("%", 1)[0].strip()
            if _LIMIT_BOUNDARY.search(text) or len(text) > 900:
                break
            if text:
                out.append(_limit_notation(text))
    if (not before or re.search("上式(?:不成立|错误|不对)|上述写法错误", "".join(after[:4]))
            or _LIMIT_CAUTION.search("".join(before[:3]+after[:2]))):
        return ""
    if r"\sup" in expr:
        m = re.fullmatch(
            rf"([a-z])\^({_LIMIT_SYMBOL})=\\sup\\\{{\1\^([a-z])(?::|\\mid|\|)"
            r"\3\\in\\mathbbQ[,，]\3<\2\\\}", expr)
        if not m or len(set(m.groups())) != 3:
            return ""
        x, a, r = m.groups()
        # 必须明说对全部正底数或 (0,1) 成立，不能从“定义域为正数”猜测。
        if not re.search(rf"(?:对(?:于)?(?:任意|所有)?|当|若)(?:0<{x}<1|{x}>0)"
                         r"(?:时)?[，,:：](?:[幂指数无理有函数可来通过的上确界为定义取设令作如下记将得再]+[：:]?)?\}?$",
                         before[0]):
            return ""
        if (_LIMIT_CAUTION.search("".join(before))
                or re.search(rf"{x}(?:≥|>|=)1|1(?:≤|<){x}|仅当|限制|特例|另设", "".join(before+after[:4]))):
            return ""
        return (f"取 {x}=1/2，令 {r} 依次取足够小的负整数 −n，则 {r}<{a}，"
                f"{x}^{r}=2^n 无上界，左侧却有限。0<{x}<1 时应取下确界，{x}≥1 时才用该上确界。")

    # 对照定义和两条待证不等式，拒绝跨题、重新赋值和只出现一条界的情形。
    if not re.search(r"(?:由|根据|按).{1,15}(?:定义|取法)", before[0]):
        return ""
    prior = "".join(reversed(before))
    scope = prior + "".join(after)
    if _LIMIT_CAUTION.search(scope):
        return ""
    definitions = list(re.finditer(r"\\\[("+_LIMIT_SYMBOL+r")=\\min\\\{([^,，\n]{1,100})[,，]([^,，\n]{1,100})\\\}[,.，。]?\\\]", prior))
    if len(definitions) != 1:
        return ""
    d, left, right = definitions[0].groups()
    if left == right or prior.count(d+"=") != 1 or d in (left, right):
        return ""
    claims = re.split("[,，]", expr)
    if len(claims) != 2 or not any(
            all(c in (side+"≤"+d, d+"≥"+side) for c, side in zip(claims, pair))
            for pair in ((left, right), (right, left))):
        return ""
    reason = ""
    if left.isascii() and right.isascii() and left.isdigit() and right.isdigit() and int(left) != int(right):
        reason = f"代入定义得 {d}={min(int(left),int(right))}。"
    else:
        # 正幂连续性证明里的两个逆像距离。线性幂时两者相等，不能报错。
        m = re.fullmatch(r"([a-z](?:_0)?)-\(\1\^("+_LIMIT_SYMBOL+r")-("+_LIMIT_SYMBOL+r")\)\^\{1/\2\}", left)
        if not m:
            return ""
        x, a, eps = m.groups()
        if (len({x, a, eps, d}) < 4 or right != f"({x}^{a}+{eps})^{{1/{a}}}-{x}"
                or x+">0" not in prior or eps+">0" not in prior or eps+"<"+x+"^"+a not in prior
                or a+">0" not in scope or re.search(r"(?<![\^A-Za-z])"+re.escape(a)+"=", scope)
                or "有理指数" in prior
                or not (a+r"\notin\mathbbQ" in scope or "无理指数幂" in scope)):
            return ""
        reason = (f"正无理指数 {a}≠1，t^(1/{a}) 在正半轴严格凸或严格凹，"
                  f"在 {x}^{a} 两侧等长区间上的增量不同。")
    return (reason + f"令两项为 A、B，由 {d}=min(A,B) 必有 {d}≤A、{d}≤B。"
            "原式的两个反向不等式要求 A=B，矛盾。")


def limit_findings(block, *, source_lines=()):
    rows = block["lines"]
    for pos, row in enumerate(rows):
        display = policy.display_at(rows, pos)
        if display:
            first, last, quote, formula = display
            if r"\sup" in formula or re.search(r"\\[lg]e|[≤≥]", formula):
                proof = _limit_proof(rows, pos, formula, source_lines)
                if proof:
                    power = r"\sup" in formula
                    yield dict(tex_line=first, tex_line_end=last, quote=quote,
                               reason="幂函数上确界定义的底数范围错误" if power else "最小值的两条不等式方向均写反",
                               severity="A", category="formula_error", check=proof,
                               provenance="deterministic_check", agreement="calculation",
                               lanes=["calculation"], rule="power_supremum" if power else "minimum_bounds")



def findings(lines, *, source=True):
    block = {"lines":[{"text": line, "line": i} for i, line in enumerate(lines, 1) if line.strip()]}
    return list(limit_findings(block, source_lines=lines if source else ()))


class LimitBoundTests(unittest.TestCase):
    def test_supremum_has_unbounded_negative_power_counterexample(self):
        prefix = r"\tsmarkcopy{2:33}{对任意 \(u>0\)，定义：}"
        formula = r"u^{\alpha}=\sup\left\{u^{q}\mid q\in\mathbb{Q},\ q<\alpha\right\}."
        given = [prefix, r"\[", formula, r"\]"]
        hit, = findings(given)
        self.assertEqual((hit["tex_line"], hit["quote"], hit["rule"]), (3, formula, "power_supremum"))
        self.assertIn("u=1/2", hit["check"])
        self.assertEqual(policy.grade(hit), "A")
        for case in ([prefix.replace("u>0",r"u\ge1"), *given[1:]],
                     [r"本节只考虑 \(u>1\)。", *given],
                     [r"错误示例", *given], given + ["上式不成立。"],
                     given[1:], [prefix, r"\section{另题}", *given[1:]],
                     [prefix, r"\[", formula.replace("sup","inf"), r"\]"],
                     [prefix, r"\[", formula.replace("q<","0<q<"), r"\]"],
                     [prefix, r"\[", formula.replace("q<","r<"), r"\]"]):
            with self.subTest(case=case):
                self.assertEqual(findings(case), [])

    def test_reverse_min_needs_unequal_bounds_and_same_problem(self):
        a = r"t_0-(t_0^b-\epsilon)^{1/b}"
        b = r"(t_0^b+\epsilon)^{1/b}-t_0"
        definition = r"\[\eta=\min\left\{" + a + r",\ " + b + r"\right\}.\]"
        given = [r"设 \(b>0,b\notin\mathbb Q,t_0>0,\epsilon>0,\epsilon<t_0^b\)。",
                 definition, "", r"根据 \(\eta\) 的定义，", r"\[",
                 a + r"\leq\eta,\qquad", b + r"\leq\eta.", r"\]"]
        hit, = findings(given)
        self.assertEqual((hit["tex_line"], hit["tex_line_end"], hit["rule"]), (6,7,"minimum_bounds"))
        self.assertEqual(hit["quote"], "\n".join(given[5:7]))
        self.assertIn("严格凸或严格凹", hit["check"])
        self.assertEqual(policy.grade(hit), "A")
        self.assertEqual(findings(given, source=False), [])
        for change in ({0:""}, {0:given[0].replace(r"b\notin\mathbb Q","b=1")},
                       {1:definition.replace(r"\min",r"\max")},
                       {2:r"\subsection{另题}"}, {2:r"另取 \(\eta=2\)。"},
                       {3:"以下推理是否成立？"}, {6:given[6].replace("t_0","x_0")},
                       {5:a+r"\geq\eta,",6:b+r"\geq\eta."}):
            with self.subTest(change=change):
                self.assertEqual(findings([change.get(i,s) for i,s in enumerate(given)]), [])

    def test_numeric_min_can_be_verified_without_assumptions(self):
        given = [r"\[d=\min\{2,3\}\]", "由 d 的定义", r"\[d\geq2,d\geq3\]"]
        hit, = findings(given)
        self.assertEqual(hit["rule"], "minimum_bounds")
        self.assertEqual(findings([s.replace("3","2") for s in given]), [])


if __name__ == "__main__":
    unittest.main()
