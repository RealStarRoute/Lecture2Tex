r"""tex_commands.py —— 「这是不是一个真实的标准数学命令」查表（⑥ 守卫与 ⑥b 对照共用）。

为什么需要一张表
================
⑥ 的 ``sanitize_llm_commands()`` 要修模型把单词拼成伪命令的毛病
（``Cauchy`` → ``Cau\ch{y}``，``ch`` 是未加载的 mhchem，编译直接失败），
但它**不能**顺手把真命令的反斜杠也删掉：``x\longmapsto f(x)`` 被删成
``xlongmapsto f(x)`` 后 TeX 不报错，PDF 里静默变成一串字母
（data/高等代数 (1)/2 实测，见 ⑥b 报告）。判据只能是「命令名是否真实存在」，
所以需要一张标准命令表。

⑥b 的 ``cmdcheck.py`` 用同一张表做原稿 ↔ 成稿对照：只有**标准数学命令**的
反斜杠丢失才算确认错误；伪命令本来就被 ⑥ 有意修掉（``Cau\ch{y}`` →
``Cauch{y}``），不属于丢错。

维护规则
========
1. 表按族组织，只收 LaTeX / amsmath / amssymb / mathtools 里**真实存在**的
 命令名，不做前缀或模式推断。
2. 宁可漏收一个冷门命令，也不要把 ``ch`` ``xto`` 这类伪命令名收进来 ——
 收进来就等于放弃对它的修复。
3. 新增命令：按族补一行，并在 ``test_json_to_tex.py`` 的命令族用例里点一下。

⚠️ 这不是排版白名单，而是**存在性校验**：表里没有的字母命令一律删反斜杠。
"""
from __future__ import annotations

# ── 希腊字母（含 amsmath 的 var 大写）───────────────────────────────────
GREEK = frozenset("""
alpha beta gamma delta epsilon varepsilon zeta eta theta vartheta iota kappa
varkappa lambda mu nu xi pi varpi rho varrho sigma varsigma tau
upsilon phi varphi chi psi omega digamma
Gamma Delta Theta Lambda Xi Pi Sigma Upsilon Phi Psi Omega
varGamma varDelta varTheta varLambda varXi varPi varSigma varUpsilon
varPhi varPsi varOmega
""".split())

# 注：`omicron` 没有对应的 TeX 命令（编译实测 undefined），刻意不收。

# ── 箭头 / 映射（本次漏检就在这一族）──────────────────────────────────
ARROWS = frozenset("""
to gets mapsto multimap leadsto
longmapsto longrightarrow longleftarrow longleftrightarrow
Longrightarrow Longleftarrow Longleftrightarrow
rightarrow leftarrow leftrightarrow
Rightarrow Leftarrow Leftrightarrow
nrightarrow nleftarrow nleftrightarrow
nRightarrow nLeftarrow nLeftrightarrow
rightarrowtail leftarrowtail
twoheadrightarrow twoheadleftarrow
rightrightarrows leftleftarrows rightleftarrows leftrightarrows
rightleftharpoons leftrightharpoons
rightsquigarrow leftrightsquigarrow
looparrowleft looparrowright
curvearrowleft curvearrowright circlearrowleft circlearrowright
Rrightarrow Lleftarrow Rsh Lsh
dashrightarrow dashleftarrow
upharpoonleft upharpoonright downharpoonleft downharpoonright
leftharpoonup leftharpoondown rightharpoonup rightharpoondown
hookrightarrow hookleftarrow
uparrow downarrow updownarrow Uparrow Downarrow Updownarrow
upuparrows downdownarrows
nearrow searrow swarrow nwarrow
xrightarrow xleftarrow xRightarrow xLeftarrow xleftrightarrow
xlongequal xLongleftarrow xLongrightarrow xLongleftrightarrow
implies impliedby iff
""".split())

# ── 关系符 / 集合与序 ─────────────────────────────────────────────────
RELATIONS = frozenset("""
leq geq le ge leqslant geqslant leqq geqq lneq gneq lneqq gneqq
nleq ngeq nless ngtr lesssim gtrsim lessapprox gtrapprox
lessdot gtrdot lesseqgtr gtreqless lesseqqgtr gtreqqless
approx approxeq asymp simeq sim backsim backsimeq eqsim cong ncong
neq ne equiv
prec succ preceq succeq precsim succsim precapprox succapprox
preccurlyeq succcurlyeq nprec nsucc

propto varpropto
in notin ni owns subset supset subseteq supseteq
subsetneq supsetneq subsetneqq supsetneqq subseteqq supseteqq
 nsubseteq nsupseteq
sqsubset sqsupset sqsubseteq sqsupseteq
parallel nparallel perp mid nmid
vdash dashv vDash Vdash Vvdash nvdash nvDash nVdash nVDash models
bowtie smile frown
doteq doteqdot fallingdotseq risingdotseq eqcirc circeq triangleq
bumpeq Bumpeq between pitchfork
therefore because
""".split())

# ── 二元运算 / 杂项记号 ───────────────────────────────────────────────
OPERATORS = frozenset("""
oplus ominus otimes oslash odot bigcirc bigstar bigtriangledown bigtriangleup
bigsqcup biguplus bigcup bigcap bigvee bigwedge bigoplus bigotimes bigodot
pm mp times div cap cup
sum prod coprod int iint iiint iiiint oint smallint
dagger ddagger dag ddag amalg uplus sqcap sqcup ltimes rtimes wr diamond
star ast bullet circ cdot cdotp cdots ldots dots vdots ddots iddots udots
dotsb dotsc dotsm dotsi dotso dotplus
triangleleft triangleright lhd rhd unlhd unrhd
boxplus boxminus boxtimes boxdot divideontimes intercal smallsetminus setminus
vee wedge land lor lnot neg forall exists nexists
emptyset varnothing complement
infty partial nabla mho hbar hslash imath jmath ell wp
aleph beth gimel daleth
top bot
checkmark square blacksquare blacktriangle blacktriangledown
blacktriangleleft blacktriangleright
clubsuit diamondsuit heartsuit spadesuit
""".split())

# ── 定界符 / 重音 / 上下标结构 ──────────────────────────────────────────
DELIMITERS = frozenset("""
langle rangle lfloor rfloor lceil rceil lbrace rbrace lbrack rbrack
lgroup rgroup lmoustache rmoustache
vert Vert lvert rvert lVert rVert
overline underline overbrace underbrace
overrightarrow overleftarrow overleftrightarrow
underrightarrow underleftarrow underleftrightarrow
hat widehat tilde widetilde bar vec dot ddot dddot ddddot
acute grave breve check mathring
""".split())

# ── 函数名 / 排版命令（数学模式里合法、且需要保留反斜杠）────────────────
FUNCTIONS = frozenset("""
sin cos tan cot sec csc arcsin arccos arctan
sinh cosh tanh coth exp log ln lg
lim limsup liminf sup inf max min arg
varlimsup varliminf varinjlim varprojlim injlim projlim
det dim ker deg gcd hom Pr mod bmod pmod pod
operatorname DeclareMathOperator
limits nolimits displaystyle textstyle scriptscriptstyle
frac dfrac tfrac cfrac binom dbinom tbinom sqrt
bm cancel bcancel xcancel
""".split())

# ── 数学里的标点（`\colon` 是既有保留项，不能被收回）──────────────────
PUNCTUATION = frozenset("""
colon ldotp
""".split())

#: 族名 → 命令集合。新增命令按族补，别写成一个大字符串。
MATH_FAMILIES: dict[str, frozenset[str]] = {
 "greek": GREEK,
 "arrows": ARROWS,
 "relations": RELATIONS,
 "operators": OPERATORS,
 "delimiters": DELIMITERS,
 "functions": FUNCTIONS,
 "punctuation": PUNCTUATION,
}

#: 所有标准数学命令名（不含 `\begin` `\section` 这类结构命令）。
STANDARD_MATH_COMMANDS: frozenset[str] = frozenset().union(*MATH_FAMILIES.values())


def is_standard_math_command(name: str) -> bool:
 """命令名（不带反斜杠）是否是标准数学命令。"""
 return str(name or "") in STANDARD_MATH_COMMANDS
