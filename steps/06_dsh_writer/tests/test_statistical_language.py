import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import statistical_language as sl


CLAIM = '能量均分定理适用于经典平衡系统，且能量须能写成独立平方项之和。'


class ScopedCaptionTest(unittest.TestCase):
    def test_boltzmann_single_state(self):
        source = r"""\subsection{玻尔兹曼概率因子与能级比}
在温度为 \(T\) 的平衡态下，任何系统的微观粒子按状态分布满足
\[
P\propto \overline n\propto e^{-\frac{E}{kT}},
\]
以下按单态权重比较。"""
        fixed = sl.repair(source)
        self.assertIn(r"P=\overline n/N", fixed)
        self.assertEqual(sl.repair(fixed), fixed)
        self.assertNotIn(r"P=\overline n/N", sl.repair(source.replace("单态权重","能级")))

    def test_statistical_examples_do_not_promote_shorthand_to_identity(self):
        dice = "统计学中，例如掷骰子，掷一次结果不确定，掷很多次后，正面与反面出现的比例趋于二分之一。"
        self.assertIn("奇数和偶数",sl.repair(dice))
        self.assertEqual(sl.repair("特殊骰子："+dice),"特殊骰子："+dice)
        path = "状态量与过程量。不同的过程曲线对应不同的过程量。"
        self.assertIn("可以不同",sl.repair(path))
        self.assertEqual(sl.repair("反例："+path),"反例："+path)
        comp = r"以气体从体积 \(V_1\) 到 \(V_2\) 的压缩为例。准静态。"
        self.assertIn("V_2<V_1",sl.repair(comp))
        self.assertEqual(sl.repair("是否"+comp), "是否"+comp)

    def test_small_calorie_with_joule_witness(self):
        raw = r"热功当量：\(1\ \mathrm{Cal}=3.57\ \mathrm{J}\)，\(1\,Cal=4.184\,J\)。"
        self.assertEqual(sl.repair(raw),raw.replace('Cal','cal'))
        for val in ('营养'+raw,'错误：'+raw,raw.replace('J','kJ'),raw.replace('1\\','21\\'),
                    r"热功当量：\(1\,Cal=4184\,J\)。"):
            self.assertEqual(sl.repair(val),val)

    def test_entropy_slope_and_typical_ensemble(self):
        text = r"热平衡 \frac{1}{T}=\frac{dS}{dE}" + "\n" + r"热量从高温流向低温，故定义成 \(1/T\) 的形式。"
        self.assertIn("dE=T",sl.repair(text))
        self.assertEqual(sl.repair(text.splitlines()[1]),text.splitlines()[1])
        peak = "粒子数很大时以微观态最多的最概然分布为代表，其他分布可以忽略不计。"
        self.assertIn("峰值附近",sl.repair(peak))
        self.assertEqual(sl.repair('误区：'+peak),'误区：'+peak)

    def test_flux_balance_requires_matching_units_and_explicit_reflectance(self):
        claim = (r"太阳辐射热流密度约 \(10^3\,\mathrm{W/m^2}\)，若表面能反射 \(99.9\%\) 的太阳光，"
                 r"则吸收约 \(10\,\mathrm{W/m^2}\)，而向外辐射约 \(100\,\mathrm{W/m^2}\)，"
                 r"净向外辐射制冷约 \(90\,\mathrm{W/m^2}\)。")
        result = sl.repair(claim)
        self.assertIn("100-1=99",result)
        self.assertEqual(sl.repair(result),result)
        self.assertIn("100-2=98",sl.repair(claim.replace("99.9","99.8")))
        for raw in ("反例："+claim, "考虑透射："+claim, claim.replace("99.9","99"),
                    claim.replace("W/m","kW/m",1),claim.replace("90","80")):
            self.assertEqual(sl.repair(raw),raw)

    def test_closed_adiabatic_and_merged_state(self):
        claim = "熵增加原理：在绝热或孤立系统中发生的变化永远不会导致熵的减少。"
        self.assertIn("绝热封闭系统", sl.repair(claim))
        self.assertEqual(sl.repair("判断："+claim),"判断："+claim)
        formula = r"T+T\neq 2T\text{（合并后仍为 }T\text{）}."
        self.assertEqual(sl.repair(formula),formula)
        self.assertIn(r"T_{\text{合并后}}=T",sl.repair("强度量与合并\n"+formula))

    def test_single_excitation_needs_consistent_total_and_witness(self):
        raw = (r"设 \(5\) 个可分辨粒子，能级从 \(0E\) 到 \(7E\)，总能量固定为 \(7E\)。" + "\n"
               r"\tsmarkcopy{00:01}{仍以 \(5\) 个粒子分布在 \(7E\) 能级为例。}"
               r"\tsmarkcopy{00:02}{把一个粒子放到 \(7E\) 能级上有 \(5\) 种选择。}")
        result = sl.repair(raw)
        self.assertIn("其余粒子处于零能级", result)
        self.assertEqual(result.count("tsmarkcopy"), 2)
        self.assertEqual(sl.repair(result), result)
        for old,new in [("0E","10E"),("固定为","未知"),(r"5\) 种",r"4\) 种"),
                        ("仍以","反例：仍以"),("仍以",r"\section{新问题}仍以")]:
            other = raw.replace(old,new)
            self.assertEqual(sl.repair(other),other)

    def test_potential_cancels_only_at_fixed_position(self):
        claim = "能量包括动能和势能；存在电场或重力场时，势能项不可忽略。"
        raw = r"P_i\propto e^{-E_i/(k_BT)}" + "\n" + claim
        result = sl.repair(raw)
        self.assertIn("只依赖位置", result)
        self.assertEqual(sl.repair(result),result)
        self.assertEqual(sl.repair(claim),claim)
        self.assertEqual(sl.repair("反例："+raw),"反例："+raw)

    def test_shell_weight_requires_isotropic_maxwell_kernel(self):
        raw = r"""速度空间球壳与速率
v^2=v_x^2+v_y^2+v_z^2
\text{分子具有速度 }\vec v\text{ 的概率}
\text{一个速率 }v\text{ 的值对应多少个速度矢量 }\vec v
4\pi v^2\,\mathrm dv
f(v)\propto 4\pi v^2 e^{-\frac{mv^2}{2kT}}"""
        result = sl.repair(raw)
        self.assertIn("球面面积", result)
        self.assertIn("概率密度", result)
        self.assertEqual(sl.repair(result), result)
        for other in ("各向异性"+raw, "反例："+raw, raw.replace("mv^2","mv^3")):
            self.assertEqual(sl._shell_measure(other), other)

    def test_density_differential_typesetting(self):
        raw = r"""概率密度
\rho(x)=\frac{\mathrm dP(x)}{\mathrm dx}
间隔内的概率与间隔之比，即单位间隔内的概率。
\int_{-\infty}^{+\infty}\rho(x)\,\mathrm dx=1."""
        self.assertIn("宽度趋零",sl.repair(raw))
        self.assertEqual(sl.repair("反例："+raw), "反例："+raw)

    def test_peak_and_temperature_conditions(self):
        text = ("微观状态数\n粒子数增大时，最概然分布的概率接近于一，其他分布的概率可以忽略，涨落变小。\n"
                "重力场中等温大气。温度一定，动能一定，只需考虑重力势能的变化。求分子数密度。")
        fixed = sl.repair(text)
        self.assertIn("单个占据方案的概率未必接近一", fixed)
        self.assertIn("平动动能分布相同", fixed)
        self.assertEqual(sl.repair(fixed), fixed)
        self.assertEqual(sl.repair("反例："+text), "反例："+text)

    def test_total_count_needs_sum_with_both_constraints(self):
        from occupation_validation import _sum_assignments
        text = r"""对可分辨粒子，分配方案数为
\[
\frac{6!}{n_0!\,n_1!\cdots}=1287,
\]
满足 \(\sum_i n_i=6\)、\(\sum_i i\,n_i=8\)。"""
        check = lambda t: _sum_assignments(t,6,8,1287)
        fixed = check(text)
        self.assertIn(r"\sum_{\substack{\sum_i n_i=6\\\sum_i i n_i=8}}", fixed)
        self.assertEqual(check(fixed), fixed)
        for other in ("反例："+text, text.replace("=8", "=9"), text.replace("1287","1288")):
            self.assertEqual(check(other), other)

    def test_hydrogen_level_population_is_not_single_state_ratio(self):
        sample = r"""氢原子 \(E_n=-\frac{13.6}{n^2}\)
\section{第一激发态和基态}
\(E_1=-13.6,E_2=-3.40,T=300,T=20000\)
由能级比公式 \(\frac{n_2}{n_1}=e^{(E_1-E_2)/(k_BT)}\)
\(e^{-10.2/1.72}\approx0.003\)，该比值约为千分之三。"""
        fixed = sl.repair(sample)
        self.assertIn('N_2/N_1=4n_2/n_1', fixed)
        self.assertIn(r'\approx0.011', fixed)
        self.assertEqual(fixed, sl.repair(fixed))
        for prefix in ('反例', '磁场', '忽略简并'):
            self.assertEqual(prefix + sample, sl.repair(prefix + sample))

    def test_density_is_not_the_probability_of_a_unit_interval(self):
        sample = r"""概率密度定义为
\[
\rho(x)=\frac{dP(x)}{dx},
\]
\tsmarkcopy{06:33}{即随机变量取值在 \(x\sim x+dx\) 间隔内的概率为 \(\rho(x)\,dx\)；\(\rho(x)\) 表示随机变量取值在单位间隔内的概率，有时简称分布函数。}
\[
\int_{-\infty}^{+\infty}\rho(x)\,dx=1.
\]"""
        fixed = sl.repair(sample)
        self.assertIn("宽度趋零",fixed)
        self.assertNotIn("单位间隔",fixed)
        self.assertEqual(fixed,sl.repair(fixed))
        for other in (sample.replace("dx=1","dx=2"),"反例："+sample):
            self.assertEqual(other,sl.repair(other))

    def test_speed_product_precedes_the_exponential(self):
        sample = r"""速率分布
\[
f(v)=4\pi\left(\frac{m_0}{2\pi kT}\right)^{3/2}
v^2\exp\!\left(-\frac{m_0v^2}{2kT}\right),
\]
\tsmarkcopy{08:32}{由于 \(f(v)\propto v^2\) 且 \(f(v)\propto e^{-v^2}\)，分布函数必定存在一个极大值。}"""
        fixed = sl.repair(sample)
        self.assertIn(r'\(f(v)\propto v^2 e^{-m_0v^2/(2kT)}\)',fixed)
        self.assertEqual(fixed,sl.repair(fixed))
        for other in (sample.replace("m_0v","mv"),"反例："+sample):
            self.assertEqual(other,sl.repair(other))

    def test_dimensionless_speed_requires_one_inverse_power(self):
        sample = r"""将麦克斯韦速率分布函数以 \(v_p\) 表示。
v_p=\sqrt{\frac{2kT}{m_0}}
\frac{m_0}{2kT}=\frac{1}{v_p^2}.
f(v)=4\pi\left(\frac{m_0}{2\pi kT}\right)^{3/2}
v^2 e^{-\frac{m_0v^2}{2kT}},
\[
f(v)=\frac{4}{\sqrt{\pi}}\,v_p^{-3}
\left(\frac{v}{v_p}\right)^2
e^{-(v/v_p)^2}
=\frac{4}{\sqrt{\pi}}\,v_p^{-3}v^2 e^{-(v/v_p)^2}.
\]"""
        fixed = sl.repair(sample)
        self.assertEqual(fixed,sample.replace("v_p^{-3}","v_p^{-1}",1))
        self.assertEqual(fixed,sl.repair(fixed))
        for other in (sample.replace("v_p^{-3}v^2","v_p^{-3}v^3"),"反例："+sample,
                      sample.replace("{1}{v_p^2}","{1}{v_p}")):
            self.assertEqual(other,sl.repair(other))

    def test_lagrange_constant_must_be_absorbed_only_after_cancellation(self):
        sample = r"""F=N\ln N-\sum_i N_i\ln N_i+\alpha\left(N-\sum_i N_i\right)
\frac{\partial F}{\partial N_i}=-\ln N_i-1-\alpha-\beta\varepsilon_i=0.
对 \(-\sum_i N_i\) 求导得 \(-1\)，两项中的常数 \(1\) 与 \(-1\) 相消，故
\[
-\ln N_i-\alpha-\beta\varepsilon_i=0,
\]
即
\[
N_i=e^{-\alpha-\beta\varepsilon_i}."""
        fixed = sl.repair(sample)
        self.assertIn(r"\(\alpha+1\)",fixed)
        self.assertEqual(fixed,sl.repair(fixed))
        for other in (sample.replace("-1-", "+1-"),sample.replace("F=N","F=-N"),"反例\n"+sample):
            self.assertEqual(other,sl.repair(other))

    def test_probability_counts_one_state(self):
        sample = r"""状态上的平均粒子数
P=\frac{\overline{n_i}}{N}\propto e^{-E_i/kT},
f_{MB}(E_i)\propto e^{-E_i/kT}
即 \(P\) 表示在系统中找到一个具有能量 \(E_i\) 的粒子的概率，\(f_{MB}\) 为按能量的分布。"""
        fixed = sl.repair(sample)
        self.assertIn("指定单粒子态",fixed)
        self.assertIn("g_iP",fixed)
        self.assertEqual(fixed,sl.repair(fixed))
        for other in (sample.replace("状态上","能级上"),"反例\n"+sample,sample.replace(r"\propto",r"\sim")):
            self.assertEqual(other,sl.repair(other))

    def test_hydrogen_distinguishes_state_and_shell(self):
        sample = r"""氢原子基态与第一激发态。E_n=-\frac{13.6}{n^2}
由 MB 分布，处于能量 \(E_i\) 的能级上原子数正比于 \(g_i e^{-E_i/(k_{\mathrm B}T)}\)，故
\[
\frac{n_2}{n_1}=\frac{Ae^{-E_2/(kT)}}{Ae^{-E_1/(kT)}}=e^{(E_1-E_2)/(kT)}.
\]
取 \(T=20000\ \mathrm K\)
\frac{n_2}{n_1}=e^{-10.2/1.72}\approx 0.003.
因此高温下才有足够的概率占据激发态能级。"""
        fixed = sl.repair(sample)
        self.assertIn("0.003",fixed)
        self.assertIn(r"4n_2/n_1",fixed)
        self.assertIn("0.011",fixed)
        self.assertEqual(fixed,sl.repair(fixed))
        for other in ("磁场中"+sample, sample.replace("氢原子","任意原子"),
                      sample.replace("Ae^{-E_2","Ag_2e^{-E_2"), "忽略简并度："+sample):
            self.assertEqual(other,sl.repair(other))

    def test_hydrogen_total_with_single_state_calculation(self):
        sample = (r"氢原子基态与第一激发态。E_n=-\frac{13.6}{n^2}" + "\n"*25 + r"""
由 MB 分布，能级占据数正比于玻尔兹曼因子，同一能级上的公共因子 \(A\) 相消：
\[
\frac{n_2}{n_1}
=\frac{Ae^{-E_2/(kT)}}{Ae^{-E_1/(kT)}}
=e^{(E_1-E_2)/(kT)}.
\]
取 \(T=20000\ \mathrm K\)
\frac{n_2}{n_1}=e^{-10.2/1.72}\approx0.003.
高温下才有足够的概率占据激发态能级。""")
        fixed = sl.repair(sample)
        self.assertIn("4n_2/n_1", fixed)
        self.assertIn("0.011", fixed)
        self.assertEqual(fixed, sl.repair(fixed))
        for barrier in ["在外场中",r"\subsection{另一例}", "忽略简并度"]:
            other = sample.replace("由 MB",barrier+"\n由 MB")
            self.assertEqual(other,sl.repair(other))

    def test_source_reminders_only_between_adjacent_timed_sections(self):
        sample = r"""\tsmarkcopy{10:31}{杂质原子的热激活。}\tsmarkcopy{10:33}{结论。}
\subsection{量子统计}
\tsmarkcopy{11:14}{统计。}"""
        blocks = [dict(src='ocr:a', t=631,board='a',text='（注：热激活过程的内容见教学网的补充讲义）'),
                  dict(src='ocr:b', t=651,board='b',text='• MB分布什么时候不成立？')]
        fuse = dict(sections=[dict(blocks=blocks[::-1])])
        fixed = sl._slide_reminders(sample,fuse)
        self.assertIn("补充讲义",fixed)
        self.assertIn("思考：MB",fixed)
        self.assertEqual(sl._MARK.findall(fixed), ["10:31","10:31","10:33","10:51","11:14"])
        self.assertEqual(fixed,sl._slide_reminders(fixed,fuse))
        for b in blocks:
            b["src"]="asr:u1"
        self.assertEqual(sample,sl._slide_reminders(sample,fuse))

    def test_jump_prefactor_requires_tail_integral_and_ocr(self):
        factor = r"A\exp\left(-\frac{E_A}{kT}\right)"
        sample = (r"""杂质原子越过势垒。能量达标的原子占比为
P(E>E_A)=\frac{\int_{E_A}^{\infty}n_E\,dE}{N}.
按玻尔兹曼分布，该比例为
P(E>E_A)="""+factor+r"""
其中 \(A\) 为与能量分布归一化有关的常数。
沿 AB 尝试，则跳跃频率为尝试频率与每次尝试成功概率之积：
f=f_0"""+factor)
        evidence = r"Probability $(E>E_A)="+factor+"$ attempts along AB =f_0"+factor
        fuse = dict(sections=[dict(blocks=[dict(src='ocr:1',board='x',text=evidence)])])
        fixed=sl._jump_model(sample,fuse)
        self.assertIn("尾积分",fixed)
        self.assertIn("A=1",fixed)
        self.assertIn("视为成功",fixed)
        self.assertEqual(fixed,sl._jump_model(fixed,fuse))
        for other in (sample.replace("n_E","p_E"), sample.replace('该比例','反例：该比例')):
            self.assertEqual(other,sl._jump_model(other,fuse))
        self.assertEqual(sample,sl._jump_model(sample,{}))

    def test_maxwell_wrapped_equation_and_solid_angle(self):
        tex = r"""平衡状态中气体分子的速率概率分布函数直接给出为
\[
f(v)=4\pi\left(\frac{m_0}{2\pi kT}\right)^{3/2}
e^{-\frac{m_0v^2}{2kT}}\,v^2,
\]
式中 \(f(v)\) 与 \(v^2\) 成正比，同时与 \(e^{-v^2}\) 成正比。
速率分布由速度分布对速度方向积分并乘雅可比 \(4\pi v^2\) 得到。"""
        out=sl.repair(tex)
        self.assertIn("乘积成正比",out)
        self.assertIn("对立体角积分再乘",out)
        self.assertEqual(out,sl.repair(out))
        alone=tex.splitlines()[-2]
        self.assertEqual(sl.repair(alone),alone)

    def test_degeneracy(self):
        sample=r"""f_{\mathrm{MB}}(E_i)=A\,e^{-E_i/(k_BT)},
\tsmarkcopy{1:10}{对离散能级，\(f_{\mathrm{MB}}(E_i)\) 是单个粒子处于能级 \(E_i\) 的概率；对连续能量，需乘以态密度才能得到能量区间内的粒子数占比。}"""
        self.assertIn("简并度",sl.repair(sample))
        self.assertEqual(sl.repair("反例\n"+sample),"反例\n"+sample)

    def test_threshold_and_success_require_direction_and_rate_on_same_slide(self):
        factor = r"A\exp\left(-\frac{E_A}{kT}\right)"
        text = (r"势垒。杂质原子沿 \(AB\) 方向尝试， 每次尝试成功的概率为 \(P(E>E_A)\)"
                +"\n"+r"=f_0"+factor)
        blocks = [dict(board='slide',src='ocr:B1',text=value) for value in
                  [r"Probability $(E>E_A)="+factor+"$", "Frequency of attempts along AB", r"=f_0"+factor]]
        fuse = {"sections":[dict(blocks=blocks)]}
        out = sl._jump_model(text,fuse)
        self.assertIn("沿该方向且能量达标",out)
        self.assertEqual(sl._jump_model(out,fuse),out)
        blocks[-1]["board"]="other"
        self.assertEqual(sl._jump_model(text,fuse),text)
        blocks[-1].update(board="slide",src="asr:u3")
        self.assertEqual(sl._jump_model(text,fuse),text)

    def test_local_support_for_distribution_corrections(self):
        claim = r"因 \(f(v)\propto v^2\) 且 \(f(v)\propto e^{-v^2}\)"
        p = r"\(P\) 表示在系统里找到一个具有能量 \(E_i\) 的状态的粒子的概率，也可理解为能量 \(E_i\) 的状态被粒子（分子）占据或填充的概率。"
        self.assertEqual(sl.repair(claim+"\n"+p), claim+"\n"+p)
        for space in ("", " "):
            tex = (r"f(v) = 4\pi A e^{-\frac{m_0"+space+r"v^2}{2kT}}v^2"+"\n"+claim+
                   "\n"+r"P=\frac{\overline{n_i}}{N}"+"\n"+p)
            result = sl.repair(tex)
            self.assertIn(r"v^2 e^{-m_0v^2/(2kT)}", result)
            self.assertIn("随机选取", result)
            self.assertEqual(sl.repair(result), result)

    def test_microstate_count_not_macrostate_count(self):
        text = "比较微观态数。\n最概然分布（宏观态数目最多的分布）"
        self.assertIn("对应微观态数最多", sl.repair(text))
        self.assertIn("宏观态数目最多", sl.repair(text+"是否正确？"))

    def test_caption_across_equations(self):
        context = "取出两个棋子，在一百个格点中留下空位。\n" + "W=1\n"*28
        caption = r"\textbf{图 5} 方格纸上由圆点组成的空心正方形图案。"
        self.assertIn("棋子分布", sl.repair(context+caption))
        other = context + "\\subsection{新问题}\n" + caption
        self.assertEqual(other, sl.repair(other))

    def test_unified_factor_requires_three_explicit_conventions(self):
        source = ("三种分布函数可统一写成\n\\[\n"
                  r"f_i=\frac{1}{B\exp(\varepsilon_i/k_BT)+1}," + "\n\\]\n"
                  r"其中分母中的常数项 \(+1\) 对应 FD，\(0\) 对应 MB，\(-1\) 对应 BE。")
        fixed = sl.repair(source)
        self.assertIn(r"/(k_BT))+\eta",fixed)
        self.assertEqual(fixed,sl.repair(fixed))
        for other in (source.replace("BE","FD"),source.replace("三种","费米")):
            self.assertEqual(other,sl.repair(other))

    def test_tail_integral(self):
        source = "杂质原子\n" + r"\int_{E_A}^{\infty}g(E)f(E)" + "\n" + r"=A\exp(-E_A/kT)\text{（经典极限下）}"
        fixed = sl.repair(source)
        self.assertIn(r"\approx A\exp", fixed)
        self.assertIn("A=A(T)", fixed)
        self.assertEqual(sl.repair(fixed), fixed)


class EquipartitionTest(unittest.TestCase):
    def test_only_necessary_direction(self):
        for sentence in (
            CLAIM,
            '能均分定理要求系统的总能量必须是若干个相互独立的二次项之和。',
            '只有当体系的能量可以写成独立平方项之和时，能量均分定理才成立。',
            '能量均分定理只适用于能量可分解为独立的平方项之和的系统。',
        ):
            for prefix, suffix in [(r'\item ', ''), (r'\tsmarkcopy{32:06}{', '}'), ('', '')]:
                with self.subTest(sentence=sentence):
                    result = sl.repair(prefix + sentence + suffix + '\r\n')
                    self.assertIn('逐项适用', result)
                    self.assertTrue(result.startswith(prefix) and result.endswith(suffix + '\r\n'))
                    self.assertEqual(result, sl.repair(result))

    def test_do_not_rewrite_questions_examples_or_conditions_for_total(self):
        for safe in (
            '如果系统的能量是独立平方项之和，则能量均分定理适用。',
            r'为得到 \(\bar E=nkT/2\)，系统总能量必须是独立平方项之和。',
            '能量均分定理不要求总能量是独立平方项之和。',
            '能量均分定理要求这一项必须是独立平方项。',
            r'\subsection{误区辨析}' + '\n' + CLAIM,
            '判断下列说法是否成立：\n' + CLAIM,
            CLAIM + '\n反例：重力场中的气体分子。',
            '“' + CLAIM + '”不成立。',
            '% ' + CLAIM,
        ):
            self.assertEqual(sl.repair(safe), safe)


class HistoryTest(unittest.TestCase):
    tex = r"""\subsection{热激活}
\tsmarkcopy{02:10}{考虑玻尔兹曼因子。}

\subsection{粒子}
\tsmarkcopy{06:25}{讨论量子粒子。}"""
    evidence = [
        dict(src='ocr:1', board='a.png', t=159, text='爱因斯坦将布朗运动归因于水分子的撞击。'),
        dict(src='asr:1', kind='speech', t=155, text='爱因斯坦将布朗运动归结于水分子的碰撞。'),
        dict(src='ocr:2', board='b.png', t=300, text='BOLTZMANN'),
        dict(src='ocr:3', board='b.png', t=308, text=r'$S = k \log W$'),
        dict(src='asr:2', kind='speech', t=300, text='这是玻尔兹曼的墓碑。'),
        dict(src='asr:3', kind='speech', t=308, text='熵的公式 S 等于 k ln W。'),
    ]

    def test_adjacent_slide_and_independent_sources(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / 'fuse.json'
            self.assertEqual(sl.repair(self.tex, tmp), self.tex)
            path.write_bytes(b'not ready')
            self.assertEqual(sl.repair(self.tex, tmp), self.tex)
            path.write_text(json.dumps({'sections': [
                {'blocks': self.evidence[:4]}, {'blocks': self.evidence[4:]}]}), encoding='utf8')
            result = sl.repair(self.tex, tmp)
            self.assertIn(r'\tsmarkcopy{02:35}{爱因斯坦', result)
            self.assertIn(r'\tsmarkcopy{05:08}{玻尔兹曼的熵公式为 \(S=k\ln W\)', result)
            self.assertEqual(sl.repair(result, tmp), result)

    def test_missing_sources_mismatched_time_existing_text_or_no_anchor(self):
        for i in range(len(self.evidence)):
            partial = self.evidence[:i] + self.evidence[i+1:]
            self.assertIsNone(sl._history_times([{'blocks': partial}]))
        late = [dict(self.evidence[0], t=409), *self.evidence[1:]]
        self.assertIsNone(sl._history_times([{'blocks': late}]))
        for safe in (self.tex + '熵公式', self.tex + '布朗运动来自分子碰撞。',
                     self.tex.replace('06:25', '02:11'), self.tex.replace('subsection', 'section')):
            self.assertEqual(sl._history_note(safe, {'sections': [{'blocks': self.evidence}]}), safe)
