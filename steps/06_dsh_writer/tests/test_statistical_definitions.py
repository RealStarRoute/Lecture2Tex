from pathlib import Path
import re
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from statistical_language import repair


class DefinitionTests(unittest.TestCase):
    def check_fix(self, original, expected):
        fixed = repair(original)
        self.assertIn(expected, fixed)
        self.assertEqual(repair(fixed), fixed)
        self.assertEqual(re.findall(r'\\tsmarkcopy\{[\d:]+\}', original),
                         re.findall(r'\\tsmarkcopy\{[\d:]+\}', fixed))
        self.assertEqual(fixed.count('{'), fixed.count('}'))

    def test_partition_hypothesis_requires_normalization(self):
        for formula in (r'\sum_i P(A_i)=\frac{\sum_i N_{Ai}}{N}=1,',
                        r'\sum_{i}P(A_{i}) = 1.'):
            example = r'\item 各种可能发生的事件的概率总和等于 \(1\)，即' + '\n\\[\n'+formula+'\n\\]'
            self.check_fix(example, '两两互斥')
            for original in ('反例\n'+example, example.replace('=1', '=2').replace('= 1', '= 2'),
                             '互斥且完备\n'+example):
                self.assertEqual(repair(original), original)

    def test_support_and_moments(self):
        definition = r"""\paragraph{离散型随机变量。}
\tsmarkcopy{02:45}{取值有限、分立。}\tsmarkcopy{02:48}{设随机变量有以下取值。}"""
        self.check_fix(definition, '可数无穷')
        finite = definition.replace('离散型', '有限离散型')
        self.assertEqual(repair(finite), finite)
        clt = '大量独立同分布的随机变量之和近似服从正态分布。'
        self.check_fix(clt, '方差有限、非零')
        for old in ('误认为'+clt, '“'+clt+'”', '方差有限时，'+clt):
            self.assertEqual(repair(old),old)

    def test_finiteness_and_identity(self):
        finite = ('讨论微观态。\n对有限孤立系统，微观态数是有限的，因为只有满足宏观态条件限制'
                  '（如总能量守恒、总粒子数守恒）的微观态才可能出现。')
        self.check_fix(finite, '离散模型')
        identity = r'\tsmarkcopy{33:56}{量子粒子因波函数交叠而不可分辨。费米子遵循泡利不相容原理。}'
        self.check_fix(identity, '全同量子粒子本身不可分辨')
        for old in ('判断正误\n'+finite, '错误\n'+identity, identity.split('。')[0]+'。'):
            self.assertEqual(repair(old),old)

    def test_atmosphere_solution_and_minimum(self):
        example = r"""\subsection{等温大气}
\begin{example}
求垂直分布。
\end{example}
\tsmarkcopy{08:24}{温度 \(T\) 一定时动能一定，只需考虑重力势能。}由玻尔兹曼分布得"""
        self.check_fix(example, '平均平动动能相同')
        minimum = r'对任意势能曲线 \(V(x)\)，在极小值 \(x_0\) 附近可作抛物线近似，从而应用能量均分定理。'
        self.check_fix(minimum, '非退化')
        for old in (example.replace('等温大气','单能束'), '“'+minimum+'”', '判断正误\n'+minimum):
            self.assertEqual(repair(old),old)

    def test_energy_order_supported_by_velocity_formula(self):
        statement = '历史上先得到能量分布，再由此推出速度与速率分布；但从逻辑顺序看，能量比速度更基本。'
        formula = '速度分布律为\n\\[v^2=v_x^2+v_y^2+v_z^2\\]\n指数含动能。\n'
        self.check_fix(formula+statement, '从速度分布的指数项')
        for old in (statement, formula+'\\subsection{逻辑次序}\n'+statement):
            self.assertEqual(repair(old),old)

    def test_fermi_level_is_not_population(self):
        tex = r"""只保留组合。费米子每个能级最多两个粒子。
\subsection{六粒子、总能量 \(8E\)}
玻色组合等可能。
\begin{array}{c|ccccccccc}
E_i & 0 & 1 & 2 & 3 & 4 & 5 & 6 & 7 & 8\\ \hline
p(E_i) & 0.408 & 0.258 & 0.150 & 0.075 & 0.050 & 0.025 & 0.0167 & 0.00833 & 0.00833
\end{array}
\tsmarkcopy{52:22}{费米子情形只有三种组合，平均占据数相应改变，例如 \(n=2\) 时对应概率为 \(2/6\approx 0.333\)，\(n=1\) 时为 \(0.278\)。}"""
        self.check_fix(tex, r'\(p(0)=1/3\)，\(p(1)=5/18\)，\(p(2)=1/6\)')
        for a,b in [('0.258','0.259'),('0.278','0.280'),('六粒子','五粒子'),
                    ('三种','两种'),('只保留组合','按自旋加权'),('8E','9E'),('n=1','n=3')]:
            old = tex.replace(a,b)
            self.assertEqual(repair(old),old)

    maxwell = r"f(v)=4\pi\left(\frac{m_0}{2\pi kT}\right)^{3/2}v^2\exp\left(-\frac{m_0v^2}{2kT}\right)."

    def test_probability_event_scope(self):
        text = r"\tsmarkcopy{02:05}{速率的概率密度连续，取某值的概率为零；只有区间才有非零概率。}"
        self.check_fix(text, '区间概率由密度在该区间上的积分给出')
        for old in ('反例\n'+text, text.replace('速率','离散变量'), '“'+text+'”', '%'+text):
            self.assertEqual(repair(old), old)

    def test_peak_needs_shape_evidence(self):
        text = r"\tsmarkcopy{11:02}{温度升高时速率分布展宽。由于分布函数满足归一化条件，分布变宽时峰值一定降低。}"
        self.check_fix(self.maxwell+'\n'+text, r'f_T(v)=T^{-1/2}g(v/\sqrt{T})')
        for old in (text, self.maxwell+'\n混合气体'+text, self.maxwell+'\n\\section{其他}\n'+text,
                    self.maxwell.replace('v^2\\exp','v\\exp')+'\n'+text, '%'+self.maxwell+'\n'+text):
            self.assertEqual(repair(old), old)

    def test_normalization_respects_mass_convention(self):
        masses = "气体总质量 \\(m=Nm_0\\)。\n"
        proof = r"""
\subsection{高斯积分}
验证速率分布归一性：
\[
\int_0^{\infty}f(v)dv=4\pi(\frac{m}{2\pi k_BT})^{3/2}\int_0^\infty v^2e^{-\frac{mv^2}{2k_BT}}dv
\]
取 \(\alpha=\dfrac{m}{2k_BT}\)，积分结果
\[
4\pi(\frac{m}{2\pi k_BT})^{3/2}\frac{\sqrt{\pi}}{4\alpha^{3/2}}=1.
\]
另一个公式 \(\frac{m}{2k_BT}\)。"""
        text = masses+self.maxwell+proof
        fixed = repair(text)
        self.check_fix(text, r'\alpha=\dfrac{m_0}{2k_BT}')
        self.assertEqual(fixed.count(r'\frac{m_0}{2\pi k_BT}'), 2)
        self.assertIn(r'\frac{m_0v^2}{2k_BT}', fixed)
        self.assertTrue(fixed.endswith(proof.splitlines()[-1]))
        for old in (self.maxwell+proof, masses+proof, text.replace('高斯积分', '判断正误'),
                    text.replace('取 ', r'另设 \(m\) 为分子质量。取 '),
                    text.replace('=1.', '=2.'), text.replace('mv^2','mv^3'),
                    text.replace(r'\dfrac{m}{2k_BT}', r'm/(2k_BT)')):
            self.assertEqual(repair(old), old)
