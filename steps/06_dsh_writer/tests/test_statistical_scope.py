import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from statistical_language import repair


class DistributionScopeTest(unittest.TestCase):
    def fixed(self, source):
        result = repair(source)
        self.assertNotEqual(result, source)
        self.assertEqual(result, repair(result))
        self.assertEqual(result.count('{'), result.count('}'))
        self.assertEqual(source.count(r'\tsmarkcopy'), result.count(r'\tsmarkcopy'))
        return result

    def test_isothermal_atmosphere(self):
        case = r'\tsmarkcopy{14:01}{温度 \(T\) 一定时分子动能一定，只需考虑重力势能。}'
        source = '等温大气\n' + case
        self.assertIn('平均平动动能相同', self.fixed(source))
        for safe in (case, '判断正误\n'+source, source.replace('分子', '分子的平均'),
                     source.replace('分子', '并非分子'), source.replace('分子', '理想单能束中分子'),
                     source + '\n这种说法不正确。', r'\begin{problem}'+'\n'+source):
            self.assertEqual(repair(safe), safe)

    def test_random_particle_vs_nonempty_state(self):
        formula = r'P=\frac{\overline{n_i}}{N}\propto e^{-E_i/kT}'
        claim = '该比值表示该状态被粒子占据的概率。'
        self.assertIn('随机选取', self.fixed(formula+'\n'+claim))
        self.assertEqual(repair(claim), claim)
        other = formula.replace('{N}', '{M}')+'\n'+claim
        self.assertEqual(repair(other), other)

    def test_boltzmann_ratio(self):
        source = r"""在温度为 \(T\) 的平衡态下，任何系统的微观粒子在某一状态区间的粒子数与 \(e^{-E/kT}\) 成正比。
对能量分别为 \(E_1,E_2\) 的两个状态区间，粒子数之比为
\frac{n_2}{n_1}=e^{-(E_2-E_1)/kT}"""
        fixed = self.fixed(source)
        self.assertIn('经典玻尔兹曼', fixed)
        self.assertIn('状态数相等', fixed)
        self.assertTrue(fixed.endswith(source.splitlines()[-1]))
        weighted = source.replace('=e^', r'=\frac{g_2}{g_1}e^')
        self.assertEqual(repair(weighted), weighted)

    def test_quantum_signs(self):
        source = r"""\overline{n}_{BE}(E)=\frac{1}{Be^{E/(k_BT)}-1}
\overline{n}_{FD}(E)=\frac{1}{He^{E/(k_BT)}+1}
两式的区别在于分母中指数项前的符号：玻色分布为减号，费米分布为加号。"""
        self.assertIn('常数项符号不同', self.fixed(source))
        invalid = source.replace('+1', '-1')
        self.assertEqual(repair(invalid), invalid)

    def test_occupation_axis_and_shared_parameters(self):
        source = r"""f_i=\frac{1}{B\exp(\varepsilon_i/(k_BT))+\eta}
玻色、麦克斯韦、费米三种统计。纵轴为能量态 \(E\) 被占据的概率。
MB分布介于两者之间。"""
        fixed = self.fixed(source)
        self.assertIn('平均占据数', fixed)
        self.assertIn('分母为正', fixed)
        self.assertNotIn('只有', fixed)
        other = source.split('\n', 1)[1]
        self.assertEqual(repair(other), other)

    def test_velocity_shell(self):
        source = r"""速度空间
f(v)\propto
\text{分子具有速度 }\vec v\text{ 的概率}
\times\text{一个速率 }v\text{ 对应的速度矢量数}
\propto 4\pi v^2 e^{-mv^2/(2kT)}."""
        fixed = self.fixed(source)
        self.assertIn('概率密度', fixed)
        self.assertIn('球面面积', fixed)


if __name__ == '__main__':
    unittest.main()
