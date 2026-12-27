"""按附近的公式、数值与裁片证据验证物理叙述。"""
import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from efficient_writer import (frequency_orders, normalize_transport,
                              reconcile_slide_readings, reconcile_thermodynamics)
from chapter_writer import grounded_caption


class ContextTest(unittest.TestCase):
    def test_judge_config_is_separate(self):
        import os
        from unittest.mock import patch
        from efficient_writer import _pair_config
        with patch.dict(os.environ, L2T_GATEWAY_URL="https://campus.invalid"):
            c = dict(base_url="https://campus.invalid/api/v1",extra_body={"stream": False})
            self.assertEqual(_pair_config(c)["extra_body"],{"purpose":"content_review","stream":False})
            self.assertNotIn("purpose", c["extra_body"])
            external = dict(c,base_url="https://campus.invalid.other.com/api/v1")
            self.assertIs(_pair_config(external),external)

    def test_oversized_review_does_not_discard_independent_edits(self):
        from efficient_writer import validated_physics_edits
        body = "热流密度是功率。\n" * 25
        raw = [f"L{i}|||热流密度是功率。|||热流密度是单位面积的功率。|||单位为瓦每平方米" for i in range(1,20)]
        extra = "L25|||热流密度是功率。|||热流密度是单位面积的功率。|||单位为瓦每平方米"
        stats = {}
        result = validated_physics_edits(body,"\n".join(raw+[extra]),stats)
        self.assertEqual([e["line"] for e in result["edits"]],[25])
        self.assertEqual(stats["precheck_rejected"][0]["lines"],list(range(1,20)))

    def test_volume_change_needs_energy_constraint(self):
        s = r"由 \(dE=T\,dS-p\,dV\) 可知。体积变化时微观状态数增多，对应熵增。"
        self.assertIn("固定内能", reconcile_thermodynamics(s))
        for alt in ("反例："+s, s.replace("-p", "+p")):
            self.assertEqual(alt,reconcile_thermodynamics(alt))

    def test_collision_parameter(self):
        from efficient_writer import hard_sphere_geometry
        raw = r"""\section{硬球碰撞}
两分子直径均为 \(a\)，碰撞条件是两分子中心距小于 \(a\)。
\[
\sigma=\pi a^2.
\]"""
        fixed = hard_sphere_geometry(raw)
        self.assertIn("碰撞参数",fixed)
        self.assertEqual(hard_sphere_geometry(fixed),fixed)
        for other in (raw.replace("硬球","软球"),raw.replace("两分子直径","错误说法：两分子直径"),
                      raw.replace("两分子直径","\\section{另一个模型}\n两分子直径"),
                      raw.replace(r"\sigma","A")):
            self.assertEqual(hard_sphere_geometry(other),other)

    def test_bit_reset_does_not_imply_a_bound_on_all_operations(self):
        raw = r"""兰道尔讨论一个比特的擦除。
\[
Q=kT\ln 2.
\]
这是一个下限，任何操作都无法低于它。"""
        self.assertIn("不可逆复位",reconcile_thermodynamics(raw))
        for other in (raw.replace("一个比特","一个寄存器"), raw.replace("这是","错误说法：这是"),
                      raw.replace("kT","k")):
            self.assertEqual(reconcile_thermodynamics(other),other)

    def test_orders(self):
        raw = (r"约 \(1.2\times10^{3}\,\mathrm{s^{-1}}\)。与常压的 \(1.3\times10^{8}\,\mathrm{s^{-1}}\)"
               " 相比，碰撞频率降低了约四个数量级。")
        fixed = raw.replace("四个","五个")
        self.assertEqual(frequency_orders(raw), fixed)
        for other in (fixed, "题设："+raw, raw.replace("降低","提高"),raw.replace("1.3","6.2"),
                      raw.replace("s^{-1}", "m",1)):
            self.assertEqual(frequency_orders(other), other)

    def test_condition(self):
        raw = "\\[\ndE=TdS-pdV\n\\]\n体积增大时，微观状态数增多，熵增加。"
        t = reconcile_thermodynamics(raw)
        self.assertIn("固定内能", t)
        for other in (t,raw.replace("TdS","T"),raw.replace("体积","绝热时体积")):
            self.assertEqual(reconcile_thermodynamics(other),other)

    def test_potential_is_conditional(self):
        note = "通常，为了保持熵不变而加入一个粒子，必须减少一些能量，所以按上述定义化学势是负的。这是具体情形。"
        pre = "化学势对应保持熵和体积不变时系统能量的变化。\n"
        self.assertIn("若增加粒子数", reconcile_thermodynamics(pre+note))
        self.assertEqual(reconcile_thermodynamics(note), note)
        text = pre + "原文：" + note
        self.assertEqual(reconcile_thermodynamics(text), text)

    def test_dimension(self):
        text = "金属电子的电导率与热导率之比在固定温度下近似为常数，称为维德曼–弗兰兹定律，其中的比例常数称为洛伦兹数。"
        fixed = reconcile_thermodynamics(text)
        self.assertIn(r"/(\sigma T)",fixed)
        for other in (fixed, "指出错误："+text, text.replace("固定温度下","低温")):
            self.assertEqual(reconcile_thermodynamics(other),other)
        s = "电流由电荷受电势驱动\n"+r"\["+"\n"+r"\vec j=-\sigma\frac{dU}{dz}"+"\n\\]\n"+r"其中 \(\mathrm{d}U/\mathrm{d}z\) 是电势梯度。"
        self.assertIn("j_z",normalize_transport(s))
        for t in (s.replace("d}z","d}y"),"反驳："+s):
            self.assertEqual(normalize_transport(t),t)

    def test_temperature_model_context(self):
        a = r"\(\theta_E\) 是爱因斯坦温度，可由声速估算或由热容数据拟合确定。"
        b = r"德拜温度 \(\theta_D\) 可用声速估算。"
        self.assertEqual(reconcile_thermodynamics(a),a)
        self.assertIn("不能直接确定",reconcile_thermodynamics(a+"\n"+b))
        self.assertEqual(reconcile_thermodynamics("给出匹配假设。"+a+"\n"+b),"给出匹配假设。"+a+"\n"+b)
        note = "这里 free 是指 TS，它对应环境所吸收的热与熵。"
        self.assertEqual(reconcile_thermodynamics(note),note)
        self.assertIn("系统从热浴吸收",reconcile_thermodynamics("系统的熵\n"+note))

    def test_current_in_list(self):
        from efficient_writer import current_components
        raw = r"""\item 扩散：
\[
j_n=-D\frac{\mathrm{d}\rho}{\mathrm{d}x};
\]
\item 电流：电势差引起电荷传递
\[
\vec{j}=-\sigma\frac{dU}{dx}.
\]
\end{itemize}"""
        self.assertEqual(current_components(raw), raw.replace(r"\vec{j}", "j_x"))
        for other in (raw.replace("}x", "}y"), raw.replace("电势差","三维电势差")):
            self.assertEqual(current_components(other), other)

    def test_scale_bounds(self):
        raw = r"""\[
(\Delta V)^{1/3}\gg\bar\lambda\gg d .
\]
这一条件保证小单元在宏观上足够小、在微观上又包含足够多的分子。"""
        self.assertIn("还应要求", reconcile_thermodynamics(raw))
        for other in (raw.replace("这一", "错误说法：这一"),raw.replace("(", "L \\gg (")):
            self.assertEqual(reconcile_thermodynamics(other), other)

    def test_independent_limits(self):
        raw = r"""\[
\lim_{T\to 0}(\Delta S)_T=0.
\]
该极限给出的是绝对常数；普朗克将其选为零，于是
\[
\lim_{T\to 0}S(T)=0.
\]"""
        fixed = reconcile_thermodynamics(raw)
        self.assertIn("等温熵差", fixed)
        self.assertEqual(reconcile_thermodynamics(fixed), fixed)
        for other in (raw.replace("S(T)", "F(T)"), raw.replace("该极限","错误说法：该极限"),
                      raw.replace(r"\Delta S","S")):
            self.assertEqual(reconcile_thermodynamics(other), other)

    def test_local_equilibrium_scales(self):
        raw = "局域平衡下，状态量在空间变化缓慢，即准静态条件。"
        self.assertIn("弛豫时间",reconcile_thermodynamics(raw))
        for lead in ["时间变化也慢。", "错误说法：", "假设不成立。"]:
            self.assertEqual(reconcile_thermodynamics(lead + raw), lead + raw)

    def test_visual(self):
        cap = "PPT：五个箭头，表示输运方向。"
        self.assertEqual(grounded_caption(cap,"无文字标注，只有箭头。"),"PPT：五个箭头。")
        self.assertEqual(grounded_caption(cap,"无文字标注，箭头与速度一致。"),cap)
        graphic = "\\includegraphics{pictures/test_context.png}\n"
        s = graphic+"图中以锅、火堆和手掌分别示意对流、热传导和热辐射。"
        v = {"pictures/test.png":"Convection 指向水，Conduction 指向锅柄，Radiation 火和手掌。"}
        self.assertIn("手柄导热",reconcile_slide_readings(s,v))
        self.assertEqual(reconcile_slide_readings(s,{}),s)
        self.assertEqual(reconcile_slide_readings(graphic+"\\section{新}\n"+s[len(graphic):],v),
                         graphic+"\\section{新}\n"+s[len(graphic):])
