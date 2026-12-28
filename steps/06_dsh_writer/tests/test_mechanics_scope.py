import sys
from pathlib import Path
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mechanics_scope import qualify_statements as fix


def stamp(s):
    return r"\tsmarkcopy{10:10}{" + s + "}"


class MechanicsScope(unittest.TestCase):
    def test_qualify(self):
        for s, term in [
            ("平均速度的大小与平均速率不等。", "不超过"),
            ("定轴转动中角动量沿轴分量保持不变。", "合外力矩"),
            ("力矩的功可写成力矩乘以角度的变化。", r"\int"),
            (r"其中 \(\Delta S_1v_1\) 与 \(\Delta S_2v_2\) 代表同一块液体，体积相等。","体积流量"),
        ]:
            original = stamp(s) + stamp("保留后文。")
            result = fix(original)
            self.assertIn(term, result)
            self.assertTrue(result.endswith(stamp("保留后文。")))
            self.assertEqual(fix(result),result)

    def test_negative(self):
        for s in ["平均速度的大小与平均速率不等吗？", "给出一个反例：平均速度的大小与平均速率不等。",
                  "定轴转动中角动量沿轴分量保持不变是否正确？", "流管出口压力与流速反向。"]:
            self.assertEqual(fix(stamp(s)),stamp(s))

    def test_torque(self):
        s = r"\item 进动方向取决于力矩。若使陀螺反向自转，\(\mathrm d\vec L\) 反号，进动方向反转。"
        self.assertEqual(fix(s),s)
        self.assertIn("不反向",fix("重力矩\n"+s))

    def test_variants_and_limits(self):
        for claim, cue in (
            ("平均速度大小和平均速率不相等。", "不超过"),
            ("在定轴转动时，角动量沿转轴的分量守恒。", "合外力矩"),
            ("力矩所做的功等于力矩乘以角位移。", "恒定"),
            (r"其中\(\Delta S_1 v_1\)和\(\Delta S_2 v_2\)表示同一块液体，体积相等。", "体积流量"),
            ("瞬心的加速度非零时，对瞬心的角动量定理需要计入瞬心平动带来的附加项。", "几何瞬心"),
        ):
            self.assertIn(cue, fix(stamp(claim)))
        for claim in (
            "平均速度的大小与平均速率不等只在部分情况下成立。",
            "平均速度的大小与平均速率不等，难道我们可以这么说。",
            "定轴转动中角动量沿轴分量保持不变需要什么条件。",
            "理想流体无粘滞性是不充分的条件，故内力不做功。",
            "其中 \\(\\rho g h\\) 项表示位置越深，压强未必越大。",
            "左侧截面和右侧截面箭头相反，出口压力 \\(p_2\\Delta S_2\\) 与速度 \\(v_2\\) 反向。",
        ):
            sample = stamp(claim) + stamp("右端面压力逆流动方向做负功。")
            self.assertEqual(fix(sample), sample)
        for prefix in (stamp("试判断："), "% ", "下面说法是否正确：\n"):
            sample = prefix + stamp("平均速度的大小与平均速率不等。")
            self.assertEqual(fix(sample), sample)

    def test_no_cross_topic_torque(self):
        sample = "重力矩\n\\section{磁场}\n" + r"\item 若使陀螺反向自转，\(\mathrm d\vec L\) 反号，进动方向反转。"
        self.assertEqual(fix(sample), sample)
        sample = sample.replace(r"\section{磁场}", "")
        self.assertIn("不反向", fix(sample))

    def test_image_evidence(self):
        import tempfile
        try:
            import cv2
            from PIL import Image, ImageDraw
        except ImportError:
            self.skipTest("需要 OpenCV 和 Pillow")
        figure = "\\begin{center}\n\\includegraphics{pictures/flow.png}\n\\end{center}\n"
        claim = stamp("图中黄色箭头表示流速场：左右两侧箭头呈逆时针旋转，中间箭头呈顺时针旋转，红色星号标出三个涡旋中心。")
        sample = figure + claim
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"pictures").mkdir()
            path = root/"pictures/flow.png"
            im = Image.new("RGB", (600, 200))
            draw = ImageDraw.Draw(im)
            for cx, sign in ((100, 1), (300, -1), (500, 1)):
                draw.ellipse((cx-6, 94, cx+6, 106),fill="red")
                for y, direction in ((60, sign), (140, -sign)):
                    for x in [cx-15, cx+15]:
                        draw.line((x-10,y,x+10,y),fill="yellow",width=2)
                        draw.polygon([(x+10*direction,y),(x+4*direction,y+4),(x+4*direction,y-4)],fill="yellow")
            im.save(path)
            result = fix(sample, root)
            self.assertIn("两侧箭头呈顺时针旋转，中间箭头呈逆时针旋转", result)
            self.assertEqual(fix(result, root),result)
            im.transpose(Image.Transpose.FLIP_LEFT_RIGHT).save(path)
            self.assertEqual(fix(sample, root),sample)
            for ref in ("../flow.png", "absent.png"):
                im.save(root/"flow.png")
                self.assertIn("判断旋向",fix(sample.replace("flow.png",ref),root))
            draw.rectangle((0,120,599,199),fill="black")
            im.save(path)
            self.assertIn("判断旋向",fix(sample,root))

    def test_oblique_wall_hint(self):
        problem = (r"\begin{problem}" "\n"
                   r"分子与器壁碰撞。（提示：在器壁上取面积元 \(\Delta S\)，"
                   r"以 \(\Delta S\) 为底面，取 \(v\,\Delta t\) 为高度，作一个斜棱柱。）"
                   "\n" r"\end{problem}")
        result = fix(problem)
        self.assertIn("斜棱长", result)
        self.assertIn(r"\(|v_n|\)", result)
        self.assertEqual(fix(result), result)
        for sample in (problem.replace("斜棱柱", "直棱柱"),
                       problem.replace("为底面", "的投影为底面"),
                       problem.replace("提示", "反例"),
                       problem.replace("为高度", r"\(\cos\theta\) 为高度"),
                       problem.replace("面积元", "法向速度分量"),
                       problem.replace(r"\begin{problem}", "例题")):
            self.assertEqual(fix(sample),sample)

    def test_projected_area_does_not_change(self):
        prefix = (stamp(r"在墙面上选取面元 \(\Delta S\)。")
                  + stamp(r"以 \(\Delta S\) 为底、沿速度方向长度为 \(v\Delta t\) 的斜柱体内，分子可撞墙。"))
        projection = r"底面在垂直于速度方向上的投影面积为 \(\Delta S\cos\theta\)，所以柱体体积为 \(\Delta S v\Delta t\cos\theta\)。"
        claim = stamp(r"斜柱体的高度等于 \(v\Delta t\)，" + projection)
        result = fix(prefix+claim)
        self.assertIn("斜棱长",result)
        self.assertIn(projection,result)
        self.assertEqual(fix(result),result)
        for sample in (claim, prefix.replace("墙面", "截面")+claim,
                       prefix.replace("为底","的投影为底")+claim,
                       prefix+claim.replace("等于", "是否等于"),
                       prefix+claim.replace(r"v\Delta t",r"v\Delta t\cos\theta")):
            self.assertEqual(fix(sample),sample)

    def test_thermal_part_of_reaction(self):
        question = (r"\begin{problem}" "\n" r"某分子分解成两种气体，忽略振动自由度。" "\n" r"\end{problem}" "\n")
        solution = stamp("计算平动自由度、转动自由度。") + stamp("内能的变化量为：") + "\n" + r"\[\Delta U=RT\]"
        result = fix(question+solution)
        self.assertIn("仅计分子平动和转动", result)
        self.assertIn("基态能差", result)
        self.assertEqual(fix(result),result)
        self.assertTrue(result.endswith(r"\[\Delta U=RT\]"))
        for sample in (solution, question.replace("分解成", "与其余物质混合成")+solution,
                       question.replace("忽略", "考虑")+solution,
                       question+solution.replace("计算", "已计入化学键能，计算"),
                       question+r"\section{冷却}"+solution,
                       question+solution.replace("RT", "E_0")):
            self.assertEqual(fix(sample),sample)
