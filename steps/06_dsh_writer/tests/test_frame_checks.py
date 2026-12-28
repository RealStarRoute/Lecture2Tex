"""Frame corrections must follow local formulae and nearby source material."""
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frame_checks import repair


LATITUDE = r"""\subsection{旋转地球}
纬度为 \(\phi\)，到轴距离为 \(R\cos\phi\)。万有引力指向地心，离心力垂直自转轴向外。
\tsmarkcopy{05:23}{两力夹角为 \(\phi\)，由余弦定理得重力大小}
\[F^2=F_{\text{引}}^2+F_{\text{惯}}^2-2F_{\text{引}}F_{\text{惯}}\cos\phi\]
"""
BOAT = r"""\subsection{质心水平方向}
系统不受水平外力，故质心的水平位置保持不变：
\[x_C=\frac{m_1x_1+m_2x_2}{M}=\frac{m_1x'_1+m_2x'_2}{M}\]
"""
WEDGE = r"""\subsection{光滑斜面}
对 \(m_1\)：水平方向受压力分量与惯性力，竖直方向重力与支持力平衡。
\[-F_N\sin\theta+m_1a_1=0.\]
\[F_N\sin\theta+m_2a_1=m_2a_2'\cos\theta.\]
\[F_N\cos\theta-m_2g=-m_2a_2'\sin\theta.\]
"""
GRAVITY = r"""\subsection{等效}
加速度方向一致，不能由“后引力”随位置变化解释，所以有争议。
引力场与加速参考系等效。这就是弱等效原理。引力的效果均可以等效为相对运动的效果。
"""
DEMO = r"""\subsection{加速度传感器}
\tsmarkcopy{01:11}{计步器将加速度变成电信号。}
\tsmarkcopy{02:12}{传感器读数。}
"""


class FrameChecks(unittest.TestCase):
    def test_verified_prose_only(self):
        src = LATITUDE + BOAT + WEDGE + GRAVITY
        fixed = repair(None, src)
        for part in (r"\pi-|\phi|", "初始水平总动量为零", r"滑块压力的竖直分量 \(F_N\cos\theta\)",
                     "潮汐效应", "自由落体", "仅凭方向不能判断"):
            self.assertIn(part, fixed)
        for pattern in (r"\\\[.*?\\\]", r"\\tsmarkcopy\{.*?\}"):
            self.assertEqual(re.findall(pattern, fixed, re.S), re.findall(pattern, src, re.S))
        self.assertEqual(fixed, repair(None, fixed))

    def test_mismatched_or_qualified_examples(self):
        for src in (
            LATITUDE.replace("纬度", "余纬角"),
            LATITUDE.replace("-2F", "+2F"),
            LATITUDE.replace("两力夹角", "反向延长线夹角"),
            LATITUDE.replace("两力夹角", "反例：两力夹角"),
            BOAT.replace("系统", "初始静止的系统"),
            BOAT.replace("位置", "速度"),
            BOAT.replace("x_C", "y_C"),
            BOAT.replace(r"\[", "  \\subsection{另一个例题}\n\\["),
            WEDGE.replace("光滑", "粗糙"),
            WEDGE.replace("m_2g", "m_1g"),
            WEDGE.replace("cos", "sin"),
            GRAVITY.replace("引力场", "局部引力场"),
            GRAVITY.replace("引力的效果", "并非引力的效果"),
            GRAVITY.replace("这就是", "辨析：这就是"),
            DEMO,
        ):
            with self.subTest(src=src):
                self.assertEqual(repair(None, src), src)

    def test_demo_is_grounded_in_local_asr(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            def run(text, time=105.1, unit=DEMO):
                data = {"segments": [
                    {"start": 86, "text": "三条线分别是x轴、y轴和z轴的加速度。"},
                    {"start": time, "text": text},
                ]}
                (root/"asr.json").write_text(json.dumps(data), encoding="utf-8")
                return repair(root, unit)
            sample = "从波动的周期得到运动频率，统计步数。"
            result = run(sample)
            self.assertIn(r"\tsmarkcopy{01:45}", result)
            self.assertIn("运动频率", result)
            self.assertNotIn("跌倒", result)
            self.assertEqual(run(sample, unit=result), result)
            self.assertIn("跌倒预警", run(sample+"信号更强时会警告是否摔倒。"))
            self.assertEqual(run(sample, time=160), DEMO)
            self.assertEqual(run(sample.replace("得到", "无法得到")), DEMO)
            self.assertEqual(run(sample.replace("步数", "时长")), DEMO)
            (root/"asr.json").write_text("[]", encoding="utf-8")
            self.assertEqual(repair(root, DEMO), DEMO)
