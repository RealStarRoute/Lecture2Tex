import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from thermal_checks import repair_canonical


class DistributionTest(unittest.TestCase):
    def test_relative_speeds(self):
        src = r"""以 \(v_{\mathrm p}\) 为基准，
\bar v=\sqrt{\frac4\pi}\,v_{\mathrm p}\approx1.60\,v_{\mathrm p},\qquad
\sqrt{\overline{v^2}}=\sqrt{\frac32}\,v_{\mathrm p}\approx1.73\,v_{\mathrm p},
\bar v\approx1.60\sqrt{\frac{RT}{M}}."""
        out = repair_canonical(src)
        self.assertEqual(out, src.replace("1.60", "1.128", 1).replace("1.73", "1.225"))
        self.assertEqual(repair_canonical(out), out)
        self.assertEqual(repair_canonical("反例：" + src.splitlines()[0] + src.splitlines()[1]),
                         "反例：" + src.splitlines()[0] + src.splitlines()[1])

    def test_distribution(self):
        src = r"""经典正则系综的粒子按微观状态的分布，即在某一状态区间的粒子数与 \(e^{-\varepsilon/kT}\) 成正比。
对某个粒子而言，具有能量 \(\varepsilon_i\) 的概率，或者说该能级被粒子占据的概率为
\[P_i=\frac{\overline{n_i}}{N},\]
各能级满足 \(N=\sum_iN_i,E=\sum_i\varepsilon_iN_i\) 这两个条件，平均粒子数分布与概率分布即由此确定。
概率拟合模型中有归一化常数，考虑可分辨粒子。在温度固定时，粒子数增多只改变归一化常数，不改变负指数曲线的形状。"""
        out = repair_canonical(src)
        for term in ("态密度", "至少有一个", "统计权重", "归一化常数与粒子数无关"):
            self.assertIn(term, out)
        self.assertEqual(repair_canonical(out), out)
        for line in src.splitlines()[-2:]:
            tail = line.split("，")[-1]
            self.assertEqual(repair_canonical(tail), tail)

    def test_intervals(self):
        s = r"速率密度 \(f(v)\)，单点概率为零；只有有限区间才有非零概率。"
        self.assertIn("无界区间", repair_canonical(s))
        self.assertEqual(repair_canonical("反例：" + s), "反例：" + s)
        other = s.replace("速率", "其他")
        self.assertEqual(repair_canonical(other), other)

    def test_evidence(self):
        src = r"历史上的科研发展顺序为：先由 \(E_k=\dfrac12mv^2\) 得到动能，再拓展为 \(E=E_k+E_p\)，最后到速度分布。但从逻辑顺序看，能量更基本。"
        lines = ["历史上的科研发展顺序", "逻辑顺序上先推导出能量分布再推论得到速度和速率分布", "mv^2", "E=E_k+E_p"]
        with tempfile.TemporaryDirectory() as d:
            rows = [dict(text=l, board="a", src="ocr:board") for l in lines]

            def run():
                Path(d, "fuse.json").write_text(json.dumps({"sections": [{"blocks": rows}]}))
                return repair_canonical(src, d)

            self.assertIn("先由速度分布", run())
            rows[-1]["board"] = "b"
            self.assertEqual(run(), src)
            self.assertEqual(repair_canonical(src), src)


if __name__ == "__main__":
    unittest.main()
