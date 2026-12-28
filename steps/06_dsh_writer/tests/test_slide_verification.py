"""No inference calls. Verify units and anti-clipping against independent inputs."""
from pathlib import Path
import sys
import unittest
import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from efficient_writer import check_display_arithmetic as check
from slide_context import chalk_set_box, expand_cut_ink, comparison_box


class SlideBounds(unittest.TestCase):
    def test_intersected_ink_expands_on_light_slides_only(self):
        frame = np.full((400,650,3),234,np.uint8)
        cv2.line(frame,(120,210),(510,210),0,4)
        pic = dict(source="trained-diagram",figure_mode="ppt-direct",
                   refine={"complete":False},bbox_refined=[20,80,420,300])
        recovered = expand_cut_ink(frame,pic)
        self.assertGreater(recovered.shape[1],490)
        self.assertLess(recovered.shape[1],550)
        self.assertIsNone(expand_cut_ink(255-frame,pic))
        self.assertIsNone(expand_cut_ink(frame,dict(pic,refine={"complete":True})))
        self.assertIsNone(expand_cut_ink(frame,dict(pic,bbox_refined=[-1,0,450,380])))

    def test_only_one_nested_set(self):
        frame = np.full((210,340,3),60,np.uint8)
        box = [0,0,340,210]
        cv2.circle(frame,(100,90),53,(200,200,200),1)
        self.assertIsNone(chalk_set_box(frame,box))
        cv2.circle(frame,(90,80),13,(200,200,200),1)
        l,t,r,b = chalk_set_box(frame,box)
        self.assertTrue(l<47 and t<37 and 153<r<200 and b>143)
        cv2.circle(frame,(240,90),44,(200,200,200),1)
        self.assertIsNone(chalk_set_box(frame,box))

    def test_identical_comparison_from_both_halves(self):
        frame = np.full((400,640,3),240,np.uint8)
        for x in (60,350):
            cv2.rectangle(frame,(x,70),(x+140,210),0,2)
        cv2.arrowedLine(frame,(240,140),(310,140),0,2,tipLength=.1)
        first=comparison_box(frame,(40,63,206,224))
        self.assertIsNotNone(first)
        self.assertEqual(first,comparison_box(frame,(345,64,495,214)))


class ThermalEvaluation(unittest.TestCase):
    def test_binomial_exact_count_with_rounding(self):
        expr = r"W(53)=\frac{100!}{53!\,47!}\approx8\times10^{27},"
        self.assertTrue(check(expr).endswith(r"8.4413\times10^{28},"))
        for safe in (check(expr), expr.replace("47!", "46!"), expr.replace("W(53)", "a+b"),
                     expr.replace("27","28"),expr.replace(",", "")+r"\times2"):
            self.assertEqual(check(safe),safe)
        self.assertIn(r"1.8476\times10^{5}",check(r"C=\frac{20!}{10!10!}\approx2\times10^{6}"))

    def test_sum_with_identical_formatted_units(self):
        src = "\\[\n" + r"S\approx8.51\,k_{\mathrm B}+13.93\,k_{\mathrm B}" + "\n" + r"=24.44\,k_{\mathrm B}.\]"
        self.assertEqual(check(src),src.replace("24.44","22.44"))
        for safe in (src.replace("13.93","a+13.93"),src.replace("B","C",1),src.replace("24.44","22.43")):
            self.assertEqual(check(safe),safe)

    example = r"""\[
\frac{N}{V}\frac{\hbar^3}{8(mk_{\mathrm B}T)^{3/2}}
=5.86\times10^{28}\,
\frac{(1.055\times10^{-34})^3}
{8\,(0.91\times10^{-30}\times0.086\times300\times1.6\times10^{-19})^{3/2}}
\approx 1.18\times10^{3}\not\ll1.
\]"""

    def test_equivalent_laws_across_chapters(self):
        from efficient_writer import _reconcile_distribution_laws as fix
        source = r"""f(E)=\frac{1}{e^{(E-\mu)/(k_BT)}+\eta},
其中 \(\eta\) 对费米--狄拉克分布、Maxwell--Boltzmann 分布、玻色--爱因斯坦分布分别取 \(+1\)、\(0\)、\(-1\)。
三种统计分布可统一写成
\[
f_i=\frac{1}{B\exp(\varepsilon_i/k_{\mathrm B}T)+1},
\]
其中分母末项分别取 \(+1\)（FD）、\(0\)（MB）、\(-1\)（BE）。单态平均占据数；对 FD 与 BE，它受 \(0\le f_i\le 1\) 约束，对 MB 则无此上界。"""
        result = fix(source)
        self.assertIn("仅 FD", result)
        self.assertIn(r"B=e^{-\mu/(k_BT)}", result)
        self.assertEqual(result,fix(result))
        for bad in ("E-","（FD）","Maxwell","单态平均占据数"):
            negative = source.replace(bad,"?")
            self.assertEqual(fix(negative),negative)

    def test_general_form_requires_sign_key_and_matching_law(self):
        import efficient_writer as writer
        body = r"""统一写出三种分布
\[
f_i=\frac{1}{B\exp(\varepsilon_i/k_BT)+1},
\]
分母中的常数项分别取：\(+1\) 对应 FD，\(0\) 对应 MB，\(-1\) 对应 BE。
\[
f_i=\frac{1}{B\exp(\varepsilon_i/k_{\mathrm B}T)+\eta},
\]
对 FD、MB、BE 分布，\(\eta\) 分别取 \(+1\)、\(0\)、\(-1\)。"""
        self.assertIn(r"k_BT)+\eta}",writer._reconcile_distribution_laws(body))
        for changed in (body.replace("FD、MB","MB、FD"),body.replace("k_BT","k_B")):
            self.assertEqual(writer._reconcile_distribution_laws(changed),changed)

    def test_reordered_joule_conversion_and_dimensioned_sum(self):
        swapped=self.example.replace(r"\times300","").replace(r"10^{-19}",r"10^{-19}\times300").replace("28}\\,","28}")
        fixed=check(swapped)
        self.assertIn(r"0.086\times10^{-3}\times1.6",fixed)
        self.assertEqual(check(fixed),fixed)
        for bad in (swapped.replace("1.6","1.3"),swapped.replace("19","20")):
            self.assertEqual(check(bad),bad)
        conversion=r"k_{\mathrm B}=0.086\,\mathrm{meV/K}=0.086\times1.6\times10^{-19}\,\mathrm{J/K}"
        self.assertIn(r"=0.086\times10^{-3}", check(conversion))
        total=r"\[S\approx 8.51k+13.93k=24.44k.\]"
        self.assertEqual(check(total),total.replace("24.44","22.44"))
        for bad in (total.replace("51k","51x"),total.replace("44k.","44k+2k.")):
            self.assertEqual(check(bad),bad)

    def test_verify_from_numeric_factors(self):
        out=check(self.example)
        self.assertIn(r"37.36\not",out)
        self.assertIn(r"0.086\times10^{-3}\times300",out)
        self.assertEqual(check(out),out)
        other=self.example.replace("5.86","2.93")
        self.assertIn(r"18.68\not",check(other))
        for altered in (self.example.replace(r"\not",""),self.example.replace("300","0"),
                        self.example.replace("1.055","6.626"),self.example.replace("hbar","h")):
            self.assertEqual(check(altered),altered)

    def test_log_sum_and_exponential_need_local_evidence(self):
        self.assertEqual(check(r"S\approx k(8.51+13.93)=24.44\,k"),r"S\approx k(8.51+13.93)=22.44\,k")
        a=r"e^{-\frac{a x^2}{kT}}"
        b=r"e^{-\frac{a x^2}}{kT}"
        self.assertEqual(check(b),b)
        self.assertEqual(check(a+" "+b),a+" "+a)
