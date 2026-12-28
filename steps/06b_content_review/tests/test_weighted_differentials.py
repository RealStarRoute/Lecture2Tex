"""Only repair the differential of the very same indexed product."""
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import content_review as cr
import local_patch as lp


class WeightedDifferentials(unittest.TestCase):
    source = r"U=\sum_{j}\epsilon_{j}\bar{N}_{j}=\sum_{j}\epsilon_{j}p_{j},"
    derivative = r"dU=\sum_j \epsilon_j\,dp_j+\sum_j p_j\,d\epsilon_j."
    bridge = r"\tsmarkcopy{02:12}{对上式求微分，得到}"

    def case(self, source=None, bridge=None, derivative=None):
        source = source or self.source
        raw = "\n".join([r"\begin{document}",r"\section{体系}",r"\[",source,r"\]",
                         bridge or self.bridge,r"\[",derivative or self.derivative,r"\]",
                         "独立结论不改。",r"\end{document}"]) + "\n"
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "notes.tex"
            file.write_text(raw, encoding="utf8")
            self.scan = cr.scan_notes(file)
        self.issue = dict(tex_line=4, quote=source, reason="右端遗漏一个求和权重", category="formula_error")
        self.cand, = lp.plan_ranges(self.scan, [self.issue])["candidates"]
        self.tier, self.targets = lp.extract_patch_targets(self.scan, self.cand, [self.issue])
        return self.cand["quote"]

    def apply(self, proposed, **kwargs):
        result, = lp.validate_targeted_patches(
            self.scan, self.cand, self.targets, [dict(target_id="T1", replacement=proposed)],
            tier=self.tier, **kwargs)
        return result["replacement"]

    def test_link_and_repair_using_existing_population_not_constant_weight(self):
        before = self.case()
        self.assertEqual(self.tier, "tier1_locked")
        self.assertEqual((self.targets[0]["start"], self.targets[0]["end"]), (3,9))
        for factor in [r"\epsilon_{j}w_j p_{j}", r"w_{j}\cdot\epsilon_j p_j",r"\epsilon_j p_j w_j"]:
            proposed = before.replace(r"\epsilon_{j}p_{j}",factor)
            result = self.apply(proposed)
            self.assertIn(r"\epsilon_j\,\mathrm{d}\bar{N}_j+\sum_j \bar{N}_j\,\mathrm{d}\epsilon_j", result)
            self.assertEqual(result.splitlines()[:5], proposed.splitlines()[:5])
            self.assertEqual(self.apply(result), result)
            self.assertEqual(self.apply("\n".join(proposed.splitlines()[:3])), result)
            self.assertEqual(lp.validate(self.scan,self.cand,dict(
                start_line=3,end_line=9,quote=before,replacement=proposed))["replacement"], result)

    def test_unambiguous_alias_with_distribution_subscript(self):
        original = self.case(
            source=r"X=\sum_k H_k\overline{m}_k=\sum_k H_k f_{FD/BE},",
            derivative=r"\mathrm{d}X=\sum_k H_k\,\mathrm{d}f+\sum_k f\,\mathrm{d}H_k.")
        updated = self.apply(original.replace("H_k f_", "H_k g_k f_"))
        self.assertIn(r"\mathrm{d}\overline{m}_k",updated)
        self.assertIn(r"\overline{m}_k\,\mathrm{d}H_k",updated)

    def test_protect_anchors_unreviewed_ranges_and_incomplete_repairs(self):
        original = self.case()
        proposed = original.replace(r"p_{j}",r"w_j p_j")
        with self.assertRaisesRegex(lp.PatchError, "未完成审稿"):
            self.apply(proposed,unreviewed_ranges=[(8,8)])
        with self.assertRaisesRegex(lp.PatchError, "时间戳"):
            self.apply(proposed.replace("02:12","02:13"))
        with self.assertRaisesRegex(lp.PatchError, "无权重项"):
            self.apply(proposed.replace("dp_j",r"d(w_jp_j)"))
        with self.assertRaisesRegex(lp.PatchError, "不能仅改上式"):
            lp.validate(self.scan,self.cand,dict(
                start_line=3,end_line=5,quote="\n".join(original.splitlines()[:3]),
                replacement="\n".join(proposed.splitlines()[:3])))
        correct = proposed.replace("dp_j",r"d(w_jp_j)").replace(r"p_j\,d",r"w_jp_j\,d")
        self.assertEqual(self.apply(correct),correct)

    def test_no_assumed_constant_or_new_symbols_without_alias(self):
        original = self.case(source=r"U=\sum_j \epsilon_j p_j.")
        with self.assertRaisesRegex(lp.PatchError, "未同步修改"):
            self.apply(original.replace("p_j.","w_j p_j."))

    def test_only_explicit_link_in_same_derivation(self):
        for changes in [dict(bridge="另设一个例子，求微分。"), dict(bridge="第二题"),
                        dict(derivative=self.derivative.replace("dU","dH")),
                        dict(derivative=self.derivative.replace("p_j","p_i")),
                        dict(derivative=self.derivative.replace("+","-"))]:
            self.case(**changes)
            self.assertNotIn("sum_products",self.cand)
            self.assertEqual(self.targets[0]["end"],5)


if __name__ == "__main__":
    unittest.main()
