"""A mathematical veto must not become a substitute for positive dual review."""
import sys
import unittest
from pathlib import Path
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import content_review as cr


BAD = r"""若能量 \(\delta E>0\) 由系统 1 流向系统 2 时
\[
dS_{\text{tot}}=dS_1+dS_2=\left(\frac{\partial S_1}{\partial E_1}-\frac{\partial S_2}{\partial E_2}\right)\delta E
=\left(\frac{1}{T_1}-\frac{1}{T_2}\right)\delta E<0.
\]"""


def check(old, new, header="热力学"):
    before, after = [header]+old.splitlines(), [header]+new.splitlines()
    r = dict(start=2, end=len(after), old_start=2, old_end=len(before))
    return cr._patch_regression(dict(lines=before), dict(lines=after), r)


class Preflight(unittest.TestCase):
    def test_prefactor_must_agree_across_adjacent_displays(self):
        a = r"P(E>E_A)=\frac{\int_{E_A}^{\infty}n_E\,dE}{N}=A\exp\!\left(-\frac{E_A}{kT}\right)"
        b = a.replace("=A", "=").replace("kT",r"k_{\mathrm B}T")
        self.assertEqual(check(a,b,a)["regression_rule"],"activation_prefactor")
        self.assertIsNone(check(a,b,a+"，此处 A=1"))
        self.assertIsNone(check(a,b))
        self.assertIsNone(check(b,b,a))

    def test_entropy_sign_veto_cites_direction(self):
        for example in (BAD, BAD.replace("1", "a").replace("2", "b").replace("{a}", "{1}")):
            issue = check("旧推导", example)
            self.assertFalse(issue["accepted"])
            self.assertIn("dE_", issue["reason"])
            self.assertIn("流向", issue["evidence"])
            self.assertEqual(issue["regression_rule"], "transfer_direction")

    def test_no_inference_when_sign_ambiguous_or_counterexample(self):
        self.assertIsNone(check(BAD, "补充条件\n"+BAD))
        self.assertIsNone(check("旧推导", BAD, header="判断正误"))
        for case in (BAD.replace(">0", "<0"), BAD.replace("1 流向系统 2", "2 流向系统 1"),
                     BAD.replace("T_1", "T_2"), BAD.replace("能量", "功"),
                     "反例\n"+BAD, BAD.replace("流向", "交换")):
            self.assertIsNone(check("旧推导", case))

    def test_program_veto_is_only_for_new_proven_errors(self):
        old = r"定义元素的阶 $o(x)=\min\{i\in\mathbb Z_{>0}\mid x^i=1\}$"
        new = old.replace(">0", r"\geq 0")
        self.assertEqual(check(old, new)["regression_rule"], "order_positive")
        self.assertIsNone(check(new, new))
        self.assertIsNone(check(new, old))
        self.assertIsNone(check(old, "TODO"))

    def test_third_round_rebuild_keeps_mandatory_review(self):
        # Use the real patch workflow with a synthetic veto. One bad transaction is
        # discarded before voting. The surviving transaction still needs both votes
        # and whole-document review, including the unedited section.
        import test_local_patch as fixtures
        case = fixtures.AutoPatchRollbackTest()
        with fixtures._Workdir(fixtures._notes(case.BODY)) as work:
            line = fixtures._line_of(work.notes, "y=0")
            fault = check("旧推导", BAD)
            def regression(scan, staged, region):
                if region["old_start"] <= line <= region["old_end"]:
                    return fault
            with patch.object(cr, "_patch_regression", regression):
                rc, doc, calls = case._run(work, "wide-veto")
            self.assertEqual(rc, 1)
            self.assertEqual(calls["accept"], ["x=0","x=0"])
            self.assertTrue(doc["patch"]["partial_commit"])
            self.assertEqual(doc["coverage"]["scope"]["kind"], "full_document")
            self.assertIn("乙", calls["review"])
            self.assertEqual([x["quote"] for x in doc["confirmed_errors"]], ["y=0"])
            self.assertEqual(doc["patch"]["acceptance"][1]["acceptance"]["regression_rule"],
                             "transfer_direction")
