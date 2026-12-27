"""同一面积的直径、半径两种表示，补丁前后须保持等价。"""
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import review_policy as policy


class PatchGeometryTests(unittest.TestCase):
    lead = r"\tsmarkcopy{11:03}{若两分子直径分别为 \(d_1,d_2\)，接触时球心距为 \(d_1+d_2\)，碰撞截面为}"
    old = r"\sigma=\pi\left(\frac{d_1+d_2}{2}\right)^2=\frac14\pi(d_1+d_2)^2."
    wrong = r"\sigma=\pi\left(d_1+d_2\right)^2."
    tail = r"\tsmarkcopy{11:09}{若用半径 \(a_1,a_2\) 表示，则 \(\sigma=\pi(a_1+a_2)^2\)。}"

    def check(self, old, new, before="", after=""):
        top = before.splitlines()
        lines = top + new.splitlines() + after.splitlines()
        scan = dict(lines=lines, body_start=1, section_at=lambda _: dict(line=1,title="几何"))
        vote = json.dumps({"decision": "fixed", "proof": "L3 重新核对改动后的公式与量纲，判断已解决。"})
        first = Mock(return_value=vote)
        second = first.second_judge = Mock(return_value=vote)
        answer = policy.acceptance(dict(quote="被引算式",category="formula_error"), scan,
                                   len(top)+1, len(top)+len(new.splitlines()), first, previous_body=old)
        for judge in (first, second):
            self.assertEqual(judge.call_count, int(answer["accepted"]), answer)
        return answer

    def test_equivalent_forms_cannot_be_detached_by_a_local_patch(self):
        for a, b in ((self.old, self.wrong), (self.old, self.old.replace("14", "12")),
                     (self.old, self.old.replace("{2}", "{3}"))):
            old = "\n".join((self.lead, r"\[", a, r"\]"))
            new = old.replace(a,b)
            answer = self.check(old, new, after=self.tail)
            self.assertFalse(answer["accepted"])
            self.assertIn("直径", answer["reason"])
            self.assertIn("半径", answer["reason"])
        result = self.check(self.old, self.wrong, self.lead+"\n\\[", "\\]\n"+self.tail)
        self.assertIn("4",result["reason"])

    def test_different_symbols_and_radius_side_change(self):
        old = r"""设两圆的直径为 \(D_{i},D_{j}\)，以两半径之和为半径作圆，面积为
\[
S=\dfrac{1}{4}\pi(D_{i}+D_{j})^{2}
\]
改用半径 \(r_{i},r_{j}\) 表示，则 \(S=\pi(r_{i}+r_{j})^2\)。"""
        bad = old.replace(r"S=\pi",r"S=2\pi")
        self.assertFalse(self.check(old,bad)["accepted"])
        self.assertTrue(self.check(bad,old)["accepted"])
        self.assertTrue(self.check(old,old.replace(r"\dfrac{1}{4}\pi",r"\frac14\pi"))["accepted"])

    def test_keep_both_reviewers_for_ambiguous_or_independent_cases(self):
        old = "\n".join((self.lead, r"\[", self.old, r"\]"))
        bad = old.replace(self.old,self.wrong)
        for tail in ("", self.tail.replace(r"\sigma", "B"), self.tail.replace("a_2)^2","a_3)^2"),
                     self.tail.replace("半径", "另一组的半径"), self.tail.replace("若用","不能用"),
                     self.tail.replace("若用","反例：若用"), r"\section{另一个问题}"+"\n"+self.tail):
            self.assertTrue(self.check(old,bad,after=tail)["accepted"],tail)
        self.assertTrue(self.check(old,bad.replace("直径分别","半径分别"),after=self.tail)["accepted"])
        self.assertTrue(self.check(bad,old,after=self.tail)["accepted"])
        fixed = old.replace(r"球心距为 \(d_1+d_2\)", r"球心距为 \((d_1+d_2)/2\)")
        self.assertTrue(self.check(old,fixed,after=self.tail)["accepted"])

    def test_same_units_and_consecutive_derivation_required(self):
        start = self.lead + "\n" + r"\["
        finish = r"\]" + "\n" + self.tail
        for before in ("反例\n"+start, start.replace("直径", "以厘米为单位的直径"),
                       start.replace("直径", "半径"), start.replace("d_1,", "d_2,")):
            self.assertTrue(self.check(self.old, self.wrong, before, finish)["accepted"])
        self.assertTrue(self.check(self.old, self.wrong, start, finish.replace("若用","另题，若用"))["accepted"])
        equivalent = r"\sigma=\frac{\pi}{4}(d_2+d_1)^{2}."
        self.assertTrue(self.check(self.old, equivalent, start, finish)["accepted"])
        self.assertFalse(self.check(equivalent, self.wrong, start, finish)["accepted"])

    def test_coefficients_must_be_unambiguous_positive_rationals(self):
        for form in (r"3\frac12\pi(u+v)^2", r"\pi(u+v+w)^2", r"\pi(u-v)^2",
                     r"\pi(u+v)^2/0", r"\pi(\frac{u+v}{2+3})^2", r"\pi(u+v)^2+x"):
            self.assertIsNone(policy._area_factor(form, ("u", "v")), form)
