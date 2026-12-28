import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import review_policy as policy


@patch.dict(os.environ, L2T_GPU_ECONOMY="1")
class TestBoundary(unittest.TestCase):
    def check(self, equation, given="可逆时取等号。", **updates):
        lines = [given, r"\[", equation, r"\]"]
        item = dict(category="formula_error", tex_line=3, quote=equation, reason="排除了等号",
                    conclusion="不等式漏写等号", independent_votes=1, verified_votes=1,
                    agreement="focus", provenance="focus_review")
        item.update(updates)
        return policy.contextual_rebuttal(item, dict(lines=lines,section_at=lambda n: {"line":1}))

    def test_statement_must_in_fact_include_boundary(self):
        self.assertIn("0≤0",self.check(r"\oint\frac{\delta Q}{T}\le 0."))
        self.assertIn("5≥5",self.check(r"f(x)\geq 5", given="当 x=0 时取等号"))
        for eq in (r"\left(x\right)<0",r"x\leq y<0",r"x<0\le 1",r"x\ne 2\ge0",r"\frac{x\le0}{4}"):
            self.assertFalse(self.check(eq))
        for given in ("不可逆时不取等号","是否可逆时取等号？","对边界不能取等号。","判定"):
            self.assertFalse(self.check(r"f\le0", given))
        for updates in ({"reason":"方向错误"},{"independent_votes":2},{"quote":"f"},
                        {"conclusion":"不等号方向错误，且漏写等号"}):
            self.assertFalse(self.check(r"f\le0",**updates))
