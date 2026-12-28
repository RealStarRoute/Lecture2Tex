"""局部代入的等价性必须由原式证明，不能靠撤销同类警告来通过。"""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from review_policy import contextual_rebuttal


@patch.dict(os.environ, L2T_GPU_ECONOMY="1")
class ScalarSubstitution(unittest.TestCase):
    intro = r"将上式乘以热容，并代入 \(\frac{m}{M}C_{V,m}\,\mathrm{d}T=-p\,\mathrm{d}V\)，得"
    previous = r"=\dfrac{m}{M}R\,\mathrm{d}T\cdot C_{V,\mathrm{m}}"
    result = r"=-Rp\,\mathrm{d}V."

    def check(self, intro=None, previous=None, result=None, **kw):
        lines = [intro or self.intro, r"\[", "A", previous or self.previous, result or self.result, r"\]"]
        item = dict(category="formula_error", tex_line=5, quote=lines[4], check_type="algebraic_derivation",
                    reason="代入后缺少 m/M", conclusion="右端漏掉 m/M 因子", independent_votes=1,
                    verified_votes=1, agreement="focus", provenance="focus_review")
        item.update(kw)
        return contextual_rebuttal(item, dict(lines=lines,section_at=lambda n: {"line":1}))

    def test_product_proof(self):
        self.assertIn("同乘 R", self.check())
        self.assertIn("同乘 k", self.check(previous=self.previous.replace("R","k"),
                                         result=self.result.replace("R","k")))

    def test_refuse_bad_proof(self):
        for prev in [self.previous.replace("R",""), self.previous.replace("m}","n}"),
                     self.previous.replace("C_{V,","C_{p,"), self.previous+"+R", self.previous+"R"]:
            self.assertFalse(self.check(previous=prev))
        for line in [r"=Rp\,\mathrm{d}V",r"=-Rp\,\mathrm{d}T",r"=-p\,\mathrm{d}V",
                     r"=-R\frac{m}{M}p\,\mathrm{d}V"]:
            self.assertFalse(self.check(result=line))
        self.assertFalse(self.check(intro="错误示范："+self.intro))
        self.assertFalse(self.check(intro=self.intro.replace("代入","考察")))
        self.assertFalse(self.check(conclusion="漏掉m/M且符号错"))
        self.assertFalse(self.check(reason="缺少m/n"))
        self.assertFalse(self.check(independent_votes=2))
        self.assertFalse(self.check(conclusion=None))
        self.assertFalse(self.check(result=self.result.replace("R", r"\leftR")))
