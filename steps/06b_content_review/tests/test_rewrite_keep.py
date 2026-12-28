"""整节回传压缩只改变传输形式，不能绕过候选校验。"""
import os
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import content_review as review
import local_patch as lp
from tests.test_local_patch import _Workdir, _err, _notes


@patch.dict(os.environ, L2T_GPU_ECONOMY="1")
class KeepRowsTest(unittest.TestCase):
    def setUp(self):
        rows = [r"\begin{example}", "化简平方差", r"\end{example}", "",
                *[rf"\tsmarkcopy{{01:{i:02d}}}{{推导第{i}项，按原题条件继续计算。}}  " for i in range(12)],
                r"\[", "a^2-b^2 = (a+b)^2", r"\]", "以上为计算结果。"]
        self.rows = rows
        self.work = _Workdir(_notes("\\section{例题}\n" + "\n".join(rows) + "\n"))
        self.addCleanup(self.work.close)
        self.scan = review.scan_notes(self.work.notes)
        self.errors = [_err(21)]
        self.unit, = lp.rewrite_ranges(self.scan, self.errors)["candidates"]
        self.response = "<<<TEX\n@@KEEP L4-L20@@\na^2-b^2 = (a+b)(a-b)\n@@KEEP L22-L23@@\n>>>END"

    def test_expanded_patch_is_identical(self):
        prompt = lp.rewrite_messages(self.unit, self.errors)[1]["content"]
        self.assertIn("@@KEEP", prompt)
        for line in self.rows:
            self.assertIn(line, prompt)
        full = "<<<TEX\n" + self.unit["quote"].replace("(a+b)^2", "(a+b)(a-b)") + "\n>>>END"
        parsed = lp.parse_rewrite(self.unit, self.response)
        self.assertEqual(parsed, lp.parse_rewrite(self.unit, full))
        validated = lp.validate(self.scan, self.unit, parsed)
        self.assertEqual(validated["replacement"], full.split("\n", 1)[1].rsplit("\n", 1)[0])

    def test_bad_intervals_unmodified_and_anchor_loss(self):
        for invalid in ("@@KEEP L3-L20@@", "@@KEEP L20-L4@@", "@@KEEP L4-L24@@",
                        "@@keep L4-L20@@", "@KEEP L4-L20@", "@@KEEP L4-L20",
                        "@@KEEP L4-L10@@\n@@KEEP L10-L20@@", "@@KEEP L4-L20@@ignored",
                        "@@KEEP L4-L19@@\n@@KEEP L6-L6@@", "@@KEEP L4-L12@@"):
            with self.subTest(invalid=invalid), self.assertRaises(lp.PatchError):
                lp.parse_rewrite(self.unit, self.response.replace("@@KEEP L4-L20@@", invalid))
        with self.assertRaises(lp.PatchError):
            lp.parse_rewrite(self.unit, "<<<TEX\n@@KEEP L4-L23@@\n>>>END")
        with self.assertRaises(lp.PatchError):
            lp.parse_rewrite(self.unit, self.response.removesuffix("\n>>>END"))

    def test_restored_patch_still_checked(self):
        for changed in (r"\input{x}", r"\begin{align}"):
            parsed = lp.parse_rewrite(self.unit, self.response.replace("(a+b)(a-b)", changed))
            with self.assertRaises(lp.PatchError):
                lp.validate(self.scan, self.unit, parsed)

    def test_default_mode_unchanged(self):
        with patch.dict(os.environ, L2T_GPU_ECONOMY="0"):
            self.assertNotIn("@@KEEP", lp.rewrite_messages(self.unit, self.errors)[1]["content"])
            with self.assertRaises(lp.PatchError):
                lp.parse_rewrite(self.unit, self.response)
