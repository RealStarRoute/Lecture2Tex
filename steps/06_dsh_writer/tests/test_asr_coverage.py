"""Offline contract tests for local, evidence-only ASR omission hints."""
from copy import deepcopy
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from asr_coverage import find_asr_coverage_gaps


def source(*texts):
    return {"sections": [{"id": 4, "blocks": [
        {"kind": "speech", "src": f"asr:u{i}", "text": text,
         "t": 3610 + 4*i, "t_span": [3610 + 4*i, 3613 + 4*i]}
        for i, text in enumerate(texts)
    ]}]}


ROTATION = source("角动量守恒。", "收拢双手会改变转动惯量。", "转动惯量改变时角动量仍不变。")
NOTES = r"\tsmarkcopy{59:58}{介绍参考系。}\tsmarkcopy{1:15:20}{转动惯量和角动量的例子。}"


class TestAsrCoverage(unittest.TestCase):
    def test_local_not_global_and_evidence_only(self):
        original = deepcopy(ROTATION)
        gap, = find_asr_coverage_gaps(ROTATION, NOTES)
        self.assertEqual(gap["section_id"], 4)
        self.assertEqual(gap["after_line"], 1)
        self.assertEqual(gap["t_span"], [3610, 3621])
        self.assertEqual(gap["sources"], ["asr:u0", "asr:u1", "asr:u2"])
        self.assertEqual(gap["evidence"], [b["text"] for b in original["sections"][0]["blocks"]])
        self.assertEqual(ROTATION, original)

    def test_well_covered_or_rephrased(self):
        words = source("能级发生变化。", "热量影响统计分布。", "能级和统计分布共同变化。")
        gap, = find_asr_coverage_gaps(words, NOTES)
        self.assertEqual(set(gap["terms"]), {"能级", "统计分布"})
        for note in (r"布居数改变", r"能谱变化", r"\[E=\sum_i n_i\varepsilon_i\]"):
            self.assertEqual(find_asr_coverage_gaps(words, NOTES + r"\tsmarkcopy{1:00:10}{" + note + "}"), [])
        self.assertEqual(find_asr_coverage_gaps(ROTATION, "本文讨论转动惯量。"), [])

    def test_generic_speech_lists_and_duplicate_evidence_are_not_explanations(self):
        for row in ("体积和温度都变化", "角动量与转动惯量", "热容量就是热容"):
            self.assertEqual(find_asr_coverage_gaps(source(row, row, row), NOTES), [])
        for edit in ({"kind": "text"}, {"src": "asr:u0"}, {"t": 4200}, {"t": None}):
            data = deepcopy(ROTATION)
            data["sections"][0]["blocks"][-1].update(edit)
            self.assertEqual(find_asr_coverage_gaps(data, NOTES), [])

    def test_contiguous_speech_across_slides_and_nonrendered_comment(self):
        data = deepcopy(ROTATION)
        data["sections"].append({"id": 5, "blocks": [data["sections"][0]["blocks"].pop()]})
        self.assertEqual(len(find_asr_coverage_gaps(data, "% 角动量\n"+ NOTES)), 1)
        self.assertEqual(find_asr_coverage_gaps(data, ""), [])


if __name__ == "__main__":
    unittest.main()


class SpokenDerivation(unittest.TestCase):
    def test_product_requires_terms_direction_and_safe_anchor(self):
        from energy_signs import restore_spoken_derivation
        text = "\\tsmarkcopy{07:24}{本节小结}\n\n\\section{下一节}"
        speech = ["内能写成能级乘以粒子数，两个相乘是不是？", "热量流入系统使统计分布变化。",
                  "外界对系统做功使能级变化。"]
        gap = {"terms": ["统计分布", "能级", "内能"], "after_line": 1, "t_span": [450, 480], "evidence": speech}
        revised = restore_spoken_derivation(text, [gap])
        self.assertIn(r"\tsmarkcopy{07:30}", revised)
        self.assertIn(r"\sum_i n_i\,d\varepsilon_i", revised)
        self.assertEqual(restore_spoken_derivation(revised, [gap]), revised)
        for messages in [speech[1:], speech[:-1], ["反例"]+speech, speech+["这个说法不对"]]:
            self.assertEqual(restore_spoken_derivation(text, [dict(gap, evidence=messages)]), text)
        unclosed = text.replace("本节小结", r"\begin{example}")
        self.assertEqual(restore_spoken_derivation(unclosed, [gap]), unclosed)
