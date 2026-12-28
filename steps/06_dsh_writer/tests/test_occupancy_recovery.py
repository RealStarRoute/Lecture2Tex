"""分票例题的截断题干和重复枚举。只用小规模、不同于实测的参数。"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import efficient_writer as writer


EVIDENCE = """本章完整证据
2.5 text ocr:B001L001 例：5排，3个人，4张票，规则：一张票向上挪一排，票得
3.0 text ocr:B002L001 (3)
3.0 text ocr:B002L002 (6)
4.0 text ocr:B002L003 $2E$
4.0 text ocr:B002L004 (3)
4.0 text ocr:B002L005 (3)
4.5 speech asr:u21 这样的题做过作业应该很熟悉。
5.0 text ocr:B003L001 Out of 4 arrangements (15 microstates)
"""
MARKER = "%%EXACT-COUNTS%%"
INTRO = r"""\subsection{能级排列与微观态计数}
考虑 \(5\) 个能级，共有 \(3\) 个粒子。一张票使粒子上移一排。粒子可分辨。

若粒子不可分辨，同一分布只算一次。

"""
ENUMERATION = r"""对能级分布逐一计数，表中给出微观态数。

\begin{center}
\begin{tabular}{ccc}
能级分布 & 总能量 & 微观态数\\
\(3\) & \(0E\) & \(1\)\\
\(2+1\) & \(1E\) & \(3\)\\
\end{tabular}
\end{center}
各个分布的微观态数为
\[
(3),(3),(3),(3).
\]
把全部微观态数相加，得到
\[
3+6+3+3=15.
\]
"""
TAIL = r"""因此各分布的概率应按权重计算。
\subsection{平均粒子数}
接下来计算平均值。
%%FIG7%%
\begin{exercise}另一道题的分配方式。\end{exercise}
% END-CHAPTER"""


class OccupancyRecoveryTest(unittest.TestCase):
    def test_quantum_counts_have_separate_ensemble_weights(self):
        source = """本章完整证据
1 text ocr:B001L001 前面的例子：3个粒子分布在3E
1 text ocr:B001L002 量子粒子不可分辨
1 text ocr:B001L003 玻色子
1 text ocr:B001L004 费米子
1 text ocr:B001L005 每个能级上最多允许有2个粒子"""
        proof = writer.quantum_count_evidence(source)
        # (3,0,0), (2,1,0), (1,1,1). Last violates cap. Spin weights 2 and 8.
        self.assertIn('3态，各层总人数[3, 4, 1, 1]',proof)
        self.assertIn('2态，各层总人数[3, 1, 1, 1]',proof)
        self.assertIn('10态，各层总人数[12, 8, 8, 2]',proof)
        self.assertIn(proof,writer.writing_checks(source))
        for alt in [source.replace('B001L003','B002L003'),source.replace('3E','80E'),
                    source.replace('2个','1个'),source.replace('3E','3E，不等距'),source+'\n'+source]:
            self.assertFalse(writer.quantum_count_evidence(alt))

    def test_packet_title_echo_and_editor_spacing(self):
        heading = "【包1】例：5排，3个人，4张票，规则：一张票向上挪…  板书 ['boards/b00e00_s01.png']\n"
        echoed = EVIDENCE.replace("2.5 text", heading+"2.5 text")
        for text in (echoed, echoed.replace("，", ", ").replace("规则：", "规则: ")):
            self.assertEqual(writer._occupancy_args(text), (3, 4))
        for bad in (echoed.replace("5排", "6排", 1),
                    echoed.replace("挪…", "挪一排，允许留票…"),
                    echoed.replace("2.5 text", "【包2】其他\n2.5 text"),
                    echoed.replace("票得", "票得全部留着")):
            self.assertIsNone(writer._occupancy_args(bad))

    def test_clipped_rule_needs_all_weights_and_both_counts(self):
        table = writer.occupancy_check(EVIDENCE, render=True)
        self.assertEqual(table, writer.occupancy_table(3, 4))
        self.assertIn("4票", writer.occupancy_check(EVIDENCE))
        for bad in (EVIDENCE.replace("票得", "允许剩余"), EVIDENCE.replace("票得", "不必全部用完"),
                    EVIDENCE.replace("票得", "票得\n允许留票"),
                    EVIDENCE.replace("票得", "票得\n另一道题"),
                    EVIDENCE.replace("4 arrangements", "3 arrangements"),
                    EVIDENCE.replace("15 microstates", "16 microstates"),
                    EVIDENCE.replace("(3)", "(2)", 1).replace("(6)", "(7)"),
                    EVIDENCE.replace("(3)", "", 1),
                    EVIDENCE.replace("5排", "6排"),
                    EVIDENCE.replace("(6)", "本章完整证据\n(6)")):
            with self.subTest(bad=bad):
                self.assertFalse(writer.occupancy_check(bad))

    def test_replace_only_corroborated_enumeration(self):
        for intro in (INTRO, INTRO + MARKER + "\n"):
            result = writer.expand_counts(intro + ENUMERATION + TAIL, EVIDENCE)
            self.assertIn("若粒子不可分辨", result)
            self.assertEqual(result.count("合计（4 种） & 15"), 1)
            self.assertNotIn("总能量 & 微观态数", result)
            self.assertNotIn("(3),(3),(3),(3)", result)
            self.assertTrue(result.endswith(TAIL))
            self.assertNotIn(MARKER, result)

    def test_unrelated_or_structurally_ambiguous_not_removed(self):
        for bad in (INTRO.replace("5", "8") + ENUMERATION,
                    INTRO.replace("一张票", "总共6张票，一张票") + ENUMERATION,
                    INTRO.replace("考虑", r"\begin{exercise}考虑") + ENUMERATION + r"\end{exercise}",
                    INTRO + ENUMERATION.replace("逐一计数", "列举实测值"),
                    INTRO + ENUMERATION.replace("3+6+3+3", "3+4+5+3"),
                    INTRO + ENUMERATION.replace("各个分布", "%%FIG3%%\n各个分布"),
                    INTRO + ENUMERATION.replace("各个分布", "另一个问题的各个分布"),
                    INTRO + ENUMERATION.replace("各个分布", r"\label{keep}各个分布"),
                    INTRO + ENUMERATION.replace("各个分布", r"\subsection{新题}各个分布")):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                writer.expand_counts(bad + TAIL, EVIDENCE)

    def test_marker_cannot_coexist_with_an_unverified_answer_table(self):
        with self.assertRaises(ValueError):
            writer.expand_counts(INTRO + MARKER + "\n" + ENUMERATION.replace("=15", "=12") + TAIL, EVIDENCE)
        later = "\\begin{exercise}\n" + ENUMERATION + "\\end{exercise}"
        self.assertTrue(writer.expand_counts(INTRO + MARKER + "\n" + later, EVIDENCE).endswith(later))

    def test_normal_expansion_from_clipped_and_complete_rule_is_identical(self):
        draft = INTRO + MARKER + "\n" + TAIL
        self.assertEqual(writer.expand_counts(draft, EVIDENCE),
                         writer.expand_counts(draft, EVIDENCE.replace("票得", "票得全部用完")))
        # 唯一题干、完整权重和数目必须属于同题；不同参数不共用核算结果。
        self.assertFalse(writer.occupancy_check(EVIDENCE + "\n例：3排，2个人，2张票"))
