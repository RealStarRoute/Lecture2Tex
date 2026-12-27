"""章界保留完整板书，按独立证据核对角度和等式截断。"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chapter_writer as chapters


class AdjacentPacketTest(unittest.TestCase):
    def test_display_and_multiline_ocr_remain_in_one_record(self):
        first = "10 speech asr:u03 下面验证这个等式。\n"
        row = "15 formula ocr:B1L2 \\[\nX=Y+Z\n\\]\n"
        last = "21 speech asr:u04 再看另一个例子。"
        text = first+row+last
        self.assertEqual(chapters.adjacent_packet(text, limit=len(first)+12), first+row)
        self.assertEqual(chapters.adjacent_packet(text, previous=True, limit=len(last)+12), row+last)
        self.assertEqual(chapters.adjacent_packet(text), text)
        big = first+row.replace("X","X"*750)+last
        self.assertEqual(chapters.adjacent_packet(big, limit=len(first)+10), first)
        self.assertEqual(chapters.adjacent_packet(big, previous=True, limit=len(last)+10), last)


class BalanceTermTest(unittest.TestCase):
    material = (r"31 formula ocr:B8L1 $W_a+W_b=\Delta K-W_c=\Delta K + \Delta U=\Delta H$"
                "\n35 speech asr:u5 保守力与势能有关，非保守内力另行处理。")
    body = r"""由功能原理可知
\[
W_a+W_b=\Delta K,\qquad
W_a+W_b=\Delta K+\Delta U=\Delta H.
\]
其中 \(W_b\) 是非保守内力做的功，\(\Delta U\) 是势能的变化量。"""

    def test_restore_exact_omitted_term_and_meaning(self):
        fix = chapters.restore_balance_term
        out = fix(self.body, self.material)
        self.assertIn(r"\Delta K-W_c,\qquad", out)
        self.assertIn(r"\(W_c\) 是保守内力做的功", out)
        self.assertEqual(fix(out, self.material), out)
        self.assertNotIn("是保守内力做的功", fix(self.body, self.material.splitlines()[0]))

    def test_keep_conditional_or_conflicting_chains(self):
        fix = chapters.restore_balance_term
        for source in (self.material.replace("-W_c", "+W_c"),
                       self.material.replace("formula ocr:", "speech asr:"),
                       self.material+"\n40 formula ocr:B8L2 $W_a+W_b=0$",
                       self.material.replace("W_c", "W_a"),
                       self.material.replace(r"\Delta H", r"\Delta G")):
            self.assertEqual(fix(self.body, source), self.body)
        for body in ("反例："+self.body, "忽略势能变化。"+self.body,
                     self.body.replace("W_b=", "W_x=", 1),
                     self.body.replace("+\\Delta U", "-\\Delta U"),
                     self.body.replace("K,", "K-W_c,")):
            self.assertEqual(fix(body, self.material), body)


class ProjectedAngleTest(unittest.TestCase):
    speech = "270.3 speech asr:u492 乘上 q 与 p3 方向夹角的正弦。"
    board = (r"321 formula ocr:B3L1 $T_y=qP_3 \sin\theta=P_3 b$"+"\n"
             r"322 text ocr:B3L2 $b=q\sin\theta$ 是转轴到作用线的距离。")
    intro = r"""原式 \(T=qP\sin\theta\)，\(\theta\) 是 \(\vec{q}\) 与 \(\vec{P}\) 的夹角。
将力 \(\vec{P}\) 分解，垂直于转轴的分量 \(\vec{P}_3\) 产生轴向力矩。于是"""
    formulas = r"""
\[
T_y=qP_3\sin\theta=P_3b,
\]
其中
\[
b=q\sin\theta
\]
是转轴到力作用线的距离。"""

    def test_resolve_same_symbol_from_neighbor_only_with_two_sources(self):
        proof = chapters.projected_angle(self.speech, following=self.board)
        self.assertEqual(proof, chapters.projected_angle(self.board, previous=self.speech))
        fix = chapters.restore_projected_angle
        body = self.intro+self.formulas
        out = fix(body, proof)
        self.assertIn(r"\(\theta\) 改指 \(\vec{q}\) 与 \(\vec{P}_3\) 的夹角", out)
        self.assertIn(r"转轴到分量 \(\vec{P}_3\) 作用线", out)
        self.assertEqual(fix(out, proof), out)
        for text in (body.replace("垂直", "平行"), body.replace("P_3b", "P_2b"),
                     body.replace("qP\\sin", "qR\\sin"), body+body):
            self.assertEqual(fix(text, proof), text)

    def test_no_angle_proof_when_detached_or_conflicting(self):
        proof = chapters.projected_angle
        self.assertIsNone(proof("无关章节", self.speech, self.board))
        for board in ("", self.board.replace("B3L1", "B4L1"), self.board.replace("P_3 b","P_2 b"),
                      self.board.replace("q\\sin","q\\cos")):
            self.assertIsNone(proof(self.speech, following=board))
        for speech in (self.speech.replace("270.3", "0"), self.speech.replace("p3", "p2"),
                       self.speech.replace("正弦", "余弦"), self.speech.replace("乘上", "不能乘上")):
            self.assertIsNone(proof(self.board, previous=speech))

    def test_right_hand_rule_only_for_signed_axis_component(self):
        proof = chapters.projected_angle(self.speech, following=self.board)
        intro = self.intro.replace("。于是", r"。设 \(\vec{q}\) 与 \(\vec{P}_3\) 的夹角为 \(\theta\)。")
        body = intro+self.formulas+r"""
\(T_y\) 按右手定则，由 \(\vec{q}\) 弯向 \(\vec{P}\)，沿转轴正向取正，逆向取负。"""
        fix = chapters.restore_projected_angle
        self.assertEqual(fix(body, proof), body.replace(r"弯向 \(\vec{P}\)",r"弯向 \(\vec{P}_3\)"))
        total = body.replace(r"\(T_y\)", r"\(T\)")
        self.assertEqual(fix(total, proof), total)


if __name__ == "__main__":
    unittest.main()
