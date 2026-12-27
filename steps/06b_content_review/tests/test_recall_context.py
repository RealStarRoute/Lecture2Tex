"""跨块只读提示的离线测试，使用合成例子和两个本地回调。"""
from copy import deepcopy
import sys
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import proofgrader_lite as pgl


def example(before, body, after=()):
    scan = dict(lines=[*before, *body, *after], body_start=1)
    rows = [dict(line=i, text=text) for i, text in enumerate(body, len(before)+1)]
    return scan, rows


def context(before, body, after=(), excerpt=""):
    return pgl.recall_context(*example(before, body, after), excerpt)


class RecallContextTests(unittest.TestCase):
    basis = r"\beta_{2}=u_2=\begin{bmatrix}1\\0\\ \vdots\\0\end{bmatrix}."
    use = [r"c(T)\beta_2=0.", r"于是 \(\beta_2\) 为第二个基向量。"]
    given = r"原质量 \(m_1=7.2\)，剩余质量 \(m_2\approx 2.8\)。"
    computed = [r"u=\frac{m_1}{m_2}v\approx 9."]

    def test_distant_definition_is_an_exact_quote_and_product_is_not_a_redefinition(self):
        previous = [self.basis+"% 批注"] + ["过渡句"]*80
        self.assertIn("L1 "+self.basis, context(previous, self.use))
        self.assertNotIn("批注", context(previous, self.use))
        self.assertEqual(context(previous, self.use, excerpt="前接：L1 "+self.basis).count("L1 "), 1)
        self.assertEqual(context(previous+["过渡句"]*120, self.use), "")

    def test_no_old_basis_after_a_scope_change_or_redefinition(self):
        for barrier in (r"\section{另一线性空间}", r"\begin{exercise}", r"\subsection{例题}",
                        r"\beta_2=u_3", r"定义 \(\beta_{2}=w\)。", "另设一组基"):
            with self.subTest(barrier=barrier):
                self.assertEqual(context([self.basis, barrier], self.use), "")
                self.assertEqual(context([self.basis], ["承上。", barrier]+self.use), "")

    def test_consistent_or_unknown_coordinates_and_unrelated_names(self):
        for column in (r"0\\1\\0", r"0\\ \vdots\\1", r"1\\0\\1", r"0\\0\\0"):
            basis = r"\beta_2=\begin{pmatrix}"+column+r"\end{pmatrix}"
            self.assertEqual(context([basis], self.use), "")
        self.assertEqual(context([self.basis], [r"取 \(\beta_20\) 为基向量。"]), "")

    def test_changed_bounds_are_local_and_respect_orientation(self):
        before = [r"P(x)\leqslant Q(x)."]
        self.assertIn("比较方向", context(before, [r"\paragraph{情形二：\(P(x)>Q(x)\)}"]))
        self.assertIn("严格界", context(before, ["$Q(x)>P(x)$"]))
        for row in (r"Q(x)\ge P(x)", "P(x)<Q(y)", r"若 \(Q(x)<P(x)\)，则矛盾。"):
            self.assertEqual(context(before, [row]), "")
        for separator in ("反证", r"\subsection{另一种条件}", "条件为"):
            self.assertEqual(context(before, [separator, "Q(x)<P(x)"]), "")

    def test_extremum_must_match_two_strict_bounds(self):
        for op, sign in (("min", "<"), ("max", ">")):
            bounds = [r"\eta"+sign+"w-z;", r"\eta"+sign+"f(x)."]
            choice = [r"\eta=" + "\\" + op + r"\Bigl\{f(x),\ w-z\Bigr\}."]
            result = context(bounds, choice)
            self.assertIn("两个严格界", result)
            self.assertIn("L1 "+bounds[0], result)
            self.assertIn("L2 "+bounds[1], result)
            for other in (bounds[:1], [bounds[0], r"\eta\le f(x)"], [bounds[0], r"\eta<f(y)"]):
                self.assertEqual(context(other, choice), "")

    def test_numeric_recall_requires_shared_parameters_and_same_conservation_problem(self):
        before = [self.given, "系统动量守恒。"] + ["整理得"]*12
        self.assertIn("L1 "+self.given, context(before, self.computed))
        for changed in ([self.given], before+[r"\subsection{其它计算}", "系统动量守恒。"],
                        [self.given.replace("m_1","n_1"), "动量守恒"]):
            self.assertEqual(context(changed, self.computed), "")
        self.assertEqual(context(before, [r"u=\frac{m_1}{m_2}v"]), "")
        self.assertIn("跨界交换", context([], ["碰撞中需分别判断动量与能量是否守恒。"]))

    def test_later_question_is_never_quoted_as_an_earlier_premise(self):
        body = [r"已知 \(a=2,b=3\)。", "本题后续计算未完整给出。"]
        later = [r"后续设定 \(b=3,a=2,c=10\)。"]
        result = context([], body, later)
        self.assertIn("缺失声明", result)
        self.assertNotIn("c=10", result)
        self.assertEqual(context([], body, [r"a=2,b=4"]), "")
        self.assertEqual(context([], body, [""]*120+later), "")

    def test_short_method_prompts_are_selective(self):
        for row, hint in (("刚性连接后相对位移为零。", "差向量"),
                          (r"两向量同向，投影为 \(a\sin x\)。", "夹角"),
                          ("不在定义域，因此不能讨论极限。", "去心邻域"),
                          ("极小多项式与任何零化多项式相差常数倍。", "非常数多项式")):
            self.assertIn(hint, context([], [row]))
        self.assertEqual(context([], ["函数在定义域上连续。", "单位矩阵", "多项式可约。"]), "")

    def test_context_is_read_only_deterministic_and_bounded(self):
        args = example([self.given, "质量守恒", self.basis], self.use+self.computed)
        saved = deepcopy(args)
        for size in (0, 8700, 8799, 8800, 9000):
            excerpt = "x"*size
            result = pgl.recall_context(*args, excerpt)
            self.assertTrue(result.startswith(excerpt))
            self.assertLessEqual(len(result), min(size+380, 9000))
            self.assertEqual(result, pgl.recall_context(*args, excerpt))
        self.assertEqual(args, saved)

    def test_both_judges_receive_same_citation_without_creating_a_vote_or_a_call(self):
        scan, rows = example([self.basis], self.use)
        block = dict(lines=rows, context=pgl.recall_context(scan, rows, ""))
        calls = []

        def judge(lane):
            def complete(messages):
                calls.append((lane, messages[-1]["content"]))
                return '{"score":7,"summary":"ok","findings":[]}'
            return complete

        first = judge(1)
        first.second_judge = judge(2)
        result = pgl.review(block, complete=first, workflow="repeat-and-aggregate", runs=2, focus=True)
        self.assertEqual([lane for lane, _ in calls], [1, 2])
        for _, text in calls:
            self.assertIn("L1 "+self.basis, text)
        self.assertEqual(result["status"], "ok")
        self.assertEqual((result["consensus"], result["pending"]), ([], []))


if __name__ == "__main__":
    unittest.main()
