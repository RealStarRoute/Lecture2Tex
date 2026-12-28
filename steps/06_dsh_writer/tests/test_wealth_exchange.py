"""A transfer exercise is not a derivation of the stationary distribution."""
import json
from pathlib import Path
import re
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from wealth_exchange import repair_wealth


SLIDE = "共有40人，每人有20元，每轮每人随机给另一个人2元，最终财富分布怎样？"
SOURCE = r"""\subsection{思考题}
\tsmarkcopy{02:03}{共有40人，每人有20元，每轮每人随机给另一个人2元，最终财富分布怎样？}
\tsmarkcopy{02:04}{人数守恒、总钱数守恒。求微观状态数的极大值，即得平衡态的财富分布。}
\section{应用}
\subsection{最概然分布与钱币交换}
\begin{example}
共有 \(40\) 人，每人有 \(20\) 元，每轮随机挑一人给另一人 \(2\) 元，财富分布如何？
\end{example}
\tsmarkcopy{02:07}{总人数 \(N=40\)，总财富 \(W=800\)，人数守恒、财富守恒。}
\tsmarkcopy{02:09}{第 \(k\) 人拥有财富 \(m_k\) 的概率正比于玻尔兹曼因子：}
\[
P_k \propto e^{-\beta m_k}
\]
\tsmarkcopy{02:10}{由归一化条件 \(\sum_k P_k=1\) 得}
\[
P_k=\dfrac{e^{-\beta m_k}}{\sum_j e^{-\beta m_j}}.
\]
"""


GROUPS = r"""\subsection{财富分布}
共有40人，每人有20元，每轮随机选一人给另一人2元，财富分布如何？
\tsmarkcopy{02:04}{总钱数守恒，总人数守恒。}\tsmarkcopy{02:05}{设第 \(j\) 人持有 \(n_j\) 元，则}
\[
\sum_j n_j=N=40,\quad \sum_j E_j n_j=E,
\]
\tsmarkcopy{02:06}{其中 \(E_j\) 为第 \(j\) 人拥有一元所对应的能量，\(E\) 为总能量。}\tsmarkcopy{02:07}{根据平衡分布，}
\[
\dfrac{n_j}{N}=\frac{e^{-E_j/(kT)}}{\sum_j e^{-E_j/(kT)}}.
\]
\tsmarkcopy{02:08}{粒子数正比于玻尔兹曼因子 \(e^{-E_j/(kT)}\)。}\tsmarkcopy{02:09}{故各人的平均财富相同，总财富 \(40\times20=800\) 元，人均 \(20\) 元，分布围绕平均值涨落。}
"""


class WealthExchange(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)

    def repair(self, text=SOURCE, slide=SLIDE, *, boards=("s", "s"), src="ocr:", start=120):
        blocks = [dict(board=b, src=src+str(i), kind="text", text=t)
                  for i,(b,t) in enumerate(zip(boards,(slide[:15],slide[15:])))]
        packet = dict(t_start=start, t_end=start+30, blocks=blocks)
        (self.root/"fuse.json").write_text(json.dumps(dict(sections=[packet])), encoding="utf8")
        return repair_wealth(text, lecture=self.root)

    def test_repair_both_occurrences_without_treating_model_as_fact(self):
        for sep in ("\n", "\r\n"):
            text = SOURCE.replace("极大值", "极大值，按最概然分布处理").replace("\n",sep)
            result = self.repair(text)
            self.assertEqual(result.count("每轮每人随机给另一个人"), 2)
            self.assertIn("非负余额分配等可能的假设", result)
            self.assertIn("若另作最大熵估计", result)
            self.assertIn(r"\sum_{y\in\mathcal{S}}", result)
            self.assertIn(r"\frac{W}{N}", result)
            self.assertNotIn(r"\sum_j", result)
            self.assertEqual(text.count(sep), result.count(sep))
            self.assertEqual(re.findall(r"\\tsmarkcopy\{[\d:]+\}", text),
                             re.findall(r"\\tsmarkcopy\{[\d:]+\}", result))
            self.assertEqual(result, self.repair(result))

    def test_requires_same_ocr_question_and_clock(self):
        for kwargs in (dict(src="asr:"), dict(boards=("a","b")), dict(start=20),
                       dict(slide=SLIDE.replace("2元","1元")), dict(slide=SLIDE.replace("40人","42人")),
                       dict(slide=SLIDE.replace("每人随机","随机选一人")),
                       dict(slide=SLIDE+SLIDE.replace("每人随机","随机挑一人"))):
            with self.subTest(**kwargs):
                self.assertEqual(self.repair(**kwargs),SOURCE)

    def test_decline_different_domain_and_incomplete_formula_chain(self):
        for extra in ("允许透支。", "改为每轮只转一次。", "以下为反例。", "计算后还需要用到 P_k。"):
            self.assertEqual(self.repair(SOURCE+extra),SOURCE+extra)
        for edit in (SOURCE.replace("m_j}","m_l}"),SOURCE.replace("P_k","p(x)"),
                     SOURCE.replace("总财富","金额"), SOURCE.replace("每轮随机","每天随机")):
            self.assertEqual(self.repair(edit),edit)

    def test_person_balance_is_not_group_size(self):
        for sep in ("\n", "\r\n"):
            text = GROUPS.replace("\n", sep)
            fixed = self.repair(text)
            self.assertIn("每轮每人随机给另一个人2元", fixed)
            self.assertIn(r"余额为 \(E_j\) 元的人数为 \(n_j\)", fixed)
            self.assertIn(r"\sum_j E_jn_j=W=800", fixed)
            self.assertIn(r"\sum_k e^{-\beta E_k}", fixed)
            self.assertIn(r"\sum_j E_jp_j=W/N", fixed)
            self.assertIn("最大熵估计", fixed)
            self.assertIn("不能推断均分或涨落大小", fixed)
            self.assertEqual(fixed.count(sep), text.count(sep))
            self.assertEqual(re.findall(r"\\tsmarkcopy\{[\d:]+\}", text),
                             re.findall(r"\\tsmarkcopy\{[\d:]+\}", fixed))
            self.assertEqual(fixed, self.repair(fixed))

    def test_decline_inconsistent_groups_and_silent_slide(self):
        renamed = GROUPS.replace(r"\subsection{财富分布}", r"\subsection{思考题}").replace(
            r"\sum_j e^{-E_j", r"\sum_l e^{-E_l")
        self.assertIn("按余额分组", self.repair(renamed))
        mismatch = renamed.replace(r"\sum_l", r"\sum_j")
        self.assertEqual(mismatch, self.repair(mismatch))
        for a,b in (("=800","=801"), ("=40","=41"), ("n_j=N","n_i=N"),
                    ("E_j n_j","E_j n_k"), ("2元","5元"), ("02:07","42:00"),
                    ("财富分布如何","允许透支时财富分布如何"), ("{N}=", "{W}=")):
            altered = GROUPS.replace(a,b)
            self.assertEqual(self.repair(altered), altered)
        for extra in ("另一种规则。", "补充说明：按个人取样。", r"\[Q=N\]"):
            self.assertEqual(self.repair(GROUPS+extra), GROUPS+extra)
        self.assertEqual(self.repair(GROUPS, src="asr:"), GROUPS)
        self.assertEqual(self.repair(GROUPS, slide=SLIDE.replace("每人随机","随机选一人")), GROUPS)

    def test_no_source_no_change(self):
        self.assertEqual(repair_wealth(SOURCE, lecture=self.root), SOURCE)
        (self.root/"fuse.json").write_text("{",encoding="utf8")
        self.assertEqual(repair_wealth(SOURCE, lecture=self.root), SOURCE)

    def missing(self, text, *, first=SLIDE, second=SLIDE, voice="思考题", time=122,
                board="boards/page.png", quality="unit"):
        path = self.root/"board_ocr_pass1"
        path.mkdir(exist_ok=True)
        (path/"page.board_ocr.json").write_text(json.dumps(
            {"regions":[{"text":"思考题\n• "+first}]}), encoding="utf8")
        rows = [dict(src="ocr:"+str(i), board=name, text=line, kind="text",
                     time_quality=quality, t=time)
                for i,(name,line) in enumerate(zip(["boards/page.png"]*2+[board],
                                                    ["思考题",second[:18],second[18:]]))]
        rows.append(dict(src="asr:u1", kind="speech", text=voice, t=122))
        packet = dict(t_start=120, t_end=165, blocks=rows)
        (self.root/"fuse.json").write_text(json.dumps(dict(sections=[packet])), encoding="utf8")
        return repair_wealth(text, lecture=self.root)

    def test_restore_only_source_question_with_its_own_time(self):
        for nl in ("\n", "\r\n"):
            before = r"\tsmarkcopy{01:50}{这个量称为能量因子。}"
            after = r"\tsmarkcopy{02:50}{它本身还需要归一化。}"
            fixed = self.missing(before+after)
            question = r"\noindent\textbf{思考题。}\tsmarkcopy{02:02}{"+SLIDE+"}"
            self.assertEqual(fixed, "\n\n".join([before, question, after.replace("它","能量因子")]))
            body = nl.join([before, r"\tsmarkcopy{02:50}{讨论速率。}"])
            result = self.missing(body)
            self.assertEqual(result, body.replace(nl,nl*2+question+nl*2))
            self.assertEqual(self.missing(result), result)

    def test_missing_requires_unambiguous_source_and_paragraph_boundary(self):
        text = "\\tsmarkcopy{01:50}{讨论。}\n\\tsmarkcopy{02:50}{讨论速度。}"
        for kwargs in (dict(first=SLIDE.replace("20元","21元")), dict(second=SLIDE[:-1]),
                       dict(voice=""),dict(time=156),dict(quality="interpolated"),
                       dict(board="boards/other.png"),dict(first=SLIDE+SLIDE,second=SLIDE+SLIDE)):
            with self.subTest(**kwargs):
                self.assertEqual(self.missing(text, **kwargs), text)
        for altered in [text.replace("02:50","02:20"), text.replace("讨论。","令"),
                        text.replace("讨论速度","它的值"), text+text, text+"\n每人拥有二十元。",
                        "\\begin{example}\n"+text+"\n\\end{example}", "\\[\n"+text+"\n\\]"]:
            self.assertEqual(self.missing(altered), altered)

    def test_displaced_solution_needs_both_lecture_and_algebra_evidence(self):
        old = r"""\tsmarkcopy{01:50}{积分。}

\subsection{随后讨论}
\tsmarkcopy{02:50}{讨论速度。}
\tsmarkcopy{14:10}{另一例。}

\subsection{思考题：财富分布}
\begin{problem}
共有40人，每人有20元，每轮每人随机给另一个人2元，最终财富分布怎样？
\end{problem}
\tsmarkcopy{14:10}{\noindent\textbf{解：}}
\tsmarkcopy{14:10}{时间足够长、交换充分，系统达到平衡态。}
\tsmarkcopy{14:11}{总财富守恒，总人数守恒。}
\tsmarkcopy{14:11}{设第 \(j\) 人持有 \(n_j\) 元，则}
\[
\sum_j n_j=N=40,\quad \sum_j E_j n_j=E=40\times20=800.
\]
\tsmarkcopy{14:11}{按拉格朗日乘子法，平衡分布满足}
\[
\frac{n_j}{N}=\frac{e^{-\beta E_j}}{\sum_j e^{-\beta E_j}},
\]
\tsmarkcopy{14:12}{其中 \(E_j\) 为第 \(j\) 份财富对应的能量。}
\tsmarkcopy{14:12}{由此得到财富分布形式。}

% packets: 13-14
\section{结束}
"""
        voice = "思考题，时间足够长，交换充分，达到平衡态。守恒，总人数。"
        fixed = self.missing(old, voice=voice)
        self.assertIn(SLIDE,fixed)
        self.assertIn(r"\sum_{i=1}^{40} x_i=800",fixed)
        self.assertNotIn(r"\beta",fixed)
        self.assertIn("不能确定财富分布",fixed)
        self.assertEqual(fixed.count(r"\begin{problem}"),1)
        self.assertLess(fixed.index(SLIDE),fixed.index("随后讨论"))
        self.assertEqual(re.findall(r"\\tsmarkcopy\{([\d:]+)\}",fixed),
                         ["01:50","02:02","02:02","02:50","14:10"])
        self.assertEqual(fixed,self.missing(fixed,voice=voice))
        self.assertEqual(self.missing(old),old)
        for a,b in (("=800","=799"),("给另一个人2元","给另一个人3元"),
                    ("14:11","02:15"),("02:50","04:59"),("总人数守恒","总人数不守恒"),
                    ("财富分布形式。","财富分布形式。另有额外条件。"),
                    ("随后讨论","另一节}\n\\label{另一节"),("持有","对应")):
            changed = old.replace(a,b)
            self.assertEqual(self.missing(changed,voice=voice),changed)
