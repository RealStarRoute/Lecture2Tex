from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from mechanics_scope import qualify_statements


LAW = r"""\tsmarkcopy{1:32}{麦克斯韦速率分布函数为}
\[
f(v)=4\pi\left(\frac{m_0}{2\pi kT}\right)^{3/2}
e^{-\frac{m_0v^2}{2kT}}v^2 .
\]
\tsmarkcopy{1:42}{其中 \(f(v)\propto v^2\)，又含因子 \(e^{-v^2}\)，故 \(f(v)\) 必定存在一个极大值，对应的速率称为最概然速率。}"""

CAPTION = r"""\tsmarkcopy{2:32}{在速度空间中，球壳体积为 \(4\pi v^2\,dv\)。}
\begin{center}
\includegraphics{pictures/velocity.png}
\\[2pt]{\small\textbf{图 23}\quad PPT：速度空间示意图，展示球壳层体积元 $dv$ 与速率 $v$ 的关系。 \tstamp{2:35}{图 · 2:35}\allowbreak}\label{fig:23}
\end{center}
\tsmarkcopy{2:44}{球面上标出厚度为 \(dv\) 的微元。}\tsmarkcopy{2:55}{球壳体积元 \(4\pi v^2\,dv\) 即由该球面扫出。}"""


class DensityChecks(unittest.TestCase):
    def test_reuse_dimensional_law(self):
        for mass, boltzmann in (("m_0", "k"), ("m", "k_B")):
            text = LAW.replace("m_0", mass).replace("kT", boltzmann+"T")
            result = qualify_statements(text)
            self.assertIn(r"f(v)\propto v^2e^{-\frac{" + mass + r"v^2}{2" + boltzmann + "T}}", result)
            self.assertNotIn("又含因子", result)
            self.assertEqual(result, qualify_statements(result))

    def test_shell_keeps_caption_and_links(self):
        result = qualify_statements(CAPTION)
        self.assertEqual(result, CAPTION.replace(
            "速度空间示意图，展示球壳层体积元 $dv$ 与速率 $v$ 的关系。",
            r"速度空间中半径为 $v$、厚度为 $dv$ 的球壳，体积元为 $4\pi v^2\,dv$。"))
        self.assertEqual(result, qualify_statements(result))

    def test_skip_ambiguous_cases(self):
        for text in (LAW.replace("麦克斯韦", "无量纲麦克斯韦"),
                     LAW.replace("其中", "误区：其中"), LAW.replace("2kT", "kT"),
                     LAW.replace("2kT", "2k_BT"), LAW.replace(r"\]", "\\]\n\\section{新问题}"),
                     CAPTION.replace("速度空间中", "二维速度空间中"),
                     CAPTION.replace("厚度为", "变量为"),
                     CAPTION.replace(r"4\pi v^2", r"2\pi v"),
                     CAPTION.replace("展示", "反例：展示")):
            with self.subTest(text=text):
                self.assertEqual(text, qualify_statements(text))
