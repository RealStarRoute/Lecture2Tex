import sys
from pathlib import Path
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
from dsh_writer import separate_heading_prose


class HeadingProse(unittest.TestCase):
    def test_separate_without_blank_paragraph(self):
        head = r"\paragraph{理想气体 \(C_{V,m}\)}\label{key:foo}"
        for body in ("热容在这里按物质的量计。",r"\tsmarkcopy{02:01}{这里给出条件。}"):
            for gap in ("", "  "):
                src = head+gap+body
                out = separate_heading_prose(src, fragment=True)
                self.assertEqual(out, head+"\n"+body)
                self.assertEqual(out, separate_heading_prose(out,fragment=True))
                full = r"\begin{document}"+"\n"+src+r"\end{document}"
                self.assertEqual(full.replace(src,out),separate_heading_prose(full))

    def test_protect_tex_and_title_only(self):
        for src in [r"\paragraph{条件。}", r"\section{题目} %隐藏文字必须保留",
                    r"\paragraph{含{嵌套{标题}}} 不能误拆标题内部。",
                    r"\paragraph{条件。} \begin{example}",
                    r"\begin{verbatim}"+"\n"+r"\paragraph{条件。} 此处是代码示例。"]:
            self.assertEqual(src,separate_heading_prose(src,fragment=True))
