"""只对相互独立的公式和跨章题干证据同时成立的情况自动调整。"""
from pathlib import Path
import sys
import unittest

sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
import chapter_writer as c


class RevisionTest(unittest.TestCase):
    first = r"pX+qZ=0"
    second = r"X\cos\beta+Y\sin\beta=-w\sin\beta"
    third = r"k=\frac{(Z-X)\sin\beta+Y\cos\beta}{w\cos\beta}"
    answer = r"X=-w\frac{q(1+k)\sin\beta\cos\beta}{q+p\sin^2\beta}"
    method = r"""设冲量大小为 \(J\)，沿两轴分解
\[
pX=-J\sin\beta,
\]
\[
p(Y+w)=J\cos\beta.
\]
两式相除
\[
\frac{Y+w}{X}=-\cot\beta.
\]"""

    def setUp(self):
        self.evidence = "\n".join([
            "12 formula ocr:B2L1 $"+self.first+"$",
            r"13 formula ocr:B2L2 $\begin{aligned}pX&=-J\sin\beta\\p(Y+w)&=J\cos\beta\end{aligned}\implies\frac{Y+w}{X}=-\cot\beta$",
            "18 formula ocr:B3L1 $"+self.third+"$",
            "20 formula ocr:B3L2 $"+self.answer+"$"])
        correct = "\n".join([r"\[",r"\begin{cases}",self.first+r",\\",self.second+r",\\",
                             self.third+".",r"\end{cases}",r"\]"])
        wrong = correct.replace(r"+Y",r"-Y").replace("=-w","=w")
        self.body = "\n".join([r"\subsection{分量法}",self.first,
            r"先讨论切向速度。暂取单位矢量如下",r"\[",r"(\sin\beta,\cos\beta)",r"\]",
            self.method, "第三个关系来自系数定义。它是两个投影之比。",wrong,
            "该解与",self.answer,"不一致，重新检查。",
            r"更换方向：若选 \((\sin\beta,-\cos\beta)\)，则切线为 \((\cos\beta,\sin\beta)\)。",
            self.second,"投影吻合。此时联立三式",correct,self.answer])

    def test_keep_independently_supported_derivations(self):
        out = c.prefer_supported_revision(self.body,self.evidence)
        self.assertEqual(out.count(r"\begin{cases}"),1)
        self.assertNotIn("不一致",out)
        self.assertIn(self.method,out)
        self.assertIn("两个投影之比",out)
        self.assertTrue(out.endswith(self.answer))
        self.assertEqual(out,c.prefer_supported_revision(out,self.evidence))

    def test_no_changes_to_distinct_tasks_or_uncertain_proofs(self):
        for source in (self.evidence.replace("pX+qZ","pX-qZ"),
                       self.evidence.replace("=-\\cot","=\\cot"),
                       self.evidence.replace("q+p","q-p"),
                       self.evidence.replace("+Y","-Y"),
                       self.evidence.replace("p(Y+w)","p(Y-w)")):
            self.assertEqual(c.prefer_supported_revision(self.body,source),self.body)
        for body in (self.body.replace("不一致","相符"),
                     self.body.replace("检查","检查\n%%FIG8%%"),
                     self.body.replace("检查","检查\n"+r"\subsection{另一例}"),
                     self.body.replace("暂取","另一个问题暂取"),
                     self.body.replace("pX+qZ","pX-qZ",1)):
            self.assertEqual(c.prefer_supported_revision(body,self.evidence),body)

    def test_tension_about_own_support_only(self):
        source="重物用悬线悬挂"
        body="轻绳悬挂小球。轻绳张力对悬点的力矩非零。"
        self.assertIn("对悬点的力矩为零",c.suspension_moment(body,source))
        for text in (body.replace("悬点","原点"),"绕过滑轮。"+body,"反例。"+body):
            self.assertEqual(c.suspension_moment(text,source),text)


class FigureLinkTest(unittest.TestCase):
    key=r"例4-8 带电粒子 $P$ 以速度 $v$ 射入磁场"
    figure=dict(placeholder="%%FIG9%%", image="i.png", anchor_text=key,
                caption=r"PPT：粒子 $P$ 的速度 $v$ 方向。")
    prev=r"带电粒子 \(P\) 以速度 \(v\) 射入磁场，求轨道半径。"
    current="考虑静止电荷。\n\n%%FIG9%%\n\n"+r"图中 \(P\) 以速度 \(v\) 入射。接下来计算电场。"

    def test_only_unique_anchor_on_a_continuing_board(self):
        a=dict(src="ocr:B7L1", text=self.key)
        b=dict(src="ocr:B7L3", text="后续公式")
        def links(first,second):
            return list(c._example_anchors([dict(blocks=first),dict(blocks=second+[dict(image="i.png")])],
                                           [self.figure],[(0,1),(1,2)]))
        self.assertEqual(links([a],[b]),[(1,self.figure)])
        self.assertFalse(links([a,a],[b]))
        self.assertFalse(links([a],[dict(b,src="ocr:B8L3")]))

    def test_move_image_with_only_its_own_description(self):
        prev,cur=c.bind_example_figure(self.prev,self.current,self.figure)
        self.assertTrue(prev.startswith(self.prev+"\n\n%%FIG9%%"))
        self.assertTrue(prev.endswith("入射。"))
        self.assertNotIn("%%FIG",cur)
        self.assertTrue(cur.endswith("接下来计算电场。"))
        for source in (self.prev+"\n"+self.prev,self.prev.replace("磁场","电场"),self.prev+"\n图 1"):
            self.assertEqual(c.bind_example_figure(source,self.current,self.figure),(source,self.current))
        for new in (self.current.replace("电荷",r"粒子 \(P\)"),self.current.replace("图中","上文")):
            self.assertEqual(c.bind_example_figure(self.prev,new,self.figure),(self.prev,new))


if __name__=="__main__":
    unittest.main()
