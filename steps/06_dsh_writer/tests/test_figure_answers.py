"""Link speech to the source board, not the packet that first displays a crop."""
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chapter_writer as c


class FigureAnswersTest(unittest.TestCase):
    cap = "PPT：比较有限摩擦（绿线）与无限摩擦（蓝线）的轨迹。"
    labels = "图例对象：\n绿色实线：标签“有摩”（被截断）。\n蓝色实线：标签“无摩”（被截断）。"
    voice = "两种情形曲线不同。蓝色曲线表示没有摩擦。绿色曲线对应另一种情形。"
    prompt = r"""$m_B$ 和 $m_C$ 两物体，平台以加速度 $b=g/4$ 下降。
平台内与地面上的两人观察到的加速度分别是多少？利用加速度叠加公式。"""
    frame = "地面系与平台系两个参考系，观察两物体。"
    answer = r"""求地面与平台上观察到两物体的加速度。\(m_B\) 置于水平面上，\(m_C\) 悬挂。
平台加速度为 \(b=g/4\) 竖直向下。
%%FIG6%%
以 \(g=9.8\,\mathrm{m/s^2}\) 计算。
在地面系中，\(m_B\) 的水平加速度为 \(3\,\mathrm{m/s^2}\) 向左。
对于 \(m_C\)，牵连加速度 \(b=g/4=2.45\,\mathrm{m/s^2}\) 向下，其相对加速度向上。"""
    motion = "平台箭头表示加速度方向向下。m_B 在水平面上，m_C 悬挂。"
    support = "PPT：两物体及平台的加速度示意图。"

    def setUp(self):
        self.chart = dict(id="FIG002", image="graph.png", source_id="figure:fig_0006",
                          placeholder="%%FIG2%%", caption=self.cap)
        self.scene = dict(id="FIG006", image="scene.png", source_id="figure:fig_0002",
                          placeholder="%%FIG6%%", caption=self.support)
        self.rows = [self.chart,self.scene]
        self.figures = dict(boards=["unrelated.png"], blocks=[
            dict(kind="figure", image=f["image"], src=f["source_id"], board=p, text=f["caption"])
            for f,p in zip(self.rows,["plot.png","frame.png"])])
        self.visuals = {"graph.png":self.labels, "scene.png":self.motion}

    def check(self, voice=None, frame=None, prompt=None, swap=False):
        a,b = ("frame.png","plot.png") if swap else ("plot.png","frame.png")
        sections = [self.figures, dict(boards=[a], blocks=[dict(kind="speech",text=voice or self.voice)]),
                    dict(boards=[b],blocks=[dict(kind="text",text=prompt or self.prompt),
                                          dict(kind="speech",text=frame or self.frame)])]
        return c.figure_answers(sections,self.rows,self.visuals)

    def test_cross_packet_labels_and_objects_are_bound_by_id(self):
        self.assertEqual(self.check(), ({"FIG002":self.cap.replace("限","")}, {"FIG006":("m_B","b=g/4","下")}))
        self.assertEqual(self.check(swap=True), ({},{}))
        self.assertEqual(self.chart["caption"], self.cap)

    def test_face_value_of_complete_legend_and_confirmation(self):
        full = "图例：\n红色实线：标签“有阻尼”。\n黑色实线：标签“无阻尼”。"
        cap = "PPT：有限阻力（红线）与无限阻力（黑线）。"
        self.assertEqual(c._contrast_legend(cap,full,"黑色曲线就没有阻力的情况。"),
                         "PPT：有阻尼（红线）与无阻尼（黑线）。")
        self.assertIsNone(c._contrast_legend(cap,full,"红线没有阻力。"))
        self.assertIsNone(c._contrast_legend(cap,full,"黑线没有阻力。另一幅是无限阻力。"))

    def test_no_guess_from_one_label_reversal_or_ambiguous_speech(self):
        for speech in ("只有一幅图。", "蓝色曲线没有摩擦吗？","不是蓝色曲线没有摩擦。",
                       self.voice+"蓝色曲线表示有摩擦。", self.voice+"绿色曲线没有摩擦。"):
            self.assertFalse(self.check(voice=speech)[0], speech)
        for labels in (self.labels.replace("无摩","无限摩擦"),self.labels.replace("绿色","红色"),
                       self.labels.replace("有摩","无摩"),self.labels.split("蓝")[0],
                       self.labels+"\n黑色实线：标签“有摩”"):
            self.visuals["graph.png"] = labels
            self.assertFalse(self.check()[0],labels)

    def test_missing_or_conflicting_carrier_evidence(self):
        self.assertFalse(self.check(frame="只考虑地面系。")[1])
        self.assertFalse(self.check(prompt=self.prompt.replace("下降","上升"))[1])
        for reading in (self.motion.replace("向下","向上"), self.motion.replace("m_C","m_B"),
                        self.motion.replace("水平面","斜面"), self.motion+"m_A 在水平面上。",
                        self.motion+"箱体旋转。"):
            self.visuals["scene.png"] = reading
            self.assertFalse(self.check()[1],reading)

    def test_add_only_missing_component_and_do_not_modify_other_examples(self):
        carried = self.check()[1]
        intro = self.answer.replace("%%FIG6%%","%%FIG2%%")+"\n"+r"\subsection{下一题}"+"\n"
        body = intro+self.answer
        out = c.complete_components(body,self.rows,carried)
        self.assertTrue(out.startswith(intro))
        self.assertIn(r"\(m_B\) 与水平面保持接触", out)
        self.assertIn(r"大小为 \(b=g/4=2.45\,\mathrm{m/s^2}\)，竖直向下。",out)
        self.assertEqual(c.complete_components(out,self.rows,carried),out)

    def test_no_unverified_values_or_duplicate_answers(self):
        carried = self.check()[1]
        for a,b in (("2.45","2.4"),("向下","向上"),("m_B","m_A"),("%%FIG6%%","%%FIG2%%"),
                    ("%%FIG6%%","%%FIG6%%\n%%FIG2%%"),("水平面","斜面"),("求地面","求水平方向的地面"),
                    ("向左。","向左。此后离开平台。"),("向左。",r"向左。\(m_B\) 的竖直加速度另见下式。"),
                    ("向左。",r"向左。\(a_{By}=2.45\)。")):
            body = self.answer.replace(a,b)
            self.assertEqual(c.complete_components(body,self.rows,carried),body,a+" "+b)
