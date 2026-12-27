"""Use the original board link, not printed figure numbers or neighboring slides."""
from pathlib import Path
import hashlib
import json
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chapter_writer as c


class TrajectoryViewsTest(unittest.TestCase):
    cap = "PPT：轨迹对照图：上方为旋转圆盘上的直线轨迹，下方为惯性系观察到的曲线轨迹。"
    reading = "上部子图：小球连接竖直黄色实线段。\n下部子图：椭圆形面板上小球连一条弯曲的线。"
    speech = "小球相对地面向下平动，与此同时圆盘在转动。从圆盘上看，小球的运动轨迹是弧线。"
    line = "当小球在旋转圆盘上沿直线运动时，从圆盘系中观察，其轨迹会变为曲线。"

    def setUp(self):
        self.fig = dict(id="FIG008", image="x/a.png", source_id="figure:fig_0029",
                        placeholder="%%FIG8%%", caption=self.cap)
        self.block = dict(kind="figure", board=r"boards\origin.png", image=r"x\a.png",
                          src="figure:fig_0029", text=self.cap)
        self.origin = dict(boards=["boards/origin.png"], blocks=[dict(kind="speech", text=self.speech)])
        self.sections = [dict(boards=["boards/other.png"], blocks=[self.block]), self.origin]

    def views(self, cap=None, reading=None):
        fig = dict(self.fig, caption=cap or self.cap, fuse_caption=self.cap)
        return c.trajectory_views(self.sections, [fig], {fig["image"]:reading or self.reading})

    def test_original_board_and_correct_slot_override_neighbor(self):
        views = self.views()
        self.assertEqual(views, {"FIG008":"PPT：轨迹对照图：上图为相对地面的直线轨迹，下图为相对旋转圆盘的曲线轨迹。"})
        other = dict(self.fig, id="FIG029", placeholder="%%FIG29%%", image="b.png")
        rows = c.visual_rows([self.fig, other], {"x/a.png":self.reading, "b.png":"另一幅图"}, "", {}, views)
        self.assertEqual(rows[1]["caption"], self.cap)
        source = self.line+"\n%%FIG29%%\n\n"+self.line+"\n\n%%FIG8%%"
        out = c.ground_figure_prose(source, rows)
        self.assertEqual(out, self.line+"\n%%FIG29%%\n\n"+self.line.replace("在旋转圆盘上","相对地面")+"\n\n%%FIG8%%")
        self.assertEqual(c.ground_figure_prose(out, rows), out)
        for sentence in ("若"+self.line, "见图29。"+self.line, self.line.replace("在旋转圆盘上","相对圆盘"),
                         self.line+"\n%%FIG29%%", self.line+"\n另一例。"):
            body = sentence+"\n%%FIG8%%"
            self.assertEqual(c.ground_figure_prose(body, rows), body)

    def test_reverse_layout_and_other_orientation(self):
        self.origin["blocks"][0]["text"] = self.speech.replace("圆盘","转台").replace("向下平动","做直线运动")
        views = self.views("PPT：左图显示地面系中的弧线轨迹，右图显示转台参考系中的直线轨迹。",
                           "右图：球拖着直线。\n左图：小球身后为弧线。")
        self.assertEqual(views["FIG008"], "PPT：左图为相对转台的弧线轨迹，右图为相对地面的直线轨迹。")

    def test_material_must_be_same_unique_source(self):
        self.sections[0]["blocks"].append(dict(kind="speech", text=self.speech))
        for wrong in (["other.png"], ["boards/origin.png", "other.png"]):
            self.origin["boards"] = wrong
            self.assertFalse(self.views())
        self.origin["boards"] = ["boards/origin.png"]
        self.sections.append(self.origin)
        self.assertFalse(self.views())
        self.sections.pop()
        self.sections[0]["blocks"].append(self.block)
        self.assertFalse(self.views())
        self.sections[0]["blocks"].pop()
        self.block["src"] = "figure:fig_0008"
        self.assertFalse(self.views())

    def test_no_inference_from_ambiguous_or_conflicting_views(self):
        for cap in (self.cap.replace("惯性系","非惯性系"),self.cap.replace("直线","曲线"),
                    self.cap.replace("上方","左方"),self.cap.replace("旋转圆盘上","地面系中")):
            self.assertFalse(self.views(cap=cap))
        for read in (self.reading.splitlines()[0], self.reading.replace("弯曲的线","线段"),
                     self.reading.replace("弯曲的线","直线与曲线"),self.reading.replace("小球","标记"),
                     self.reading+"\n标注地面系", self.reading.replace("竖直","倾斜"),
                     self.reading.replace("上部","下部")):
            self.assertFalse(self.views(reading=read))
        for text in (self.speech.replace("向下平动","平动"),self.speech.replace("从圆盘","从地面"),
                     self.speech.replace("小球的","另一个球的"),self.speech.replace("是弧线","不是弧线"),
                     self.speech+"在地面上看是曲线。",self.speech.replace("圆盘在转动","圆盘静止")):
            self.origin["blocks"][0]["text"] = text
            self.assertFalse(self.views())

    def test_prompt_and_assembly_use_identical_caption_without_mutating_source(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root/"work"
            for name in ("workspace/evidence","workspace/sections","template","output"):
                (work/name).mkdir(parents=True)
            (work/"workspace/evidence/index.txt").write_text("header\n1\n2\n")
            (work/"template/preamble.tex").write_text(r"\begin{document}")
            (work/"workspace/candidate_figures.json").write_text(json.dumps(dict(figures=[self.fig])))
            doc = json.dumps(dict(sections=self.sections)).encode()
            (root/"fuse.json").write_bytes(doc)
            (root/"chapter_request.json").write_text(json.dumps(dict(
                fuse_sha=hashlib.sha256(doc).hexdigest(), visuals={self.fig["image"]:self.reading})))
            caption = self.views()["FIG008"]
            def writer(cwd, source, *args):
                self.assertEqual(source.count(caption), 2)
                self.assertNotIn(self.cap, source)
                (cwd/"chapter.tex").write_text(r"\section{演示}"+"课堂。"*40+self.line+"\n%%FIG8%%", encoding="utf8")
                (cwd/"figures.json").write_text(json.dumps([dict(id="FIG008",selected=True,caption=self.cap)]))
                return dict(llm_calls=0,tool_calls=0,tool_by_name={},compaction_count=0,
                            input_uncached_tokens=0,cache_read_tokens=0,output_tokens=0,estimated_cost_cny=0,max_context_tokens=0)
            with patch.object(c.web_evidence,"collect",return_value=[]):
                c.schedule(None, root, work, None, {}, 60, 0, write_chapter=writer)
            selected = json.loads((work/"workspace/selected_figures.json").read_text("utf8"))
            self.assertEqual(selected["figures"][0]["caption"], caption)
            self.assertIn("小球相对地面", (work/"output/notes.tex").read_text("utf8"))
            self.assertEqual((root/"fuse.json").read_bytes(), doc)
