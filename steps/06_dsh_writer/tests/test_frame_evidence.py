import json
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from frame_evidence import repair


class FrameEvidenceTests(unittest.TestCase):
    def setUp(self):
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.root = Path(temp.name)

    def write(self, name, obj):
        (self.root / name).write_text(json.dumps(obj, ensure_ascii=False), "utf8")

    def source(self, ocr, speech):
        slide = dict(boards=["slides/page.png"], t_start=60, t_end=90,
                     blocks=[dict(src="ocr:A", text=ocr), dict(src="asr:B", text=speech)])
        self.write("fuse.json", {"sections": [slide]})

    def test_rotation_is_scoped_to_asserted_stamped_sentence(self):
        self.source("地面系—自转", "地球表面的人做圆周运动")
        text = r"\tsmarkcopy{01:15}{人随地球自转做圆周运动，具有指向地心的加速度，自转加速度约为 \(3.4\,\mathrm{cm/s^2}\)。}"
        out = repair(self.root, text)
        self.assertIn("指向地球自转轴", out)
        self.assertIn("赤道处", out)
        self.assertEqual(out, repair(self.root, out))
        for other in (text.replace("01:15", "02:10"), text.replace("人随", "赤道上的人随"),
                      text.replace("人随", "重力指向地心，人随"), "判断正误：" + text,
                      text.replace("人随", "假如人随"), text.replace("具有", "并不具有")):
            self.assertEqual(other, repair(self.root, other))

    def test_velocity_and_acceleration_confirm_a_lost_position_formula(self):
        speed = r"\vec{v}=\vec{u}+\vec{v}'"
        accel = r"\vec{a}=\vec{a}_0+\vec{a}'"
        self.source("伽利略变换 " + speed + speed + accel, "相对运动中位矢速度加速度")
        text = ("\\tsmarkcopy{01:03}{相对位移 \\(\\vec{R}\\)。位矢、速度和加速度的关系为}\n"
                "\\[\n" + speed + ",\\qquad\n" + accel + ".\n\\]\n")
        self.assertEqual(text, repair(self.root, text))
        evidence = r"\vec{r} = \overrightarrow{R} + \vec{r}'" + speed + accel
        for image in ["other.png", "slides\\page.png"]:
            self.write("ocr.pass1.json", {"lines": [dict(image=image, text=evidence)]})
            out = repair(self.root, text)
            if image == "other.png":
                self.assertEqual(text, out)
        self.assertIn(r"\vec{r}=\vec{R}+\vec{r}',\qquad " + speed, out)
        self.assertEqual(text.count("\n"), out.count("\n"))
        self.assertEqual(out, repair(self.root, out))
        for other in (text.replace("+", "-"), text.replace("相对位移", "转动参考系"),
                      text.replace("{R}", "{S}"), text.replace("01:03", "01:30")):
            self.assertEqual(other, repair(self.root, other))

    def test_captions_require_the_corresponding_picture_and_source(self):
        self.source("近似惯性系的选取：发射飞行物 地心系 日心系", "研究飞行轨迹")
        lines = ("\\includegraphics[width=.3\\linewidth]{pictures/fig_0051_slide.png}\n"
                 "\\textbf{图2}地心系示意图：绿色箭头表示物体沿虚线轨道运动。\\label{fig:2}\n")
        self.assertEqual(lines, repair(self.root, lines))
        self.write("pictures.json", {"pictures": [
            dict(id=51, source_image="slides\\page.png", figure=True),
            dict(id=53, source_image="slides/page.png", figure=True, reference_only=True),
            dict(id=55, source_image="slides/other.png", figure=True)]})
        out = repair(self.root, lines)
        self.assertIn("飞行物从地面出发", out)
        self.assertIn(r"\label{fig:2}", out)
        for other in (lines.replace("0051", "0053"), lines.replace("0051", "0055"),
                      lines.replace("绿色箭头", "下列说法中绿色箭头")):
            self.assertEqual(other, repair(self.root, other))

    def test_no_evidence_no_changes(self):
        body = r"\tsmarkcopy{01:16}{为考虑地球自转，必须把地心作为参考系。}"
        self.assertEqual(repair(self.root, body), body)
        self.source("近似惯性系 发射飞行物 地心系 日心系", "飞行物从地面发射")
        self.assertIn("可选取不随地球自转的地心系", repair(self.root, body))
        self.source("近似惯性系 发射飞行物 地心系 日心系", "")
        self.assertEqual(repair(self.root, body), body)


if __name__ == "__main__":
    unittest.main()
