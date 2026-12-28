"""Offline checks for mutually exclusive claims about labelled subfigures."""
import json
from pathlib import Path
import sys
import tempfile
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import figure_selection as fs


class PanelCaptions(unittest.TestCase):
    title = "PPT：气体循环示意图"
    caption = title + "，展示气体在(x)(y)放热压缩与(z)吸热膨胀三个阶段。"
    explanation = (r"图中三阶段为：\((x)\) 向低温热源放热 \(Q_c\) 并压缩，"
                   r"\((y)\) 绝热压缩，\((z)\) 吸热膨胀，三个阶段依次连接。")
    tex = "%%FIG3%%\n\n" + explanation

    def test_neutral_title_for_both_heat_and_motion_conflicts(self):
        self.assertEqual(fs._consistent_panel_caption(self.caption, self.tex, 3), self.title + "。")
        for claim in ["（甲）", "（B）吸热", "（B）压缩"]:
            cap = "过程图：（A）放热，" + claim + "。"
            out = fs._consistent_panel_caption(cap, "%%FIG5%%\n上图（A）放热，（B）放热膨胀。", 5)
            self.assertEqual(out, "过程图。" if "B" in claim else cap)

    def test_keep_compatible_and_ambiguous_captions(self):
        check = fs._consistent_panel_caption
        for cap in [self.caption.replace("放热压缩", "压缩"),
                    self.caption.replace("(x)(y)放热压缩", "(x)放热压缩与(y)绝热压缩"),
                    self.caption.replace("展示", "展示额外参数与"),
                    self.caption.replace("放热压缩", "不放热压缩"),
                    self.caption.replace("(x)", "(q)"),
                    self.caption.replace("(y)", "(x)"),
                    self.caption.replace("阶段。", "阶段，外压已知。")]:
            self.assertEqual(check(cap, self.tex, 3), cap)
        for text in [self.tex.replace("图中", "错误假设图中"),
                     self.tex.replace("图中", "下图中"),
                     self.tex.replace("图中", "例题。图中"),
                     self.tex.replace("图中", "%%FIG4%%\n图中"),
                     self.tex.replace("图中", "另一个例子中"),
                     self.tex.replace("绝热", "非绝热"),
                     self.tex.replace("(y)", "(x)")]:
            self.assertEqual(check(self.caption, text, 3), self.caption)

    def test_render_remapped_slot_with_and_without_selection_file(self):
        item = dict(id="FIG003", index=3, image="pictures/f.png", caption=self.caption,
                    source_id="figure:fig_0002", timestamp=55.0)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "selected_figures.json"
            for decision in (None, dict(id="FIG003", selected=True)):
                if decision:
                    path.write_text(json.dumps([decision]), encoding="utf8")
                result, report = fs.render_dsh_figures_in_tex(self.tex, [item], path, path.parent)
                self.assertEqual(report["placed_count"], 1)
                self.assertIn(self.title + "。", result)
                self.assertIn(self.explanation, result)
                self.assertIn(r"\label{fig:1}", result)
                self.assertEqual(item["caption"], self.caption)
            path.write_text(json.dumps([dict(id="FIG003", selected=True, caption="活塞与气缸的位置。")]),
                            encoding="utf8")
            result, _ = fs.render_dsh_figures_in_tex(self.tex, [item], path, path.parent)
            self.assertIn("活塞与气缸的位置。", result)


if __name__ == "__main__":
    unittest.main()
