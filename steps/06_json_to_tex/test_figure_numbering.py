# -*- coding: utf-8 -*-
"""验证插图全局顺排重编号与紧邻前文「如图 N / 见图 N」引用同步。"""
from __future__ import annotations

import unittest

import figure_numbering as fn


class FigureNumberingTest(unittest.TestCase):
    def test_local_plot_keeps_exercise_id(self):
        src = r"""\begin{problem}
分布曲线如习题 7-3 图所示。
\end{problem}

\begin{center}
\includegraphics{pictures/x.png}
{\small\textbf{图 1}\quad 分布曲线}\label{fig:1}
\end{center}"""
        out = fn.renumber_and_sync_figures(src)
        self.assertIn("如本讲图 1 所示（习题 7-3）",out)
        self.assertEqual(fn.renumber_and_sync_figures(out),out)
        for text in [src.replace("分布曲线如", "相图如"),src.replace("\n\n", "\n新内容\n")]:
            self.assertEqual(fn.renumber_and_sync_figures(text), text)

    def test_generated_figure_in_redundant_float(self):
        src = r"""\begin{figure}[htbp]
\centering
\begin{center}
\includegraphics[width=.55\linewidth]{pictures/f.png}
\\[2pt]{\small\textbf{图 1}\quad $PPT$：速率分布图 \tstamp{25:40}{图 · 25:40}\allowbreak}\label{fig:1}
\end{center}
\caption{速率分布}
\end{figure}"""
        out = fn.renumber_and_sync_figures(src)
        self.assertNotIn(r"\begin{figure}", out)
        self.assertEqual(out.count("\n"), src.count("\n"))
        self.assertEqual(out.count(r"\label{fig:1}"), 1)
        self.assertIn(r"\tstamp{25:40}", out)
        self.assertEqual(out, fn.renumber_and_sync_figures(out))
        other = src.replace("{速率分布}", "{温度不同时的实验测量}")
        self.assertEqual(fn.renumber_and_sync_figures(other), other)

    def test_renumber_out_of_order_and_sync_adjacent_refs(self):
        src = "\n".join([
            r"\section{弹簧系统}",
            r"加力 $F$ 时为初态，如图 3 所示。",
            "",
            r"\begin{center}",
            r"\includegraphics[width=.55\linewidth]{pictures/fig_a.png}",
            r"\\[2pt]{\small\textbf{图 9}\quad $PPT$：四幅示意图}",
            r"\end{center}",
            "",
            r"\begin{center}",
            r"\includegraphics[width=.55\linewidth]{pictures/fig_b.png}",
            r"\\[2pt]{\small\textbf{图 7}\quad $PPT$：受力分析}",
            r"\end{center}",
            "",
            r"撤去力 $F$ 后为末态，见图 5。",
            r"\begin{center}",
            r"\includegraphics[width=.55\linewidth]{pictures/fig_c.png}",
            r"\\[2pt]{\small\textbf{图 11}\quad $PPT$：末态形变}",
            r"\end{center}",
        ])
        before = fn.audit_figures(src)
        self.assertTrue(before["order_broken"])
        self.assertEqual(len(before["adjacent_mismatches"]), 2)

        fixed = fn.renumber_and_sync_figures(src)
        after = fn.audit_figures(fixed)
        self.assertFalse(after["order_broken"])
        self.assertEqual(after["adjacent_mismatches"], [])
        self.assertIn("如图 1 所示", fixed)
        self.assertIn(r"\textbf{图 1}\quad", fixed)
        self.assertIn(r"\textbf{图 2}\quad", fixed)
        self.assertIn("见图 3", fixed)
        self.assertIn(r"\textbf{图 3}\quad", fixed)

    def test_does_not_touch_cross_section_reference(self):
        src = "\n".join([
            r"前面回忆一下如图 99 所示的结论。",
            r"\section{新的一节}",
            r"\begin{center}",
            r"\includegraphics[width=.55\linewidth]{pictures/fig_a.png}",
            r"\\[2pt]{\small\textbf{图 1}\quad $PPT$：新图}",
            r"\end{center}",
        ])
        fixed = fn.renumber_and_sync_figures(src)
        self.assertIn("如图 99 所示", fixed)

    def test_syncs_post_figure_ref_tikz_and_adds_label(self):
        src = "\n".join([
            r"\section{刚体进动}",
            r"\begin{center}",
            r"\resizebox{.62\linewidth}{!}{\begin{tikzpicture}\end{tikzpicture}}",
            r"\\[2pt]{\small\textbf{图 8}\quad 陀螺示意图}",
            r"\end{center}",
            r"由图 5 可见，进动方向垂直于角动量。",
        ])
        fixed = fn.renumber_and_sync_figures(src)
        self.assertIn(r"\label{fig:1}", fixed)
        self.assertIn("由图 1 可见", fixed)
        self.assertEqual(fn.audit_figures(fixed)["adjacent_mismatches"], [])

    def test_load_fuse_preserves_image_redraw_for_figure_tex(self):
        import json
        import tempfile
        from pathlib import Path
        import json_to_tex as jt

        with tempfile.TemporaryDirectory() as td:
            base = Path(td)
            (base / "pictures").mkdir()
            (base / "pictures" / "fig_0001.png").write_bytes(b"raw")
            (base / "pictures" / "fig_0001_vec.pdf").write_bytes(b"%PDF")
            (base / "pictures" / "fig_0001_redraw.png").write_bytes(b"redraw")
            fuse = {
                "meta": {"title": "测试"},
                "sections": [{
                    "id": 1,
                    "title": "第一节",
                    "blocks": [{
                        "kind": "figure",
                        "text": "板书：手绘曲线",
                        "image": "pictures/fig_0001.png",
                        "image_vec": "pictures/fig_0001_vec.pdf",
                        "image_redraw": "pictures/fig_0001_redraw.png",
                        "t": 12.0,
                        "src": "figure:fig_0001",
                    }],
                }],
            }
            segs, _ = jt.load_segments_tier1(fuse)
            figs = segs[0]["figures"]
            self.assertEqual(len(figs), 1)
            self.assertEqual(figs[0].get("image_redraw"), "pictures/fig_0001_redraw.png")
            tex = jt.figure_tex(figs[0], base)
            self.assertIn("pictures/fig_0001_redraw.png", tex)
            # 未提供分数时 auto 默认并排对照
            self.assertIn("板书原图", tex)

            # Critic >= 0.90 在默认 auto 模式下自动替换（不并排）
            figs[0]["image_redraw_score"] = 0.93
            tex_hi = jt.figure_tex(figs[0], base)
            self.assertIn("pictures/fig_0001_redraw.png", tex_hi)
            self.assertNotIn("板书原图", tex_hi)

            # Critic < 0.90 保持并排对照
            figs[0]["image_redraw_score"] = 0.85
            tex_mid = jt.figure_tex(figs[0], base)
            self.assertIn("pictures/fig_0001_redraw.png", tex_mid)
            self.assertIn("板书原图", tex_mid)

    def test_cross_step_figure_schema_passthrough(self):
        from pathlib import Path
        import sys
        steps_dir = str(Path(__file__).resolve().parent.parent)
        if steps_dir not in sys.path:
            sys.path.insert(0, steps_dir)
        from figure_schema import FIGURE_PASSTHROUGH_FIELDS
        import json_to_tex as jt

        block = {
            "kind": "figure",
            "text": "板书：测试图",
            "image": "pictures/fig_0001.png",
            "t": 10.0,
            "src": "figure:fig_0001",
            "image_clean": "pictures/fig_0001_clean.png",
            "image_redraw": "pictures/fig_0001_redraw.jpg",
            "image_redraw_score": 0.92,
            "image_vec": "pictures/fig_0001_vec.pdf",
            "tikz": "pictures/fig_0001.tikz",
            "anchor_text": "定理 1",
        }
        segs, _ = jt.load_segments_tier1({
            "meta": {"title": "契约测试"},
            "sections": [{"id": 1, "title": "节 1", "blocks": [block]}],
        })
        fig = segs[0]["figures"][0]
        for key in FIGURE_PASSTHROUGH_FIELDS:
            self.assertEqual(fig.get(key), block[key], f"字段 {key} 在 06 透传丢失")


if __name__ == "__main__":
    unittest.main()
