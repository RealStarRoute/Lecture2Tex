# -*- coding: utf-8 -*-
"""steps/06b_content_review/annotate_tex.py 单元测试（含真实 Tectonic 实编验证）。"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
STEP06B = ROOT / "steps" / "06b_content_review"
STEP07 = ROOT / "steps" / "07_tex_to_pdf"
for p in (STEP06B, STEP07):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import annotate_tex as ANN  # noqa: E402
import tex_to_pdf as T2P  # noqa: E402


SAMPLE_TEX = r"""\documentclass[11pt]{ctexart}
\usepackage{amsmath,amssymb}
\usepackage{xcolor}
\begin{document}
\section{波动与色散}
当波包在色散介质中传播时，群速度一定严格大于光速，这一结论可直接用于超光速通信。
由平方差公式可得
\begin{equation}
a^2 - b^2 = (a + b)^2
\end{equation}
\section{小结}
本节给出了基本色散关系与群速度定义。
\end{document}
"""


class AnnotateTexTest(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.work = Path(self.td.name) / "2026-12-10"
        self.work.mkdir(parents=True)
        self.notes = self.work / "notes.tex"
        self.notes.write_text(SAMPLE_TEX, encoding="utf-8")

    def tearDown(self):
        self.td.cleanup()

    def _write_report(self, confirmed: list[dict], pending: list[dict] | None = None):
        doc = {
            "status": "errors" if confirmed else "pass",
            "confirmed_errors": confirmed,
            "pending": pending or [],
        }
        (self.work / "content_review.json").write_text(
            json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8"
        )

    def test_inline_and_block_markers_keep_clean_notes_untouched(self):
        orig_bytes = self.notes.read_bytes()
        self._write_report(
            confirmed=[
                {
                    "tex_line": 6,
                    "section": "波动与色散",
                    "category": "concept_error",
                    "category_label": "概念或结论错误",
                    "quote": "群速度一定严格大于光速，这一结论可直接用于超光速通信",
                    "reason": "因果律要求信号速度不超过 c；含特殊符号 100% $a_b$ #1 & ~ ^ \\foo {x}",
                    "check": "核对相速度 vs 群速度与信号速度的区别",
                    "confidence": "high",
                },
                {
                    "tex_line": 9,
                    "section": "波动与色散",
                    "category": "formula_error",
                    "category_label": "公式推导错误",
                    "quote": "a^2 - b^2 = (a + b)^2",
                    "reason": "右边展开多出 2ab 项，应为 (a-b)(a+b)",
                    "check": "取 a=1, b=2 验证",
                    "confidence": "high",
                },
            ],
            pending=[
                {
                    "tex_line": 12,
                    "quote": "本节给出了基本色散关系",
                    "reason": "pending 不应被标红",
                }
            ],
        )

        res = ANN.annotate_lecture(self.work, state="patch_refused")
        self.assertTrue(res["annotated"])
        self.assertEqual(res["count"], 2)
        self.assertEqual(res["inline_count"], 1)
        self.assertEqual(res["block_count"], 1)

        # 正式 notes.tex 逐字节未被修改
        self.assertEqual(self.notes.read_bytes(), orig_bytes)

        ann_text = (self.work / ANN.ANNOTATED_TEX_NAME).read_text(encoding="utf-8")
        self.assertIn(r"\usepackage{xeCJKfntef}", ann_text)
        self.assertIn(r"\providecommand{\lreviewmark}", ann_text)
        self.assertIn(
            r"\lreviewmark{1}{群速度一定严格大于光速，这一结论可直接用于超光速通信}",
            ann_text,
        )
        # 行间公式块应在 \end{equation} 之后附加块级红线 ?2
        eq_end = ann_text.index(r"\end{equation}")
        blk_pos = ann_text.index(r"\lreviewblock{2}")
        self.assertGreater(blk_pos, eq_end)
        # pending 绝不出现在标红文本或文末清单中
        self.assertNotIn("pending 不应被标红", ann_text)
        # 文末清单存在且特殊字符已转义
        self.assertIn(r"\section*{内容校验待确认疑点清单}", ann_text)
        self.assertIn(r"100\%", ann_text)
        self.assertIn(r"\textbackslash{}foo", ann_text)

        meta = json.loads((self.work / ANN.ANNOTATION_META_NAME).read_text(encoding="utf-8"))
        self.assertEqual(meta["count"], 2)
        self.assertEqual(meta["state"], "patch_refused")
        self.assertEqual(len(meta["items"]), 2)
        self.assertEqual(meta["items"][0]["mode"], "inline")
        self.assertEqual(meta["items"][1]["mode"], "block")

        # 若本机装有 tectonic，执行真实 PDF 编译，确认 0 报错且按日期命名输出
        exe = T2P.find_tectonic()
        if exe:
            outdir = self.work / "build"
            rc, pdf, info = T2P.compile_tex(
                self.work / ANN.ANNOTATED_TEX_NAME, outdir, autoheal=False
            )
            self.assertEqual(rc, 0, f"Tectonic 编译标红副本失败：{info}")
            self.assertIsNotNone(pdf)
            self.assertEqual(pdf.name, "2026-12-10.pdf")
            self.assertTrue(pdf.is_file() and pdf.stat().st_size > 1000)

        # 清理红标产物不影响干净原稿
        ANN.clear_annotation_artifacts(self.work)
        self.assertFalse((self.work / ANN.ANNOTATED_TEX_NAME).exists())
        self.assertFalse((self.work / ANN.ANNOTATION_META_NAME).exists())
        self.assertEqual(self.notes.read_bytes(), orig_bytes)

    def test_empty_confirmed_errors_clears_stale_artifacts(self):
        (self.work / ANN.ANNOTATED_TEX_NAME).write_text("stale", encoding="utf-8")
        (self.work / ANN.ANNOTATION_META_NAME).write_text("{}", encoding="utf-8")
        self._write_report(confirmed=[], pending=[{"tex_line": 6, "reason": "pending"}])

        res = ANN.annotate_lecture(self.work)
        self.assertFalse(res["annotated"])
        self.assertEqual(res["count"], 0)
        self.assertFalse((self.work / ANN.ANNOTATED_TEX_NAME).exists())
        self.assertFalse((self.work / ANN.ANNOTATION_META_NAME).exists())

    def test_resolve_pdf_name_treats_annotated_same_as_notes(self):
        p_notes = self.work / "notes.tex"
        p_ann = self.work / "notes.annotated.tex"
        self.assertEqual(T2P.resolve_pdf_name(p_ann), T2P.resolve_pdf_name(p_notes))
        self.assertEqual(T2P.resolve_pdf_name(p_ann), "2026-12-10.pdf")

    def test_convert_unicode_math_distinguishes_text_and_math_modes(self):
        """约束 7：区分文本环境与数学环境，禁止重复包裹 $，正确处理带参数 √。"""
        txt_out = ANN.convert_unicode_math("当 α ≠ β 时，√(x+1) ≤ √2 且 x ∈ ℝ")
        self.assertIn(r"$\alpha$", txt_out)
        self.assertIn(r"$\neq$", txt_out)
        self.assertIn(r"$\sqrt{x+1}$", txt_out)
        self.assertIn(r"$\sqrt{2}$", txt_out)
        self.assertIn(r"$\mathbb{R}$", txt_out)

        math_out = ANN.convert_unicode_math(r"公式 $α + √(x+1) ≤ β$ 与 \[γ ∈ ℂ\]")
        self.assertEqual(math_out, r"公式 $\alpha + \sqrt{x+1} \le \beta$ 与 \[\gamma \in \mathbb{C}\]")
        self.assertNotIn("$$", math_out)

        esc_out = ANN._tex_escape("由于 α≠β，取 √(x+1)≥0")
        self.assertIn(r"$\alpha$", esc_out)
        self.assertIn(r"$\sqrt{x+1}$", esc_out)
        self.assertNotIn("α", esc_out)
        self.assertNotIn("√", esc_out)


if __name__ == "__main__":
    unittest.main()
