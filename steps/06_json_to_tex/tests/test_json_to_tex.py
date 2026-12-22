"""⑦ JSON to TeX：直接吃 fuse.json，出带可点击时间戳的 notes.tex。"""
from __future__ import annotations

import contextlib
import io
import json
import tempfile
import unittest
from unittest.mock import patch
from urllib.error import HTTPError
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
STEP = HERE.parent
sys.path.insert(0, str(STEP))

import json_to_tex as J


def _fuse() -> dict:
    return {
        "schema_version": 1,
        "meta": {"video": "demo.mp4", "duration": 40.0, "source": "fuse.json"},
        "sections": [{
            "id": 1, "title": "映射的定义", "t_start": 0.0, "t_end": 40.0,
            "boards": ["b1.png"],
            "blocks": [
                {"kind": "text", "text": "2.0版 映射的定义",
                 "src": "ocr:B001L001", "sources": ["ocr:B001L001"],
                 "t": 0.0, "t_span": [0.0, 2.0], "time_quality": "unit"},
                {"kind": "formula", "text": "f: X \\to Y",
                 "src": "ocr:B001L002", "sources": ["ocr:B001L002"],
                 "t": 12.0, "t_span": [11.0, 13.0], "time_quality": "unit"},
                {"kind": "speech", "text": "设 f 是从 X 到 Y 的一个映射",
                 "src": "asr:u0002", "sources": ["asr:u0002"],
                 "t": 12.0, "t_span": [12.0, 20.0], "time_quality": "unit"},
                {"kind": "figure", "text": "板书手绘图（示意图）",
                 "src": "figure:fig_0007", "sources": ["figure:fig_0007"],
                 "image": "pictures/fig_0007.png", "t": 13.0,
                 "t_span": [13.0, 14.0], "time_quality": "unit",
                 "t_source": "asr"},
            ],
        }],
    }


class ReturnSectionTest(unittest.TestCase):
    def test_rewrite_only_rejected(self):
        calls = []
        def write(n, reason):
            calls.append(reason)
            if n == 1:
                raise J.IncompleteSection("截断")
            if n == 2:
                return "", ["结构不完整"], True
            return "完整", ["完成"], False
        text, _, failed = J.write_with_returns(write)
        self.assertEqual(calls, ["", "截断", "结构不完整"])
        self.assertFalse(failed)
        self.assertEqual(text, "完整")

    def test_stop_and_keep_success(self):
        import tempfile
        with tempfile.TemporaryDirectory() as folder:
            calls = []
            def fail(n, reason):
                calls.append(n)
                return "", ["结构不完整"], True
            def run():
                return J.write_with_returns(fail)
            cache = Path(folder)
            J._checkpoint(cache, ["A"], lambda: ("正常", [], False))
            self.assertTrue(J._checkpoint(cache, ["B"], run)[2])
            self.assertEqual(calls, [1, 2, 3])
            self.assertEqual(len(list(cache.glob("*.json"))), 1)
            self.assertEqual(J._checkpoint(cache, ["A"], run)[0], "正常")
            self.assertEqual(J._checkpoint(cache, ["A"], lambda: ("重写", [], False),
                                           validate=lambda t: False)[0], "重写")

    def test_bad_content(self):
        src = {"lines":[{"text":"第一定律角动量守恒转动惯量刚体质心参考系" + str(i)} for i in range(40)]}
        for t in [r"\section{定义}", "这是未完待续", "公式成立。", "反复输出同一段话"*80]:
            self.assertTrue(J.section_rejection(src, t))
        self.assertFalse(J.section_rejection({"lines":[]}, r"$a^0=1$"))

    def test_vector_failure_retries_same_png(self):
        import tempfile
        from unittest.mock import patch
        text = r"\includegraphics[width=1cm]{pictures/fig_0014_vec.pdf}"
        with tempfile.TemporaryDirectory() as name:
            base = Path(name)
            (base / "pictures").mkdir()
            (base / "pictures/fig_0014_vec.png").touch()
            with patch.object(J, "section_compile_error", side_effect=["xdvipdfmx error", None]):
                self.assertEqual(J.validate_section(text, base), (text.replace(".pdf", ".png"), None))
            with patch.object(J, "section_compile_error", return_value="invalid math"):
                self.assertEqual(J.validate_section(text, base), (text, "invalid math"))

    def test_network_not_multiplied(self):
        calls = []
        def fail(n, reason):
            calls.append(n)
            return "", ["API 失败"], True
        self.assertTrue(J.write_with_returns(fail)[2])
        self.assertEqual(calls, [1])


class FuseInputTest(unittest.TestCase):
    def test_gateway_rejection_stops_plan_and_writing(self):
        for options in ([], ["--no-plan"]):
            with self.subTest(options=options), tempfile.TemporaryDirectory() as td:
                root = Path(td)
                (root / "fuse.json").write_text(json.dumps(_fuse()))
                out = root / "notes.tex"
                out.write_text("previous")
                denial = HTTPError("https://example.invalid", 401, "Unauthorized", {}, None)
                with patch.object(J, "open_request", side_effect=denial) as gateway, \
                        patch.object(J, "_fallback_section_tex", return_value="speech"):
                    self.assertNotEqual(J.main([td, *options]), 0)
                self.assertEqual(gateway.call_count, 1)
                self.assertEqual(out.read_text(), "previous")
                self.assertIn("401", (root / ".writing-incomplete").read_text(encoding="utf8"))

    def test_ledger_auth_failure_stops_chunk_retries(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data = _fuse()
            data["sections"] = [dict(data["sections"][0], id=i) for i in range(1, 7)]
            (root / "fuse.json").write_text(json.dumps(data))
            denial = HTTPError("https://example.invalid", 403, "Forbidden", {}, None)
            with patch.object(J, "chat", side_effect=[("broken json", {}), denial]) as chat:
                self.assertEqual(J.main([td, "--no-plan", "--course-ledger"]), 1)
            self.assertEqual(chat.call_count, 2)
            self.assertIn("403", (root / ".writing-incomplete").read_text(encoding="utf8"))
            self.assertFalse((root / "notes.tex").exists())

    def test_partial_failure_preserves_source_and_only_retries_missing_section(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            data = _fuse()
            data["sections"] = [dict(data["sections"][0], id=i) for i in range(1, 7)]
            data["sections"][0]["blocks"] = [{"kind": "speech", "text": "本节的唯一讲解材料", "t": 10.0}]
            (root / "fuse.json").write_text(json.dumps(data))
            args = [td, "--no-plan", "--no-course-ledger", "--workers", "1"]
            good = (r"\section{映射}映射由定义域和值域之间的对应关系确定。", {})
            with patch.object(J, "chat", side_effect=[RuntimeError("offline")] + [good] * 6) as chat, \
                    patch.object(J, "section_compile_error", return_value=None):
                self.assertEqual(J.main(args), 0)
                first = (root / "notes.tex").read_text(encoding="utf8")
                self.assertIn("% L2T_SECTION_FALLBACK 1", first)
                self.assertIn("本节的唯一讲解材料", first)
                preview = json.loads((root / "notes.preview.json").read_text(encoding="utf8"))
                self.assertEqual(preview["sections"][0]["status"], "fallback")
                self.assertIn("本节的唯一讲解材料", preview["sections"][0]["tex"])
                self.assertEqual(J.main(args), 0)
                self.assertEqual(chat.call_count, 7)
                self.assertNotIn("L2T_SECTION_FALLBACK", (root / "notes.tex").read_text(encoding="utf8"))

    def test_empty_response_cannot_publish_transcript(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "fuse.json").write_text(json.dumps(_fuse()))
            with patch.object(J, "chat", return_value=("", {})), \
                    patch.object(J, "_fallback_section_tex", return_value="speech"):
                self.assertNotEqual(J.main([td, "--no-plan"]), 0)
            self.assertFalse((root / "notes.tex").exists())
            preview = json.loads((root / "notes.preview.json").read_text(encoding="utf-8"))
            self.assertEqual(preview["sections_done"], 0)

    def test_missing_formula_is_repaired(self):
        seg = {"lines": [{"text": "D_f=X", "is_latex": True}]}
        txt, n = J.repair_missing_formulas(seg, "这里没有公式")
        self.assertEqual(n, 1)
        self.assertIn("D_f=X", txt)
        self.assertIn("adjustbox", txt)

    def test_load_segments_fuse(self):
        with tempfile.TemporaryDirectory() as td:
            p = Path(td) / "fuse.json"
            p.write_text(json.dumps(_fuse(), ensure_ascii=False), encoding="utf-8")
            segs, asr, tier1, fuse = J.load_segments_fuse(p)
            self.assertEqual(len(segs), 1)
            self.assertEqual(len(segs[0]["lines"]), 2)
            self.assertEqual(len(segs[0]["speech"]), 1)
            self.assertEqual(len(segs[0]["figures"]), 1)
            self.assertEqual(segs[0]["_section"]["title"], "映射的定义")
            prompt = J.build_prompt(
                segs[0], asr["segments"], "board={{board}}\nasr={{asr}}")
            self.assertIn("2.0版 映射的定义", prompt)
            self.assertIn("f: X \\to Y", prompt)
            self.assertIn("[12s] 设 f 是从 X 到 Y 的一个映射", prompt)

    def test_no_llm_writes_clickable_timestamps(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "fuse.json").write_text(
                json.dumps(_fuse(), ensure_ascii=False), encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = J.main([str(root), "--no-llm"])
            self.assertEqual(rc, 0)
            tex = (root / "notes.tex").read_text(encoding="utf-8")
            body = tex.split(r"\begin{document}", 1)[1]
            self.assertIn(r"\tsmarkcopy{", body)
            self.assertIn("映射的定义", body)
            self.assertIn("pictures/fig_0007.png", body)
            # 节末蓝框时间锚点已移除，只保留句末可点击时间戳
            self.assertNotIn("时间锚点", body)
            self.assertNotIn(r"\tstamp{", body)

    def test_show_prompt_from_fuse(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            (root / "fuse.json").write_text(
                json.dumps(_fuse(), ensure_ascii=False), encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                rc = J.main([str(root), "--show-prompt"])
            self.assertEqual(rc, 0)
            self.assertIn("fuse.json", buf.getvalue())
            self.assertIn("映射的定义", buf.getvalue())


class SanitizeCommandsTest(unittest.TestCase):
    def test_pseudo_command_inside_latin_word_is_dropped(self):
        self.assertEqual(
            J.sanitize_llm_commands(r"Cau\ch{y}列"),
            "Cauch{y}列")

    def test_real_greek_command_after_letter_is_kept(self):
        s = J.sanitize_llm_commands(r"C\theta^{n}+k\varepsilon")
        self.assertEqual(s, r"C\theta^{n}+k\varepsilon")

    def test_composition_operator_after_letter_is_kept(self):
        s = J.sanitize_llm_commands(r"$(f\circ g)'(x)=f'(g(x))g'(x)$")
        self.assertEqual(s, r"$(f\circ g)'(x)=f'(g(x))g'(x)$")



class SentenceMarksTest(unittest.TestCase):
    """一句一个时间戳：位置、可点击、不破坏排版。"""

    def _seg(self):
        return {
            "label": 1,
            "speech": [
                {"start": 10.0, "end": 12.0, "text": "a"},
                {"start": 100.0, "end": 105.0, "text": "b"},
            ],
        }

    def test_marks_each_sentence(self):
        from json_to_tex import add_sentence_marks
        txt = "第一句。第二句！\n第三行没有句号\n"
        out = add_sentence_marks(txt, self._seg(), lambda t: "%02d:%02d" % divmod(int(t), 60))
        # 三个句子（最后一行没句号也算一句），按顺序对到两段讲稿的时刻
        self.assertEqual(out.count("\\tsmarkcopy{"), 3, out)
        self.assertIn("\\tsmarkcopy{00:10}", out)
        self.assertIn("\\tsmarkcopy{01:40}", out)

    def test_skips_math_and_structure(self):
        from json_to_tex import add_sentence_marks
        txt = "\\section{标题}\n\\[\nx = 1.\n\\]\n正文一句。\n"
        out = add_sentence_marks(txt, self._seg(), lambda t: "%.0f" % t)
        self.assertNotIn("\\tsmarkcopy", out.split("\\[")[0])  # 标题不加
        self.assertEqual(out.count("\\tsmarkcopy{"), 1)        # 只正文那一句
        self.assertIn("x = 1.", out)                            # 公式原样

    def test_no_speech_is_noop(self):
        from json_to_tex import add_sentence_marks
        txt = "第一句。"
        self.assertEqual(add_sentence_marks(txt, {"speech": []}, lambda t: "0"), txt)

    def test_default_wraps_sentence_for_clipboard(self):
        """默认：整句包进 \\tsmarkcopy，点句子即复制时间戳。"""
        from json_to_tex import add_sentence_marks
        out = add_sentence_marks("一句话。", self._seg(), lambda t: "00:10")
        self.assertIn("\\tsmarkcopy{00:10}{一句话。}", out)
        self.assertNotIn("\\tsmark{tsline", out)

    def test_link_mode_wraps_sentence_with_goto(self):
        from json_to_tex import add_sentence_marks
        out = add_sentence_marks("一句话。", self._seg(), lambda t: "00:10", mode="link")
        self.assertIn("\\tsmark{tsline-1}{00:10}{一句话。}", out)

    def test_macros_defined(self):
        from build_tex_boards import TS_MACROS
        # 整句可点：两个宏都把句子文本作为参数包进去
        self.assertIn("\\newcommand{\\tsmarkcopy}[2]", TS_MACROS)
        self.assertIn("\\newcommand{\\tsmark}[3]", TS_MACROS)
        self.assertIn("app.clipboard.setString", TS_MACROS)
        self.assertIn("\\hyperlink{#1}", TS_MACROS)


class BareLatexTest(unittest.TestCase):
    """板书写法抄进正文时的兜底。"""

    def test_detects_bare_math_line(self):
        from json_to_tex import _looks_bare_latex
        self.assertTrue(_looks_bare_latex(r"|a_n| \le |a_n - a_{N+1}| + 1"))
        self.assertTrue(_looks_bare_latex(r"\text{证：设 } \{a_n\} \text{ 为 Cauchy 列}"))

    def test_keeps_normal_prose(self):
        from json_to_tex import _looks_bare_latex
        self.assertFalse(_looks_bare_latex(r"由 $\{a_n\}$ 收敛可得结论。"))
        self.assertFalse(_looks_bare_latex("这里没有数学。"))

    def test_plain_conversion_keeps_symbols(self):
        from json_to_tex import _latex_to_plain
        plain = _latex_to_plain(r"\lim_{n\to\infty} a_n \leq \varepsilon")
        self.assertIn("lim", plain)
        self.assertIn("varepsilon", plain)
        self.assertNotIn("_{n", plain)


class DisplayMathTest(unittest.TestCase):
    """定界符各占一行的行间公式必须原样保留（2026-10-28 data/1 实测被整段删掉）。"""

    PROOF = "\n".join([
        r"\begin{proof}",
        r"取 $\varepsilon=1$，则当 $m,n>N$ 时，有",
        r"\[",
        r"|a_m-a_n|<1.",
        r"\]",
        r"于是",
        r"$$",
        r"|a_n|\leq |a_n-a_{N+1}|+|a_{N+1}|.",
        r"$$",
        r"\end{proof}",
    ])

    def test_fix_bare_latex_keeps_paired_display_math(self):
        out = J.fix_bare_latex(self.PROOF)
        self.assertEqual(out, self.PROOF)

    def test_unpaired_delimiter_is_still_dropped(self):
        out = J.drop_stray_delims("正文。\n\\]\n下一句。")
        self.assertEqual(out, "正文。\n下一句。")

    def test_bare_line_outside_math_still_dropped(self):
        out = J.fix_bare_latex("正文。\n|a_n| \\le |a_n - a_{N+1}| + 1\n下一句。")
        self.assertNotIn("a_{N+1}", out)

    def test_sentence_marks_skip_display_math(self):
        seg = {"label": 1, "speech": [{"start": 10.0}, {"start": 20.0}]}
        txt = "第一句。\n\\[\nx=1。\n\\]\n第二句。\n\\[ y=2。 \\]\n第三句。"
        out = J.add_sentence_marks(txt, seg, J.fmt_clock, "copy")
        self.assertIn("\\[\nx=1。\n\\]", out)
        self.assertIn("\\[ y=2。 \\]", out)
        # 单行 \[…\] 之后的散文仍要打标记（原实现在这里卡在「公式里」不出来）
        self.assertIn("\\tsmarkcopy{00:20}{第三句。}", out)


class PlaceAfterHeadingTest(unittest.TestCase):
    def test_time_line_goes_under_section_heading(self):
        body = "\\section{Cauchy 列}\n正文。"
        out = J.place_after_heading(body, "TIME")
        self.assertEqual(out, "\\section{Cauchy 列}\nTIME\n正文。")

    def test_no_heading_puts_line_first(self):
        self.assertEqual(J.place_after_heading("封面", "TIME"), "TIME\n封面")


class ProseGuardTest(unittest.TestCase):
    """正文守卫不能误伤合法正文（2026-10-28 data/1 实测）。"""

    def test_textbf_in_prose_is_not_a_fragment(self):
        line = r"对于级数 $\sum_{k=1}^{\infty} b_k$，定义它的\textbf{部分和}为前 $n$ 项之和"
        self.assertEqual(J.fix_bare_latex(line), line)

    def test_written_chinese_connective_survives(self):
        self.assertEqual(J.strip_fillers("也就是说，级数收敛。"), "也就是说，级数收敛。")
        self.assertEqual(J.strip_fillers("由定义，就是说，可得。"), "由定义，可得。")

class FigureInsertTest(unittest.TestCase):
    def _figs(self):
        return [{"image": "pictures/a.png", "image_clean": "pictures/a_clean.png",
                 "text": "数轴示意图", "t": 61.0, "_n": 3},
                {"image": "pictures/b.png", "text": "函数图像", "t": None, "_n": 4}]

    def test_marker_is_replaced_in_place_and_rest_goes_before_summary(self):
        txt = "例题正文。\n%%FIG1%%\n后文。\n\n\\paragraph{本节小结}\n小结。"
        out, n = J.insert_figures(txt, self._figs(), Path("/nonexistent"))
        self.assertEqual(n, 1)
        self.assertLess(out.index("例题正文"), out.index("a_clean.png"))
        self.assertLess(out.index("a_clean.png"), out.index("后文"))
        self.assertLess(out.index("b.png"), out.index("本节小结"))
        self.assertIn("图 3", out)
        self.assertNotIn("%%FIG", out)

    def test_duplicate_or_bad_markers_are_dropped(self):
        out, n = J.insert_figures("%%FIG1%%\n%%FIG1%%\n%%FIG9%%", self._figs()[:1],
                                  Path("/nonexistent"))
        self.assertEqual(n, 1)
        self.assertEqual(out.count("a_clean.png"), 1)
        self.assertNotIn("%%FIG", out)

    def test_tikz_redraw_sits_beside_original(self):
        with tempfile.TemporaryDirectory() as td:
            (Path(td) / "pictures").mkdir()
            (Path(td) / "pictures" / "a.tikz").write_text(
                "\\begin{tikzpicture}\n\n\\draw (0,0)--(1,0);\n\\end{tikzpicture}\n",
                encoding="utf-8")
            g = dict(self._figs()[0], tikz="pictures/a.tikz")
            tex = J.figure_tex(g, Path(td))
        self.assertIn("a_clean.png", tex)
        self.assertIn("\\resizebox{\\linewidth}{!}{\\begin{tikzpicture}", tex)
        self.assertNotIn("\n\n\\draw", tex)         # 空行会在 \resizebox 里炸


class ProseBlockRepairTest(unittest.TestCase):
    def test_whole_board_prose_is_not_repaired(self):
        raw = "\\text{有结论：在} \\mathbb{R} \\\\\n\\text{则} F \\\\\n\\text{证明：}"
        self.assertTrue(J._is_prose_block(raw))
        self.assertTrue(J._is_prose_block("\\begin{verbatim}\nabc\n\\end{verbatim}"))
        self.assertFalse(J._is_prose_block("$\\lim_{n\\to\\infty} a_n = a$"))
        self.assertFalse(J._is_prose_block("\\text{当} n>N \\text{时} |a_n-a|<\\varepsilon"))


class AdjacentCommandTest(unittest.TestCase):
    def test_second_command_keeps_backslash(self):
        s = "$[a,b]\\subseteq\\bigcup_{i=1}^n U_i$"
        self.assertEqual(J.sanitize_llm_commands(s), s)


class GluedInlineMathTest(unittest.TestCase):
    def test_adjacent_inline_formulas_are_split(self):
        self.assertEqual(J.split_glued_inline_math("设 $g(x) = 2x^2$$g$ 是映射"),
                         "设 $g(x) = 2x^2$ $g$ 是映射")

    def test_display_math_untouched(self):
        for t in ("$$f(g(x)) = 1.$$", "得$$f(x)$$，且", "$$\n\\sum a_n\n$$", "价格 \\$5 与 $x$"):
            self.assertEqual(J.split_glued_inline_math(t), t)


class InPlaceFormulaRepairAndWideMatrixTest(unittest.TestCase):
    def test_preamble_raises_max_matrix_cols(self):
        self.assertIn(r"\setcounter{MaxMatrixCols}{32}", J.PREAMBLE)

    def test_repair_filters_noise_and_inserts_at_matching_paragraph(self):
        body = (
            "\\section{域同构}\n\n"
            "第一段讨论群与二元运算中的单位元 $e$ 与逆元 $a^{-1}$。\n\n"
            "第二段定义域同构：要求保持加法与乘法 $f(a\\cdot b)=f(a)f(b)$。\n\n"
            "第三段介绍素域与特征。\n\n"
            "\\paragraph{本节小结}\n总结本节。\n"
        )
        seg = {
            "t_start": 0.0,
            "t_end": 100.0,
            "lines": [
                {"text": "$0=$", "is_latex": True, "t_first": 10.0},
                {"text": r"\hline", "is_latex": True, "t_first": 15.0},
                {"text": r"+ & 0 & 1 \\", "is_latex": True, "t_first": 16.0},
                {"text": "$m = m = 0$", "is_latex": True, "t_first": 18.0},
                {"text": r"$m = m \mid= 0 \cdot 1 = 0$", "is_latex": True, "t_first": 18.5},
                {"text": r"$\frac{\Omega \times \Omega \xrightarrow{f} \Omega}{(a,b) \mapsto f(ab)}$", "is_latex": True, "t_first": 19.0},
                {"text": r"$\mathbb{Z}_p$ $\mathbb{Z} \subset \mathbb{Q}_0$", "is_latex": True, "t_first": 84.0},
                # 跨节残留专用下标符号 \mathbb{Q}_0（整节正文未出现）不应硬插
                {"text": r"$\mathbb{Z} \subset \mathbb{Q}_0$", "is_latex": True, "t_first": 85.0},
                # 已在第二段出现（仅多前缀 (ii)），不应重复补录
                {"text": r"(ii) $f(a\cdot b)=f(a)f(b)$", "is_latex": True, "t_first": 50.0},
                # 哑元换名等价（g(x\cdot y)=g(x)g(y) 与 f(a\cdot b)=f(a)f(b) 结构完全一致），不应重复补录
                {"text": r"$g(x\cdot y)=g(x)g(y)$", "is_latex": True, "t_first": 52.0},
                # 真正遗漏且匹配第一段的公式，应就地插到第一段之后、第二段之前
                {"text": r"a \cdot a^{-1} = e", "is_latex": True, "t_first": 20.0},
            ],
        }
        out, n = J.repair_missing_formulas(seg, body)
        self.assertEqual(n, 1)
        self.assertNotIn("档2 公式补录", out)
        self.assertNotIn("$0=$", out)
        self.assertNotIn(r"\hline", out)
        self.assertNotIn("m = m = 0", out)
        # 应插在第一段与第二段之间，而非堆在节末
        p1 = out.index("第一段讨论群")
        pf = out.index(r"a \cdot a^{-1} = e")
        p2 = out.index("第二段定义域同构")
        self.assertLess(p1, pf)
        self.assertLess(pf, p2)

    def test_wrap_cjk_in_math_preserves_text_commands(self):
        src = (
            "设 $\\{信息\\}$ 是集合。\n"
            "\\begin{center}\n"
            "\\adjustbox{max width=\\linewidth}{$\\displaystyle\n"
            "\\{信息\\} \\xrightarrow{\\ \\text{编码}\\ } \\{码字\\} \\subset \\text{纠错码}\n"
            "$}\n"
            "\\end{center}\n"
            "下标 $a_信息 = 1$ 与注释 % $裸中文$\n"
        )
        out = J.wrap_cjk_in_math(src)
        self.assertIn(r"$\{\text{信息}\}$", out)
        self.assertIn(r"\{\text{信息}\} \xrightarrow{\ \text{编码}\ } \{\text{码字}\} \subset \text{纠错码}", out)
        self.assertNotIn(r"\text{\text{", out)
        self.assertIn(r"$a_{\text{信息}} = 1$", out)
        self.assertIn("% $裸中文$", out)

    def test_sanitize_llm_commands_preserves_bigl_and_pmod(self):
        src = r"$f\bigl(f(a,b), c\bigr) = f\bigl(a, f(b,c)\bigr)$ 且 $a+b \equiv c\pmod{p}$"
        self.assertEqual(J.sanitize_llm_commands(src), src)

    def test_audit_missing_formulas_does_not_mutate_and_classifies_skip_reasons(self):
        """约束 6：audit 模式零侵入，记录疑似遗漏与跳过原因；合法短公式在正文不受影响。"""
        body = "设 $x^2+y^2=1$ 为单位圆方程。本节讨论矩阵 $A$ 与向量 $v$ 的乘法。\n"
        seg = {
            "label": 1,
            "lines": [
                {"text": "x^2+y^2=1", "is_latex": True, "t": 10.0},
                {"text": r"r \le n", "is_latex": True, "t": 12.0},
                {"text": r"g(x)=r(x) \Leftarrow", "is_latex": True, "t": 14.0},
                {"text": r"Av = \lambda v", "is_latex": True, "t": 16.0},
            ],
        }
        rows = J.audit_missing_formulas(seg, body)
        statuses = {r["raw"]: (r["status"], r["skip_reason"]) for r in rows}
        self.assertNotIn("x^2+y^2=1", statuses)  # 正文合法短公式已覆盖
        self.assertEqual(statuses[r"r \le n"][0], "filtered")
        self.assertEqual(statuses[r"g(x)=r(x) \Leftarrow"][0], "filtered")
        self.assertEqual(statuses[r"Av = \lambda v"][0], "skipped_audit_mode")

    def test_insert_mode_rejects_garbage_short_fragments_and_after_proof(self):
        """约束 6 & 9：insert 模式拒绝 OCR 乱码、短残片，也不得在 proof 紧邻后硬插。"""
        body = (
            "\\begin{proof}\n"
            "设 $x^2+y^2=1$，显然成立。\n"
            "\\end{proof}\n"
        )
        seg = {
            "label": 1,
            "lines": [
                {"text": r"r \le n", "is_latex": True, "t": 10.0},
                {"text": r"f(x)=g(x) \Leftarrow", "is_latex": True, "t": 12.0},
                {"text": r"Av = \lambda v", "is_latex": True, "t": 15.0},
            ],
        }
        out, n = J.repair_missing_formulas(seg, body)
        self.assertEqual(n, 0)
        self.assertIn("$x^2+y^2=1$", out)

    def test_figure_tex_normalizes_ppt_prefix(self):
        from figure_render import figure_tex
        with tempfile.TemporaryDirectory() as td:
            tex = figure_tex({"image": "pictures/fig_1.png", "text": "PPT：有限域表格", "_n": 1}, Path(td))
            self.assertIn("PPT：有限域表格", tex)
            self.assertNotIn("$PPT$", tex)

    def test_tsmarkcopy_balanced_braces_and_idempotent(self):
        """约束 7：平衡括号解析避免在 \\textbf{...。} 内部截断，且多次调用严格幂等。"""
        seg = {
            "label": 1,
            "speech": [
                {"start": 10.0, "end": 15.0, "text": "第一步列元素在有限域中成立"},
                {"start": 16.0, "end": 22.0, "text": "第二步构造不可约多项式"},
            ],
        }
        src = "\\textbf{第一步：列元素。}在有限域中成立。\n第二步构造不可约多项式。\n"
        once = J.add_sentence_marks(src, seg, clock=lambda t: f"00:{int(t):02d}", mode="copy")
        # 绝不拆断 \textbf{...} 也不产生空 \tsmarkcopy{...}{}
        self.assertNotIn("\\tsmarkcopy{", once.split("\\textbf{")[1].split("}")[0])
        self.assertNotIn("}{}", once)
        # 二次调用严格幂等
        twice = J.add_sentence_marks(once, seg, clock=lambda t: f"00:{int(t):02d}", mode="copy")
        self.assertEqual(once, twice)


if __name__ == "__main__":
    unittest.main()
