import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch, Mock

from app import editions as ed, cheatsheet, pdf_tools
from app.routes import pku_routes


class EditionTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        for target, value in [(ed.config.runtime_dir, self.root), (ed.config.load, {}),
                              (ed.config.llm_settings, {})]:
            ctx = patch.object(ed.config, target.__name__, return_value=value)
            ctx.start()
            self.addCleanup(ctx.stop)

    def test_protect_math_and_question_and_reuse(self):
        body = r"""\section{测试}
\tsmarkcopy{00:10}{先聊几句昨天的天气。}
定义：令函数为常数。
\[
f(x)=1
\]
例题：求下列积分。
这是解答的第一步。
再代入常数函数。
\end{document}"""
        tex = r"\documentclass{ctexart}\begin{document}" + body
        response = json.dumps({"drop":[{"id":i, "reason":"重复"} for i in range(20)]})
        with patch.object(ed.summarize, "_chat", return_value=response) as chat:
            for color in ed.PALETTES:
                out = ed.render(tex, "brief-"+color)
                self.assertNotIn("天气", out)
                for v in ["定义", "f(x)=1", "例题", "第一步", "再代入"]:
                    self.assertIn(v, out)
                self.assertIn(ed.PALETTES[color][1], out)
                self.assertIn(body, ed.render(tex, "full-"+color))
            self.assertEqual(1, chat.call_count)

    def test_invalid_response_is_not_applied(self):
        with patch.object(ed.summarize, "_chat", return_value='{"drop":[1]}'):
            with self.assertRaises(ValueError):
                ed.shorten("讲一个无关的故事。\n定义如下。")

    def test_single_column_card(self):
        item = dict(topic="微分", title="导数", body="某一函数的导数", warning=False, priority=4)
        with patch.object(cheatsheet, "CHEATSHEET_DIR", self.root), patch.object(ed, "card_questions", return_value={}):
            for color, (_, accent, _, _) in ed.PALETTES.items():
                src, _, _ = cheatsheet._layout_page("数学", [[item]], 1, False, False, 1, 1, color)
                self.assertIn(accent, src)
                self.assertNotIn(r"\begin{multicols}", src)

    def test_enqueue_and_save(self):
        srv = Mock()
        srv._queue_enabled.return_value = False
        with patch.object(ed.config, "notes_api_source", return_value=None):
            pku_routes._make_enqueue_fn(srv, {}, "local", "brief-blue")(
                media_path="a", title="b", category="c")
        self.assertEqual("brief-blue", srv.MGR.create.call_args.args[1]["edition"])
        work = self.root / "数学" / "3"
        work.mkdir(parents=True)
        pdf = work / "export.pdf"
        pdf.write_bytes(b"%PDF-1.7")
        with patch("app.routes.tools_routes.subprocess.Popen"), patch.dict("os.environ", {"LECTURE_VAULT_DIR":str(self.root), "JIXUE_EXPORT_DIR":str(self.root)}), \
             patch.object(pdf_tools, "build_styled_pdf", return_value={"pdf_path":str(pdf),"filename":"蓝.pdf"}):
            path = ed.export_personal(work, "brief-blue", Mock())
            self.assertEqual(path.read_bytes(), pdf.read_bytes())

    def test_lecture_editions_combine_with_layout(self):
        (self.root / "notes.tex").write_text(r"\begin{document}原文\end{document}", encoding="utf8")
        with patch.object(pdf_tools.vault, "list_lectures", return_value=[dict(id="abc", title="高代")]), \
             patch.object(pdf_tools.vault, "resolve_lecture_dir", return_value=self.root), \
             patch.object(pdf_tools, "STYLED_DIR", self.root / "out"), \
             patch.object(ed, "_select_focus", return_value={}), \
             patch.object(ed, "shorten", return_value="精简正文"):
            ids = set()
            for edition, label in ed.LECTURE_EDITIONS.items():
                for layout in ("ipad", "print"):
                    result = pdf_tools.build_styled_pdf("abc", layout, edition=edition, compile_pdf=False)
                    ids.add(result["id"])
                    src = Path(result["tex_path"]).read_text(encoding="utf8")
                    self.assertIn(label, result["filename"])
                    self.assertIn("精简正文" if edition.startswith("brief") else "原文", src)
                    self.assertIn(ed.FONT_TEX[edition.split("-")[1]], src)
                    self.assertIn("right=68mm" if layout == "ipad" else "right=10mm", src)
            self.assertEqual(len(ids), 12)
            self.assertEqual(ed.last_edition("abc"), "")
            with self.assertRaises(ValueError):
                pdf_tools.build_styled_pdf("abc", "print", edition="sheet-blue")

    def test_lecture_preference_is_isolated(self):
        ed.remember_edition("abc", "brief-yellow")
        ed.remember_edition("abc", "standard")
        self.assertEqual(ed.last_edition("abc"), "brief-yellow")
        self.assertEqual(ed.last_edition("def"), "")

    def test_no_tex(self):
        (self.root / "cloud.pdf").write_bytes(b"pdf")
        with patch.object(pdf_tools.vault, "list_lectures", return_value=[{"id":"abc"}]), \
             patch.object(pdf_tools.vault, "resolve_lecture_dir", return_value=self.root):
            with self.assertRaisesRegex(ValueError,"notes.tex"):
                pdf_tools.build_styled_pdf("abc","brief-red")

    def test_repetition_requires_prior_formulas_and_protects_exercises(self):
        formulas = [r"\[x^{10}+y^{20}+z^{30}=100\]", r"\[a_{11}+b_{22}+c_{33}=200\]"]
        lines = [r"\section{原理}", *formulas, r"\subsection{原理}", "前置说明。",
                 *formulas, "再重复一次。", "重新整理。", "因此结论成立。"]
        rows = [(t, True) for t in lines]
        self.assertEqual([(5, 9)], list(ed.repeated_steps(rows, {5,6,7,8})))
        self.assertFalse(list(ed.repeated_steps(rows, {5})))
        rows[7] = ("习题：求值。", True)
        self.assertFalse(list(ed.repeated_steps(rows, {5,6,7,8})))

    def test_all_statement_highlights_preserve_source(self):
        pre = r"""\documentclass{ctexart}
\usepackage{amsthm}
\newtheorem{theorem}{定理}[section]
\newtheorem{example}{例}
"""
        body = r"""\begin{document}
\begin{theorem}[代数基本定理]\label{th:algebra}内容\end{theorem}
\begin{proof}推导\end{proof}
\end{document}"""
        blue = ed.render(pre+body, "full-blue")
        self.assertTrue(blue.endswith(body.split(r"\begin{document}", 1)[1]))
        self.assertIn(r"\jxHighlight{theorem}{jxWash}", blue)
        self.assertIn(r"\jxHighlight{proposition}{jxLight}", blue)
        self.assertNotIn(r"\jxHighlight{proof}", blue)
        self.assertNotIn(r"\jxHighlight{example}", blue)
        self.assertIn(r"\unvbox\jxStatement", blue)
        for color in ed.PALETTES:
            for mode in ("full", "brief"):
                styled = ed.render(pre+body, mode+"-"+color)
                self.assertIn("jxStatementStyle", styled)
                self.assertIn(ed._FOCUS_COLORS[color][3], styled)
        custom = pre.replace(r"\newtheorem",r"\theoremstyle{plain}\newtheorem")
        self.assertNotIn("jxStatementStyle", ed.render(custom+body,"full-blue"))

    def test_focus_uses_only_source_and_reuses_selection(self):
        original = r"""\tsmarkcopy{00:15}{若矩阵的极小多项式整除给定多项式，则代入矩阵得零。}
"""
        body = "\\section{整除判据}\n" + original + "其他叙述。\n"*180
        question = "如何判断多项式是否零化矩阵？"
        reply = json.dumps({"points":[{"id":1,"question":question,"summary":"不可插入的错误陈述"}]})
        with patch.object(ed.summarize, "_chat", return_value=reply) as chat:
            pts = ed._select_focus(body)
            self.assertEqual(pts, ed._select_focus(body))
            self.assertEqual(chat.call_count, 1)
        marked = ed.highlight_key_points(body, pts)
        self.assertIn(question, marked)
        self.assertIn(original, marked)
        self.assertNotIn("错误陈述", marked)
        self.assertEqual(marked.count(r"\jxStart"),1)
        self.assertNotIn(question, ed.highlight_key_points(body.replace(original,""),pts))

    def test_invalid_focus_and_network_failure_keep_text(self):
        body = "\\section{知识}\n" + "对任意实数，其平方都大于或等于零。\n"*100
        reply = json.dumps({"points":[{"id":1,"question":r"\input{bad}？"}, {"id":-1,"question":"为什么呢？"}]})
        with patch.object(ed.summarize, "_chat", side_effect=[TimeoutError(),reply]):
            for _ in range(2):
                self.assertEqual(ed.highlight_key_points(body,ed._select_focus(body)),body)

    def test_focus_keeps_caveat_with_display(self):
        text = "一般方阵的维数公式如下\n\\[\nd=n,\n\\]\n"
        warning = "这里不能默认等于矩阵阶数。\n"
        result = ed.highlight_key_points(text+warning, {text.strip():"维数由什么决定？"})
        self.assertIn(text+warning+"\n\\jxFinish",result)

    def test_guided_sheet_shares_questions_not_colors(self):
        card = dict(topic="分析", title="极限", body="极限存在则数列有界。", priority=5)
        q = "如何由收敛性判断有界性？"
        reply = json.dumps({"points":[{"id":0,"question":q}]})
        with patch.object(cheatsheet, "CHEATSHEET_DIR", self.root), \
             patch.object(ed.summarize, "_chat", return_value=reply) as chat:
            for color, (_, accent, _, tint) in ed.PALETTES.items():
                src, _, items = cheatsheet._layout_page("数学", [[card]], 1, False, False, 1, 1, color)
                for token in [accent, tint, card["body"], q, ed.FONT_TEX[color]]:
                    self.assertIn(token, src)
                self.assertEqual(len(items), 1)
            chat.assert_called_once()

    def test_sheet_rejects_unrelated_comparison(self):
        card = dict(topic="商环同构", title="商环表示", body="矩阵代数同构于相应的商环。")
        with patch.object(ed, "_focus_questions", return_value={0:"商环与多项式环何时同构？"}):
            self.assertFalse(ed.card_questions([card]))

    def test_focus_reused_between_all_three_palettes(self):
        body = "\\section{数列}\n收敛数列一定有界，但有界数列不一定收敛。\n" + "证明步骤。\n"*180
        q = "有界数列一定收敛吗？"
        tex = "\\documentclass{ctexart}\n\\begin{document}\n" + body + "\\end{document}"
        ans = json.dumps({"points":[{"id":2,"question":q}]})
        with patch.object(ed.summarize, "_chat", return_value=ans) as chat:
            for color in ed.PALETTES:
                self.assertIn(q, ed.render(tex, "full-"+color))
            chat.assert_called_once()

    def test_cjk_fonts_are_optional_and_leave_math_untouched(self):
        body = r"矩阵 $A^2=I$"
        tex = r"\begin{document}" + body + r"\end{document}"
        with patch.object(ed, "_select_focus", return_value={}), \
             patch.object(ed, "shorten", side_effect=lambda text: text):
            for color, font in (("red", "STSong"), ("yellow", "KaiTi"), ("blue", "Microsoft YaHei")):
                for edition in ("full", "brief"):
                    pre, content = ed.render(tex, edition + "-" + color).split(r"\begin{document}")
                    self.assertIn(r"\IfFontExistsTF{" + font + "}", pre)
                    self.assertIn(ed.FONT_TEX[color], pre)
                    self.assertIn(body, content)

    def test_marker_is_yellow_only(self):
        question = "如何判断多项式能否整除？"
        for color in ed.PALETTES:
            body = "这里是原始内容。"
            tex = "\\begin{document}\n" + body + "\n\\end{document}"
            with patch.object(ed, "_select_focus", return_value={body:question}):
                src = ed.render(tex, "full-"+color)
            self.assertEqual(r"\jxMarker{" + question in src, color == "yellow")
            self.assertEqual("pdf:content" in src, color == "yellow")
            self.assertIn(body, src)
            if color == "yellow":
                self.assertIn("006944", src)
                self.assertNotIn("895800", src)

    def test_marker_strokes_follow_ink_and_leave_timestamps_clear(self):
        import pymupdf
        with pymupdf.open() as doc:
            page = doc.new_page()
            ink = tuple(n/255 for n in bytes.fromhex(ed._FOCUS_COLORS["yellow"][0]))
            page.insert_text((40, 50), "Result", color=ink)
            page.insert_text((85, 50), "[03:20]")
            page.insert_text((130, 50), "continued", color=ink)
            page.insert_text((52, 75), "x = 1", color=ink)
            page.insert_text((40, 92), "Ordinary body")
            original = page.get_text()
            ed.marker_strokes(doc)
            self.assertEqual(original, page.get_text())
            drawing = page.get_drawings()[0]
            self.assertLess(drawing["rect"].y1, 80)
            self.assertFalse(any(a.x < 95 < b.x for _, a, b in drawing["items"]))
            self.assertGreater(drawing["rect"].x1, 150)
