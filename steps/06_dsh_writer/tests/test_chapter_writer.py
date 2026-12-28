"""分章拼稿、独立重试和双帧数值证据的离线回归。"""
import hashlib
import json
from pathlib import Path
import sys
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import chapter_writer as chapters
import numeric_evidence as evidence


class EvidenceTest(unittest.TestCase):
    def test_unmatchable_prefix_retains_visual_reference_without_api(self):
        doc = self.doc("三点一六，")
        hits = list(evidence.candidates(doc))
        self.assertTrue(hits)
        self.assertEqual(evidence.verify(doc, lambda _: self.fail("unmatchable")),
                         dict(verified=[], pending=hits))
        for flag in ("0", "1"):
            with tempfile.TemporaryDirectory() as temp, patch.dict("os.environ",L2T_GPU_ECONOMY=flag), patch("cv2.VideoCapture") as cap:
                work = Path(temp)
                (work/"fuse.json").write_text(json.dumps(doc),"utf8")
                (work/"sample.mp4").touch()
                evidence.generate(work,work/"sample.mp4")
                cap.assert_not_called()
                report=json.loads((work/evidence.NAME).read_bytes())
                self.assertEqual(report["pending"],hits)
                self.assertEqual(report["frames"],0)
        self.assertTrue(evidence._can_match({"prefix":"气体，"}))
        self.assertTrue(evidence._can_match({"prefix":"H₂"}))
        self.assertFalse(evidence._can_match({"prefix":"。 甲、"}))

    def test_parallel_vision_rechecks_derived_references_with_shared_limit(self):
        from threading import Event
        started, done = Event(), Event()
        gates = []
        def visual(work, refs, *, gate=None):
            if gate is not None:
                gates.append(gate)
                started.set()
                self.assertTrue(done.wait(3))
                return {"picture": "first"}
            self.assertEqual(refs, [{"path":"frame"}])
            return {"picture": "verified", "frame":"full"}
        def numbers(work, media, *, gate=None):
            self.assertTrue(started.wait(3))
            gates.append(gate)
            done.set()
            key = [1, hashlib.sha256(b"{}").hexdigest()]
            (work/evidence.NAME).write_text(json.dumps(dict(key=key,verified=[],pending=[])), "utf8")

        with tempfile.TemporaryDirectory() as tmp, patch.object(evidence, "_vision_workers", return_value=5), \
                patch.object(evidence, "describe", side_effect=visual), patch.object(evidence, "generate", side_effect=numbers), \
                patch.object(evidence, "references", return_value=[{"path":"frame"}]), \
                patch.object(evidence, "overlay", return_value={}), patch.dict("os.environ", L2T_OVERLAP_VISION="1"):
            root = Path(tmp)
            for name in ("fuse.json","pictures.json"):
                (root/name).write_bytes(b"{}")
            evidence.prepare(root,root/"video.mp4")
            self.assertIs(gates[0], gates[1])
            req = json.loads((root/"chapter_request.json").read_text("utf8"))
            self.assertEqual(req["visuals"], {"picture":"verified","frame":"full"})

    def test_vision_workers_follow_bounded_local_chapter_pool(self):
        with patch.dict("os.environ", L2T_GPU_ECONOMY="1", ASR_BACKEND="local", CHAPTER_WRITER_WORKERS="8"):
            self.assertEqual(evidence._vision_workers(), 8)
            with patch.dict("os.environ", ASR_BACKEND="filetrans"):
                self.assertEqual(evidence._vision_workers(), 3)
            with patch.dict("os.environ", CHAPTER_WRITER_WORKERS="80"):
                self.assertEqual(evidence._vision_workers(), 3)

    def test_sequence_witnesses(self):
        def scan(a,b):
            return evidence.sequence_witnesses(f"0 formula ocr:B01L01 ${a}$\n1 text ocr:B02L01 ${b}$")
        self.assertFalse(scan("b_n=2^n",r"b_{n+1}=2\cdot b_n"))
        self.assertIn("左侧=8、右侧=12",scan("b_n=2^n","b_{n+1}=3b_n"))
        self.assertIn("左侧=9/4、右侧=3/2",scan(r"a_n=(1+\frac{1}{n})^n",r"a_n<1+\sum_{k=2}^n\frac{1}{k!}"))
        for bad in (r"\input{n}", "n^99999", "n/0", "n^", "n.2", "n^{n^9}"):
            self.assertFalse(scan("b_n="+bad,"b_{n+1}=3b_n"))
        self.assertFalse(evidence.sequence_witnesses("0 text ocr:B1L1 $a_n=n$\n本章完整证据\n1 text ocr:B2L1 $a_{n+1}=3a_n$"))

    row = dict(name="甲烷", symbol="CH₄", field="热容比", unit="1", value="3.16")

    def doc(self, text="那么甲烷是三点六"):
        return {"sections": [{"blocks": [dict(kind="speech", t=5, text=text)]}]}

    def test_double_read_and_exact_offsets(self):
        doc = self.doc("甲烷是三点六，甲烷3.6")
        report = evidence.verify(doc, lambda t: [self.row])
        self.assertEqual(len(report["verified"]), 2)
        out = evidence.overlay(doc, report)
        self.assertEqual(out["sections"][0]["blocks"][0]["text"], "甲烷是3.16，甲烷3.16")
        with self.assertRaises(ValueError):
            evidence.overlay(out, report)

    def test_unconfirmed(self):
        for rows in [[], [dict(self.row, value="3.6")], [dict(self.row, unit="J")],
                     [dict(self.row, field="温度")], [self.row, dict(self.row, value="3.61")]]:
            out = evidence.verify(self.doc(), lambda t: [self.row] if t == 5 else rows)
            self.assertFalse(out["verified"])
            self.assertEqual(len(out["pending"]), 1)
        for text in ["乙烷是3.6", "这里有3.6", "甲烷的温度为3.6", "甲烷是-3.6"]:
            self.assertFalse(evidence.verify(self.doc(text), lambda t: [self.row])["verified"])

    def test_correct_name_and_number(self):
        hits = evidence.verify(self.doc(), lambda t: [self.row])["verified"]
        for bad in ["乙烷 3.16", "甲烷 3.6\n乙烷 3.16", "甲烷 3.1609", "甲烷 3.6，乙烷 3.16"]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                evidence.check_anchors(bad, hits)
        evidence.check_anchors(r"CH$_4$ & 3.160", hits)
        evidence.check_anchors("甲烷 3.16，乙烷 3.6", hits)


    def test_cut_legend_recovery(self):
        import numpy as np
        from slide_context import _legend_margin
        a = np.full((600,800,3),240,dtype=np.uint8)
        rect = (70,50,605,400)
        a[160:200,562:680] = [0,175,235]
        self.assertIsNone(_legend_margin(a,rect,"分布图"))
        a[260:300,562:712] = [255,140,0]
        a[443:458,235:410] = 15
        self.assertIsNone(_legend_margin(a,rect,"流程图"))
        fixed = _legend_margin(a,rect,"概率分布图")
        self.assertTrue(np.array_equal(fixed,a[42:468,62:724]))

    def test_confirmed_power_shift(self):
        source = r"""解：
\[
V=\frac{mRT}{Mp}
=\frac{0.20\times8\times(270+30)}{0.04\times10^{6}}
\approx 1.2\times10^{-1}\,\mathrm{m^{3}}.
\]
后续计算
\[
m'=\frac{Mp'V}{RT'}
=\frac{0.04\times1.2\times10^{-2}}{8}
\]"""
        fix = evidence.repair_scientific_chains
        expected = source.replace("10^{-1}", "10^{-2}")
        self.assertEqual(fix(source)[0], expected)
        for case in [expected, source.replace("解：", "错误解："),
                     source.replace("10^{-2}", "10^{-3}"), source.replace("0.20", "0.25"),
                     source.replace("Mp'V", "Mp'U")]:
            self.assertEqual(fix(case)[0], case)

    def test_numeric_table_column_binding(self):
        hits = evidence.verify(self.doc(), lambda t: [self.row])["verified"]
        table = (r"\begin{tabular}{lll}\toprule 气体 & \(\mathrm{CH_4}\) & CO_2\\"
                 "\n" r"\midrule & 3.16 & 3.24\\ \bottomrule\end{tabular}")
        evidence.check_anchors(table, hits)
        evidence.check_anchors(r"\(\mathrm{CH_4}\) 3.16", hits)
        for wrong in [table.replace("3.16 & 3.24", "3.24 & 3.16"),
                      table.replace("& 3.16", "3.16"),
                      table.replace("3.16 & 3.24", "3.6 & 3.16") + "\n甲烷 3.16",
                      table.replace("midrule", "midrule 其他 &")]:
            with self.subTest(wrong=wrong), self.assertRaises(ValueError):
                evidence.check_anchors(wrong, hits)
        with self.assertRaises(ValueError):
            evidence.check_anchors("CO_2 & 3.16", [dict(hits[0], name="一氧化碳", symbol="CO")])

    def test_stale_or_changed_evidence_is_not_accepted(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            src = root/"fuse.json"
            src.write_text(json.dumps(self.doc()))
            req = evidence.verify(self.doc(), lambda t: [self.row])
            req["fuse_sha"] = hashlib.sha256(src.read_bytes()).hexdigest()
            (root/"chapter_request.json").write_text(json.dumps(req))
            with self.assertRaises(ValueError):
                evidence.bound_request(root)
            copy = root/"fuse.verified.json"
            copy.write_text(json.dumps(evidence.overlay(self.doc(), req)))
            self.assertEqual(evidence.bound_request(root)["verified"], req["verified"])
            copy.write_text(src.read_text())
            with self.assertRaises(ValueError):
                evidence.bound_request(root)
            src.write_text(json.dumps(self.doc("不同内容")))
            self.assertIsNone(evidence.bound_request(root))

    def test_duplicate_image_and_rendered_context_share_visual_read(self):
        from unittest.mock import Mock
        client = Mock()
        client.chat_image.return_value = ("完整坐标轴", {})
        figs = [{"image": "a.png", "image_clean": "a_context.png"}, {"image": "b.png"}]
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {
                "api_base": SimpleNamespace(APIClient=lambda: client),
                "figure_selection": SimpleNamespace(collect_candidate_figures=lambda _: (figs, []))}):
            root = Path(tmp).resolve()
            (root/"a.png").write_bytes(b"partial")
            for name in ["a_context.png", "b.png"]:
                (root/name).write_bytes(b"full")
            self.assertEqual(evidence.describe(root, []), {"a.png":"完整坐标轴", "b.png":"完整坐标轴"})
            client.chat_image.assert_called_once_with(evidence.VISION_PROMPT, root/"a_context.png", max_tokens=2200)
            (root/"a_context.png").unlink()
            evidence.describe(root, [])
            self.assertEqual(client.chat_image.call_count, 2)
            self.assertEqual(client.chat_image.call_args.args[1], root/"a.png")

    def test_visual_cache_keyed_by_image_not_file_name(self):
        from unittest.mock import Mock
        client = Mock()
        client.chat_image.return_value = ("识别内容", {})
        with tempfile.TemporaryDirectory() as tmp, patch.dict(sys.modules, {
                "api_base": SimpleNamespace(APIClient=lambda: client),
                "figure_selection": SimpleNamespace(collect_candidate_figures=lambda _: ([], []))}):
            root = Path(tmp)
            frame = root/"frame.jpg"
            refs = [{"path":frame.name}]
            frame.write_bytes(b"one")
            self.assertEqual(evidence.describe(root,refs), {frame.name:"识别内容"})
            evidence.describe(root,refs)
            self.assertEqual(client.chat_image.call_count, 1)
            frame.write_bytes(b"other")
            client.chat_image.return_value = ("", {})
            with self.assertRaises(ValueError):
                evidence.describe(root,refs)
            self.assertEqual(client.chat_image.call_count, 2)


class OralBalanceTest(unittest.TestCase):
    material = """10 speech asr:u0013 微滴数按质量的分布。
13 speech asr:u0014 每一组对应的微滴数是 n_i，单个质量 m_i。
20 speech asr:u0015 n1 乘 m1 加 n2 乘 m2，依次相加。
22 speech asr:u0016 总质量守恒。
26 speech asr:u0017 n1 加 n2 再加其余各项，总微滴数是守恒的。
30 speech asr:u0018 再看微滴数按直径的分布。
31 text ocr:B051L001 例：微滴数按直径的分布"""
    body = "\\section{雾滴统计}\n\n已有内容。\n\n\\subsection{微滴数按直径的分布}\n\n试验记录。"

    def restore(self, material, body):
        return chapters.recover_spoken_balance(body, list(chapters.spoken_balances(material)))

    def test_missing_pair_is_restored_once_before_related_example(self):
        result = self.restore(self.material, self.body)
        self.assertIn(r"\sum_i n_i=N,\qquad \sum_i n_i m_i=M", result)
        self.assertLess(result.index("微滴数按质量"), result.index("微滴数按直径"))
        self.assertEqual(self.restore(self.material, result), result)
        self.assertEqual(result[:result.index(r"\subsection{微滴数按质量")]
                         + result[result.index(r"\subsection{微滴数按直径"):], self.body)

    def test_never_fill_from_unconfirmed_operations_or_foreign_evidence(self):
        for original, altered in (
                ("质量守恒", "质量不守恒"), ("质量守恒", "质量未定"), ("n2 乘 m2", "n2 乘 m1"),
                ("n1 加 n2", "n1 减 n2"), ("n_i", "p_i"), ("u0016", "u0015"),
                ("31 text", "130 text"), ("26 speech", "15 text ocr:B01L07 另一个定义\n26 speech"),
                ("微滴数是守恒", "微滴数不是守恒"), ("总质量", "假设不成立，总质量")):
            with self.subTest(altered):
                self.assertEqual(self.restore(self.material.replace(original, altered), self.body), self.body)

    def test_no_second_version_of_existing_balance_or_unsafe_insertion(self):
        for body in (self.body+self.body, self.body.replace("已有内容", "各组质量不同"),
                     self.body.replace("已有内容", r"根据 \(\sum_i n_i m_i = M\)"),
                     self.body.replace("已有内容", r"\begin{example}"), self.body.replace("直径", "数量")):
            with self.subTest(body):
                self.assertEqual(self.restore(self.material, body), body)


class ChaptersTest(unittest.TestCase):
    def test_vector_inference_removed_only_for_unlabeled_single_crop(self):
        original = "PPT：局部电场矢量图，箭头长度不同说明场强增大。"
        short = "PPT：局部电场矢量图。"
        crop = "箭头方向各异，无坐标轴、无文字标签。"
        self.assertEqual(chapters.grounded_caption(original, crop), short)
        for detail in ("左图和右图比较。", "两组箭头。", "箭头变长。"):
            self.assertEqual(chapters.grounded_caption(original, crop+detail), original)
        for text in ("板书：局部电场矢量图，箭头长度不同说明场强增大。",
                     "PPT：速度矢量图，箭头表示方向。", "PPT：矢量图，箭头长短不同表示大小不同。"):
            self.assertEqual(chapters.grounded_caption(text, crop), text)
        data = [dict(blocks=[dict(kind="figure", image=r"pictures\a.png", text=original),
                             dict(kind="speech", text="提高电压时场强增大。"),
                             dict(kind="figure", image="pictures/b.png", text=original)])]
        out = chapters.packet(data, 0, 1, {("pictures/a.png",original):short})
        self.assertEqual(out.count(short), 1)
        self.assertEqual(out.count(original), 1)
        self.assertIn("提高电压时场强增大。", out)
        self.assertEqual(data[0]["blocks"][0]["text"], original)

    def test_zoom_views_keep_labels_and_teaching_explanation(self):
        fig = dict(id="FIG013", placeholder="%%FIG13%%", image="a.png",
                   caption="PPT：转运示意图，图标带有 $A$ 和 $B$，右侧标签表示完成转运。")
        reading = ("左侧放大图：\n左室的图标标有“A”和“B”，右室为空。\n"
                   "右侧放大图：\n左室、右室的图标均标有“A”和“B”。\n两图用虚线相连。")
        intro = "%%FIG13%%\n\n图中用图标说明转运："
        extra = "左图的图标均位于左室，右图的图标分布于左右两室，"
        tail = "右侧标签表示完成转运。\n完整结论。"
        body = intro + extra + tail
        rows = chapters.visual_rows([fig], {"a.png":reading}, "图示转运", {})
        self.assertIn("A、B", rows[0]["evidence"])
        self.assertIn("两图用虚线相连", rows[0]["evidence"])
        self.assertNotIn("左室", rows[0]["evidence"])
        self.assertEqual(chapters.ground_figure_prose(body, rows), intro+tail)
        for text in (body.replace("右侧标签", "左侧标签"), body.replace("左图", r"左图\(V\)"),
                     body.replace("\n\n", "\n别的主题。\n")):
            self.assertEqual(chapters.ground_figure_prose(text, rows), text)
        for material, detail in (("移去隔板",reading), ("双腔装置",reading),
                                 ("",reading.replace("“A”","“C”",1)), ("",reading.replace("放大图","照片"))):
            keep = chapters.visual_rows([fig], {"a.png":detail}, material, {})
            self.assertEqual(keep[0]["evidence"], detail)
            self.assertEqual(chapters.ground_figure_prose(body, keep), body)

    def test_partial_chart_requires_corresponding_last_panel_and_same_axes(self):
        first = dict(id="FIG009", placeholder="%%FIG9%%", image="a", caption="PPT：三个 $v-t$ 曲线图。")
        last = dict(id="FIG011", placeholder="%%FIG11%%", image="b", caption="PPT：末态 $v$ 随 $t$ 保持恒定。")
        raw = ("%%FIG9%%\n\n%%FIG11%%\n图9 展示三种速度变化。第一种上升；第二种下降；"
               r"第三种在某一区间内取常数。末态 \(v\) 不随 \(t\) 变化。")
        details = {"a":"最右子图部分可见，曲线仅见一小段水平线。", "b":"末段为水平直线。"}
        def fix(text, cap=last["caption"], pairs=None):
            rows = chapters.visual_rows([first,dict(last,caption=cap)], details, "",
                                        {"a":"b"} if pairs is None else pairs)
            return chapters.ground_figure_prose(text, rows)
        changed = fix(raw)
        self.assertIn("这组曲线图展示三种", changed)
        self.assertIn("第三种保持恒定。", changed)
        self.assertEqual(fix(changed), changed)
        for cap in ("$v$ 随 $t$ 不均匀分布", "$w$ 随 $t$ 保持恒定"):
            self.assertIn("区间内取常数", fix(raw, cap))
        self.assertIn("区间内取常数", fix(raw, pairs={}))
        self.assertIn("区间内取常数", fix(raw.replace("不随", "随")))
        for text in (raw.replace("图9", "图11"), raw.replace("三种速度","四种速度"), raw+"另见图5。"):
            self.assertEqual(fix(text), text)

    def test_caption_requires_corresponding_crop(self):
        fix = chapters.grounded_caption
        a = "PPT：碰撞示意图，标注半径及截面公式。"
        self.assertEqual(fix(a, "有半径标记，无公式、无坐标轴。"), "PPT：碰撞示意图，标注半径。")
        self.assertEqual(fix(a, "有公式：A=πr²，无公式推导。"), a)
        b = "PPT：分子间作用力与势能随原子间距变化的曲线图。"
        detail = "纵轴（Y轴）：Force。图例为吸引力、斥力和合力。"
        self.assertEqual(fix(b, detail), b.replace("与势能", ""))
        self.assertEqual(fix(b, detail+"另一子图为Energy。"), b)
        self.assertEqual(fix(b, ""), b)

    def test_coverage(self):
        for n in (1, 5, 71, 500):
            sections = [{"blocks":[{"text":"段"*470}]}]*n
            plan = chapters.plan(sections)
            self.assertEqual([i for a,b in plan for i in range(a,b)], list(range(n)))
            self.assertLessEqual(len(plan), 12)
        with self.assertRaises(ValueError):
            chapters.plan([])

    def test_cross_chapter_indexed_definitions(self):
        prev = (r"91 text ocr:B020L001 定义 $u_n=(1+\frac1n)^n$" "\n"
                r"92 text ocr:B020L002 引入 $v_{n}=(1+\frac1n)^{n+1}$")
        expr = r"95 formula ocr:B021L001 $v_n=\frac{u_n}{(1-\frac1n)^n}\to e$"
        hint = evidence.cross_chapter_conflicts(prev, expr)
        self.assertIn("27/8 和 9", hint)
        self.assertIn("B020L002", hint)
        self.assertIn("B021L001", hint)
        for line in (expr.replace("formula ocr:", "speech asr:"),
                     r"99 formula ocr:B021L001 $v_n=u_n(1+\frac1n)$",
                     r"99 formula ocr:B021L001 $v_n=w_n(1+\frac1n)$",
                     r"99 formula ocr:B021L001 $v_n=\sin(n)$",
                     r"93 text ocr:B021L002 另设 $u_n=n$" + "\n" + expr):
            self.assertEqual(evidence.cross_chapter_conflicts(prev, line), "")

    def test_display_with_text_mode_tag(self):
        body = r"\section{标题}" + "正文"*60
        for label in (r"\tag{\(*\)}", r"\tag* { \(\dagger\) }"):
            result, _ = chapters.validate(body + r"\[x" + label + r"\]", [], [], "01", [])
            self.assertIn(label, result)
        for bad in (r"\[x\(*\)\]", r"\[x\tag{\(*}\]", r"\[x\tag{\(*\)}",
                    r"\[x\tag{\[1\]}\]", r"\[x\tag{\(*\)}%\]"):
            with self.assertRaisesRegex(ValueError, "数学分隔符"):
                chapters.validate(body + bad, [], [], "01", [])

    def test_figure_and_labels(self):
        body = r"\section{标题}\label{x}\eqref{x}"+"正文"*60
        chapters.validate(body+r"\\[2pt] \[x\] % \(", [], [], "01", [])
        figures = [{"placeholder":"%%FIG1%%","id":"FIG001"}]
        selected = [dict(id="FIG001",selected=True)]
        for s, decisions in [(body, selected), (body, []), (body+r"\(", [])]:
            with self.assertRaises(ValueError):
                chapters.validate(s, decisions, figures, "01", [])
        out, _ = chapters.validate(body+"\n%%FIG001%%", selected, figures, "01", [])
        self.assertIn("%%FIG1%%", out)
        self.assertIn(r"\label{01:x}\eqref{01:x}", out)

    def test_only_failed_chapter_retried(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            work = root/"dsh_work"
            for name in ["workspace/evidence", "workspace/sections", "template", "output"]:
                (work/name).mkdir(parents=True)
            (work/"workspace/candidate_figures.json").write_text('{"figures":[]}')
            (work/"workspace/evidence/index.txt").write_text("header\n1\n2\n")
            (work/"template/preamble.tex").write_text(r"\begin{document}")
            src = root/"fuse.json"
            src.write_text(json.dumps(dict(sections=[dict(blocks=[dict(text="a"*8000)])]*2)))
            (root/"chapter_request.json").write_text(json.dumps(dict(
                fuse_sha=hashlib.sha256(src.read_bytes()).hexdigest())))
            def fake(cmd, cwd, **opts):
                if cwd.name != "02-1":
                    (cwd/"chapter.tex").write_text(r"\section{"+cwd.name+"}"+"x"*100)
                return SimpleNamespace(returncode=0)
            def stats(home):
                return dict(llm_calls=1, tool_calls=1, tool_by_name={"write":1}, compaction_count=0,
                            input_uncached_tokens=100, cache_read_tokens=0, output_tokens=20,
                            estimated_cost_cny=0.1, max_context_tokens=120)
            dw = SimpleNamespace(_subproc_kwargs=dict, parse_zstd_telemetry=stats)
            with patch.object(chapters.subprocess,"run",fake):
                out = chapters.schedule(dw, root, work, str, {}, 300, 1)
            self.assertEqual(out["attempts"],3)
            self.assertEqual([len(c["attempts"]) for c in out["chapters"]],[1,2])
            self.assertAlmostEqual(out["estimated_cost_cny"],0.3)
            tex = (work/"output/notes.tex").read_text()
            self.assertLess(tex.index("01-1"), tex.index("02-2"))
