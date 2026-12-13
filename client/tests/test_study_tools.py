# -*- coding: utf-8 -*-
"""实用后置工具单元测试：
1. 整门课合订本 PDF（pdf_tools.build_course_booklet）
2. iPad 留白批注版 / 打印省纸紧凑版重排（pdf_tools.build_styled_pdf）
3. ASR 课堂作业/考试/事务提醒（lecture_alerts.extract_lecture_alerts）
4. 一页 A4 考前速查卡（cheatsheet.py）
5. 历年真题反查讲义 + 考点热力图（exam_mapper.py）
"""
from __future__ import annotations

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import cheatsheet, exam_mapper, lecture_alerts, pdf_tools, vault  # noqa: E402


SAMPLE_TEX_L1 = r"""\documentclass[11pt]{ctexart}
\usepackage{geometry}
\geometry{margin=2.5cm}
\begin{document}
\section{正定矩阵与行列式不等式}
\begin{definition}[正定矩阵]
设 $A$ 为 $n$ 阶实对称矩阵，若对任意非零向量 $x \in \mathbb{R}^n$ 均有 $x^T A x > 0$，则称 $A$ 为正定矩阵。
\end{definition}
\begin{theorem}[Hadamard 不等式]
若 $A = (a_{ij})$ 为正定矩阵，则
\[
\det(A) \le \prod_{i=1}^n a_{ii},
\]
等号成立当且仅当 $A$ 为对角矩阵。
\end{theorem}
\end{document}
"""

SAMPLE_TEX_L2 = r"""\documentclass[11pt]{ctexart}
\usepackage{geometry}
\geometry{margin=2.5cm}
\begin{document}
\section{不可约多项式与唯一分解}
\begin{theorem}[不可约多项式幂的刻画]
设 $f(x) \in F[x]$ 为非常数多项式，则 $f$ 是不可约多项式的幂当且仅当对任意 $g, h \in F[x]$，若 $f \mid gh$ 且 $f \nmid g$，则存在正整数 $m$ 使得 $f \mid h^m$。
\end{theorem}
\end{document}
"""


def _make_dummy_pdf(path: Path, text: str, pages: int = 2) -> None:
    fitz = pdf_tools._import_pymupdf()
    doc = fitz.open()
    for i in range(pages):
        p = doc.new_page(width=595, height=842)
        p.insert_text((72, 72), f"{text} - Page {i + 1}")
    doc.set_toc([[1, f"{text} Sec 1", 1]])
    doc.save(str(path))
    doc.close()


class StudyToolsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.course_dir = self.root / "高等代数"
        self.l1 = self.course_dir / "1"
        self.l2 = self.course_dir / "2"
        (self.l1 / "build").mkdir(parents=True)
        (self.l2 / "build").mkdir(parents=True)

        (self.l1 / "notes.tex").write_text(SAMPLE_TEX_L1, encoding="utf-8")
        _make_dummy_pdf(self.l1 / "build" / "notes.pdf", "Lecture 1", pages=2)
        (self.l1 / "asr.json").write_text(json.dumps({
            "segments": [
                {"start": 12.0, "text": "大家好，今天讲正定矩阵。"},
                {"start": 185.0, "text": "这个 Hadamard 不等式非常重要，期末考试经常会考。"},
                {"start": 3605.0, "text": "提醒一下大家，本周作业是课后习题 3.2 和 3.5，下周三前交。"},
                {"start": 3620.0, "text": "另外周五晚上有一次助教答疑时间。"},
            ]
        }, ensure_ascii=False), encoding="utf-8")

        (self.l2 / "notes.tex").write_text(SAMPLE_TEX_L2, encoding="utf-8")
        _make_dummy_pdf(self.l2 / "build" / "notes.pdf", "Lecture 2", pages=3)
        (self.l2 / "content_review.json").write_text(json.dumps({
            "issues": [{
                "section": "不可约刻画证明",
                "category": "missing_condition",
                "description": "反证法拆分 f=pq 时必须要求 (p,q)=1，否则无法导出矛盾。",
                "counterexample": "取 f=x^2, p=x, q=x，则 f|pq 但 f|q^2 成立。",
            }]
        }, ensure_ascii=False), encoding="utf-8")

        self._orig_dirs = (cheatsheet.CHEATSHEET_DIR, pdf_tools.BOOKLET_DIR, pdf_tools.STYLED_DIR)
        cheatsheet.CHEATSHEET_DIR = self.root / "out_cs"
        pdf_tools.BOOKLET_DIR = self.root / "out_bk"
        pdf_tools.STYLED_DIR = self.root / "out_st"
        self._p_root = patch.object(vault, "vault_root", return_value=self.root)
        self._p_root.start()

    def tearDown(self):
        self._p_root.stop()
        cheatsheet.CHEATSHEET_DIR, pdf_tools.BOOKLET_DIR, pdf_tools.STYLED_DIR = self._orig_dirs
        self.tmp.cleanup()

    def test_cloud_export_without_video(self):
        from unittest.mock import Mock
        from app.routes import tools_routes as tools
        folder = self.course_dir / "2026-12-03"
        folder.mkdir()
        _make_dummy_pdf(folder / "cloud.pdf", "Cloud", pages=3)
        (folder / "pku_meta.json").write_text('{"video_id":"v1"}')
        lid = vault._encode_id(folder.relative_to(self.root).as_posix())
        downloads = self.root / "下载 目录"
        with patch.object(tools, "_downloads_dir", return_value=downloads), patch.object(tools.subprocess, "Popen"):
            for style, count in (("standard", 3), ("ipad", 3), ("print", 2), ("standard", 3)):
                handler = Mock()
                handler._body.return_value = dict(lecture_id=lid, style=style, save=True)
                tools.dispatch(None, handler, "POST", "/api/tools/styled-pdf", {}, {}, "local", True)
                resp = handler._json.call_args.args[0]
                self.assertTrue(resp.get("ok"), resp)
                saved = downloads / resp["filename"]
                self.assertEqual(saved, Path(resp["saved_path"]))
                with pdf_tools._import_pymupdf().open(saved) as pdf:
                    self.assertEqual(len(pdf), count)
            self.assertEqual(len(list(downloads.glob("*.pdf"))), 4)
            tools.dispatch(None, handler, "POST", "/api/tools/styled-pdf", {}, {}, "local", False)
            self.assertIn("error", handler._json.call_args.args[0])

    def test_course_booklet_pdf_with_cover_toc_and_bookmarks(self):
        lecs = vault.list_lectures()
        cid = lecs[0]["course_id"]
        res = pdf_tools.build_course_booklet(cid, use_tex_front=False)
        self.assertTrue(res["ok"])
        self.assertEqual(res["lectures"], 2)
        self.assertEqual(res["content_pages"], 5)
        self.assertEqual(res["total_pages"], 7)  # 1 封面 + 1 目录 + 5 正文
        pdf_path = Path(res["pdf_path"])
        self.assertTrue(pdf_path.is_file())
        fitz = pdf_tools._import_pymupdf()
        with fitz.open(str(pdf_path)) as doc:
            self.assertEqual(len(doc), 7)
            toc = doc.get_toc()
            # 含「目录」+ 2 讲一级书签 + 2 讲各自子书签
            self.assertGreaterEqual(len(toc), 5)
            # 目录页（第 2 页）含可点击跳转链接
            links = doc[1].get_links()
            self.assertEqual(len(links), 2)
            self.assertEqual(links[0]["page"], 2)  # 0-based 第 3 页 = 第 1 讲首页
            self.assertEqual(links[1]["page"], 4)  # 0-based 第 5 页 = 第 2 讲首页
        self.assertIsNotNone(pdf_tools.resolve_booklet_file(res["id"], res["filename"]))
        self.assertIsNone(pdf_tools.resolve_booklet_file("../bad", "a.pdf"))

    def test_styled_pdf_tex_injection_ipad_and_print(self):
        lecs = vault.list_lectures()
        lid = lecs[0]["id"]
        r_ipad = pdf_tools.build_styled_pdf(lid, "ipad", compile_pdf=False)
        tex_ipad = Path(r_ipad["tex_path"]).read_text(encoding="utf-8")
        self.assertIn("right=6.8cm", tex_ipad)
        self.assertIn(r"\graphicspath{{../}{./}}", tex_ipad)

        r_print = pdf_tools.build_styled_pdf(lid, "print", compile_pdf=False)
        tex_print = Path(r_print["tex_path"]).read_text(encoding="utf-8")
        self.assertIn("left=1.0cm,right=1.0cm", tex_print)
        self.assertIn(r"\linespread{0.93}", tex_print)

    def test_asr_classroom_alerts_distill_and_cache(self):
        cands = lecture_alerts.extract_candidate_snippets(self.l1)
        self.assertGreaterEqual(len(cands), 2)
        # 未精炼时不返回原始 ASR 噪音
        self.assertIsNone(lecture_alerts.get_cached_alerts(self.l1))

        fake_reply = json.dumps([
            {"kind": "homework", "time_sec": 3605.0, "text": "本周作业：习题 3.2、3.5，下周三前交"},
            {"kind": "exam", "time_sec": 185.0, "text": "期末重点：Hadamard 不等式证明"},
        ], ensure_ascii=False)
        with patch.object(lecture_alerts.summarize, "resolve_summary_llm", return_value={"model": "mock"}), \
             patch.object(lecture_alerts.summarize, "_chat", return_value=fake_reply) as mock_chat:
            alerts = lecture_alerts.distill_lecture_alerts(self.l1, lecture_title="第 1 讲")
            self.assertEqual(len(alerts), 2)
            self.assertEqual(alerts[0]["kind"], "homework")
            self.assertEqual(alerts[0]["time_str"], "1:00:05")
            # 二次读取命中磁盘缓存，不再调 LLM
            cached = lecture_alerts.distill_lecture_alerts(self.l1, lecture_title="第 1 讲")
            self.assertEqual(len(cached), 2)
            self.assertEqual(mock_chat.call_count, 1)

    def test_partial_sheet_retries_and_reuses_reviewed_cards(self):
        from app import card_extract
        cid = vault.list_lectures()[0]["course_id"]
        updates = []

        def extract(folder, *_):
            if folder == self.l1 and not recovered:
                raise ValueError("审校失败")
            return [dict(topic="代数", title="判据", body=folder.name, priority=4)]

        recovered = False
        with patch.object(card_extract, "extract", side_effect=extract):
            partial = cheatsheet.generate_cheatsheet(cid, compile_pdf=False, pages=2,
                                                      progress=lambda *x: updates.append(x))
            self.assertTrue(partial["failed"])
            self.assertIn(("提炼与审校", 2, 2), updates)
            recovered = True
            full = cheatsheet.generate_cheatsheet(cid, compile_pdf=False, pages=2)
            self.assertNotEqual(partial["id"], full["id"])
            self.assertEqual(full["failed"], [])
            self.assertEqual(full["lectures"], 2)
            self.assertTrue(cheatsheet.generate_cheatsheet(cid, compile_pdf=False, pages=2)["cached"])

    def test_sheet_page_count_and_final_cache(self):
        from app import card_extract
        cid = vault.list_lectures()[0]["course_id"]

        def extract(folder, *_):
            return [dict(topic="主题", title="判据", body=folder.name+" 条件与结论", priority=4)]

        def compile_page(path):
            _make_dummy_pdf(path.with_suffix(".pdf"), "ok", pages=1)
            return True, ""

        with patch.object(card_extract, "extract", side_effect=extract) as calls, \
                patch.object(cheatsheet, "_compile_tex_to_pdf", side_effect=compile_page) as compiler:
            with self.assertRaises(ValueError):
                cheatsheet.generate_cheatsheet(cid, pages=0)
            first = cheatsheet.generate_cheatsheet(cid, pages=2)
            self.assertFalse(first["cached"])
            self.assertEqual(first["pages"], 2)
            pdf = cheatsheet.CHEATSHEET_DIR / first["id"] / "cheatsheet.pdf"
            import pymupdf
            with pymupdf.open(pdf) as doc:
                self.assertEqual(len(doc), 2)
            before = calls.call_count, compiler.call_count
            second = cheatsheet.generate_cheatsheet(cid, pages=2)
            self.assertTrue(second["cached"])
            self.assertEqual(first["pdf_url"], second["pdf_url"])
            self.assertEqual(before, (calls.call_count, compiler.call_count))
            other = cheatsheet.generate_cheatsheet(cid, pages=1)
            self.assertNotEqual(first["id"], other["id"])
            pdf.write_bytes(b"broken")
            self.assertFalse(cheatsheet.generate_cheatsheet(cid, pages=2)["cached"])
            (self.l2 / "notes.tex").write_text("updated", encoding="utf8")
            self.assertNotEqual(first["id"], cheatsheet.generate_cheatsheet(cid, pages=2)["id"])

    def test_cheatsheet_generation_and_pitfalls(self):
        lecs = vault.list_lectures()
        cid = lecs[0]["course_id"]
        res = cheatsheet.generate_cheatsheet(
            cid, columns=3, landscape=True, include_formulas=True, include_pitfalls=True, compile_pdf=False
        )
        self.assertEqual(res["lectures"], 2)
        self.assertGreaterEqual(res["items"], 3)
        self.assertEqual(res["pitfalls"], 1)
        self.assertIn(r"\begin{multicols*}{3}", res["tex_preview"])
        self.assertIn("反例", res["tex_preview"])

    def test_clean_snippet_strips_dangling_begin_and_normalizes_roman(self):
        # 复现第 96 行 \begin{center 被截断成 \begin \ldots 触发 Missing \endcsname inserted
        raw = "设存在不可约多项式 " + "a" * 30 + "\n\\begin{center}\n$f(x)=0$\n\\end{center}"
        out = cheatsheet._clean_snippet(raw, max_chars=48)
        self.assertNotIn(r"\begin \ldots", out)
        self.assertFalse(out.rstrip().endswith(r"\begin"))
        self.assertEqual(cheatsheet._tex_escape_plain("高等代数 Ⅰ · 第 2 讲"), "高等代数 I · 第 2 讲")

    def test_markdown_exam_ignores_answers_and_keeps_subquestions(self):
        text = ("> 平均分 75\n# 填空题\n>角动量的量纲是？\n\n答案一\n"
                "> 气旋由什么产生？\n\n答案二\n# 计算题\n## T1\n"
                "> 双星运动。\n> （1）求距离\n> （2）求周期\n")
        self.assertEqual(exam_mapper.split_exam_questions(text),
                         ["角动量的量纲是？", "气旋由什么产生？", "双星运动。 （1）求距离 （2）求周期"])

    def test_points_are_independent_and_scan_all_lectures(self):
        from app import exam_points as ep
        calls = []
        points = {"points":[{"name":"守恒", "description":"条件", "questions":[1,2,2]},
                            {"name":"碰撞", "description":"弹性", "questions":[2]}]}
        sections = [dict(lecture_id=str(i),lecture_title=str(i),lecture_no=i,
                         section_title="章节",content="这段讲义说明守恒成立需要的条件",pdf_url="/pdf") for i in range(5)]
        def chat(cfg, messages):
            payload=json.loads(messages[1]["content"])
            calls.append(payload)
            if isinstance(payload,dict) and "sections" in payload:
                row=payload["sections"][0]
                return json.dumps({"matches":[{"point":0,"section":row["id"],
                    "reason":"教授守恒", "quote":row["text"]},
                    {"point":1,"section":row["id"],"reason":"伪证据", "quote":"模型编造的引文无依据"}]})
            return json.dumps(points)
        with patch.object(ep.config,"runtime_dir",return_value=self.root), patch.object(ep.summarize,"_chat",side_effect=chat):
            groups,cached=ep.extract(["第一题","第二题"])
            self.assertEqual(calls[0],{"1":"第一题","2":"第二题"})
            result=ep.map_points("course",["第一题","第二题"],groups,sections,cached)
            self.assertEqual(len(result["heatmap_points"][0]["lectures"]),5)
            self.assertEqual(result["heatmap_points"][0]["question_count"],2)
            self.assertEqual(result["heatmap_points"][1]["lectures"],[])
            self.assertIn("碰撞",result["questions"][1]["concept"])
            before=len(calls)
            g,c=ep.extract(["第一题","第二题"])
            self.assertTrue(ep.map_points("course",["第一题","第二题"],g,sections,c)["cached"])
            self.assertEqual(len(calls),before)

    def test_exam_mapper_and_heatmap(self):
        lecs = vault.list_lectures()
        cid = lecs[0]["course_id"]
        exam_text = (
            "1. 设 A 为 n 阶正定矩阵，试证明 Hadamard 不等式 det(A) <= a_11 ... a_nn。\n"
            "2. 设 f(x) 为非常数多项式，证明：f 为不可约多项式的幂当且仅当 f|gh 且 f 不整除 g 推出存在 m 使 f|h^m。\n"
            "3. 利用正定矩阵的定义判断给定二次型是否正定。\n"
        )
        res = exam_mapper.map_exam_to_course(cid, exam_text, semantic=False)
        self.assertEqual(res["question_count"], 3)
        self.assertEqual(res["matched_question_count"], 3)
        # 关键词模式没有模型考点：考点名取自最佳命中章节，同章节的题合并计数
        self.assertEqual(res["point_grouping"], "section")
        points = {p["name"]: p for p in res["heatmap_points"]}
        self.assertEqual(points["正定矩阵与行列式不等式"]["question_indexes"], [1, 3])
        self.assertEqual(points["正定矩阵与行列式不等式"]["lectures"][0]["lecture_no"], 1)
        self.assertEqual(points["不可约多项式与唯一分解"]["question_indexes"], [2])
        self.assertEqual(points["不可约多项式与唯一分解"]["lectures"][0]["lecture_no"], 2)


if __name__ == "__main__":
    unittest.main()
