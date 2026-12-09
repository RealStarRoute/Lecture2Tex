# -*- coding: utf-8 -*-
"""三大核心后置工具单元测试：
1. 一页 A4 考前速查卡（cheatsheet.py）
2. Obsidian/Notion Markdown+图片 ZIP & Anki .apkg 导出（exporters.py）
3. 历年真题反查讲义 + 考点热力图（exam_mapper.py）
"""
from __future__ import annotations

import io
import json
import sqlite3
import sys
import tempfile
import unittest
import zipfile
from pathlib import Path
from unittest.mock import patch

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from app import cheatsheet, exam_mapper, exporters, vault  # noqa: E402


SAMPLE_TEX_L1 = r"""\documentclass{article}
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
\begin{figure}[htbp]
\centering
\includegraphics[width=0.5\textwidth]{pictures/fig_01.png}
\caption{正定二次型等高线}
\end{figure}
\end{document}
"""

SAMPLE_TEX_L2 = r"""\documentclass{article}
\begin{document}
\section{不可约多项式与唯一分解}
\begin{theorem}[不可约多项式幂的刻画]
设 $f(x) \in F[x]$ 为非常数多项式，则 $f$ 是不可约多项式的幂当且仅当对任意 $g, h \in F[x]$，若 $f \mid gh$ 且 $f \nmid g$，则存在正整数 $m$ 使得 $f \mid h^m$。
\end{theorem}
\begin{proof}
反证法：若 $f$ 不是不可约多项式的幂，则存在互素非常数多项式 $p, q$ 使得 $f = pq$ 且 $(p,q)=1$。
\end{proof}
\end{document}
"""


class StudyToolsTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.root = Path(self.tmp.name)
        self.course_dir = self.root / "高等代数"
        self.l1 = self.course_dir / "1"
        self.l2 = self.course_dir / "2"
        (self.l1 / "pictures").mkdir(parents=True)
        (self.l1 / "build").mkdir(parents=True)
        (self.l2 / "build").mkdir(parents=True)

        (self.l1 / "notes.tex").write_text(SAMPLE_TEX_L1, encoding="utf-8")
        (self.l1 / "pictures" / "fig_01.png").write_bytes(b"\x89PNG\r\n\x1a\nFAKEPNG")
        (self.l1 / "build" / "notes.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")

        (self.l2 / "notes.tex").write_text(SAMPLE_TEX_L2, encoding="utf-8")
        (self.l2 / "build" / "notes.pdf").write_bytes(b"%PDF-1.4\n%%EOF\n")
        (self.l2 / "content_review.json").write_text(json.dumps({
            "issues": [{
                "section": "不可约刻画证明",
                "category": "missing_condition",
                "description": "反证法拆分 f=pq 时必须要求 (p,q)=1，否则无法导出矛盾。",
                "counterexample": "取 f=x^2, p=x, q=x，则 f|pq 但 f|q^2 成立。",
            }]
        }, ensure_ascii=False), encoding="utf-8")

        self._orig_cs_dir = cheatsheet.CHEATSHEET_DIR
        cheatsheet.CHEATSHEET_DIR = self.root / "out_cs"
        self._p_root = patch.object(vault, "vault_root", return_value=self.root)
        self._p_root.start()

    def tearDown(self):
        self._p_root.stop()
        cheatsheet.CHEATSHEET_DIR = self._orig_cs_dir
        self.tmp.cleanup()

    def test_cheatsheet_generation_and_pitfalls(self):
        lecs = vault.list_lectures()
        self.assertEqual(len(lecs), 2)
        cid = lecs[0]["course_id"]
        res = cheatsheet.generate_cheatsheet(
            cid, columns=3, landscape=True, include_formulas=True, include_pitfalls=True, compile_pdf=False
        )
        self.assertEqual(res["lectures"], 2)
        self.assertGreaterEqual(res["items"], 3)
        self.assertEqual(res["pitfalls"], 1)
        self.assertIn(r"\begin{multicols*}{3}", res["tex_preview"])
        self.assertIn("Hadamard", res["tex_preview"])
        self.assertIn("反例", res["tex_preview"])
        # 路径解析安全校验
        self.assertIsNotNone(cheatsheet.resolve_cheatsheet_file(res["id"], "cheatsheet.tex"))
        self.assertIsNone(cheatsheet.resolve_cheatsheet_file("../evil", "cheatsheet.tex"))

    def test_export_obsidian_markdown_zip(self):
        lecs = vault.list_lectures()
        cid = lecs[0]["course_id"]
        fname, data = exporters.export_markdown_zip(course_id=cid)
        self.assertTrue(fname.endswith(".zip"))
        with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
            names = zf.namelist()
            self.assertIn("README.md", names)
            self.assertTrue(any(n.startswith("assets/") and n.endswith("fig_01.png") for n in names))
            md_names = [n for n in names if n.endswith(".md") and n != "README.md"]
            self.assertEqual(len(md_names), 2)
            md1 = zf.read(md_names[0]).decode("utf-8")
            self.assertIn("> [!abstract] 定理", md1)
            self.assertIn("![正定二次型等高线](assets/", md1)

    def test_export_anki_apkg_valid_sqlite(self):
        lecs = vault.list_lectures()
        cid = lecs[0]["course_id"]
        fname, data, count = exporters.export_anki_apkg(course_id=cid)
        self.assertTrue(fname.endswith(".apkg"))
        self.assertGreaterEqual(count, 4)  # 3 定理/定义 + 1 反例卡
        with zipfile.ZipFile(io.BytesIO(data), "r") as zf:
            self.assertIn("collection.anki2", zf.namelist())
            self.assertIn("media", zf.namelist())
            db_bytes = zf.read("collection.anki2")
            db_tmp = self.root / "check.anki2"
            db_tmp.write_bytes(db_bytes)
            con = sqlite3.connect(str(db_tmp))
            try:
                notes = con.execute("SELECT flds, tags FROM notes").fetchall()
                cards = con.execute("SELECT id FROM cards").fetchall()
            finally:
                con.close()
            self.assertEqual(len(notes), count)
            self.assertEqual(len(cards), count)
            # MathJax 格式转换生效
            joined = "\n".join(n[0] for n in notes)
            self.assertIn(r"\(", joined)
            self.assertTrue(any("pitfall" in n[1] for n in notes))

    def test_exam_mapper_and_heatmap(self):
        lecs = vault.list_lectures()
        cid = lecs[0]["course_id"]
        exam_text = (
            "1. 设 A 为 n 阶正定矩阵，试证明 Hadamard 不等式 det(A) <= a_11 ... a_nn。\n"
            "2. 设 f(x) 为非常数多项式，证明：f 为不可约多项式的幂当且仅当 f|gh 且 f 不整除 g 推出存在 m 使 f|h^m。\n"
            "3. 利用正定矩阵的定义判断给定二次型是否正定。\n"
        )
        res = exam_mapper.map_exam_to_course(cid, exam_text)
        self.assertEqual(res["question_count"], 3)
        self.assertEqual(res["matched_question_count"], 3)
        # 第 1 题和第 3 题应命中第 1 讲（正定矩阵），第 2 题应命中第 2 讲（不可约多项式）
        q1_top = res["questions"][0]["matches"][0]
        q2_top = res["questions"][1]["matches"][0]
        self.assertIn("正定矩阵", q1_top["section_title"])
        self.assertIn("不可约多项式", q2_top["section_title"])
        # 热力图应包含两讲，且第 1 讲命中 2 题 > 第 2 讲命中 1 题
        heat_by_no = {h["lecture_no"]: h for h in res["heatmap_lectures"]}
        self.assertEqual(heat_by_no[1]["question_hits"], 2)
        self.assertEqual(heat_by_no[2]["question_hits"], 1)
        self.assertGreater(heat_by_no[1]["share_pct"], heat_by_no[2]["share_pct"])


if __name__ == "__main__":
    unittest.main()
