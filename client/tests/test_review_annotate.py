# -*- coding: utf-8 -*-
"""客户端内容校验标红疑点查询、卡片角标计数与一键消除红标重编干净版 PDF 单元测试。"""
from __future__ import annotations

import hashlib
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

CLIENT_DIR = Path(__file__).resolve().parents[1]
if str(CLIENT_DIR) not in sys.path:
    sys.path.insert(0, str(CLIENT_DIR))

from app import pdf_tools, pipeline, vault  # noqa: E402


SAMPLE_NOTES = (
    "\\documentclass[11pt]{ctexart}\n"
    "\\begin{document}\n"
    "\\section{测试}\n"
    "这里有一句可疑结论。\n"
    "\\end{document}\n"
)


class ReviewAnnotateClientTest(unittest.TestCase):
    def setUp(self):
        self.td = tempfile.TemporaryDirectory()
        self.vault_root = Path(self.td.name) / "data"
        self.lec_dir = self.vault_root / "信物" / "2026-12-10"
        (self.lec_dir / "build").mkdir(parents=True)
        (self.lec_dir / "notes.tex").write_text(SAMPLE_NOTES, encoding="utf-8")
        (self.lec_dir / "notes.annotated.tex").write_text(SAMPLE_NOTES, encoding="utf-8")
        (self.lec_dir / "build" / "2026-12-10.pdf").write_bytes(b"%PDF-1.5 fake\n")
        notes_sha = hashlib.sha256((self.lec_dir / "notes.tex").read_bytes()).hexdigest()
        (self.lec_dir / "content_review.json").write_text(
            json.dumps({
                "status": "errors",
                "notes": {"sha256": notes_sha},
                "confirmed_errors": [{
                    "tex_line": 4, "section": "测试",
                    "category": "concept_error", "category_label": "概念错误",
                    "quote": "这里有一句可疑结论。", "reason": "需核对",
                }],
                "pending": [],
            }, ensure_ascii=False),
            encoding="utf-8",
        )
        (self.lec_dir / ".review_annotated.json").write_text(
            json.dumps({
                "schema_version": 1,
                "notes_sha256": notes_sha,
                "state": "patch_refused",
                "count": 1,
                "annotated_at": "2026-12-10T21:50:00",
                "items": [{
                    "index": 1, "tex_line": 4, "anchor_line": 4, "mode": "inline",
                    "section": "测试", "category": "concept_error",
                    "category_label": "概念错误", "quote": "这里有一句可疑结论。",
                    "reason": "需核对", "check": "核对原板书",
                }],
            }, ensure_ascii=False),
            encoding="utf-8",
        )
        self._old_env = os.environ.get("LECTURE_VAULT_DIR")
        os.environ["LECTURE_VAULT_DIR"] = str(self.vault_root)
        vault._JSON_META_CACHE.clear()

    def tearDown(self):
        if self._old_env is None:
            os.environ.pop("LECTURE_VAULT_DIR", None)
        else:
            os.environ["LECTURE_VAULT_DIR"] = self._old_env
        vault._JSON_META_CACHE.clear()
        self.td.cleanup()

    def test_vault_and_pipeline_report_annotated_warnings(self):
        lecs = vault.list_lectures(self.vault_root)
        self.assertEqual(len(lecs), 1)
        self.assertEqual(lecs[0]["review_warnings"], 1)

        rev = pipeline.read_review(self.lec_dir)
        self.assertEqual(rev["state"], "annotated")
        self.assertFalse(rev["blocking"])
        self.assertTrue(rev["annotated"])
        self.assertEqual(rev["annotated_count"], 1)

    def test_get_review_items_and_recompile_clean_with_edit(self):
        lid = "信物__2026-12-10"
        info = pdf_tools.get_review_annotations(lid)
        self.assertTrue(info["annotated"])
        self.assertEqual(info["count"], 1)
        item = info["items"][0]
        self.assertEqual(item["source_line"], "这里有一句可疑结论。")
        self.assertEqual(item["context_before"], "\\section{测试}")
        self.assertTrue(item["editable"])

        with mock.patch.object(pdf_tools, "_compile_notes_clean", return_value=(True, "")) as m_comp:
            res = pdf_tools.recompile_clean_pdf(
                lid, edits=[{"line": 4, "text": "这里已修订为正确结论。"}]
            )
        m_comp.assert_called_once()
        self.assertTrue(res["ok"])
        self.assertEqual(res["edited_lines"], 1)
        self.assertEqual(res["review_warnings"], 0)
        self.assertIn("这里已修订为正确结论。", (self.lec_dir / "notes.tex").read_text(encoding="utf-8"))
        self.assertFalse((self.lec_dir / "notes.annotated.tex").exists())
        self.assertFalse((self.lec_dir / ".review_annotated.json").exists())

        vault._JSON_META_CACHE.clear()
        lecs_after = vault.list_lectures(self.vault_root)
        self.assertEqual(lecs_after[0]["review_warnings"], 0)


if __name__ == "__main__":
    unittest.main()
