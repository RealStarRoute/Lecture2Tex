# -*- coding: utf-8 -*-
"""验证重构后的知识中心、有问必答（RAG+离线降级）、Vault 考点提取与刷题联动闭环。"""
from __future__ import annotations

import json
import os
import tempfile
import threading
import unittest
import urllib.request
from pathlib import Path
from unittest.mock import patch

import server
from app import practice as practicemod
from app import qa as qamod
from app import readonly as readonlymod


class HubAndQaIntegrationTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.td = tempfile.TemporaryDirectory()
        cls.old_env = dict(os.environ)
        root = Path(cls.td.name)
        vault_dir = root / "vault"
        lec = vault_dir / "3" / "8"
        (lec / "build").mkdir(parents=True, exist_ok=True)
        (lec / "8.mp4").write_bytes(b"\x00\x00\x00\x18ftypmp42DEMO8VIDEO")
        (lec / "build" / "notes.pdf").write_bytes(b"%PDF-1.4 demo")
        (lec / "fuse.json").write_text(json.dumps({
            "sections": [
                {
                    "id": 1,
                    "title": "质心运动定理",
                    "t_start": 60.0,
                    "t_end": 420.0,
                    "blocks": [
                        {"kind": "text", "text": "质心运动定理表明质点系质心的加速度由合外力决定。", "t": 75.0},
                        {"kind": "formula", "text": "$$\\sum \\vec{F}_i = m \\vec{a}_c$$", "t": 120.0},
                    ],
                },
                {
                    "id": 2,
                    "title": "动量守恒定律",
                    "t_start": 430.0,
                    "t_end": 800.0,
                    "blocks": [
                        {"kind": "text", "text": "当系统合外力为零时，系统总动量守恒。", "t": 450.0},
                    ],
                },
            ]
        }, ensure_ascii=False), encoding="utf-8")

        os.environ["LECTURE_LOCAL_CLIENT"] = "1"
        os.environ["LECTURE_VAULT_DIR"] = str(vault_dir)
        os.environ["WEBUI_QUEUE"] = "1"
        os.environ["WEBUI_QUEUE_DB"] = str(root / "q.sqlite3")

        cls.old_paths = (
            readonlymod.DATA,
            qamod.HISTORY_FILE,
            practicemod.QUESTIONS_FILE,
            practicemod.QUIZZES_FILE,
            practicemod.FLASHCARDS_FILE,
            practicemod.WRONG_FILE,
        )
        data_dir = root / "client_data"
        data_dir.mkdir(parents=True, exist_ok=True)
        readonlymod.DATA = data_dir
        qamod.HISTORY_FILE = data_dir / "qa_history.json"
        practicemod.QUESTIONS_FILE = data_dir / "questions.json"
        practicemod.QUIZZES_FILE = data_dir / "quizzes.json"
        practicemod.FLASHCARDS_FILE = data_dir / "flashcards.json"
        practicemod.WRONG_FILE = data_dir / "wrongbook.json"

        cls.httpd = server.ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.httpd.server_address[1]
        cls.th = threading.Thread(target=cls.httpd.serve_forever, daemon=True)
        cls.th.start()
        cls.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))

    @classmethod
    def tearDownClass(cls):
        cls.httpd.shutdown()
        cls.httpd.server_close()
        (
            readonlymod.DATA,
            qamod.HISTORY_FILE,
            practicemod.QUESTIONS_FILE,
            practicemod.QUIZZES_FILE,
            practicemod.FLASHCARDS_FILE,
            practicemod.WRONG_FILE,
        ) = cls.old_paths
        os.environ.clear()
        os.environ.update(cls.old_env)
        cls.td.cleanup()

    def _req(self, path: str, body: dict | None = None):
        data = json.dumps(body, ensure_ascii=False).encode("utf-8") if body is not None else None
        headers = {"Content-Type": "application/json"} if data is not None else {}
        req = urllib.request.Request(
            f"http://127.0.0.1:{self.port}{path}",
            data=data,
            method="POST" if data is not None else "GET",
            headers=headers,
        )
        with self.opener.open(req, timeout=8) as r:
            return r.status, json.loads(r.read().decode("utf-8"))

    def test_knowledge_hub_and_export(self):
        st, hub = self._req("/api/knowledge-hub?course=vault-3")
        self.assertEqual(st, 200)
        self.assertEqual(hub["stats"]["lecture_count"], 1)
        self.assertEqual(hub["stats"]["formula_count"], 1)
        self.assertIn("/reader.html?vault=3__8", hub["formulas"][0]["reader_url"])

        st2, exp = self._req("/api/knowledge-hub/export", {"course_id": "vault-3", "use_llm": False})
        self.assertEqual(st2, 200)
        self.assertIn("质心运动定理", exp["markdown"])

    def test_qa_rag_offline_and_to_flashcard_and_vault_practice(self):
        with patch.object(qamod, "resolve_llm_config", return_value={
            "ready": False, "source": "none", "source_label": "未配置",
            "base_url": "", "model": "", "api_key": "",
        }):
            st, ans = self._req("/api/qa/ask", {
                "question": "质心运动定理的公式是什么？",
                "course_id": "vault-3",
                "vault_id": "3__8",
            })
        self.assertEqual(st, 200)
        self.assertEqual(ans["mode"], "offline_fallback")
        self.assertGreaterEqual(len(ans["citations"]), 1)
        self.assertIn("/reader.html?vault=3__8", ans["citations"][0]["reader_url"])

        # 一键转闪卡
        st_fc, res_fc = self._req("/api/qa/to-flashcard", {
            "front": ans["question"],
            "back": ans["answer"],
            "course_id": "vault-3",
            "vault_id": "3__8",
            "reader_url": ans["citations"][0]["reader_url"],
        })
        self.assertEqual(st_fc, 201)
        st_list, fc_doc = self._req("/api/flashcards?course=vault-3")
        self.assertEqual(st_list, 200)
        self.assertTrue(any(c["id"] == res_fc["card"]["id"] for c in fc_doc["cards"]))

        # 直接基于本地讲义出题，验证题目带视频/PDF 溯源链接
        st_q, qdoc = self._req("/api/questions", {
            "course_id": "vault-3",
            "vault_id": "3__8",
            "types": ["choice", "short"],
            "count": 2,
        })
        self.assertEqual(st_q, 200)
        self.assertEqual(qdoc["total"], 2)
        self.assertTrue(all("/reader.html?vault=3__8" in q.get("reader_url", "") for q in qdoc["questions"]))


if __name__ == "__main__":
    unittest.main()
