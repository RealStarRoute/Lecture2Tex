#!/usr/bin/env python3
"""steps/06_dsh_writer 单元测试（全离线、零 API 调用）。"""
from __future__ import annotations

import json
import pathlib
import sys
import tempfile
import unittest
from unittest import mock

ROOT = pathlib.Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "steps/06_dsh_writer"))
import dsh_writer as DW  # noqa: E402


class DshWriterConfigAndUtilsTest(unittest.TestCase):
    def test_fixed_default_patch_parameters(self):
        patch_txt = (ROOT / "steps/06_dsh_writer/dsh_patch.yml").read_text(encoding="utf-8")
        for needle in (
            "contextWindow: 131072",
            "maxTokens: 32768",
            "thresholdRatio: 0.80",
            "headroomTokens: 8192",
            "retainRatio: 0.20",
            "compactionRetries: 1",
        ):
            self.assertIn(needle, patch_txt)
        self.assertEqual(DW.DEFAULT_TIMEOUT_S, 1800)

    def test_rewrite_tex_for_lecture_dir(self):
        src = (
            r"\graphicspath{{../source/pictures/}{../source/}}" "\n"
            r"\includegraphics[width=0.8\linewidth]{../source/pictures/fig_01.png}" "\n"
            r"\includegraphics{../source/boards/b01.png}"
        )
        out = DW.rewrite_tex_for_lecture_dir(src)
        self.assertIn(r"\graphicspath{{pictures/}{./}}", out)
        self.assertIn("{pictures/fig_01.png}", out)
        self.assertIn("{boards/b01.png}", out)
        self.assertNotIn("../source/", out)

    def test_extract_session_id_and_reason(self):
        with tempfile.TemporaryDirectory() as td:
            p = pathlib.Path(td) / "ev.ndjson"
            p.write_text(
                '{"type":"session","sessionId":"session-abc-123"}\n'
                '{"type":"final","sessionId":"session-abc-123","reason":{"kind":"max-tokens"}}\n',
                encoding="utf-8",
            )
            sid, reason = DW.extract_session_id_and_reason(p)
            self.assertEqual(sid, "session-abc-123")
            self.assertEqual(reason, "max-tokens")

    def test_auto_resume_same_session_on_max_tokens(self):
        with tempfile.TemporaryDirectory() as td:
            lec = pathlib.Path(td) / "lec"
            lec.mkdir()
            (lec / "fuse.json").write_text('{"sections": []}', encoding="utf-8")
            out_tex = lec / "notes.tex"
            calls: list[list[str]] = []

            def fake_run(cmd, stdout=None, stderr=None, cwd=None, env=None, timeout=None, **_kwargs):
                calls.append(cmd)
                dsh_work = pathlib.Path(cwd)
                if len(calls) == 1:
                    stdout.write('{"type":"session","sessionId":"session-resume-99"}\n')
                    stdout.write('{"type":"final","sessionId":"session-resume-99","reason":{"kind":"max-tokens"}}\n')
                    return mock.Mock(returncode=1)
                stdout.write('{"type":"session","sessionId":"session-resume-99"}\n')
                stdout.write('{"type":"final","sessionId":"session-resume-99","reason":{"kind":"completed"}}\n')
                (dsh_work / "output/notes.tex").write_text(
                    r"\documentclass{ctexart}\begin{document}" + "内容" * 150 + r"\includegraphics{../source/pictures/a.png}\end{document}",
                    encoding="utf-8",
                )
                return mock.Mock(returncode=0)

            with mock.patch("shutil.which", side_effect=lambda x: "/usr/bin/dsh" if x == "dsh" else None), \
                 mock.patch.object(DW, "_resolve_api_config", return_value=("https://api.example/v1", "deepseek", "sk-test")), \
                 mock.patch("subprocess.run", side_effect=fake_run):
                rc = DW.run_dsh_writer(lec, out_tex, timeout_s=1800, max_resumes=2)

            self.assertEqual(rc, 0)
            self.assertEqual(len(calls), 2)
            self.assertNotIn("--session-id", calls[0])
            self.assertIn("--session-id", calls[1])
            self.assertIn("session-resume-99", calls[1])
            self.assertTrue(out_tex.is_file())
            self.assertIn("{pictures/a.png}", out_tex.read_text(encoding="utf-8"))
            st = json.loads((lec / "dsh_work/session_state.json").read_text(encoding="utf-8"))
            self.assertEqual(st["status"], "completed")
            self.assertEqual(st["session_id"], "session-resume-99")

    def test_apply_node_tls_env_forwards_ca_and_system_ca(self):
        with tempfile.TemporaryDirectory() as td:
            pem = pathlib.Path(td) / "ca.pem"
            pem.write_text("dummy", encoding="utf-8")
            env = {"SSL_CERT_FILE": str(pem)}
            DW._apply_node_tls_env(env)
            self.assertEqual(env["NODE_EXTRA_CA_CERTS"], str(pem))
            self.assertIn("--use-system-ca", env["NODE_OPTIONS"])
            # 幂等不重复追加
            DW._apply_node_tls_env(env)
            self.assertEqual(env["NODE_OPTIONS"].count("--use-system-ca"), 1)

    def test_inject_linked_timestamps_adds_macros_and_marks(self):
        with tempfile.TemporaryDirectory() as td:
            lec = pathlib.Path(td)
            fuse = {
                "sections": [{
                    "blocks": [
                        {"kind": "speech", "t": 65.0, "text": "我们先回顾第一换元法的基本思想，也就是凑微分法。"},
                        {"kind": "speech", "t": 180.0, "text": "接下来看第二换元法，通过逆代换消除根号。"},
                    ]
                }]
            }
            (lec / "fuse.json").write_text(json.dumps(fuse, ensure_ascii=False), encoding="utf-8")
            tex = (
                "\\documentclass{ctexart}\n\\begin{document}\n"
                "\\section{换元法}\n"
                "我们先回顾第一换元法的基本思想，也就是凑微分法。\n\n"
                "接下来看第二换元法，通过逆代换消除根号。\n"
                "\\end{document}\n"
            )
            marked, cnt = DW.inject_linked_timestamps(tex, lec, mark_mode="copy")
            self.assertIn(r"\tsmarkcopy", marked)
            self.assertGreaterEqual(cnt, 1)
            # 幂等：再次注入不重复翻倍
            marked2, cnt2 = DW.inject_linked_timestamps(marked, lec, mark_mode="copy")
            self.assertEqual(cnt2, cnt)
            self.assertEqual(marked2, marked)

    def test_resolve_api_config_skips_l2t_student_gateway(self):
        with tempfile.TemporaryDirectory() as td:
            fake_root = pathlib.Path(td)
            (fake_root / "client").mkdir()
            (fake_root / "client/config.json").write_text(
                json.dumps({"llm": {
                    "base_url": "https://api.qnaigc.com/v1",
                    "model": "deepseek-v4.1-flash-1017",
                    "api_key": "sk-direct-ok",
                }}),
                encoding="utf-8",
            )
            fake_env = {
                "L2T_GATEWAY_URL": "https://10.129.246.27",
                "DEEPSEEK_BASE_URL": "https://10.129.246.27/api/model/v1",
                "DEEPSEEK_MODEL": "DeepSeek-V4.1-Flash",
                "DEEPSEEK_API_KEY": "gw-token-ignored",
            }
            with mock.patch.object(DW, "ROOT", fake_root), mock.patch.dict("os.environ", fake_env, clear=True):
                url, mdl, key = DW._resolve_api_config("", "")
            self.assertEqual(url, "https://api.qnaigc.com/v1")
            self.assertEqual(mdl, "deepseek-v4.1-flash-1017")
            self.assertEqual(key, "sk-direct-ok")

    def test_real_dsh_patch_dump_config_if_installed(self):
        import shutil
        if not shutil.which("dsh"):
            self.skipTest("dsh not installed")
        with tempfile.TemporaryDirectory() as td:
            lec = pathlib.Path(td) / "lec"
            lec.mkdir()
            (lec / "fuse.json").write_text('{"sections": []}', encoding="utf-8")
            rc = DW.run_dsh_writer(lec, lec / "notes.tex", dry_run=True)
            self.assertEqual(rc, 0)


if __name__ == "__main__":
    unittest.main()
