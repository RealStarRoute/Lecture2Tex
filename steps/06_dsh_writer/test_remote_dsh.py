#!/usr/bin/env python3
"""dsh_worker_server + remote_dsh_client 端到端单元测试（纯本地回环，不调外网 API）。"""
from __future__ import annotations

from http.server import ThreadingHTTPServer
import io
import json
import os
from pathlib import Path
import sys
import tempfile
import threading
import unittest
import urllib.error
import urllib.request
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import dsh_worker_server as W  # noqa: E402
import remote_dsh_client as C  # noqa: E402


class TestRemoteDsh(unittest.TestCase):
    def test_safe_extract_rejects_zip_slip(self):
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as zf:
            zf.writestr("../escape.txt", "boom")
        with tempfile.TemporaryDirectory() as td:
            with self.assertRaises(ValueError):
                W.safe_extract_zip(buf.getvalue(), Path(td))

    def test_worker_and_client_roundtrip(self):
        with tempfile.TemporaryDirectory() as td:
            root = Path(td)
            jobs_dir = root / "jobs"
            lecture_dir = root / "lec1"
            (lecture_dir / "pictures").mkdir(parents=True)
            (lecture_dir / "boards").mkdir(parents=True)
            (lecture_dir / "fuse.json").write_text(json.dumps({
                "sections": [{"blocks": [{"kind": "figure", "image": "pictures/fig1.png"}]}]
            }), encoding="utf-8")
            (lecture_dir / "pictures" / "fig1.png").write_bytes(b"\x89PNG\r\n\x1a\nfake")
            (lecture_dir / "pictures" / "unused.png").write_bytes(b"not referenced")
            (lecture_dir / "chapter_request.json").write_text('{"references":[]}')
            (lecture_dir / "video.mp4").write_bytes(b"should-not-be-packed" * 100)

            # 验证打包器自动跳过 .mp4
            packed = C.pack_lecture_inputs(lecture_dir)
            with zipfile.ZipFile(io.BytesIO(packed), "r") as zf:
                names = set(zf.namelist())
                self.assertIn("fuse.json", names)
                self.assertIn("pictures/fig1.png", names)
                self.assertIn("chapter_request.json", names)
                self.assertNotIn("pictures/unused.png", names)
                self.assertNotIn("video.mp4", names)

            # 构造桩 dsh_writer.py
            stub = root / "stub_dsh_writer.py"
            stub.write_text(
                "import json, pathlib, sys\n"
                "wd = pathlib.Path(sys.argv[1])\n"
                "out = pathlib.Path(sys.argv[sys.argv.index('--out') + 1])\n"
                "dw = wd / 'dsh_work'\n"
                "dw.mkdir(parents=True, exist_ok=True)\n"
                "out.write_text('\\\\documentclass{article}\\n\\\\begin{document}\\n' + 'x'*260 + '\\n\\\\end{document}\\n', encoding='utf-8')\n"
                "(dw / 'dsh_telemetry.json').write_text(json.dumps({\n"
                "  'llm_calls': 3, 'input_tokens': 1200, 'cache_read_tokens': 400,\n"
                "  'output_tokens': 800, 'estimated_cost_cny': 0.0123\n"
                "}), encoding='utf-8')\n",
                encoding="utf-8",
            )

            token = "test-secret-token-123"
            mgr = W.JobManager(
                jobs_dir,
                max_workers=1,
                python_exe=sys.executable,
                dsh_writer_script=stub,
            )
            handler_cls = W.make_handler(
                mgr,
                token=token,
                allowed_clients={"127.0.0.1"},
                max_upload_bytes=10 * 1024 * 1024,
            )
            srv = ThreadingHTTPServer(("127.0.0.1", 0), handler_cls)
            port = srv.server_address[1]
            th = threading.Thread(target=srv.serve_forever, daemon=True)
            th.start()
            usage_log = root / "usage.jsonl"
            old_tok = os.environ.get("DSH_WORKER_TOKEN")
            old_log = os.environ.get("LECTURE_API_USAGE_LOG")
            try:
                # 1. 无 token 访问 /jobs 必须 401
                req = urllib.request.Request(f"http://127.0.0.1:{port}/jobs", data=packed, method="POST")
                with self.assertRaises(urllib.error.HTTPError) as ctx:
                    urllib.request.urlopen(req, timeout=5)
                self.assertEqual(ctx.exception.code, 401)

                # 2. /health 正常返回
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=5) as r:
                    h = json.loads(r.read().decode("utf-8"))
                    self.assertTrue(h["ok"])

                # 3. 完整提交 -> 轮询 -> 下载 -> 记账 -> 清理
                os.environ["DSH_WORKER_TOKEN"] = token
                os.environ["LECTURE_API_USAGE_LOG"] = str(usage_log)
                out_tex = lecture_dir / "notes.tex"
                rc = C.run_remote_dsh(
                    lecture_dir,
                    out_tex,
                    remote_url=f"http://127.0.0.1:{port}",
                    poll_interval_s=0.1,
                    timeout_s=60,
                )
                self.assertEqual(rc, 0)
                self.assertTrue(out_tex.is_file())
                self.assertIn("\\begin{document}", out_tex.read_text(encoding="utf-8"))
                self.assertTrue((lecture_dir / "dsh_work" / "dsh_telemetry.json").is_file())

                lines = usage_log.read_text(encoding="utf-8").strip().splitlines()
                self.assertEqual(len(lines), 1)
                rec = json.loads(lines[0])
                self.assertEqual(rec["prompt_tokens"], 1200)
                self.assertEqual(rec["completion_tokens"], 800)
                self.assertAlmostEqual(rec["cost_cny"], 0.0123, places=4)
            finally:
                if old_tok is None:
                    os.environ.pop("DSH_WORKER_TOKEN", None)
                else:
                    os.environ["DSH_WORKER_TOKEN"] = old_tok
                if old_log is None:
                    os.environ.pop("LECTURE_API_USAGE_LOG", None)
                else:
                    os.environ["LECTURE_API_USAGE_LOG"] = old_log
                srv.shutdown()
                srv.server_close()
                mgr.shutdown()


if __name__ == "__main__":
    unittest.main()
