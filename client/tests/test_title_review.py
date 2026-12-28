import io
import json
import os
from pathlib import Path
import sys
import tempfile
import unittest
import urllib.error
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[2]
with patch.object(sys, "path", [str(ROOT), str(ROOT / "steps/06b_content_review"), *sys.path]):
    import run_pipeline
    import pgl_adapter as adapter


class TitleReviewTest(unittest.TestCase):
    def test_legacy_title_only(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp) / "shufen_1209"
            folder.mkdir()
            tex = folder / "notes.tex"
            body = rb"\begin{document}$x_1$\end{document}"
            for title, expected in [(rb"shufen_1209", rb"shufen\_1209"),
                                    (rb"shufen\_1209", rb"shufen\_1209"),
                                    (rb"$x_1$", rb"$x_1$")]:
                tex.write_bytes(rb"\title{" + title + b"}\r\n" + body)
                run_pipeline._repair_directory_title(folder)
                run_pipeline._repair_directory_title(folder)
                self.assertEqual(tex.read_bytes(), rb"\title{" + expected + b"}\r\n" + body)

    def test_gateway_does_not_inherit_bearer(self):
        with patch.dict(os.environ, {"L2T_GATEWAY_URL": "https://campus.invalid",
                                     "TIER2_API": "https://other.invalid",
                                     "TIER2_API_KEY": "dummy"}, clear=True):
            ep = adapter.resolve_endpoint()
            self.assertEqual(ep["base_url"], "https://campus.invalid/api/model/v1")
            self.assertIsNone(ep["api_key"])

    def test_direct_profile_never_mixed(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {}, clear=True):
            cfg = Path(tmp) / "config.json"
            cfg.write_text(json.dumps({"llm": dict(base_url="https://dev.invalid/v1",
                                                   api_key="dummy", model="dev")}))
            with patch.object(adapter, "_CLIENT_CONFIG", cfg), patch.object(
                sys, "path", [str(ROOT / "steps/03_ocr"), *sys.path]
            ), patch("api_base.load_api_config", return_value={}) as loader:
                ep = adapter.resolve_endpoint()
                self.assertEqual((ep["model"], ep["api_key"]), ("dev", "dummy"))
                loader.return_value = dict(base_url="https://shared.invalid", api_key="shared", model="ocr")
                self.assertEqual(adapter.resolve_endpoint()["api_key"], "shared")
                self.assertIsNone(adapter.resolve_endpoint("https://other.invalid", "m")["api_key"])

    def test_auth_error_does_not_echo_token(self):
        complete = adapter.openai_complete("https://example.invalid", "m", retries=1,
                                           recorder=lambda **kwargs: None)
        error = urllib.error.HTTPError("https://example.invalid", 401, "", {}, io.BytesIO(b"secret-value"))
        with patch("urllib.request.urlopen", side_effect=error), self.assertRaises(adapter.Unavailable) as caught:
            complete([dict(role="user", content="test")])
        self.assertIn("401", str(caught.exception))
        self.assertNotIn("secret-value", str(caught.exception))
