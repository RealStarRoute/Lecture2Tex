"""离线检查 Mac 组件下载。网络请求全部由模拟响应代替。"""
import hashlib
from pathlib import Path
import sys
import tempfile
import threading
import unittest
from unittest.mock import MagicMock, patch

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from macos import fetch_asset as assets


DATA = b"new-data"
PUBLIC = "https://files.pythonhosted.org/packages/lib.whl"
CAMPUS = "https://campus.invalid"
LOCAL = "/jixue-assets/v1/mac.zip"


def manifest(url=LOCAL, **extra):
    return dict(url=url, label="视觉模型", size=len(DATA), sha256=hashlib.sha256(DATA).hexdigest()) | extra


def response(status, *chunks, **headers):
    r = MagicMock(status_code=status, headers=headers)
    r.__enter__.return_value = r
    r.iter_content.return_value = iter(chunks)
    return r


class FetchTests(unittest.TestCase):
    def setUp(self):
        self.cache = Path(self.enterContext(tempfile.TemporaryDirectory())) / "下载"
        self.cert = self.cache.parent / "校内.pem"
        self.logs = []
        self.session = self.enterContext(patch.object(assets.requests, "Session")).return_value
        self.session.__enter__.return_value = self.session
        self.get = self.session.get
        self.part = self.cache / (manifest()["sha256"] + ".part")

    def fetch(self, spec=None, log=None, cancel=None):
        return assets.fetch(spec or manifest(), self.cache, log or self.logs.append, cancel,
                            cert=self.cert, campus=CAMPUS)

    def test_campus_full_and_cache_rechecked(self):
        self.get.return_value = response(200, DATA, **{"Content-Length": "8"})
        result = self.fetch(manifest(LOCAL))
        self.assertEqual(result.read_bytes(), DATA)
        self.assertEqual(self.get.call_args.args, (CAMPUS + LOCAL,))
        self.assertIs(self.session.trust_env, False)
        opts = self.get.call_args.kwargs
        self.assertFalse(opts["allow_redirects"])
        self.assertEqual(opts["verify"], str(self.cert))
        self.assertEqual(self.fetch(manifest(LOCAL)), result)
        result.write_bytes(b"bad-data")
        with self.assertRaisesRegex(RuntimeError, "完整性"):
            self.fetch(manifest(LOCAL))
        self.assertFalse(result.exists())
        self.get.assert_called_once()

    def test_zip_tail_multipart(self):
        self.get.side_effect = [
            response(206, DATA[:5], **{"Content-Range": "bytes 92-96/100"}),
            response(206, DATA[5:], **{"Content-Range": "bytes 97-99/100"}),
        ]
        with patch.object(assets, "_SLICE_BYTES", 5):
            self.assertEqual(self.fetch(manifest(LOCAL, offset=92, total=100)).read_bytes(), DATA)
        self.assertEqual([c.kwargs["headers"]["Range"] for c in self.get.call_args_list],
                         ["bytes=92-96", "bytes=97-99"])

    def test_wrong_range_length_and_digest(self):
        for r in [response(200, DATA), response(206, DATA),
                  response(206, DATA, **{"Content-Range": "bytes 0-7/8"}),
                  response(206, DATA, **{"Content-Range": "bytes 92-99/100", "Content-Length": "12"}),
                  response(206, DATA + b"x", **{"Content-Range": "bytes 92-99/100"}),
                  response(206, b"bad-data", **{"Content-Range": "bytes 92-99/100"})]:
            self.get.return_value = r
            with self.assertRaises(RuntimeError):
                self.fetch(manifest(LOCAL, offset=92, total=100))
            self.assertTrue(not self.part.exists() or not self.part.stat().st_size)

    def test_reject_public_download_before_request(self):
        with self.assertRaisesRegex(RuntimeError, "校内网关"):
            self.fetch(manifest(PUBLIC))
        self.get.assert_not_called()

    def test_block_untrusted_and_campus_redirects(self):
        for url in ("http://github.com/x", "https://github.com.evil.invalid/file", "//evil.invalid/x",
                    "https://github.com@evil.invalid/z", "https://github.com:8443/x",
                    "https://github.com\\@evil.invalid/x"):
            with self.subTest(url=url), self.assertRaises(RuntimeError):
                self.fetch(manifest(url))
        self.get.assert_not_called()
        for source, target in [(LOCAL, "http://github.com/file"), (LOCAL, "https://else.invalid/x"),
                               (LOCAL, PUBLIC)]:
            self.get.return_value = response(302, Location=target)
            with self.assertRaises(RuntimeError):
                self.fetch(manifest(source))
            self.get.assert_called_once()
            self.get.reset_mock()

    def test_cancel_then_resume(self):
        cancel = threading.Event()
        self.get.side_effect = [
            response(200, DATA[:3], DATA[3:]),
            response(206, DATA[3:], **{"Content-Range": "bytes 3-7/8"}),
        ]
        with self.assertRaises(InterruptedError):
            self.fetch(cancel=cancel, log=lambda _: cancel.set())
        self.assertEqual(self.part.read_bytes(), DATA[:3])
        self.assertEqual(self.fetch().read_bytes(), DATA)
        self.assertEqual(self.get.call_args.kwargs["headers"]["Range"], "bytes=3-7")

    def test_retry_when_server_ignores_range(self):
        self.get.side_effect = [response(200, DATA[:4]), response(200, DATA)]
        with patch.object(assets.time, "sleep"):
            self.assertEqual(self.fetch().read_bytes(), DATA)
        self.assertEqual(self.get.call_args.kwargs["headers"]["Range"], "bytes=4-7")

    def test_error_redaction_and_retries(self):
        self.get.side_effect = requests.ConnectionError("https://github.com/?sig=secret")
        with patch.object(assets.time, "sleep"), self.assertRaises(RuntimeError) as error:
            self.fetch()
        self.assertEqual(self.get.call_count, 4)
        self.assertNotIn("secret", str(error.exception) + repr(self.logs))

    def test_invalid_spec(self):
        for spec in (manifest(size=0), manifest(sha256="../bad"), manifest(offset=1),
                     manifest(LOCAL, offset=-1), manifest(LOCAL, total=7)):
            with self.assertRaises(RuntimeError):
                self.fetch(spec)
        self.get.assert_not_called()


if __name__ == "__main__":
    unittest.main()
