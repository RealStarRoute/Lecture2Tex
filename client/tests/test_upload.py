"""上传接口 /api/upload：multipart 流式落盘、登录门、格式与大小校验。

    cd client && python -m unittest discover -s tests
"""
import http.client
import json
import sys
import tempfile
import threading
import unittest
from http.server import ThreadingHTTPServer
from pathlib import Path
from unittest import mock

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

import server  # noqa: E402
from app import config as cfgmod  # noqa: E402
from app import jobs as jobsmod  # noqa: E402

BOUNDARY = "testbound123"


def _multipart(parts, boundary=BOUNDARY):
    """parts: (name, filename, payload) 三元组=文件字段；(name, value) 二元组=普通字段。"""
    body = b""
    for p in parts:
        body += f"--{boundary}\r\n".encode()
        if len(p) == 3:
            name, filename, payload = p
            body += (f'Content-Disposition: form-data; name="{name}"; '
                     f'filename="{filename}"\r\n'
                     f"Content-Type: application/octet-stream\r\n\r\n").encode()
            body += payload + b"\r\n"
        else:
            name, value = p
            body += (f'Content-Disposition: form-data; name="{name}"\r\n\r\n').encode()
            body += value.encode() + b"\r\n"
    body += f"--{boundary}--\r\n".encode()
    return body


class UploadTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = tempfile.TemporaryDirectory()
        td = Path(cls.tmp.name)
        # 隔离配置：上传目录与大小上限（500 KB，够测多块读取与超限）都指到临时目录
        (td / "config.json").write_text(json.dumps({
            "upload": {"dir": str(td / "uploads"), "max_bytes": 500_000},
            "outputs_dir": str(td / "outputs"),
        }), encoding="utf-8")
        cls.cfg_patcher = mock.patch.object(cfgmod, "CONFIG_PATH", td / "config.json")
        cls.cfg_patcher.start()
        cls.orig_auth_db = server.auth.DB
        server.auth.DB = td / "auth.sqlite3"
        server.auth.register("uploader", "Uploader123!")
        cls.cookie = "vidsum_session=" + server.auth.login("uploader", "Uploader123!")
        server.MGR = jobsmod.JobManager({"outputs_dir": str(td / "outputs")})
        cls.srv = ThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        cls.port = cls.srv.server_address[1]
        threading.Thread(target=cls.srv.serve_forever, daemon=True).start()
        cls.uploads = td / "uploads"

    @classmethod
    def tearDownClass(cls):
        cls.srv.shutdown()
        cls.cfg_patcher.stop()
        server.auth.DB = cls.orig_auth_db
        cls.tmp.cleanup()

    def _req(self, method, path, body=None, headers=None, auth=True):
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=10)
        h = {"Content-Type": f"multipart/form-data; boundary={BOUNDARY}",
             "Content-Length": str(len(body or b""))}
        if auth:
            h["Cookie"] = self.cookie
        c.request(method, path, body=body, headers={**h, **(headers or {})})
        r = c.getresponse()
        try:
            data = r.read()
            return r.status, (json.loads(data) if data else {})
        finally:
            c.close()

    def test_exam_file_upload_is_scoped(self):
        url = "/api/tools/exam-map/upload?course=course&filename=exam.md"
        data = "1. 什么是角动量守恒？".encode()
        headers = {"Content-Type": "application/octet-stream"}
        with mock.patch("app.exam_mapper.map_exam_to_course", return_value={"question_count": 1}) as mapper:
            self.assertEqual(self._req("POST", url, data, headers), (200, {"question_count": 1}))
            mapper.assert_called_once_with("course", data.decode())
            self.assertEqual(self._req("POST", url, data, dict(headers, Origin="https://unrelated.invalid"))[0], 403)
            self.assertEqual(self._req("POST", "/api/tools/exam-map", data, headers)[0], 415)
            self.assertEqual(self._req("POST", url, data, headers, auth=False)[0], 401)

    def test_upload_ok_and_bytes_match(self):
        payload = b"FAKEVIDEODATA" * 40          # 520 B，单块内完成
        st, r = self._req("POST", "/api/upload", body=_multipart([("file", "hello.mp4", payload)]))
        self.assertEqual(st, 200, r)
        p = Path(r["path"])
        self.assertEqual(p.parent, self.uploads)
        self.assertEqual(r["name"], "hello.mp4")
        self.assertEqual(r["size"], len(payload))
        self.assertEqual(p.read_bytes(), payload)

    def test_multichunk_with_embedded_boundary(self):
        # 300 KB 跨多个 64 KiB 读取块，且数据里故意嵌入 boundary 字节串：必须原样写盘
        payload = (b"0123456789abcdef" * 12000)[:200_000] + b"\r\n--" + BOUNDARY.encode() \
            + (b"0123456789abcdef" * 7000)[:100_000]
        st, r = self._req("POST", "/api/upload", body=_multipart([("file", "big.mkv", payload)]))
        self.assertEqual(st, 200, r)
        self.assertEqual(r["size"], len(payload))
        self.assertEqual(Path(r["path"]).read_bytes(), payload)

    def test_requires_login(self):
        st, _ = self._req("POST", "/api/upload",
                          body=_multipart([("file", "x.mp4", b"xx")]), auth=False)
        self.assertEqual(st, 401)

    def test_rejects_non_multipart(self):
        st, r = self._req("POST", "/api/upload", body=b'{"path":"x"}',
                          headers={"Content-Type": "application/json"})
        self.assertEqual(st, 415)

    def test_rejects_bad_extension(self):
        st, r = self._req("POST", "/api/upload", body=_multipart([("file", "evil.exe", b"MZ")]))
        self.assertEqual(st, 400)
        self.assertIn("音视频", r.get("error", ""))

    def test_over_limit_rejected(self):
        # 服务端仅凭请求头就能拒绝。只发请求头，避免发送正文时与服务端关闭连接竞争。
        st, r = self._req("POST", "/api/upload", headers={"Content-Length": "600000"})
        self.assertEqual(st, 413)
        self.assertIn("超过上传上限", r["error"])

    def test_no_part_files_left_behind(self):
        # 前面无论成败，上传目录里都不该留半截 .part / 隐藏临时文件
        self.assertEqual(list(self.uploads.glob(".*part*")), [])

    def test_missing_file_field(self):
        st, r = self._req("POST", "/api/upload", body=_multipart([("note", "hi")]))
        self.assertEqual(st, 400)

    def test_name_dedup(self):
        st1, r1 = self._req("POST", "/api/upload", body=_multipart([("file", "dup.mp4", b"first")]))
        st2, r2 = self._req("POST", "/api/upload", body=_multipart([("file", "dup.mp4", b"second")]))
        self.assertEqual((st1, st2), (200, 200))
        self.assertEqual(r1["name"], "dup.mp4")
        self.assertEqual(r2["name"], "dup (1).mp4")
        self.assertEqual(Path(r2["path"]).read_bytes(), b"second")

    def test_filename_path_stripped(self):
        st, r = self._req("POST", "/api/upload",
                          body=_multipart([("file", "../../etc/passwd.mp4", b"pwn")]))
        self.assertEqual(st, 200)
        p = Path(r["path"])
        self.assertEqual(p.parent, self.uploads)
        self.assertEqual(p.name, "passwd.mp4")


if __name__ == "__main__":
    unittest.main()
