import http.client
import json
import tempfile
import threading
import unittest
from contextlib import closing
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import server
from app import auth


class AuthTest(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.old_db = auth.DB
        auth.DB = Path(self.tmp.name) / "auth.sqlite3"
        self.srv = server.QuietThreadingHTTPServer(("127.0.0.1", 0), server.Handler)
        threading.Thread(target=self.srv.serve_forever, daemon=True).start()
        self.cookie = ""

    def tearDown(self):
        self.srv.shutdown()
        self.srv.server_close()
        auth.DB = self.old_db
        self.tmp.cleanup()

    def request(self, method, path, data=None):
        conn = http.client.HTTPConnection(*self.srv.server_address, timeout=5)
        headers = {"Content-Type": "application/json", "Cookie": self.cookie}
        conn.request(method, path, json.dumps(data) if data is not None else None, headers)
        response = conn.getresponse()
        cookie = response.getheader("Set-Cookie")
        if cookie:
            self.cookie = cookie.split(";")[0]
            self.assertIn("HttpOnly", cookie)
            self.assertIn("SameSite=Strict", cookie)
        body = response.read()
        status = response.status
        conn.close()
        return status, body

    def test_full_flow(self):
        self.assertEqual(self.request("GET", "/")[0], 302)
        self.assertEqual(self.request("GET", "/login")[0], 200)
        for path in ("/api/config", "/api/jobs/anything/file", "/diag"):
            self.assertEqual(self.request("GET", path)[0], 401)
        credentials = {"username": "test", "password": "Test123456!"}
        self.assertEqual(self.request("POST", "/api/auth/register", credentials)[0], 200)
        saved = self.cookie
        self.assertIn(b"test", self.request("GET", "/api/auth/me")[1])
        self.assertEqual(self.request("GET", "/")[0], 200)
        self.assertEqual(self.request("POST", "/api/auth/register", credentials)[0], 400)
        self.assertEqual(self.request("POST", "/api/auth/logout")[0], 200)
        self.cookie = saved
        self.assertEqual(self.request("GET", "/api/auth/me")[0], 401)
        self.assertEqual(self.request("POST", "/api/auth/login", {**credentials, "password": "wrong"})[0], 401)
        self.assertEqual(self.request("POST", "/api/auth/login", credentials)[0], 200)
        with closing(auth.connect()) as conn, conn:
            conn.execute("UPDATE sessions SET expires = 0")
        self.assertEqual(self.request("GET", "/api/auth/me")[0], 401)
        self.assertNotIn(b"Test123456!", auth.DB.read_bytes())

    def test_validation(self):
        for name, password in [("../bad", "Test123456!"), ("test", "short"), ("test", None)]:
            self.assertEqual(self.request("POST", "/api/auth/register", {"username": name, "password": password})[0], 400)
