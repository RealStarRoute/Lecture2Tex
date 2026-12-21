#!/usr/bin/env python3
"""mac_update 多公钥验签单元测试（根公钥 update.pem + 协作者公钥 teammate_pub.pem）。"""
from __future__ import annotations

import base64
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import unittest

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "client" / "macos"))
import mac_update  # noqa: E402


def _find_openssl() -> str | None:
    if Path(mac_update.OPENSSL).is_file():
        return mac_update.OPENSSL
    return shutil.which("openssl")


class MacUpdateMultiKeyTest(unittest.TestCase):
    def test_bundled_teammate_pub_pem_format(self):
        pub = ROOT / "client" / "macos" / "teammate_pub.pem"
        self.assertTrue(pub.is_file())
        txt = pub.read_text(encoding="utf-8")
        self.assertIn("-----BEGIN PUBLIC KEY-----", txt)
        self.assertIn("-----END PUBLIC KEY-----", txt)
        self.assertNotIn("PRIVATE KEY", txt)

        keys = mac_update._trusted_keys(ROOT / "client" / "macos" / "update.pem")
        names = [p.name for p in keys]
        self.assertEqual(names, ["update.pem", "teammate_pub.pem"])

    def test_real_openssl_multikey_verify(self):
        ossl = _find_openssl()
        if not ossl:
            self.skipTest("当前环境缺少 openssl")
        old_ossl = mac_update.OPENSSL
        mac_update.OPENSSL = ossl
        try:
            with tempfile.TemporaryDirectory() as td:
                d = Path(td)
                for label in ("root", "teammate", "evil"):
                    priv = d / f"{label}_priv.pem"
                    pub = d / ("update.pem" if label == "root" else "teammate_pub.pem" if label == "teammate" else "evil_pub.pem")
                    subprocess.run([ossl, "genpkey", "-algorithm", "RSA", "-pkeyopt", "rsa_keygen_bits:2048", "-out", str(priv)],
                                   check=True, capture_output=True)
                    subprocess.run([ossl, "pkey", "-in", str(priv), "-pubout", "-out", str(pub)],
                                   check=True, capture_output=True)

                def make_manifest(priv: Path, ver: int) -> bytes:
                    msg = {"channel": "mac-1", "version": ver, "sha256": "a" * 64, "size": 1024}
                    payload = json.dumps(msg, sort_keys=True).encode()
                    sig = subprocess.run(
                        [ossl, "dgst", "-sha256", "-sign", str(priv)],
                        input=payload, check=True, capture_output=True,
                    ).stdout
                    msg["signature"] = base64.b64encode(sig).decode()
                    return json.dumps(msg).encode()

                # 1. 根私钥签名通过
                m_root = make_manifest(d / "root_priv.pem", 20010)
                self.assertEqual(mac_update.check(m_root, d / "update.pem")["version"], 20010)

                # 2. 队友私钥签名通过（自动识别同目录 teammate_pub.pem）
                m_tm = make_manifest(d / "teammate_priv.pem", 20011)
                self.assertEqual(mac_update.check(m_tm, d / "update.pem")["version"], 20011)

                # 3. 未授权第三方私钥签名必须拒绝
                m_evil = make_manifest(d / "evil_priv.pem", 20012)
                with self.assertRaises(subprocess.CalledProcessError):
                    mac_update.check(m_evil, d / "update.pem")

                # 4. 篡改内容必须拒绝
                tampered = json.loads(m_tm.decode())
                tampered["version"] = 99999
                with self.assertRaises(subprocess.CalledProcessError):
                    mac_update.check(json.dumps(tampered).encode(), d / "update.pem")
        finally:
            mac_update.OPENSSL = old_ossl


if __name__ == "__main__":
    unittest.main()
