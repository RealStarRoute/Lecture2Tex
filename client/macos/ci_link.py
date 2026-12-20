"""仅本次 Mac 真实验收使用的临时连接。服务端在校内向外获取已认证的请求。"""
import hashlib
import http.server
import json
import os
from pathlib import Path
import queue
import re
import secrets
import signal
import ssl
import subprocess
import sys
import tempfile
import threading
import time
from urllib.parse import urlencode
import urllib.request

from nacl.public import Box, PrivateKey, PublicKey, SealedBox

LIMIT = 32 * 1024 * 1024
PENDING = {}
TASKS = queue.Queue()
LOCK = threading.Lock()
CONNECTED = threading.Event()
RECEIVED = set()
KEY = PrivateKey.generate()
ARCH = os.environ.get("ARCH", "")
DIR = Path(__file__).resolve().parent


def packet(meta, body=b""):
    return json.dumps(meta, separators=(",", ":")).encode() + b"\n" + body


def unpack(raw):
    line, body = raw.split(b"\n", 1)
    return json.loads(line), body


class SafeHTTP(http.server.BaseHTTPRequestHandler):
    def log_message(self, *args):
        pass

    def setup(self):
        super().setup()
        self.connection.settimeout(40)

    def read(self):
        n = int(self.headers.get("Content-Length", "0"))
        if not 0 <= n <= LIMIT or self.headers.get("Transfer-Encoding"):
            raise ValueError
        return self.rfile.read(n)

    def reply(self, code, body=b"", mime="application/octet-stream"):
        self.send_response(code)
        self.send_header("Cache-Control", "no-store")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Content-Type", mime)
        self.end_headers()
        self.wfile.write(body)


class Local(SafeHTTP):
    # 仅本机 HTTPS。保留客户端的设备会话，不转交任何 CI 凭据。
    def invoke(self):
        key = secrets.token_hex(16)
        answer = queue.Queue(maxsize=1)
        try:
            meta = dict(id=key, path=self.path, method=self.command,
                        session=self.headers.get("X-L2T-Session", ""),
                        mime=self.headers.get("Content-Type", ""))
            payload = packet(meta, self.read())
            with LOCK:
                PENDING[key] = answer
            TASKS.put(payload)
            msg, body = answer.get(timeout=450)
            self.reply(int(msg["code"]), body, msg["mime"])
        except Exception:
            self.reply(502)
        finally:
            with LOCK:
                PENDING.pop(key, None)

    do_POST = do_DELETE = do_GET = invoke


class Inbox(SafeHTTP):
    # 此端口没有转发功能，仅向持有本次私钥的校内进程交付排队的任务。
    def do_POST(self):
        if self.path != "/exchange":
            return self.reply(404)
        try:
            req, data = unpack(self.server.box.decrypt(self.read()))
            nonce = req["nonce"]
            with LOCK:
                if nonce in RECEIVED or abs(time.time() - req["time"]) > 75:
                    raise ValueError
                RECEIVED.add(nonce)
        except Exception:
            return self.reply(403)
        CONNECTED.set()
        if req["op"] == "next":
            if self.server.done.is_set():
                result = packet(dict(nonce=nonce, state="closed"))
            else:
                try:
                    item = TASKS.get(timeout=2)
                    result = packet(dict(nonce=nonce, state="request"), item)
                except queue.Empty:
                    result = packet(dict(nonce=nonce, state="waiting"))
        elif req["op"] == "answer":
            msg, body = unpack(data)
            with LOCK:
                destination = PENDING.get(msg["id"])
                if destination and destination.empty():
                    destination.put((msg, body))
            result = packet(dict(nonce=nonce, state="accepted"))
        else:
            return self.reply(400)
        self.reply(200, self.server.box.encrypt(result))


def serve(handler):
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    server.handle_error = lambda *args: None
    server.done = threading.Event()
    return server


def start(server):
    threading.Thread(target=server.serve_forever, daemon=True).start()
    return "http://127.0.0.1:" + str(server.server_port)


def public_address(folder, server, child):
    name = folder / "cloud.log"
    with name.open("wb") as log:
        proc = subprocess.Popen([str(DIR / "cloudflared"), "tunnel", "--no-autoupdate",
                                 "--protocol", "http2", "--url", start(server)],
                                stdout=log, stderr=subprocess.STDOUT,
                                env={"PATH": "/usr/bin:/bin:/usr/sbin:/sbin", "HOME": str(folder)})
        child.append(proc)
    for _ in range(65):
        logs = name.read_text(errors="ignore")
        found = re.search(r"https://[a-z0-9-]+\.trycloudflare\.com\b", logs)
        if found and "Registered tunnel connection" in logs:
            return found.group()
        if proc.poll() is not None:
            if "429" in logs:
                print("Cloudflare HTTP 429", flush=True)
            break
        time.sleep(1)
    raise RuntimeError


def register(conf, host):
    pk = bytes(KEY.public_key).hex()
    audience = ".".join((conf["aud"], ARCH, pk, hashlib.sha256(host.encode()).hexdigest()))
    url = os.environ.pop("ACTIONS_ID_TOKEN_REQUEST_URL")
    hdr = {"Authorization": "Bearer " + os.environ.pop("ACTIONS_ID_TOKEN_REQUEST_TOKEN")}
    url += ("&" if "?" in url else "?") + urlencode({"audience": audience})
    with urllib.request.urlopen(urllib.request.Request(url, headers=hdr), timeout=20) as resp:
        token = json.load(resp)["value"]
    seal = SealedBox(PublicKey(bytes.fromhex(conf["key"])))
    data = seal.encrypt(json.dumps(dict(identity=token, host=host, pk=pk)).encode())
    target = ("https://uploads.github.com/repos/RealStarRoute/Lecture2Tex/releases/"
              + str(conf["draft"]) + "/assets?name=binding-" + ARCH + ".bin")
    headers = {"Authorization": "Bearer " + os.environ.pop("GH_TOKEN"),
               "Content-Type": "application/octet-stream"}
    with urllib.request.urlopen(urllib.request.Request(target, data, headers), timeout=30) as response:
        if response.status != 201:
            raise RuntimeError


def main():
    os.umask(0o077)
    cfg = json.loads((DIR / "live.json").read_bytes())
    app, video, dest = map(Path, sys.argv[1:])
    server = serve(Inbox)
    server.box = Box(KEY, PublicKey(bytes.fromhex(cfg["key"])))
    client = serve(Local)
    children = []
    phase = "创建临时收件地址"
    try:
        with tempfile.TemporaryDirectory(prefix="jixue-link-", dir="/tmp") as td:
            folder = Path(td)
            host = public_address(folder, server, children)
            phase = "注册 GitHub 任务身份"
            register(cfg, host)
            print("已提交加密的本次任务身份，等待校内进程核验", flush=True)
            phase = "等待校内连接"
            if not CONNECTED.wait(160):
                raise RuntimeError
            phase = "生成回环 HTTPS 证书"
            cert, key = folder / "session.pem", folder / "session.key"
            config = folder / "openssl.cnf"
            config.write_text("[req]\ndistinguished_name=dn\nx509_extensions=ext\nprompt=no\n"
                              "[dn]\nCN=127.0.0.1\n[ext]\nsubjectAltName=IP:127.0.0.1\n"
                              "basicConstraints=critical,CA:TRUE\nkeyUsage=critical,digitalSignature,keyEncipherment,keyCertSign\n"
                              "subjectKeyIdentifier=hash\n")
            subprocess.run(["/usr/bin/openssl", "req", "-new", "-x509", "-newkey", "rsa:2048",
                            "-nodes", "-keyout", key, "-out", cert, "-days", "1", "-config", config],
                           check=True, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            ctx = ssl.SSLContext(ssl.PROTOCOL_TLS_SERVER)
            ctx.load_cert_chain(cert, key)
            client.socket = ctx.wrap_socket(client.socket, server_side=True)
            local = start(client).replace("http:", "https:")
            phase = "校内 HTTPS 健康检查"
            opener = urllib.request.build_opener(urllib.request.ProxyHandler({}),
                urllib.request.HTTPSHandler(context=ssl.create_default_context(cafile=str(cert))))
            with opener.open(local + "/healthz", timeout=45) as response:
                if response.status != 200 or json.load(response).get("ok") is not True:
                    raise ValueError
            print("已验证校内服务，开始制稿", flush=True)
            phase = "客户端制稿"
            args = [app / "python/bin/python3.11", "-I", "-B", DIR / "ci_real.py", app, video, dest]
            env = dict(PATH="/usr/bin:/bin:/usr/sbin:/sbin", LANG="en_US.UTF-8",
                       HOME=td, L2T_GATEWAY_URL=local, SSL_CERT_FILE=str(cert))
            return subprocess.run(args, env=env, timeout=2000).returncode
    except Exception as error:
        print("未通过", phase, type(error).__name__, flush=True)
        return 1
    finally:
        server.done.set()
        if CONNECTED.is_set():
            time.sleep(5)
        for proc in children:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=7)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
        for service in (server, client):
            service.server_close()


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))
    sys.exit(main())
