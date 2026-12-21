"""独立 Mac 热更新通道。签名的资源层在用户目录生效，应用包始终只读。"""
import base64
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import stat
import subprocess
import tempfile
import zipfile

PREFIX = "/jixue-assets/v1/mac/"
OPENSSL = "/usr/bin/openssl"


def _read(url, cert, limit):
    import requests
    with requests.Session() as s:
        s.trust_env = False
        with s.get(url, verify=str(cert), timeout=(3, 8), stream=True, allow_redirects=False) as r:
            if r.status_code != 200:
                raise ValueError("更新服务暂不可用")
            buf = bytearray()
            for part in r.iter_content(65536):
                if len(buf)+len(part) > limit:
                    raise ValueError("更新文件过大")
                buf.extend(part)
            return bytes(buf)


def fingerprint(public):
    lines = Path(public).read_bytes().strip().splitlines()
    if lines[0] != b"-----BEGIN PUBLIC KEY-----" or lines[-1] != b"-----END PUBLIC KEY-----":
        raise ValueError("无效的更新公钥")
    return hashlib.sha256(base64.b64decode(b"".join(lines[1:-1]), validate=True)).hexdigest()


def _trusted_keys(key):
    """支持单公钥或双公钥（根公钥 update.pem + 协作者公钥 teammate_pub.pem）验签。"""
    if isinstance(key, (list, tuple, set)):
        paths = [Path(k) for k in key]
    else:
        p = Path(key)
        paths = [p]
        if p.name == "update.pem":
            sib = p.with_name("teammate_pub.pem")
            if sib.is_file():
                paths.append(sib)
    out = [p for p in paths if p.is_file()]
    if not out:
        raise FileNotFoundError(f"找不到更新验签公钥：{key}")
    return out


def check(raw, key):
    msg = json.loads(raw)
    sig = base64.b64decode(msg.pop("signature"), validate=True)
    payload = json.dumps(msg, sort_keys=True).encode()
    keys = _trusted_keys(key)
    with tempfile.TemporaryDirectory() as tmp:
        path = Path(tmp)/"sig"
        path.write_bytes(sig)
        verified = False
        last_err = None
        for pub in keys:
            try:
                subprocess.run(
                    [OPENSSL, "dgst", "-sha256", "-verify", str(pub), "-signature", str(path)],
                    input=payload, check=True, capture_output=True, timeout=5,
                )
                verified = True
                break
            except subprocess.CalledProcessError as exc:
                last_err = exc
        if not verified:
            raise last_err or ValueError("更新签名校验失败")
    if (msg["channel"] != "mac-1" or type(msg["version"]) is not int
            or not re.fullmatch("[a-f0-9]{64}", msg["sha256"])
            or not 0 < msg["size"] <= 32 << 20):
        raise ValueError("不兼容的更新清单")
    return msg


def stage(raw, home, key, base, cert):
    msg = check(raw, key)
    tag = str(msg["version"])
    dest = home/tag
    if dest.exists():
        if (dest/"manifest").read_bytes() != raw:
            raise ValueError("同版本热更新内容冲突")
        return dest
    with tempfile.TemporaryDirectory(dir=home) as tmp:
        blob = _read(base + msg["sha256"], cert, msg["size"])
        if len(blob) != msg["size"] or hashlib.sha256(blob).hexdigest() != msg["sha256"]:
            raise ValueError("校验失败")
        path = Path(tmp)/"package.zip"
        path.write_bytes(blob)
        tree = Path(tmp)/"tree"
        tree.mkdir()
        with zipfile.ZipFile(path) as z:
            if sum(i.file_size for i in z.infolist()) > 128 << 20:
                raise ValueError("解压大小异常")
            for i in z.infolist():
                name = PurePosixPath(i.filename)
                if (name.is_absolute() or ".." in name.parts or "\\" in i.filename
                        or stat.S_ISLNK(i.external_attr >> 16)
                        or name.parts[0] not in {"client", "steps", "online.json", "gateway_access.py",
                                                "tex-extra.zip", "scripts.zip"}):
                    raise ValueError("非法更新成员")
            z.extractall(tree)
        for rel in ("client/launch_client.py", "client/server.py", "client/worker.py",
                    "online.json", "scripts.zip", "client/app/l2t-edge.pem"):
            if not (tree/rel).is_file():
                raise ValueError("资源缺失")
        (tree/"manifest").write_bytes(raw)
        tree.rename(dest)
    return dest


def save(home, state):
    temp = home/"state.tmp"
    temp.write_text(json.dumps(state))
    temp.replace(home/"state.json")


def select(root, home, origin, log, *, bridge=None):
    import fcntl
    global _lock
    home.mkdir(mode=0o700, parents=True, exist_ok=True)
    _lock = (home/"lock").open("a+b")
    fcntl.flock(_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    key = root/"client/macos/update.pem"
    cert = root/"client/app/l2t-edge.pem"
    if bridge is not None:
        key = (key, root/"client/macos/teammate_pub.pem")
        bundled = bridge
    else:
        bundled = int((root/"mac_version").read_text())
    state = json.loads((home/"state.json").read_bytes()) if (home/"state.json").exists() else {}
    if "trial" in state:
        state["failed"] = state.pop("trial")
        save(home, state)
    active = max(state.get("good", 0), bundled)
    current = root
    if active > bundled:
        try:
            path = home/str(active)
            if check((path/"manifest").read_bytes(), key)["version"] == active:
                current = path
        except Exception as e:
            print("上次更新不可用", type(e).__name__, file=log)
    try:
        base = origin + PREFIX
        raw = _read(base + ("team.json" if bridge is not None else "latest.json"), cert, 8192)
        msg = check(raw, key)
        if bridge is not None and msg.get("team_key") != fingerprint(key[1]):
            raise ValueError("团队更新授权不匹配")
        version = msg["version"]
        if version > max(active, state.get("failed", 0)):
            candidate = stage(raw, home, key, base, cert)
            state["trial"] = version
            save(home, state)
            current = candidate
    except Exception as e:
        print("保留当前版本", type(e).__name__, file=log)
    return current


def select_team(root, bundled, log):
    """旧 .app 只接受原签名。先让入口版独立启动成功，再检查双公钥通道。"""
    state = json.loads((root.parent/"state.json").read_bytes())
    if state.get("good") != int(root.name):
        return root
    anchor = check((root/"manifest").read_bytes(), (bundled/"client/macos/update.pem",))
    if (anchor["version"] != int(root.name)
            or anchor.get("team_key") != fingerprint(root/"client/macos/teammate_pub.pem")
            or fingerprint(root/"client/macos/update.pem") != fingerprint(bundled/"client/macos/update.pem")):
        raise ValueError("团队入口与已授权版本不匹配")
    origin = (bundled/"mac_origin").read_text().strip()
    return select(root, root.parent/"team", origin, log, bridge=anchor["version"])


def confirm(root):
    home = root.parent
    if (root/"manifest").is_file():
        state = json.loads((home/"state.json").read_bytes())
        if str(state.get("trial")) == root.name:
            state["good"] = state.pop("trial")
            save(home, state)
