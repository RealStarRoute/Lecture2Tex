"""独立安装到校内发布机。仅把 GitHub 制品当作数据，绝不从制品中执行程序。"""
import argparse
import base64
import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys

if __package__:
    from deploy import mac_package as package, student_publisher as student
    from client.macos import mac_update
else:  # 发布机把这些经过审核的模块放在同一目录
    import mac_package as package
    import student_publisher as student
    import mac_update

HOME = Path(__file__).resolve().parent
REF = "git/ref/heads/main"
PUBLIC_KEY = "6adf2f1db33237f2589cb2672b5aa7c51b04eb27db1d3df84a27c7efc121bdd8"
TEAM_KEY = "de138dd724dca6f3796c5ebf550f84718366998166f7f17e8448bc30fcd5dbd1"
require, digest = package.require, package.digest


def download(get, sha, run):
    items = get(f"actions/runs/{run}/artifacts")["artifacts"]
    item, = [i for i in items if i["name"] == "student-mac-" + sha and not i["expired"]]
    raw = get(f"actions/artifacts/{item['id']}/zip", True)
    require(len(raw) <= 32 << 20 and "sha256:" + digest(raw) == item["digest"], "artifact digest")
    files = package.unpack(raw, 32 << 20)
    require(files.keys() == {"metadata.json", "sources.zip"}, "artifact layout")
    data = files["sources.zip"]
    require(json.loads(files["metadata.json"]) == dict(sha=sha, run=run, sha256=digest(data),
                                                      base=package.BASE), "artifact metadata")
    return data


def fetch(cfg, name, limit):
    return mac_update._read(cfg["gateway"] + mac_update.PREFIX + name, cfg["cert"], limit)


def latest(cfg):
    raw = fetch(cfg, "latest.json", 8192)
    msg = mac_update.check(raw, (cfg["public"],))
    if "team_key" not in msg:
        require(msg["version"] == 20008 and msg["sha256"] == package.BASE, "unknown legacy version")
        return raw, msg
    require(msg["version"] == 20010 and msg["team_key"] == TEAM_KEY, "unknown team authorization")
    team = fetch(cfg, "team.json", 8192)
    active = mac_update.check(team, (cfg["public"], cfg["team_public"]))
    require(active.get("team_key") == TEAM_KEY, "invalid team key")
    require(active["version"] > msg["version"] or raw == team, "invalid team version")
    return team, active


def baseline(cfg):
    data = fetch(cfg, package.BASE, 32 << 20)
    require(digest(data) == package.BASE, "base not available")
    return data


def check_key(cfg, team=False):
    require(mac_update.fingerprint(cfg["public"]) == PUBLIC_KEY and
            mac_update.fingerprint(cfg["team_public"]) == TEAM_KEY, "untrusted public keys")
    der = subprocess.run([cfg["openssl"], "pkey", "-passin", "pass:", "-in", cfg["key"],
                          "-pubout", "-outform", "DER"], stdin=subprocess.DEVNULL, capture_output=True,
                         check=True, timeout=10).stdout
    allowed = {PUBLIC_KEY, TEAM_KEY} if team else {PUBLIC_KEY}
    require(digest(der) in allowed, "wrong signing key")


def sign(cfg, msg, team=False):
    result = subprocess.run([cfg["openssl"], "dgst", "-sha256", "-passin", "pass:", "-sign", cfg["key"]],
                            input=json.dumps(msg, sort_keys=True).encode(), capture_output=True,
                            timeout=10, check=True)
    raw = json.dumps(dict(msg, signature=base64.b64encode(result.stdout).decode())).encode()
    keys = (cfg["public"], cfg["team_public"]) if team else (cfg["public"],)
    require(mac_update.check(raw, keys) == msg, "signature verification")
    return raw


def remote(cfg, operation, expected, sha256, data=b""):
    source = (HOME / "mac_store.py").read_text(encoding="utf8")
    command = shlex.join(["python3", "-c", source, cfg["directory"], operation, expected, sha256])
    subprocess.run([cfg["ssh"], "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
                    "-o", "ConnectTimeout=12", cfg["host"], command],
                   input=data, capture_output=True, timeout=120, check=True)


def verify_package(cfg, msg, data):
    require(msg["size"] == len(data) and fetch(cfg, msg["sha256"], msg["size"]) == data,
            "public package mismatch")


def current(get, sha, run):
    return student.successful(get, sha) == run and get(REF)["object"]["sha"] == sha


def release(cfg, get, state, preview=None):
    sha = get(REF)["object"]["sha"]
    require(re.fullmatch("[0-9a-f]{40}", sha), "invalid commit")
    previous = json.loads(state.read_bytes()) if state and state.is_file() else {}
    if previous.get("sha") == sha and not preview:
        return
    run = student.successful(get, sha)
    if not run:
        if preview:
            raise ValueError("CI not ready")
        logging.info("Waiting for successful CI %s", sha)
        return
    logging.info("Checking Mac artifact %s %s", run, sha)
    inputs = download(get, sha, run)
    old_raw, old = latest(cfg)
    require(old["version"] >= previous.get("version", 0), "channel moved backwards")
    team = "team_key" in old
    prefix = "team-" if team else ""
    data = package.assemble(baseline(cfg), inputs)
    sha256 = digest(data)
    msg = dict(channel="mac-1", version=max(20010, old["version"] + 1), size=len(data),
               sha256=sha256, commit=sha, run=run, base=package.BASE, team_key=TEAM_KEY)
    if preview:
        preview.mkdir(parents=True, exist_ok=False)
        (preview / "mac-update.zip").write_bytes(data)
        (preview / "manifest.unsigned.json").write_bytes(json.dumps(msg, sort_keys=True).encode())
        print("Unsigned preview", sha, run, sha256, "live", old["version"])
        return

    if sha256 == old["sha256"]:
        # 包已上线但上次回读断线，或本次提交没有改变 Mac 文件。
        verify_package(cfg, old, data)
        msg = old
    else:
        require(old["sha256"] == package.BASE or old.get("base") == package.BASE,
                "manual release needs review")
        check_key(cfg, team)
        if not current(get, sha, run):
            logging.info("Superseded before signing %s", sha)
            return
        signed = sign(cfg, msg, team)
        expected = digest(old_raw)
        logging.info("Uploading %s %s", msg["version"], sha)
        remote(cfg, prefix + "upload", expected, sha256, data)
        verify_package(cfg, msg, data)
        if not current(get, sha, run):
            logging.info("Superseded before switch %s", sha)
            return
        remote(cfg, prefix + "switch", expected, sha256, signed)
        raw, actual = latest(cfg)
        require(raw == signed and actual == msg, "gateway manifest mismatch")
        verify_package(cfg, actual, data)
    pending = state.with_suffix(".tmp")
    pending.write_text(json.dumps(dict(sha=sha, run=run, version=msg["version"], sha256=sha256)))
    pending.replace(state)
    logging.info("Verified Mac %s %s", msg["version"], sha)


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--check", action="store_true", help="read-only station preflight")
    mode.add_argument("--preview", type=Path, help="download successful main job, build without signing")
    args = parser.parse_args()
    phase = "settings"
    try:
        if args.preview:
            root = HOME.parent / "client"
            cfg = dict(git="git", gateway="https://10.129.246.27", openssl=shutil.which("openssl"),
                       public=root / "macos/update.pem", team_public=root / "macos/teammate_pub.pem",
                       cert=root / "app/l2t-edge.pem")
        else:
            logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                                handlers=[RotatingFileHandler(HOME / "release.log", maxBytes=500000, backupCount=2)])
            cfg = json.loads((HOME / "settings.json").read_text(encoding="utf-8-sig"))
            cfg.update(public=HOME / "update.pem", team_public=HOME / "teammate_pub.pem", cert=HOME / "edge.pem")
            require(re.fullmatch(r"[a-zA-Z0-9][\w.@-]*", cfg["host"]), "invalid host")
        require(re.fullmatch(r"https://[a-zA-Z0-9.-]+(:\d+)?", cfg["gateway"]), "invalid gateway")
        mac_update.OPENSSL = cfg["openssl"]
        phase = "GitHub credentials"
        get = student.github(cfg)
        if args.check:
            phase = "GitHub main / CI read access"
            student.successful(get, get(REF)["object"]["sha"])
            phase = "HTTPS / signed channel / base"
            raw, msg = latest(cfg)
            baseline(cfg)
            team = "team_key" in msg
            phase = "Mac signing key" if team else "Original signing key required for 20010"
            check_key(cfg, team)
            phase = "SSH / Mac directory"
            remote(cfg, "team-probe" if team else "probe", digest(raw), msg["sha256"])
            print("Mac preflight OK. Live version", msg["version"])
        else:
            phase = "Mac release"
            release(cfg, get, HOME / "published.json", args.preview)
    except Exception as exc:
        # 不能记录私钥路径、GitHub 签名下载地址、SSH 命令、响应正文或配置内容。
        import traceback
        lines = [f.lineno for f in traceback.extract_tb(exc.__traceback__) if f.filename == __file__]
        logging.error("%s failed (%s, lines %s)", phase, type(exc).__name__, lines)
        if args.check or args.preview:
            print(phase, "failed:", type(exc).__name__, "lines", lines, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
