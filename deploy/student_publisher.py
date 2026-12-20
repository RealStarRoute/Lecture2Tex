"""Installed separately on the Windows release station. Never executes downloaded code."""
import hashlib
import io
import json
import logging
from logging.handlers import RotatingFileHandler
import os
from pathlib import Path
import re
import shlex
import shutil
import subprocess
import sys
import tempfile
import traceback
import zipfile

import requests

HOME = Path(__file__).resolve().parent
REPO = "RealStarRoute/Lecture2Tex"
DESKTOP = "5c656a3c212db76d2c0dd7c9afde45dab476549f2eb1219b0b457ff6e06a84ae"
REMOTE = """
import fcntl, hashlib, json, sys, urllib.request
version, digest, sha = sys.argv[1:]
data = sys.stdin.buffer.read()
if hashlib.sha256(data).hexdigest() != digest:
    sys.exit(2)
lock = open('/run/jixue-release.lock', 'a')
fcntl.flock(lock, fcntl.LOCK_EX)
op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
url = 'http://127.0.0.1:8780/api/v1/client/'
latest = json.load(op.open(url+'latest', timeout=10))
if latest['version'] == version:
    sys.exit(0 if latest['sha256'] == digest else 3)
if tuple(map(int,latest['version'].split('.'))) >= tuple(map(int,version.split('.'))):
    sys.exit(4)
token = next(x.split('=',1)[1].strip().strip(chr(34)).strip(chr(39)) for x in open('/home/ubuntu/hub.env') if x.startswith('HUB_ADMIN_TOKEN='))
req = urllib.request.Request(url+'packages/'+version+'.zip', data=data, method='PUT', headers={
    'Authorization':'Bearer '+token, 'Content-Type':'application/zip', 'X-Content-SHA256':digest,
    'X-Min-Launcher':'2', 'X-Release-Notes':'main '+sha})
op.open(req, timeout=60).close()
"""


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def github(cfg):
    session = requests.Session()
    session.trust_env = False
    result = subprocess.run([cfg["git"], "credential", "fill"], capture_output=True,
                            input=f"protocol=https\nhost=github.com\npath={REPO}\n\n".encode(),
                            env={**os.environ, "GIT_TERMINAL_PROMPT": "0", "GCM_INTERACTIVE": "never"},
                            check=True, timeout=25)
    token = dict(x.split("=", 1) for x in result.stdout.decode().splitlines() if "=" in x)["password"]
    session.headers["Authorization"] = "Bearer " + token

    def get(path, binary=False):
        response = session.get(f"https://api.github.com/repos/{REPO}/{path}", timeout=(12, 60))
        response.raise_for_status()
        return response.content if binary else response.json()
    return get


def successful(get, sha):
    runs = get("actions/workflows/ci.yml/runs?event=push&branch=main&head_sha=" + sha)["workflow_runs"]
    run = max((r for r in runs if r["head_sha"] == sha and r["event"] == "push"
               and r["head_branch"] == "main" and r["head_repository"]["full_name"] == REPO),
              key=lambda r: r["id"], default=None)
    if run and run["status"] == "completed" and run["conclusion"] == "success":
        return run["id"]


def download(get, sha, run, folder):
    items = get(f"actions/runs/{run}/artifacts")["artifacts"]
    item, = [i for i in items if i["name"] == "student-" + sha and not i["expired"]]
    blob = get(f"actions/artifacts/{item['id']}/zip", True)
    require("sha256:" + digest(blob) == item["digest"], "artifact digest")
    names = {"metadata.json", "client.zip", "boot.zip", "Online.cs"}
    with zipfile.ZipFile(io.BytesIO(blob)) as archive:
        require(sorted(archive.namelist()) == sorted(names) and
                sum(i.file_size for i in archive.infolist()) < 64 << 20, "unexpected artifact")
        for name in names:
            (folder / name).write_bytes(archive.read(name))
    m = json.loads((folder / "metadata.json").read_bytes())
    require(m["sha"] == sha and re.fullmatch(r"\d{4}\.\d\d\.\d\d\.\d{4}\." + str(run), m["version"]), "wrong run")
    data = (folder / "client.zip").read_bytes()
    require(digest(data) == m["sha256"], "client digest")
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        require(z.read("app_version.txt").decode().strip() == m["version"] and z.testzip() is None, "invalid client")
        require(z.read("client/app/l2t-edge.pem").replace(b"\r\n", b"\n") ==
                (HOME / "edge.pem").read_bytes().replace(b"\r\n", b"\n"), "gateway certificate changed")
    return m, data


def compile_exe(folder):
    desktop = HOME / "desktop.zip"
    require(digest(desktop.read_bytes()) == DESKTOP, "wrong desktop runtime")
    csc = Path(os.environ["WINDIR"]) / "Microsoft.NET/Framework64/v4.0.30319/csc.exe"
    exe = folder / "student.exe"
    subprocess.run([csc, "/nologo", "/target:winexe", "/platform:x64", "/codepage:65001",
                    "/r:System.IO.Compression.dll", "/r:System.IO.Compression.FileSystem.dll",
                    "/resource:boot.zip,boot", f"/resource:{desktop},desktop", "/resource:client.zip,client",
                    "/out:student.exe", "Online.cs"], cwd=folder, check=True, capture_output=True, timeout=90)
    raw = exe.read_bytes()
    for resource in [desktop, folder / "client.zip", folder / "boot.zip"]:
        require(resource.read_bytes() in raw, "missing resource")
    return exe


def publish(cfg, m, data):
    command = "sudo -n python3 -c " + shlex.quote(REMOTE) + " " + shlex.join([m["version"], m["sha256"], m["sha"]])
    subprocess.run([cfg["ssh"], "-o", "BatchMode=yes", "-o", "StrictHostKeyChecking=yes",
                    "-o", "ConnectTimeout=12", cfg["host"], command],
                   input=data, capture_output=True, check=True, timeout=100)
    edge = requests.Session()
    edge.trust_env = False
    edge.verify = str(HOME / "edge.pem")
    url = cfg["gateway"] + "/api/v1/client/"
    response = edge.get(url + "latest", timeout=15)
    response.raise_for_status()
    latest = response.json()
    require(latest["version"] == m["version"] and latest["sha256"] == m["sha256"]
            and latest["size"] == len(data), "gateway manifest")
    response = edge.get(url + "packages/" + m["version"] + ".zip", timeout=60)
    response.raise_for_status()
    require(response.content == data, "gateway download")


def main():
    cfg = json.loads((HOME / "settings.json").read_text(encoding="utf-8-sig"))
    get = github(cfg)
    state = HOME / "published.json"
    ref = "git/ref/heads/main"
    sha = get(ref)["object"]["sha"]
    if state.exists() and json.loads(state.read_bytes())["sha"] == sha:
        return
    run = successful(get, sha)
    if not run:
        logging.info("Waiting for successful CI %s", sha)
        return
    logging.info("Downloading run %s %s", run, sha)
    target = Path(cfg["output"])
    target.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=HOME) as tmp:
        folder = Path(tmp)
        m, data = download(get, sha, run, folder)
        exe = compile_exe(folder)
        if successful(get, sha) != run or get(ref)["object"]["sha"] != sha:
            logging.info("Superseded %s", sha)
            return
        logging.info("Publishing %s", m["version"])
        publish(cfg, m, data)
        pending = target.with_suffix(".exe.pending")
        shutil.copyfile(exe, pending)
        pending.replace(target)
        m["exe_sha256"] = digest(target.read_bytes())
        state.with_suffix(".tmp").write_text(json.dumps(m, indent=2))
        state.with_suffix(".tmp").replace(state)
        logging.info("Verified %s %s", m["version"], sha)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[RotatingFileHandler(HOME / "release.log", maxBytes=500000, backupCount=2)])
    try:
        main()
    except Exception as exc:
        # Never log signed artifact URLs, credentials, response bodies or command lines.
        logging.error("%s line=%s status=%s", type(exc).__name__, [f.lineno for f in traceback.extract_tb(exc.__traceback__) if f.filename == __file__],
                      getattr(exc, "returncode", getattr(getattr(exc, "response", None), "status_code", "")))
        sys.exit(1)
