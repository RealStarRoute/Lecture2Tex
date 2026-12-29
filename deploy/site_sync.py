"""Mirror the four release records from the gateway to both static sites."""
from datetime import datetime, timezone
import json
import logging
from logging.handlers import RotatingFileHandler
from pathlib import Path
import shlex
import subprocess
import sys

HOME = Path(__file__).resolve().parent

WRITE = """
import fcntl, json, os, re, sys, tempfile
from pathlib import Path
dest = Path('/srv/jixue-site/releases.json')
doc = json.load(sys.stdin)
with open(dest.parent.parent / '.jixue-site-sync.lock' if os.geteuid()==0 else
          Path.home() / '.jixue-site-sync.lock', 'a') as lock:
    fcntl.flock(lock, fcntl.LOCK_EX)
    if dest.exists():
        old = json.loads(dest.read_bytes())
        for key in ('win','mac'):
            def number(item):
                return tuple(map(int, str(item[key]['update']['version']).split('.')))
            if number(old) > number(doc):
                raise ValueError('refusing stale update')
    if sys.argv[1] == "gateway":
        version = doc["mac"]["installer"]["version"]
        if not re.fullmatch(r"[0-9]+[.][0-9]+[.][0-9]+", version):
            raise ValueError("invalid installer version")
        target = "Jixue-macOS-" + version + ".zip"
        link = dest.parent / "Jixue-macOS-latest.zip"
        if not (dest.parent / target).is_file():
            raise FileNotFoundError(target)
        if not link.is_symlink() or str(link.readlink()) != target:
            if link.exists() and not link.is_symlink():
                raise FileExistsError(link)
            with tempfile.TemporaryDirectory(dir=dest.parent) as stage:
                tmp_link = Path(stage) / "installer"
                tmp_link.symlink_to(target)
                os.replace(tmp_link, link)
    if dest.exists() and all(old.get(k) == doc[k] for k in ('win','mac')):
        print('unchanged')
        sys.exit()
    tmp = tempfile.NamedTemporaryFile(dir=dest.parent, delete=False)
    try:
        with tmp:
            tmp.write(json.dumps(doc, indent=2).encode() + b'\\n')
        os.chmod(tmp.name, 0o644)
        os.replace(tmp.name, dest)
    finally:
        Path(tmp.name).unlink(missing_ok=True)
    if json.loads(dest.read_bytes()) != doc:
        raise ValueError('readback failed')
    print('updated')
"""


def remote(settings, host, command, data):
    return subprocess.run(
        [settings["ssh"], "-oBatchMode=yes", "-oStrictHostKeyChecking=yes",
         "-oConnectTimeout=8", "--", settings[host], command],
        input=data, capture_output=True, check=True, timeout=65
    ).stdout.decode().strip()


def sync(settings, check=False):
    source = (HOME / "site_collect.py").read_bytes()
    doc = json.loads(remote(settings, "gateway", "python3 -", source))
    for key in ("win", "mac"):
        for kind in ("installer", "update"):
            if set(doc[key][kind]) != {"version", "size", "sha256"}:
                raise ValueError("unexpected release fields")
    doc = {key: {kind: doc[key][kind] for kind in ("installer", "update")} for key in ("win", "mac")}
    if check:
        print(json.dumps(doc, indent=2))
        return
    doc["changedAt"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    for host in ("gateway", "website"):
        status = remote(settings, host, "python3 -c " + shlex.quote(WRITE) + " " + host, json.dumps(doc).encode())
        if status != "unchanged":
            logging.info("%s %s win=%s mac=%s", host, status,
                         doc["win"]["update"]["version"], doc["mac"]["update"]["version"])


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s",
                        handlers=[RotatingFileHandler(HOME / "sync.log", maxBytes=262144, backupCount=2)])
    try:
        sync(json.loads((HOME / "settings.json").read_text(encoding="utf-8-sig")), "--check" in sys.argv)
    except Exception as exc:
        logging.error("sync failed: %s %s", type(exc).__name__,
                      (getattr(exc, "stderr", None) or b"").decode(errors="replace")[-350:])
        raise
