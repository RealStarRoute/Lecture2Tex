"""Run read-only on the campus gateway. Emit only public release metadata."""
import hashlib
import io
import json
from pathlib import Path
import plistlib
import re
import urllib.request
import zipfile

ASSETS = Path("/srv/jixue-assets/v1")
SITE = Path("/srv/jixue-site")
API = "http://127.0.0.1:18323/api/v1/client/"
WIN = r"[0-9]{4}\.[0-9]{2}\.[0-9]{2}\.[0-9]{4}(?:\.[0-9]+)?"
MAC = r"[0-9]+\.[0-9]+\.[0-9]+"


def record(version, data, manifest=None):
    result = dict(version=version, size=len(data), sha256=hashlib.sha256(data).hexdigest())
    if not data or (manifest and any(result[k] != manifest.get(k) for k in result)):
        raise ValueError("package does not match manifest")
    return result


def win_installer(data):
    # Online.cs embeds client.zip alongside boot.zip and desktop.zip.
    for end in reversed(list(re.finditer(b"PK\x05\x06", data))):
        try:
            with zipfile.ZipFile(io.BytesIO(data[:end.start() + 22])) as archive:
                version = archive.read("app_version.txt").decode().strip()
        except (KeyError, zipfile.BadZipFile):
            continue
        if re.fullmatch(WIN, version):
            return record(version, data)
    raise ValueError("missing embedded Windows version")


def mac_installer(folder):
    choices = {}
    for path in folder.glob("Jixue-macOS-*.zip"):
        match = re.fullmatch(r"Jixue-macOS-(" + MAC + r")\.zip", path.name)
        if match:
            choices[tuple(map(int, match[1].split(".")))] = (match[1], path)
    version, path = choices[max(choices)]
    data = path.read_bytes()
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        name, = [n for n in archive.namelist() if re.fullmatch(r"[^/]+\.app/Contents/Info.plist", n)]
        if plistlib.loads(archive.read(name))["CFBundleShortVersionString"] != version:
            raise ValueError("Mac bundle version mismatch")
    return record(version, data)


def mac_release(folder):
    entry = json.loads((folder / "latest.json").read_bytes())
    team = folder / "team.json"
    if entry.get("team_key") and team.exists():
        other = json.loads(team.read_bytes())
        if other["team_key"] != entry["team_key"] or other["base"] != entry["base"]:
            raise ValueError("inconsistent Mac update channels")
        if other["version"] > entry["version"]:
            entry = other
    if (type(entry["version"]) is not int or entry["version"] <= 0
            or not re.fullmatch("[a-f0-9]{64}", entry["sha256"])):
        raise ValueError("invalid Mac update")
    return record(entry["version"], (folder / entry["sha256"]).read_bytes(), entry)


def collect():
    op = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with op.open(API + "latest", timeout=10) as r:
        win = json.load(r)
    version = win["version"]
    if not re.fullmatch(WIN, version):
        raise ValueError("invalid Windows version")
    with op.open(API + "packages/" + version + ".zip", timeout=25) as r:
        package = record(version, r.read(), win)
    return {
        "win": {"installer": win_installer((ASSETS / "Jixue-latest.exe").read_bytes()), "update": package},
        "mac": {"installer": mac_installer(SITE), "update": mac_release(ASSETS / "mac")},
    }


if __name__ == "__main__":
    print(json.dumps(collect()))
