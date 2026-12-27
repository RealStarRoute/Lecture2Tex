"""Build launcher inputs and a verified update from a clean checkout."""
import ast
import datetime as dt
import hashlib
import json
import os
from pathlib import Path
import re
import runpy
import subprocess
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SERVER = {"dsh_worker_server.py", "asr_gateway.py", "filetrans_api.py", "dsh_gateway.py"}
PRIVATE = re.compile(rb"10\.129\.80\.196|sk-[\w-]{24,}|l2t_a_[\w-]{16,}|BEGIN .*PRIVATE KEY-----")


def check_step_imports(entries):
    """两端共用的生成代码不允许缺少同目录的直接依赖。未跟踪文件只报错，不自动入包。"""
    missing = []
    for name, path in sorted(entries.items()):
        if not name.startswith("steps/") or path.suffix != ".py":
            continue
        for node in ast.parse(path.read_bytes(), filename=name).body:
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module and node.level <= 1:
                modules = [node.module]
            else:
                continue
            for module in modules:
                sibling = path.with_name(module.split(".")[0] + ".py")
                required = Path(name).with_name(sibling.name).as_posix()
                if required not in entries and sibling.is_file():
                    missing.append(f"{name} 缺少 {required}")
    if missing:
        raise ValueError("生成模块依赖不完整：" + "、".join(missing))


def files():
    names = set((HERE / "release_files.txt").read_text().splitlines())
    tracked = subprocess.check_output(
        ["git", "ls-files", "-z", "steps", "client/app", "client/web"], cwd=ROOT
    ).decode().split("\0")
    for name in tracked:
        path = Path(name)
        if path.name in SERVER or any(p.startswith("test") for p in path.parts):
            continue
        if path.suffix in {".py", ".html", ".css", ".js"} or (
            name.startswith("client/web/") and path.suffix in {".svg", ".woff2", ".bcmap", ".pfb", ".ttf"}
        ):
            names.add(name)
    entries = {name: ROOT / name for name in names}
    check_step_imports(entries)
    return entries


def pack(path, entries):
    with zipfile.ZipFile(path, "w") as archive:
        for name, src in sorted(entries.items()):
            if isinstance(src, Path):
                if src.is_symlink() or not src.resolve().is_relative_to(ROOT):
                    raise ValueError(name)
                data = src.read_bytes()
            else:
                data = src
            if PRIVATE.search(data):
                raise ValueError("private configuration in " + name)
            archive.writestr(zipfile.ZipInfo(name), data, zipfile.ZIP_DEFLATED)


def build(out, created, run_id, sha):
    stamp = dt.datetime.fromisoformat(created.replace("Z", "+00:00"))
    version = stamp.astimezone(dt.timezone(dt.timedelta(hours=8))).strftime("%Y.%m.%d.%H%M") + "." + str(int(run_id))
    out.mkdir(parents=True, exist_ok=True)
    pack(out / "client.zip", {
        **files(), "verify.py": HERE / "verify.py", "online_start.py": HERE / "online_start.py",
        "assets.json": HERE / "release_assets.json", "app_version.txt": (version + "\n").encode(),
    })
    pack(out / "boot.zip", {"update_boot.py": HERE / "update_boot.py", "recovery.py": ROOT / "client/app/updater.py"})
    (out / "Online.cs").write_bytes((HERE / "Online.cs").read_bytes())
    runpy.run_path(str(ROOT / "client/app/updater.py"))["_validate_zip"](out / "client.zip")
    digest = hashlib.sha256((out / "client.zip").read_bytes()).hexdigest()
    (out / "metadata.json").write_text(json.dumps(dict(version=version, sha=sha, sha256=digest)))
    print(version, sha, digest)


if __name__ == "__main__":
    build(ROOT / "dist/release", os.environ["RUN_CREATED"], os.environ["GITHUB_RUN_ID"], os.environ["GITHUB_SHA"])
