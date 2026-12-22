"""从指定 Git 提交生成记学客户端更新包，仅需 Git 和 Python 标准库。

python client/windows/build_update.py --ref HEAD --assets /path/assets.json \
    --version 2026.12.16.2 --out /path/client.zip
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "client"))
from app import updater  # noqa: E402
from windows.ci_package import SERVER  # noqa: E402

# 同 build.py 的 app()，不依赖旧版 app.zip，也不包含固定的 desktop 引导器。
APP_FILES = {
    "gateway_access.py", "pipeline_dag.py", "run_pipeline.py", "lecture2tex.json",
    "client/server.py", "client/launch_client.py", "client/worker.py", "client/setup_client.py",
}
RENAME = {
    "client/windows/verify.py": "verify.py",
    "client/windows/online_start.py": "online_start.py",
}
REQUIRED = APP_FILES | set(RENAME.values()) | {
    "client/app/ondemand.py", "client/app/student_storage.py", "client/app/updater.py",
    "client/app/config.py", "client/app/l2t-edge.pem", "client/web/index.html",
    "steps/06b_content_review/review_policy.py",
}
# 与 build.py 和 build_online.py 的私密配置检测保持一致。
PRIVATE = re.compile(rb"10\.129\.80\.196|sk-[\w-]{24,}|l2t_a_[\w-]{16,}|BEGIN .*PRIVATE KEY-----")
ASSET_NAMES = {"runtime", "models", "media", "tex"}
CURRENT_ASSETS = ASSET_NAMES | {"vision", "cpu", "board_cpu_2025_4"}
MAX_PACKAGE = 80 * 1024 * 1024  # cloud_hub 的上传上限


def _app_name(name: str, manifest: set[str] | None = None) -> str | None:
    if name in RENAME:
        return RENAME[name]
    if name in APP_FILES:
        return name
    if not name.startswith(("client/app/", "client/web/", "steps/", "eval/")):
        return None
    path = PurePosixPath(name.lower())
    if (path.name in SERVER or any(part.startswith("test") for part in path.parts)
            or path.suffix in {".sh", ".dot"} or "api_config" in name.lower()
            or path.name.endswith(".example.json")):
        return None
    # 即使误提交了本机配置、缓存或密钥文件，也不能进入学生端。
    if (any(p.startswith(".") or p in {"__pycache__", "data", "uploads", "outputs"} for p in path.parts)
            or path.name in {"config.json", "credentials.json", "secrets.json", "token.json"}
            or path.suffix in {".env", ".key", ".pfx", ".p12", ".sqlite", ".sqlite3", ".db", ".pyc", ".pyo"}
            or (path.suffix == ".pem" and name != "client/app/l2t-edge.pem")):
        raise ValueError(f"禁止打包本地配置或私密文件：{name}")
    if manifest is None:
        # 没有 release_files.txt 的历史版本仍按旧布局选取文件。
        return None if path.suffix == ".md" and "/prompts/" not in name else name
    if name in manifest:
        return name
    if name.startswith(("client/app/", "client/web/", "steps/")) and path.suffix in {".py", ".html", ".css", ".js"}:
        return name
    if name.startswith("client/web/") and path.suffix in {".svg", ".woff2", ".bcmap", ".pfb", ".ttf"}:
        return name
    return None


def _committed_files(repo: Path, ref: str) -> tuple[str, dict[str, bytes]]:
    def git(*args: str, data: bytes = b"") -> bytes:
        return subprocess.check_output(["git", "--no-replace-objects", *args], cwd=repo, input=data)

    commit = git("rev-parse", "--verify", "--end-of-options", f"{ref}^{{commit}}").decode().strip()
    blobs = {}
    seen = set()
    tree = git("ls-tree", "-rz", commit).split(b"\0")
    manifest = None
    if any(row.endswith(b"\tclient/windows/release_files.txt") for row in tree):
        manifest = set(git("show", commit + ":client/windows/release_files.txt").decode().splitlines())
    for row in tree:
        if not row:
            continue
        meta, path = row.split(b"\t", 1)
        mode, kind, oid = meta.split()
        name = _app_name(path.decode("utf-8"), manifest)
        if name is None:
            continue
        if kind != b"blob" or mode not in {b"100644", b"100755"}:
            raise ValueError(f"更新包仅允许普通文件：{name}")
        if (name.casefold() in seen or "\\" in name or ":" in name
                or any(part.endswith((" ", ".")) for part in name.split("/"))):
            raise ValueError(f"Windows 路径冲突或无效：{name}")
        seen.add(name.casefold())
        blobs[name] = oid
    missing = (REQUIRED | (manifest or set())) - blobs.keys()
    if missing:
        raise ValueError("该提交缺少必要文件：" + ", ".join(sorted(missing)))

    # 批量按对象 ID 读取原始内容，工作区、暂存区和 Git 导出过滤器均不参与。
    reader = io.BytesIO(git("cat-file", "--batch", data=b"".join(oid + b"\n" for oid in blobs.values())))
    files = {}
    for name, oid in blobs.items():
        actual, kind, size = reader.readline().split()
        content = reader.read(int(size))
        if actual != oid or kind != b"blob" or len(content) != int(size) or reader.read(1) != b"\n":
            raise ValueError(f"Git 对象读取失败：{name}")
        if name in REQUIRED and not content.strip():
            raise ValueError(f"必要文件为空：{name}")
        files[name] = content
    return commit, files


def _assets(path: Path, *, release: bytes | None = None) -> bytes:
    # 旧版的四项 assets 不能直接用于依赖 vision 分片的新版无显卡路径。
    doc = json.loads(path.read_bytes())
    if not isinstance(doc, dict) or set(doc) not in (ASSET_NAMES, CURRENT_ASSETS):
        raise ValueError("assets.json 的组件清单不完整或包含未知项")
    if release is not None and set(doc) == ASSET_NAMES:
        current = json.loads(release)
        if any(current.get(key) != value for key, value in doc.items()):
            raise ValueError("assets.json 与该提交的组件版本不匹配")
        doc = current
    if release is not None and set(doc) != CURRENT_ASSETS:
        raise ValueError("assets.json 缺少 CPU 或视觉组件")
    for name, spec in doc.items():
        fields = {"size", "unpack", "sha256"}
        if name == "vision":
            fields.update({"offset", "total"})
        if (not isinstance(spec, dict) or set(spec) != fields
                or any(type(spec[k]) is not int or spec[k] <= 0 for k in fields - {"sha256"})
                or not isinstance(spec["sha256"], str) or not re.fullmatch("[a-f0-9]{64}", spec["sha256"])):
            raise ValueError(f"assets.json 的 {name} 字段无效")
    if "vision" in doc:
        part = doc["vision"]
        if part["offset"] + part["size"] != part["total"] or part["total"] != doc["models"]["size"]:
            raise ValueError("assets.json 的视觉分片与模型包长度不匹配")
    if release is not None and doc == json.loads(release):
        return release
    return (json.dumps(doc, sort_keys=True, indent=2) + "\n").encode("ascii")


def build_update(*, ref: str, assets: Path, version: str, out: Path, repo: Path = ROOT) -> str:
    """校验通过后原子替换输出文件，返回实际构建的提交 ID。"""
    if not re.fullmatch(r"[0-9A-Za-z][0-9A-Za-z._-]{0,47}", version) or ".." in version:
        raise ValueError("更新版本号无效")
    if out.suffix.lower() != ".zip" or assets.resolve() == out.resolve():
        raise ValueError("--out 需要指向独立的 ZIP 文件")
    commit, files = _committed_files(repo, ref)
    # 与 CI 读取同一提交的清单，不能用本地其他版本的视觉分片。
    asset_file = "client/windows/release_assets.json"
    git = ["git", "--no-replace-objects"]
    release = None
    if subprocess.check_output(git + ["ls-tree", commit, "--", asset_file], cwd=repo):
        release = subprocess.check_output(git + ["show", commit + ":" + asset_file], cwd=repo)
    files["assets.json"] = _assets(assets, release=release)
    files["app_version.txt"] = (version + "\n").encode("ascii")
    for name, data in files.items():
        if PRIVATE.search(data):
            raise ValueError(f"疑似私密配置：{name}")

    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        candidate = Path(tmp) / "client.zip"
        with zipfile.ZipFile(candidate, "w") as archive:
            for name, content in sorted(files.items()):
                info = zipfile.ZipInfo(name)  # 固定时间 1980-01-01，不依赖工作区时间戳。
                info.create_system = 3
                info.external_attr = 0o100644 << 16
                archive.writestr(info, content, compress_type=zipfile.ZIP_DEFLATED, compresslevel=6)
        if candidate.stat().st_size > MAX_PACKAGE:
            raise ValueError("更新包超过 cloud_hub 的 80 MiB 上限")
        if updater._validate_zip(candidate) != sorted(files):
            raise ValueError("客户端校验后的文件清单不一致")
        os.replace(candidate, out)
    return commit


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="从固定 Git 提交生成记学 client.zip，不发布到服务器")
    ap.add_argument("--ref", required=True, help="Git 提交、分支或标签")
    ap.add_argument("--assets", type=Path, required=True, help="已验收的 assets.json")
    ap.add_argument("--version", required=True, help="与发布版本完全一致，如 2026.12.16.2")
    ap.add_argument("--out", type=Path, required=True, help="输出 ZIP 路径")
    args = ap.parse_args(argv)
    try:
        commit = build_update(**vars(args))
    except (OSError, ValueError, subprocess.CalledProcessError, zipfile.BadZipFile) as exc:
        ap.error(str(exc))
    print(f"commit={commit} version={args.version} out={args.out} size={args.out.stat().st_size} "
          f"sha256={hashlib.sha256(args.out.read_bytes()).hexdigest()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
