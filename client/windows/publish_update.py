# -*- coding: utf-8 -*-
"""一键打包并发布客户端热更新包到 cloud_hub（支持复用已有 client.zip 或自动 --app-only 构建）。

示例：
    python client/windows/publish_update.py \
        --offline D:\\CS230\\Jixue-release \
        --out D:\\CS230\\Jixue-online \
        --version 2026.12.14.1 \
        --hub https://<你的网关域名> \
        --token <HUB_ADMIN_TOKEN> \
        --notes "修复若干问题，优化课堂实录体验"
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import os
import subprocess
import sys
import urllib.parse
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(256 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def publish_zip(
    zip_path: Path,
    *,
    version: str,
    hub_url: str,
    admin_token: str,
    min_launcher: int = 2,
    notes: str = "",
    verify: str | bool = True,
) -> dict:
    import requests

    if not zip_path.is_file():
        raise FileNotFoundError(f"找不到更新包：{zip_path}")
    sha = _sha256_file(zip_path)
    size = zip_path.stat().st_size
    endpoint = f"{hub_url.rstrip('/')}/api/v1/client/packages/{urllib.parse.quote(version)}.zip"
    headers = {
        "Authorization": f"Bearer {admin_token}",
        "Content-Type": "application/zip",
        "Content-Length": str(size),
        "X-Content-SHA256": sha,
        "X-Min-Launcher": str(max(1, int(min_launcher))),
        "X-Release-Notes": urllib.parse.quote(notes or ""),
    }
    with requests.Session() as sess:
        sess.trust_env = False
        with zip_path.open("rb") as fh:
            r = sess.put(endpoint, data=fh, headers=headers, timeout=(15, 120), verify=verify)
        r.raise_for_status()
        return r.json()


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="打包并发布记学客户端热更新到 cloud_hub")
    ap.add_argument("--zip", type=Path, default=None, help="直接上传已构建好的 client.zip（跳过打包）")
    ap.add_argument("--offline", type=Path, default=None, help="离线包目录（用于自动调用 build_online.py --app-only）")
    ap.add_argument("--out", type=Path, default=None, help="在线包输出目录")
    ap.add_argument("--version", default="", help="发布版本号（默认 YYYY.MM.DD.HHMM）")
    ap.add_argument("--min-launcher", type=int, default=2, help="最低启动器版本（仅改动 Online.cs/desktop.zip 时递增）")
    ap.add_argument("--notes", default="", help="本次更新说明")
    ap.add_argument("--hub", default=os.environ.get("LECTURE_HUB_URL", ""), help="cloud_hub 根地址（如 https://... 或 http://...:8780）")
    ap.add_argument("--token", default=os.environ.get("HUB_ADMIN_TOKEN", ""), help="管理员发布令牌（或设环境变量 HUB_ADMIN_TOKEN）")
    ap.add_argument("--cert", default="", help="可选自签证书路径（默认自动匹配内置网关证书）")
    args = ap.parse_args(argv)

    version = args.version.strip() or datetime.datetime.now().strftime("%Y.%m.%d.%H%M")
    if not args.hub.strip():
        ap.error("请通过 --hub 或环境变量 LECTURE_HUB_URL 指定 cloud_hub 地址")
    if not args.token.strip():
        ap.error("请通过 --token 或环境变量 HUB_ADMIN_TOKEN 指定管理员发布令牌")

    zip_path = args.zip
    if zip_path is None:
        if not args.offline or not args.out:
            ap.error("未提供 --zip 时必须指定 --offline 和 --out")
        cmd = [
            sys.executable, str(HERE / "build_online.py"),
            str(args.offline), str(args.out),
            "--app-only", "--version", version,
        ]
        print("打包 client.zip:", " ".join(cmd), flush=True)
        subprocess.run(cmd, check=True)
        zip_path = args.out / "client.zip"

    verify: str | bool = True
    if args.cert:
        verify = args.cert
    else:
        sys.path.insert(0, str(ROOT / "client"))
        try:
            from app.config import GATEWAY_CERT, STUDENT_GATEWAY
            if GATEWAY_CERT.is_file() and args.hub.rstrip("/").startswith(STUDENT_GATEWAY.rstrip("/")):
                verify = str(GATEWAY_CERT)
        except Exception:
            pass

    res = publish_zip(
        zip_path,
        version=version,
        hub_url=args.hub,
        admin_token=args.token,
        min_launcher=args.min_launcher,
        notes=args.notes,
        verify=verify,
    )
    rel = res.get("release") or res
    print(f"✅ 已发布客户端热更新 v{rel.get('version')} ({rel.get('size', 0) / 1024:.1f} KB, sha256={str(rel.get('sha256', ''))[:12]}…)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
