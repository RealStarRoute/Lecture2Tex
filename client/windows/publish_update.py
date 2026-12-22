# -*- coding: utf-8 -*-
"""发布记学客户端并从 Hub 及可选的学生网关匿名回读。

通过环境变量 LECTURE_HUB_URL 和 HUB_ADMIN_TOKEN 配置 Hub 管理端。
示例：python client/windows/publish_update.py --zip client.zip --public-base https://gateway.example.edu
"""
from __future__ import annotations

import argparse
import datetime
import hashlib
import ipaddress
import os
import re
import subprocess
import sys
import urllib.parse
import zipfile
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
if str(ROOT / "client") not in sys.path:
    sys.path.insert(0, str(ROOT / "client"))

from app import updater
from app.config import GATEWAY_CERT, STUDENT_GATEWAY

LATEST = "/api/v1/client/latest"
MAX_PACKAGE = 80 * 1024 * 1024


def _base(url: str) -> str:
    url = url.strip().rstrip("/")
    parts = urllib.parse.urlsplit(url)
    host = parts.hostname
    if (not host or parts.username is not None or parts.query or parts.fragment
            or "\\" in url or any(c.isspace() for c in url) or parts.port == 0):
        raise ValueError("请填写无凭据、查询参数和片段的服务根地址")
    try:
        loopback = ipaddress.ip_address(host).is_loopback
    except ValueError:
        loopback = host == "localhost"
    if parts.scheme != "https" and not (parts.scheme == "http" and loopback):
        raise ValueError("仅允许 HTTPS，HTTP 仅限本机回环地址")
    return url


def _cert(base: str, cert: str = "") -> str | bool:
    if cert:
        if not Path(cert).is_file():
            raise ValueError("指定的 CA 证书不存在")
        return cert
    if base == STUDENT_GATEWAY.rstrip("/") and GATEWAY_CERT.is_file():
        return str(GATEWAY_CERT)
    return True


def _version(raw: str) -> str:
    if not re.fullmatch(r"[0-9A-Za-z][0-9A-Za-z._-]{0,47}", raw) or ".." in raw:
        raise ValueError("版本号格式不符合 Hub 要求")
    return raw


def _zip_version(path: Path) -> str:
    with zipfile.ZipFile(path) as zf:
        if zf.namelist().count(updater.APP_VERSION_FILE) != 1:
            raise ValueError("更新包必须包含唯一的 app_version.txt")
        if zf.getinfo(updater.APP_VERSION_FILE).file_size > 128:
            raise ValueError("app_version.txt 过长")
        return _version(zf.read(updater.APP_VERSION_FILE).decode("utf-8").strip())


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(256 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _require_ok(response: requests.Response) -> None:
    # raise_for_status 不会拒绝 30x。
    response.raise_for_status()
    if response.status_code != 200:
        raise ValueError(f"服务返回 HTTP {response.status_code}，不接受重定向或非 200 响应")


def _latest(session, base: str, *, first: bool = False) -> dict | None:
    with session.get(base + LATEST, timeout=(10, 20), allow_redirects=False) as response:
        if first and response.status_code == 404:
            return None
        _require_ok(response)
        doc = response.json()
        if not isinstance(doc, dict) or not isinstance(doc.get("version"), str):
            raise ValueError("服务未返回有效版本清单")
        _version(doc["version"])
        return doc


def _verify_release(base: str, verify: str | bool, expected: dict) -> None:
    # 使用全新会话，确认没有管理员令牌及登录 Cookie 的学生也能下载。
    with requests.Session() as session:
        session.trust_env = False
        session.verify = verify
        doc = _latest(session, base)
        for key in ("version", "size", "sha256", "min_launcher", "url"):
            if doc.get(key) != expected[key]:
                raise ValueError(f"更新清单的 {key} 与上传包不一致")
        h = hashlib.sha256()
        total = 0
        url = urllib.parse.urljoin(base + LATEST, doc["url"])
        with session.get(url, stream=True, timeout=(10, 60), allow_redirects=False) as response:
            _require_ok(response)
            for chunk in response.iter_content(256 * 1024):
                total += len(chunk)
                if total > expected["size"]:
                    raise ValueError("下载包超过预期大小")
                h.update(chunk)
        if total != expected["size"] or h.hexdigest() != expected["sha256"]:
            raise ValueError("下载包大小或 SHA-256 与本地文件不一致")


def publish_zip(
    zip_path: Path,
    *,
    version: str,
    hub_url: str,
    admin_token: str,
    min_launcher: int = 2,
    notes: str = "",
    verify: str | bool = True,
    public_base: str = "",
    public_cert: str = "",
) -> dict:
    hub = _base(hub_url)
    public = _base(public_base) if public_base else ""
    public_verify = _cert(public, public_cert) if public else True
    if not verify or not re.fullmatch(r"[!-~]+", admin_token) or min_launcher < 1:
        raise ValueError("请检查证书、管理员令牌及最低启动器版本")
    if not zip_path.is_file():
        raise FileNotFoundError(f"找不到更新包：{zip_path}")
    _version(version)
    size = zip_path.stat().st_size
    if not 0 < size <= MAX_PACKAGE:
        raise ValueError("更新包为空或超过 80 MiB")
    files = updater._validate_zip(zip_path)
    # 老的调用方可单独传入版本号，CLI 始终要求包内有版本。
    if updater.APP_VERSION_FILE in files and _zip_version(zip_path) != version:
        raise ValueError("指定版本与包内 app_version.txt 不一致")
    sha = _sha256_file(zip_path)
    path = f"/api/v1/client/packages/{version}.zip"
    expected = dict(version=version, size=size, sha256=sha, min_launcher=min_launcher, url=path)
    headers = {
        "Authorization": f"Bearer {admin_token}",
        "Content-Type": "application/zip",
        "Content-Length": str(size),
        "X-Content-SHA256": sha,
        "X-Min-Launcher": str(min_launcher),
        "X-Release-Notes": urllib.parse.quote(notes or ""),
    }
    with requests.Session() as sess:
        sess.trust_env = False
        sess.verify = verify
        previous = _latest(sess, hub, first=True)
        if previous and updater.parse_version(version) <= updater.parse_version(previous["version"]):
            raise ValueError(f"版本 {version} 必须高于已发布版本 {previous['version']}")
        with zip_path.open("rb") as fh, sess.put(
            hub + path, data=fh, headers=headers, timeout=(15, 120), allow_redirects=False,
        ) as response:
            _require_ok(response)
            result = response.json()
    if not isinstance(result, dict) or result.get("ok") is not True:
        raise ValueError("Hub 未确认上传，请核查服务器状态")
    for label, base, ca in (("Hub", hub, verify), ("学生网关", public, public_verify)):
        if base:
            try:
                _verify_release(base, ca, expected)
            except (requests.RequestException, ValueError, OSError) as exc:
                raise RuntimeError(f"Hub 已接受版本 {version}，但{label}回读验证失败：{exc}") from exc
    return result


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="打包并发布记学客户端热更新到 cloud_hub")
    ap.add_argument("--zip", type=Path, help="直接上传已构建好的 client.zip")
    ap.add_argument("--offline", type=Path, help="离线包目录（用于自动调用 build_online.py --app-only）")
    ap.add_argument("--out", type=Path, help="在线包输出目录")
    ap.add_argument("--version", default="", help="默认读取 ZIP 内版本，自动构建时默认 YYYY.MM.DD.HHMM")
    ap.add_argument("--min-launcher", type=int, default=2, help="最低启动器版本")
    ap.add_argument("--notes", default="", help="本次更新说明")
    ap.add_argument("--hub", default=os.environ.get("LECTURE_HUB_URL", ""), help="Hub 管理端 HTTPS 根地址或本机隧道")
    ap.add_argument("--token", default=os.environ.get("HUB_ADMIN_TOKEN", ""), help="建议通过 HUB_ADMIN_TOKEN 设置")
    ap.add_argument("--cert", default="", help="Hub 自签证书路径")
    ap.add_argument("--public-base", default="", help="另外验证学生网关的清单和更新包，无需令牌")
    ap.add_argument("--public-cert", default="", help="学生网关证书路径，项目默认网关自动使用内置证书")
    args = ap.parse_args(argv)
    if not args.hub.strip() or not args.token.strip():
        ap.error("请设置 LECTURE_HUB_URL 和 HUB_ADMIN_TOKEN")
    if not args.zip and (not args.offline or not args.out):
        ap.error("未提供 --zip 时必须指定 --offline 和 --out")

    version = args.version.strip()
    zip_path = args.zip
    try:
        hub = _base(args.hub)
        if not zip_path:
            version = version or datetime.datetime.now().strftime("%Y.%m.%d.%H%M")
            cmd = [
                sys.executable, str(HERE / "build_online.py"),
                str(args.offline), str(args.out), "--app-only", "--version", _version(version),
            ]
            subprocess.run(cmd, check=True)
            zip_path = args.out / "client.zip"
        packaged = _zip_version(zip_path)
        if version and version != packaged:
            raise ValueError("--version 与包内 app_version.txt 不一致")
        publish_zip(
            zip_path, version=packaged, hub_url=hub, admin_token=args.token.strip(),
            min_launcher=args.min_launcher, notes=args.notes, verify=_cert(hub, args.cert),
            public_base=args.public_base, public_cert=args.public_cert,
        )
    except (ValueError, OSError, RuntimeError, zipfile.BadZipFile, subprocess.CalledProcessError) as exc:
        ap.error(str(exc).replace(args.token.strip(), "***"))
    print(f"已发布客户端热更新 v{packaged}，Hub" + ("和学生网关" if args.public_base else "") + "回读校验通过")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
