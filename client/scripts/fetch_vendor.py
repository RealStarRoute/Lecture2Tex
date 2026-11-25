# -*- coding: utf-8 -*-
"""下载并精简离线前端依赖（KaTeX 0.16.11 + PDF.js 3.11.174）到 client/web/vendor/。"""
from __future__ import annotations

import io
import shutil
import tarfile
import urllib.request
from pathlib import Path

VENDOR = Path(__file__).resolve().parent.parent / "web" / "vendor"

PACKAGES = {
    "katex": [
        "https://registry.npmmirror.com/katex/-/katex-0.16.11.tgz",
        "https://registry.npmjs.org/katex/-/katex-0.16.11.tgz",
    ],
    "pdfjs": [
        "https://registry.npmmirror.com/pdfjs-dist/-/pdfjs-dist-3.11.174.tgz",
        "https://registry.npmjs.org/pdfjs-dist/-/pdfjs-dist-3.11.174.tgz",
    ],
}


def download(urls: list[str]) -> bytes:
    last_err = None
    for url in urls:
        try:
            req = urllib.request.Request(url, headers={"User-Agent": "Lecture2TeX-VendorFetch/1.0"})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
                print(f"Downloaded {url} ({len(data) / 1024 / 1024:.2f} MB)")
                return data
        except Exception as e:
            print(f"Failed {url}: {e}")
            last_err = e
    raise RuntimeError(f"All mirrors failed: {last_err}")


def extract_katex(tgz: bytes) -> None:
    dst = VENDOR / "katex"
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "fonts").mkdir(parents=True, exist_ok=True)
    keep_exact = {
        "package/dist/katex.min.css": dst / "katex.min.css",
        "package/dist/katex.min.js": dst / "katex.min.js",
        "package/dist/contrib/auto-render.min.js": dst / "auto-render.min.js",
    }
    with tarfile.open(fileobj=io.BytesIO(tgz), mode="r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            if m.name in keep_exact:
                keep_exact[m.name].write_bytes(tf.extractfile(m).read())
            elif m.name.startswith("package/dist/fonts/") and m.name.endswith(".woff2"):
                # 现代 Chromium/WebView2 全部支持 woff2，跳过体积冗余的 ttf/woff
                (dst / "fonts" / Path(m.name).name).write_bytes(tf.extractfile(m).read())


def extract_pdfjs(tgz: bytes) -> None:
    dst = VENDOR / "pdfjs"
    if dst.exists():
        shutil.rmtree(dst)
    (dst / "cmaps").mkdir(parents=True, exist_ok=True)
    (dst / "standard_fonts").mkdir(parents=True, exist_ok=True)
    keep_exact = {
        "package/build/pdf.min.js": dst / "pdf.min.js",
        "package/build/pdf.worker.min.js": dst / "pdf.worker.min.js",
    }
    with tarfile.open(fileobj=io.BytesIO(tgz), mode="r:gz") as tf:
        for m in tf.getmembers():
            if not m.isfile():
                continue
            if m.name in keep_exact:
                keep_exact[m.name].write_bytes(tf.extractfile(m).read())
            elif m.name.startswith("package/cmaps/") and m.name.endswith(".bcmap"):
                (dst / "cmaps" / Path(m.name).name).write_bytes(tf.extractfile(m).read())
            elif m.name.startswith("package/standard_fonts/") and (
                m.name.endswith(".pfb") or m.name.endswith(".ttf")
            ):
                (dst / "standard_fonts" / Path(m.name).name).write_bytes(tf.extractfile(m).read())


def main() -> int:
    VENDOR.mkdir(parents=True, exist_ok=True)
    extract_katex(download(PACKAGES["katex"]))
    extract_pdfjs(download(PACKAGES["pdfjs"]))
    total = sum(p.stat().st_size for p in VENDOR.rglob("*") if p.is_file())
    count = sum(1 for p in VENDOR.rglob("*") if p.is_file())
    print(f"Done: {count} files, {total / 1024 / 1024:.2f} MB in {VENDOR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
