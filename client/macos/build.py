#!/usr/bin/env python3
"""在 Linux x86_64 上交叉构建 macOS 14+ 内部测试包，不上传任何内容。"""
import argparse
import gzip
import hashlib
import json
import os
from pathlib import Path
import plistlib
import re
import shutil
import struct
import subprocess
import tarfile
import tempfile
from urllib.request import urlopen
from zipfile import ZIP_DEFLATED, ZipFile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCES = json.loads((HERE / "sources.json").read_text())
VISION = {
    "yoloe-26s-seg.pt": "48f24206bc8680d60cbbfa296b0140da849669b9515058b72f5a945142df0654",
    "mobileclip2_b.ts": "35d7f213e4d75f38514e4656ad3cb91158bd33e3805d8ac349f23b186f66982f",
    "models/diagram_cls_v2.pt": "02e8f76b2ecc25d791e9ce9df66c9ae50a1de4e8975cb8af927ca5cd383be1af",
    "models/diagram_pages_yolo11s.pt": "a8d39ac43965da3d699eed91baf689c4028812d32b73f589b06ce2993ea98f03",
    "models/diagram_ppt_yolo11s.pt": "b51c24804d3d71d1e3a22bbb8dd1a2686e7db82d6e67284e56c1f18d9a6e18ef",
    "models/diagram_v7_yolo11s.pt": "cb4c7f64c6955491ac8098cd32cb71eb938bbb67e592cb1d2ef5b4a6e5f90b69",
}
PRIVATE = re.compile(rb"10\.129\.80\.196|sk-[\w-]{24,}|l2t_a_[\w-]{16,}|BEGIN .*PRIVATE KEY-----")
SERVER_ONLY = {"dsh_worker_server.py", "asr_gateway.py", "filetrans_api.py", "dsh_gateway.py"}
FILES = {
    "steps/figure_schema.py", "steps/config_center.py",
    "steps/06_dsh_writer/keypoints.py", "steps/06_dsh_writer/slide_context.py",
    "steps/06_dsh_writer/uncovered_slide.py",
    "steps/06_dsh_writer/thermal_evidence.py",
    "steps/06_dsh_writer/wealth_exchange.py",
    "steps/06_dsh_writer/frame_checks.py",
    "steps/06_dsh_writer/frame_evidence.py",
    "steps/06_dsh_writer/centroid_checks.py",
    "steps/06_dsh_writer/mechanics_scope.py",
    "steps/06_dsh_writer/level_plots.py",
    "steps/06_dsh_writer/occupation_validation.py",
    "steps/06_dsh_writer/slide_variants.py",
    "steps/06_dsh_writer/statistical_language.py",
    "steps/06_dsh_writer/equilibrium_limits.py",
    "steps/06_dsh_writer/thermal_checks.py",
    "steps/06_dsh_writer/level_diagram.py",
    "steps/06_dsh_writer/heat_cycles.py",
    "steps/06_dsh_writer/ideal_gas_scope.py",
    "steps/06_dsh_writer/reversible_process.py",
    "steps/06_dsh_writer/rate_calculus.py",
    "steps/06_dsh_writer/window_chart.py",
    "steps/06_dsh_writer/quantum_evidence.py",
    "steps/04_pictures/editor_panels.py",
    "steps/06_dsh_writer/energy_signs.py",
    "steps/06_dsh_writer/asr_coverage.py",
    "steps/06_dsh_writer/transport_consistency.py",
    "gateway_access.py", "pipeline_dag.py", "run_pipeline.py", "lecture2tex.json",
    "client/server.py", "client/worker.py", "client/launch_client.py", "client/app/l2t-edge.pem",
    "eval/filter_screen_boards.py", "eval/quality_scorecard.py", "eval/cost_report.py",
    "steps/02_asr/hotwords-default.txt", "steps/05_refine/profiles.json",
    "steps/06_json_to_tex/prompts/notes.zh.txt", "steps/07_tex_to_pdf/warm_cache.tex",
    *("client/macos/" + n for n in ("main.py", "__init__.py", "desktop.py", "portal.js",
                                    "smoke_pipeline.py", "smoke_vision.py")),
}


def sha(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def fetch(cache, name):
    url, digest = SOURCES[name]
    target = cache / name
    if not target.is_file():
        with tempfile.TemporaryDirectory(dir=cache) as tmp:
            temp = Path(tmp) / name
            with urlopen(url, timeout=240) as src, temp.open("wb") as out:
                shutil.copyfileobj(src, out)
            if sha(temp) != digest:
                raise ValueError(f"下载校验失败：{name}")
            temp.replace(target)
    if sha(target) != digest:
        raise ValueError(f"缓存校验失败：{name}")
    return target


def source_names():
    # 对实际工作树的程序文件打包，绝不递归复制开发目录、配置或用户数据。
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    names = FILES.copy()
    for name in tracked:
        path = Path(name)
        if (path.name in SERVER_ONLY or path.name.startswith("test_")
                or any(p.startswith(".") or p == "tests" for p in path.parts)):
            continue
        if (name.startswith("client/web/") and path.suffix in {
            ".js", ".html", ".css", ".svg", ".woff2", ".bcmap", ".pfb", ".ttf", ".txt",
        }) or (path.suffix == ".py" and name.startswith(("client/app/", "steps/0", "steps/common/"))
               and not name.startswith("steps/00_")) or (
                   name.startswith("steps/05_refine/lexicon/") and path.suffix == ".json"):
            names.add(name)
    return names


def copy_source(dest):
    for name in sorted(source_names()):
        src = ROOT / name
        if src.resolve() != src or not src.is_file():
            raise ValueError(f"缺少普通程序文件：{name}")
        data = src.read_bytes()
        if PRIVATE.search(data):
            raise ValueError(f"检查私有配置：{name}")
        out = dest / name
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(data)
    for name, digest in VISION.items():
        if sha(ROOT / name) != digest:
            raise ValueError(f"视觉权重校验失败：{name}")
        (dest / name).parent.mkdir(exist_ok=True)
        shutil.copyfile(ROOT / name, dest / name)


def copy_tex(cache, dest):
    # Tectonic 0.15 v33 的缓存是按内容摘要寻址的。只取这一个宏包集，不带本机格式文件。
    url = "urls/https,58,,47,,47,relay.fullyjustified.net,47,default_bundle_v33.tar"
    bundle = (cache / url).read_text().strip()
    if bundle != "6ffe055852f8faf66c0acbe1a7fb27f87b869a90bad1204f3bf4d9683f597c7c":
        raise ValueError("需要已预热的 Tectonic v33 默认宏包缓存")
    manifest = f"manifests/{bundle}.txt"
    paths = {url, manifest, f"redirects/{bundle}.txt", f"indexes/{bundle}.txt"}
    rows = (cache / manifest).read_text().splitlines()
    required = {"tikz.sty", "ctex-fontset-mac.def", "ctex-fontset-macnew.def",
                "ctex-fontset-macold.def", "FandolSong-Regular.otf", "enumitem.sty", "ocgx2.sty"}
    missing = required - {row.split(" ")[0] for row in rows}
    if missing:
        raise ValueError("请先预热排版缓存，尚缺 " + ", ".join(sorted(missing)))
    for row in rows:
        _, _, digest = row.rsplit(" ", 2)
        if not re.fullmatch("[0-9a-f]{64}", digest):
            raise ValueError("宏包摘要无效")
        name = "files/" + digest[:2] + "/" + digest[2:]
        if sha(cache / name) != digest:
            raise ValueError(f"宏包校验失败：{name}")
        paths.add(name)
    for name in paths:
        (dest / name).parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cache / name, dest / name)


def binary(archive, member, out):
    with tarfile.open(archive) as src, src.extractfile(member) as stream, out.open("wb") as f:
        shutil.copyfileobj(stream, f)
    out.chmod(0o755)


def runtime(dest, cache, arch):
    cpu, media = ("aarch64", "arm64") if arch == "arm64" else ("x86_64", "x64")
    py = f"cpython-3.11.18+20261215-{cpu}-apple-darwin-install_only_stripped.tar.gz"
    with tarfile.open(fetch(cache, py)) as archive:
        for entry in archive:
            name = entry.name
            if not entry.isfile() or "__pycache__" in name or "/site-packages/" in name:
                continue
            if name.startswith(("python/lib/", "python/licenses/")) or name == "python/bin/python3.11":
                archive.extract(entry, dest, filter="data")
    site = dest / "python/lib/python3.11/site-packages"
    subprocess.run(["uv", "pip", "install", "--no-progress", "--link-mode=copy", "--target", str(site),
                    "--python-platform", cpu + "-apple-darwin", "--python-version", "3.11",
                    "--only-binary", ":all:", "--no-binary", "proxy-tools",
                    "-r", str(HERE / "requirements.txt")], check=True,
                   env=dict(os.environ, MACOSX_DEPLOYMENT_TARGET="14.0"))
    with ZipFile(fetch(cache, "clip.zip")) as archive:
        (site / "clip").mkdir()
        for name in archive.namelist():
            if not name.endswith("/") and ("/clip/" in name or name.endswith("/LICENSE")):
                (site / "clip" / Path(name).name).write_bytes(archive.read(name))
    # uv 的命令行入口含构建机解释器路径，WebView2 动态库、开发头文件不属于 Mac 运行时。
    for relative in ("bin", "webview/lib", "torch/include"):
        folder = site / relative
        if folder.is_dir():
            shutil.rmtree(folder)
    tools = dest / "tools/bin"
    tools.mkdir(parents=True)
    for tool in ("ffmpeg", "ffprobe"):
        with gzip.open(fetch(cache, f"{tool}-darwin-{media}.gz")) as src, (tools / tool).open("wb") as f:
            shutil.copyfileobj(src, f)
        (tools / tool).chmod(0o755)
    for suffix in ("LICENSE", "README"):
        shutil.copy(fetch(cache, f"darwin-{media}.{suffix}"), tools / ("FFmpeg." + suffix))
    binary(fetch(cache, f"tectonic-0.15.0-{cpu}-apple-darwin.tar.gz"), "tectonic", tools / "tectonic")


def icon(out):
    import pymupdf
    chunks = []
    with pymupdf.open(HERE / "icon.svg") as doc:
        for code, px in (("icp4", 16), ("icp5", 32), ("icp6", 64), ("ic07", 128),
                         ("ic08", 256), ("ic09", 512), ("ic10", 1024)):
            scale = px / doc[0].rect.width
            png = doc[0].get_pixmap(matrix=pymupdf.Matrix(scale, scale), alpha=True).tobytes("png")
            chunks.append(struct.pack(">4sI", code.encode(), 8 + len(png)) + png)
    body = b"".join(chunks)
    out.write_bytes(struct.pack(">4sI", b"icns", 8 + len(body)) + body)


def write_info(app):
    (app / "Contents/Info.plist").write_bytes(plistlib.dumps(dict(
        CFBundleIdentifier="com.realstarroute.jixue", CFBundleName="记学", CFBundleDisplayName="记学",
        CFBundleExecutable="Jixue", CFBundlePackageType="APPL", CFBundleIconFile="Jixue.icns",
        CFBundleVersion="1", CFBundleShortVersionString="0.1.0", LSMinimumSystemVersion="14.0",
        NSHighResolutionCapable=True, NSAppTransportSecurity={"NSAllowsLocalNetworking": True},
        NSLocalNetworkUsageDescription="连接教学网与记学服务，获取课程并生成讲义。",
    )))


def build(arch, out, cache, tex_cache):
    cache.mkdir(parents=True, exist_ok=True)
    out.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out) as td:
        stage = Path(td)
        app = stage / "记学.app"
        mac = app / "Contents/MacOS"
        res = app / "Contents/Resources"
        mac.mkdir(parents=True)
        res.mkdir()
        write_info(app)
        cpu = "aarch64" if arch == "arm64" else "x86_64"
        subprocess.run(["zig", "cc", "-target", cpu + "-macos.14.0", "-Wl,-headerpad,0x400",
                        "-Os", "-Wall", "-Werror",
                        str(HERE / "launcher.c"), "-o", str(mac / "Jixue")], check=True)
        icon(res / "Jixue.icns")
        copy_source(res)
        copy_tex(tex_cache, res / "tex-cache")
        runtime(res, cache, arch)
        signer = "apple-codesign-0.29.0-x86_64-unknown-linux-musl"
        binary(fetch(cache, signer + ".tar.gz"), signer + "/rcodesign", stage / "rcodesign")
        print(f"{arch} 运行库完成，正在进行本地临时签名", flush=True)
        subprocess.run([str(stage / "rcodesign"), "sign", "--timestamp-url", "none", str(app)], check=True)
        archive = stage / f"Jixue-macOS-{arch}.zip"
        print(f"{arch} 正在打包", flush=True)
        with ZipFile(archive, "w", compression=ZIP_DEFLATED, compresslevel=3) as z:
            for path in sorted(app.rglob("*")):
                if path.is_file():
                    z.write(path, path.relative_to(stage))
        digest = sha(archive)
        print(f"{digest}  {archive.name}", flush=True)
        archive.replace(out / archive.name)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arch", choices=("arm64", "x86_64"), required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--cache", type=Path, default=Path.home() / ".cache/jixue-macos")
    parser.add_argument("--tex-cache", type=Path, default=Path.home() / ".cache/Tectonic")
    build(**vars(parser.parse_args()))
