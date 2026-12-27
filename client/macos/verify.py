#!/usr/bin/env python3
"""在构建机离线检查 ZIP、资源清单、架构及签名段。Mac 真机另跑 --self-test。"""
import argparse
from hashlib import sha256
from pathlib import Path
import plistlib
import struct
import unicodedata
from zipfile import ZipFile

from build import FILES, VISION, SERVER_ONLY

CONTENTS = "记学.app/Contents/"
CPUS = {"arm64": 0x100000C, "x86_64": 0x1000007}


def require(test, message):
    if not test:
        raise ValueError(message)


def check_macho(data, cpu, name):
    # Universal 2 依赖只检查当前架构的切片。
    if data[:4] == b"\xca\xfe\xba\xbe":
        for i in range(struct.unpack_from(">I", data, 4)[0]):
            arch, _, offset, size, _ = struct.unpack_from(">5I", data, 8 + 20 * i)
            if arch == cpu:
                data = memoryview(data)[offset:offset+size]
                break
    magic, arch, _, _, count = struct.unpack_from("<5I", data)
    require(magic == 0xFEEDFACF and arch == cpu, f"架构不符 {name}")
    pos = 32
    signed = False
    for _ in range(count):
        kind, size = struct.unpack_from("<II", data, pos)
        if kind in (0x24, 0x32):
            minimum, = struct.unpack_from("<I", data, pos + (8 if kind == 0x24 else 12))
            require(minimum <= 0x0E0000, f"{name} 要求更高版本的 macOS")
        if kind == 0x1D:
            offset, length = struct.unpack_from("<II", data, pos + 8)
            signed = (offset + length <= len(data) and data[offset:offset+4] == b"\xfa\xde\x0c\xc0")
        pos += size
    require(signed, f"缺少签名段 {name}")


def verify(archive, arch):
    cpu = CPUS[arch]
    seen = set()
    binaries = 0
    with ZipFile(archive) as z:
        info = plistlib.loads(z.read(CONTENTS + "Info.plist"))
        require(info["LSMinimumSystemVersion"] == "14.0", "最低系统版本不符")
        exe = "MacOS/" + info["CFBundleExecutable"]
        manifest = "_CodeSignature/CodeResources"
        files = plistlib.loads(z.read(CONTENTS + manifest))["files2"]
        required = FILES | VISION.keys() | {"Jixue.icns", "client/web/index.html", "client/app/config.py",
            "client/web/js/pku_bridge.js", "client/web/js/workspace.js", "client/web/vendor/pku_art.user.js",
            "steps/01_wholeboard_capture/boardscan.py", "steps/02_asr/asr_api.py", "steps/02_asr/filetrans.py",
            "steps/03_ocr/board_ocr.py", "steps/04_pictures/extract_pictures.py", "steps/05_refine/tune_ocr_asr.py",
            "steps/06_dsh_writer/remote_dsh_client.py", "steps/06b_content_review/content_review.py",
            "steps/07_tex_to_pdf/tex_to_pdf.py", "python/lib/libpython3.11.dylib"}
        programs = {"python/bin/python3.11", "tools/bin/ffmpeg", "tools/bin/ffprobe", "tools/bin/tectonic"}
        for name in required | programs:
            require("Resources/" + name in files, f"缺少 {name}")
        require(len(files) + 3 == len(z.infolist()), "文件总数与清单不一致")
        for item in z.infolist():
            name = item.filename
            require(Path(name).name not in SERVER_ONLY, f"不应打包服务端程序 {name}")
            key = unicodedata.normalize("NFD", name).casefold()
            require(name.startswith(CONTENTS) and key not in seen and ".." not in Path(name).parts, name)
            seen.add(key)
            rel = name.removeprefix(CONTENTS)
            if rel in ("Info.plist", manifest):
                continue
            data = z.read(item)
            path = rel.removeprefix("Resources/")
            if rel != exe:
                digest = sha256(data)
                require(digest.digest() == files[rel]["hash2"], f"资源摘要不符 {path}")
                if path in VISION:
                    require(digest.hexdigest() == VISION[path], f"模型校验失败 {path}")
                require(not path.startswith(("data/", "client/uploads/", "client/outputs/"))
                        and Path(path).name not in ("config.json", "api_config.json", "image_api_config.json")
                        and not path.endswith((".sqlite3", ".key", ".dpapi")), f"包含本机数据 {path}")
            program = rel == exe or path in programs
            if program:
                require(item.external_attr >> 16 & 0o111, f"缺少执行权限 {path}")
            if program or path.endswith((".so", ".dylib")) or data[:4] == b"\xcf\xfa\xed\xfe":
                check_macho(data, cpu, path)
                binaries += 1
    print(f"{arch} · 已检查 {len(seen)} 个文件、{binaries} 个 Mach-O 和 {len(VISION)} 个模型")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--arch", choices=CPUS, required=True)
    verify(**vars(parser.parse_args()))
