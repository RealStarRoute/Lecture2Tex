"""用已缓存的双架构 CPython 与桌面依赖构建 macOS Universal 2 轻量底座。"""
from __future__ import annotations

import os
from pathlib import Path
import shutil
import struct
import subprocess
import tarfile
import tempfile

if __package__:
    from . import build
    from .lock_wheels import BUILTIN
else:
    import build
    from lock_wheels import BUILTIN

HERE = Path(__file__).resolve().parent
ARCHES = {"x86_64": 0x01000007, "aarch64": 0x0100000C}


def _thin(cpu: str, dest: Path, cache: Path) -> None:
    """构建单架构，桌面运行时不得拉入制稿依赖。"""
    dest.mkdir()
    name = f"cpython-3.11.18+20261215-{cpu}-apple-darwin-install_only_stripped.tar.gz"
    if not (cache / name).is_file():
        raise FileNotFoundError(cache / name)
    with tarfile.open(build.fetch(cache, name)) as archive:
        for entry in archive:
            n = entry.name
            if not entry.isfile() or "__pycache__" in n or "/site-packages/" in n:
                continue
            if n.startswith(("python/lib/", "python/licenses/")) or n == "python/bin/python3.11":
                archive.extract(entry, dest, filter="data")
    pins = {}
    for row in (HERE / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = row.partition("#")[0].strip()
        pkg = line.partition("==")[0]
        if pkg in BUILTIN:
            if pkg in pins or "==" not in line:
                raise ValueError(f"无效的内置依赖版本：{pkg}")
            pins[pkg] = line
    if missing := BUILTIN - pins.keys():
        raise ValueError(f"缺少内置依赖：{sorted(missing)}")
    site = dest / "python/lib/python3.11/site-packages"
    subprocess.run(["uv", "pip", "install", "--offline", "--no-deps", "--no-progress",
                    "--link-mode=copy", "--target", str(site), "--python-platform", cpu + "-apple-darwin",
                    "--python-version", "3.11", "--only-binary", ":all:", "--no-binary", "proxy-tools",
                    *pins.values()], check=True, env=dict(os.environ, MACOSX_DEPLOYMENT_TARGET="14.0"))
    for path in (site / "bin", site / "webview/lib"):
        if path.is_dir():
            shutil.rmtree(path)
    subprocess.run(["zig", "cc", "-target", cpu + "-macos.14.0", "-Wl,-headerpad,0x400",
                    "-Os", "-Wall", "-Werror", str(HERE / "launcher.c"), "-o", str(dest / "Jixue")], check=True)


THIN = b"\xcf\xfa\xed\xfe"
FAT = b"\xca\xfe\xba\xbe"


def _combine(parts: list[bytes]) -> bytes:
    # FAT 头为大端序，切片自身是小端序的 Mach-O。保留每个平台的 CPU 子类型。
    header = bytearray(struct.pack(">4sI", FAT, len(parts)))
    body = bytearray()
    header_size = len(header) + 20 * len(parts)
    for cpu, data in zip(ARCHES.values(), parts, strict=True):
        magic, actual, subtype = struct.unpack_from("<4sII", data)
        if magic != THIN or actual != cpu:
            raise ValueError("Mach-O 切片的目标架构不符")
        align = 14 if cpu == ARCHES["aarch64"] else 12
        body.extend(bytes(-(header_size + len(body)) % (1 << align)))
        header.extend(struct.pack(">5I", cpu, subtype, header_size + len(body), len(data), align))
        body.extend(data)
    return bytes(header + body)


def _check_fat(data: bytes, path: Path) -> None:
    magic, count = struct.unpack_from(">4sI", data)
    if magic != FAT or count != 2:
        raise ValueError(f"需要双架构 Mach-O：{path}")
    found = set()
    for i in range(count):
        cpu, subtype, offset, size, align = struct.unpack_from(">5I", data, 8 + 20 * i)
        if (size < 32 or offset + size > len(data) or align > 20 or offset % (1 << align)
                or struct.unpack_from("<4sII", data, offset) != (THIN, cpu, subtype)):
            raise ValueError(f"无效的 Mach-O 切片：{path}")
        found.add(cpu)
    if found != set(ARCHES.values()):
        raise ValueError(f"缺少目标架构：{path}")


def _files(folder: Path) -> set[Path]:
    # 不分发 SDK、安装工具、静态链接库，合并签名后原 wheel 的 RECORD 摘要也已失效。
    skip = {"config-3.11-darwin", "mupdf-devel", "ensurepip", "pkgconfig"}
    return {p.relative_to(folder) for p in folder.rglob("*") if p.is_file()
            and not skip.intersection(p.relative_to(folder).parts)
            and p.name not in (".lock", "RECORD", "itclConfig.sh", "libpython3.11.tbd.in")
            and p.suffix not in (".a", ".o")}


def _merge(stage: Path, dest: Path) -> None:
    sources = [stage / cpu for cpu in ARCHES]
    names = _files(sources[0])
    if diff := names ^ _files(sources[1]):
        raise ValueError(f"架构之间存在缺失文件：{sorted(diff)}")
    for name in sorted(names):
        paths = [src / name for src in sources]
        parts = [p.read_bytes() for p in paths]
        out = dest / name
        out.parent.mkdir(parents=True, exist_ok=True)
        data = parts[0]
        if data.startswith(THIN):
            data = _combine(parts)
        elif parts[0] != parts[1]:
            if name.name == "_sysconfigdata__darwin_darwin.py":
                # sysconfig 的平台参数随当前进程架构选择，含 Rosetta 进程。
                for cpu, path in zip(ARCHES, paths, strict=True):
                    shutil.copyfile(path, out.with_name(f"{name.stem}_{cpu}.py"))
                data = (f"import os\nif os.uname().machine == 'arm64':\n"
                        f"    from {name.stem}_aarch64 import build_time_vars\n"
                        f"else:\n    from {name.stem}_x86_64 import build_time_vars\n").encode()
            elif name.match("pymupdf-*.dist-info/WHEEL"):
                # 保留两份原始发行物各自声明的兼容标签。
                tags = [line for line in parts[1].splitlines() if line.startswith(b"Tag: ")]
                data = parts[0].rstrip() + b"\n" + b"\n".join(tags) + b"\n"
            else:
                raise ValueError(f"未处理的平台差异：{name}")
        if (data.startswith(FAT) or name.suffix in (".so", ".dylib")
                or name.name in ("Jixue", "python3.11")):
            _check_fat(data, name)
        out.write_bytes(data)
        shutil.copymode(paths[0], out)


def prepare(dest: Path, cache: Path) -> None:
    """离线生成可供后续签名的 dest/Jixue 和 dest/python，目标内两项须不存在。"""
    dest.mkdir(parents=True, exist_ok=True)
    if (dest / "Jixue").exists() or (dest / "python").exists():
        raise FileExistsError(f"轻量底座已存在，请使用空的构建目录：{dest}")
    with tempfile.TemporaryDirectory(dir=dest) as tmp:
        stage = Path(tmp)
        for cpu in ARCHES:
            _thin(cpu, stage / cpu, cache)
        merged = stage / "universal"
        _merge(stage, merged)
        (merged / "python").rename(dest / "python")
        (merged / "Jixue").rename(dest / "Jixue")
