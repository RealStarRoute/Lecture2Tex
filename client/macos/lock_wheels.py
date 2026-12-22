"""构建时从 PyPI 元数据锁定 macOS 14、CPython 3.11 两个架构的制稿依赖。"""
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import re
from urllib.parse import unquote, urlsplit
from urllib.request import urlopen

from packaging.specifiers import SpecifierSet
from packaging.tags import compatible_tags, cpython_tags, mac_platforms
from packaging.utils import canonicalize_name, parse_wheel_filename
from packaging.version import Version

HERE = Path(__file__).resolve().parent
BUILTIN = frozenset("""
    bottle certifi charset-normalizer idna proxy-tools pymupdf pyobjc-core
    pyobjc-framework-cocoa pyobjc-framework-quartz pyobjc-framework-security
    pyobjc-framework-uniformtypeidentifiers pyobjc-framework-webkit pywebview
    requests typing-extensions urllib3
""".split())


def tag_priority(arch):
    platforms = list(mac_platforms((14, 0), arch))
    tags = [
        *cpython_tags((3, 11), abis=["cp311"], platforms=platforms),
        *compatible_tags((3, 11), interpreter="cp311", platforms=platforms),
    ]
    return {tag: index for index, tag in enumerate(tags)}


def metadata(pin):
    name, version = pin
    with urlopen(f"https://pypi.org/pypi/{name}/{version}/json", timeout=45) as response:
        files = json.load(response)["urls"]
    return name, version, [f for f in files if f["packagetype"] == "bdist_wheel" and not f["yanked"]]


def choose(name, version, files, priority):
    candidates = []
    for item in files:
        package, release, _, tags = parse_wheel_filename(item["filename"])
        if package != name or release != Version(version):
            continue
        if not SpecifierSet(item.get("requires_python") or "").contains("3.11.18"):
            continue
        matching = tags.intersection(priority)
        if matching:
            candidates.append((min(priority[t] for t in matching), item))
    if not candidates:
        raise ValueError(f"无兼容的 wheel：{name}=={version}")
    _, selected = min(candidates, key=lambda pair: (pair[0], pair[1]["filename"]))
    url, digest, size = selected["url"], selected["digests"]["sha256"], selected["size"]
    if (not url.startswith("https://files.pythonhosted.org/")
            or unquote(urlsplit(url).path.split("/")[-1]) != selected["filename"]
            or not re.fullmatch("[0-9a-f]{64}", digest) or not isinstance(size, int) or size <= 0):
        raise ValueError(f"无效的 PyPI 文件元数据：{name}")
    return {"url": url, "sha256": digest, "size": size, "label": name}


def main():
    pins = {}
    for row in (HERE / "requirements.txt").read_text(encoding="utf-8").splitlines():
        line = row.partition("#")[0].strip()
        if not line:
            continue
        package, version = line.split("==")
        name = canonicalize_name(package, validate=True)
        if name in pins:
            raise ValueError(f"重复的依赖：{name}")
        pins[name] = str(Version(version))
    missing = BUILTIN.difference(pins)
    if missing:
        raise ValueError(f"缺少基础依赖：{sorted(missing)}")
    with ThreadPoolExecutor(max_workers=6) as pool:
        releases = list(pool.map(metadata, (pin for pin in pins.items() if pin[0] not in BUILTIN)))
    lock = {}
    for arch in ("arm64", "x86_64"):
        priority = tag_priority(arch)
        lock[arch] = [choose(*release, priority) for release in releases]
        print(f"{arch} · {len(lock[arch])} 项 · {sum(item['size'] for item in lock[arch])} 字节")
    (HERE / "wheels.json").write_text(json.dumps(lock, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
