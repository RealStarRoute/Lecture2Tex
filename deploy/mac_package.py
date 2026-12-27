"""CI 只打包受版本控制的学生端文件。发布机用本机安装的本模块合并已知底包。"""
import hashlib
import io
import json
import os
from pathlib import Path, PurePosixPath
import stat
import zipfile

BASE = "d400746721e161b602059f933dedfb59c2b84589846f57c5086704a6cfa0636f"
MAC = {"client/macos/" + n for n in (
    "__init__.py", "desktop.py", "fetch_asset.py", "mac_update.py", "main.py",
    "online.py", "portal.js", "sense_assets.json", "update.pem", "teammate_pub.pem")}
COMMON = {"client/launch_client.py", "client/server.py", "client/worker.py",
          "gateway_access.py", "lecture2tex.json", "pipeline_dag.py", "run_pipeline.py",
          "eval/cost_report.py", "eval/filter_screen_boards.py", "eval/quality_scorecard.py",
          "steps/02_asr/hotwords-default.txt", "steps/07_tex_to_pdf/warm_cache.tex",
          "steps/05_refine/profiles.json", "steps/06_json_to_tex/prompts/notes.zh.txt",
          "client/app/l2t-edge.pem"}
MODULES = {"steps/config_center.py", "steps/figure_schema.py"}
PDF = {"steps/06_json_to_tex/table_safety.py", "steps/06_json_to_tex/figure_numbering.py",
       "steps/07_tex_to_pdf/tex_to_pdf.py", "steps/07_tex_to_pdf/pdf_check.py"}
OVERLAY = "steps/mac_overlay/"
USAGE = "client/app/usage.py"
USAGE_DIGEST = "client/macos/usage.sha256"
TEXT = {".py", ".json", ".js", ".html", ".css", ".txt", ".pem", ".tex", ".svg"}


def digest(data):
    return hashlib.sha256(data).hexdigest()


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def allowed(name):
    path = PurePosixPath(name)
    if (not path.parts or str(path) != name or path.is_absolute() or "\\" in name or ":" in name
            or any(p.startswith((".", "test", "__pycache__")) for p in path.parts)
            or path.name in {"dsh_worker_server.py", "asr_gateway.py", "filetrans_api.py", "dsh_gateway.py"}):
        return False
    return (name in MAC | COMMON
            or name.startswith("client/app/") and path.suffix == ".py"
            or name.startswith("client/web/") and path.suffix in {
                ".js", ".html", ".css", ".svg", ".woff2", ".bcmap", ".pfb", ".ttf"}
            or name.startswith("steps/05_refine/lexicon/") and path.suffix == ".json"
            or name.startswith("steps/") and not name.startswith(OVERLAY) and path.suffix == ".py")


def unpack(data, limit=128 << 20):
    with zipfile.ZipFile(io.BytesIO(data)) as archive:
        infos = archive.infolist()
        require(len(infos) <= 2048 and sum(i.file_size for i in infos) <= limit, "zip size")
        require(len({i.filename.casefold() for i in infos}) == len(infos)
                and all(not i.is_dir() and not stat.S_ISLNK(i.external_attr >> 16)
                        and i.orig_filename == i.filename for i in infos), "invalid zip members")
        return {i.filename: archive.read(i) for i in infos}


def pack(files):
    out = io.BytesIO()
    with zipfile.ZipFile(out, "w") as archive:
        for name, data in sorted(files.items()):
            entry = zipfile.ZipInfo(name)
            entry.create_system = 0
            archive.writestr(entry, data, zipfile.ZIP_DEFLATED)
    return out.getvalue()


def sources(data):
    files = unpack(data)
    require(MAC | COMMON | MODULES | PDF <= files.keys(), "incomplete Mac inputs")
    require(all(map(allowed, files)), "unexpected Mac input")
    public = files["client/macos/teammate_pub.pem"].replace(b"\r\n", b"\n")
    require(digest(public) == "7ee16ab9cca5c6d9525e91ae08104df024f9410fb6646a745db36e7440958b49",
            "unexpected team public key")
    return files


def normalized(name, data, original):
    if PurePosixPath(name).suffix not in TEXT:
        return data
    lf = data.replace(b"\r\n", b"\n")
    if lf == original.replace(b"\r\n", b"\n"):
        return original
    return lf.replace(b"\n", b"\r\n") if b"\r\n" in original else lf


def engine_updates(engine, src):
    """手工打包与自动更新都要补齐新增的制稿模块，并保留底包中的原始脚本。"""
    for name, data in src.items():
        if name in engine or (name.startswith("steps/") and name.endswith(".py") and name not in MODULES):
            original = engine.get(name, b"")
            updated = normalized(name, data, original)
            if name not in engine or updated != original:
                yield OVERLAY + name, updated


def usage_update(local, original, src):
    """桌面和制稿共用记账模块。只为它生成随更新包验签的摘要，保留大组件缓存键。"""
    if USAGE not in local:
        return {}
    require(digest(original) == local[USAGE], "damaged engine: " + USAGE)
    require(src.get(USAGE, b"").strip(), "missing application file: " + USAGE)
    data = normalized(USAGE, src[USAGE], original)
    if data == original:
        return {}
    return {USAGE: data, USAGE_DIGEST: digest(data).encode("ascii")}


def assemble(base, inputs):
    """从固定的 20008 重建，不累积上一次发布的补丁。始终保留模型、字体和脚本缓存键。"""
    require(digest(base) == BASE, "wrong Mac base")
    files = unpack(base)
    src = sources(inputs)
    shared = json.loads(files["online.json"])["shared"]
    scripts = unpack(files["scripts.zip"])
    local = shared["local"]
    require(PDF <= shared["scripts"].keys() | local.keys(), "incomplete PDF engine")
    for names, content in ((shared["scripts"], scripts), (local, files)):
        for name, sha in names.items():
            require(digest(content[name]) == sha, "damaged engine")
    usage = usage_update(local, files.get(USAGE, b""), src)
    for name in (set(local) - {USAGE}) | {"client/macos/update.pem"}:
        if not name.startswith("steps/07_tex_to_pdf/") or not name.endswith(".py"):
            require(normalized(name, src[name], files[name]) == files[name], "pinned input changed: " + name)
    # 根目录的排版脚本受 shared.local 约束。新版只写入签名覆盖层。
    previous = {}
    for name in list(files):
        if name.startswith(OVERLAY):
            previous[name] = files.pop(name)
        elif name.startswith("client/") or name in MODULES:
            require(name in src, "missing application file: " + name)
    for name, data in src.items():
        if name.startswith("client/") or name in MODULES:
            files[name] = normalized(name, data, files.get(name, b""))
    files.update(usage)
    engine = dict(scripts)
    engine.update({name: files[name] for name in local if name.endswith(".py") and name.startswith("steps/")})
    require(engine.keys() <= src.keys(), "missing engine input")
    for name, data in engine_updates(engine, src):
        files[name] = normalized(name, data, previous.get(name, data))
    require(sum(map(len, files.values())) <= 128 << 20, "expanded Mac update size")
    result = pack(files)
    require(len(result) <= 32 << 20, "Mac update size")
    return result


def build_sources(path):
    # 在构建机上复用学生文件筛选与私密配置检查，发布机只消费完成的压缩包。
    from client.windows import ci_package as windows
    entries = {n: p for n, p in windows.files().items() if allowed(n)}
    entries.update({name: windows.ROOT / name for name in MAC})
    windows.pack(path, entries)
    files = sources(path.read_bytes())
    for name, content in files.items():
        if name.endswith(".py"):
            compile(content, name, "exec")
    return files


def build(out, sha, run):
    out.mkdir(parents=True, exist_ok=True)
    path = out / "sources.zip"
    files = build_sources(path)
    meta = dict(sha=sha, run=int(run), sha256=digest(path.read_bytes()), base=BASE)
    (out / "metadata.json").write_text(json.dumps(meta), encoding="utf8")
    print("Mac", sha, len(files), meta["sha256"])


if __name__ == "__main__":
    build(Path("dist/mac-release"), os.environ["GITHUB_SHA"], os.environ["GITHUB_RUN_ID"])
