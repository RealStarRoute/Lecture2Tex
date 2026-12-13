"""构建 Windows x64 离线分发目录。在已验收的机器上运行。"""
import argparse
import hashlib
import os
from pathlib import Path
import re
import subprocess
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
LOCAL = Path(os.environ["LOCALAPPDATA"])
parser = argparse.ArgumentParser()
parser.add_argument("output", type=Path)
parser.add_argument("--venv", type=Path, default=Path("D:/venvs/scinote"))
parser.add_argument("--hf", type=Path, default=Path("D:/venvs/cache/huggingface"))
parser.add_argument("--app-only", action="store_true", help="复用上次构建的依赖包")
args = parser.parse_args()
out = args.output.resolve()
out.mkdir(parents=True, exist_ok=True)
base = Path(subprocess.check_output([args.venv/"Scripts/python.exe", "-c",
                                    "import sys;print(sys.base_prefix)"], text=True).strip())


def tree(folder, prefix, exclude=()):
    if not folder.is_dir():
        raise FileNotFoundError(folder)
    for f in sorted(folder.rglob("*")):
        rel = f.relative_to(folder)
        if (set(rel.parts) & {"__pycache__", "direct_url.json", ".git", *exclude}
                or f.suffix in (".pyc", ".pyo") or not f.is_file()):
            continue
        yield f, (Path(prefix)/rel).as_posix()


def archive(name, files, stored=False):
    dest = out/(name+".zip")
    print("构建", dest, flush=True)
    names = set()
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_STORED if stored else zipfile.ZIP_DEFLATED,
                         compresslevel=None if stored else 1) as z:
        for path, entry in files:
            if entry.lower() in names:
                raise ValueError(entry)
            names.add(entry.lower())
            z.write(path, entry)


def runtime():
    yield from tree(base, "python", ("Scripts", "site-packages", "include", "libs"))
    yield from tree(args.venv/"Lib/site-packages", "python/Lib/site-packages")
    for name in ["ffmpeg.exe", "ffprobe.exe", "tectonic.exe"]:
        yield ROOT/"tools/bin"/name, "tools/bin/"+name
    yield from tree(LOCAL/"TectonicProject/Tectonic/cache/bundles", "tex-cache/bundles")


def models():
    for name in ["Qwen3-ASR-1.7B", "Qwen3-ForcedAligner-0.6B"]:
        key = "models--Qwen--"+name
        folder = args.hf/"hub"/key
        rev = (folder/"refs/main").read_text().strip()
        if not re.fullmatch("[0-9a-f]{40}", rev):
            raise ValueError(rev)
        prefix = "hf/hub/"+key+"/"
        yield folder/"refs/main", prefix+"refs/main"
        for f, entry in tree(folder/"snapshots"/rev, prefix+"snapshots/"+rev):
            if f.suffix in (".json", ".txt", ".safetensors"):
                yield f, entry
    for name in ["yoloe-26s-seg.pt", "mobileclip2_b.ts"]:
        yield ROOT/name, name
    for f in sorted((ROOT/"models").glob("diagram_*.pt")):
        yield f, "models/"+f.name


def app():
    tracked = subprocess.check_output(["git", "ls-files", "-z"], cwd=ROOT).decode().split("\0")
    for n in tracked:
        if not (n.startswith(("client/app/", "client/web/", "steps/", "eval/")) or n in {
                "gateway_access.py", "pipeline_dag.py", "run_pipeline.py", "lecture2tex.json",
                "client/server.py", "client/launch_client.py", "client/worker.py", "client/setup_client.py"}):
            continue
        if n.endswith(".md") and "/prompts/" not in n:
            continue
        p = Path(n)
        if ("tests" in p.parts or p.name.startswith("test_") or p.suffix in (".sh", ".dot")
                or "api_config" in n or n.endswith(".example.json")):
            continue
        if re.search(rb"10\.129\.80\.196|sk-[\w-]{24,}|l2t_a_[\w-]{16,}|BEGIN .*PRIVATE KEY-----", (ROOT/n).read_bytes()):
            raise ValueError("疑似私密配置 "+n)
        yield ROOT/n, n
    yield HERE/"verify.py", "verify.py"


if not args.app_only:
    archive("models", models(), True)
    archive("runtime", runtime())
archive("app", app())
manifest = []
for name in ("models.zip", "runtime.zip", "app.zip"):
    with (out/name).open("rb") as f, zipfile.ZipFile(f) as z:
        total = sum(i.file_size for i in z.infolist())
        f.seek(0)
        h = hashlib.sha256()
        for b in iter(lambda: f.read(4 << 20), b""):
            h.update(b)
        manifest.append(f"{name} {total} {h.hexdigest()}")
(out/"manifest.txt").write_text("\n".join(manifest), encoding="ascii")
csc = Path(os.environ["WINDIR"])/"Microsoft.NET/Framework64/v4.0.30319/csc.exe"
subprocess.run([csc, "/nologo", "/target:winexe", "/platform:x64", "/codepage:65001",
                "/r:System.IO.Compression.dll", "/r:System.IO.Compression.FileSystem.dll",
                "/resource:manifest.txt,manifest", "/out:记学安装.exe", HERE/"Setup.cs"], cwd=out, check=True)
print("完成", out)
