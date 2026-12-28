"""将离线包拆成单文件学生客户端和按需分发的资源。"""
import argparse
import datetime
import hashlib
import json
import os
import re
from pathlib import Path
import subprocess
import zipfile

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
parser = argparse.ArgumentParser()
parser.add_argument("offline", type=Path)
parser.add_argument("out", type=Path)
parser.add_argument("--app-only", action="store_true")
parser.add_argument("--version", default="", help="写入 client.zip 的 app_version.txt（默认按当前时间 YYYY.MM.DD.HHMM）")
args = parser.parse_args()
out = args.out.resolve()
out.mkdir(exist_ok=True, parents=True)
src = args.offline.resolve()
manifest = out / "assets.json"
packages = set("""webview pythonnet clr_loader clr.py _cffi_backend cffi pycparser
proxy_tools bottle.py typing_extensions.py requests idna certifi urllib3 charset_normalizer
numpy numpy.libs onnxruntime packaging flatbuffers google sympy mpmath coloredlogs humanfriendly pymupdf fitz pywebview""".split())


def light(n):
    if not n.startswith("python/") or "/pymupdf/layout/" in n:
        return False
    if "/site-packages/" not in n:
        return not n.startswith(("python/tcl/", "python/Lib/test/", "python/Lib/idlelib/"))
    top = n.split("/site-packages/")[1].split("/")[0]
    return (top in packages or top.startswith("_cffi_backend.") or
            (top.endswith(".dist-info") and top.split("-")[0] in packages))


if not args.app_only:
    with zipfile.ZipFile(src/"runtime.zip") as z:
        selections = {
            "desktop": light,
            "media": lambda n: n.startswith("tools/bin/ff"),
            "tex": lambda n: n.startswith("tex-cache/") or n.endswith("/tectonic.exe"),
        }
        for label, keep in selections.items():
            print("生成", label, flush=True)
            with zipfile.ZipFile(out/(label+".zip"), "w", zipfile.ZIP_DEFLATED, compresslevel=6) as w:
                for f in z.infolist():
                    if keep(f.filename):
                        w.writestr(f.filename, z.read(f))
    data = {}
    for name in ("runtime", "models", "media", "tex"):
        p = (src if name in ("runtime", "models") else out)/(name+".zip")
        with zipfile.ZipFile(p) as z:
            size = sum(f.file_size for f in z.infolist())
        digest = hashlib.sha256()
        with p.open("rb") as f:
            for chunk in iter(lambda: f.read(4 << 20), b""):
                digest.update(chunk)
        data[name] = dict(size=p.stat().st_size, unpack=size, sha256=digest.hexdigest())
    manifest.write_text(json.dumps(data, indent=2), encoding="ascii")

# 模型包最后一段含全部视觉权重及 ZIP 中央目录。CPU 只下载这个带独立校验的区间。
data = json.loads(manifest.read_text("ascii"))
with zipfile.ZipFile(src/"models.zip") as z:
    visual = [f for f in z.infolist() if not f.filename.startswith("hf/")]
    start = min(f.header_offset for f in visual)
    if any(f.header_offset >= start and f.filename.startswith("hf/") for f in z.infolist()):
        raise ValueError("模型包顺序不支持视觉分片，请将视觉权重排在末尾")
    digest = hashlib.sha256()
    with (src/"models.zip").open("rb") as f:
        f.seek(start)
        for chunk in iter(lambda: f.read(4 << 20), b""):
            digest.update(chunk)
    total = data["models"]["size"]
    data["vision"] = dict(size=total-start, unpack=sum(f.file_size for f in visual),
                          sha256=digest.hexdigest(), offset=start, total=total)
if (out/"cpu.zip").exists():
    cpu = out/"cpu.zip"
    with zipfile.ZipFile(cpu) as z:
        unpack = sum(f.file_size for f in z.infolist())
    with cpu.open("rb") as f:
        digest = hashlib.sha256()
        for block in iter(lambda: f.read(4 << 20), b""):
            digest.update(block)
    data["cpu"] = dict(size=cpu.stat().st_size, unpack=unpack, sha256=digest.hexdigest())
assets = json.loads((HERE / "release_assets.json").read_bytes())
data["board_cpu_2025_4"] = assets["board_cpu_2025_4"]
manifest.write_text(json.dumps(data, indent=2), encoding="ascii")

app_version = args.version.strip() or datetime.datetime.now().strftime("%Y.%m.%d.%H%M")
with zipfile.ZipFile(src/"app.zip") as z, zipfile.ZipFile(out/"client.zip","w",zipfile.ZIP_DEFLATED) as w:
    paths = set(z.namelist())
    # 旧包只用于补齐静态资源，新增的业务模块必须自动随包发布。
    tracked = subprocess.check_output(
        ["git", "ls-files", "-z", "steps", "client/app", "client/web"], cwd=ROOT
    ).decode("utf8").split("\0")
    paths.update(n for n in tracked if n.endswith((".py", ".html", ".js", ".css"))
                 and not any(part.startswith("test") for part in Path(n).parts)
                 and not n.endswith(("/dsh_worker_server.py", "/asr_gateway.py", "/filetrans_api.py", "/dsh_gateway.py")))
    paths.update({
        "steps/02_asr/asr_api.py",
        "steps/02_asr/asr_cuda_graph.py",
        "steps/02_asr/filetrans.py",
        "steps/06b_content_review/review_policy.py",
        "steps/06_dsh_writer/remote_dsh_client.py",
        "steps/06_dsh_writer/dsh_writer.py",
        "steps/06_dsh_writer/assemble_sections.py",
        "steps/06_dsh_writer/numeric_evidence.py",
        "steps/06_dsh_writer/keypoints.py",
        "steps/06_dsh_writer/slide_context.py",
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
        "steps/06_dsh_writer/web_evidence.py",
        "steps/06_dsh_writer/chapter_writer.py",
        "steps/06_dsh_writer/efficient_writer.py",
        "steps/06_dsh_writer/AGENTS.md",
        "steps/06_dsh_writer/dsh_patch.yml",
        "steps/06_json_to_tex/content_inventory.py",
        "steps/06_json_to_tex/course_ledger.py",
        "steps/06_json_to_tex/section_complexity.py",
        "steps/06_json_to_tex/stage_guard.py",
        "steps/06_json_to_tex/structured_writer.py",
        "client/app/editions.py",
        "client/web/js/editions.js",
        "client/app/ondemand.py",
        "client/app/generation_lease.py",
        "client/app/lecture_publish.py",
        "client/app/student_storage.py",
        "client/app/updater.py",
    })
    for n in sorted(paths):
        f = ROOT/n if n != "verify.py" else HERE/n
        if f.is_file():
            if re.search(rb"10\.129\.80\.196|sk-[\w-]{24,}|l2t_a_[\w-]{16,}|BEGIN .*PRIVATE KEY-----", f.read_bytes()):
                raise ValueError("疑似私密配置 "+n)
            w.write(f, n)
        else:
            raise FileNotFoundError(f)
    w.write(manifest,"assets.json")
    w.write(HERE/"online_start.py","online_start.py")
    w.writestr("app_version.txt", app_version + "\n")
# 恢复程序必须独立于可热替换的 client.zip。
with zipfile.ZipFile(out/"boot.zip", "w", zipfile.ZIP_DEFLATED) as boot:
    boot.write(HERE/"update_boot.py", "update_boot.py")
    boot.write(ROOT/"client/app/updater.py", "recovery.py")
import runpy
runpy.run_path(str(ROOT/"client/app/updater.py"))["_validate_zip"](out/"client.zip")
csc = Path(os.environ["WINDIR"])/"Microsoft.NET/Framework64/v4.0.30319/csc.exe"
subprocess.run([csc, "/nologo", "/target:winexe", "/platform:x64", "/codepage:65001",
                "/r:System.IO.Compression.dll", "/r:System.IO.Compression.FileSystem.dll",
                "/resource:boot.zip,boot", "/resource:desktop.zip,desktop", "/resource:client.zip,client",
                "/out:记学.exe", HERE/"Online.cs"], cwd=out, check=True)
print(out/"记学.exe")
