"""使用经过校验的双架构轻量版作为底包，生成待签名资源、镜像脚本和独立热更新。"""
import argparse
import base64
from hashlib import sha256
import json
from pathlib import Path
import plistlib
import shutil
import subprocess
import sys
import tempfile
import zipfile

ROOT = Path(__file__).resolve().parents[2]
PREFIX = "/jixue-assets/v1/mac/"

if not __package__:
    sys.path.insert(0, str(ROOT))
from deploy import mac_package


def pack(path, files):
    with zipfile.ZipFile(path, "w") as z:
        for name, data in sorted(files.items()):
            info = zipfile.ZipInfo(name)
            # 固定为已发布脚本包的 ZIP 元数据，跨平台重打包不会改变组件缓存键。
            info.create_system = 0
            z.writestr(info, data, compress_type=zipfile.ZIP_DEFLATED)


def source(rel):
    # 延用 20001 的换行，避免 Git 检出方式改变组件摘要、触发整套模型重装。
    path = ROOT / rel
    if path.suffix == ".py":
        return path.read_text(encoding="utf8").replace("\n", "\r\n").encode("utf8")
    return path.read_bytes()


def install_sources(root, shared, scripts):
    # 旧底包的桌面与引擎均缺少后续增加的依赖。沿用 CI 的文件筛选和源码检查。
    with tempfile.TemporaryDirectory() as tmp:
        sources = mac_package.build_sources(Path(tmp) / "sources.zip")
    local = shared["local"]
    if mac_package.USAGE in local:
        original = (root / mac_package.USAGE).read_bytes()
        for name, data in mac_package.usage_update(local, original, sources).items():
            target = root / name
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(data)
    for name, data in sources.items():
        if name in local or not (name.startswith("client/") or name in mac_package.MODULES):
            continue
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
    # 保留原有组件校验清单，所有脚本变动写入随包签名的覆盖层。
    engine = dict(scripts)
    engine.update({name: (root / name).read_bytes() for name in local
                   if name.startswith("steps/") and name.endswith(".py")})
    for name, data in mac_package.engine_updates(engine, sources):
        target = root / name
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)


def build(base, dest, version, key, openssl):
    dest.mkdir(parents=True, exist_ok=True)
    c = base/"Contents"
    resources = c/"Resources"
    signatures = plistlib.loads((c/"_CodeSignature/CodeResources").read_bytes())["files2"]
    for name, spec in signatures.items():
        if sha256((c/name).read_bytes()).digest() != spec["hash2"]:
            raise ValueError(name)
    app = dest/"记学.app"
    if not app.exists():
        shutil.copytree(base, app)
    r = app/"Contents/Resources"
    doc = json.loads((resources/"online.json").read_bytes())
    shared = doc["shared"]
    for arch in ("arm64", "x86_64"):
        for group in doc[arch].values():
            for asset in group.values():
                if asset["url"].startswith("https://"):
                    asset["url"] = PREFIX + asset["sha256"]
                if not asset["url"].startswith("/jixue-assets/v1/"):
                    raise ValueError("组件必须由入口机托管")
    with zipfile.ZipFile(resources/"scripts.zip") as z:
        scripts = {name:z.read(name) for name in shared["scripts"]}
    # 导出使用与制稿相同的脚本目录。缺少动态导入的模块时禁止发布。
    for rel in ("steps/06_json_to_tex/table_safety.py", "steps/06_json_to_tex/figure_numbering.py",
                "steps/07_tex_to_pdf/tex_to_pdf.py", "steps/07_tex_to_pdf/pdf_check.py"):
        if rel in shared["local"]:
            content, expected = (r/rel).read_bytes(), shared["local"][rel]
        else:
            content, expected = scripts.get(rel), shared["scripts"].get(rel)
        if not content or sha256(content).hexdigest() != expected:
            raise ValueError(f"底包排版脚本缺失或校验失败：{rel}")
    detect = "steps/01_wholeboard_capture/detect_board.py"
    scripts[detect] = source(detect)
    install_sources(r, shared, scripts)
    shared["scripts"] = {k:sha256(v).hexdigest() for k,v in scripts.items()}
    pack(r/"scripts.zip", scripts)
    script = (r/"scripts.zip").read_bytes()
    digest = sha256(script).hexdigest()
    (dest/digest).write_bytes(script)
    shared["engine"]["package"].update(sha256=digest, size=len(script), url=PREFIX+digest)
    (r/"online.json").write_text(json.dumps(doc, ensure_ascii=False, sort_keys=True), encoding="utf8")
    (r/"mac_version").write_text(str(version))
    import ast
    config = ast.parse((r/"client/app/config.py").read_text(encoding="utf8"))
    origin = next(ast.literal_eval(n.value) for n in config.body if isinstance(n,ast.Assign)
                  and getattr(n.targets[0],"id","")=="STUDENT_GATEWAY")
    (r/"mac_origin").write_text(origin)
    info = app/"Contents/Info.plist"
    d = plistlib.loads(info.read_bytes())
    d.update(CFBundleShortVersionString="0.2.0",CFBundleVersion=str(version))
    info.write_bytes(plistlib.dumps(d))
    files = {p.relative_to(r).as_posix():p.read_bytes() for folder in ("client","steps")
             for p in (r/folder).rglob("*") if p.is_file() and "__pycache__" not in p.parts}
    for name in ("gateway_access.py", "online.json", "scripts.zip", "tex-extra.zip"):
        files[name] = (r/name).read_bytes()
    pack(dest/"mac-update.zip", files)
    data = (dest/"mac-update.zip").read_bytes()
    msg = dict(channel="mac-1",version=version,sha256=sha256(data).hexdigest(),size=len(data))
    sig = subprocess.run([openssl,"dgst","-sha256","-sign",str(key)],
                         input=json.dumps(msg,sort_keys=True).encode(),capture_output=True,check=True)
    msg["signature"] = base64.b64encode(sig.stdout).decode()
    (dest/"latest.json").write_text(json.dumps(msg))
    print(digest, msg["sha256"])


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("base",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("version",type=int)
    p.add_argument("key",type=Path)
    p.add_argument("--openssl",default="openssl")
    build(**vars(p.parse_args()))
