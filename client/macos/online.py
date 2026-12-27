"""通用 Mac 客户端的组件安装器。打开工作台时只设置路径，任务开始后才触网。"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
import fcntl
import gzip
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import platform
import shutil
import stat
import tarfile
import tempfile
import time
from zipfile import ZipFile

from app.config import GATEWAY_CERT, STUDENT_GATEWAY
from app.ondemand import _ZipSlice
from .fetch_asset import fetch

ROOT = Path(__file__).resolve().parents[2]
USAGE = "client/app/usage.py"
USAGE_DIGEST = "client/macos/usage.sha256"
GROUPS = {
    "media": ("media",),
    # 重排与制稿共用编译器及其 06 辅助模块。engine 仅从内置脚本解包。
    "tex": ("tex", "engine"),
    "asr": ("media", "engine", "core"),
    "audio": ("media", "tex", "engine", "core"),
    "generate": ("media", "tex", "engine", "core", "vision"),
}
TITLES = {"sense": "本地语音识别 SenseVoiceSmall", "media": "视频工具", "tex": "中文排版", "core": "基础运行库",
          "engine": "制稿脚本", "vision": "视觉模型与运行库"}


def _manifest():
    data = (ROOT / "online.json").read_bytes()
    arch = platform.machine()
    if arch not in ("arm64", "x86_64"):
        raise RuntimeError("无法识别这台 Mac 的处理器。")
    doc = json.loads(data)
    spec = {**doc["shared"], **doc[arch]}
    # 20008 把桌面记账模块也列在制稿清单里。新摘要与模块一起随 Mac 更新包验签，
    # 仅对这个固定路径生效。旧包没有单独的摘要，继续严格校验原始清单。
    marker = ROOT / USAGE_DIGEST
    local = spec.get("local", {})
    if marker.is_file() and USAGE not in local:
        raise RuntimeError("应用用量模块与组件清单不一致。")
    if USAGE in local:
        expected = marker.read_text("ascii") if marker.is_file() else local[USAGE]
        if hashlib.sha256((ROOT / USAGE).read_bytes()).hexdigest() != expected:
            raise RuntimeError("应用用量模块校验失败，请重新解压记学。")
        spec["local"] = {**local, USAGE: expected}
    return arch + "-" + hashlib.sha256(data).hexdigest()[:16], spec


def configure(support):
    version, _ = _manifest()
    home = support / "组件" / version
    media, tex = home / "media", home / "tex"
    os.environ.update(TECTONIC=str(tex / "tectonic"), TECTONIC_CACHE_DIR=str(tex / "cache"),
                      LECTURE_FFMPEG=str(media / "ffmpeg"), LECTURE_FFPROBE=str(media / "ffprobe"),
                      PATH=os.pathsep.join([str(media), str(tex), os.environ.get("PATH", os.defpath)]))


def self_test():
    """轻量客户端自检仅验证内置组件，不因自检或打开工作台联网。"""
    _, spec = _manifest()
    with ZipFile(ROOT / "scripts.zip") as backup, ZipFile(ROOT / "tex-extra.zip") as fonts:
        if fonts.testzip() is not None:
            raise RuntimeError("内置字体包校验失败")
        for name, digest in spec["scripts"].items():
            if hashlib.sha256(backup.read(name)).hexdigest() != digest:
                raise RuntimeError("脚本备份校验失败")
    print("记学通用版桌面组件已就绪，首次生成时自动安装制稿组件。", flush=True)


def _check(cancel):
    if cancel is not None and cancel.is_set():
        raise InterruptedError("已取消组件安装，再次生成时会继续。")


@contextmanager
def _lock(home, cancel):
    home.mkdir(parents=True, exist_ok=True, mode=0o700)
    with (home / "install.lock").open("a+b") as lock:
        while True:
            _check(cancel)
            try:
                fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
                break
            except BlockingIOError:
                time.sleep(.25)
        yield


def _copy(stream, path, cancel, executable=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as out:
        while buf := stream.read(1 << 20):
            _check(cancel)
            out.write(buf)
    if executable:
        path.chmod(0o755)


def _safe(name):
    item = PurePosixPath(name)
    if not item.parts or item.is_absolute() or ".." in item.parts or "\\" in name:
        raise ValueError("组件文件路径无效")
    return item


def _wheel(archive, dest, cancel):
    # 只安装库文件，不执行安装脚本，不在用户电脑上调用 pip 或构建编译器。
    with ZipFile(archive) as z:
        for member in z.infolist():
            name = _safe(member.filename)
            if member.is_dir() or member.filename.startswith("torch/include/"):
                continue
            if stat.S_ISLNK(member.external_attr >> 16):
                raise ValueError("不支持带链接的依赖")
            if name.parts[0].endswith(".data"):
                if name.parts[1] not in ("purelib", "platlib"):
                    continue
                name = PurePosixPath(*name.parts[2:])
            with z.open(member) as stream:
                _copy(stream, dest / name, cancel, bool(member.external_attr >> 16 & 0o111))


def _engine(dest, spec, package, cancel):
    # 校内客户端包有保留期限。只采用与本次 main 逐文件一致的脚本，旧包下线则用内置压缩备份。
    with ZipFile(package or ROOT / "scripts.zip") as z:
        for name, digest in spec["scripts"].items():
            _check(cancel)
            content = z.read(name)
            if hashlib.sha256(content).hexdigest() != digest:
                raise RuntimeError("制稿脚本版本与应用不一致，已停止安装。")
            path = dest / _safe(name)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(content)
    for name, digest in spec["local"].items():
        if hashlib.sha256((ROOT / _safe(name)).read_bytes()).hexdigest() != digest:
            raise RuntimeError("应用文件损坏，请重新解压记学。")
        target = dest / name
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(ROOT / name, target)
    for module in _overrides():
        rel = module.relative_to(ROOT / "steps/mac_overlay")
        target = dest / rel
        new_module = rel.parts[0] == "steps" and rel.suffix == ".py"
        if module.is_symlink() or target.is_symlink() or (not target.is_file() and not new_module):
            raise RuntimeError("引擎补丁与原始脚本不匹配")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(module, target)
    for name in ("models", "mobileclip2_b.ts", "yoloe-26s-seg.pt"):
        (dest / name).symlink_to(Path("..") / "vision" / name)


def _tex(dest, paths, spec, cancel):
    with tarfile.open(paths["tectonic"]) as archive, archive.extractfile("tectonic") as stream:
        _copy(stream, dest / "tectonic", cancel, True)
    with ZipFile(paths["fonts"]) as resources, ZipFile(ROOT / "tex-extra.zip") as extra:
        for target, (member, digest) in spec["tex_files"].items():
            _check(cancel)
            data = resources.read(member) if member else extra.read(target)
            if hashlib.sha256(data).hexdigest() != digest:
                raise RuntimeError("中文排版资源损坏。")
            out = dest / "cache" / _safe(target)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(data)


def _models(dest, paths, spec, cancel):
    with ZipFile(paths["clip"]) as z:
        for name in z.namelist():
            if not name.endswith("/") and ("/clip/" in name or name.endswith("/LICENSE")):
                with z.open(name) as stream:
                    _copy(stream, dest / "site/clip" / _safe(name).name, cancel)
    with paths["models"].open("rb") as f, ZipFile(_ZipSlice(f, spec["vision"]["models"]["offset"])) as z:
        for name, digest in spec["models"].items():
            path = dest / _safe(name)
            with z.open(name) as stream:
                _copy(stream, path, cancel)
            with path.open("rb") as stream:
                if hashlib.file_digest(stream, "sha256").hexdigest() != digest:
                    raise RuntimeError("视觉模型与当前客户端不匹配。")


def _install(group, dest, cache, spec, log, cancel):
    assets = spec[group]
    def obtain(pair):
        key, asset = pair
        try:
            path = fetch(asset, cache, log if asset["size"] >= 10**7 else lambda _: None,
                         cancel, cert=GATEWAY_CERT, campus=STUDENT_GATEWAY)
        except RuntimeError as exc:
            raise RuntimeError(f"{asset['label']} 安装失败。{exc}") from exc
        return key, path

    if group == "engine":
        # 使用已随热更新验签的内置脚本备份，避免为本地补丁重复请求网关。
        paths = {"package": None}
    else:
        with ThreadPoolExecutor(max_workers=4) as pool:
            paths = dict(pool.map(obtain, assets.items()))
    _check(cancel)
    log("正在安装" + TITLES[group])
    with tempfile.TemporaryDirectory(dir=dest.parent) as tmp:
        stage = Path(tmp) / "ready"
        stage.mkdir()
        if group == "media":
            for tool in ("ffmpeg", "ffprobe"):
                with gzip.open(paths[tool]) as stream:
                    _copy(stream, stage / tool, cancel, True)
        elif group == "sense":
            for key in ("sherpa-onnx", "sherpa-onnx-core"):
                _wheel(paths[key], stage / "site", cancel)
            needed = {"tokens.txt", "model.int8.onnx", "LICENSE"}
            with tarfile.open(paths["model"], "r|bz2") as archive:
                for member in archive:
                    _check(cancel)
                    name = _safe(member.name).name
                    if member.isfile() and name in needed:
                        with archive.extractfile(member) as stream:
                            _copy(stream, stage / name, cancel)
                        needed.remove(name)
            if needed:
                raise ValueError("本地语音模型不完整")
            (stage / "NOTICE").write_text(
                "SenseVoiceSmall (Alibaba Group, FunASR), int8 ONNX conversion by k2-fsa/sherpa-onnx\n"
                "https://github.com/k2-fsa/sherpa-onnx/releases/tag/asr-models\n"
                "https://github.com/modelscope/FunASR/blob/main/MODEL_LICENSE\n", encoding="utf8")
        elif group == "tex":
            _tex(stage, paths, spec, cancel)
        elif group == "engine":
            _engine(stage, spec, paths["package"], cancel)
        else:
            for label, archive in paths.items():
                if label not in ("models", "clip"):
                    _wheel(archive, stage / "site", cancel)
            if group == "vision":
                _models(stage, paths, spec, cancel)
        _check(cancel)
        # 缺件时可重建整组。只有完整目录才会在约定位置出现。
        # Tectonic 会在排版时更新宏包索引，不把可变索引的长度作为重装条件。
        index = {str(p.relative_to(stage)): p.stat().st_size for p in stage.rglob("*")
                 if not p.is_symlink() and p.is_file()
                 and (group != "tex" or p.name == "tectonic" or "files" in p.relative_to(stage).parts)}
        (stage / ".installed").write_text(json.dumps(index), encoding="utf8")
        if dest.exists():
            dest.rename(Path(tmp) / "damaged")
        stage.rename(dest)
    for path in paths.values():
        if path:
            path.unlink(missing_ok=True)


def _overrides():
    # 提示词和词表变化也要生成新引擎目录，避免回滚时读取新版资源。
    return sorted(p for p in (ROOT / "steps/mac_overlay").rglob("*")
                  if p.is_file() and p.suffix in {".py", ".txt", ".json"})


def _engine_name():
    # 新旧版本可以独立启动，热更新回滚时也不会加载新脚本。
    key = hashlib.sha256()
    marker = ROOT / USAGE_DIGEST
    if marker.is_file():
        key.update(USAGE_DIGEST.encode())
        key.update(marker.read_bytes())
    for module in _overrides():
        key.update(module.relative_to(ROOT).as_posix().encode())
        key.update(hashlib.sha256(module.read_bytes()).digest())
    return "engine-" + key.hexdigest()[:16]


def _ready(dest):
    try:
        if dest.name.startswith("engine-") and not all((dest / n).is_symlink() for n in
                                              ("models", "mobileclip2_b.ts", "yoloe-26s-seg.pt")):
            return False
        if dest.name.startswith("engine-") and (ROOT / USAGE_DIGEST).is_file():
            if (dest / USAGE).read_bytes() != (ROOT / USAGE).read_bytes():
                return False
        files = json.loads((dest / ".installed").read_text(encoding="utf8"))
        return bool(files) and all((dest / name).stat().st_size == size for name, size in files.items())
    except (OSError, ValueError, AttributeError):
        return False


def _sync_engine_modules(engine):
    # 从签名更新包修补已有引擎，保留 online.json 的版本键和大组件缓存。
    steps = engine / "steps"
    if engine.is_symlink() or steps.is_symlink():
        raise RuntimeError("制稿脚本目录异常，请检查组件目录。")
    for name in ("figure_schema.py", "config_center.py"):
        data = (ROOT / "steps" / name).read_bytes()
        target = steps / name
        if not target.is_symlink() and target.is_file() and target.read_bytes() == data:
            continue
        with tempfile.TemporaryDirectory(dir=steps) as tmp:
            staged = Path(tmp) / name
            staged.write_bytes(data)
            os.replace(staged, target)


def _prepare_speech(home, spec, log, cancel, reserve):
    """解压离线模型的同时准备视觉和排版组件。若清单有重叠则隔离下载缓存。"""
    try:
        data = (ROOT / "client/macos/sense_assets.json").read_bytes()
        assets = json.loads(data)[platform.machine()]
        folder = home / ("sense-" + hashlib.sha256(data).hexdigest()[:16])
        if not _ready(folder):
            if shutil.disk_usage(home).free < reserve + (600 << 20):
                raise OSError("语音组件空间不足")
            size = sum(a["size"] for a in assets.values())
            log(f"首次使用本地转写，准备 SenseVoiceSmall（约 {size/1e6:.0f} MB）")
            # 旧版未完成的语音包继续从原目录断点下载。
            taken = {a["sha256"] for g in GROUPS["generate"] for a in spec[g].values()}
            conflict = any(a["sha256"] in taken for a in assets.values())
            cache = home / ("语音下载" if conflict else "下载")
            _install("sense", folder, cache, {"sense": assets}, log, cancel)
        return folder
    except InterruptedError:
        raise
    except (OSError, RuntimeError, ValueError, KeyError, tarfile.TarError) as exc:
        _check(cancel)
        log(f"本地语音组件不可用（{type(exc).__name__}），本次改用 Filetrans")
        return None


def ensure(name, log, cancel):
    version, spec = _manifest()
    home = Path(os.environ["JIXUE_CONFIG_DIR"]) / "组件" / version
    cache = home / "下载"
    with _lock(home, cancel):
        targets = {g: home / g for g in GROUPS[name]}
        targets["engine"] = home / _engine_name()
        todo = [group for group in GROUPS[name] if not _ready(targets[group])]
        size = sum(a["size"] for g in todo if g != "engine" for a in spec[g].values())
        reserve = size * 4 + (256 << 20) if size else 0
        if reserve and shutil.disk_usage(home).free < reserve:
            raise RuntimeError(f"安装组件的空间不足，请先预留 {reserve/1e9:.1f} GB。")
        sites = [str(home / g / "site") for g in GROUPS[name] if g in ("core", "vision")]
        result = {"JIXUE_ENGINE": str(targets["engine"])}
        with ThreadPoolExecutor(max_workers=1) as pool:
            speech = (pool.submit(_prepare_speech, home, spec, log, cancel, reserve)
                      if "core" in GROUPS[name] else None)
            if size:
                log(f"基础组件下载约 {size / 1e6:.0f} MB，支持断点续传。")
            for i, group in enumerate(todo, 1):
                log(f"准备{TITLES[group]}（{i}/{len(todo)}）")
                _install(group, targets[group], cache, spec, log, cancel)
            if "engine" in GROUPS[name]:
                _sync_engine_modules(targets["engine"])
            folder = speech.result() if speech else None
        _check(cancel)
        if folder:
            sites.append(str(folder / "site"))
            result["JIXUE_SENSE_DIR"] = str(folder)
        if todo:
            log("组件已准备好，继续当前任务。")
        result["PYTHONPATH"] = os.pathsep.join(sites)
        return result
