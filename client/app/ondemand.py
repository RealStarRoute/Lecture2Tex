"""学生版按需安装。启动和能力探测不触发下载，执行任务时按需准备。"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import time
import zipfile

from .config import GATEWAY_CERT, STUDENT_GATEWAY

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".packages"
LABELS = {"cpu": "CPU 运行库", "vision": "视觉模型", "media": "视频工具", "tex": "PDF 排版工具", "runtime": "CUDA 运行库", "models": "语音与视觉模型"}
BOARD_CPU = "board_cpu_2025_4"
LABELS[BOARD_CPU] = "CPU 板书加速组件"
REQUIRED = {
    BOARD_CPU: ["python/Lib/site-packages/openvino/libs/openvino_intel_cpu_plugin.dll",
                "python/Lib/site-packages/openvino/__init__.py",
                "python/Lib/site-packages/openvino_telemetry/__init__.py"],
    "cpu": ["python/python.exe", "python/Lib/site-packages/torch", "python/Lib/site-packages/torchvision"],
    "vision": ["yoloe-26s-seg.pt", "mobileclip2_b.ts", "models/diagram_cls_v2.pt", "models/diagram_pages_yolo11s.pt", "models/diagram_ppt_yolo11s.pt", "models/diagram_v7_yolo11s.pt"],
    "media": ["tools/bin/ffmpeg.exe", "tools/bin/ffprobe.exe"],
    "tex": ["tools/bin/tectonic.exe", "tex-cache/bundles"],
    "runtime": ["python/python.exe", "python/Lib/site-packages/torch", "python/Lib/site-packages/qwen_asr"],
    "models": ["hf/hub", "yoloe-26s-seg.pt", "mobileclip2_b.ts", "models/diagram_cls_v2.pt"],
}


def mac_enabled():
    return sys.platform == "darwin" and (ROOT / "online.json").is_file()


def enabled():
    return os.name == "nt" and os.environ.get("L2T_ON_DEMAND") == "1"


def gpu_profile(output):
    choices = []
    for line in output.splitlines():
        try:
            i, name, mb, driver, cap, *free = map(str.strip, line.split(","))
            if int(driver.split(".")[0]) >= 570 and float(cap) >= 8 and i.isdigit():
                choices.append((min(int(mb), int(free[0])+512) if free else int(mb), i, name))
        except ValueError:
            continue
    if not choices:
        raise RuntimeError("本地 GPU 转写需要支持 BF16 的 NVIDIA 显卡和 CUDA 12.8 驱动。")
    mb, index, name = max(choices)
    if mb < 5500:
        raise RuntimeError("可用显存低于本地转写所需的约 6 GB。")
    return index, name, mb, 8 if mb >= 14000 else 6 if mb >= 8000 else 2


def detect():
    if os.environ.get("CUDA_VISIBLE_DEVICES") in ("", "-1"):
        raise RuntimeError("CUDA 不可用")
    exe = Path(os.environ["SystemRoot"]) / "System32/nvidia-smi.exe"
    if not exe.exists():
        exe = Path(os.environ["ProgramFiles"]) / "NVIDIA Corporation/NVSMI/nvidia-smi.exe"
    try:
        result = subprocess.check_output(
            [str(exe), "--query-gpu=index,name,memory.total,driver_version,compute_cap,memory.free",
             "--format=csv,noheader,nounits"], timeout=15, text=True, errors="replace",
            creationflags=subprocess.CREATE_NO_WINDOW, stderr=subprocess.DEVNULL)
    except (OSError, subprocess.SubprocessError) as exc:
        raise RuntimeError("未检测到可用的 NVIDIA 驱动，无法使用本地 GPU 转写。") from exc
    return gpu_profile(result)


def _check(cancel):
    if cancel is not None and cancel.is_set():
        raise InterruptedError("已取消环境准备，重新生成时将续传")


@contextlib.contextmanager
def _lock(cancel):
    import msvcrt
    CACHE.mkdir(exist_ok=True)
    with (CACHE/"install.lock").open("a+b") as f:
        f.seek(0)
        while True:
            _check(cancel)
            try:
                msvcrt.locking(f.fileno(), msvcrt.LK_NBLCK, 1)
                break
            except OSError:
                time.sleep(.4)
        try:
            yield
        finally:
            f.seek(0)
            msvcrt.locking(f.fileno(), msvcrt.LK_UNLCK, 1)


def _download(name, spec, log, cancel):
    import requests
    size = spec["size"]
    path = CACHE / (spec["sha256"]+".part")
    source = "models" if name == "vision" else name
    base, total = spec.get("offset", 0), spec.get("total", size)
    url = STUDENT_GATEWAY+"/jixue-assets/v1/"+source+".zip"
    path.touch()
    if path.stat().st_size > size:
        path.unlink()
        path.touch()
    last, failures = -1, 0
    with requests.Session() as session:
        session.trust_env = False
        while (offset := path.stat().st_size) < size:
            _check(cancel)
            end = min(offset + (128 << 20), size) - 1
            try:
                with session.get(url, stream=True, timeout=(10, 45), allow_redirects=False,
                                 verify=str(GATEWAY_CERT), headers={"Range": f"bytes={base+offset}-{base+end}",
                                 "Accept-Encoding": "identity"}) as r:
                    r.raise_for_status()
                    if r.status_code != 206 or r.headers.get("Content-Range") != f"bytes {base+offset}-{base+end}/{total}":
                        raise RuntimeError("下载服务返回的分片不匹配，请更新客户端")
                    with path.open("ab") as f:
                        for chunk in r.iter_content(1 << 20):
                            _check(cancel)
                            if f.tell()+len(chunk) > end+1:
                                raise RuntimeError("下载分片超出范围")
                            f.write(chunk)
                            percent = f.tell()*100//size
                            if percent != last:
                                log(f"正在下载{LABELS[name]} {percent}%  ·  {f.tell()/1e9:.2f}/{size/1e9:.2f} GB")
                                last = percent
                    if path.stat().st_size != end+1:
                        raise requests.ConnectionError("分片不完整")
                failures = 0
            except requests.RequestException as exc:
                if name == BOARD_CPU and exc.response is not None and exc.response.status_code == 404:
                    raise RuntimeError("入口暂未提供加速组件") from exc
                failures += 1
                if failures > 3:
                    raise RuntimeError("组件下载中断，请检查校园网连接，重试可续传。") from exc
                time.sleep(2**failures)
    log("校验"+LABELS[name])
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(4 << 20), b""):
            _check(cancel)
            digest.update(chunk)
    if digest.hexdigest() != spec["sha256"]:
        path.unlink()
        raise RuntimeError("组件完整性校验失败，已拒绝安装。请重新生成以重试。")
    return path


def _media_dir(spec):
    return CACHE / ("media-" + spec["sha256"])


def _media_present(directory):
    try:
        for rel in REQUIRED["media"]:
            # 管理员创建的文件可能可以列出，但当前用户读不了。
            with (directory / Path(rel).name).open("rb") as stream:
                if not stream.read(1):
                    return False
        return True
    except (PermissionError, FileNotFoundError, IsADirectoryError):
        return False


def media_bin(spec=None):
    """兼容旧安装，优先使用与当前资源清单对应的独立工具目录。"""
    if spec is None:
        spec = json.loads((ROOT / "assets.json").read_text("ascii"))["media"]
    current = _media_dir(spec)
    return current if current.is_dir() else ROOT / "tools/bin"


def _identical(src, dst):
    try:
        if src.stat().st_size != dst.stat().st_size:
            return False
        with src.open("rb") as a, dst.open("rb") as b:
            for chunk in iter(lambda: a.read(1 << 20), b""):
                if chunk != b.read(len(chunk)):
                    return False
            return not b.read(1)
    except (FileNotFoundError, PermissionError):
        return False


def _publish_media(stage, spec, cancel):
    # 两个程序成对发布。旧文件可能正在运行、只读或由管理员安装，不能原地覆盖。
    files = [stage / rel for rel in REQUIRED["media"]]
    if not all(f.is_file() for f in files):
        raise RuntimeError("视频工具包缺少 FFmpeg 或 FFprobe，请重试安装。")
    target = _media_dir(spec)
    if not target.exists() and all(_identical(f, ROOT / f.relative_to(stage)) for f in files):
        for f in files:
            f.unlink()
        return
    incoming = stage / "media-pair"
    incoming.mkdir()
    for f in files:
        f.replace(incoming / f.name)
    for delay in (0, .2, .5, 1, 2):
        _check(cancel)
        time.sleep(delay)
        try:
            if target.exists():
                if all(_identical(incoming / f.name, target / f.name) for f in files):
                    shutil.rmtree(incoming)
                    return
                # 不删除仍可能被其他任务引用的旧文件。
                target.rename(CACHE / ("media-old-" + stage.name))
            incoming.rename(target)
            return
        except PermissionError as exc:
            if delay == 2:
                raise RuntimeError(f"无法安装视频工具，请检查当前账户对 {CACHE} 的写入权限及安全软件记录。") from exc


def _ready(name, spec):
    flag = CACHE/(name+".ready")
    if name == "media":
        return (flag.is_file() and flag.read_text("ascii") == spec["sha256"]
                and _media_present(media_bin(spec)))
    return (flag.is_file() and flag.read_text("ascii") == spec["sha256"]
            and all((ROOT/x).exists() for x in REQUIRED[name]))


class _ZipSlice:
    """把已验签的 ZIP 尾部分片映射到原始偏移，兼容 ZIP64 目录定位。"""
    def __init__(self, stream, start):
        self.stream, self.start = stream, start

    def seek(self, pos, whence=0):
        return self.stream.seek(pos - self.start if whence == 0 else pos, whence) + self.start

    def tell(self):
        return self.stream.tell() + self.start

    def read(self, size=-1):
        return self.stream.read(size)

    def seekable(self):
        return True


def _install(name, spec, log, cancel):
    path = _download(name, spec, log, cancel)
    log("正在解压"+LABELS[name])
    bundled = {}
    if name in ("cpu", "runtime"):
        specs = json.loads((ROOT/"assets.json").read_text("ascii"))
        bundled = {n: specs[n] for n in ("media", "tex") if not _ready(n, specs[n])}
    with tempfile.TemporaryDirectory(dir=CACHE) as tmp, path.open("rb") as stream, zipfile.ZipFile(
            _ZipSlice(stream, spec["offset"]) if name == "vision" else stream) as archive:
        stage = Path(tmp)
        last = -1
        extracted = 0
        for entry in archive.infolist():
            _check(cancel)
            if name == "vision" and entry.filename.startswith("hf/"):
                continue
            if name in ("cpu", "runtime") and entry.filename.startswith(("tools/", "tex-cache/")):
                if ("media" if entry.filename.startswith("tools/bin/ff") else "tex") not in bundled:
                    continue
            archive.extract(entry, stage)
            extracted += entry.file_size
            pct = 100 * extracted // spec["unpack"]
            if pct//5 != last:
                log(f"正在解压{LABELS[name]} {pct}%")
                last = pct//5
        # 只发布校验过的固定资源，不接触客户端和课程数据。
        if name == "media" or "media" in bundled:
            _publish_media(stage, spec if name == "media" else bundled["media"], cancel)
        pending = [] if name == "media" else list(stage.iterdir())
        while pending:
            f = pending.pop()
            dst = ROOT/f.relative_to(stage)
            if f.is_dir() and dst.is_dir():
                pending.extend(f.iterdir())
            else:
                f.replace(dst)
        if name in ("cpu", "runtime"):
            (CACHE/("cpu.ready" if name == "runtime" else "runtime.ready")).unlink(missing_ok=True)
        for part, meta in {name: spec, **bundled}.items():
            (CACHE/(part+".ready")).write_text(meta["sha256"], "ascii")
    path.unlink()


def _optional_board_cpu(specs, log, cancel):
    spec = specs.get(BOARD_CPU)
    if not spec or os.environ.get("BOARDSCAN_OPENVINO") == "0":
        return
    try:
        if not _ready(BOARD_CPU, spec):
            if shutil.disk_usage(ROOT).free < (2 << 30) + spec["size"] + spec["unpack"]:
                log("磁盘空间不足，沿用原 CPU 板书检测")
                return
            _install(BOARD_CPU, spec, log, cancel)
    except InterruptedError:
        raise
    except (RuntimeError, OSError, zipfile.BadZipFile) as exc:
        log(f"CPU 板书加速组件暂不可用，沿用原模型：{exc}")


def prepare_tex_script(script: Path, log=lambda s: None) -> Path:
    """Mac 轻量版从完整的制稿脚本目录编译，其他版本沿用随包的脚本。"""
    env = ensure("tex", log)
    if not mac_enabled():
        return script
    steps = Path(env["JIXUE_ENGINE"]) / "steps"
    compiler = steps / "07_tex_to_pdf/tex_to_pdf.py"
    required = (compiler, compiler.with_name("pdf_check.py"),
                steps / "06_json_to_tex/table_safety.py", steps / "06_json_to_tex/figure_numbering.py")
    if not all(path.is_file() for path in required):
        raise RuntimeError("记学排版脚本不完整，请联网重启以获取更新。")
    return compiler


def ensure(name, log=lambda s: None, cancel=None):
    if mac_enabled():
        from macos import online
        return online.ensure(name, log, cancel)
    if not enabled():
        return {}
    full = name == "generate"
    env = {}
    if full:
        py = str(ROOT/"python/python.exe")
        try:
            index, gpu, mb, batch = detect()
            batch = 12 if mb >= 12000 else 8 if mb >= 7600 else batch
            log(f"本地生成 · {gpu} · 显存预算 {mb} MiB · 批量 {batch}")
            env.update(PY=py, L2T_PYTHON=py, ASR_PY=py, CUDA_VISIBLE_DEVICES=index,
                       ASR_BATCH=str(batch), ASR_BACKEND="local", HF_HUB_OFFLINE="1", HF_HOME=str(ROOT/"hf"))
            env.update(BOARDSCAN_NVDEC="1", BOARDSCAN_BATCH_SIZE="16" if mb >= 7500 else "8")
            gpu_tag = gpu
        except RuntimeError:
            log("未检测到满足本地加速条件的独立显卡，自动切换云端语音转写模式")
            env.update(PY=py, L2T_PYTHON=py, ASR_PY=py, CUDA_VISIBLE_DEVICES="-1",
                       ASR_BACKEND="api", ASR_MODE="filetrans", L2T_CPU_ONLY="1", ASR_BATCH="4",
                       HF_HUB_OFFLINE="1", HF_HOME=str(ROOT/"hf"))
            env.update(OMP_NUM_THREADS=str(min(6, max(1, (os.cpu_count() or 4)//2))))
            gpu_tag = "cpu-cloud-asr"
    specs = json.loads((ROOT/"assets.json").read_text("ascii"))
    model_asset = "models"
    if full and env.get("L2T_CPU_ONLY") and not _ready("models", specs["models"]):
        model_asset = "vision"
    runtime = "runtime"
    if full and env.get("L2T_CPU_ONLY") and "cpu" in specs and not _ready("runtime", specs["runtime"]):
        runtime = "cpu"
    names = [runtime, model_asset] if full else [name]
    if not full and _ready(name, specs[name]):
        return {}
    with _lock(cancel):
        missing = [n for n in names if not _ready(n, specs[n])]
        if missing:
            free = shutil.disk_usage(ROOT).free
            need = (2 << 30) + sum(specs[n]["unpack"] for n in missing)
            remaining = []
            for n in missing:
                part = CACHE/(specs[n]["sha256"]+".part")
                remaining.append(max(0, specs[n]["size"] - (part.stat().st_size if part.exists() else 0)))
            need += max(remaining)
            if free < need:
                raise RuntimeError(f"安装盘可用空间不足，请预留 {need/1e9:.1f} GB 后重试。")
            log(f"首次使用，准备下载 {sum(remaining)/1e9:.2f} GB，可断点续传")
        for n in missing:
            _install(n, specs[n], log, cancel)
        if full:
            for tool in ("media", "tex"):
                if not _ready(tool, specs[tool]):
                    _install(tool, specs[tool], log, cancel)
            if env.get("L2T_CPU_ONLY"):
                _optional_board_cpu(specs, log, cancel)
                env["OPENVINO_TELEMETRY_OPTOUT"] = "1"
            media = media_bin(specs["media"])
            env.update(LECTURE_FFMPEG=str(media / "ffmpeg.exe"), LECTURE_FFPROBE=str(media / "ffprobe.exe"),
                       PATH=str(media) + os.pathsep + str(ROOT / "tools/bin") + os.pathsep + os.environ.get("PATH", ""))
            stamp = CACHE/"verified"
            key = specs[runtime]["sha256"]+specs[model_asset]["sha256"]+gpu_tag+(ROOT/"app_version.txt").read_text("ascii")
            if missing or not stamp.is_file() or stamp.read_text("utf8") != key:
                log("正在验证运行环境和中文排版，首次验证需要几分钟")
                with (CACHE/"verify.log").open("wb") as output:
                    result = subprocess.run([py, "-Es", "-X", "utf8", "verify.py"], cwd=ROOT,
                        env={**os.environ, **env, "L2T_ON_DEMAND": "0"}, stdout=output,
                        stderr=subprocess.STDOUT, creationflags=subprocess.CREATE_NO_WINDOW, timeout=600)
                if result.returncode:
                    raise RuntimeError(f"生成环境自检失败，详见 {CACHE/'verify.log'}")
                stamp.write_text(key, "utf8")
                log("本地讲义生成环境已就绪")
    return env
