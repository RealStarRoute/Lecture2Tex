"""Windows 单文件版。启动和能力探测不触发下载，执行任务时按需准备。"""
from __future__ import annotations

import contextlib
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import time
import zipfile

from .config import GATEWAY_CERT, STUDENT_GATEWAY

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT / ".packages"
LABELS = {"cpu": "CPU 运行库", "vision": "视觉模型", "media": "视频工具", "tex": "PDF 排版工具", "runtime": "CUDA 运行库", "models": "语音与视觉模型"}
REQUIRED = {
    "cpu": ["python/python.exe", "python/Lib/site-packages/torch", "python/Lib/site-packages/torchvision"],
    "vision": ["yoloe-26s-seg.pt", "mobileclip2_b.ts", "models/diagram_cls_v2.pt", "models/diagram_pages_yolo11s.pt", "models/diagram_ppt_yolo11s.pt", "models/diagram_v7_yolo11s.pt"],
    "media": ["tools/bin/ffmpeg.exe", "tools/bin/ffprobe.exe"],
    "tex": ["tools/bin/tectonic.exe", "tex-cache/bundles"],
    "runtime": ["python/python.exe", "python/Lib/site-packages/torch", "python/Lib/site-packages/qwen_asr"],
    "models": ["hf/hub", "yoloe-26s-seg.pt", "mobileclip2_b.ts", "models/diagram_cls_v2.pt"],
}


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
        raise RuntimeError("本地生成需要支持 BF16 的 NVIDIA 显卡和 CUDA 12.8 驱动。请更新驱动，已有讲义仍可阅读。")
    mb, index, name = max(choices)
    if mb < 5500:
        raise RuntimeError("可用显卡总显存低于本地转写所需的约 6 GB，已跳过模型下载。仍可阅读云端讲义。")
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
        raise RuntimeError("未检测到可用的 NVIDIA 驱动，已跳过大文件下载。仍可阅读已有讲义。") from exc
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


def _ready(name, spec):
    flag = CACHE/(name+".ready")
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
        pending = list(stage.iterdir())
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


def ensure(name, log=lambda s: None, cancel=None):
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
