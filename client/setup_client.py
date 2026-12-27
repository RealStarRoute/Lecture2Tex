"""Windows 客户端与原生讲义流水线安装入口。仅使用标准库引导。"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile
from urllib.request import urlopen
from zipfile import ZipFile

CLIENT = Path(__file__).resolve().parent
ROOT = CLIENT.parent
BIN = ROOT / "tools" / "bin"
CACHE = Path(r"D:\venvs\cache\huggingface")
CLIP = ("https://codeload.github.com/ultralytics/CLIP/zip/7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40"
        "#sha256=ea6799c740f2725175edee0881de9f354086e801dd33d4f43b17d18c8238fb54")
GUI = ["pywebview", "-r", str(CLIENT / "requirements.txt")]
TORCH_INDEX = "https://download.pytorch.org/whl/cu128"
VISION = {
    "yoloe-26s-seg.pt": "48f24206bc8680d60cbbfa296b0140da849669b9515058b72f5a945142df0654",
    "mobileclip2_b.ts": "35d7f213e4d75f38514e4656ad3cb91158bd33e3805d8ac349f23b186f66982f",
}


def run(*args):
    subprocess.run(args, check=True, cwd=ROOT)


def check_gui(py):
    run(py, "-c", "import requests, pymupdf; from webview.platforms import winforms; "
        "import sys; sys.exit(0 if winforms.renderer == 'edgechromium' else '请安装 Microsoft Edge WebView2 Runtime')")


def interpreter(name, override):
    if os.environ.get(override):
        return Path(os.environ[override])
    suffix = Path(name) / "Scripts" / "python.exe"
    installed = Path(r"D:\venvs") / suffix
    return installed if installed.is_file() else Path.home() / "venvs" / suffix


def prepare(py, check, role="client"):
    print(f"检查环境 {py}", flush=True)
    if not py.exists() and not check:
        if py.parts[-2:] != ("Scripts", "python.exe"):
            raise ValueError(f"自定义解释器不存在 {py}")
        run(sys.executable, "-m", "venv", py.parents[1])
    if not py.is_file():
        raise FileNotFoundError(py)
    if check:
        return
    pip = [py, "-m", "pip", "--disable-pip-version-check", "install", "--timeout", "90", "--retries", "3"]
    if role == "shared":
        run(*pip, "--index-url", TORCH_INDEX, "torch==2.8.0+cu128", "torchaudio==2.8.0+cu128",
            "torchvision==0.23.0+cu128")
        run(*pip, *GUI, "ultralytics>=8.4.0", "scikit-image", "httpx",
            "qwen-asr==0.0.6", "transformers==4.57.6", "accelerate", "onnxruntime",
            "soundfile", "setuptools<81", CLIP)
    elif role == "asr":
        run(*pip, "--index-url", TORCH_INDEX, "torch==2.8.0+cu128", "torchaudio==2.8.0+cu128")
        run(*pip, "qwen-asr==0.0.6", "transformers==4.57.6", "accelerate", "onnxruntime", "soundfile")
    elif role == "scinote":
        run(*pip, "--index-url", TORCH_INDEX, "torch==2.11.0+cu128", "torchvision==0.26.0+cu128")
        run(*pip, *GUI, "ultralytics>=8.4.0", "scikit-image", "onnxruntime", "httpx")
        if subprocess.call([py, "-c", "from clip import tokenize, load"], stderr=subprocess.DEVNULL):
            run(*pip, CLIP)
    else:
        run(*pip, *GUI)


def check_files(folder, files):
    for name in files:
        file = folder / name
        if not file.is_file() or not file.stat().st_size:
            raise ValueError(f"文件缺失或为空 {file}")


def _read_lx_link(path):
    """直接读取 NTFS 的 LX_SYMLINK 重解析数据，不需要启动 Linux。"""
    import ctypes as ct
    from ctypes import wintypes as w

    kernel = ct.WinDLL("kernel32", use_last_error=True)
    create = kernel.CreateFileW
    create.argtypes = [w.LPCWSTR, w.DWORD, w.DWORD, w.LPVOID, w.DWORD, w.DWORD, w.HANDLE]
    create.restype = w.HANDLE
    # OPEN_EXISTING | FILE_FLAG_OPEN_REPARSE_POINT，读取链接本身。
    handle = create(str(path), 0, 7, None, 3, 0x00200000, None)
    if handle == w.HANDLE(-1).value:
        raise ct.WinError(ct.get_last_error())
    try:
        buf = ct.create_string_buffer(16384)
        size = w.DWORD()
        if not kernel.DeviceIoControl(w.HANDLE(handle), 0x900A8, None, 0, buf, len(buf),
                                      ct.byref(size), None):
            raise ct.WinError(ct.get_last_error())
        raw = buf.raw[:size.value]
        # 8 字节重解析头 + LX 版本号 + UTF-8 目标。
        if (int.from_bytes(raw[:4], "little") != 0xA000001D
                or int.from_bytes(raw[8:12], "little") != 2):
            raise ValueError(f"不支持的模型链接格式 {path}")
        return raw[12:].decode("utf-8")
    finally:
        kernel.CloseHandle(w.HANDLE(handle))


def repair_links(snapshot):
    """WSL 的 LX_SYMLINK 在 Windows 表现为 0 字节。仅接受本模型 blobs 内的目标。"""
    for f in snapshot.iterdir():
        if getattr(f.lstat(), "st_reparse_tag", 0) != 0xA000001D:
            continue
        target = _read_lx_link(f)
        if not re.fullmatch(r"\.\./\.\./blobs/(?:[a-f0-9]{40}|[a-f0-9]{64})", target):
            raise ValueError(f"模型链接目标异常 {f}")
        blob = snapshot.parents[1] / "blobs" / Path(target).name
        if not blob.is_file() or not blob.stat().st_size or blob.resolve().parent != blob.parent.resolve():
            raise ValueError(f"模型数据不可用 {blob}")
        with tempfile.TemporaryDirectory(dir=snapshot) as tmp:
            replacement = Path(tmp) / f.name
            os.link(blob, replacement)
            os.replace(replacement, f)
        print(f"已修复 WSL 链接 {f.name}")


def check_snapshot(snapshot, sharded):
    files = ["config.json", "generation_config.json", "preprocessor_config.json",
             "tokenizer_config.json", "vocab.json", "merges.txt", "chat_template.json"]
    check_files(snapshot, files)
    if json.loads((snapshot / "config.json").read_text("utf-8")).get("model_type") != "qwen3_asr":
        raise ValueError(f"模型类型不正确 {snapshot}")
    if sharded:
        index = json.loads((snapshot / "model.safetensors.index.json").read_text("utf-8"))
        weights = set(index.get("weight_map", {}).values())
        if not weights or not all(re.fullmatch(r"model-\d+-of-\d+\.safetensors", w) for w in weights):
            raise ValueError(f"模型分片索引不正确 {snapshot}")
    else:
        weights = {"model.safetensors"}
    check_files(snapshot, weights)
    from safetensors import safe_open
    for w in weights:
        with safe_open(str(snapshot / w), framework="np") as tensors:
            if not tensors.keys():
                raise ValueError(f"权重为空 {w}")


def models(check):
    from huggingface_hub import snapshot_download
    from huggingface_hub.errors import LocalEntryNotFoundError
    for repo in ("Qwen/Qwen3-ASR-1.7B", "Qwen/Qwen3-ForcedAligner-0.6B"):
        print(f"检查语音模型 {repo}", flush=True)
        try:
            snapshot = Path(snapshot_download(repo, local_files_only=True))
            if not check:
                repair_links(snapshot)
            check_snapshot(snapshot, "ASR" in repo)
        except (LocalEntryNotFoundError, FileNotFoundError, ValueError):
            if check:
                raise
            snapshot = Path(snapshot_download(repo, allow_patterns=["*.json", "*.txt", "*.safetensors"],
                                              max_workers=2))
            check_snapshot(snapshot, "ASR" in repo)


def verify_digest(path, expected):
    with path.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != expected:
            raise ValueError(f"文件校验失败 {path}")


def download(url, path):
    print(f"下载 {url}", flush=True)
    with urlopen(url, timeout=90) as response, path.open("wb") as out:
        shutil.copyfileobj(response, out)


def vision(check):
    for name, digest in VISION.items():
        path = ROOT / name
        if check or path.exists():
            verify_digest(path, digest)
            continue
        with tempfile.TemporaryDirectory(dir=ROOT) as tmp:
            dest = Path(tmp) / name
            download(f"https://github.com/ultralytics/assets/releases/download/v8.4.0/{name}", dest)
            verify_digest(dest, digest)
            dest.rename(path)


TOOLS_TEX = (r"\documentclass[11pt]{ctexart}\usepackage{amsmath,amssymb,tikz,geometry,fancyhdr}"
             r"\begin{document}讲义 $x^2$\end{document}")


def check_media_tools(ffmpeg, ffprobe):
    for exe in (ffmpeg, ffprobe):
        subprocess.run([exe, "-version"], stdout=subprocess.DEVNULL, check=True)


def tools(check):
    search = [str(BIN)]
    if check and os.environ.get("LECTURE_FFMPEG"):
        search.insert(0, str(Path(os.environ["LECTURE_FFMPEG"]).parent))
    os.environ["PATH"] = os.pathsep.join([*search, os.environ.get("PATH", "")])
    archives = {
        "https://www.gyan.dev/ffmpeg/builds/packages/ffmpeg-9.1-essentials_build.zip": {
            "ffmpeg.exe": "ed8f66cb877087a96f5bbb40a2944f0e764f2ad8870d5cb647360d912e62bc07",
            "ffprobe.exe": "df0199f606faa88e9ad192732a7c3987acfb647663534c297772e17730611a08",
        },
        ("https://github.com/tectonic-typesetting/tectonic/releases/download/"
         "tectonic%400.17.0/tectonic-0.17.0-x86_64-pc-windows-msvc.zip"): {
            "tectonic.exe": "99ffcfdbf1ebf8bdda9e791942e3d06aedb12463fddc33f07de6f5211c8bf08d",
        },
    }
    for url, files in archives.items():
        missing = [name for name in files if not shutil.which(name)]
        if not missing:
            continue
        if check:
            raise FileNotFoundError(", ".join(missing))
        BIN.mkdir(exist_ok=True, parents=True)
        with tempfile.TemporaryDirectory(dir=BIN) as tmp:
            path = Path(tmp) / "tools.zip"
            download(url, path)
            with ZipFile(path) as z:
                for name in missing:
                    member = next(n for n in z.namelist() if Path(n).name == name)
                    dest = Path(tmp) / name
                    with z.open(member) as source, dest.open("wb") as out:
                        shutil.copyfileobj(source, out)
                    verify_digest(dest, files[name])
                    dest.rename(BIN / name)
    check_media_tools(shutil.which("ffmpeg.exe"), shutil.which("ffprobe.exe"))
    with tempfile.TemporaryDirectory() as tmp:
        tex = Path(tmp) / "test.tex"
        tex.write_text(TOOLS_TEX, encoding="utf-8")
        run(shutil.which("tectonic.exe"), *(["--only-cached"] if check else []), tex)
        check_files(tex.parent, ["test.pdf"])


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--client-only", action="store_true", help="仅安装桌面客户端")
    parser.add_argument("--check", action="store_true", help="只检查，不安装")
    parser.add_argument("--shared", action="store_true", help="ASR 和视觉共用 CUDA 环境")
    args = parser.parse_args()
    full = (ROOT / "run_pipeline.py").is_file() and not args.client_only
    if not full:
        py = Path(os.environ["LOCALAPPDATA"]) / "Lecture2TeX/venv/Scripts/python.exe"
        prepare(py, args.check)
        check_gui(py)
        print("桌面客户端检查通过，未配置本地讲义生成。")
        return

    py = interpreter("scinote", "L2T_PYTHON")
    marker = py.with_name("l2t-shared-asr")
    shared = args.shared or marker.exists()
    asr = py if shared else interpreter("asr", "ASR_PY")
    if not shared and py.resolve() == asr.resolve():
        raise ValueError("主流水线与语音识别须使用独立的 Python 环境")
    if CACHE.is_dir():
        os.environ.setdefault("HF_HOME", str(CACHE))
    os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
    prepare(py, args.check, "shared" if shared else "scinote")
    check_gui(py)
    if not shared:
        prepare(asr, args.check, "asr")
    for exe in dict.fromkeys((py, asr)):
        run(exe, "-m", "pip", "check")
        run(exe, "-c", "import torch; print(torch.__version__); torch.cuda.init()")
    run(py, "-c", "import cv2, skimage, onnxruntime, torchvision;"
        "from clip import tokenize, load; from ultralytics.nn.text_model import build_text_model")
    run(asr, "-c", "import torchaudio, onnxruntime, soundfile; from qwen_asr import Qwen3ASRModel")
    run(asr, "-c", "from client.setup_client import models; models(%s)" % args.check)
    check_files(ROOT, ["steps/02_asr/assets/silero_vad_v6.onnx", "models/diagram_cls_v2.pt",
                       "models/diagram_pages_yolo11s.pt", "models/diagram_ppt_yolo11s.pt",
                       "models/diagram_v7_yolo11s.pt"])
    vision(args.check)
    tools(args.check)
    if shared and not args.check:
        marker.touch()
    print("Windows 原生讲义环境检查通过。请在客户端确认 API 设置后启动任务。")


if __name__ == "__main__":
    try:
        main()
    except (OSError, ValueError, subprocess.CalledProcessError) as exc:
        sys.exit(f"环境配置失败，请检查上述错误后重试。{exc}")
