"""环境自检脚本 —— 把这份跑通，环境就算配好了。

用法（Windows PowerShell，先激活虚拟环境）：
    python test_env.py

在 WSL / Linux 下也能跑，会自动适配。
"""
import os
import shutil
import sys


def line():
    print("=" * 56)


line()
print(f"Python: {sys.version.split()[0]}")
print(f"平台  : {sys.platform}")
print(f"解释器: {sys.executable}")
line()

# ---------- 1) PyTorch + GPU ----------
print("\n[1] PyTorch 与 GPU")
try:
    import torch

    print(f"  PyTorch : {torch.__version__}")
    cuda_ok = torch.cuda.is_available()
    print(f"  CUDA 可用: {cuda_ok}")

    if cuda_ok:
        print(f"  显卡    : {torch.cuda.get_device_name(0)}")
        total = torch.cuda.get_device_properties(0).total_memory / 1024**3
        print(f"  显存    : {total:.1f} GB")

        # 真正跑一次矩阵乘法。
        # Blackwell(sm_120) 的关键检查：老版本 PyTorch 的预编译包
        # 没有对应 kernel，会在这一步抛 "no kernel image is available"。
        try:
            x = torch.randn(1000, 1000, device="cuda")
            y = float((x @ x).sum())
            print(f"  ✅ GPU 矩阵运算成功 (结果 {y:.2f})")
        except Exception as e:  # noqa: BLE001
            print(f"  ❌ GPU 运算失败: {e}")
            print("     → 多半是 PyTorch 版本不含 sm_120 kernel。")
            print("     → 重装: pip install torch torchvision "
                  "--index-url https://download.pytorch.org/whl/cu128")
    else:
        print("  ⚠️  未启用 GPU，将使用 CPU（慢但可用，见 环境搭建.md §6）")
        if "+cpu" in torch.__version__:
            print("     → 装的是 CPU 版。要走 GPU 请重装 cu128 版。")
except ImportError:
    print("  ❌ 未安装 PyTorch")
    print("     → pip install torch torchvision "
          "--index-url https://download.pytorch.org/whl/cu128")

# ---------- 2) 其他依赖 ----------
print("\n[2] 依赖包")
for mod, hint in [
    ("cv2", "opencv-python"),
    ("numpy", "numpy"),
    ("sympy", "sympy"),
    ("ultralytics", "ultralytics"),          # YOLOE-26 黑板检测
    ("faster_whisper", "faster-whisper"),
    ("transformers", "transformers"),
    ("requests", "requests"),
    ("tqdm", "tqdm"),
]:
    try:
        __import__(mod)
        print(f"  ✅ {mod}")
    except ImportError:
        print(f"  ❌ {mod} 未安装  → pip install {hint}")

# ---------- 3) HuggingFace 镜像 ----------
print("\n[3] HuggingFace 镜像")
endpoint = os.environ.get("HF_ENDPOINT", "")
if "hf-mirror" in endpoint:
    print(f"  ✅ HF_ENDPOINT = {endpoint}")
else:
    print(f"  ⚠️  HF_ENDPOINT = {endpoint or '(未设置)'}")
    print("     → 实测 huggingface.co 在本机不可达，不设镜像模型下载会卡住。")
    print('     → 设置: setx HF_ENDPOINT "https://hf-mirror.com"')

# ---------- 4) 磁盘 ----------
print("\n[4] 磁盘空间")
for label, path in [("项目盘", os.path.abspath(os.sep)),
                    ("当前目录", os.getcwd())]:
    try:
        total, used, free = shutil.disk_usage(path)
        print(f"  {label}: 剩余 {free / 1024**3:.0f} GB / 共 {total / 1024**3:.0f} GB")
        break
    except OSError:
        continue
# Windows 下额外报告 D: 盘
if sys.platform == "win32":
    for drive in ("D:\\", "C:\\"):
        try:
            _, _, free = shutil.disk_usage(drive)
            print(f"  {drive} 剩余 {free / 1024**3:.0f} GB")
        except OSError:
            pass

# ---------- 5) ffmpeg ----------
print("\n[5] ffmpeg")
ff = shutil.which("ffmpeg")
if ff:
    print(f"  ✅ {ff}")
else:
    print("  ❌ 未安装或未加入 PATH")
    print("     → 去 ffmpeg.org 下载 Windows build，把 bin 目录加入 PATH，重启终端")

# ---------- 汇总 ----------
line()
print("验收标准（Windows 原生环境）:")
print("  ✅ GPU 矩阵运算成功        ← 最关键，说明 Blackwell 能跑")
print("  ✅ HF_ENDPOINT 指向 hf-mirror")
print("  ✅ ffmpeg 已安装")
print()
print("走 CPU 回退路线时，看到「未启用 GPU」也算通过——流程能跑通才是目的。")
line()
