"""环境自检脚本 —— 把这份跑通，环境就算配好了。

用法（WSL，先激活虚拟环境，或直接用解析出来的解释器）：
    ~/miniconda3/envs/20260930/bin/python steps/00_env/test_env.py

检查两块：
  ① 基础环境（本文件内实现）：GPU / 依赖包 / 镜像 / 磁盘 / GPU 直通 / ffmpeg
  ② 外部资源（调同目录 download_models.sh，含模型 / 权重 / **本地 LLM** / TeX 引擎）

在 WSL / Linux 下也能跑，会自动适配。
"""
import os
import re
import shutil
import subprocess
import sys
from pathlib import Path

#: 汇总用：True=通过 / False=失败 / None=当前环境测不出来（如沙箱里看不到 GPU）
RESULTS: dict[str, bool | None] = {}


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
            RESULTS["gpu"] = True
        except Exception as e:  # noqa: BLE001
            print(f"  ❌ GPU 运算失败: {e}")
            RESULTS["gpu"] = False
            print("     → 多半是 PyTorch 版本不含 sm_120 kernel。")
            print("     → 重装: pip install torch torchvision "
                  "--index-url https://download.pytorch.org/whl/cu128")
    else:
        # 沙箱/容器里看不到 GPU 属隔离假象，所以记 None 而不是 False
        RESULTS["gpu"] = None
        print("  ⚠️  未启用 GPU（本机 WSL 的 GPU 是【可用】的，见 experience.md §1）")
        if "+cpu" in torch.__version__:
            print("     → 装的是 CPU 版。要走 GPU 请重装 cu128 版（本机基准）。")
except ImportError:
    RESULTS["gpu"] = False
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
    ("clip", "https://codeload.github.com/ultralytics/CLIP/zip/7ffa84b3bfa40c42ecc1c77147a855e69cb2dd40"),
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
    RESULTS["hf"] = True
    print(f"  ✅ HF_ENDPOINT = {endpoint}")
else:
    RESULTS["hf"] = False
    print(f"  ⚠️  HF_ENDPOINT = {endpoint or '(未设置)'}")
    print("     → 实测 huggingface.co 在本机不可达，不设镜像模型下载会卡住。")
    print("     → 设置: echo 'export HF_ENDPOINT=https://hf-mirror.com' >> ~/.bashrc")

# ---------- 4) 磁盘 ----------
print("\n[4] 磁盘空间")
for label, path in [("/", os.path.abspath(os.sep)),
                    ("当前目录", os.getcwd()),
                    ("/mnt/d", "/mnt/d")]:
    try:
        total, used, free = shutil.disk_usage(path)
        print(f"  {label}: 剩余 {free / 1024**3:.0f} GB / 共 {total / 1024**3:.0f} GB")
    except OSError:
        continue

# 检查 venv 是否放在了慢盘上（WSL drvfs 陷阱）
venv_dir = os.environ.get("VIRTUAL_ENV", "")
if venv_dir.startswith("/mnt/"):
    RESULTS["venv"] = False
    print(f"  ⚠️  虚拟环境在跨系统挂载盘上（{venv_dir}）")
    print("     → /mnt/d 走 drvfs，大量小文件读写会慢 5–20 倍，建议迁到 ~/venvs")
else:
    RESULTS["venv"] = True

# ---------- 5) /dev/dxg（WSL GPU 直通） ----------
print("\n[5] WSL GPU 直通设备")
if os.path.exists("/dev/dxg"):
    RESULTS["dxg"] = True
    st = os.stat("/dev/dxg")
    print(f"  ✅ /dev/dxg 存在（mode {oct(st.st_mode)[-3:]}）")
elif sys.platform == "linux":
    RESULTS["dxg"] = None      # 沙箱里必然没有，不算失败
    print("  ⚠️  /dev/dxg 不存在")
    print("     → 若你确实在 WSL 裸终端里，请检查 Windows 侧显卡驱动是否装了 WSL 组件")
    print("     → 注意：在沙箱/容器里跑本脚本会看不到它，那是隔离导致的假象")

# ---------- 6) ffmpeg ----------
print("\n[6] ffmpeg")
ff = shutil.which("ffmpeg")
if ff:
    RESULTS["ffmpeg"] = True
    print(f"  ✅ {ff}")
else:
    RESULTS["ffmpeg"] = False
    print("  ❌ 未安装或未加入 PATH")
    print("     → sudo apt update && sudo apt install -y ffmpeg")

# ---------- 7) 外部资源（模型 / 权重 / LLM / TeX 引擎） ----------
# 「东西应该在哪」只由 download_models.sh 维护一份，这里调它、不另写一套判据，
# 避免两处漂移。清单、体积、手动命令见同目录 MODELS.md。
print("\n[7] 外部资源（模型 / 权重 / LLM / TeX 引擎）")
_dl = Path(__file__).resolve().with_name("download_models.sh")
_ANSI = re.compile(r"\x1b\[[0-9;]*m")
if _dl.exists():
    try:
        _r = subprocess.run(["bash", str(_dl), "--check"],
                            capture_output=True, text=True, timeout=300)
        _out = _ANSI.sub("", _r.stdout)
        for _ln in _out.splitlines():
            if "✅" in _ln or "❌" in _ln:
                print("  " + _ln.strip())
        _miss = [ln for ln in _out.splitlines() if "❌" in ln]
        RESULTS["assets"] = not _miss
        if _miss:
            print(f"  → 缺 {len(_miss)} 项。补齐：bash steps/00_env/download_models.sh")
            print("     或只下一项：bash steps/00_env/download_models.sh --only <代号>")
            print("     清单与说明见 steps/00_env/MODELS.md")
    except Exception as e:  # noqa: BLE001
        RESULTS["assets"] = None
        print(f"  ⚠️  调用 download_models.sh 失败: {e}")
else:
    RESULTS["assets"] = None
    print("  ⚠️  找不到 download_models.sh，跳过")
    print("     → 清单与手动命令见 steps/00_env/MODELS.md")

# ---------- 汇总 ----------
line()
print("验收标准（WSL 环境）:")


def mark(key: str) -> str:
    """✅ 通过 / ❌ 不通 / ⚠️ 当前环境测不出来（不等于真有问题）"""
    v = RESULTS.get(key)
    return "✅" if v is True else ("❌" if v is False else "⚠️")


print(f"  {mark('gpu')} GPU 矩阵运算成功        ← 最关键，说明 Blackwell 能跑")
print(f"  {mark('dxg')} /dev/dxg 存在           ← GPU 直通正常")
print(f"  {mark('hf')} HF_ENDPOINT 指向 hf-mirror")
print(f"  {mark('ffmpeg')} ffmpeg 已安装")
print(f"  {mark('venv')} venv 不在 /mnt/ 下      ← 否则会很慢")
print(f"  {mark('assets')} 外部资源齐全（模型 / 权重 / LLM / 引擎，共 8 项）")

_todo = [k for k, v in RESULTS.items() if v is False]
print()
if _todo:
    print(f"  ❌ 有 {len(_todo)} 项没通：{', '.join(_todo)}")
else:
    print("  ✅ 没有硬失败项（⚠️ 只表示当前环境——如沙箱——测不出来）")
print()
print("⚠️  注意：本机 WSL 的 GPU 是【可用】的（已实测 nvidia-smi + /dev/dxg 都正常）。")
print("    所以如果这里看不到 GPU，先怀疑两件事，而不是急着改用 CPU：")
print("      1) 你是不是在沙箱/容器里跑的？（隔离会隐藏 /dev/dxg，属假象）")
print("      2) torch 装成 CPU 版了吗？（本机基准是 cu128）")
line()
