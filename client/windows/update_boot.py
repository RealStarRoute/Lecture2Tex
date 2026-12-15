"""随 EXE 固定分发，候选 client.zip 无法覆盖此恢复入口。"""
import ctypes
import os
from pathlib import Path
import subprocess
import sys
import traceback
import zipfile

from recovery import recover_failed_boot, load_state, apply_package, current_version, parse_version


def start(root, run=subprocess.call):
    recover_failed_boot(root)
    cmd = [sys.executable, "-Es", "-X", "utf8", str(root / "online_start.py")]
    bundle = root / "desktop" / "bundled.zip"
    if bundle.is_file():
        with zipfile.ZipFile(bundle) as z:
            version = z.read("app_version.txt").decode("utf8").strip()
        if (parse_version(version) > parse_version(current_version(root))
                and load_state(root).get("failed_version") != version):
            apply_package(root, bundle, version=version)
    code = run(cmd + (["--updated"] if load_state(root).get("boot_trial") else []), cwd=root)
    if code == 42 and load_state(root).get("boot_trial"):
        code = run(cmd + ["--updated"], cwd=root)
    # 子进程未完成窗口加载即退出（包括导入失败）。恢复后再启动稳定版。
    if load_state(root).get("boot_trial"):
        recover_failed_boot(root)
        code = run(cmd, cwd=root)
    return code


if __name__ == "__main__":
    import msvcrt
    root = Path(__file__).resolve().parents[1]
    try:
        with (root / ".boot.lock").open("a+b") as lock:
            try:
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                ctypes.windll.user32.MessageBoxW(0, "记学已在运行，请先关闭原窗口。", "记学", 64)
                sys.exit(0)
            sys.exit(start(root))
    except Exception:
        (root / "recovery.log").write_text(traceback.format_exc(), encoding="utf8")
        ctypes.windll.user32.MessageBoxW(0, "启动恢复失败，请检查 recovery.log。", "记学", 16)
        sys.exit(1)
