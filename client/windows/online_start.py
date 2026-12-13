"""随单文件客户端展开。只启动基础环境，不检测或下载模型。"""
import ctypes
import os
from pathlib import Path
import sys
import traceback

ROOT = Path(__file__).resolve().parent


def configure():
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT/"client"))
    for k in ("PYTHONPATH", "PYTHONHOME", "PY", "ASR_PY", "L2T_PYTHON", "VIRTUAL_ENV",
              "LECTURE_FFMPEG", "LECTURE_FFPROBE"):
        os.environ.pop(k, None)
    os.environ.update(L2T_ON_DEMAND="1", L2T_RUNTIME="windows", LECTURE_USAGE_SYNC_WSL="0",
                      PYTHONNOUSERSITE="1", PYTHONUTF8="1", HF_HOME=str(ROOT/"hf"), HF_HUB_OFFLINE="1",
                      TECTONIC_CACHE_DIR=str(ROOT/"tex-cache"), TECTONIC=str(ROOT/"tools/bin/tectonic.exe"),
                      PATH=str(ROOT/"tools/bin")+os.pathsep+os.environ["PATH"])


if __name__ == "__main__":
    configure()
    try:
        from app import student_storage
        student_storage.configure()
        from webview.platforms import winforms
        if winforms.renderer != "edgechromium":
            raise RuntimeError("请先安装 Microsoft Edge WebView2 Runtime")
        from client.launch_client import main
        result = main()
        if result:
            raise RuntimeError("请检查本地服务启动日志和 WebView2 运行环境。")
    except Exception as exc:
        (ROOT/"startup.log").write_text(traceback.format_exc(), encoding="utf8")
        ctypes.windll.user32.MessageBoxW(0, f"{exc}\n详情请看 {ROOT/'startup.log'}", "记学启动失败", 16)
        sys.exit(1)
