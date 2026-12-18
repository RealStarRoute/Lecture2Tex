"""安装后自检。只读本包资源，不下载模型，不调用团队 API。"""
import os
from pathlib import Path
import sys
import tempfile
import subprocess

root = Path(__file__).resolve().parent
assert Path(sys.executable).resolve().parent == root / "python"
sys.path.insert(0, str(root / "client"))
from app import pipeline, transcribe, summary_pdf
from client import setup_client, launch_client, server, worker
import run_pipeline

assert run_pipeline._resolve_runtime_paths() == (sys.executable, sys.executable)
assert (root / "client/web/index.html").is_file()
assert (root / "steps/02_asr/assets/silero_vad_v6.onnx").is_file()

assert pipeline.native_windows_python() == Path(sys.executable)
assert transcribe._find_qwen_asr_python() == sys.executable
assert Path(transcribe._find_ffmpeg()).parent == root / "tools/bin"
assert Path(summary_pdf._find_tectonic()).parent == root / "tools/bin"
from webview.platforms import winforms
if winforms.renderer != "edgechromium":
    raise RuntimeError("请安装 Microsoft Edge WebView2 Runtime")
import torch
import torchvision
import torchaudio
import clip
import onnxruntime
import cv2
from ultralytics.nn.text_model import build_text_model
from qwen_asr import Qwen3ASRModel

if os.environ.get("L2T_CPU_ONLY") == "1":
    assert torch.ones(8).sum().item() == 8
    assert (root / "steps/02_asr/asr_api.py").is_file()
    print("CPU + 云端语音模式", torch.__version__, flush=True)
else:
    if not torch.cuda.is_available():
        raise RuntimeError("无法使用 CUDA，请更新 NVIDIA 驱动后重试")
    assert torch.ones(8, device="cuda").sum().item() == 8
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
setup_client.models(True)
setup_client.vision(True)
setup_client.tools(True)
with tempfile.TemporaryDirectory() as tmp:
    tex = Path(tmp)/"list.tex"
    tex.write_text(r"""\documentclass[11pt]{ctexart}
\usepackage{enumitem,amsmath,amssymb,amsthm,mathtools,geometry,graphicx,adjustbox,xcolor,hyperref,ocgx2,zref-savepos,eso-pic}
\begin{document}
中文公式 $x^2$
\begin{enumerate}[label=\Alph*.,itemsep=0pt]\item 测试\end{enumerate}
\end{document}""", encoding="utf8")
    subprocess.run([summary_pdf._find_tectonic(), "--only-cached", str(tex)], check=True)
    assert tex.with_suffix(".pdf").is_file()
print("原生环境验证通过")
