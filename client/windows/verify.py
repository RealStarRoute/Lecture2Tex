"""安装后自检。缺少排版资源时由 Tectonic 补齐，不下载模型，不调用团队 API。"""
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
for name in ("01_wholeboard_capture", "02_asr", "05_refine", "06_dsh_writer",
             "06_json_to_tex", "06b_content_review", "07_tex_to_pdf", "common"):
    sys.path.insert(0, str(root / "steps" / name))
import mixed_capture, asr_api, teaching, math_review, math_speech, math_views
import figure_selection, pdf_check, review_policy, structured_writer

assert run_pipeline._resolve_runtime_paths() == (sys.executable, sys.executable)
assert (root / "client/web/index.html").is_file()
assert (root / "steps/02_asr/assets/silero_vad_v6.onnx").is_file()

assert pipeline.native_windows_python() == Path(sys.executable)
assert transcribe._find_qwen_asr_python() == sys.executable
from app import ondemand
media_bin = ondemand.media_bin() if (root / "assets.json").is_file() else root / "tools/bin"
assert Path(transcribe._find_ffmpeg()).parent == media_bin
assert Path(transcribe._find_ffprobe()).parent == media_bin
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

if os.environ.get("L2T_CPU_ONLY") == "1":
    assert torch.ones(8).sum().item() == 8
    from detect_board import load_detector
    detector = load_detector(device="cpu")
    del detector
    assert (root / "steps/02_asr/asr_api.py").is_file()
    print("CPU + 云端语音模式", torch.__version__, flush=True)
else:
    if not torch.cuda.is_available():
        raise RuntimeError("无法使用 CUDA，请更新 NVIDIA 驱动后重试")
    assert torch.ones(8, device="cuda").sum().item() == 8
    print(torch.cuda.get_device_name(), torch.__version__, flush=True)
if os.environ.get("L2T_CPU_ONLY") != "1":
    from qwen_asr import Qwen3ASRModel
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
    # 用真实导言区预热共用宏包，避免多个章节并发缺包时反复请求模型重写。
    from tex_preamble import render_preamble
    header = render_preamble(title="讲义", author="", provenance="", ts_macros="")
    tex.write_text(header + r"""
\section{验证}
\begin{example}中文公式 $\bm{x}^2 \xlongequal{a} \cancel{1}$\end{example}
\end{document}""", encoding="utf8")
    tex.with_suffix(".pdf").unlink()
    engine = summary_pdf._find_tectonic()
    for flags in (["--only-cached"], []):
        result = subprocess.run([engine, *flags, str(tex)], cwd=tmp, timeout=240)
        if result.returncode == 0 and tex.with_suffix(".pdf").is_file():
            break
    else:
        raise RuntimeError("讲义排版资源未就绪，请检查网络后重新准备")
print("原生环境验证通过")
