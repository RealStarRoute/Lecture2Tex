"""安装后自检。缺少讲义排版资源时由 Tectonic 补齐，不下载模型，不调用团队 API。"""
from concurrent.futures import ThreadPoolExecutor
import os
from pathlib import Path
import sys
import tempfile
import subprocess
import time

LIST_BODY = r"""
中文公式 $x^2$
\begin{enumerate}[label=\Alph*.,itemsep=0pt]\item 测试\end{enumerate}
"""
EXAMPLE = r"""
\section{验证}
\begin{example}中文公式 $\bm{x}^2 \xlongequal{a} \cancel{1}$\end{example}
\end{document}"""


def check_tex(engine, render_preamble, tools_tex):
    args = dict(title="讲义", author="", provenance="", ts_macros="")
    header = render_preamble(**args, extra_lines=(r"\usepackage{tikz,hyperref,ocgx2,zref-savepos,eso-pic}",))
    with tempfile.TemporaryDirectory() as tmp:
        def compile_sample(name, source, *, offline=True):
            tex = Path(tmp) / (name + ".tex")
            tex.write_text(source, encoding="utf8")
            flags = ["--only-cached"] if offline else []
            result = subprocess.run([engine, *flags, str(tex)], cwd=tmp, timeout=240)
            pdf = tex.with_suffix(".pdf")
            return result.returncode == 0 and pdf.is_file() and pdf.stat().st_size > 0

        # 缓存完整时只加载一次字体与宏包，同时验证中文、列表和真实讲义的数学环境。
        if compile_sample("combined", header + LIST_BODY + EXAMPLE):
            return
        # 缓存缺包或宏包组合冲突时，按原有三项分别验证。基础两项仍必须离线成功。
        listing = (r"\documentclass[11pt]{ctexart}"
                   r"\usepackage{enumitem,amsmath,amssymb,amsthm,mathtools,geometry,graphicx,"
                   r"adjustbox,xcolor,hyperref,ocgx2,zref-savepos,eso-pic}"
                   r"\begin{document}" + LIST_BODY + r"\end{document}")
        if not compile_sample("tools", tools_tex) or not compile_sample("list", listing):
            raise RuntimeError("中文排版基础资源未就绪")
        source = render_preamble(**args) + EXAMPLE
        if not compile_sample("notes", source) and not compile_sample("retry", source, offline=False):
            raise RuntimeError("讲义排版资源未就绪，请检查网络后重新准备")


def timed(label, check, *args):
    start = time.monotonic()
    try:
        return check(*args)
    finally:
        print(f"自检 · {label} {time.monotonic()-start:.2f} 秒", flush=True)


def check_imports():
    import mixed_capture, asr_api, teaching, math_review, math_speech, math_views
    import figure_selection, pdf_check, review_policy, structured_writer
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
    return torch


def check_device(root, torch, setup_client):
    if os.environ.get("L2T_CPU_ONLY") == "1":
        assert torch.ones(8).sum().item() == 8
        from detect_board import load_detector
        detector = load_detector(device="cpu")
        del detector
        assert (root / "steps/02_asr/asr_api.py").is_file()
        print("CPU + 云端语音模式", torch.__version__, flush=True)
    else:
        def check_cuda():
            if not torch.cuda.is_available():
                raise RuntimeError("无法使用 CUDA，请更新 NVIDIA 驱动后重试")
            assert torch.ones(8, device="cuda").sum().item() == 8
            print(torch.cuda.get_device_name(), torch.__version__, flush=True)

        def check_asr_import():
            from qwen_asr import Qwen3ASRModel

        timed("CUDA 运算", check_cuda)
        timed("语音库导入", check_asr_import)
        timed("语音权重", setup_client.models, True)


def verify(root, setup_client, ffmpeg, ffprobe, engine, render_preamble):
    def check_tools():
        timed("媒体工具", setup_client.check_media_tools, ffmpeg, ffprobe)
        timed("中文排版", check_tex, engine, render_preamble, setup_client.TOOLS_TEX)

    # WebView、Torch 和 CUDA 初始化留在主线程。后台只读权重并运行已定位的命令行工具。
    with ThreadPoolExecutor(max_workers=2) as pool:
        weights = pool.submit(timed, "视觉权重", setup_client.vision, True)
        tools = pool.submit(check_tools)
        torch = timed("流水线与运行库导入", check_imports)
        weights.result()  # CPU 检测器加载前必须先校验权重。
        timed("设备与语音模型", check_device, root, torch, setup_client)
        tools.result()


def main():
    root = Path(__file__).resolve().parent
    assert Path(sys.executable).resolve().parent == root / "python"
    sys.path.insert(0, str(root / "client"))
    from app import pipeline, transcribe, summary_pdf, ondemand
    from client import setup_client, launch_client, server, worker
    import run_pipeline
    for name in ("01_wholeboard_capture", "02_asr", "05_refine", "06_dsh_writer",
                 "06_json_to_tex", "06b_content_review", "07_tex_to_pdf", "common"):
        sys.path.insert(0, str(root / "steps" / name))
    from tex_preamble import render_preamble
    import efficient_writer  # 真实导入写稿依赖，避免到第六步才发现更新包漏文件

    assert run_pipeline._resolve_runtime_paths() == (sys.executable, sys.executable)
    assert (root / "client/web/index.html").is_file()
    assert (root / "steps/02_asr/assets/silero_vad_v6.onnx").is_file()
    assert pipeline.native_windows_python() == Path(sys.executable)
    assert transcribe._find_qwen_asr_python() == sys.executable
    media_bin = ondemand.media_bin() if (root / "assets.json").is_file() else root / "tools/bin"
    ffmpeg, ffprobe = transcribe._find_ffmpeg(), transcribe._find_ffprobe()
    engine = summary_pdf._find_tectonic()
    assert Path(ffmpeg) == media_bin / "ffmpeg.exe"
    assert Path(ffprobe) == media_bin / "ffprobe.exe"
    assert Path(engine) == root / "tools/bin/tectonic.exe"
    verify(root, setup_client, ffmpeg, ffprobe, engine, render_preamble)
    print("原生环境验证通过")


if __name__ == "__main__":
    timed("总计", main)
