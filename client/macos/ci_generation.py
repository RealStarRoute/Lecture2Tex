#!/usr/bin/env python3
"""使用解压后的 Mac 客户端，离线验收从合成课件视频到中文 PDF 的完整模式。"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
import zipfile

FORMULA = "Theorem 1. 平方差公式。$a^2-b^2=(a+b)(a-b)$"


def fixtures(resources: Path):
    """从目标包读取语音、写稿、评审的固定响应，避免导入工作树中的同名模块。"""
    sys.path.insert(0, str(resources / "client/macos"))
    import smoke_pipeline as fixture

    fixture.GATEWAY = "https://127.0.0.1:1"
    sys.addaudithook(fixture.offline)
    fixture.require(fixture.ROOT == resources, "未加载目标应用的测试资源")
    return fixture


def install_gateway(resources: Path):
    import urllib.request

    fixture = fixtures(resources)
    import requests

    def gateway(opener, request, *args, **kwargs):
        url = request.full_url.split("?", 1)[0]
        if url == fixture.GATEWAY + "/api/access/challenge":
            return io.BytesIO(b'{"bits": 1, "challenge": "ci-test"}')
        if url == fixture.GATEWAY + "/api/access/enroll":
            return io.BytesIO(b'{"access": "ci-test", "expires": 1e10}')
        if url == fixture.GATEWAY + "/api/model/v1/chat/completions" and b"image_url" in request.data:
            fixture.require(b"data:image/jpeg;base64," in request.data, "OCR 未提交板图")
            # 第二轮必须收到转写上下文，排除只重试了两次首轮请求的情况。
            with (Path(os.environ["TMPDIR"]) / "ocr.log").open("a", encoding="utf8") as log:
                log.write("context\n" if fixture.SPEECH.encode() in request.data else "blind\n")
            reply = {"choices": [{"message": {"content": FORMULA}, "finish_reason": "stop"}]}
            response = io.BytesIO(json.dumps(reply).encode())
            response.getcode = lambda: 200
            return response
        if url == fixture.GATEWAY + "/api/dsh/jobs" and request.get_method() == "POST":
            with zipfile.ZipFile(io.BytesIO(request.data)) as archive:
                board = json.loads(archive.read("boards.json"))["boards"][0]
                fixture.require(archive.read(board["image"]), "写稿包缺少板图")
                fixture.require(FORMULA in archive.read("fuse.json").decode(), "写稿包缺少 OCR 公式")
        return fixture.gateway(opener, request, *args, **kwargs)

    requests.Session.send = fixture.storage
    urllib.request.OpenerDirector.open = gateway


def make_video(ffmpeg: str, media: Path, env: dict):
    """全屏白底课件和深色画中画，避免依赖系统字体和外部素材。"""
    import cv2
    import numpy as np

    frame = np.full((720, 970, 3), 245, dtype=np.uint8)
    cv2.rectangle(frame, (0, 0), (969, 80), (120, 60, 10), -1)
    cv2.putText(frame, "LESSON 3:  DIFFERENCE OF SQUARES", (45, 53),
                cv2.FONT_HERSHEY_SIMPLEX, 1.25, (255, 255, 255), 3, cv2.LINE_AA)
    lines = ["Theorem 1:", "a^2 - b^2 = (a+b)(a-b)", "Example:",
             "(x+1)^2 - 1 = x(x+2)", "Proof:", "(a+b)(a-b) = a^2 + ab - ab - b^2"]
    for i, line in enumerate(lines):
        cv2.putText(frame, line, (45, 166 + i * 95),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.15, (35, 35, 35), 3, cv2.LINE_AA)
    frame = cv2.resize(frame, (1280, 720))
    cv2.rectangle(frame, (950, 0), (1279, 160), (44, 75, 80), -1)
    slide = media.with_suffix(".png")
    slide.write_bytes(cv2.imencode(".png", frame)[1].tobytes())
    subprocess.run([ffmpeg, "-nostdin", "-loglevel", "error",
                    "-loop", "1", "-framerate", "5", "-i", str(slide),
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000",
                    "-t", "12", "-c:v", "mpeg4", "-c:a", "aac", str(media)],
                   env=env, timeout=60, check=True)


def check(resources: Path, tmp: Path):
    fixture = fixtures(resources)
    require = fixture.require
    tools = resources / "tools/bin"
    path = str(tools) + os.pathsep + os.environ.get("PATH", os.defpath)
    ffmpeg = shutil.which("ffmpeg", path=path)
    tectonic = os.environ.get("TECTONIC") or shutil.which("tectonic", path=path)
    require(ffmpeg and tectonic, "缺少 FFmpeg 或 Tectonic")
    if sys.platform == "darwin":
        require(Path(sys.executable).resolve() == resources / "python/bin/python3.11", "请使用包内 Python")
        require(Path(ffmpeg).resolve() == tools / "ffmpeg" and Path(tectonic).resolve() == tools / "tectonic",
                "必须使用目标包内的 FFmpeg 和 Tectonic")
    for name in ("yoloe-26s-seg.pt", "mobileclip2_b.ts", "models/diagram_ppt_yolo11s.pt"):
        require((resources / name).is_file(), f"缺少本地模型 {name}")

    # 测试子进程专用启动钩子。使用空白环境，除指定的工具路径和宏包缓存外不继承主机配置。
    shutil.copyfile(__file__, tmp / "sitecustomize.py")
    cached = tmp / "cached-tectonic"
    cached.write_text("""#!/bin/sh
case " $* " in
  *" --only-cached "*) exec "$TEX_BIN" "$@" ;;
  *) echo '不允许在线补充排版资源' >&2; exit 1 ;;
esac
""", encoding="utf8")
    cached.chmod(0o700)
    env = dict(PATH=path, TMPDIR=str(tmp), HOME=str(tmp), PY=sys.executable,
               PYTHONPATH=str(tmp), PYTHONNOUSERSITE="1", PYTHONDONTWRITEBYTECODE="1", PYTHONUTF8="1",
               TEST_RESOURCES=str(resources), LECTURE_VAULT_DIR=str(tmp), LECTURE_USAGE_SKIP_SQLITE="1",
               L2T_CPU_ONLY="1", CUDA_VISIBLE_DEVICES="-1", HF_HUB_OFFLINE="1", SCAN_WORKERS="1",
               OPENBLAS_NUM_THREADS="2", OMP_NUM_THREADS="4", YOLO_CONFIG_DIR=str(tmp),
               MPLCONFIGDIR=str(tmp / "mpl"), YOLO_OFFLINE="true", YOLO_AUTOINSTALL="false",
               L2T_GATEWAY_URL=fixture.GATEWAY, ASR_BACKEND="api", ASR_MODE="filetrans",
               DEEPSEEK_API_KEY="no-key", DEEPSEEK_MODEL="smoke", WRITER_BACKEND="dsh_remote",
               DEEPSEEK_BASE_URL=fixture.GATEWAY + "/api/model/v1", FIG_REFINE="0", FIG_BEAUTIFY="0",
               TIER2_API=fixture.GATEWAY + "/api/model/v1", TIER2_MODEL="smoke",
               CONTENT_REVIEW_WORKFLOW="repeat-and-aggregate", CONTENT_REVIEW_RUNS="2",
               TECTONIC=str(cached), TEX_BIN=tectonic, TECTONIC_CACHE_DIR=os.environ["TECTONIC_CACHE_DIR"])
    media = tmp / "平方差 讲次.mp4"
    work = tmp / "合成课件" / "1"
    make_video(ffmpeg, media, env)
    # 完整模式走桌面客户端的任务处理入口，保留真实的参数选择、子进程调度和输出定位。
    import threading
    from unittest.mock import patch
    sys.path.insert(0, str(resources / "client"))
    with patch.dict(os.environ, env, clear=True):
        from app import pipeline
        require(pipeline.REPO == resources, "未加载目标包的桌面任务处理器")
        stages = []
        cancel = threading.Event()
        timer = threading.Timer(480, cancel.set)
        timer.start()
        try:
            result = pipeline.run_notes(str(media), work, "api", cancel, print,
                                        lambda stage, _: stages.append(stage), job_name="平方差")
        finally:
            timer.cancel()
        require(result.is_file() and 7 in stages, "客户端未确认讲义生成成功")

    def read(name):
        return json.loads((work / name).read_bytes())

    boards = read("boards.json")["boards"]
    require(len(boards) == 1 and boards[0]["mode"] == "ppt", "未采集到唯一课件页")
    require((tmp / "ocr.log").read_text().splitlines() == ["blind", "context"], "两轮 OCR 请求异常")
    for name in ("ocr.pass1.json", "ocr.json"):
        require(read(name)["lines"][0]["text"] == FORMULA, f"{name} 的公式不匹配")
    subtitles = (work / media.with_suffix(".srt").name).read_text("utf8")
    require("00:00:00,100 --> 00:00:01,900" in subtitles, "转写字幕时间不匹配")
    require(read("content_review.json")["status"] == "pass", "未完成内容校验")
    require(read("build/pdf_check.json")["ok"], "PDF 质检失败")
    import pymupdf
    pdf_path, = (work / "build").glob("*.pdf")
    require(result.samefile(pdf_path), "客户端返回的 PDF 和生成结果不同")
    with pymupdf.open(pdf_path) as pdf:
        require(len(pdf) == 1 and "两个数的平方之差" in "".join(pdf[0].get_text().split()),
                "中文 PDF 正文缺失")
    if output := os.environ.get("JIXUE_CI_PDF"):
        shutil.copyfile(pdf_path, output)
    print("完整模式离线验收通过。采集 1 张课件，两轮模拟 OCR 及模拟转写、写稿、评审通过，生成 1 页中文 PDF。")


if __name__ == "sitecustomize":
    install_gateway(Path(os.environ["TEST_RESOURCES"]))
elif __name__ == "__main__":
    sys.dont_write_bytecode = True
    if len(sys.argv) != 2:
        raise SystemExit("用法：python3.11 ci_generation.py <记学.app/Contents/Resources>")
    with tempfile.TemporaryDirectory(prefix="jixue-generation-") as directory:
        check(Path(sys.argv[1]).resolve(), Path(directory).resolve())
