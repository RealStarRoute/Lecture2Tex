#!/usr/bin/env python3
"""离线验证视频生成链路。需要 FFmpeg 与已缓存 ctexart、Fandol 的 Tectonic。"""
from __future__ import annotations

import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from urllib.parse import urlsplit
import zipfile

ROOT = Path(__file__).resolve().parents[2]
GATEWAY = "http://127.0.0.1:1"
STORE = "https://storage.invalid"
SPEECH = "平方差公式把两个数的平方之差写成它们的和与差的乘积。"
NOTES = r"""\documentclass[11pt,fontset=fandol]{ctexart}
\begin{document}
\section{平方差公式}
""" + SPEECH + r"""
\[a^2-b^2=(a+b)(a-b).\]
\end{document}
"""


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def storage(_session, request, **kwargs):
    """模拟临时对象存储，检查上传的是 FFmpeg 导出的 MP3。"""
    from requests import Response
    response = Response()
    response.status_code = 200
    if request.url == STORE + "/upload" and request.method == "POST":
        require(b'.mp3"' in request.body and b'ID3' in request.body, "缺少 MP3 音轨")
        response._content = b""
    elif request.url == STORE + "/transcript" and request.method == "GET":
        sentence = {"begin_time": 100, "end_time": 1900, "text": SPEECH}
        response._content = json.dumps({"transcripts": [{"sentences": [sentence]}]}).encode()
    else:
        raise RuntimeError("意外的存储请求")
    return response


def gateway(_opener, request, *args, **kwargs):
    """仅回答测试端点，真实客户端仍负责上传、轮询、解包及校验。"""
    require(request.full_url.startswith(GATEWAY + "/api/"), "意外的网关地址")
    path = urlsplit(request.full_url).path
    method = request.get_method()
    if path == "/api/asr/v1/filetrans":
        mode = json.loads(request.data)["mode"]
        data = {
            "policy": dict(upload_host=STORE + "/upload", upload_dir="test",
                           oss_access_key_id="", signature="", policy="",
                           x_oss_object_acl="", x_oss_forbid_overwrite=""),
            "submit": {"task": "test"},
            "status": {"url": STORE + "/transcript", "usage": {}},
        }[mode]
    elif path == "/api/dsh/jobs" and method == "POST":
        with zipfile.ZipFile(io.BytesIO(request.data)) as archive:
            fuse = json.loads(archive.read("fuse.json"))
            require(SPEECH in json.dumps(fuse["sections"], ensure_ascii=False), "语音分节缺失")
            require(not any(name.endswith(".mp4") for name in archive.namelist()), "写稿包包含原视频")
        data = {"job_id": "test"}
    elif path == "/api/dsh/jobs/test" and method in ("GET", "DELETE"):
        data = {"status": "done"}
    elif path == "/api/dsh/jobs/test/result":
        buf = io.BytesIO()
        with zipfile.ZipFile(buf, "w") as archive:
            archive.writestr("notes.tex", NOTES)
        data = buf.getvalue()
    elif path == "/api/model/v1/chat/completions":
        require(json.loads(request.data)["messages"], "评审缺少输入")
        verdict = json.dumps({"score": 7, "findings": [], "summary": "未见问题"})
        data = {"choices": [{"message": {"content": verdict}, "finish_reason": "stop"}]}
    else:
        raise RuntimeError("意外的网关请求")
    response = io.BytesIO(data if isinstance(data, bytes) else json.dumps(data).encode())
    response.status = 200
    return response


def offline(event, args):
    if event in ("socket.connect", "socket.getaddrinfo"):
        raise RuntimeError("冒烟检查禁止联网")


def smoke(tmp: Path):
    bins = os.pathsep.join([str(ROOT / "tools/bin"), str(Path.home() / "bin"), os.environ["PATH"]])
    ffmpeg = shutil.which("ffmpeg", path=bins)
    tectonic = os.getenv("TECTONIC") or shutil.which("tectonic", path=bins)
    require(ffmpeg and tectonic, "需要 ffmpeg 和 tectonic")
    # 只在本次测试的子进程中安装 HTTP 夹具，隔离凭据、数据库和本地课程。
    (tmp / "sitecustomize.py").symlink_to(Path(__file__).resolve())
    cached = tmp / "cached-tectonic"
    cached.write_text("""#!/bin/sh
case " $* " in
  *" --only-cached "*) HOME="$TEX_HOME" exec "$TEX_BIN" "$@" ;;
  *) echo '离线检查需要预先缓存中文 TeX 宏包及字体' >&2; exit 1 ;;
esac
""", encoding="utf8")
    cached.chmod(0o700)
    env = dict(PATH=bins, HOME=str(tmp), PY=sys.executable, PYTHONPATH=str(tmp),
               PYTHONDONTWRITEBYTECODE="1", PYTHONNOUSERSITE="1", PYTHONUTF8="1",
               LECTURE_VAULT_DIR=str(tmp), LECTURE_USAGE_SKIP_SQLITE="1",
               L2T_GATEWAY_URL=GATEWAY, ASR_BACKEND="api", ASR_MODE="filetrans",
               WRITER_BACKEND="dsh_remote", TIER2_API=GATEWAY + "/api/model/v1",
               TIER2_MODEL="smoke", CONTENT_REVIEW_WORKFLOW="repeat-and-aggregate", CONTENT_REVIEW_RUNS="2",
               TEX_BIN=tectonic, TEX_HOME=str(Path.home()), TECTONIC=str(cached))
    if os.getenv("TECTONIC_CACHE_DIR"):
        env["TECTONIC_CACHE_DIR"] = os.environ["TECTONIC_CACHE_DIR"]
    media = tmp / "测试 讲次.mp4"
    work = tmp / "测试课程" / "1" / "audio-only"
    subprocess.run([ffmpeg, "-nostdin", "-loglevel", "error",
                    "-f", "lavfi", "-i", "color=size=160x120:rate=5",
                    "-f", "lavfi", "-i", "sine=frequency=440:sample_rate=16000",
                    "-t", "2", "-c:v", "mpeg4", "-c:a", "aac", str(media)],
                   env=env, check=True, timeout=30)
    subprocess.run([sys.executable, str(ROOT / "run_pipeline.py"), str(work), str(media),
                    "--audio-only", "--OCRapi", "--TEXapi"], cwd=ROOT,
                   env=env, check=True, timeout=180)
    report = json.loads((work / "content_review.json").read_bytes())
    require(report["status"] == "pass", "未完成内容校验")
    subtitles = (work / media.with_suffix(".srt").name).read_text("utf8")
    require("00:00:00,100 --> 00:00:01,900" in subtitles, "字幕时间不匹配")
    quality = json.loads((work / "build/pdf_check.json").read_bytes())
    require(quality["ok"] and quality["page_count"] == 1, "PDF 质检未通过")
    import pymupdf
    with pymupdf.open(next((work / "build").glob("*.pdf"))) as pdf:
        require("平方差公式" in "".join(pdf[0].get_text().split()), "PDF 缺少中文正文")
    print("离线冒烟检查通过：视频、模拟转写、语音分节、模拟写稿和评审、中文 PDF。")


if __name__ == "sitecustomize":
    sys.addaudithook(offline)
    import urllib.request
    import requests
    requests.Session.send = storage
    urllib.request.OpenerDirector.open = gateway
elif __name__ == "__main__":
    with tempfile.TemporaryDirectory(prefix="jixue-smoke-") as directory:
        smoke(Path(directory))
