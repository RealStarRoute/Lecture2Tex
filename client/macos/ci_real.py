#!/usr/bin/env python3
"""真实服务验收。用包内 python3.11 -I -B ci_real.py RESOURCES VIDEO OUTDIR。

使用真实转写和写稿服务。成稿只写入本次输出目录，不触发课程库发布。
"""
from __future__ import annotations

import hashlib
import json
import math
import os
from pathlib import Path
import platform
import re
import shutil
import signal
import sys
import tempfile
import threading
import time
from urllib.parse import urlsplit

LIMIT = 32 * 60
STAGES = {1: "采集板书", 2: "语音转写", 3: "板书识别", 4: "提取插图",
          5: "互证分节", 6: "云端写稿", 7: "本机编译"}


# 这些都是固定检查项。不能把日志、路径、异常对象或服务返回的文本作为错误信息。
class Failed(Exception):
    pass


def require(condition, category):
    if not condition:
        raise Failed(category)


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def environment(tmp, source):
    url = source.get("L2T_GATEWAY_URL", "").rstrip("/")
    parts = urlsplit(url)
    require(parts.scheme == "https" and parts.hostname and parts.username is None
            and parts.password is None and not parts.query and not parts.fragment
            and not any(c.isspace() for c in url) and parts.port != 0, "HTTPS 入口配置")
    env = dict(PATH="/usr/bin:/bin:/usr/sbin:/sbin", LANG="en_US.UTF-8",
               HOME=str(tmp), TMPDIR=str(tmp) + "/", CFFIXED_USER_HOME=str(tmp),
               L2T_GATEWAY_URL=url, PYTHONUTF8="1", PYTHONNOUSERSITE="1",
               PYTHONDONTWRITEBYTECODE="1", LECTURE_USAGE_SKIP_SQLITE="1",
               LECTURE_API_USAGE_LOG=str(tmp / "usage.jsonl"))
    for key in ("SSL_CERT_FILE", "REQUESTS_CA_BUNDLE"):
        if source.get(key):
            path = Path(source[key]).resolve(strict=True)
            require(path.is_file(), "证书配置")
            env[key] = str(path)
    return env


def check_requests(records, gateway):
    """核验调用来源与阶段。只保留数值，丢弃基础地址、请求、错误和课程标识。"""
    counts = dict(ocr_first=0, ocr_final=0, review=0, dsh=0)
    for item in records:
        if item.get("source") == "dsh_remote":
            counts["dsh"] += 1
            continue
        if item.get("status") != "ok":
            continue
        stage = item["stage"]
        if stage.startswith("3/7") and "首轮" in stage:
            key = "ocr_first"
        elif stage.startswith("3/7") and "终稿" in stage:
            key = "ocr_final"
        elif stage.startswith("6/7") and "内容校验" in stage:
            key = "review"
        else:
            continue
        require(item["base_url"].rstrip("/") == gateway + "/api/model/v1", "服务入口不匹配")
        counts[key] += 1
    require(counts["ocr_first"] and counts["ocr_final"], "两轮 OCR 调用")
    require(counts["review"], "在线评审调用")
    require(counts["dsh"] == 1, "远程写稿调用")
    return counts


def metrics(work, media, pdf, gateway, usage):
    def read(name, category):
        try:
            return json.loads((work / name).read_bytes())
        except (ValueError, OSError):
            raise Failed(category) from None

    boards = read("boards.json", "板书采集")["boards"]
    require(boards and all((work / b["image"]).is_file() for b in boards), "无有效课件或板书")
    speech = read("asr.json", "语音转写")
    sentences = read("asr.filetrans.json", "Filetrans")["sentences"]
    segments = speech["segments"]
    duration = float(speech["duration"])
    require(sentences and segments and math.isfinite(duration) and duration > 0, "音轨或语音结果为空")
    require(all(s["text"].strip() and 0 <= s["start"] < s["end"] <= duration + 1
                for s in segments), "转写时间戳")
    srt = (work / media.with_suffix(".srt").name).read_text(encoding="utf8")
    require(len(re.findall(r"^\d+:\d\d:\d\d,\d{3} --> ", srt, re.M)) == len(segments), "时间轴字幕")
    regions = []
    for filename in ("ocr.pass1.json", "ocr.json"):
        ocr = read(filename, "板书识别")
        require(ocr["n_boards"] == len(boards) and any(line["text"].strip() for line in ocr["lines"]),
                "两轮 OCR 覆盖")
        regions.append(len(ocr["lines"]))

    pictures = read("pictures.json", "插图提取")["pictures"]
    require(isinstance(pictures, list) and not any((p.get("refine") or {}).get("error")
                                                  for p in pictures), "插图精修")
    sections = read("fuse.json", "互证分节")["sections"]
    require(sections and (work / "fuse.audit.json").is_file(), "互证结果")
    tele = read("dsh_work/dsh_telemetry.json", "远程写稿")
    state = read("dsh_work/session_state.json", "远程写稿")
    require(state.get("status") == "completed" and int(tele.get("attempts", 0)) > 0
            and (work / "notes.tex").stat().st_size > 0, "远程写稿结果")
    review = read("content_review.json", "内容评审")
    require(review["status"] == "pass" and review["review_status"] == "ok"
            and review["compile_status"] == "allowed" and not review["confirmed_errors"]
            and review["fuse"]["sha256"] == digest(work / "fuse.json"), "评审未通过")
    with usage.open(encoding="utf8") as log:
        requests = check_requests((json.loads(row) for row in log if row.strip()), gateway)

    quality = read("build/pdf_check.json", "PDF 质检")
    require(quality["ok"] is True and pdf.is_file() and pdf.resolve().parent == work / "build"
            and not (work / "build/.quality-failed").exists(), "PDF 质检")
    import pymupdf
    with pymupdf.open(pdf) as doc:
        require(doc.is_pdf and len(doc) == quality["page_count"] > 0, "PDF 页数")
        characters = sum(len(re.findall(r"[\u3400-\u9fffA-Za-z0-9]", page.get_text())) for page in doc)
        require(characters > 0, "PDF 正文")
        pages = len(doc)
    return dict(video_sha256=digest(media), duration_seconds=round(duration, 3), boards=len(boards),
                asr_segments=len(segments), ocr_first_regions=regions[0], ocr_final_regions=regions[1],
                pictures=len(pictures), sections=len(sections), requests=requests,
                review_passed=True, pdf_check=True, pages=pages, pdf_sha256=digest(pdf))


def run(resources, media, out, tmp, emit, cancel):
    started = time.monotonic()
    env = environment(tmp, os.environ)
    os.environ.clear()
    os.environ.update(env)
    os.chdir(resources)
    sys.path[:0] = [str(resources / "client"), str(resources)]
    from macos import desktop
    desktop.configure(resources)
    from app import pipeline
    require(pipeline.REPO == resources, "应用来源")
    for name in ("ffmpeg", "ffprobe", "tectonic"):
        require(shutil.which(name) == str(resources / "tools/bin" / name), "随包工具")
    # 独立于应用资料库，不进入自动发布的任务队列，不读取教学网绑定或已有讲义。
    work = tmp / "验收课程" / "1"
    work.mkdir(parents=True)
    seen = set()
    current = "任务初始化"
    degraded = False

    def stage(number, label):
        nonlocal current
        # 并行时整板采集与 ASR 共用一条阶段通知，OCR 终稿与提图同理。
        active = [number] + [int(n) for n in re.findall(r"([1-7])/7", label)]
        seen.update(active)
        current = "、".join(STAGES[n] for n in active)
        if number == 3:
            current += "（首轮）" if "首轮" in label else "（终稿）"
        if number == 6 and "内容校验" in label:
            current = "内容校验"
        if number == 6 and "局部纠错" in label:
            current = "局部纠错"
        emit("正在执行 " + current)

    def log_line(line):
        nonlocal degraded
        if any(k in line for k in ("自动切纯音频", "复用已校验", "复用已有校验报告",
                                    "③c 仲裁失败", "④b 精修失败", "④c 美化失败", "互证失败")):
            degraded = True

    try:
        pdf = pipeline.run_notes(str(media), work, "api", cancel, log_line, stage,
                                 job_name="mac-ci", skip=None, audio_only=False, unblocked_review=False)
    except Exception:
        raise Failed("任务超时" if cancel.is_set() else current) from None
    require(not cancel.is_set(), "任务超时")
    require(seen == set(STAGES) and not degraded, "步骤缺失或降级")
    emit("正在核验真实调用、转写、双轮 OCR 和 PDF")
    result = metrics(work, media, pdf, env["L2T_GATEWAY_URL"], Path(env["LECTURE_API_USAGE_LOG"]))
    result.update(arch=platform.machine(), macos=platform.mac_ver()[0],
                  elapsed_seconds=round(time.monotonic() - started, 1))
    # 所有检查通过后再一次性交付，不导出请求、日志、临时凭据或中间产物。
    with tempfile.TemporaryDirectory(dir=out.parent) as staging:
        ready = Path(staging) / "ready"
        ready.mkdir()
        shutil.copyfile(pdf, ready / "notes.pdf")
        (ready / "report.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf8")
        ready.replace(out)
    emit(f"完整制稿通过。板书或课件 {result['boards']} 页，语音 {result['asr_segments']} 段，"
         f"讲义 {result['pages']} 页。")


def main():
    # 第三方库或子进程即使写原始 fd，也不能把请求和课堂内容带到 Actions 日志。
    saved = os.dup(1)
    with open(os.devnull, "wb") as null:
        os.dup2(null.fileno(), 1)
        os.dup2(null.fileno(), 2)

    def emit(message):
        os.write(saved, (message + "\n").encode("utf8"))

    os.umask(0o077)
    cancel = threading.Event()
    # run_notes 在取消时给任务进程组 60 秒退出。额外设置独立的内核截止时间。
    signal.signal(signal.SIGALRM, signal.SIG_DFL)
    signal.alarm(LIMIT)
    timer = threading.Timer(LIMIT - 75, cancel.set)
    timer.daemon = True
    timer.start()
    try:
        require(len(sys.argv) == 4 and sys.platform == "darwin", "运行环境或参数")
        resources, media, out = [Path(arg).resolve() for arg in sys.argv[1:]]
        require(Path(sys.executable).resolve() == resources / "python/bin/python3.11", "包内 Python")
        require(media.is_file() and media.stat().st_size > 0, "视频文件")
        require(not out.is_relative_to(resources) and not Path(sys.argv[3]).is_symlink(), "输出位置")
        out.parent.mkdir(parents=True, exist_ok=True)
        require(not out.exists() or (out.is_dir() and not any(out.iterdir())), "输出目录非空")
        with tempfile.TemporaryDirectory(prefix="jixue-ci-", dir="/tmp") as tmp:
            run(resources, media, out, Path(tmp).resolve(), emit, cancel)
        return 0
    except Failed as exc:
        emit("验收失败 · " + str(exc))
    except BaseException:
        emit("验收失败 · 运行环境或结果结构异常")
    finally:
        timer.cancel()
        signal.alarm(0)
        os.close(saved)
    return 1


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    raise SystemExit(main())
