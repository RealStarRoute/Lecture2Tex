# -*- coding: utf-8 -*-
"""「完整讲义」任务：在网页里跑 Lecture2Tex 主流水线（仓库根目录的 run.sh）。

run.sh 要求视频放在工作目录里（`./run.sh <工作目录> <视频文件名>`），这里给每个任务建
`outputs/<任务id>/work/`，把视频软链进去（不复制几个 GB 的文件）；run.sh 的标准输出逐行
转成任务日志，`═══ N/7 … ═══` 这种阶段行换算成进度。产物：

    work/build/notes.pdf   成稿
    work/notes.tex         TeX 源（含可点击时间戳）
    work/asr.json          转写（Qwen3-ASR，带板书上下文），可直接拿去做总结
"""
from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path

#: 仓库根目录（client/ 的上一级）
REPO = Path(__file__).resolve().parent.parent.parent
RUN_SH = REPO / "run.sh"

_STAGE_RE = re.compile(r"═══\s*(\d)/7\s*(.*?)\s*═══")
_ANSI_RE = re.compile(r"\x1b\[[0-9;]*m")

#: 各步在整条流水线里大致占的时间（data/2 实测量级），用于把「第 N 步」换算成总进度
_STEP_WEIGHT = {1: 0.30, 2: 0.15, 3: 0.20, 4: 0.08, 5: 0.07, 6: 0.17, 7: 0.03}
# 两轮 OCR（API + Qwen3-ASR）实际执行序：1 → 3a(首轮) → 2'(ASR) → 3b(终稿) → 4 → 5 → 6 → 7
_TWOPASS_OFFSET = {
    "ocr_pass1": (0.30, 0.08),
    "asr_ctx":   (0.38, 0.15),
    "ocr_final": (0.53, 0.12),
}

RESULT_FILES = {
    "notes.pdf": "build/notes.pdf",
    "notes.tex": "notes.tex",
}


class PipelineError(RuntimeError):
    pass


def available() -> tuple[bool, str]:
    if not RUN_SH.is_file():
        return False, f"找不到主流水线 {RUN_SH}（webui 需放在 Lecture2Tex 仓库里）"
    return True, str(RUN_SH)


def stage_progress(step: int, within: float = 0.0, label: str = "") -> float:
    w = max(0.0, min(within, 1.0))
    if step == 3 and "首轮" in label:
        base, span = _TWOPASS_OFFSET["ocr_pass1"]
        return min(1.0, base + span * w)
    if step == 2 and "板书上下文" in label:
        base, span = _TWOPASS_OFFSET["asr_ctx"]
        return min(1.0, base + span * w)
    if step == 3 and "终稿" in label:
        base, span = _TWOPASS_OFFSET["ocr_final"]
        return min(1.0, base + span * w)
    done = sum(v for k, v in _STEP_WEIGHT.items() if k < step)
    return min(1.0, done + _STEP_WEIGHT.get(step, 0.0) * w)


def completed_before_stage(step: int, label: str = "", work: Path | None = None) -> int:
    """根据当前进入的 (step, label) 准确推算已完成且可安全复用的连续步骤数。

    两轮 OCR 下 `3/7 首轮` 跑在 `2/7 ASR` 之前，此时仅第 1 步完成，绝不能把
    completed 记成 2（否则 ASR 中途失败后 retry 会误带 SKIP=1,2 跳过 ASR）。
    """
    if step <= 1:
        return 0
    if step == 3 and "首轮" in label:
        return 1
    if step == 2:
        return 1
    prev = step - 1
    if (work is not None and prev >= 2
            and (work / "boards.json").is_file()
            and not (work / "asr.json").is_file()):
        return 1
    return prev


def _link_video(media: Path, work: Path) -> str:
    """把视频放进工作目录：软链 → 硬链 → 复制（Windows 盘上软链可能建不了）。"""
    work.mkdir(parents=True, exist_ok=True)
    dst = work / media.name
    if dst.exists() or dst.is_symlink():
        return media.name
    try:
        os.symlink(media, dst)
    except OSError:
        try:
            os.link(media, dst)
        except OSError:
            shutil.copy2(media, dst)
    return media.name


_LLM_PID_RE = re.compile(r"llama-server 就绪（PID (\d+)）")


MANIFEST_NAME = ".pipeline_manifest.json"
#: 每个阶段完成后需要校验的稳定产物（JSON/TeX，不含大目录图片）
_STAGE_ARTIFACTS = {
    1: ("boards.json",),
    2: ("asr.json",),
    3: ("ocr.json",),
    4: ("pictures.json",),
    5: ("fuse.json",),
    6: ("notes.tex",),
    7: ("notes.tex", "build/notes.pdf"),
}


def _media_fp(media: Path | str | None) -> dict | None:
    if not media:
        return None
    p = Path(media)
    try:
        st = p.stat()
    except OSError:
        return None
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns}


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _artifact_hashes(work: Path, completed: int) -> dict[str, str]:
    out: dict[str, str] = {}
    for step in range(1, completed + 1):
        for rel in _STAGE_ARTIFACTS.get(step, ()):
            p = work / rel
            if p.is_file():
                out[rel] = _sha256(p)
    return out


def _manifest_matches(manifest: dict, media: Path | str | None,
                      params: dict | None, work: Path | None = None) -> bool:
    if _media_fp(media) != manifest.get("video"):
        return False
    old = manifest.get("params") or {}
    p = params or {}
    for k in ("mode", "backend"):
        if old.get(k) != p.get(k):
            return False
    if work is not None and manifest.get("hashes"):
        for rel, digest in manifest["hashes"].items():
            f = work / rel
            if not f.is_file() or _sha256(f) != digest:
                return False
    return True


def record_stage(work: Path, media: Path | str | None, params: dict | None,
                 completed_steps: int) -> None:
    """阶段清单：进入下一步前，把上一步标记为已完成。

    manifest 只在同一视频 + 同一 backend/mode 下复用；参数一变就整条重跑。
    """
    try:
        work.mkdir(parents=True, exist_ok=True)
        old = {}
        path = work / MANIFEST_NAME
        if path.is_file():
            try:
                old = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                old = {}
        completed = max(int(old.get("completed_steps") or 0), int(completed_steps))
        path.write_text(json.dumps({
            "video": _media_fp(media),
            "params": {k: (params or {}).get(k) for k in ("mode", "backend")},
            "completed_steps": completed,
            "hashes": _artifact_hashes(work, completed),
            "updated": time.time(),
        }, ensure_ascii=False, indent=1), encoding="utf-8")
    except OSError:
        pass


def _skip_for_completed(n: int) -> str | None:
    # run.sh 的外部 SKIP：1 采集、2 ASR、3 OCR、4 提图、5 互证、7 TeX、8 PDF
    if n >= 6:
        return "1,2,3,4,5,7"       # TeX 已完成，只编译
    if n == 5:
        return "1,2,3,4,5"         # 互证已完成，只跑 TeX + PDF
    if n == 4:
        return "1,2,3,4"           # 提图已完成，只跑互证 + TeX + PDF
    if n == 3:
        return "1,2,3"             # OCR 已完成，只跑提图及之后
    if n == 2:
        return "1,2"               # ASR 已完成，只跑 OCR 及之后
    if n >= 1:
        return "1"                 # 采集已完成，只跑 ASR 及之后
    return None


def reuse_skip(work: Path, media: Path | str | None = None,
                params: dict | None = None) -> str | None:
    """按阶段清单决定 SKIP；没有可信清单时只允许「TeX 已存在 → 只编译」。"""
    path = work / MANIFEST_NAME
    if path.is_file():
        try:
            m = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            m = {}
        if m:
            if _manifest_matches(m, media, params, work):
                return _skip_for_completed(int(m.get("completed_steps") or 0))
            return None                    # 指纹/哈希不匹配：整条重跑，不猜
    if (work / "notes.tex").is_file():
        return "1,2,3,4,5,7"
    return None



def run_notes(media_path: str, work: Path, backend: str, cancel, on_log, on_stage,
              keep_llm: bool = False, skip: str | None = None) -> Path:
    """跑 run.sh；返回成稿 PDF 路径。backend: local（全离线）| api（OCR/写稿走云端网关）。

    on_stage(step:int, label:str) 在进入每一步时回调。取消时给整个进程组发 SIGINT，
    run.sh 的 trap 会关掉它自己拉起的 llama-server。
    """
    ok, why = available()
    if not ok:
        raise PipelineError(why)
    media = Path(media_path).resolve()
    name = _link_video(media, work)
    cmd = ["bash", str(RUN_SH), str(work), name]
    env = dict(os.environ)
    if skip:
        env["SKIP"] = skip
    # client/run.sh 给 whisper 注入的 CUDA 库路径不能带进主流水线：各步跑在不同 venv，
    # 各自的 torch 要用各自的 cuDNN
    if "VIDSUM_ORIG_LD_LIBRARY_PATH" in env:
        orig = env.pop("VIDSUM_ORIG_LD_LIBRARY_PATH")
        if orig:
            env["LD_LIBRARY_PATH"] = orig
        else:
            env.pop("LD_LIBRARY_PATH", None)
    if backend == "local":
        cmd.append("--OCRlocal")          # ③ 本地 OCR，⑥ 跟着用本地 llama-server
        env.setdefault("START_LLM", "1")
        if keep_llm:
            # 后面紧接着用本地模型做总结：别让 run.sh 关掉 ⑥ 的 llama-server，省一次
            # 8B 模型加载（~30 s）；接管后由 release_idle() 关，失败/取消时这里直接关
            env["KEEP_LLM"] = "1"
    on_log("运行主流水线" + (f"（SKIP={skip}，复用已有阶段）" if skip else "") + ": "
           + " ".join(cmd[1:]))
    proc = subprocess.Popen(cmd, cwd=str(REPO), env=env, stdout=subprocess.PIPE,
                            stderr=subprocess.STDOUT, text=True, bufsize=1,
                            start_new_session=True)

    def watch():
        # 流水线一步可以几分钟不出声（日志写进 work/logs/），不能等下一行输出才看取消
        while proc.poll() is None:
            if cancel.wait(1.0):
                if proc.poll() is None:
                    on_log("取消：通知流水线退出（会关掉它拉起的 llama-server）…")
                    os.killpg(proc.pid, signal.SIGINT)
                    try:
                        proc.wait(timeout=60)
                    except subprocess.TimeoutExpired:
                        os.killpg(proc.pid, signal.SIGKILL)
                return

    llm_pid = 0
    watcher = threading.Thread(target=watch, daemon=True)
    watcher.start()
    for raw in proc.stdout:
        line = _ANSI_RE.sub("", raw.rstrip("\n"))
        if not line.strip():
            continue
        m = _STAGE_RE.search(line)
        if m:
            on_stage(int(m.group(1)), m.group(2))
        m = _LLM_PID_RE.search(line)
        if m:
            llm_pid = int(m.group(1))
        on_log(line)
    rc = proc.wait()
    watcher.join(timeout=5)
    if llm_pid and env.get("KEEP_LLM") == "1":
        if cancel.is_set() or rc != 0:
            _kill_pid(llm_pid)
        else:
            adopt_llm(llm_pid)
    if cancel.is_set():
        from .transcribe import CancelledError
        raise CancelledError("已取消")
    pdf = work / RESULT_FILES["notes.pdf"]
    if rc != 0:
        raise PipelineError(f"主流水线退出码 {rc}，详见上方日志与 {work}/logs/")
    if not pdf.exists():
        raise PipelineError(f"流水线跑完但没有生成 PDF，详见 {work}/logs/tex_to_pdf.log")
    return pdf


def transcript_from_asr(work: Path) -> dict | None:
    """把流水线的 asr.json 转成 VidSum 的转写格式（segments: start/end/text）。"""
    import json
    p = work / "asr.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text(encoding="utf-8"))
    segs = [{"start": round(float(s["start"]), 3), "end": round(float(s["end"]), 3),
             "text": str(s.get("text", "")).strip()}
            for s in d.get("segments") or [] if str(s.get("text", "")).strip()]
    if not segs:
        return None
    return {"language": d.get("language") or "zh",
            "duration": d.get("duration") or segs[-1]["end"], "segments": segs}


# ───────────────────────────────────────────── 本地大模型（总结离线跑）
#: 与 run.sh 的 _ensure_llm 同一套参数（改那边时同步这里）
LLM_HOME = Path(os.environ.get("LLM_HOME", str(Path.home() / "llm")))
LLM_CMD = ["./bin13/llama-b11382/llama-server", "-m", "models/Qwen3-8B-Q4_K_M.gguf",
           "--host", "127.0.0.1", "--port", "8080", "-ngl", "99", "-c", "24576", "-np", "1",
           "-ctk", "q8_0", "-ctv", "q8_0", "-t", "8", "--jinja", "-a", "qwen3-8b"]
LOCAL_LLM_URL = "http://127.0.0.1:8080/v1"


def is_local_url(url: str) -> bool:
    from urllib.parse import urlparse
    return (urlparse(url or "").hostname or "") in ("127.0.0.1", "localhost", "::1")


def _llm_healthy(base_url: str) -> bool:
    import urllib.request
    from urllib.parse import urlparse
    u = urlparse(base_url)
    try:
        with urllib.request.urlopen(f"{u.scheme}://{u.netloc}/health", timeout=2) as r:
            return b"ok" in r.read()
    except Exception:
        return False


_llm_lock = threading.Lock()
_llm_users = 0
_llm_stop = None          # 我们拉起的那个 llama-server 的 stop()；别人开的服务为 None


def _kill_pid(pid: int) -> None:
    import time
    try:
        os.kill(pid, signal.SIGTERM)
        for _ in range(40):
            os.kill(pid, 0)
            time.sleep(0.5)
        os.kill(pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def adopt_llm(pid: int) -> None:
    """接管 run.sh（KEEP_LLM=1）留下的 llama-server：之后由我们按引用计数关。"""
    global _llm_stop
    with _llm_lock:
        if _llm_stop is None:
            _llm_stop = lambda: _kill_pid(pid)  # noqa: E731


def release_idle() -> None:
    """没人在用时关掉我们拉起/接管的 llama-server（任务结束时调用，幂等）。"""
    global _llm_stop
    with _llm_lock:
        if _llm_users == 0 and _llm_stop is not None:
            _llm_stop()
            _llm_stop = None


def ensure_local_llm(base_url: str, log_dir: Path, on_log):
    """本地端点没在跑就拉起仓库约定的 llama-server；返回 release()。

    几个任务同时总结时共用一个服务：引用计数归零才关，而且只关自己拉起的那个。
    """
    global _llm_users, _llm_stop
    with _llm_lock:
        if _llm_users == 0 and not _llm_healthy(base_url):
            _llm_stop = _start_local_llm(base_url, log_dir, on_log)
        _llm_users += 1

    def release():
        global _llm_users, _llm_stop
        with _llm_lock:
            _llm_users -= 1
            if _llm_users == 0 and _llm_stop is not None:
                _llm_stop()
                _llm_stop = None
    return release


def _start_local_llm(base_url: str, log_dir: Path, on_log):
    exe = LLM_HOME / LLM_CMD[0]
    if base_url.rstrip("/") != LOCAL_LLM_URL or not exe.exists():
        raise PipelineError(f"本地大模型 {base_url} 没有响应；请先启动它（或在设置中改用云端 API）")
    import time
    log_dir.mkdir(parents=True, exist_ok=True)
    on_log("拉起本地 llama-server（Qwen3-8B）…")
    log = open(log_dir / "llama-server.log", "w")
    proc = subprocess.Popen(LLM_CMD, cwd=str(LLM_HOME), stdout=log, stderr=subprocess.STDOUT,
                            start_new_session=True)

    def stop():
        if proc.poll() is None:
            on_log("关闭本次拉起的 llama-server")
            proc.terminate()
            try:
                proc.wait(timeout=20)
            except subprocess.TimeoutExpired:
                proc.kill()
        log.close()

    for _ in range(120):
        if _llm_healthy(base_url):
            on_log("llama-server 已就绪")
            return stop
        if proc.poll() is not None:
            break
        time.sleep(1)
    stop()
    raise PipelineError(f"llama-server 没起来，见 {log_dir / 'llama-server.log'}")
