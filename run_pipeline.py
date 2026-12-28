#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""Lecture2Tex 跨平台纯 Python 主流水线编排器（Windows 原生 / Linux 通用）。

完整复刻 run.sh 的全链路逻辑、阶段并行（①‖②、③‖④）、两轮 OCR + 视觉仲裁、
0 板纯语音降级、⑤ 确定性 stub 互证、⑥ 写稿、⑥b 内容校验与局部纠错、⑦ 本地编译、
SKIP=1..9 与 GENTLE_MODE 硬件自适应调度，同时保持与 run.sh 一致的标准输出协议，
供 Windows 原生客户端与 CLI 直接调用（无需 WSL）。

用法：
    python run_pipeline.py <工作目录> <视频路径或文件名> [--OCRapi|--OCRlocal] [--TEXapi|--TEXlocal] [--audio-only]
"""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parent
STEPS = ROOT / "steps"
IS_WIN = os.name == "nt"


def _configure_stdio() -> None:
    for stream in (sys.stdout, sys.stderr):
        if hasattr(stream, "reconfigure"):
            try:
                stream.reconfigure(encoding="utf-8", errors="replace", line_buffering=True)
            except Exception:
                pass


def _find_python(env_key: str, candidates: list[Path], fallback: str) -> str:
    val = os.environ.get(env_key, "").strip()
    if val and Path(val).is_file():
        return val
    for c in candidates:
        if c.is_file():
            return str(c)
    return fallback


def _resolve_runtime_paths() -> tuple[str, str]:
    py_cands = (
        [Path(r"D:\venvs\scinote\Scripts\python.exe"), Path.home() / "venvs" / "scinote" / "Scripts" / "python.exe"]
        if IS_WIN
        else [Path.home() / "venvs" / "scinote" / "bin" / "python"]
    )
    asr_cands = (
        [Path(r"D:\venvs\asr\Scripts\python.exe"), Path.home() / "venvs" / "asr" / "Scripts" / "python.exe"]
        if IS_WIN
        else [Path.home() / "venvs" / "asr" / "bin" / "python"]
    )
    if IS_WIN and os.environ.get("L2T_PYTHON"):
        py_cands.insert(0, Path(os.environ["L2T_PYTHON"]))
    py = _find_python("PY", py_cands, sys.executable)
    if IS_WIN and Path(py).with_name("l2t-shared-asr").is_file():
        asr_cands.insert(0, Path(py))
    asr_py = _find_python("ASR_PY", asr_cands, py)
    return py, asr_py


def _physical_ram_mb() -> tuple[int, int]:
    """物理内存总量、当前可用量。未知时不提前抢占资源。"""
    if IS_WIN:
        try:
            import ctypes

            class _MEMORYSTATUSEX(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            stat = _MEMORYSTATUSEX()
            stat.dwLength = ctypes.sizeof(_MEMORYSTATUSEX)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(stat)):
                return stat.ullTotalPhys >> 20, stat.ullAvailPhys >> 20
        except Exception:
            pass
        return 0, 0
    try:
        for line in Path("/proc/meminfo").read_text(encoding="utf-8").splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) // 1024, 0
    except Exception:
        pass
    return 0, 0


def _total_ram_mb() -> int:
    return _physical_ram_mb()[0]


def _can_prepare_asr_during_scan(v: Path, env: dict[str, str]) -> bool:
    # 仅在 Windows 高性能本地采集分支的粗扫信号到达时检查一次。
    if (env.get("L2T_ASR_SCAN_PRELOAD", "1") != "1" or env.get("L2T_CPU_ONLY") == "1"
            or (os.cpu_count() or 0) < 32
            or any((v / name).exists() for name in
                   ("scan.npz", "boards.json", "ocr.pass1.json", "ocr.json", "asr.json"))):
        return False
    total, available = _physical_ram_mb()
    return total >= 24576 and available >= 8192


def _vram_mb() -> int:
    try:
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            capture_output=True, text=True, timeout=5,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0) if IS_WIN else 0,
        )
        if r.returncode == 0:
            digits = "".join(ch for ch in (r.stdout.splitlines()[0] if r.stdout else "") if ch.isdigit())
            return int(digits) if digits else 0
    except Exception:
        pass
    return 0


def _prepare_base_env() -> dict[str, str]:
    env = dict(os.environ)
    # 预识别仅使用本次任务的临时目录，避免继承上级进程的过期信号。
    env.pop("L2T_CAPTURE_PREVIEW_DIR", None)
    env.pop("JIXUE_ASR_OCR_BARRIER", None)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"

    # 优先将仓库 tools/bin 加入 PATH，确保子进程自动找到 ffmpeg.exe / tectonic.exe
    tools_bin = ROOT / "tools" / "bin"
    if tools_bin.is_dir():
        sep = os.pathsep
        old_path = env.get("PATH", "")
        if str(tools_bin) not in old_path.split(sep):
            env["PATH"] = f"{tools_bin}{sep}{old_path}" if old_path else str(tools_bin)
        tec = tools_bin / ("tectonic.exe" if IS_WIN else "tectonic")
        if tec.is_file() and not env.get("TECTONIC"):
            env["TECTONIC"] = str(tec)

    # 复用 D:\venvs\cache 中的 HuggingFace / Tectonic 预置缓存
    if IS_WIN:
        hf_cache = Path(r"D:\venvs\cache\huggingface")
        if hf_cache.is_dir() and not env.get("HF_HOME"):
            env["HF_HOME"] = str(hf_cache)

    # 硬件自适应防卡顿调度（对齐 run.sh GENTLE_MODE=1）
    if env.get("GENTLE_MODE", "1") != "0":
        cpus = os.cpu_count() or 4
        budget = max(2, min(6, cpus // 3))
        for k in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                  "NUMEXPR_NUM_THREADS", "TORCH_NUM_THREADS"):
            env.setdefault(k, str(budget))
        fast_local = (IS_WIN and cpus >= 24 and env.get("L2T_GPU_ECONOMY") == "1"
                      and env.get("ASR_BACKEND") == "local" and env.get("L2T_CPU_ONLY") != "1"
                      and _total_ram_mb() >= 16000)
        if not env.get("SCAN_WORKERS"):
            env["SCAN_WORKERS"] = "6" if fast_local else ("1" if cpus <= 8 else "2")
        if fast_local:
            env.setdefault("BOARDSCAN_READERS", "3")
            if cpus >= 32 and _total_ram_mb() >= 24576:
                env.setdefault("BOARDSCAN_PANEL_READERS", "6")
                env.setdefault("BOARDSCAN_GPU_BATCH", "1")
        if not env.get("BOARDSCAN_RENDER_MAX_FRAMES"):
            ram = _total_ram_mb()
            env["BOARDSCAN_RENDER_MAX_FRAMES"] = "16" if (0 < ram <= 10240) else "24"
        # 每路解码最多 6 线程，给特征提取和前台应用留出 CPU。
        if IS_WIN and cpus >= 16 and env["SCAN_WORKERS"] == "2":
            env.setdefault("FFMPEG_THREADS", str(min(6, cpus // 4)))
        else:
            env.setdefault("FFMPEG_THREADS", "2")
        if not env.get("ASR_BATCH"):
            vram = _vram_mb()
            if vram >= 14000:
                env["ASR_BATCH"] = "8"
            elif vram >= 8000:
                env["ASR_BATCH"] = "6"
            else:
                env["ASR_BATCH"] = "4"
    return env


def _creationflags(env: dict[str, str]) -> int:
    if not IS_WIN:
        return 0
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    if env.get("GENTLE_MODE", "1") != "0":
        flags |= getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
    return flags


def _tail_lines(path: Path, n: int) -> list[str]:
    if not path.is_file():
        return []
    try:
        lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
        return lines[-n:] if n > 0 else []
    except OSError:
        return []


def _print_tail(path: Path, n: int, *, stream=None) -> None:
    out = stream or sys.stdout
    for ln in _tail_lines(path, n):
        print(ln, file=out, flush=True)


def _run_to_log(cmd: list[str], log_path: Path, env: dict[str, str], *, append: bool = False) -> int:
    log_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "ab" if append else "wb"
    rc = _run_stage_once(cmd, log_path, env, mode)
    if (rc and env.get("L2T_AUTO_PDF") == "1"
            and log_path.name in {"dsh_writer.log", "board_ocr.log", "board_ocr_pass1.log", "asr.log"}
            and float(env.get("L2T_PDF_DEADLINE") or 0) > time.time() + 300):
        tail = " ".join(_tail_lines(log_path, 30)).lower()
        if (any(x in tail for x in ("timed out", "timeout", "connection reset", "502", "503", "504", "连接中断"))
                and not any(x in tail for x in ("quota", "余额", "额度", "预算", "429"))):
            print(f"  {log_path.stem} 网络异常，自动从已有进度重试一次", flush=True)
            time.sleep(2)
            return _run_stage_once(cmd, log_path, env, "ab")
    return rc


def _run_stage_once(cmd, log_path, env, mode):
    with log_path.open(mode) as fh:
        timeout = None
        if (env.get("L2T_AUTO_PDF") == "1" and env.get("L2T_PDF_DEADLINE")
                and log_path.name in {"content_review.log", "content_patch.log"}):
            # 只限可选的审校子进程。正式稿按原子替换提交，不读取未验收的暂存稿。
            timeout = float(env["L2T_PDF_DEADLINE"]) - time.time() - 180
        elif env.get("L2T_AUTO_PDF") == "1":
            # 必要步骤即使排队过久也要有完成机会，避免无限等待。
            limits = {"tex_to_pdf.log": 240, "quality_scorecard.log": 20,
                      "cost_report.log": 20, "dsh_writer.log": 900}
            timeout = limits.get(log_path.name, 1800)
        try:
            if timeout is not None and timeout <= 0:
                raise subprocess.TimeoutExpired(cmd, 0)
            proc = subprocess.run(
                cmd, stdout=fh, stderr=subprocess.STDOUT, timeout=timeout,
                cwd=str(ROOT), env=env, creationflags=_creationflags(env),
            )
        except subprocess.TimeoutExpired:
            fh.write(f"{log_path.name} 执行超时，保留已完成的阶段。\n".encode())
            return 4
    return int(proc.returncode)


def _exclude_portal_screens(v: Path, outdir: Path) -> bool:
    """Use current OCR only. Retain excluded metadata and original images for local diagnosis."""
    manifest = v / "boards.json"
    if not manifest.is_file():
        return False
    doc = json.loads(manifest.read_bytes())
    from steps.figure_schema import is_portal_screen
    keep, excluded = [], []
    for board in doc.get("boards", []):
        portal = is_portal_screen(outdir, board.get("image"))
        (excluded if portal else keep).append(board)
    if not excluded:
        return False
    doc["boards"] = keep
    doc.setdefault("excluded_portal_screens", []).extend(excluded)
    with tempfile.NamedTemporaryFile(dir=v, delete=False) as tmp:
        pending = Path(tmp.name)
        tmp.write(json.dumps(doc, ensure_ascii=False, indent=1).encode())
    try:
        pending.replace(manifest)
    finally:
        pending.unlink(missing_ok=True)
    print(f"  已排除校园网服务页 {len(excluded)} 张，保留教学画面 {len(keep)} 张", flush=True)
    return not keep


def _board_images(v: Path) -> list[str]:
    bj = v / "boards.json"
    if bj.is_file():
        try:
            doc = json.loads(bj.read_text(encoding="utf-8"))
            found: list[str] = []
            for b in doc.get("boards", []):
                img = str(b.get("image") or "")
                if img and (v / img).is_file():
                    found.append(img)
            if found:
                return found
        except Exception:
            pass
    boards_dir = v / "boards"
    if not boards_dir.is_dir():
        return []
    out: list[str] = []
    for p in sorted(boards_dir.glob("*.png")):
        if not p.stem.endswith(("_src", "_ocr", "_revealed", "_ink")):
            out.append(p.relative_to(v).as_posix())
    return out


def _copy_verified_preview(folder, work, outdir, rels):
    """只导入本次任务的同名、同模式、逐字节相同且结果完整的主图。"""
    import filecmp
    def modes(root):
        return {row["image"]: row.get("mode") for row in
                json.loads((root / "boards.json").read_bytes())["boards"]}
    before, after = modes(folder), modes(work)
    outdir.mkdir(exist_ok=True)
    missing = []
    for rel in rels:
        if rel not in before or rel not in after or before[rel] != after[rel]:
            missing.append(rel)
            continue
        name = Path(rel).stem + ".board_ocr.json"
        try:
            src = folder / "board_ocr_pass1" / name
            raw = src.read_bytes()
            item = json.loads(raw)
            if (not isinstance(item, dict) or not isinstance(item.get("regions"), list)
                    or item.get("n_regions") != len(item["regions"])
                    or not filecmp.cmp(folder/rel, work/rel, shallow=False)):
                missing.append(rel)
                continue
            (outdir / name).write_bytes(raw)
            overlay = Path(rel).stem + ".regions.png"
            if (src.parent / overlay).is_file():
                shutil.copyfile(src.parent / overlay, outdir / overlay)
        except (OSError, ValueError):
            missing.append(rel)
    print(f"  首轮 OCR 核对复用 {len(rels)-len(missing)} 张，新增或变化 {len(missing)} 张", flush=True)
    return missing


def _current_first_pass(v: Path) -> bool:
    """重试终稿时，仅在当前板页都具有对应的首轮结果时恢复视觉仲裁。"""
    try:
        boards = json.loads((v / "boards.json").read_text("utf-8"))["boards"]
        start = (v / "boards.json").stat().st_mtime_ns
        end = (v / "ocr.pass1.json").stat().st_mtime_ns
        if not boards or not start <= end <= (v / "asr.json").stat().st_mtime_ns:
            return False
        for board in boards:
            image = v / board["image"]
            result = v / "board_ocr_pass1" / (image.stem + ".board_ocr.json")
            if not max(start, image.stat().st_mtime_ns) <= result.stat().st_mtime_ns <= end:
                return False
            if not isinstance(json.loads(result.read_text("utf-8")), dict):
                return False
        return True
    except (OSError, ValueError, TypeError, KeyError):
        return False


def _stage_image(src: Path, dst: Path) -> None:
    """无管理员权限的零拷贝链接：优先硬链接，跨卷时回退复制。"""
    try:
        os.link(src, dst)
    except OSError:
        shutil.copy2(src, dst)


def _parse_args(argv: list[str]) -> tuple[Path, Path, str, str, bool]:
    if len(argv) < 2:
        print("usage: run_pipeline.py <workdir> <video> [--OCRapi|--OCRlocal] [--TEXapi|--TEXlocal] [--audio-only]",
              file=sys.stderr)
        raise SystemExit(2)
    workdir = Path(argv[0]).resolve()
    vid_raw = Path(argv[1])
    vid = vid_raw.resolve() if vid_raw.is_file() else (workdir / argv[1]).resolve()

    ocr_backend = os.environ.get("OCR_BACKEND", "api")
    tex_backend = os.environ.get("TEX_BACKEND", "")
    audio_only = os.environ.get("AUDIO_ONLY", "0") == "1"

    for arg in argv[2:]:
        if arg == "--OCRapi":
            ocr_backend = "api"
        elif arg == "--OCRlocal":
            ocr_backend = "local"
        elif arg == "--TEXapi":
            tex_backend = "api"
        elif arg == "--TEXlocal":
            tex_backend = "local"
        elif arg == "--audio-only":
            audio_only = True
        else:
            print(f"unknown option: {arg}", file=sys.stderr)
            raise SystemExit(2)

    if not tex_backend:
        tex_backend = "api" if ocr_backend == "api" else "local"
    return workdir, vid, ocr_backend, tex_backend, audio_only


def _repair_directory_title(work: Path) -> None:
    """Repair legacy and remote DSH headers before hashing, review and publication."""
    import re
    path = work / "notes.tex"
    if not path.is_file():
        return
    head, sep, body = path.read_bytes().partition(rb"\begin{document}")
    if not sep or b"_" not in head:
        return
    # Match only the raw directory label or the worker's normalized directory name.
    normalized = re.sub(r"[^0-9A-Za-z\u4e00-\u9fff._-]+", "_", work.name).strip("._-")[:80]
    for title in (work.name, normalized):
        if "_" not in title or any(c in title for c in "\\{}$"):
            continue
        token = rb"\title{" + title.encode() + b"}"
        if token not in head:
            continue
        import runpy
        escape = runpy.run_path(str(STEPS / "06_json_to_tex/build_tex.py"))["_esc_text"]
        fixed = head.replace(token, rb"\title{" + escape(title).encode() + b"}", 1)
        with tempfile.NamedTemporaryFile(dir=work, delete=False) as tmp:
            tmp.write(fixed + sep + body)
        try:
            os.replace(tmp.name, path)
        finally:
            Path(tmp.name).unlink(missing_ok=True)
        return


def _compile_retry_key(work: Path, env: dict) -> str:
    """为同一队列任务的原稿、审校结论和证据生成指纹。配置还须由评审入口重新核验。"""
    if (not env.get("L2T_REVIEW_JOB_ID") or env.get("L2T_AUTO_PDF") != "1"
            or env.get("L2T_FORCE_REVIEW") == "1" or env.get("L2T_IGNORE_REVIEW") == "1"
            or env.get("CONTENT_REVIEW_NO_MODEL") == "1"
            or any(env.get(k, "1") != "1" for k in ("CONTENT_REVIEW", "CONTENT_PATCH", "CONTENT_REWRITE"))):
        return ""
    data = [env.get(k) for k in ("L2T_REVIEW_JOB_ID", "CONTENT_REVIEW_TIMEOUT", "L2T_GPU_ECONOMY")]
    names = ["notes.tex", "content_review.json", "fuse.json"]
    if (work / "chapter_request.json").is_file():
        names += ["chapter_request.json", "fuse.verified.json"]
    try:
        for name in names:
            data.append(hashlib.sha256((work / name).read_bytes()).hexdigest())
    except OSError:
        return ""
    return hashlib.sha256(json.dumps(data).encode()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    _configure_stdio()
    t_all = time.time()
    args = sys.argv[1:] if argv is None else argv
    v, vid, ocr_backend, tex_backend, audio_only = _parse_args(args)

    if not vid.is_file():
        print(f"找不到视频: {vid}", file=sys.stderr, flush=True)
        return 1

    env = _prepare_base_env()
    py, asr_py = _resolve_runtime_paths()
    logs = v / "logs"
    logs.mkdir(parents=True, exist_ok=True)

    skip_set = {x.strip() for x in env.get("SKIP", "").split(",") if x.strip()}
    if audio_only:
        skip_set.update({"1", "3", "4"})

    def skip(code: int) -> bool:
        return str(code) in skip_set

    stage_lock = threading.Lock()

    def say(label: str) -> None:
        with stage_lock:
            env["LECTURE_API_STAGE"] = label
            print(f"\n═══════════ {label} ═══════════", flush=True)

    def stage_env(label: str | None = None) -> dict[str, str]:
        e = dict(env)
        if label:
            e["LECTURE_API_STAGE"] = label
        return e

    print(f"环境: PY={py}  ASR_PY={asr_py}  RUNTIME={'windows-native' if IS_WIN else 'posix'}", flush=True)

    # 学生客户端复用分章调度、独立审校和数字证据检查。
    economy = (env.get("L2T_GPU_ECONOMY") == "1"
               and (env.get("ASR_BACKEND") == "local" or sys.platform == "darwin"
                    or (env.get("ASR_BACKEND") == "api" and env.get("ASR_MODE") == "filetrans"))
               and tex_backend == "api" and ocr_backend == "api" and not audio_only
               and env.get("WRITER_BACKEND", "dsh_remote") == "dsh_remote")
    if economy:
        env.setdefault("CONTENT_REVIEW_WORKFLOW", "repeat-and-aggregate")
        env.setdefault("CONTENT_REVIEW_RUNS", "2")
        env.setdefault("CONTENT_REVIEW_MODEL", "qwen/qwen3.5-plus")
        local_gpu = IS_WIN and env.get("ASR_BACKEND") == "local"
        env.setdefault("CONTENT_REVIEW_WORKERS", "6" if local_gpu else "5")
        if local_gpu:
            env.setdefault("CHAPTER_WRITER_WORKERS", "8")
        # 普通审稿只输出结构化发现。截断会自动扩容重审，补丁仍可显式扩大预算。
        env.setdefault("CONTENT_REVIEW_MAX_TOKENS", "3072")
        env.setdefault("CONTENT_REVIEW_TIMEOUT", "180")
        env.setdefault("TIER2_API", env.get("DEEPSEEK_BASE_URL", ""))
        if env["TIER2_API"].rstrip("/") == env.get("DEEPSEEK_BASE_URL", "").rstrip("/"):
            env.setdefault("TIER2_API_KEY", env.get("DEEPSEEK_API_KEY", ""))
    parallel_pipeline = env.get("PARALLEL_PIPELINE", "1") == "1"
    ocr_mode = env.get("OCR_MODE", "whole")
    asr_already_ran = False
    early_ocr_rc = None
    pictures_already_ran = False
    two_pass = False
    no_board = False

    def run_asr(cur_two_pass: bool, barrier=None) -> int:
        ocr_ctx: list[str] = []
        terms_arg: list[str] = []
        if cur_two_pass and (barrier or (v / "ocr.pass1.json").is_file()):
            ocr_ctx = ["--ocr", str(v / "ocr.pass1.json")]
        elif not no_board and (v / "ocr.json").is_file():
            ocr_ctx = ["--ocr", str(v / "ocr.json")]
        if not ocr_ctx:
            terms_arg = ["--hotwords-file", str(STEPS / "02_asr" / "hotwords-default.txt")]
        srt_out = v / f"{vid.stem}.srt"
        asr_backend = (env.get("ASR_BACKEND") or "auto").strip().lower()
        use_api_asr = asr_backend == "api" or (asr_backend == "auto" and _vram_mb() == 0)
        if use_api_asr:
            reason = "ASR_BACKEND=api" if asr_backend == "api" else "未检测到独立显卡，自动开启云端 ASR 模式"
            print("  本地 SenseVoice 优先，Filetrans 备用" if env.get("JIXUE_SENSE_DIR") else f"  ☁️ {reason}", flush=True)
            cmd = [
                py, "-u", str(STEPS / "02_asr" / "asr_api.py"),
                str(vid), *ocr_ctx, *terms_arg,
                "--workers", env.get("ASR_API_WORKERS", "4"),
                "--json", str(v / "asr.json"),
                "--srt", str(srt_out),
            ]
        else:
            cmd = [
                asr_py, "-u", str(STEPS / "02_asr" / "asr_qwen.py"),
                str(vid), *ocr_ctx, *terms_arg,
                "--batch-size", env.get("ASR_BATCH", "8"),
                "--json", str(v / "asr.json"),
                "--srt", str(srt_out),
            ]
        child_env = stage_env()
        if barrier:
            child_env["JIXUE_ASR_OCR_BARRIER"] = str(barrier)
        return _run_to_log(cmd, logs / "asr.log", child_env)

    def run_pictures(lines_arg: str = "ocr.json", *, early=False) -> int:
        rels = _board_images(v)
        img_args: list[str] = []
        for rel in rels:
            img_args.extend(["--image", str(v / rel)])
        pic_log = logs / "pictures.log"
        pic_log.write_text(f"  板页主图 {len(rels)} 张（不含派生图）\n", encoding="utf-8")
        e = stage_env("4/7 板书手绘图提取" if early else None)
        if early:
            # Ultralytics 自动选卡会挤占正在转写的显存。只在提图子进程
            # 屏蔽显卡，保留同一组权重、分辨率、分类器与置信度阈值。
            e.update(L2T_FIGURE_FIRST_ONLY="1", CUDA_VISIBLE_DEVICES="-1",
                     OMP_NUM_THREADS="4", MKL_NUM_THREADS="4")
        rc = _run_to_log(
            [py, "-u", str(STEPS / "04_pictures" / "extract_pictures.py"),
             str(v), *img_args, "--lines-json", lines_arg],
            pic_log, e, append=True,
        )
        if rc != 0:
            return rc
        rc = _run_to_log(
            [py, "-u", str(STEPS / "04_pictures" / "filter_pictures.py"), str(v), "--prune"],
            pic_log, e, append=True,
        )
        if rc != 0:
            return rc
        if ocr_backend == "api" and env.get("FIG_REFINE", "1") == "1":
            fig_args: list[str] = []
            if env.get("FIG_TIKZ", "0") == "1":
                fig_args = [
                    "--tikz",
                    "--tikz-k", env.get("FIG_TIKZ_K", "2"),
                    "--tikz-rounds", env.get("FIG_TIKZ_ROUNDS", "2"),
                    "--tikz-mode", env.get("FIG_TIKZ_MODE", "critic"),
                ]
            r2 = _run_to_log(
                [py, "-u", str(STEPS / "04_pictures" / "refine_figures.py"), str(v), *fig_args],
                pic_log, e, append=True,
            )
            if r2 != 0:
                with pic_log.open("a", encoding="utf-8") as fh:
                    fh.write(f"  ⚠️ ④b 精修失败（图保持原样）；详见 {pic_log}\n")
        if env.get("FIG_BEAUTIFY", "1") == "1":
            r3 = _run_to_log(
                [py, "-u", str(STEPS / "04_pictures" / "beautify.py"), str(v)],
                pic_log, e, append=True,
            )
            if r3 != 0:
                with pic_log.open("a", encoding="utf-8") as fh:
                    fh.write(f"  ⚠️ ④c 美化失败（用纸面图）；详见 {pic_log}\n")
        return 0

    def asr_ctx_args() -> list[str]:
        if ocr_backend == "api" and (v / "asr.json").is_file() and (v / "boards.json").is_file():
            return ["--asr", str(v / "asr.json"), "--boards-json", str(v / "boards.json")]
        return []

    def recognize(source, outdir, rels, extra=None, *, label=None, append=False):
        workers = env.get("OCR_WORKERS", "4")
        if pictures_already_ran and outdir.name == "board_ocr" and extra:
            workers = env.get("OCR_SOLO_WORKERS", workers)
        if economy and outdir.name == "board_ocr_pass1":
            workers = env.get("OCR_PASS1_WORKERS", workers)
        ocr_args = (
            ["--task", env.get("OCR_TASK", "board"), "--no-think",
             "--upscale", env.get("OCR_UPSCALE", "2"),
             "--workers", workers]
            if ocr_backend == "api"
            else ["--task", "auto"]
        )
        log_file = logs / f"{outdir.name}.log"
        with tempfile.TemporaryDirectory(prefix="l2t_ocr_") as td:
            stage = Path(td)
            for rel in rels:
                _stage_image(source / rel, stage / Path(rel).name)
            print(f"  板页主图 {len(rels)} 张（已排除 _src/_ocr/_revealed/_ink）", flush=True)
            cmd = [
                py, "-u", str(STEPS / "03_ocr" / "board_ocr.py"),
                str(stage), "--mode", ocr_mode, *ocr_args,
                "--ocr-backend", ocr_backend, "--outdir", str(outdir),
                *(extra or (["--boards-json", str(source / "boards.json")] if economy else [])),
            ]
            rc = _run_to_log(cmd, log_file, stage_env(label), append=append)
        if rc != 0:
            _print_tail(log_file, 5, stream=sys.stderr)
            return rc
        _print_tail(log_file, 2)
        return 0

    def run_ocr(outdir: Path, out_json: Path, extra: list[str] | None = None, *, preview=None) -> int:
        rels = _board_images(v)
        if preview is not None:
            folder, task = preview
            if (rc := task.result()):
                return rc
            rels = _copy_verified_preview(folder, v, outdir, rels)
        if rels or preview is None:
            rc = recognize(v, outdir, rels, extra, append=preview is not None)
            if rc:
                return rc
        if outdir.name == "board_ocr_pass1" and _exclude_portal_screens(v, outdir):
            out_json.write_text(json.dumps(dict(schema="board_ocr.aggregate/1", n_boards=0,
                                               n_regions=0, lines=[])), encoding="utf8")
            return 0
        collect_log = logs / "collect_ocr.log"
        rc2 = _run_to_log(
            [py, "-u", str(STEPS / "03_ocr" / "collect_board_ocr.py"),
             str(v), "--ocr-dir", str(outdir), "--out", str(out_json)],
            collect_log, stage_env(),
        )
        _print_tail(collect_log, 1)
        return rc2

    def asr_with_ocr(capture=None, preview_dir=None):
        nonlocal asr_already_ran, pictures_already_ran
        # 先加载模型和切音频。每次尝试使用独立信号，首轮失败时禁止读取旧版 OCR。
        with tempfile.TemporaryDirectory(dir=logs) as tmp, ThreadPoolExecutor(max_workers=2) as pool:
            signal = Path(tmp).resolve()
            pending = signal / "capture_pending"
            if capture is not None:
                pending.touch()
            task = pool.submit(run_asr, True, signal)
            rc = 1
            try:
                preview = None
                if capture is not None:
                    # CPU 可在粗扫期间解码，预识别仍须等主图清单原子发布。
                    while not capture.done():
                        if (preview_dir / "boards.json").is_file():
                            label = "3/7 板级 OCR · 首轮（给 ASR 当上下文）"
                            print("  同屏板书检查中，主图开始首轮 OCR", flush=True)
                            preview = (preview_dir, pool.submit(
                                recognize, preview_dir, preview_dir / "board_ocr_pass1",
                                _board_images(preview_dir), label=label))
                            break
                        time.sleep(.2)
                    if capture.result():
                        return rc
                    try:
                        manifest = json.loads((v / "boards.json").read_bytes())
                    except (ValueError, OSError):
                        return None
                    if not isinstance(manifest, dict) or not manifest.get("boards"):
                        # 交回已有的纯音频路径。阻止此次预加载读取历史 OCR。
                        return None
                    pending.unlink()
                    say("3/7 板级 OCR · 首轮（给 ASR 当上下文）")
                rc = run_ocr(v / "board_ocr_pass1", v / "ocr.pass1.json", preview=preview)
            finally:
                (signal / ("ready" if rc == 0 else "failed")).touch()
            if rc:
                return rc
            say("2/7 ASR 转写（Qwen3-ASR，板书上下文）")
            asr_already_ran = True
            # 首轮清单已核对。长视频的 CPU 提图和远程精修不依赖 ASR，
            # 让它们在本地转写时完成，终稿 OCR 仍须等语音和首轮结果。
            pic = None
            if (economy and IS_WIN and parallel_pipeline and not skip(4)
                    and env.get("ASR_BACKEND") == "local" and not task.done()
                    and env.get("L2T_OVERLAP_PICTURES", "1") == "1"
                    and env.get("FIG_TIKZ", "0") != "1" and _total_ram_mb() >= 24576
                    and len(_board_images(v)) >= 12):
                print("  已核对首轮板书，转写期间并行提图", flush=True)
                pic = pool.submit(run_pictures, "ocr.pass1.json", early=True)
                if not skip(7) and not skip(5) and env.get("L2T_PREFETCH_FIGURES", "1") == "1":
                    # ASR 已完成就直接走原路径。读图只预填内容缓存，正式写稿按新清单/字节重新核对。
                    while not task.done() and not pic.done():
                        time.sleep(.2)
                    if not task.done() and pic.done() and pic.result()==0:
                        path = logs / "figure_prefetch.log"
                        label = "6/7 云端分章写稿（本地调度、数字核查和拼稿）"
                        rc_read = _run_to_log([py, "-u", str(STEPS/"06_dsh_writer/efficient_writer.py"),
                                               "--prefetch-figures", str(v)], path, stage_env(label))
                        if rc_read:
                            print("  插图预读未完成，写稿时按需补读", flush=True)
                        else:
                            _print_tail(path, 1)
            if task.result() != 0:
                _print_tail(logs / "asr.log", 8, stream=sys.stderr)
                return 1
            if pic is not None:
                say("4/7 板书手绘图提取")
                rc_pic = pic.result()
                if rc_pic:
                    _print_tail(logs / "pictures.log", 8, stream=sys.stderr)
                    return rc_pic
                pictures_already_ran = True
                _print_tail(logs / "pictures.log", 4)
        return 0

    def run_ocr_final() -> int:
        rc = run_ocr(v / "board_ocr", v / "ocr.json", asr_ctx_args())
        if rc != 0:
            return rc
        if ocr_backend == "api" and env.get("ARBITRATE", "1") == "1":
            arb_log = logs / "arbitrate.log"
            rc_arb = _run_to_log(
                [py, "-u", str(STEPS / "03_ocr" / "arbitrate.py"),
                 str(v / "board_ocr_pass1"), str(v / "board_ocr"),
                 "--images", str(v / "boards"), "--workers", env.get("OCR_WORKERS", "6")],
                arb_log, stage_env(),
            )
            if rc_arb == 0:
                _print_tail(arb_log, 1)
                _run_to_log(
                    [py, "-u", str(STEPS / "03_ocr" / "collect_board_ocr.py"),
                     str(v), "--ocr-dir", str(v / "board_ocr"), "--out", str(v / "ocr.json")],
                    logs / "collect_ocr.log", stage_env(),
                )
            else:
                print(f"  ⚠️ ③c 仲裁失败（保留终稿原样）；详见 {arb_log}", flush=True)
        return 0

    # ── ① 整板采集（+ 可选并行 ② ASR）────────────────────────────────────
    if audio_only:
        bj = v / "boards.json"
        manifest = {"video": vid.name, "boards": []}
        if bj.is_file():
            prev = json.loads(bj.read_text(encoding="utf-8"))
            if prev.get("boards") != []:
                print("仅语音讲义请使用独立工作目录，此目录已包含板书。", file=sys.stderr, flush=True)
                return 1
        else:
            prev = None
        if prev != manifest:
            tmp = bj.with_suffix(".tmp")
            tmp.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
            tmp.replace(bj)
        print("  仅语音讲义：按 0 板处理", flush=True)
    elif not skip(1):
        filetrans = env.get("ASR_BACKEND") == "api" and env.get("ASR_MODE") == "filetrans"
        can_par_12 = parallel_pipeline and not skip(2) and (filetrans or ocr_backend != "api" or skip(3))
        say("1/7 整板采集 ‖ 2/7 ASR 转写（并行）" if can_par_12 else "1/7 整板采集")
        cap_cmd = [
            py, "-u", str(STEPS / "01_wholeboard_capture" / "boardscan.py"),
            str(vid), "--outdir", str(v), "--workers", env.get("SCAN_WORKERS", "2"),
        ]
        if can_par_12:
            asr_already_ran = True
            with ThreadPoolExecutor(max_workers=2) as ex:
                f_cap = ex.submit(_run_to_log, cap_cmd, logs / "wholeboard_capture.log", stage_env())
                f_asr = ex.submit(run_asr, False)
                rc_cap = f_cap.result()
                # Mac 离线转写及 Filetrans 不依赖首轮 OCR。整板就绪后可立即识别，
                # 终稿仍须等转写完成并按首轮板书校对术语。首轮失败不能在下方静默重跑。
                if (rc_cap == 0 and filetrans and ocr_backend == "api" and not skip(3)
                        and not f_asr.done() and env.get("OCR_PASS1_READY") != "1"
                        and (v / "boards.json").is_file()):
                    try:
                        have_boards = bool(json.loads((v / "boards.json").read_bytes()).get("boards"))
                    except (OSError, ValueError, AttributeError):
                        have_boards = False
                    if have_boards:
                        say("3/7 板级 OCR · 首轮 ‖ ASR 转写（并行）")
                        early_ocr_rc = run_ocr(v / "board_ocr_pass1", v / "ocr.pass1.json")
                rc_asr = f_asr.result()
            if rc_cap != 0:
                print(f"  整板采集失败（退出码 {rc_cap}），日志：{logs / 'wholeboard_capture.log'}", file=sys.stderr)
                _print_tail(logs / "wholeboard_capture.log", 8, stream=sys.stderr)
                return rc_cap
            _print_tail(logs / "wholeboard_capture.log", 8)
            if rc_asr != 0:
                print(f"  ASR 转写失败（退出码 {rc_asr}），日志：{logs / 'asr.log'}", file=sys.stderr)
                _print_tail(logs / "asr.log", 8, stream=sys.stderr)
                return rc_asr
            _print_tail(logs / "asr.log", 4)
        else:
            cap_log = logs / "wholeboard_capture.log"
            if (economy and IS_WIN and parallel_pipeline and env.get("ASR_BACKEND") == "local"
                    and env.get("BOARDSCAN_PANEL_READERS") == "6" and not skip(2) and not skip(3)
                    and env.get("OCR_PASS1_READY") != "1" and env.get("L2T_OVERLAP_OCR", "1") == "1"):
                # 只提前 CPU 音频准备。旧采集器或余量不足时仍从分页开始。
                with tempfile.TemporaryDirectory(dir=logs) as tmp, ThreadPoolExecutor(max_workers=1) as pool:
                    folder = Path(tmp).resolve()
                    cap_env = dict(stage_env(), L2T_CAPTURE_PREVIEW_DIR=str(folder))
                    capture = pool.submit(_run_to_log, cap_cmd, cap_log, cap_env)
                    check_scan = True
                    while not capture.done():
                        start_asr = (folder / "render.started").is_file() or (folder / "boards.json").is_file()
                        if not start_asr and check_scan and (folder / "asr.prepare").is_file():
                            check_scan = False
                            start_asr = _can_prepare_asr_during_scan(v, env)
                            if start_asr:
                                print("  粗扫期间提前准备音频，采集结束后再加载语音模型", flush=True)
                        if start_asr:
                            early_ocr_rc = asr_with_ocr(capture, folder)
                            break
                        time.sleep(.2)
                    rc_cap = capture.result()
            else:
                rc_cap = _run_to_log(cap_cmd, cap_log, stage_env())
            if rc_cap != 0:
                print(f"  整板采集失败（退出码 {rc_cap}），日志：{logs / 'wholeboard_capture.log'}", file=sys.stderr)
                _print_tail(logs / "wholeboard_capture.log", 8, stream=sys.stderr)
                return rc_cap
            _print_tail(logs / "wholeboard_capture.log", 8)

    # ── 检测 0 板降级 ─────────────────────────────────────────────────────
    resume_final = (ocr_backend == "api" and skip(1) and skip(2) and not skip(3)
                    and _current_first_pass(v))
    two_pass = (ocr_backend == "api") and (not skip(2) or resume_final)
    n_boards = -1
    if (v / "boards.json").is_file():
        try:
            n_boards = len(json.loads((v / "boards.json").read_text(encoding="utf-8")).get("boards", []))
        except Exception:
            n_boards = -1
    no_board = (n_boards == 0)
    if no_board:
        two_pass = False
        print("  ⚠️ 0 板（口授课/考试课）：自动切纯音频讲义模式（跳过 ③④）", flush=True)

    # ── ③a OCR 首轮 / 单轮 OCR ────────────────────────────────────────────
    if not skip(3) and not no_board and not resume_final:
        if two_pass and early_ocr_rc is not None:
            if early_ocr_rc != 0:
                return early_ocr_rc
        elif two_pass:
            say("3/7 板级 OCR · 首轮（给 ASR 当上下文）")
            if env.get("OCR_PASS1_READY", "0") == "1" and (v / "ocr.pass1.json").is_file() and (v / "ocr.pass1.json").stat().st_size > 0:
                print("  复用已校验的首轮 OCR", flush=True)
            elif (economy and IS_WIN and parallel_pipeline and env.get("ASR_BACKEND") == "local"
                  and not asr_already_ran and not skip(2) and _total_ram_mb() >= 16000):
                if (rc := asr_with_ocr()):
                    return rc
            else:
                rc = run_ocr(v / "board_ocr_pass1", v / "ocr.pass1.json")
                if rc != 0:
                    return rc
        else:
            if parallel_pipeline and ocr_backend == "api" and not skip(4):
                say("3/7 板级 OCR ‖ 4/7 板书手绘图提取（并行）")
                pictures_already_ran = True
                with ThreadPoolExecutor(max_workers=2) as ex:
                    f_ocr = ex.submit(run_ocr, v / "board_ocr", v / "ocr.json", asr_ctx_args())
                    f_pic = ex.submit(run_pictures, "ocr.json")
                    rc_ocr = f_ocr.result()
                    rc_pic = f_pic.result()
                if rc_ocr != 0:
                    return rc_ocr
                if rc_pic != 0:
                    _print_tail(logs / "pictures.log", 8, stream=sys.stderr)
                    return rc_pic
                _print_tail(logs / "pictures.log", 4)
            else:
                say("3/7 板级 OCR")
                rc = run_ocr(v / "board_ocr", v / "ocr.json", asr_ctx_args())
                if rc != 0:
                    return rc

    # ── ②' ASR 转写（板书上下文）──────────────────────────────────────────
    if not skip(2) and not asr_already_ran:
        say("2/7 ASR 转写（Qwen3-ASR，板书上下文）")
        rc = run_asr(two_pass)
        if rc != 0:
            print(f"  ASR 失败，日志：{logs / 'asr.log'}", file=sys.stderr, flush=True)
            _print_tail(logs / "asr.log", 8, stream=sys.stderr)
            return 1
        for ln in _tail_lines(logs / "asr.log", 40):
            if ln.startswith("[Qwen3-ASR]"):
                print(ln, flush=True)

    # 并行转写时首轮 OCR 尚不可用。课件中反复出现的术语大面积缺失才回退。
    if (env.get("JIXUE_SENSE_DIR") and not skip(2) and not skip(3) and two_pass
            and (v/"ocr.pass1.json").is_file() and (v/"asr.json").is_file()):
        transcript = json.loads((v/"asr.json").read_bytes())
        if isinstance(transcript.get("asr"), dict) and transcript["asr"].get("model") == "sensevoice-small-int8":
            sys.path.insert(0, str(STEPS/"02_asr"))
            from mac_sense import align_terms, save_aligned, weak_vocabulary
            first_ocr = json.loads((v/"ocr.pass1.json").read_bytes())
            changed = align_terms(first_ocr, transcript)
            if changed:
                try:
                    save_aligned(transcript, v/"asr.json", v/f"{vid.stem}.srt")
                    print(f"  本地转写按板书核对了 {changed} 句，时间戳不变", flush=True)
                except OSError:
                    transcript = json.loads((v/"asr.json").read_bytes())
                    print("  字幕写入受限，按已保存的转写继续", flush=True)
            if weak_vocabulary(first_ocr, transcript["text"]):
                say("2/7 本地转写与板书术语偏差较大，改用 Filetrans")
                env.pop("JIXUE_SENSE_DIR", None)
                if run_asr(True):
                    print("  Filetrans 不可用，沿用已保存的本地转写并保留板书互证", flush=True)

    if two_pass and not no_board and (v / "boards.json").is_file():
        current = json.loads((v / "boards.json").read_bytes())
        if current.get("excluded_portal_screens") and current.get("boards") == []:
            no_board, two_pass = True, False
            print("  仅有网络服务页，继续按音频生成", flush=True)

    # ── ③b OCR 终稿（+ 可选并行 ④ 提图）──────────────────────────────────
    if not skip(3) and two_pass:
        if parallel_pipeline and ocr_backend == "api" and not skip(4) and not no_board and not pictures_already_ran:
            say("3/7 板级 OCR · 终稿 ‖ 4/7 板书手绘图提取（并行）")
            pictures_already_ran = True
            with ThreadPoolExecutor(max_workers=2) as ex:
                f_ocr = ex.submit(run_ocr_final)
                f_pic = ex.submit(run_pictures, "ocr.pass1.json")
                rc_ocr = f_ocr.result()
                rc_pic = f_pic.result()
            if rc_ocr != 0:
                return rc_ocr
            if rc_pic != 0:
                _print_tail(logs / "pictures.log", 8, stream=sys.stderr)
                return rc_pic
            _print_tail(logs / "pictures.log", 4)
        else:
            say("3/7 板级 OCR · 终稿（讲话上下文）")
            rc = run_ocr_final()
            if rc != 0:
                return rc

    # ── ④ 手绘图提取 ──────────────────────────────────────────────────────
    if not skip(4) and not no_board and not pictures_already_ran:
        say("4/7 板书手绘图提取")
        rc = run_pictures("ocr.json")
        if rc != 0:
            _print_tail(logs / "pictures.log", 8, stream=sys.stderr)
            return rc
        _print_tail(logs / "pictures.log", 3)

    # ── ⑤ 互证 + 嵌图 ─────────────────────────────────────────────────────
    if env.get("REFINE", "1") == "1" and not skip(5):
        say("5/7 语音分节" if no_board else "5/7 OCR × ASR 互证 + 嵌图")
        refine_profile = env.get("REFINE_PROFILE", "").strip() or "stub"
        for src_name, prev_name in (("fuse.json", "fuse.prev.json"), ("fuse.audit.json", "fuse.prev.audit.json")):
            if (v / src_name).is_file():
                (v / src_name).replace(v / prev_name)
        ref_cmd = [
            py, "-u", str(STEPS / "05_refine" / "tune_ocr_asr.py"),
            str(v), "--profile", refine_profile, "--video", str(vid),
        ]
        if no_board:
            ref_cmd.append("--audio-only")
        if env.get("REFINE_APPLY", "0") == "1":
            ref_cmd.append("--apply")
        ref_log = logs / "refine.log"
        rc = _run_to_log(ref_cmd, ref_log, stage_env())
        if rc == 0:
            _print_tail(ref_log, 12)
            _run_to_log([py, "-u", str(STEPS / "05_refine" / "report.py"), str(v)], ref_log, stage_env(), append=True)
            _print_tail(ref_log, 1)
        else:
            print(f"⚠️  互证失败，已跳过（⑥ 会因此找不到 fuse.json）；详见 {ref_log}", flush=True)
            _print_tail(ref_log, 12)

    # ── ⑥ JSON to TeX ─────────────────────────────────────────────────────
    tex_args: list[str] = []
    if tex_backend == "api":
        if not env.get("TIER2_API"):
            tex_args += ["--api", "shared", "--max-tokens", env.get("TIER2_MAX_TOKENS", "8192")]
            if env.get("TIER2_MODEL"):
                tex_args += ["--model", env["TIER2_MODEL"]]
        else:
            tex_args += ["--api", env["TIER2_API"], "--model", env.get("TIER2_MODEL", "GLM-4.6"),
                         "--max-tokens", env.get("TIER2_MAX_TOKENS", "8192")]
            if env.get("TIER2_API_KEY"):
                tex_args += ["--api-key", env["TIER2_API_KEY"]]
    if env.get("TIER2_PROFILE"):
        tex_args += ["--profile", env["TIER2_PROFILE"]]
    if env.get("TIER2_REASONING_MODE"):
        tex_args += ["--reasoning-mode", env["TIER2_REASONING_MODE"]]
    if env.get("TIER2_COURSE_LEDGER") == "0":
        tex_args.append("--no-course-ledger")
    elif env.get("TIER2_COURSE_LEDGER") == "1":
        tex_args.append("--course-ledger")
    if env.get("TIER2_SECTION_SUMMARY"):
        tex_args += ["--section-summary", env["TIER2_SECTION_SUMMARY"]]

    writer_backend = (env.get("WRITER_BACKEND") or "dsh_remote").strip().lower()
    use_dsh_family = writer_backend in ("dsh", "dsh_remote", "dsh_local")
    if not skip(7):
        if economy:
            say("6/7 云端分章写稿（本地调度、数字核查和拼稿）")
            path = logs / "dsh_writer.log"
            rc = _run_to_log([py, "-u", str(STEPS / "06_dsh_writer/efficient_writer.py"),
                              str(v), str(vid)], path, stage_env())
            _print_tail(path, 10, stream=sys.stderr if rc else sys.stdout)
            if rc:
                return rc
        elif use_dsh_family:
            force_remote = writer_backend == "dsh_remote" or (writer_backend == "dsh" and env.get("DSH_FORCE_REMOTE") == "1")
            use_remote = force_remote
            if use_remote:
                say("6/7 DSH 云端 Agent 讲义生成（自动断点续写，完成后独立审校）")
                dsh_log = logs / "dsh_writer.log"
                remote_args = [
                    py, "-u", str(STEPS / "06_dsh_writer" / "remote_dsh_client.py"),
                    str(v), "--out", str(v / "notes.tex"), "--video", str(vid),
                    "--mark-mode", env.get("MARK_MODE", "copy"),
                    "--timeout", env.get("DSH_TIMEOUT", "1800"),
                ]
                if env.get("DSH_REMOTE_URL"):
                    remote_args += ["--remote-url", env["DSH_REMOTE_URL"]]
                rc = _run_to_log(remote_args, dsh_log, stage_env())
                if rc != 0:
                    print(f"⚠️ 云端 DSH 讲义生成失败；详见 {dsh_log}", file=sys.stderr, flush=True)
                    _print_tail(dsh_log, 12, stream=sys.stderr)
                    return 1
                _print_tail(dsh_log, 6)
            else:
                say("6/7 DSH 原生 Agent 讲义生成（自动断点续写，完成后独立审校）")
                dsh_log = logs / "dsh_writer.log"
                dsh_args = [
                    py, "-u", str(STEPS / "06_dsh_writer" / "dsh_writer.py"),
                    str(v), "--out", str(v / "notes.tex"), "--pdf-dir", str(v / "build"),
                    "--mark-mode", env.get("MARK_MODE", "copy"),
                    "--timeout", env.get("DSH_TIMEOUT", "1800"),
                ]
                if env.get("TIER2_API"):
                    dsh_args += ["--api", env["TIER2_API"]]
                if env.get("TIER2_MODEL"):
                    dsh_args += ["--model", env["TIER2_MODEL"]]
                rc = _run_to_log(dsh_args, dsh_log, stage_env())
                if rc != 0:
                    print(f"⚠️ DSH 讲义生成失败；详见 {dsh_log}", file=sys.stderr, flush=True)
                    _print_tail(dsh_log, 12, stream=sys.stderr)
                    return 1
                _print_tail(dsh_log, 6)
        else:
            say(f"6/7 JSON to TeX（{tex_backend}：通读分节 → 逐节写稿）")
            j2t_log = logs / "json_to_tex.log"
            rc = _run_to_log(
                [py, "-u", str(STEPS / "06_json_to_tex" / "json_to_tex.py"),
                 str(v), "--mark-mode", env.get("MARK_MODE", "copy"),
                 "--out", str(v / "notes.tex"), *tex_args],
                j2t_log, stage_env(),
            )
            if rc != 0:
                print(f"⚠️ JSON to TeX 失败；详见 {j2t_log}", file=sys.stderr, flush=True)
                _print_tail(j2t_log, 12, stream=sys.stderr)
                return 1
            _print_tail(j2t_log, 6)

    # ── ⑥b 内容校验与局部纠错 ────────────────────────────────────────────
    _repair_directory_title(v)

    def chapter_evidence():
        if not (v / "chapter_request.json").is_file():
            return None
        writer_path = str(STEPS / "06_dsh_writer")
        if writer_path not in sys.path:
            sys.path.insert(0, writer_path)
        from numeric_evidence import bound_request
        return bound_request(v)

    def review_common_args() -> list[str]:
        out: list[str] = []
        if chapter_evidence():
            out += ["--fuse", str(v / "fuse.verified.json")]
        if env.get("CONTENT_REVIEW_NO_MODEL", "0") == "1":
            out.append("--skip-model")
        elif tex_backend == "api":
            out += ["--api", env.get("TIER2_API") or "shared"]
            mdl = env.get("CONTENT_REVIEW_MODEL") or env.get("TIER2_MODEL")
            if mdl:
                out += ["--model", mdl]
        else:
            out += ["--api", "http://127.0.0.1:8080/v1", "--model", env.get("CONTENT_REVIEW_MODEL", "local")]
        for env_k, flag in (
            ("CONTENT_REVIEW_WORKFLOW", "--workflow"),
            ("CONTENT_REVIEW_RUNS", "--runs"),
            ("CONTENT_REVIEW_AGGREGATE", "--aggregate"),
            ("CONTENT_REVIEW_BLOCK_LINES", "--block-lines"),
            ("CONTENT_REVIEW_BLOCK_CHARS", "--block-chars"),
            ("CONTENT_REVIEW_MAX_TOKENS", "--review-max-tokens"),
            ("CONTENT_REVIEW_TIMEOUT", "--review-timeout"),
            ("CONTENT_REVIEW_TEMPERATURE", "--review-temperature"),
        ):
            if env.get(env_k):
                out += [flag, env[env_k]]
        return out

    def review_query(mode: str) -> tuple[int, str]:
        r = subprocess.run(
            [py, "-u", str(STEPS / "06b_content_review" / "content_review.py"),
             str(v), mode, *review_common_args()],
            capture_output=True, text=True, cwd=str(ROOT), env=stage_env(),
            creationflags=_creationflags(env),
        )
        return r.returncode, (r.stdout or "").strip()

    # 编译失败凭据只供紧邻的同任务重试使用。旧日志、已成功交付或未进入编译均不算。
    failure_file = logs / ".review_compile_failed"
    try:
        previous_failure = failure_file.read_text("ascii")
        failure_file.unlink()
    except (OSError, ValueError):
        previous_failure = ""
    compile_key = ""
    resumed_state = ""
    if (previous_failure and env.get("L2T_RESUME_FAILED_COMPILE") == "1"
            and all(skip(n) for n in (1, 2, 3, 4, 5, 7)) and not skip(8) and not skip(9)
            and previous_failure == _compile_retry_key(v, env)):
        check_rc, state = review_query("--check-compile-retry")
        if check_rc == 0 and state in ("errors_after_patch", "patch_refused", "patched"):
            resumed_state, compile_key = state, previous_failure

    tex_to_compile = v / "notes.tex"
    if env.get("L2T_IGNORE_REVIEW") == "1":
        tex_to_compile = v / "notes.annotated.tex"
        rc = _run_to_log([py, "-u", str(STEPS / "06b_content_review" / "annotate_tex.py"),
                          str(v), "--out", str(tex_to_compile), "--state", "manual"],
                         logs / "annotate_tex.log", stage_env())
        if rc or not tex_to_compile.is_file():
            print("标红失败，已停止编译，请重新校验", file=sys.stderr)
            return 1
        print("  内容校验状态：annotated（用户选择保留标红疑点）", flush=True)
    elif not skip(9):
        review_state = "failed"
        if not (v / "notes.tex").is_file():
            if not skip(7):
                print("  ⚠️ 没有 notes.tex（⑥ 被跳过？）：校验无输入，已跳过", file=sys.stderr, flush=True)
            review_state = "no_notes"
        elif resumed_state:
            review_state = resumed_state
            print("  上次编译失败，稿件和证据未变，保留完整初审与局部复查结论，仅重试编译。", flush=True)
        elif skip(7) and env.get("L2T_FORCE_REVIEW") != "1" and review_query("--check-report")[0] == 0:
            review_state = "reused"
            print(f"  复用已有校验报告：{v / 'content_review.json'}（notes.tex 与评审配置均未变）", flush=True)
        else:
            say("6/7 内容校验（分块多路独立评审）")
            rev_args = [py, "-u", str(STEPS / "06b_content_review" / "content_review.py"),
                        str(v), "--attempt", "1", *review_common_args()]
            if env.get("CONTENT_REVIEW", "1") == "0":
                rev_args.append("--unblocked")
            rev_log = logs / "content_review.log"
            rev_rc = _run_to_log(rev_args, rev_log, stage_env())
            _print_tail(rev_log, 6)
            _, rev_word = review_query("--status-word")
            rev_word = rev_word or "missing"
            if rev_rc in (2, 4):
                review_state = "failed"
            elif rev_word == "errors":
                review_state = "errors"
            elif rev_word == "pass":
                review_state = "pass"
            elif rev_word == "not_reviewed":
                review_state = "unverified"
            elif rev_word == "unavailable":
                review_state = "unavailable"
            else:
                review_state = "failed"

            if review_state == "errors":
                print(f"  ❌ 校验发现共识问题：报告 {v / 'content_review.json'}", flush=True)
                if env.get("CONTENT_REWRITE", "1") != "1" or env.get("CONTENT_PATCH", "1") != "1":
                    review_state = "errors_no_rewrite"
                elif review_query("--check-rewrite")[0] != 0:
                    review_state = "errors_no_rewrite"
                else:
                    say("6/7 按报告做局部纠错（只改错误所在的最小单元）")
                    patch_log = logs / "content_patch.log"
                    p_rc = _run_to_log(
                        [py, "-u", str(STEPS / "06b_content_review" / "content_review.py"),
                         str(v), "--auto-repair", *review_common_args()],
                        patch_log, stage_env(),
                    )
                    _print_tail(patch_log, 8)
                    _, p_word = review_query("--status-word")
                    p_word = p_word or "missing"
                    if p_word == "errors" and p_rc in (1, 5) and not skip(8):
                        compile_key = _compile_retry_key(v, env)
                    if p_rc == 0 and p_word == "pass":
                        review_state = "patched"
                        compile_key = _compile_retry_key(v, env)
                    elif p_rc in (1, 3):
                        review_state = "errors_after_patch"
                    elif p_rc == 5:
                        review_state = "patch_refused"
                    elif p_rc == 6:
                        review_state = "unverified_after_patch"
                    elif p_rc in (2, 4):
                        review_state = "patch_failed"
                    elif p_word == "errors":
                        review_state = "errors_after_patch"
                    elif p_word in ("unavailable", "not_reviewed", "partial"):
                        review_state = "unverified_after_patch"
                    else:
                        review_state = "patch_failed"
                    if review_state != "patched":
                        print("  仅保留已验收的修改，未解决项详见校验报告", flush=True)

        print(f"  内容校验状态：{review_state}（报告 {v / 'content_review.json'}）", flush=True)
        ann_script = STEPS / "06b_content_review" / "annotate_tex.py"


        auto_pdf = env.get("L2T_AUTO_PDF") == "1" and not skip(8)
        if auto_pdf and (not tex_to_compile.is_file() or not tex_to_compile.stat().st_size):
            print("找不到可编译的讲义原稿", file=sys.stderr)
            return 1
        if auto_pdf or review_state in ("pass", "reused", "patched"):
            if review_state not in ("pass", "reused", "patched"):
                print("  审校记录保留，继续编译正式稿；不采用未验收的补丁。", flush=True)
            if ann_script.is_file():
                subprocess.run([py, "-u", str(ann_script), str(v), "--clear"],
                               stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                               cwd=str(ROOT), env=stage_env(), creationflags=_creationflags(env))
        elif review_state in ("errors", "errors_after_patch", "patch_refused", "errors_no_rewrite"):
            print("内容校验暂停：仍有共识问题，保留旧 PDF。请重试或手动选择标红编译。", file=sys.stderr)
            return 1
        elif review_state in ("unavailable", "unverified") and env.get("L2T_GATEWAY_URL") and env.get("CONTENT_REVIEW", "1") != "0":
            print("内容校验未完成，保留旧 PDF，请稍后重试", file=sys.stderr, flush=True)
            return 1
        elif review_state in ("patch_failed", "failed", "unverified_after_patch"):
            if review_state != "failed" or env.get("CONTENT_REVIEW", "1") != "0":
                print(f"❌ 内容校验或局部纠错未完成（状态 {review_state}）：不覆盖旧 PDF", file=sys.stderr, flush=True)
                return 1

    # ── ⑦ TeX to PDF（本地编译）──────────────────────────────────────────
    if not skip(8):
        req = chapter_evidence()
        if req:
            from numeric_evidence import check_anchors
            check_anchors(tex_to_compile.read_text("utf8"), req["verified"])
        if resumed_state and compile_key != _compile_retry_key(v, env):
            print("原稿、审校记录或材料在恢复期间发生变化，已停止编译，请重新校验。", file=sys.stderr)
            return 1
        say("7/7 TeX to PDF（本地编译）")
        pdf_log = logs / "tex_to_pdf.log"
        rc_pdf = _run_to_log(
            [py, "-u", str(STEPS / "07_tex_to_pdf" / "tex_to_pdf.py"),
             str(tex_to_compile), "--outdir", str(v / "build")],
            pdf_log, stage_env(),
        )
        if rc_pdf != 0:
            if compile_key and rc_pdf in (1, 2, 4) and compile_key == _compile_retry_key(v, env):
                try:
                    failure_file.write_text(compile_key, encoding="ascii")
                except OSError:
                    print("  未能保存编译失败记录，下次将重新校验", file=sys.stderr)
            print(f"⚠️ PDF 编译失败；详见 {pdf_log}", file=sys.stderr, flush=True)
            _print_tail(pdf_log, 12, stream=sys.stderr)
            return 1
        _print_tail(pdf_log, 5)

    # ── 后置评分卡与成本账单（不阻断）─────────────────────────────────────
    for script_rel, log_name in (
        ("eval/quality_scorecard.py", "quality_scorecard.log"),
        ("eval/cost_report.py", "cost_report.log"),
    ):
        sp = ROOT / script_rel
        if sp.is_file():
            _run_to_log([py, "-u", str(sp), str(v)], logs / log_name, stage_env())

    say("全链路完成")
    print(f"总耗时: {time.time() - t_all:.1f}s", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
