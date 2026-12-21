# -*- coding: utf-8 -*-
"""用 FFmpeg 抽取音频，由 Qwen3-ASR 本地转写。"""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
from pathlib import Path
from tempfile import TemporaryDirectory
import wave
from typing import Callable

from . import ondemand
from .config import ROOT, project_path

REPO_ROOT = ROOT.parent
ASR_QWEN_SCRIPT = REPO_ROOT / "steps" / "02_asr" / "asr_qwen.py"
ASR_API_SCRIPT = REPO_ROOT / "steps" / "02_asr" / "asr_api.py"
ASR_HOTWORDS = REPO_ROOT / "steps" / "02_asr" / "hotwords-default.txt"


def has_cuda_gpu() -> bool:
    """检测本机是否存在可用的 NVIDIA 独立显卡（显存 > 0 MB）。"""
    try:
        kw: dict = {"capture_output": True, "text": True, "timeout": 5}
        if os.name == "nt":
            kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        r = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.total", "--format=csv,noheader,nounits"],
            **kw,
        )
        if r.returncode == 0 and r.stdout:
            digits = "".join(ch for ch in r.stdout.splitlines()[0] if ch.isdigit())
            return bool(digits and int(digits) > 0)
    except Exception:
        pass
    return False


def should_use_cloud_asr() -> bool:
    """无独立显卡（或显式设 ASR_BACKEND=api）时自动启用云端 ASR。"""
    mode = (os.environ.get("ASR_BACKEND") or "auto").strip().lower()
    if mode == "api":
        return True
    if mode == "local":
        return False
    return not has_cuda_gpu()

_QWEN_LANG_MAP = {
    "zh": "Chinese",
    "zh-cn": "Chinese",
    "chinese": "Chinese",
    "en": "English",
    "english": "English",
    "ja": "Japanese",
    "japanese": "Japanese",
    "ko": "Korean",
    "korean": "Korean",
    "auto": "auto",
}

# ---------------------------------------------------------------- ffmpeg ---

def _find_bin(name: str, env_key: str) -> str:
    """按环境变量 -> 随包 bin/ -> PATH -> ~/.local/bin -> 系统目录查找可执行文件。"""
    exe = f"{name}.exe" if os.name == "nt" else name
    cands: list[str] = []
    env_val = os.environ.get(env_key, "").strip()
    if env_val:
        cands.extend([str(project_path(env_val)), env_val])
    cands.extend([
        str(ROOT / "bin" / exe),
        str(REPO_ROOT / "tools" / "bin" / exe),
        str(REPO_ROOT / "bin" / exe),
    ])
    which = shutil.which(name) or shutil.which(exe)
    if which:
        cands.append(which)
    cands.extend([
        str(Path.home() / ".local" / "bin" / exe),
    ])
    if os.name != "nt":
        cands.extend([f"/usr/local/bin/{name}", f"/usr/bin/{name}"])
    for cand in cands:
        p = Path(cand)
        if p.is_file() and (os.name == "nt" or os.access(p, os.X_OK)):
            return str(p)
    return name


def _find_ffmpeg() -> str:
    ondemand.ensure("media")
    if ondemand.enabled():
        return str(ondemand.media_bin() / "ffmpeg.exe")
    return _find_bin("ffmpeg", "LECTURE_FFMPEG")


def _find_ffprobe() -> str:
    ondemand.ensure("media")
    if ondemand.enabled():
        return str(ondemand.media_bin() / "ffprobe.exe")
    ffprobe = _find_bin("ffprobe", "LECTURE_FFPROBE")
    if Path(ffprobe).is_file():
        return ffprobe
    # 兜底：若 ffmpeg 位于非 PATH 目录，同目录往往有 ffprobe
    ff = Path(_find_ffmpeg())
    sib = ff.parent / ("ffprobe.exe" if os.name == "nt" else "ffprobe")
    if sib.is_file():
        return str(sib)
    return ffprobe


def _run_media_tool(tool: str, executable: str, args: list[str],
                    paths: dict[int, Path], *, timeout: float | None = None):
    options = {"capture_output": True, "encoding": "utf-8", "errors": "replace",
               "timeout": timeout, "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0)}
    try:
        return subprocess.run([executable, *args], **options)
    except OSError as exc:
        use_wsl = os.name == "nt" and os.environ.get("L2T_RUNTIME", "").strip().lower() == "wsl"
        if not use_wsl or (not isinstance(exc, FileNotFoundError)
                           and getattr(exc, "winerror", None) not in (193, 216)):
            raise
        from .pipeline import _wsl_path, _wsl_prefix
        prefix = _wsl_prefix(REPO_ROOT)
        linux_args = list(args)
        for index, path in paths.items():
            linux_args[index] = _wsl_path(path.resolve(), prefix)
        try:
            result = subprocess.run([*prefix, tool, *linux_args], **options)
            if result.returncode == 127 or (result.returncode and "execvpe(" + tool in result.stderr):
                result = subprocess.run([*prefix, "bash", "-lc",
                                         'export PATH="$HOME/.local/bin:$PATH"; exec "$@"',
                                         "lecture2tex-media", tool, *linux_args], **options)
        except FileNotFoundError as wsl_error:
            raise RuntimeError(f"Windows 无可用的 {tool}，也找不到 WSL。请安装 Windows 版 FFmpeg。") from wsl_error
        if result.returncode and ("Wsl/Service/" in result.stderr.replace("\0", "")):
            raise RuntimeError(f"无法通过 WSL 运行 {tool}，请检查 Ubuntu 是否能正常启动。")
        if result.returncode == 127 or (result.returncode and "execvpe(" + tool in result.stderr):
            raise RuntimeError(f"Windows 与 WSL 均无可用的 {tool}，请安装 FFmpeg。")
        return result


def probe_duration(path: str) -> float | None:
    try:
        args = ["-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(path)]
        out = _run_media_tool("ffprobe", _find_ffprobe(), args,
                              {len(args) - 1: Path(path)}, timeout=60)
        return float(out.stdout.strip())
    except Exception:
        return None


def extract_audio(media: str, out_wav: Path, on_log=lambda m: None) -> None:
    """只解码音轨，生成 16 kHz 单声道 PCM WAV。"""
    out_wav.parent.mkdir(parents=True, exist_ok=True)
    on_log("正在抽取音频，跳过视频、字幕和数据流 …")
    ffmpeg = _find_ffmpeg()
    with TemporaryDirectory(dir=out_wav.parent) as tmp:
        staged = Path(tmp) / "audio.wav"
        args = ["-nostdin", "-y", "-i", str(media), "-vn", "-sn", "-dn",
                "-ac", "1", "-ar", "16000", "-acodec", "pcm_s16le",
                "-loglevel", "error", str(staged)]
        try:
            result = _run_media_tool("ffmpeg", ffmpeg, args, {3: Path(media), len(args) - 1: staged})
        except FileNotFoundError as exc:
            raise RuntimeError(f"未找到 ffmpeg（尝试执行 {ffmpeg}），请安装 ffmpeg 或设置 LECTURE_FFMPEG") from exc
        if result.returncode:
            stderr = (result.stderr or "").strip()
            if "Output file does not contain any stream" in stderr:
                raise RuntimeError("文件没有音轨，无法生成纯语音总结")
            raise RuntimeError("ffmpeg 抽取音频失败:\n" + "\n".join(stderr.splitlines()[-6:]))
        if not staged.is_file():
            raise RuntimeError("文件没有可用的音频")
        with wave.open(str(staged), "rb") as wav:
            if not wav.getnframes():
                raise RuntimeError("音轨没有可用的音频")
        staged.replace(out_wav)
    on_log(f"音频抽取完成: {out_wav.name} ({out_wav.stat().st_size / 1e6:.1f} MB)")


def require_speech(transcript: dict) -> None:
    if not any((part.get("text") or "").strip() for part in transcript["segments"]):
        raise RuntimeError("音轨中未识别到语音，无法生成纯语音总结")


class CancelledError(RuntimeError):
    pass


# ----------------------------------------------------------- Qwen3-ASR ---

def _find_qwen_asr_python() -> str | None:
    env_py = os.environ.get("ASR_PY", "").strip()
    if env_py and Path(env_py).is_file():
        return env_py
    if os.name == "nt":
        from .pipeline import native_windows_python
        shared = native_windows_python()
        if shared and Path(shared).with_name("l2t-shared-asr").is_file():
            return str(shared)
        cand = Path(r"D:\venvs\asr\Scripts\python.exe")
        if cand.is_file():
            return str(cand)
        cand = Path.home() / "venvs" / "asr" / "Scripts" / "python.exe"
        return str(cand) if cand.is_file() else None
    for cand in (
        Path.home() / "venvs" / "asr" / "bin" / "python",
        Path.home() / "venvs" / "asr" / "bin" / "python3",
    ):
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def _qwen_wsl_command(prefix: list[str], args: list[str]) -> list[str]:
    # 文件名和提示词作为位置参数传递。
    return [*prefix, "bash", "-lc",
            'export PATH="$HOME/.local/bin:$PATH"; '
            'exec "${ASR_PY:-$HOME/venvs/asr/bin/python}" "$@"',
            "lecture2tex-asr", *args]


def qwen_asr_available() -> bool:
    if ondemand.enabled():
        return True
    if not ASR_QWEN_SCRIPT.is_file():
        return False
    has_bundled_vad = (REPO_ROOT / "steps" / "02_asr" / "assets" / "silero_vad_v6.onnx").is_file()
    req_pkgs = "('qwen_asr', 'onnxruntime')" if has_bundled_vad else "('qwen_asr', 'silero_vad', 'onnxruntime')"
    probe = ["-c", f"from importlib.util import find_spec; "
             f"raise SystemExit(any(find_spec(p) is None for p in {req_pkgs}))"]
    python = _find_qwen_asr_python()
    if python:
        command = [python, *probe]
    elif os.name == "nt" and shutil.which("wsl.exe"):
        from .pipeline import _wsl_prefix
        command = _qwen_wsl_command(_wsl_prefix(REPO_ROOT), probe)
    else:
        return False
    try:
        result = subprocess.run(command, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                timeout=25, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0))
    except (OSError, subprocess.TimeoutExpired):
        return False
    return result.returncode == 0


def _qwen_language(language: str) -> str:
    key = (language or "auto").strip().lower()
    return _QWEN_LANG_MAP.get(key, "auto")


def _clean_subproc_env() -> dict[str, str]:
    """还原旧客户端设置过的 CUDA 库路径，并把 FFmpeg 所在目录加入 PATH。"""
    env = dict(os.environ)
    if "VIDSUM_ORIG_LD_LIBRARY_PATH" in env:
        orig = env.pop("VIDSUM_ORIG_LD_LIBRARY_PATH")
        if orig:
            env["LD_LIBRARY_PATH"] = orig
        else:
            env.pop("LD_LIBRARY_PATH", None)
    if os.name == "nt" and Path(r"D:\venvs\cache\huggingface").is_dir():
        env.setdefault("HF_HOME", r"D:\venvs\cache\huggingface")
    extra_bins: list[str] = []
    local_bin = Path.home() / ".local" / "bin"
    if local_bin.is_dir():
        extra_bins.append(str(local_bin))
    ff = Path(_find_ffmpeg())
    if ff.is_file():
        extra_bins.append(str(ff.parent))
    if extra_bins:
        cur_path = env.get("PATH", "")
        parts = [p for p in cur_path.split(os.pathsep) if p]
        for b in reversed(extra_bins):
            if b not in parts:
                parts.insert(0, b)
        env["PATH"] = os.pathsep.join(parts)
    env["PYTHONUNBUFFERED"] = "1"
    return env


def transcribe_qwen(
    wav_path: Path,
    language: str = "auto",
    cancel: threading.Event | None = None,
    on_log: Callable[[str], None] = lambda m: None,
    on_live: Callable[[dict], None] | None = None,
    context: str = "",
) -> dict:
    """调用仓库 steps/02_asr/asr_qwen.py（Qwen3-ASR）转写音频。"""
    if not ASR_QWEN_SCRIPT.is_file():
        raise FileNotFoundError(f"未找到 Qwen3-ASR 脚本：{ASR_QWEN_SCRIPT}")
    wav_abs = Path(wav_path).resolve()
    q_lang = _qwen_language(language)
    generated = ondemand.ensure("generate", on_log, cancel)
    py_exe = generated.get("ASR_PY") or _find_qwen_asr_python()
    use_wsl = (os.name == "nt" and not py_exe and bool(shutil.which("wsl.exe")))
    if not py_exe and not use_wsl:
        raise FileNotFoundError("未找到 Qwen3-ASR 运行环境（~/venvs/asr/bin/python），请先配置 ASR_PY 或安装环境")

    on_log(f"使用 Qwen3-ASR 转写（语言 {q_lang}）…")
    t0 = time.time()
    tail_lines: list[str] = []

    with TemporaryDirectory(dir=wav_abs.parent) as tmp:
        out_json = Path(tmp) / "asr.json"
        env = _clean_subproc_env()
        env.update(generated)
        if use_wsl:
            from . import pipeline as pipelinemod
            prefix = pipelinemod._wsl_prefix(REPO_ROOT)
            w_script = pipelinemod._wsl_path(ASR_QWEN_SCRIPT, prefix)
            w_wav = pipelinemod._wsl_path(wav_abs, prefix)
            w_out = pipelinemod._wsl_path(out_json, prefix)
            args = [w_script, w_wav, "--language", q_lang, "--batch-size", "16", "--json", w_out]
            if ASR_HOTWORDS.is_file():
                args += ["--hotwords-file", pipelinemod._wsl_path(ASR_HOTWORDS, prefix)]
            if context.strip():
                args.append("--context=" + context.strip())
            cmd = _qwen_wsl_command(prefix, args)
        else:
            cmd = [
                py_exe, str(ASR_QWEN_SCRIPT), str(wav_abs),
                "--language", q_lang,
                "--batch-size", env.get("ASR_BATCH", "16"),
                "--json", str(out_json),
            ]
            if ASR_HOTWORDS.is_file():
                cmd += ["--hotwords-file", str(ASR_HOTWORDS)]
            if context.strip():
                cmd.append("--context=" + context.strip())

        pop_kw: dict = dict(
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
        )
        if os.name == "nt":
            pop_kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        else:
            pop_kw["start_new_session"] = True

        proc = subprocess.Popen(cmd, **pop_kw)
        prog_re = re.compile(r"(\d+)\s*/\s*(\d+)")

        def _reader():
            assert proc.stdout is not None
            for raw in proc.stdout:
                line = raw.strip()
                if not line:
                    continue
                tail_lines.append(line)
                if len(tail_lines) > 30:
                    tail_lines.pop(0)
                if "[Qwen3-ASR]" in line or line.startswith("💾"):
                    on_log(line)
                    m = prog_re.search(line)
                    if m and on_live:
                        cur, tot = int(m.group(1)), int(m.group(2))
                        if tot > 0 and cur <= tot:
                            pct = min(99, int(cur * 100 / tot))
                            on_live({"pct": pct, "speed": 1.0, "remain": 0, "text": line})

        rt = threading.Thread(target=_reader, daemon=True)
        rt.start()
        try:
            while proc.poll() is None:
                if cancel is not None and cancel.is_set():
                    try:
                        if os.name == "nt":
                            proc.terminate()
                        else:
                            os.killpg(proc.pid, signal.SIGTERM)
                    except OSError:
                        pass
                    try:
                        proc.wait(timeout=8)
                    except subprocess.TimeoutExpired:
                        try:
                            if os.name == "nt":
                                proc.kill()
                            else:
                                os.killpg(proc.pid, signal.SIGKILL)
                        except OSError:
                            pass
                    raise CancelledError("已取消")
                time.sleep(0.2)
        finally:
            rt.join(timeout=5)

        if proc.returncode != 0:
            detail = "\n".join(tail_lines[-8:])
            raise RuntimeError(f"Qwen3-ASR 转写失败（exit {proc.returncode}）：\n{detail}")
        if not out_json.is_file():
            raise RuntimeError("Qwen3-ASR 未生成转写结果文件")
        data = json.loads(out_json.read_text(encoding="utf-8"))

    raw_segs = data.get("segments") or []
    segments = [
        {"start": round(float(s.get("start") or 0.0), 3),
         "end": round(float(s.get("end") or 0.0), 3),
         "text": (s.get("text") or "").strip()}
        for s in raw_segs if (s.get("text") or "").strip()
    ]
    if not segments:
        raise RuntimeError("未识别到任何语音内容（音轨可能是静音或纯音乐）")
    dur = float(data.get("duration") or 0.0) or (probe_duration(str(wav_abs)) or segments[-1]["end"])
    lang_out = data.get("language") or q_lang
    on_log(f"转写完成（Qwen3-ASR）：{len(segments)} 段，语言 {lang_out}，"
           f"耗时 {time.time() - t0:.0f}s（音频 {dur:.0f}s）")
    if on_live:
        on_live({"pct": 100, "speed": round(dur / max(time.time() - t0, 1e-6), 1),
                 "remain": 0, "text": segments[-1]["text"]})
    return {"language": lang_out, "duration": dur, "segments": segments}


def transcribe_cloud(
    wav_path: Path,
    language: str,
    cancel: threading.Event | None = None,
    on_log: Callable[[str], None] = lambda m: None,
    on_live: Callable[[dict], None] | None = None,
    context: str = "",
) -> dict:
    """调用统一语音入口。Mac 优先本地离线识别，实际来源以输出文件为准。"""
    import sys as _sys

    mac_env = ondemand.ensure("asr", on_log, cancel) if ondemand.mac_enabled() else {}
    asr_script = (Path(mac_env["JIXUE_ENGINE"]) / "steps/02_asr/asr_api.py"
                  if mac_env else ASR_API_SCRIPT)
    if not asr_script.is_file():
        raise FileNotFoundError(f"找不到云端 ASR 脚本：{asr_script}")
    wav_abs = Path(wav_path).resolve()
    api_python = _sys.executable
    if ondemand.enabled():
        import importlib.util
        ondemand.ensure("media", on_log, cancel)
        if not all(importlib.util.find_spec(n) for n in ("numpy", "onnxruntime")):
            ondemand.ensure("runtime", on_log, cancel)
            api_python = str(ondemand.ROOT / "python/python.exe")
    t0 = time.time()
    q_lang = _QWEN_LANG_MAP.get((language or "auto").strip().lower(), "auto")
    if mac_env.get("JIXUE_SENSE_DIR"):
        on_log("优先在本机使用 SenseVoice 转写，失败时使用 Filetrans。")
    else:
        on_log("使用云端 ASR 转写…")

    tail_lines: list[str] = []
    with TemporaryDirectory(prefix="l2t_asr_api_") as tmp:
        out_json = Path(tmp) / "asr.json"
        cmd = [
            api_python, "-u", str(asr_script), str(wav_abs),
            "--language", q_lang,
            "--workers", os.environ.get("ASR_API_WORKERS", "4"),
            "--json", str(out_json),
        ]
        if ASR_HOTWORDS.is_file():
            cmd += ["--hotwords-file", str(ASR_HOTWORDS)]
        if context.strip():
            cmd += ["--context", context.strip()]

        child_env = _clean_subproc_env()
        if mac_env:
            for key in ("JIXUE_SENSE_DIR", "ASR_API_KEY", "ASR_API_BASE_URL"):
                child_env.pop(key, None)
            child_env.update(ASR_MODE="filetrans")
            child_env.update(mac_env)
        pop_kw: dict = dict(
            stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
            text=True, encoding="utf-8", errors="replace",
            env=child_env,
        )
        if os.name == "nt":
            pop_kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        else:
            pop_kw["start_new_session"] = True

        proc = subprocess.Popen(cmd, **pop_kw)
        prog_re = re.compile(r"(\d+)\s*/\s*(\d+)")

        def _reader():
            assert proc.stdout is not None
            for raw in proc.stdout:
                line = raw.strip()
                if not line:
                    continue
                tail_lines.append(line)
                if len(tail_lines) > 30:
                    tail_lines.pop(0)
                if "[Cloud-ASR]" in line or line.startswith(("💾", "本地 SenseVoice", "本地转写不可用", "Filetrans")):
                    on_log(line)
                    m = prog_re.search(line)
                    if m and on_live:
                        cur, tot = int(m.group(1)), int(m.group(2))
                        if tot > 0 and cur <= tot:
                            on_live({"pct": min(99, int(cur * 100 / tot)), "speed": 1.0, "remain": 0, "text": line})

        rt = threading.Thread(target=_reader, daemon=True)
        rt.start()
        try:
            while proc.poll() is None:
                if cancel is not None and cancel.is_set():
                    try:
                        proc.terminate()
                    except OSError:
                        pass
                    raise CancelledError("已取消")
                time.sleep(0.2)
        finally:
            rt.join(timeout=5)
            if not rt.is_alive() and proc.stdout is not None:
                proc.stdout.close()

        if proc.returncode != 0:
            raise RuntimeError("语音转写失败：\n" + "\n".join(tail_lines[-8:]))
        if not out_json.is_file():
            raise RuntimeError("未生成转写结果文件")
        data = json.loads(out_json.read_text(encoding="utf-8"))

    raw_segs = data.get("segments") or []
    segments = [
        {"start": round(float(s.get("start") or 0.0), 3),
         "end": round(float(s.get("end") or 0.0), 3),
         "text": (s.get("text") or "").strip()}
        for s in raw_segs if (s.get("text") or "").strip()
    ]
    if not segments:
        raise RuntimeError("未识别到任何语音内容（音轨可能是静音或纯音乐）")
    dur = float(data.get("duration") or 0.0) or (probe_duration(str(wav_abs)) or segments[-1]["end"])
    lang_out = data.get("language") or q_lang
    actual = ("本地 SenseVoice" if (data.get("asr") or {}).get("model") == "sensevoice-small-int8"
              else "云端 ASR")
    on_log(f"转写完成（{actual}）：{len(segments)} 段，语言 {lang_out}，耗时 {time.time() - t0:.0f}s")
    if on_live:
        on_live({"pct": 100, "speed": round(dur / max(time.time() - t0, 1e-6), 1),
                 "remain": 0, "text": segments[-1]["text"]})
    return {"language": lang_out, "duration": dur, "segments": segments}


def transcribe(
    wav_path: Path,
    asr_cfg: dict,
    language: str,
    cancel: threading.Event | None = None,
    on_log: Callable[[str], None] = lambda m: None,
    on_live: Callable[[dict], None] | None = None,
) -> dict:
    """有独立显卡时用本地 Qwen3-ASR，无显卡时自动切换云端 ASR。"""
    context = str((asr_cfg or {}).get("initial_prompt") or "").strip()
    if should_use_cloud_asr() or not qwen_asr_available():
        return transcribe_cloud(wav_path, language, cancel=cancel, on_log=on_log,
                                on_live=on_live, context=context)
    return transcribe_qwen(wav_path, language, cancel=cancel, on_log=on_log,
                           on_live=on_live, context=context)
