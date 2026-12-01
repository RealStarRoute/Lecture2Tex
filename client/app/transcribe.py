# -*- coding: utf-8 -*-
"""音频抽取（ffmpeg）+ 本地语音转写（优先 faster-whisper，缺失时自动回退仓库 Qwen3-ASR）。"""
from __future__ import annotations

import json
import os
import re
import shutil
import signal
import subprocess
import threading
import time
import warnings
from pathlib import Path
from tempfile import TemporaryDirectory
import wave
from typing import Callable

from .config import ROOT, project_path
from .utils import find_local_models, resolve_model_path

REPO_ROOT = ROOT.parent
ASR_QWEN_SCRIPT = REPO_ROOT / "steps" / "02_asr" / "asr_qwen.py"
ASR_HOTWORDS = REPO_ROOT / "steps" / "02_asr" / "hotwords-default.txt"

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
    "auto": "Chinese",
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
    return _find_bin("ffmpeg", "LECTURE_FFMPEG")


def _find_ffprobe() -> str:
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
        if os.name != "nt" or (not isinstance(exc, FileNotFoundError)
                              and getattr(exc, "winerror", None) not in (193, 216)):
            raise
        from .pipeline import _wsl_path, _wsl_prefix
        prefix = _wsl_prefix(REPO_ROOT)
        linux_args = list(args)
        for index, path in paths.items():
            linux_args[index] = _wsl_path(path.resolve(), prefix)
        try:
            result = subprocess.run([*prefix, tool, *linux_args], **options)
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


# ------------------------------------------------------------- whisper ---

_model_cache: dict[tuple, object] = {}
_model_lock = threading.Lock()


def _resolve_device_compute(asr_cfg: dict, on_log) -> tuple[str, str]:
    device = (asr_cfg.get("device") or "auto").lower()
    compute = (asr_cfg.get("compute_type") or "auto").lower()
    if device == "auto":
        try:
            import ctranslate2
            device = "cuda" if ctranslate2.get_cuda_device_count() > 0 else "cpu"
        except Exception:
            device = "cpu"
    if compute == "auto":
        compute = "float16" if device == "cuda" else "int8"
    on_log(f"ASR 设备: {device} ({compute})")
    return device, compute


def load_model(asr_cfg: dict, on_log=lambda m: None):
    """加载（或复用）faster-whisper 模型。返回 (model, device)。"""
    model_ref = asr_cfg.get("model") or "faster-whisper-large-v3"
    device, compute = _resolve_device_compute(asr_cfg, on_log)
    path = resolve_model_path(model_ref)
    key = (path, device, compute)
    with _model_lock:
        if key in _model_cache:
            on_log(f"复用已加载模型: {Path(path).name} [{device}]")
            return _model_cache[key], device
        warnings.filterwarnings("ignore")
        from faster_whisper import WhisperModel
        on_log(f"加载模型 {Path(path).name} → {device}({compute})，首次需十几秒 …")
        import time
        t0 = time.time()
        m = WhisperModel(path, device=device, compute_type=compute)
        on_log(f"模型加载完成（{time.time()-t0:.1f}s）")
        _model_cache[key] = m
        return m, device


class CancelledError(RuntimeError):
    pass


# ----------------------------------------------------------- Qwen3-ASR ---

def _find_qwen_asr_python() -> str | None:
    env_py = os.environ.get("ASR_PY", "").strip()
    if env_py and Path(env_py).is_file():
        return env_py
    if os.name == "nt":
        cand = Path.home() / "venvs" / "asr" / "Scripts" / "python.exe"
        return str(cand) if cand.is_file() else None
    for cand in (
        Path.home() / "venvs" / "asr" / "bin" / "python",
        Path.home() / "venvs" / "asr" / "bin" / "python3",
    ):
        if cand.is_file() and os.access(cand, os.X_OK):
            return str(cand)
    return None


def qwen_asr_available() -> bool:
    if not ASR_QWEN_SCRIPT.is_file():
        return False
    if _find_qwen_asr_python():
        return True
    if os.name == "nt" and shutil.which("wsl.exe"):
        return True
    return False


def _qwen_language(language: str) -> str:
    key = (language or "auto").strip().lower()
    return _QWEN_LANG_MAP.get(key, "Chinese")


def _clean_subproc_env() -> dict[str, str]:
    """还原 client/run.sh 给 whisper 注入的 CUDA 库路径，并把 ffmpeg 所在目录加入 PATH。"""
    env = dict(os.environ)
    if "VIDSUM_ORIG_LD_LIBRARY_PATH" in env:
        orig = env.pop("VIDSUM_ORIG_LD_LIBRARY_PATH")
        if orig:
            env["LD_LIBRARY_PATH"] = orig
        else:
            env.pop("LD_LIBRARY_PATH", None)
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
    py_exe = _find_qwen_asr_python()
    use_wsl = (os.name == "nt" and not py_exe and bool(shutil.which("wsl.exe")))
    if not py_exe and not use_wsl:
        raise FileNotFoundError("未找到 Qwen3-ASR 运行环境（~/venvs/asr/bin/python），请先配置 ASR_PY 或安装环境")

    on_log(f"使用 Qwen3-ASR 转写（语言 {q_lang}）…")
    t0 = time.time()
    tail_lines: list[str] = []

    with TemporaryDirectory(dir=wav_abs.parent) as tmp:
        out_json = Path(tmp) / "asr.json"
        env = _clean_subproc_env()
        if use_wsl:
            from . import pipeline as pipelinemod
            prefix = pipelinemod._wsl_prefix(REPO_ROOT)
            w_script = pipelinemod._wsl_path(ASR_QWEN_SCRIPT, prefix)
            w_wav = pipelinemod._wsl_path(wav_abs, prefix)
            w_out = pipelinemod._wsl_path(out_json, prefix)
            parts = [
                'export PATH="$HOME/.local/bin:$PATH";',
                'PY="${ASR_PY:-$HOME/venvs/asr/bin/python}";',
                f'"$PY" "{w_script}" "{w_wav}" --language "{q_lang}" --batch-size 16 --json "{w_out}"',
            ]
            if ASR_HOTWORDS.is_file():
                w_hw = pipelinemod._wsl_path(ASR_HOTWORDS, prefix)
                parts[-1] += f' --hotwords-file "{w_hw}"'
            if (context or "").strip():
                safe_ctx = context.strip().replace('"', '\\"')
                parts[-1] += f' --context "{safe_ctx}"'
            cmd = [*prefix, "bash", "-lc", " ".join(parts)]
        else:
            cmd = [
                py_exe, str(ASR_QWEN_SCRIPT), str(wav_abs),
                "--language", q_lang,
                "--batch-size", "16",
                "--json", str(out_json),
            ]
            if ASR_HOTWORDS.is_file():
                cmd += ["--hotwords-file", str(ASR_HOTWORDS)]
            if (context or "").strip():
                cmd += ["--context", context.strip()]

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


def transcribe(
    wav_path: Path,
    asr_cfg: dict,
    language: str,
    cancel: threading.Event | None = None,
    on_log: Callable[[str], None] = lambda m: None,
    on_live: Callable[[dict], None] | None = None,
) -> dict:
    """转写 wav -> {"language", "duration", "segments":[{"start","end","text"}]}
    language: "auto" / "zh" / "en" ...
    on_live: 每约 2% 进度回调一次，参数 {"pct","speed","remain","text"} 供界面实时展示。"""
    model_ref = str((asr_cfg or {}).get("model") or "qwen3-asr").strip()
    prompt_ctx = str((asr_cfg or {}).get("initial_prompt") or "").strip()
    if model_ref.lower().startswith("qwen"):
        if qwen_asr_available():
            return transcribe_qwen(wav_path, language, cancel=cancel, on_log=on_log,
                                   on_live=on_live, context=prompt_ctx)
        local_whispers = [m for m in find_local_models() if not m.lower().startswith("qwen")]
        if local_whispers:
            on_log(f"未检测到 Qwen3-ASR 环境，自动回退到本地 Whisper 模型 {local_whispers[0]} …")
            asr_cfg = dict(asr_cfg or {}, model=local_whispers[0])
            model_ref = local_whispers[0]
        else:
            return transcribe_qwen(wav_path, language, cancel=cancel, on_log=on_log,
                                   on_live=on_live, context=prompt_ctx)

    try:
        model, device = load_model(asr_cfg, on_log)
    except FileNotFoundError:
        local_whispers = [m for m in find_local_models() if not m.lower().startswith("qwen")]
        if local_whispers and local_whispers[0] != model_ref:
            on_log(f"本地未找到 {model_ref}，改用已有本地模型 {local_whispers[0]} …")
            model, device = load_model(dict(asr_cfg, model=local_whispers[0]), on_log)
        elif qwen_asr_available():
            on_log(f"本地未找到 Whisper 模型 {model_ref}，自动切换为仓库 Qwen3-ASR …")
            return transcribe_qwen(wav_path, language, cancel=cancel, on_log=on_log,
                                   on_live=on_live, context=prompt_ctx)
        else:
            raise
    kwargs = dict(
        beam_size=int(asr_cfg.get("beam_size", 5)),
        vad_filter=bool(asr_cfg.get("vad_filter", True)),
        vad_parameters={"min_silence_duration_ms": 700},
    )
    if language and language != "auto":
        kwargs["language"] = language
    prompt = (asr_cfg.get("initial_prompt") or "").strip()
    if prompt:
        kwargs["initial_prompt"] = prompt

    on_log(f"开始转写（vad={kwargs['vad_filter']}, beam={kwargs['beam_size']}, "
           f"lang={kwargs.get('language', '自动检测')}）…")
    segs_iter, info = model.transcribe(str(wav_path), **kwargs)

    segments = []
    total = info.duration or 0.0
    last_pct = -1
    t0 = time.time()
    for seg in segs_iter:
        if cancel is not None and cancel.is_set():
            raise CancelledError("已取消")
        text = seg.text.strip()
        if text:
            segments.append({"start": round(seg.start, 3), "end": round(seg.end, 3), "text": text})
        if total > 0:
            pct = int(seg.end / total * 100)
            if pct != last_pct and pct % 2 == 0:
                last_pct = pct
                elapsed = max(time.time() - t0, 1e-6)
                speed = seg.end / elapsed
                remain = (total - seg.end) / max(speed, 1e-6)
                on_log(f"转写进度 {pct}%  ({int(seg.end)}s/{int(total)}s, {speed:.1f}x 实时)")
                if on_live:
                    on_live({"pct": pct, "speed": round(speed, 1),
                             "remain": int(remain), "text": text})
    if not segments:
        raise RuntimeError("未识别到任何语音内容（音轨可能是静音或纯音乐）")
    on_log(f"转写完成：{len(segments)} 段，语言 {info.language}，"
           f"耗时 {time.time()-t0:.0f}s（音频 {total:.0f}s）")
    return {"language": info.language, "duration": info.duration, "segments": segments}
