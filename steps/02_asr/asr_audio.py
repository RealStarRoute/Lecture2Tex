"""Qwen3-ASR 专用音频解码、Silero VAD 语音切段、响度归一化与转写数据结构。

从原 faster-whisper / asr_whisper 中抽离出的最小无 Whisper 依赖层：
- `decode_audio`: 基于 PyAV（自带 ffmpeg 库）解码任意音视频为 16 kHz float32 单声道；
- `VadOptions` / `get_speech_timestamps`: 基于本地 `assets/silero_vad_v6.onnx` + `onnxruntime`；
- `_normalize_loudness`: VAD 门控响度归一（目标 -20 dBFS，防削波）；
- `Segment` / `Transcript`: 统一转写输出结构（支持 JSON / SRT / 纯文本导出）。
"""

from __future__ import annotations

import functools
import gc
import io
import itertools
import os
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, BinaryIO, Optional, Union

import numpy as np

ASSETS_DIR = Path(__file__).resolve().parent / "assets"
SILERO_VAD_PATH = ASSETS_DIR / "silero_vad_v6.onnx"

NORMALIZE_TARGET_DBFS = -20.0
NORMALIZE_MAX_GAIN_DB = 12.0


def sanitize_no_proxy() -> None:
    """清理 no_proxy 中带方括号的 IPv6（如 `[::1]`），避免 httpx 报 InvalidURL。"""
    for name in ("no_proxy", "NO_PROXY"):
        raw = os.environ.get(name)
        if not raw:
            continue
        fixed: list[str] = []
        for entry in (item.strip() for item in raw.split(",")):
            if not entry:
                continue
            if entry.startswith("[") and entry.endswith("]"):
                entry = entry[1:-1]
            if entry not in fixed:
                fixed.append(entry)
        cleaned = ",".join(fixed)
        if cleaned != raw:
            os.environ[name] = cleaned


# ------------------------------------------------------------------ PyAV 解码
def _open_av(input_file: Union[str, BinaryIO]):
    import av

    try:
        return av.open(input_file, mode="r", metadata_errors="ignore")
    except TypeError as exc:
        if "metadata_errors" not in str(exc):
            raise
        return av.open(input_file, mode="r")


def _ignore_invalid_frames(frames):
    import av

    iterator = iter(frames)
    while True:
        try:
            yield next(iterator)
        except StopIteration:
            break
        except av.error.InvalidDataError:
            continue


def _group_frames(frames, num_samples: Optional[int] = None):
    import av

    fifo = av.audio.fifo.AudioFifo()
    for frame in frames:
        frame.pts = None
        fifo.write(frame)
        if num_samples is not None and fifo.samples >= num_samples:
            yield fifo.read()
    if fifo.samples > 0:
        yield fifo.read()


def _resample_frames(frames, resampler):
    for frame in itertools.chain(frames, [None]):
        yield from resampler.resample(frame)


def decode_audio(
    input_file: Union[str, BinaryIO],
    sampling_rate: int = 16000,
    split_stereo: bool = False,
):
    """解码音视频文件为 float32 单声道 Numpy 数组（默认 16 kHz）。"""
    import av

    resampler = av.audio.resampler.AudioResampler(
        format="s16",
        layout="mono" if not split_stereo else "stereo",
        rate=sampling_rate,
    )
    raw_buffer = io.BytesIO()
    dtype = np.int16

    with _open_av(input_file) as container:
        frames = container.decode(audio=0)
        frames = _ignore_invalid_frames(frames)
        frames = _group_frames(frames, 500000)
        frames = _resample_frames(frames, resampler)
        for frame in frames:
            array = frame.to_ndarray()
            dtype = array.dtype
            raw_buffer.write(array)

    del resampler
    gc.collect()

    audio = np.frombuffer(raw_buffer.getbuffer(), dtype=dtype)
    audio = audio.astype(np.float32)
    audio /= 32768.0
    if split_stereo:
        return audio[0::2], audio[1::2]
    return audio


# --------------------------------------------------------------- Silero VAD
@dataclass
class VadOptions:
    """Silero VAD 参数（与原 faster-whisper VadOptions 兼容）。"""

    threshold: float = 0.5
    neg_threshold: Optional[float] = None
    min_speech_duration_ms: int = 0
    max_speech_duration_s: float = float("inf")
    min_silence_duration_ms: int = 2000
    speech_pad_ms: int = 400


class SileroVADModel:
    """基于 onnxruntime 的离线 Silero VAD v6 推理封装。"""

    def __init__(self, path: Union[str, Path]):
        try:
            import onnxruntime
        except ImportError as exc:
            raise RuntimeError("Silero VAD 需要 onnxruntime 依赖") from exc

        opts = onnxruntime.SessionOptions()
        opts.inter_op_num_threads = 1
        opts.intra_op_num_threads = 1
        opts.enable_cpu_mem_arena = False
        opts.log_severity_level = 4

        self.session = onnxruntime.InferenceSession(
            str(path),
            providers=["CPUExecutionProvider"],
            sess_options=opts,
        )

    def __call__(
        self,
        audio: np.ndarray,
        num_samples: int = 512,
        context_size_samples: int = 64,
    ) -> np.ndarray:
        assert audio.ndim == 1, "Input should be a 1D array"
        assert audio.shape[0] % num_samples == 0, "Input size should be a multiple of num_samples"

        h = np.zeros((1, 1, 128), dtype="float32")
        c = np.zeros((1, 1, 128), dtype="float32")

        batched_audio = audio.reshape(-1, num_samples)
        # Materialize only one encoder batch. Carry both the signal prefix
        # and recurrent state across boundaries exactly as in full-file VAD.
        encoder_batch_size = 10000
        outputs = []
        for i in range(0, len(batched_audio), encoder_batch_size):
            chunk = batched_audio[i:i + encoder_batch_size]
            inputs = np.empty((len(chunk), context_size_samples + num_samples), dtype=audio.dtype)
            inputs[:, context_size_samples:] = chunk
            if context_size_samples:
                inputs[0, :context_size_samples] = (
                    batched_audio[i-1, -context_size_samples:] if i else 0)
                inputs[1:, :context_size_samples] = chunk[:-1, -context_size_samples:]
            output, h, c = self.session.run(
                None,
                {"input": inputs, "h": h, "c": c},
            )
            outputs.append(output)
        return np.concatenate(outputs, axis=0)


@functools.lru_cache
def get_vad_model() -> SileroVADModel:
    if not SILERO_VAD_PATH.is_file():
        raise FileNotFoundError(f"缺少 Silero VAD 模型文件：{SILERO_VAD_PATH}")
    return SileroVADModel(SILERO_VAD_PATH)


def get_speech_timestamps(
    audio: np.ndarray,
    vad_options: Optional[VadOptions] = None,
    sampling_rate: int = 16000,
    **kwargs: Any,
) -> list[dict[str, int]]:
    """使用 Silero VAD 检测语音区间，返回 [{'start': sample_idx, 'end': sample_idx}]。"""
    if vad_options is None:
        vad_options = VadOptions(**kwargs)

    audio = np.asarray(audio, dtype=np.float32)
    threshold = vad_options.threshold
    neg_threshold = vad_options.neg_threshold
    if neg_threshold is None:
        neg_threshold = max(threshold - 0.15, 0.01)

    window_size_samples = 512
    min_speech_samples = sampling_rate * vad_options.min_speech_duration_ms / 1000
    speech_pad_samples = sampling_rate * vad_options.speech_pad_ms / 1000
    max_speech_samples = (
        sampling_rate * vad_options.max_speech_duration_s
        - window_size_samples
        - 2 * speech_pad_samples
    )
    min_silence_samples = sampling_rate * vad_options.min_silence_duration_ms / 1000
    min_silence_samples_at_max_speech = sampling_rate * 98 / 1000

    audio_length_samples = len(audio)
    if audio_length_samples == 0:
        return []

    model = get_vad_model()
    rem = audio.shape[0] % window_size_samples
    pad = window_size_samples - rem if rem else window_size_samples
    padded_audio = np.pad(audio, (0, pad))
    speech_probs = model(padded_audio)

    triggered = False
    speeches: list[dict[str, int]] = []
    current_speech: dict[str, int] = {}
    temp_end = 0
    prev_end = next_start = 0

    for i, speech_prob in enumerate(speech_probs):
        if (speech_prob >= threshold) and temp_end:
            temp_end = 0
            if next_start < prev_end:
                next_start = window_size_samples * i

        if (speech_prob >= threshold) and not triggered:
            triggered = True
            current_speech["start"] = window_size_samples * i
            continue

        if triggered and (window_size_samples * i) - current_speech["start"] > max_speech_samples:
            if prev_end:
                current_speech["end"] = prev_end
                speeches.append(current_speech)
                current_speech = {}
                if next_start < prev_end:
                    triggered = False
                else:
                    current_speech["start"] = next_start
                prev_end = next_start = temp_end = 0
            else:
                current_speech["end"] = window_size_samples * i
                speeches.append(current_speech)
                current_speech = {}
                prev_end = next_start = temp_end = 0
                triggered = False
                continue

        if (speech_prob < neg_threshold) and triggered:
            if not temp_end:
                temp_end = window_size_samples * i
            if (window_size_samples * i) - temp_end > min_silence_samples_at_max_speech:
                prev_end = temp_end
            if (window_size_samples * i) - temp_end < min_silence_samples:
                continue
            current_speech["end"] = temp_end
            if (current_speech["end"] - current_speech["start"]) > min_speech_samples:
                speeches.append(current_speech)
            current_speech = {}
            prev_end = next_start = temp_end = 0
            triggered = False

    if current_speech and (audio_length_samples - current_speech["start"]) > min_speech_samples:
        current_speech["end"] = audio_length_samples
        speeches.append(current_speech)

    for i, speech in enumerate(speeches):
        if i == 0:
            speech["start"] = int(max(0, speech["start"] - speech_pad_samples))
        if i != len(speeches) - 1:
            silence_duration = speeches[i + 1]["start"] - speech["end"]
            if silence_duration < 2 * speech_pad_samples:
                speech["end"] += int(silence_duration // 2)
                speeches[i + 1]["start"] = int(max(0, speeches[i + 1]["start"] - silence_duration // 2))
            else:
                speech["end"] = int(min(audio_length_samples, speech["end"] + speech_pad_samples))
                speeches[i + 1]["start"] = int(max(0, speeches[i + 1]["start"] - speech_pad_samples))
        else:
            speech["end"] = int(min(audio_length_samples, speech["end"] + speech_pad_samples))

    return speeches


# ------------------------------------------------------------------ 响度归一化
def _normalize_loudness(
    audio: Any, target_dbfs: float = NORMALIZE_TARGET_DBFS
) -> tuple[np.ndarray, float]:
    """按 VAD 语音段估 RMS 并调整到目标响度（-20 dBFS），严格防削波。"""
    audio = np.asarray(audio, dtype=np.float32)
    peak = float(np.abs(audio).max()) if audio.size else 0.0
    if peak <= 1e-6:
        return audio, 0.0

    try:
        spans = get_speech_timestamps(audio, VadOptions())
        if spans:
            idx = np.concatenate([np.arange(s["start"], s["end"], dtype=np.int64) for s in spans])
            reference = audio[idx]
        else:
            reference = audio
    except Exception:
        reference = audio

    rms = float(np.sqrt((reference.astype(np.float64) ** 2).mean() + 1e-12))
    gain = float(10 ** ((target_dbfs - 20 * np.log10(rms + 1e-12)) / 20))
    gain = min(gain, 10 ** (NORMALIZE_MAX_GAIN_DB / 20))
    ceiling = 10 ** (-1.0 / 20)
    if peak * gain > ceiling:
        gain = ceiling / peak
    return (audio * gain).astype(np.float32, copy=False), float(20 * np.log10(gain))


# ------------------------------------------------------------------ 数据结构
@dataclass
class Segment:
    """一段识别结果，起止时间为秒。"""

    start: float
    end: float
    text: str

    @property
    def duration(self) -> float:
        return self.end - self.start

    def suspect_reason(self) -> str:
        """检测明显复读机片段（同一 2~4 字单元连续重复 ≥3 次）。"""
        plain = re.sub(r"[\s,，。.、;；:：!！?？·']+", "", self.text or "")
        for n in (2, 3, 4):
            for i in range(max(0, len(plain) - n * 3 + 1)):
                unit = plain[i:i + n]
                if plain[i:i + n * 3] == unit * 3:
                    return f"repeat{n}"
        return ""


@dataclass
class Transcript:
    """一次语音识别的完整结果。"""

    text: str
    segments: list[Segment] = field(default_factory=list)
    language: str = ""
    language_probability: float = 1.0
    duration: float = 0.0

    def to_plain_text(self, sep: str = "\n") -> str:
        return sep.join(s.text.strip() for s in self.segments if s.text.strip())

    def to_dict(self) -> dict[str, Any]:
        return {
            "text": self.text,
            "language": self.language,
            "language_probability": round(self.language_probability, 4),
            "duration": round(self.duration, 3),
            "segments": [
                {
                    "start": round(s.start, 3),
                    "end": round(s.end, 3),
                    "text": s.text.strip(),
                    **({"suspect": s.suspect_reason()} if s.suspect_reason() else {}),
                }
                for s in self.segments
            ],
        }

    def to_srt(self) -> str:
        blocks = []
        for i, seg in enumerate(self.segments, 1):
            blocks.append(
                f"{i}\n{_fmt_timestamp(seg.start)} --> {_fmt_timestamp(seg.end)}\n"
                f"{seg.text.strip()}\n"
            )
        return "\n".join(blocks)


def _fmt_timestamp(seconds: float) -> str:
    if seconds < 0:
        seconds = 0.0
    total_ms = int(round(seconds * 1000))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"
