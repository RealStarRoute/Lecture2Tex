"""语音转写结果、SRT 时间戳和响度归一。"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Sequence


NORMALIZE_TARGET_DBFS = -20.0
NORMALIZE_MAX_GAIN_DB = 12.0


def _normalize_loudness(
    audio: "Any", target_dbfs: float = NORMALIZE_TARGET_DBFS, *, speech_spans: Sequence[dict] = ()
) -> "tuple[Any, float]":
    """把音频的语音部分调到目标响度，返回 (新音频, 实际增益 dB)。

    只在 **VAD 判定为语音的区间**上估 RMS——这和 ffmpeg `loudnorm` 的门控是
    同一个思路：拿静音一起算增益会把语音段推得过大甚至削波。

    没有语音区间时用整段音频估 RMS。
    """
    import numpy as np

    audio = np.asarray(audio, dtype=np.float32)
    peak = float(np.abs(audio).max())
    if peak <= 1e-6:  # 全静音，没什么可做的
        return audio, 0.0

    reference = [audio[s["start"]:s["end"]] for s in speech_spans] or [audio]
    count = sum(part.size for part in reference)
    energy = sum(float(np.dot(part, part)) for part in reference)
    rms = float(np.sqrt(energy / max(1, count) + 1e-12))
    # ⚠️ 必须 float() 包一层：np.log10 返回的是 np.float64 **标量**，
    #    而 `float32数组 * np.float64标量` 会按 NEP 50 提升成 **float64**。
    #    那样喂给 faster-whisper 的 VAD 会直接报
    #        Unexpected input data type. Actual: (tensor(double))
    #    而且只在「增益为正、不触发防削波」时才复现，极难查。
    gain = float(10 ** ((target_dbfs - 20 * np.log10(rms + 1e-12)) / 20))

    # 上限：别把一段本来就偏小的录音硬拉到失真
    gain = min(gain, 10 ** (NORMALIZE_MAX_GAIN_DB / 20))
    # 防削波，留 1 dB 余量——这是关键，+8/+12 dB 之所以变差就是削波了
    ceiling = 10 ** (-1.0 / 20)
    if peak * gain > ceiling:
        gain = ceiling / peak

    # 出口再兜一次 dtype，别让上游任何数值类型泄漏出去
    return (audio * gain).astype(np.float32, copy=False), float(20 * np.log10(gain))


@dataclass
class Segment:
    """一段识别结果，时间是**秒**（浮点）。

    `avg_logprob` / `no_speech_prob` / `compression_ratio` 是 Whisper 自带的
    质量指标，留着方便下游排查（也是幻觉过滤的依据，见 `MIN_AVG_LOGPROB`）。
    """

    start: float
    end: float
    text: str
    avg_logprob: float = 0.0
    no_speech_prob: float = 0.0
    compression_ratio: float = 0.0

    @property
    def duration(self) -> float:
        return self.end - self.start

    def suspect_reason(self) -> str:
        """可疑判据（**只标记不删除**，与 _is_hallucination 的物理判据分开）。

        2026-10-18 实测 data/1（50 分钟课）：静音段被转成"请不吝点赞 订阅 转发"
        （large-v3 的经典训练集幻觉）、音乐段被转成"双射,双射,双射…"复读——
        它们都能通过原来的"结束时间超长"判据，直接进 notes，整篇看起来像乱码。

        这里只给出"可疑"标签，内容仍留在 asr.json（漏内容的代价远大于留幻觉，
        见 transcribe() 里的原则）；下游（⑤ 互证）按需剔除并从审计里能看见。
        """
        # ① 复读机：同一 2~4 字片段连续重复 ≥3 次（"双射,双射,双射"）
        plain = re.sub(r"[\s,，。.、;；:：!！?？·']+", "", self.text or "")
        for n in (2, 3, 4):
            for i in range(max(0, len(plain) - n * 3 + 1)):
                unit = plain[i:i + n]
                if plain[i:i + n * 3] == unit * 3:
                    return f"repeat{n}"
        # ② 静音幻觉：官方 whisper 的经典组合（两者同时成立才算）
        if self.no_speech_prob >= 0.6 and self.avg_logprob <= -1.0:
            return "silence"
        # ③ 片头静音上的短句幻觉（"感谢观看/准备/谢谢大家"）：
        #    实测 data/1 —— 幻觉段 2~5 字、avg_logprob -0.8~-1.3、
        #    **compression_ratio 只有 0.43~0.57**；真实讲课短句（"你就说"/
        #    "然后呢"）虽然 lp 也在 -0.9 附近，但 cr ≥ 0.78。所以三个条件
        #    同时成立才算，单靠长度或单靠 lp 都会误伤真实短句。
        if len(plain) <= 6 and self.avg_logprob < -0.7 and self.compression_ratio < 0.7:
            return "short_weak"
        return ""


@dataclass
class Transcript:
    """一次识别的完整结果。"""

    text: str
    segments: list[Segment] = field(default_factory=list)
    language: str = ""
    language_probability: float = 0.0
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
                    # 质量指标 + 可疑标记：下游据此剔除幻觉，asr.json 本身不丢内容
                    "avg_logprob": round(s.avg_logprob, 3),
                    "no_speech_prob": round(s.no_speech_prob, 3),
                    "compression_ratio": round(s.compression_ratio, 3),
                    **({"suspect": s.suspect_reason()} if s.suspect_reason() else {}),
                }
                for s in self.segments
            ],
        }

    def to_srt(self) -> str:
        """转成 SRT 字幕。

        复盘和人工校对时很好用——播放器里直接能看到每句话对应哪一秒。
        """
        blocks = []
        for i, seg in enumerate(self.segments, 1):
            blocks.append(
                f"{i}\n{_fmt_timestamp(seg.start)} --> {_fmt_timestamp(seg.end)}\n"
                f"{seg.text.strip()}\n"
            )
        return "\n".join(blocks)


def _fmt_timestamp(seconds: float) -> str:
    """秒 → SRT 的 `HH:MM:SS,mmm`。"""
    if seconds < 0:
        seconds = 0.0
    total_ms = int(round(seconds * 1000))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{ms:03d}"


