"""Whisper 语音识别模块（faster-whisper）。

设计说明
--------
**用 faster-whisper，不用 openai-whisper。** 底层是 CTranslate2，同一份权重
推理快约 4 倍、显存也更省；而且它自带 VAD（`silero_vad_v6.onnx` 随包附带），
离线可用，不用另外下模型。

**不需要装 ffmpeg。** 解码走 PyAV，PyAV 自带 ffmpeg 库。
（但注意 av 的版本，见下面「兼容性」。）

**输出必须带时间戳。** 这不是可选项——项目要把语音文本和幻灯片/板书帧对齐，
没有时间戳就做不了对齐。所以这里返回的是 `Transcript`（含 `Segment` 列表），
而不是一个字符串。

兼容性
------
`faster-whisper 1.2.1` 调用 `av.open(..., metadata_errors="ignore")`，
但 **`av>=19` 删掉了这个参数**，会报
`TypeError: open() got an unexpected keyword argument 'metadata_errors'`。

本机已把 av 固定到 **16.1.0**（见 `experience.md` §7.1）；模块里另有
`_patch_av_open()` 兜底，万一装了新版 av 也不会崩。

用法
----
    from asr_whisper import WhisperASR

    asr = WhisperASR(model_size="large-v3-turbo")
    t = asr.transcribe("lecture.mp4", language="zh")
    print(t.text)                      # 全文
    for s in t.segments:               # 分段带时间
        print(f"[{s.start:7.2f} → {s.end:7.2f}] {s.text}")
    asr.unload()                       # 8GB 显存要串行

命令行：

    python steps/02_asr/asr_whisper.py 讲座.mp4 --language zh --srt out.srt
"""

from __future__ import annotations

import argparse
import re
import gc
import os
import subprocess
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any, Iterable, Sequence

# 与 ocr_paddle 保持一致：镜像 + 禁用 Xet（国内镜像下 Xet 会 401）。
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

def _sanitize_no_proxy() -> None:
    """修掉 no_proxy 里会让 httpx 崩掉的条目（与 ocr_paddle 同一份实现）。

    Windows 侧代理软件导出的 bypass 列表里常有 `[::1]` 这种**已经带方括号**的
    IPv6；httpx 的 `_utils.get_environment_proxies` 对 `[::1]` 会拼出
    `all://*[::1]`，再当 host:port 解析 → `InvalidURL: Invalid port: ':1]'`。

    恶心之处：**只有真的发 HTTP 请求时才炸**（httpx 的 client 是懒创建的）。
    模型已缓存时一切正常，等哪天缓存失效去访问 Hub，才突然报一个看起来和
    语音识别毫无关系的 URL 解析错误。详见 experience.md §6.3。

    修法：把 `[xxx]` 拆成裸写 `xxx` 再去重；只动 no_proxy，不改代理本身。
    """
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


_sanitize_no_proxy()


# 默认模型。**2026-10-10 起换成 turbo**：实测快 2.7–3.5×、显存省 2.3×
# （5236 → 2260 MiB），而真值召回持平甚至更好（见本目录 README）。
# 注意 turbo **没有 Systran 官方版**，短名走下面的 _HF_REPO_ALIASES。
DEFAULT_MODEL = "large-v3-turbo"

# CTranslate2 的量化方式。CUDA 上用 float16；CPU 只能 int8。
_COMPUTE_TYPE_CUDA = "float16"
_COMPUTE_TYPE_CPU = "int8"

# 幻觉过滤阈值。
#
# `HALLUCINATION_END_MARGIN`：段的结束时间比音频总长还晚超过这么多秒，
# 就物理上不可能，判为幻觉。**这是唯一在用的判据**（理由见 transcribe() 里
# 那段长注释——用 no_speech_prob 会把真实讲课内容成片删掉）。
HALLUCINATION_END_MARGIN = 1.0

# ⚠️ 保留但**故意不再用于过滤**。
# 0.6 是 OpenAI 官方 whisper 的 no_speech_threshold 默认值，但
# no_speech_prob 是「每 30 秒窗口」一个值而非每段一个，拿它做段级过滤
# 会误删整个窗口的真实内容。留在这里只作参考。
NO_SPEECH_THRESHOLD = 0.6

# Whisper 的特征提取器固定要 16 kHz。自己解码做响度归一时必须对上。
_SAMPLE_RATE = 16000

# VAD 参数**故意留空**，用 faster-whisper 自己的默认值
# （min_silence_duration_ms=2000, speech_pad_ms=400）。
#
# 曾经在这里手调成更激进的 500ms/200ms，但在「讲座式」音频（说话 + 60 秒静音
# + 说话）上实测，库默认值表现完全正确，激进参数没有任何证据支撑，所以不要了。
# 要调就从 transcribe(vad_parameters=...) 传。


# --------------------------------------------------------------------- CUDA 库
def _preload_cuda12_libs() -> list[str]:
    """预加载 CUDA 12 版的 cuBLAS / cuDNN。

    **为什么必须做这一步**

    CTranslate2 4.8.2（当前最新）是**按 CUDA 12 编译**的，运行时 `dlopen`
    找 `libcublas.so.12`。而本机 torch 装的是 **cu130**，只提供
    `libcublas.so.13`——于是报：

        RuntimeError: Library libcublas.so.12 is not found or cannot be loaded

    驱动 592.25 向下兼容 CUDA 12，所以缺的只是那几个 `.so.12` 文件，
    补装 `nvidia-cublas-cu12` + `nvidia-cudnn-cu12` 即可（见 §7.1 坑 3）。

    **但 CT2 不会自动去 pip 的 `nvidia/*/lib` 目录找**，所以还得让它们
    能被找到。这里用 `ctypes.CDLL(..., RTLD_GLOBAL)` 按依赖顺序预加载，
    之后 CT2 内部按 soname `dlopen("libcublas.so.12")` 就能命中已加载的库。

    ⚠️ 注意：**从 Python 里改 `os.environ["LD_LIBRARY_PATH"]` 是无效的**，
    动态链接器在进程启动时就把搜索路径定死了。必须用预加载。
    """
    import ctypes
    import sysconfig
    from pathlib import Path

    sites = [Path(sysconfig.get_paths()["purelib"])]
    try:
        import site as _site
        sites.append(Path(_site.getusersitepackages()))
    except Exception:
        pass
    # 顺序有讲究：cublasLt 先于 cublas；cuDNN 的子库先于 libcudnn 本体
    plan = [
        ("cublas", ["libcublasLt.so.12", "libcublas.so.12"]),
        (
            "cudnn",
            [
                "libcudnn_graph.so.9",
                "libcudnn_ops.so.9",
                "libcudnn_heuristic.so.9",
                "libcudnn_engines_precompiled.so.9",
                "libcudnn_engines_runtime_compiled.so.9",
                "libcudnn_engines_tensor_ir.so.9",
                "libcudnn_cnn.so.9",
                "libcudnn_adv.so.9",
                "libcudnn_ext.so.9",
                "libcudnn.so.9",
            ],
        ),
    ]

    loaded: list[str] = []
    for sub, names in plan:
        for name in names:
            paths = [base / "nvidia" / sub / "lib" / name for base in sites]
            path = next((candidate for candidate in paths if candidate.exists()), None)
            if path is None:
                continue
            try:
                ctypes.CDLL(str(path), mode=ctypes.RTLD_GLOBAL)
                loaded.append(name)
            except OSError:
                # 装不上不至于致命：如果本来就不需要（例如纯 CPU），忽略即可
                pass
    return loaded


# --------------------------------------------------------------------- 本地缓存
def _local_snapshot(model_id: str, required: str,
                    extra_roots: list[str] | None = None) -> str | None:
    """找本地 HuggingFace 缓存里的模型快照目录，有就返回路径，否则 None。

    **为什么非要自己算出这个路径**

    传**仓库名**（如 "large-v3-turbo"）时，faster-whisper 会走
    `huggingface_hub.snapshot_download`，即使模型早就在本地，它也要联网查一次
    最新版本号。传**本地目录**则完全不碰网络。

    对 `ocr_paddle.py` 那条路更要命：transformers 5.5.0 的 tokenizer 初始化里
    （`tokenization_utils_tokenizers._patch_mistral_regex` → `is_base_mistral`）
    会**无视 `local_files_only=True`** 去调 `huggingface_hub.model_info()`，
    只有当它判定"这是个本地目录"（`is_local=True`）时才会短路跳过。
    实测把 `all_proxy` 配成 `socks5://` 时，httpx 在创建 client 阶段就
    `ImportError`，模型明明躺在本地却加载不了。

    required : 用哪个文件判断这个快照是完整的（whisper 用 model.bin，
               transformers 用 config.json）。多个快照时取最新的那个。
    """
    # ⚠️ 缓存根目录要**多找几个地方**，否则模型明明在本地却找不到，
    #    于是退回仓库名 -> 发起网络请求 -> 断网机器上卡到超时。
    #    搜的顺序：显式 download_root > HF_HUB_CACHE > HF_HOME/hub > 默认。
    cands: list[Path] = [Path(x) for x in (extra_roots or [])]
    try:
        from huggingface_hub import constants

        cands.append(Path(constants.HF_HUB_CACHE))
    except Exception:  # pragma: no cover - 退回到默认位置
        pass
    if os.environ.get("HF_HUB_CACHE"):
        cands.append(Path(os.environ["HF_HUB_CACHE"]))
    if os.environ.get("HF_HOME"):
        cands.append(Path(os.environ["HF_HOME"]) / "hub")
    cands.append(Path.home() / ".cache" / "huggingface" / "hub")

    sub = "models--" + model_id.replace("/", "--")
    snapshots = None
    for hub in cands:
        d = hub / sub / "snapshots"
        if d.is_dir():
            snapshots = d
            break
    if snapshots is None:
        return None

    complete = [
        p
        for p in snapshots.iterdir()
        if p.is_dir() and (p / required).exists()
    ]
    if not complete:
        return None
    # 取最近修改的：多快照并存时它最可能是可用的那个
    return str(max(complete, key=lambda p: p.stat().st_mtime))


# 短名 → HF 仓库的**例外表**。
#
# ⚠️ turbo 只有**第三方 CT2 转换版**：Systran 并不发布 turbo，
# 按默认规则拼出来的 `Systran/faster-whisper-large-v3-turbo` 是 404
# （2026-10-10 实测：本地只有 deepdml 那份，拼错名会直接联网失败）。
_HF_REPO_ALIASES = {
    "large-v3-turbo": "deepdml/faster-whisper-large-v3-turbo-ct2",
    "turbo": "deepdml/faster-whisper-large-v3-turbo-ct2",
}


def _hf_repo_id(model_size: str) -> str:
    """把 "large-v3-turbo" 这类短名换成完整仓库名；已经是仓库名/路径的原样返回。"""
    if "/" in model_size:
        return model_size
    if model_size in _HF_REPO_ALIASES:
        return _HF_REPO_ALIASES[model_size]
    return f"Systran/faster-whisper-{model_size}"


# ------------------------------------------------------------------ 响度归一化
#
# 为什么必须有这一步（实测，详见 experience.md §7.5）：
#
# 录屏来的音频音量往往偏低。同一门课的两段录音：mean 音量 −20.6 dB 的那段
# 识别全对；−24.5 dB 的那段把「集合」「无理数」「无理数集」分别识别成
# 「气壳」「五里数」「五里数级」——**只差 4 dB，术语全错**。
#
# 对照实验（命令完全相同，只换音频预处理）：
#     原始             → 气壳 / 五里数 / 五里数级   ❌
#     固定增益  +4 dB  → 集合 / 无理数 / 无理数集   ✅
#     固定增益  +8 dB  → 记忆核档                    ❌（削波）
#     固定增益 +12 dB  → 有几何当叫                  ❌（削波）
#     RMS 归一         → 机盒 / 无理数               ⚠️
#     降噪+归一        → 机盒 / 无理数级 + 重复段    ❌
#
# 结论：小幅提增益收益极大，但**增益过大削波后反而更差**。所以要「按实际
# 响度自适应 + 严格防削波」，而不是无脑放大。降噪（ffmpeg afftdn）实测有害，
# 不要加。
NORMALIZE_TARGET_DBFS = -20.0
NORMALIZE_MAX_GAIN_DB = 12.0


def _normalize_loudness(
    audio: "Any", target_dbfs: float = NORMALIZE_TARGET_DBFS
) -> "tuple[Any, float]":
    """把音频的语音部分调到目标响度，返回 (新音频, 实际增益 dB)。

    只在 **VAD 判定为语音的区间**上估 RMS——这和 ffmpeg `loudnorm` 的门控是
    同一个思路：拿静音一起算增益会把语音段推得过大甚至削波。

    VAD 不可用时退回整段估 RMS，不影响主流程。
    """
    import numpy as np

    audio = np.asarray(audio, dtype=np.float32)
    peak = float(np.abs(audio).max())
    if peak <= 1e-6:  # 全静音，没什么可做的
        return audio, 0.0

    try:
        from faster_whisper.vad import VadOptions, get_speech_timestamps

        spans = get_speech_timestamps(audio, VadOptions())
        if spans:
            idx = np.concatenate(
                [np.arange(s["start"], s["end"], dtype=np.int64) for s in spans]
            )
            reference = audio[idx]
        else:
            reference = audio
    except Exception:  # pragma: no cover - VAD 出问题不该拖垮转写
        reference = audio

    rms = float(np.sqrt((reference.astype(np.float64) ** 2).mean() + 1e-12))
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


# --------------------------------------------------------------------- 兼容补丁
def _av_supports_metadata_errors() -> bool:
    """探测当前 av 的 `open()` 是否还认 metadata_errors 参数。"""
    import io

    import av

    try:
        av.open(io.BytesIO(b""), metadata_errors="ignore")
    except TypeError as exc:
        # 只有当 TypeError 明确指向这个参数时，才是「不支持」
        return "metadata_errors" not in str(exc)
    except Exception:
        # 别的异常说明参数已经通过了校验（只是数据不合法）
        return True
    return True


def _patch_av_open() -> None:
    """给 `av.open` 套一层，丢掉它不认识的 `metadata_errors`。

    只在 av 真的不支持时才打补丁——因为这个参数本身有用（有些文件的
    元数据是坏的，需要 ignore），能保留就保留。
    """
    import av

    if getattr(av.open, "_dsh_patched", False):
        return
    if _av_supports_metadata_errors():
        return

    _original_open = av.open

    def _open(*args: Any, **kwargs: Any):  # noqa: ANN401
        kwargs.pop("metadata_errors", None)
        return _original_open(*args, **kwargs)

    _open._dsh_patched = True  # type: ignore[attr-defined]
    av.open = _open  # type: ignore[assignment]


# --------------------------------------------------------------------- 数据结构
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


# --------------------------------------------------------------------- 主类
class WhisperASR:
    """faster-whisper 的轻量封装。

    参数
    ----
    model_size : "large-v3"（默认，最准）| "large-v3-turbo"
                 （**实测快 3.5×、显存省 2.3×，召回持平**——见本目录 README）
                 | "medium" | "small" ...
                 短名走 `_HF_REPO_ALIASES`；turbo 实际落在
                 `deepdml/faster-whisper-large-v3-turbo-ct2`（Systran 不发布 turbo）。
    device     : "cuda" / "cpu"，默认自动
    compute_type : 默认 CUDA 用 float16、CPU 用 int8
    beam_size  : 默认 5。调到 1 更快但更差。
    """

    def __init__(
        self,
        model_size: str = DEFAULT_MODEL,
        device: str | None = None,
        compute_type: str | None = None,
        beam_size: int = 5,
        download_root: str | None = None,
    ) -> None:
        self.model_size = model_size
        self.beam_size = beam_size
        self.download_root = download_root
        self._model = None

        if device is None:
            # Allow production runners to select CUDA without importing the
            # optional torch package just for device detection.
            forced_device = os.environ.get("ASR_DEVICE")
            if forced_device in {"cuda", "cpu"}:
                device = forced_device
        if device is None:
            try:
                import torch

                device = "cuda" if torch.cuda.is_available() else "cpu"
            except ImportError:  # pragma: no cover - 没装 torch 时退化到 CPU
                device = "cpu"
        self.device = device

        if compute_type is None:
            compute_type = (
                _COMPUTE_TYPE_CUDA if device == "cuda" else _COMPUTE_TYPE_CPU
            )
        self.compute_type = compute_type

        print(
            f"[Whisper] 设备={self.device} compute_type={compute_type} "
            f"模型={model_size}"
        )

    # ---------------------------------------------------------------- 加载
    def load(self) -> "WhisperASR":
        """加载模型（幂等）。"""
        if self._model is not None:
            return self

        _patch_av_open()
        if self.device == "cuda":
            _preload_cuda12_libs()

        from faster_whisper import WhisperModel

        kwargs: dict[str, Any] = {
            "device": self.device,
            "compute_type": self.compute_type,
        }
        if self.download_root:
            kwargs["download_root"] = self.download_root

        # 本地有缓存就直接把【目录路径】喂进去，完全不联网。
        # 只有本地没有（第一次用）才退回仓库名，让它去下载。
        local = _local_snapshot(
            _hf_repo_id(self.model_size), "model.bin",
            [self.download_root] if self.download_root else None)
        if local:
            source = local
        else:
            source = self.model_size
            # 断网机器上这里会先发起网络请求再超时报错，很迷惑。
            # 明确告诉用户：本地没有，接下来要联网。
            print(f"[Whisper] ⚠️ 本地缓存里没找到 {self.model_size} 的完整快照，"
                  f"接下来会尝试联网下载；如果这台机器断网，请先把模型放到 "
                  f"$HF_HUB_CACHE 下（见experience.md §16）。")

        self._model = WhisperModel(source, **kwargs)

        n_param = sum(
            p.numel() for p in getattr(self._model.model, "parameters", lambda: [])()
        )
        print(
            f"[Whisper] 加载完成{f'，参数量 {n_param / 1e6:.0f} M' if n_param else ''}"
        )
        return self

    def unload(self) -> None:
        """释放模型与显存。8GB 显存要串行跑多个模型，这一步必须做。"""
        self._model = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:  # pragma: no cover
            pass
        print("[Whisper] 已卸载")

    def __enter__(self) -> "WhisperASR":
        return self.load()

    def __exit__(self, *exc: object) -> None:
        self.unload()

    # ---------------------------------------------------------------- 推理
    #: faster-whisper 静默截断热词的 token 上限（`max_length // 2`，max_length=448）。
    #: 见 `faster_whisper/transcribe.py` 的 `_get_prompt`：
    #:     if len(hotwords_tokens) >= self.max_length // 2:
    #:         hotwords_tokens = hotwords_tokens[: self.max_length // 2 - 1]
    #: **超出部分直接丢掉，不给任何警告。**
    HOTWORDS_TOKEN_LIMIT = 223

    def _check_hotwords_budget(self, hotwords: str | None) -> str | None:
        """热词超长时**大声报警**，而不是让 faster-whisper 静默截断。

        为什么必须有这个检查（2026-10-10 实测踩到）
        -------------------------------------------
        `steps/02_asr/hotwords-default.txt` 有 **636 行**，拼成热词串是
        **3507 个 token**，而上限是 **223** —— **只有前 52 行（6.9%）生效，
        其余 93.6% 全被丢掉**。

        这个坑极难自己发现，因为**表现完全是"热词没用"而不是报错**：
        - 表里第 57–60 行的「原像」重复了 4 次，两个模型仍然 0%；
        - 往表尾追加 5 个词，输出**逐字节相同**（md5 一致）；
        - 而第 30–41 行的「映射/定义域/值域」是生效的——
          所以 `experience.md` 里"热词 25% → 91%"的结论**也是真的**，
          两件事同时成立，正是这一点让人查不出原因。

        反过来，用**短表**（只放 6 个失败词、重复 3 次，共 18 项）实测：
        方阵 8→11、转置 0→8、点积 0→1、共轭 0→2、行向量 0→2，
        召回率四组全部上升。**热词有效，前提是它真的被喂进去了。**

        所以：超限就打印实际 token 数 + 生效边界，让人当场知道要砍表。
        """
        if not hotwords:
            return hotwords
        tok = getattr(self._model, "hf_tokenizer", None)
        if tok is None:
            return hotwords
        try:
            ids = tok.encode(" " + hotwords.strip(), add_special_tokens=False).ids
        except Exception:
            return hotwords

        n = len(ids)
        if n <= self.HOTWORDS_TOKEN_LIMIT:
            return hotwords

        # 算出截断点落在第几个词上，好告诉人要砍到哪里
        cut = 0
        cum = 0
        for w in hotwords.split(","):
            cum += len(tok.encode("," + w.strip(), add_special_tokens=False).ids)
            if cum > self.HOTWORDS_TOKEN_LIMIT:
                break
            cut += 1
        total = len([w for w in hotwords.split(",") if w.strip()])
        pct = 100.0 * cut / total if total else 0.0

        print(
            f"🔴 热词超限：{n} token > 上限 {self.HOTWORDS_TOKEN_LIMIT}。\n"
            f"   faster-whisper 会**静默丢弃**超出部分——"
            f"实际只有前 {cut}/{total} 项（{pct:.1f}%）生效，"
            f"第 {cut + 1} 项之后全是白写的。\n"
            f"   👉 按重要性**从前往后排**，或按课程拆成多份小热词表"
            f"（每份 ≤ {self.HOTWORDS_TOKEN_LIMIT} token ≈ 中文 50 项）。"
        )
        return hotwords

    def transcribe(
        self,
        audio: str | Path,
        language: str | None = "zh",
        task: str = "transcribe",
        vad_filter: bool = False,
        vad_parameters: dict[str, Any] | None = None,
        filter_hallucinations: bool = True,
        condition_on_previous_text: bool = False,
        initial_prompt: str | None = None,
        hotwords: str | None = None,
        word_timestamps: bool = False,
        normalize: bool = True,
    ) -> Transcript:
        """识别一个音频/视频文件。

        audio : 路径即可。**视频文件也能直接传**（PyAV 会取出音轨），
                所以不用先抽音频。
        language : "zh" / "en" / None（自动检测）。**讲座建议明确指定**，
                   自动检测在长音频上偶尔会飘。
        vad_filter : 默认 **False**（⚠️ 曾一度设为 True，实测后改回来了，见
                   `experience.md` §7.6）。开着 VAD 会在**长音频上丢真实内容**：
                   faster-whisper 把 VAD 圈出的语音块用 `collect_chunks()`
                   **首尾相接地拼接**再解码，块一多就会崩。实测 data/2.mp4
                   （5 个语音块、其中 0–8 秒是你确认过的真实讲课内容）：
                       前 4 块（12.9s）→ 内容完整 ✅
                       前 5 块（21.2s）→ **整段塌掉，只剩最后一块** ❌
                   45 分钟的讲座会有几百个语音块，风险只会更大。
                   静音幻觉交给 faster-whisper 自己的 no_speech_threshold 处理
                   （它本来就是标准 Whisper 的行为），不需要 VAD 插手。
        vad_parameters : VAD 细调参数，默认 None（用 faster-whisper 的默认
                   `min_silence_duration_ms=2000, speech_pad_ms=400`）。
                   需要切得更碎（例如为了和幻灯片对齐）可以调小前者。
        condition_on_previous_text : 默认 **False**。设 True 上下文更连贯，
                   但长音频上更容易陷入重复循环——这是 Whisper 的已知毛病。
                   追求连贯可以打开，但要盯着输出看有没有复读。
        initial_prompt : 喂给模型的提示，可用来固定专业术语的写法
                   （例如"本次讲座涉及：雅可比矩阵、特征值分解…"）。
        hotwords : 专业术语热词，逗号分隔。**中文讲座术语纠错最有效的手段。**
                   实测（data/4/4.mp4，8 分钟高等数学，有人工校对文本）：
                   术语召回 **25% → 98%**，逐词数据见 `experience.md` §7.8。

                   ⚠️ **关键技巧：最要紧的词重复写三遍，一次不够。**
                   Whisper 对 hotwords 里只出现一次的词加权不足。实测「映射」：
                       --hotwords '映射'             → 映射×1   影射×15  ❌
                       --hotwords '映射,映射,映射'   → 映射×16  影射×0   ✅
                   只改重复次数，就从几乎全错变成全对。

                   🔴 **但热词有硬上限：223 token（约中文 50 项），超出静默丢弃。**
                   重复三遍很占额度，所以**一张表塞不下整门课**。
                   `hotwords-default.txt` 曾长到 636 行 / 3507 token，
                   **实际只有前 52 行生效**——详见 `_check_hotwords_budget`。
                   超限时本函数会打印告警，但仍会继续跑（不中断）。
                   多课程请**按课拆表**，每份 ≤ 223 token，按重要性从前往后排。
        normalize : 默认 **True**，转写前做响度归一。这是实测出来的必要步骤：
                   同一门课两段录音只差 4 dB，音量偏低的那个把
                   「集合/无理数/无理数集」全听错了。原理见 _normalize_loudness。
        """
        self.load()
        assert self._model is not None

        # faster-whisper 既能收文件路径，也能收 numpy 波形数组
        # （它内部就是 `if not isinstance(audio, np.ndarray): decode_audio(...)`）。
        # 只有路径才需要转成 str——对数组调 str() 会把它变成一串数字文本，
        # 然后被当成文件名去打开，报 FileNotFoundError。
        source: Any = (
            str(audio) if isinstance(audio, (str, bytes, os.PathLike)) else audio
        )

        if normalize:
            import numpy as np

            if not isinstance(source, np.ndarray):
                from faster_whisper.audio import decode_audio

                source = decode_audio(source, sampling_rate=_SAMPLE_RATE)
            source, gain_db = _normalize_loudness(source)
            # 增益特别大意味着原始录音音量很低——这本身就是个信号，
            # 值得提醒一句，因为录得响一点识别会明显更准。
            if gain_db > 6.0:
                print(
                    f"⚠️  录音音量偏低，已提升 {gain_db:.1f} dB。"
                    f"下次录制时把系统音量调大，识别会更准。"
                )

        segments_iter, info = self._model.transcribe(
            source,
            language=language,
            task=task,
            beam_size=self.beam_size,
            vad_filter=vad_filter,
            vad_parameters=vad_parameters,
            condition_on_previous_text=condition_on_previous_text,
            initial_prompt=initial_prompt,
            hotwords=self._check_hotwords_budget(hotwords),
            word_timestamps=word_timestamps,
        )

        # segments 是生成器，必须遍历才会真正开始计算
        segments = [
            Segment(
                start=float(s.start),
                end=float(s.end),
                text=s.text,
                avg_logprob=float(getattr(s, "avg_logprob", 0.0) or 0.0),
                no_speech_prob=float(getattr(s, "no_speech_prob", 0.0) or 0.0),
                compression_ratio=float(
                    getattr(s, "compression_ratio", 0.0) or 0.0
                ),
            )
            for s in segments_iter
        ]

        duration = float(getattr(info, "duration", 0.0) or 0.0)

        # ---------------------------------------------------------- 幻觉过滤
        # Whisper 在**静音 / 补齐出来的空白**上会凭空编出文本。这是它在真实
        # 讲座录音上最常见的翻车方式，实测过两种：
        #
        #   1) 60 秒静音里编出 "Thank you for watching."（重复两次）
        #      → 靠 vad_filter=True 解决
        #   2) 10.4 秒音频末尾多出一段 [10.42 → 40.40] "Thank you."
        #      → VAD 挡不住（它确实落在音频长度之内），只能看质量指标
        #
        # 第 2 种实测指标（3 次运行完全一致，是确定性的）：
        #
        #   真实语音   avg_logprob=-0.045  compression_ratio=1.44  no_speech_prob=0.001
        #   幻觉段     avg_logprob=-0.285  compression_ratio=0.56  no_speech_prob=0.903
        #
        # ============================================================
        # ⚠️⚠️ 下面这段是踩过大坑之后重写的，改之前务必读完 ⚠️⚠️
        # ============================================================
        #
        # 我一开始用「no_speech_prob > 0.6」当过滤条件（0.6 抄的是 OpenAI
        # whisper 的 no_speech_threshold 默认值），依据就是上面那个 0.903 vs
        # 0.001 的对比。**这个依据来自一段人造音频（说话+60秒纯静音+说话），
        # 推广到真实讲座上直接把真实内容删了。**
        #
        # 根因：**no_speech_prob 是「每 30 秒窗口」一个值，不是每段的**。
        # 同一窗口被切成多个段时，这些段拿到的是**完全相同**的 no_speech_prob。
        # 实测 data/2.mp4 的最后一个窗口 ns=0.69，于是该窗口下
        # 「我们知道」「集合」「无理数」「无理数集」**整段被当成幻觉删掉**——
        # 全都是老师真实讲的内容。
        #
        #   过滤开 →  9 段，尾段止于 29.5s，"集合"丢失
        #   过滤关 → 14 段，完整到 40.5s，"集合"保留
        #
        # 而且真实讲座里安静段落 ns>0.6 非常正常，这个判据本身就不安全。
        #
        # 【原则】对讲座转写，**漏掉真实内容的代价远大于留下一个幻觉**：
        # 幻觉在后面喂给 LLM 时还能靠上下文剔除，被删掉的内容永远找不回来。
        # 所以这里只保留**物理上不可能**的那一条判据。
        def _is_hallucination(s: Segment) -> bool:
            # 唯一的判据：段的结束时间远超音频总长。
            # 一段语音不可能延伸到音频结束之后 30 秒，这是物理事实，
            # 与模型置信度无关，因此不会误伤真实内容。
            return duration > 0 and s.end > duration + HALLUCINATION_END_MARGIN

        if duration > 0 and filter_hallucinations:
            kept = [s for s in segments if not _is_hallucination(s)]
            dropped = [s for s in segments if _is_hallucination(s)]
            if dropped:
                # 不静默：丢内容一定要让人看见
                print(
                    f"  ⚠️ 丢弃 {len(dropped)} 个幻觉段："
                    + "; ".join(
                        f"[{s.start:.1f}] {s.text.strip()[:20]!r} "
                        f"(ns={s.no_speech_prob:.2f} end={s.end:.1f})"
                        for s in dropped[:3]
                    )
                )
            segments = kept

        return Transcript(
            text="".join(s.text for s in segments).strip(),
            segments=segments,
            language=getattr(info, "language", "") or "",
            language_probability=float(
                getattr(info, "language_probability", 0.0) or 0.0
            ),
            duration=duration,
        )

    def transcribe_batch(
        self,
        audios: Iterable[str | Path],
        language: str | None = "zh",
        verbose: bool = False,
        **kwargs: Any,
    ) -> list[Transcript]:
        """逐个识别多个文件（模型只加载一次）。"""
        audios = [Path(a) for a in audios]
        results: list[Transcript] = []
        for idx, audio in enumerate(audios):
            result = self.transcribe(audio, language=language, **kwargs)
            results.append(result)
            if verbose:
                print(
                    f"  [{idx + 1}/{len(audios)}] {audio.name} → "
                    f"{len(result.segments)} 段，{result.duration:.1f} 秒"
                )
        return results


def _audio_stream_count(path: Path) -> int | None:
    """数一下文件里有几条音轨；打不开、或没有 PyAV 时返回 None（表示「查不了」）。

    ⚠️ 没有音轨的视频会让 faster_whisper 内部抛出一句完全指不到问题的
    `IndexError: tuple index out of range`（栈底是 av 的 `streams.get`）。
    实测来源：用 `ffmpeg -an` 抽出来的测试短片。
    这里提前查一次，把它变成一句能看懂的话。查不了就放行，不阻断正常流程。
    """
    try:
        import av
    except ImportError:
        return None
    try:
        with av.open(str(path)) as container:
            return len(container.streams.audio)
    except Exception:
        return None


def transcribe_stream(asr: WhisperASR, path: Path, chunk_seconds: int, **options) -> Transcript:
    """按固定时长读取解码音频，复用模型并把时间戳换回原视频时间。"""
    import numpy as np

    command = ["ffmpeg", "-nostdin", "-v", "error", "-i", str(path),
               "-map", "0:a:0", "-ac", "1", "-ar", str(_SAMPLE_RATE),
               "-f", "s16le", "pipe:1"]
    result = Transcript(text="")
    with subprocess.Popen(command, stdout=subprocess.PIPE) as decoder:
        while raw := decoder.stdout.read(chunk_seconds * _SAMPLE_RATE * 2):
            samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768
            offset = result.duration
            if offset:
                print(f"[Whisper] 转写音频分段，起点 {offset:.0f}s")
            part = asr.transcribe(samples, **options)
            result.duration += len(samples) / _SAMPLE_RATE
            result.segments.extend(replace(seg, start=seg.start + offset, end=seg.end + offset)
                                   for seg in part.segments)
            if not result.language or part.language_probability > result.language_probability:
                result.language = part.language
                result.language_probability = part.language_probability
        if decoder.wait():
            raise RuntimeError("FFmpeg 音频解码失败")
    if not result.duration:
        raise RuntimeError("没有可转写的音频")
    result.text = "".join(seg.text for seg in result.segments).strip()
    return result


# ------------------------------------------------------------------ CLI
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="faster-whisper 语音识别",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例：\n"
            "  python steps/02_asr/asr_whisper.py 讲座.mp4\n"
            "  python steps/02_asr/asr_whisper.py 讲座.mp4 --language zh --srt 字幕.srt\n"
            "  python steps/02_asr/asr_whisper.py 讲座.mp4 --model small   # 更小更快\n"
            "  python steps/02_asr/asr_whisper.py 讲座.mp4 --prompt '涉及：雅可比矩阵、特征值'\n"
        ),
    )
    ap.add_argument("audio", help="音频或视频文件（视频可直接传，会自动取音轨）")
    ap.add_argument(
        "--language", default="zh", help="语言代码，默认 zh；传 auto 则自动检测"
    )
    ap.add_argument("--model", default=DEFAULT_MODEL, help=f"默认 {DEFAULT_MODEL}")
    ap.add_argument("--beam-size", type=int, default=5)
    ap.add_argument("--prompt", help="initial_prompt，用来固定专业术语写法。"
                    "⚠️ 与 --hotwords 互斥，同时给的话 hotwords 会被忽略")
    ap.add_argument(
        "--hotwords",
        help="专业术语热词，逗号分隔。最要紧的词【重复写三遍】效果最好，"
             "见 experience.md §7.8",
    )
    ap.add_argument(
        "--vad",
        action="store_true",
        help="开启 VAD（默认关闭；长音频上开它可能丢内容，见 experience.md §7.6）",
    )
    ap.add_argument("--srt", help="把带时间戳的字幕写到这个文件")
    ap.add_argument("--json", dest="json_out", help="把结构化结果写到这个 JSON")
    ap.add_argument(
        "--no-normalize",
        action="store_true",
        help="关闭响度归一（默认开启；音频本身已经录得够响时可以关）",
    )
    ap.add_argument("--quiet", action="store_true", help="只输出纯文本")
    ap.add_argument("--chunk-seconds", type=int, default=0,
                    help="用 FFmpeg 流式读取音频块，限制长视频转写内存；0 表示关闭")
    args = ap.parse_args(argv)
    if args.chunk_seconds < 0:
        ap.error("--chunk-seconds 必须非负")

    path = Path(args.audio)
    if not path.exists():
        print(f"❌ 文件不存在: {path}")
        return 1

    # 没有音轨就别往下走了：whisper 会把 av 的 IndexError 原样抛出来，看不懂。
    if _audio_stream_count(path) == 0:
        print(f"❌ {path} 里没有音轨 —— 没声音就没法转写。")
        print("   常见于用 `ffmpeg -an` 生成的测试短片。先确认源文件本身带音轨：")
        print(f"     ffprobe -v error -show_entries stream=codec_type -of csv=p=0 {path}")
        return 1

    language = None if args.language.lower() == "auto" else args.language

    options = dict(language=language, vad_filter=args.vad, initial_prompt=args.prompt,
                   hotwords=args.hotwords, normalize=not args.no_normalize)
    with WhisperASR(model_size=args.model, beam_size=args.beam_size) as asr:
        if args.chunk_seconds:
            t = transcribe_stream(asr, path, args.chunk_seconds, **options)
        else:
            t = asr.transcribe(path, **options)

    if args.quiet:
        print(t.to_plain_text())
    else:
        print("\n" + "=" * 60)
        print(f"文件: {path.name}")
        print(
            f"语言: {t.language}（置信度 {t.language_probability:.2f}）"
            f"    时长: {t.duration:.1f} 秒    分段: {len(t.segments)}"
        )
        print("-" * 60)
        for s in t.segments:
            print(f"[{s.start:8.2f} → {s.end:8.2f}] {s.text.strip()}")
        print("=" * 60)

    if args.srt:
        Path(args.srt).write_text(t.to_srt(), encoding="utf-8")
        print(f"\n💾 字幕已写入 {Path(args.srt).resolve()}")
    if args.json_out:
        import json

        Path(args.json_out).write_text(
            json.dumps(t.to_dict(), ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"💾 JSON 已写入 {Path(args.json_out).resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
