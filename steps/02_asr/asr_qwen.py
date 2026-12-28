"""Qwen3-ASR 语音识别模块（中文讲课默认后端，2026-10-27 起替换 Whisper）。

为什么换
--------
Whisper 在中文讲课上有三个结构性问题（实测 data/1，50 分钟 Cauchy 准则）：

1. **热词被静默截断**：faster-whisper 的 hotwords 上限 223 token，
   热词表拼出来 3508 token，只剩前 ~50 个（全是集合/映射），
   本讲的「柯西/收敛/上极限/级数」一个都没进去 → 科西、收领、上级线、集数。
2. **静音幻觉**：片头 5 分钟静音被转成「Thank you / 感谢观看 / 远岛,远岛…」。
3. **复读循环**：「零零零零…」「.A.M.T.A.M.T…」一段几百字。

Qwen3-ASR 的上下文是**任意文本**（进 system prompt），没有 223 token 的墙，
可以把整张术语表、甚至本讲板书 OCR 文本直接喂进去——这正是 OCR→ASR
互证的入口。

流水线
------
    解码 16k → 响度归一（共享响度归一）→ silero VAD 切语音段
    → 合并成 ≤30s 的块（只在静音处切）→ Qwen3-ASR 批量转写（带上下文）
    → Qwen3-ForcedAligner 逐字时间戳 → 按标点切句，每句一个 segment

* **为什么自己切块**：qwen_asr 不带时间戳时一块最长 1200s，但
  `max_new_tokens` 默认 512——20 分钟的话会被**静默截断**。≤30s 的块
  既不会截断，也让 VAD 直接跳过静音（片头幻觉的根源）。
* **时间戳来自强制对齐**而不是块边界：⑤ 互证要按句对齐板书，
  块级（30s）太粗。

输出 `asr.json` 与 asr_whisper 同构（`text/language/duration/segments[]`，
segment 有 `start/end/text`，可疑段带 `suspect`），下游无需改动。

⚠️ 依赖装在**独立的 venv `~/venvs/asr`**：qwen-asr 钉死 transformers==4.57.6，
装进主环境会把 PaddleOCR-VL 用的 transformers 5.x 降级。见本目录 README。

用法
----
    ~/venvs/asr/bin/python steps/02_asr/asr_qwen.py data/1/1.mp4 \\
        --json data/1/asr.json --srt data/1/1.srt \\
        --hotwords-file steps/02_asr/hotwords-default.txt --ocr data/1/ocr.json
"""

from __future__ import annotations

import argparse
import json
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass
from functools import lru_cache
from pathlib import Path
from typing import Any, Callable, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
from asr_common import Segment, Transcript, _normalize_loudness  # noqa: E402
from asr_audio import (  # noqa: E402
    SILERO_VAD_PATH,
    VadOptions,
    decode_audio as _pyav_decode_audio,
    get_speech_timestamps as _bundled_speech_timestamps,
    sanitize_no_proxy,
)

sanitize_no_proxy()

os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
# torch 2.14 会把部分算子（rope 里的 bmm）路由到 Triton JIT 内核，第一次调用时
# 现场 gcc 编译一个 C 扩展——本机没装 python3.14-dev（缺 Python.h）就直接崩。
# 关掉它只是退回 cuBLAS，速度无感。必须在 import torch 之前设。
os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")

DEFAULT_MODEL = "Qwen/Qwen3-ASR-1.7B"
DEFAULT_ALIGNER = "Qwen/Qwen3-ForcedAligner-0.6B"
SR = 16000

#: 一块的上限。30s 中文约 150 字 ≈ 200 token，远低于 max_new_tokens。
CHUNK_MAX_S = 30.0
#: 相邻语音段间隔小于它就并进同一块（同一句话里的停顿）。
MERGE_GAP_S = 1.0
#: VAD 两侧补的余量。讲课常有句尾弱读，补少了会吞字。
VAD_PAD_MS = 300
#: 上下文最多多少字。实测几百字已足够引导术语，过长只会拖慢 prefill。
CONTEXT_MAX_CHARS = 1500

_SENT_END = re.compile(r"(?<=[。！？；!?;])|(?<=\.)\s+")
_SOFT_BREAK = re.compile(r"(?<=[，,、：:])")
#: 超过这个长度的句子再按逗号切——⑤ 按句对齐板书，句子太长对齐就粗。
SENT_MAX_CHARS = 40

_LANG_TO_CODE = {
    "chinese": "zh",
    "english": "en",
    "japanese": "ja",
    "korean": "ko",
}

_CODE_TO_LANG = {
    "zh": "Chinese",
    "zh-cn": "Chinese",
    "chinese": "Chinese",
    "en": "English",
    "english": "English",
    "ja": "Japanese",
    "japanese": "Japanese",
    "ko": "Korean",
    "korean": "Korean",
}


def _normalize_req_language(language: str | None) -> str | None:
    """将 CLI/WebUI 语种参数归一化为 Qwen3-ASR 语种名；auto/空串返回 None（自动检测）。"""
    raw = (language or "").strip()
    if not raw or raw.lower() == "auto":
        return None
    return _CODE_TO_LANG.get(raw.lower(), raw)


# ------------------------------------------------------------------ 上下文
def load_terms(path: str | Path) -> list[str]:
    """读热词表并**去重保序**（原表每个词写三遍，是给 Whisper 加权用的）。"""
    seen: dict[str, None] = {}
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        for w in re.split(r"[,，]", line):
            w = w.strip()
            if w and not w.startswith("#"):
                seen.setdefault(w, None)
    return list(seen)


_LATEX_CMD = re.compile(r"\\(?:text|textbf|mathrm|mathbf|operatorname)\{([^{}]*)\}")
_LATEX_JUNK = re.compile(r"\\[a-zA-Z]+|[$^_{}\\&]|\\\[|\\\]|\\\(|\\\)")


def ocr_context(path: str | Path) -> str:
    """把板书 OCR 拍平成一段纯文字，当 ASR 的上下文。

    只要文字（汉字 + 西文人名/术语），公式符号对 ASR 没用、还占长度。
    板书就是这一讲的提纲，比任何通用术语表都贴题——这是 OCR→ASR 的
    互证入口：板书上写了 Cauchy / 上极限，ASR 就不会再写成 科西 / 上级线。
    """
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    lines = doc.get("lines") if isinstance(doc, dict) else doc
    return _flatten_ocr(lines or [])


#: 板书写西文人名、老师念中文译名：不给译名，上下文里只有「Cauchy」，
#: ASR 照样写「科西/科系」（data/1 实测残留 11 处）。与 ⑤ align._TERM_ALIASES 同源。
NAME_ZH = {
    "cauchy": "柯西", "riemann": "黎曼", "weierstrass": "魏尔斯特拉斯", "cantor": "康托尔",
    "bolzano": "波尔查诺", "dedekind": "戴德金", "abel": "阿贝尔", "dirichlet": "狄利克雷",
    "heine": "海涅", "borel": "波莱尔", "lebesgue": "勒贝格", "taylor": "泰勒",
    "lagrange": "拉格朗日", "rolle": "罗尔", "newton": "牛顿", "leibniz": "莱布尼茨",
    "euler": "欧拉", "gauss": "高斯", "fourier": "傅里叶", "laplace": "拉普拉斯",
    "jacobi": "雅可比", "hilbert": "希尔伯特", "banach": "巴拿赫", "schwarz": "施瓦茨",
    "stokes": "斯托克斯", "green": "格林", "darboux": "达布", "stolz": "施托尔茨",
}


def _with_zh_names(text: str) -> str:
    """「Cauchy」→「Cauchy（柯西）」，同一名字只注一次。"""
    done: set[str] = set()

    def rep(m: re.Match) -> str:
        w = m.group(0)
        zh = NAME_ZH.get(w.lower())
        if not zh or zh in done:
            return w
        done.add(zh)
        return f"{w}（{zh}）"
    return re.sub(r"[A-Za-z]{3,}", rep, text)


def _flatten_ocr(lines: Sequence[Any]) -> str:
    parts: list[str] = []
    for ln in lines:
        t = str(ln.get("text") or "") if isinstance(ln, dict) else str(ln)
        t = _LATEX_CMD.sub(r" \1 ", t)
        t = _LATEX_JUNK.sub(" ", t)
        # 只留汉字与成词的西文；单字母、数字是公式残渣
        toks = re.findall(r"[\u4e00-\u9fff]+|[A-Za-z]{3,}", t)
        if toks:
            parts.append(" ".join(toks))
    out, seen = [], set()
    for p in parts:  # 部分擦除续页会重复整段，去重
        if p not in seen:
            seen.add(p)
            out.append(p)
    return _with_zh_names("；".join(out))


@dataclass
class BoardText:
    t0: float
    t1: float
    text: str


#: 板写完后，讲解还会持续引用它多久（秒）。实测讲完一块板常要再讲 5~10 分钟。
BOARD_TALK_AFTER_S = 600.0
#: 开写前多久就可能在讲它（铺垫）
BOARD_TALK_BEFORE_S = 60.0


def ocr_boards(path: str | Path) -> list[BoardText]:
    """按板汇总 OCR 文字，并带上每板的书写时间窗（collect_board_ocr 写的 t_start/t_done）。"""
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    by: dict[str, dict] = {}
    for ln in doc.get("lines", []) if isinstance(doc, dict) else []:
        b = by.setdefault(str(ln.get("image")), {"t0": ln.get("t_start"), "t1": ln.get("t_done"),
                                                  "lines": []})
        b["lines"].append(ln)
    out = []
    for b in by.values():
        if b["t1"] is None:
            continue
        t0 = b["t0"] if b["t0"] is not None else b["t1"] - 300.0
        text = _flatten_ocr(b["lines"])
        if text:
            out.append(BoardText(float(t0), float(b["t1"]), text))
    return sorted(out, key=lambda x: x.t0)


def local_ocr_text(boards: Sequence[BoardText], t0: float, t1: float, *, focused=False) -> str:
    """这一块语音 [t0,t1] 期间「在板上 / 刚写完」的那几块板的文字。

    全讲板书每块都塞同一份上下文，既拖慢推理（data/4：65s→245s）又稀释
    相关性；按时间只给附近的板，上下文短一个量级、也更贴题。
    一块都不沾时取时间上最近的一块，保证有上下文。
    """
    hit = [b for b in boards
           if b.t0 - BOARD_TALK_BEFORE_S <= t1 and t0 <= b.t1 + BOARD_TALK_AFTER_S]
    if not hit and boards:
        mid = (t0 + t1) / 2
        hit = [min(boards, key=lambda b: min(abs(mid - b.t0), abs(mid - b.t1)))]
    if focused:
        # 十分钟窗口里可能有几十张课件。先给正在讲的页，再用最近的旧页补术语。
        # 当前页即使很长也不在此处截断，让限批器降低批量；完整 OCR 仍独立供写稿使用。
        def priority(b):
            overlap = max(0., min(t1, b.t1) - max(t0, b.t0))
            gap = max(0., b.t0-t1, t0-b.t1)
            return (-overlap, gap, abs(t0-b.t0))

        ordered, seen, used = [], set(), 0
        for b in sorted(hit, key=priority):
            if b.text in seen:
                continue
            seen.add(b.text)
            if ordered and used + len(b.text) > 285 and (b.t1 < t0 or b.t0 > t1):
                continue
            ordered.append(b.text)
            used += len(b.text) + 1
        return "；".join(ordered)
    return "；".join(b.text for b in hit)


#: 本讲术语表取多少个词（~40 词 ≈ 120 字，远短于 300+ 词的通用表）
LECTURE_TERMS_K = 40


def lecture_terms(path: str | Path, k: int = LECTURE_TERMS_K) -> list[str]:
    """从本讲**全部**板书里自动抽术语：出现次数 × 日常罕见度（jieba 词频的逆）。

    时间局部上下文只给附近几块板，只写在少数板上的词（data/1 的「级数」）
    在远处的语音块里就看不到了（召回 89% → 79%）。补一份全讲术语、每块都带，
    代价只有 ~120 字。它替代的是**人工维护、只覆盖数学**的通用热词表——
    任何学科的课，板书就是它自己的术语表。没装 jieba 时返回空表。
    """
    try:
        import math

        import jieba
        import jieba.posseg as pseg
    except ImportError:
        return []
    jieba.setLogLevel(60)
    jieba.initialize()
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    text = " ".join(re.sub(r"\$[^$]*\$", " ", str(ln.get("text") or ""))
                    for ln in (doc.get("lines", []) if isinstance(doc, dict) else []))
    counts: dict[str, int] = {}
    for w, flag in pseg.cut(text):
        if len(w) >= 2 and re.fullmatch(r"[\u4e00-\u9fff]+", w) and flag[:1] in "nvlija":
            counts[w] = counts.get(w, 0) + 1
    freq, total = jieba.dt.FREQ, jieba.dt.total
    score = {w: n * math.log(total / (freq.get(w, 0) + 1)) for w, n in counts.items()}
    return [w for w, _ in sorted(score.items(), key=lambda x: -x[1])][:k]


def build_context(terms: Sequence[str] = (), ocr_text: str = "", extra: str = "") -> str:
    """拼上下文：板书优先（最贴题），其次通用术语，总长截到 CONTEXT_MAX_CHARS。"""
    chunks = []
    if extra:
        chunks.append(extra.strip())
    if ocr_text:
        chunks.append("本节课板书：" + ocr_text)
    if terms:
        chunks.append("术语：" + "、".join(terms))
    return "\n".join(chunks)[:CONTEXT_MAX_CHARS]


#: 复述上下文的判据：输出里有多大比例的字落在「与上下文逐字相同、≥ECHO_RUN 字」的片段里。
#: 短块（零点几秒的咳嗽/语气词）上 Qwen3-ASR 会把上下文原样吐出来——术语表
#: 「连续、可导、导数…」式的术语列表或「本节课板书：…」，data/2 有 53 段这样的假话进了 asr.json，
#: 还把整批的生成拖到 170+ token。原样复述连空格、顿号都一模一样；老师照板书念，
#: ASR 写出的标点/语气词与 OCR 不同，逐字长片段覆盖不到一半。
ECHO_RUN = 6
ECHO_COVER = 0.5
#: 且重合至少这么多字：「这就是某某定理。」这类老师真说的短句也会和板书逐字相同
ECHO_MIN_CHARS = 20
#: 每批 max_new_tokens = 基数 + 每秒上限 × 本批最长块时长（≤ 模型上限 384）。
#: 实测正常讲话最快 ~10.5 字/秒（中文约 1 token/字）；复述/复读在这里被截住，
#: 不再让一个 1 秒的块把整批拖到 384 步。
TOKENS_BASE = 24
TOKENS_PER_S = 14
TOKENS_MAX = 384


def echoes_context(text: str, context: str) -> bool:
    """``text`` 是不是在复述 ``context``（而不是在说话）。"""
    t = text.strip()
    if not t or not context:
        return False
    if t.startswith(("本节课板书", "术语：")):
        return True
    import difflib
    sm = difflib.SequenceMatcher(None, t, context, autojunk=False)
    covered = sum(b.size for b in sm.get_matching_blocks() if b.size >= ECHO_RUN)
    return covered >= max(ECHO_MIN_CHARS, ECHO_COVER * len(t))


def token_budget(max_dur: float) -> int:
    return min(TOKENS_MAX, int(TOKENS_BASE + TOKENS_PER_S * max_dur))


# ------------------------------------------------------------------ 切块
@dataclass
class Chunk:
    start: float  # 秒
    end: float

    @property
    def dur(self) -> float:
        return self.end - self.start


def _speech_spans(audio: Any, *, pad_ms: int = VAD_PAD_MS, silence_ms: int = 500) -> list[dict]:
    if SILERO_VAD_PATH.is_file():
        return _bundled_speech_timestamps(
            audio,
            VadOptions(speech_pad_ms=pad_ms, min_silence_duration_ms=silence_ms),
            sampling_rate=SR,
        )
    from silero_vad import get_speech_timestamps, load_silero_vad

    return get_speech_timestamps(audio, load_silero_vad(onnx=True), sampling_rate=SR,
                                 min_speech_duration_ms=0, min_silence_duration_ms=silence_ms,
                                 speech_pad_ms=pad_ms)


def _decode_audio(path: Path | str):
    """优先使用 PyAV 解码（自带 FFmpeg 库），不可用时退回系统 ffmpeg。"""
    try:
        return _pyav_decode_audio(str(path), sampling_rate=SR)
    except Exception:
        pass
    import shutil
    import numpy as np

    ffmpeg = shutil.which("ffmpeg") or str(Path.home() / ".local" / "bin" / "ffmpeg")
    cmd = [ffmpeg, "-nostdin", "-v", "error", "-i", str(path), "-map", "0:a:0",
           "-ac", "1", "-ar", str(SR), "-f", "f32le", "pipe:1"]
    result = subprocess.run(cmd, capture_output=True)
    if result.returncode or not result.stdout:
        detail = result.stderr.decode("utf-8", errors="replace").strip()
        raise RuntimeError(f"无法解码语音音轨：{detail or path}")
    return np.frombuffer(result.stdout, dtype="<f4").copy()


def speech_chunks(audio: Any, spans: Sequence[dict] | None = None) -> list[Chunk]:
    """VAD 找语音段，再合并成 ≤CHUNK_MAX_S 的块；超长的单段在最静处硬切。"""
    if spans is None:
        spans = _speech_spans(audio)
    segs = [Chunk(s["start"] / SR, s["end"] / SR) for s in spans]

    # 超长段先切开（连续讲话不停顿时会出现）
    pieces: list[Chunk] = []
    for c in segs:
        t = c.start
        while c.end - t > CHUNK_MAX_S:
            cut = _quietest(audio, t + CHUNK_MAX_S - 5.0, t + CHUNK_MAX_S)
            pieces.append(Chunk(t, cut))
            t = cut
        pieces.append(Chunk(t, c.end))

    merged: list[Chunk] = []
    for c in pieces:
        if merged and c.start - merged[-1].end < MERGE_GAP_S and c.end - merged[-1].start <= CHUNK_MAX_S:
            merged[-1].end = c.end
        else:
            merged.append(Chunk(c.start, c.end))
    return merged


def _quietest(audio: Any, lo: float, hi: float, win_s: float = 0.1) -> float:
    """[lo, hi] 里能量最低的 100ms 窗的中点（秒）。"""
    import numpy as np

    a, b = int(lo * SR), int(hi * SR)
    seg = np.abs(audio[a:b])
    win = int(win_s * SR)
    if len(seg) <= win:
        return hi
    energy = np.convolve(seg, np.ones(win, dtype=np.float32), mode="valid")
    return (a + int(energy.argmin()) + win // 2) / SR


# ------------------------------------------------------------------ 切句
def split_sentences(text: str) -> list[str]:
    out: list[str] = []
    for s in _SENT_END.split(text):
        s = s.strip()
        if not s:
            continue
        if len(s) <= SENT_MAX_CHARS:
            out.append(s)
            continue
        buf = ""
        for p in _SOFT_BREAK.split(s):
            if buf and len(buf) + len(p) > SENT_MAX_CHARS:
                out.append(buf)
                buf = ""
            buf += p
        if buf:
            out.append(buf)
    return out


def repair_boundaries(segments, duration):
    """将对齐器偶发的零时长和重叠限制到毫秒网格；正常片段保持原精度。"""
    end_ms = int(round(duration * 1000))
    if end_ms < len(segments):
        return
    previous = 0
    for i, seg in enumerate(segments):
        limit = end_ms - (len(segments)-i-1)
        start = max(previous, min(round(seg.start*1000), limit-1))
        stop = round(seg.end*1000)
        next_start = round(segments[i+1].start*1000) if i+1 < len(segments) else end_ms
        if stop <= start:
            stop = min(start+100, next_start)
        stop = max(start+1, min(limit, stop, max(start+1,next_start)))
        if start != round(seg.start*1000) or stop != round(seg.end*1000):
            seg.start, seg.end = start/1000, stop/1000
        previous = stop


def sentences_with_times(text: str, items: Sequence[Any], tokenize, offset: float,
                         chunk: Chunk) -> list[Segment]:
    """把对齐器的逐字时间戳按句聚合。

    对齐器会丢掉标点，并把汉字逐字、西文按词切；这里用**同一个**
    tokenize 数每句占几个 item，顺序消费，保证句与时间严格对应。
    对不上（对齐器少吐了 item）时退回块边界，不丢句子。
    """
    segs: list[Segment] = []
    k = 0
    for s in split_sentences(text):
        n = len(tokenize(s))
        span = items[k:k + n] if n else []
        k += n
        if span:
            st = offset + float(span[0].start_time)
            en = offset + float(span[-1].end_time)
        else:
            st, en = chunk.start, chunk.end
        segs.append(Segment(start=st, end=max(en, st), text=s))
    return segs


def _local_or_repo(name: str | None) -> str | None:
    """已缓存就返回本地快照路径，否则原样返回仓库名。

    传仓库名时 transformers 每次都会先联网问一遍 Hub；断网环境（offline_check.sh
    的 netns）里要等超时才退回缓存。有快照就直接给路径，不碰网络。
    """
    if not name or Path(name).exists():
        return name
    try:
        from huggingface_hub import snapshot_download

        return snapshot_download(name, local_files_only=True)
    except Exception:
        return name


def _last_position_logits(m: Any) -> None:
    """只算 prompt 最后一个位置的 logits（生成结果不变，显存省几个 G）。

    qwen_asr 的 thinker.forward 对**每个位置**都过 lm_head（词表 15.2 万），
    prefill 时 batch 16 × ~900 token（板书上下文 + 音频）× 151936 × bf16 ≈ 4.4G，
    8G 卡直接爆进 WSL 的共享内存：不报错，但慢 3~4 倍（data/2：上下文 399 字，
    每秒语音 0.37s；data/5：55 字，0.10s）。generate 只读 ``logits[:, -1]``，
    所以只给最后一个位置算。只包 ASR 这一个实例的头——ForcedAligner 是另一个
    模型，它要每个位置的输出，不能动。
    """
    import torch

    thinker = m.model.thinker
    if isinstance(thinker.lm_head, _LastPositionHead):
        return
    thinker.lm_head = _LastPositionHead(thinker.lm_head)


try:
    import torch as _torch

    class _LastPositionHead(_torch.nn.Module):
        def __init__(self, head: Any) -> None:
            super().__init__()
            self.head = head

        def forward(self, x: Any) -> Any:
            return self.head(x[:, -1:, :])
except ImportError:                                     # 纯 CPU 单测环境
    _torch = None
    _LastPositionHead = object  # type: ignore[misc,assignment]


def _cuda_total_gib(device: str) -> float | None:
    """查询目标 CUDA 设备总显存（GiB）；非 CUDA 或无 GPU 环境返回 None。"""
    if not str(device).startswith("cuda"):
        return None
    try:
        import torch

        if not torch.cuda.is_available():
            return None
        return torch.cuda.get_device_properties(device).total_memory / (2 ** 30)
    except Exception:
        return None


def _available_batch_size(requested: int, free_bytes: int) -> int:
    """以加载前可用显存限批。保留 Windows 桌面余量，长音频、长提示另逐批收紧。"""
    free_gib = free_bytes / (2**30)
    if free_gib < 5.75:
        return min(requested, 4)
    if free_gib < 6.25:
        return min(requested, 8)
    if free_gib < 6.75:
        return min(requested, 12)
    return requested


def _effective_batch_size(requested: int, total_gib: float | None, *, strict: bool = False,
                          max_dur: float = 30.0, max_ctx_chars: int = 800) -> int:
    """按显存容量与本批音频/板书上下文负载动态限批，防止 8–10 GiB 卡触发 WDDM 共享内存换页。

    实测 RTX 5060 (7.93 GiB) 分阶段加载 ASR-1.7B（常驻 3.83 GiB）：
    - 短上下文（≤300 字）可稳跑 bs=16（峰值 ~5.7 GiB，吞吐最高）；
    - 长板书上下文（>300 字）配 bs=16 峰值达 8.11 GiB 触发换页（108.5s），
      降到 bs=8 峰值仅 6.20 GiB（35.4s，比原双模型常驻 bs=16 的 157.1s 快 4.44×）。
    """
    bs = max(1, int(requested))
    if strict or total_gib is None or total_gib > 10.0:
        return bs
    if max_ctx_chars > 450 or max_dur > 30.0:
        return min(bs, 8)
    if max_ctx_chars > 300 or max_dur > 22.0:
        # 高负载混合批仍限 8。单项偏长的批使用中间档，避免短提示的长句被拆太碎。
        return min(bs, 8 if max_ctx_chars > 300 and max_dur > 22.0 else 12)
    return min(bs, 16)


def _pack_batches(idx: list[int], chunks: Sequence[Chunk], ctx_of: Callable[[int], str],
                  requested_bs: int, total_gib: float | None, *, strict: bool = False) -> list[list[int]]:
    """按单批最大时长与最大上下文长度动态切批（保持 idx 原顺序）。"""
    batches: list[list[int]] = []
    pos = 0
    n = len(idx)
    while pos < n:
        cur: list[int] = []
        max_dur = 0.0
        max_ctx = 0
        while pos < n:
            i = idx[pos]
            cand_dur = max(max_dur, chunks[i].dur)
            cand_ctx = max(max_ctx, len(ctx_of(i)))
            limit = _effective_batch_size(
                requested_bs, total_gib, strict=strict, max_dur=cand_dur, max_ctx_chars=cand_ctx,
            )
            if cur and len(cur) >= limit:
                break
            cur.append(i)
            max_dur = cand_dur
            max_ctx = cand_ctx
            pos += 1
            if len(cur) >= limit:
                break
        batches.append(cur)
    return batches


def _release_cuda_memory() -> None:
    import gc

    gc.collect()
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass


# ------------------------------------------------------------------ 主类
class QwenASR:
    """Qwen3-ASR + ForcedAligner 的封装，接口对齐 WhisperASR（load/transcribe/unload）。"""

    def __init__(self, model: str = DEFAULT_MODEL, aligner: str | None = DEFAULT_ALIGNER,
                 batch_size: int = 8, device: str = "cuda:0",
                 staged_aligner: bool | None = None) -> None:
        self.model_name = model
        self.aligner_name = aligner
        self.batch_size = batch_size
        self.device = device
        if staged_aligner is None:
            env_staged = os.environ.get("ASR_STAGED_LOAD", "1").strip().lower()
            self.staged_aligner = env_staged not in ("0", "false", "no", "off")
        else:
            self.staged_aligner = bool(staged_aligner)
        self._model = None
        self._eff_batch_size = max(1, int(batch_size))
        self._total_gib: float | None = None

    def _model_kwargs(self) -> tuple[dict[str, Any], str]:
        import torch

        attn_impl = os.environ.get("ASR_ATTN_IMPL", "sdpa").strip()
        kw: dict[str, Any] = dict(dtype=torch.bfloat16, device_map=self.device)
        if attn_impl:
            kw["attn_implementation"] = attn_impl
        return kw, attn_impl

    def _load_aligner(self) -> Any:
        """单独加载 ForcedAligner（在 ASR 卸载后执行，峰值显存仅 ~1.8 GiB）。"""
        from qwen_asr import Qwen3ForcedAligner

        kw, attn_impl = self._model_kwargs()
        try:
            return Qwen3ForcedAligner.from_pretrained(_local_or_repo(self.aligner_name), **kw)
        except (TypeError, ValueError) as exc:
            if not attn_impl:
                raise
            print(f"[Qwen3-ASR] 对齐器 attn_implementation={attn_impl} 不可用，回退默认实现: {exc}")
            kw.pop("attn_implementation", None)
            return Qwen3ForcedAligner.from_pretrained(_local_or_repo(self.aligner_name), **kw)

    def load(self) -> "QwenASR":
        if self._model is not None:
            return self
        from qwen_asr import Qwen3ASRModel

        capture_wait = time.monotonic()
        _wait_for_capture()
        if os.environ.get("JIXUE_ASR_OCR_BARRIER"):
            print(f"[Qwen3-ASR] 等采集释放显存 {time.monotonic()-capture_wait:.1f}s（与音频准备并行）", flush=True)
        self._total_gib = _cuda_total_gib(self.device)
        strict_bs = os.environ.get("ASR_BATCH_STRICT", "").strip() == "1"
        self._eff_batch_size = max(1, int(self.batch_size))
        if not strict_bs and self._total_gib is not None and self._eff_batch_size > 8:
            # 安装检查与模型启动之间，浏览器或其它应用可能已经占用显存。
            try:
                import torch
                free, _ = torch.cuda.mem_get_info(self.device)
                self._eff_batch_size = _available_batch_size(self._eff_batch_size, free)
                print(f"[Qwen3-ASR] 加载前可用显存 {free/2**30:.2f} GiB，批量上限 {self._eff_batch_size}")
            except (AttributeError, RuntimeError, ValueError):
                self._eff_batch_size = min(8, self._eff_batch_size)
        if not strict_bs and self._total_gib is not None and self._total_gib <= 10.0 and self._eff_batch_size > 8:
            print(f"[Qwen3-ASR] 检测到 {self._total_gib:.1f} GiB 显存，启用长上下文自适应限批 "
                  f"（≤{min(self._eff_batch_size, 16)} / 中长批 12、重负载 8，设 ASR_BATCH_STRICT=1 可强制覆盖）")

        kw, attn_impl = self._model_kwargs()
        attach_aligner = bool(self.aligner_name) and not self.staged_aligner
        load_kw = dict(
            forced_aligner=_local_or_repo(self.aligner_name) if attach_aligner else None,
            forced_aligner_kwargs=dict(kw) if attach_aligner else None,
            max_inference_batch_size=self._eff_batch_size,
            max_new_tokens=384,
        )
        try:
            self._model = Qwen3ASRModel.from_pretrained(
                _local_or_repo(self.model_name), **load_kw, **kw,
            )
        except (TypeError, ValueError) as exc:
            if not attn_impl:
                raise
            print(f"[Qwen3-ASR] attn_implementation={attn_impl} 不可用，回退默认实现: {exc}")
            kw.pop("attn_implementation", None)
            if attach_aligner:
                load_kw["forced_aligner_kwargs"] = dict(kw)
            self._model = Qwen3ASRModel.from_pretrained(
                _local_or_repo(self.model_name), **load_kw, **kw,
            )
        _last_position_logits(self._model)
        used_attn = kw.get("attn_implementation", "default")
        stage_tag = "分阶段加载" if (self.aligner_name and self.staged_aligner) else "同驻加载"
        print(f"[Qwen3-ASR] 模型={self.model_name} 对齐器={self.aligner_name}（{stage_tag}） "
              f"设备={self.device} 注意力={used_attn} 批大小={self._eff_batch_size}")
        return self

    def unload(self) -> None:
        self._model = None
        _release_cuda_memory()

    def __enter__(self) -> "QwenASR":
        return self.load()

    def __exit__(self, *exc: Any) -> None:
        self.unload()

    def transcribe(self, path: str | Path, context: "str | Callable[[Chunk], str]" = "",
                   language: str | None = "auto", normalize: bool = True, *,
                   prepare_context: Callable | None = None) -> Transcript:
        """``context`` 可以是一段固定文字，也可以是「块 → 文字」的函数（按时间给局部板书）。"""
        req_lang = _normalize_req_language(language)
        # 模型加载（读盘 + 上卡，2h 课冷启动 ~60s）与音频解码/响度归一/VAD（CPU，~80s）
        # 互不依赖：并行做。
        import threading
        load_err: list[BaseException] = []

        def _load() -> None:
            try:
                self.load()
            except BaseException as e:            # noqa: BLE001 —— 主线程里再抛
                load_err.append(e)

        loader = threading.Thread(target=_load, name="asr-load")
        preparation = time.monotonic()
        loader.start()
        try:
            audio = _decode_audio(path)
            duration = len(audio) / SR
            # 单遍 Silero VAD：同一组语音区间同时用于响度归一与切块，避免全片重复跑两遍 VAD
            spans = _speech_spans(audio)
            if normalize:
                audio, gain = _normalize_loudness(audio, speech_spans=spans)
                print(f"[Qwen3-ASR] 响度归一 {gain:+.1f} dB")
            chunks = speech_chunks(audio, spans=spans)
            audio_ready = time.monotonic()
        finally:
            loader.join()
        if load_err:
            raise load_err[0]
        m = self._model
        speech = sum(c.dur for c in chunks)
        loaded = time.monotonic()
        if prepare_context is not None:
            context = prepare_context()
        print(f"[Qwen3-ASR] 解码与分段 {audio_ready-preparation:.1f}s，另等模型 {loaded-audio_ready:.1f}s，"
              f"准备板书上下文 {time.monotonic()-loaded:.1f}s", flush=True)
        ctxs = [context(c) for c in chunks] if callable(context) else [context] * len(chunks)
        avg = sum(map(len, ctxs)) / max(1, len(ctxs))
        print(f"[Qwen3-ASR] 时长 {duration:.0f}s，语音 {speech:.0f}s，{len(chunks)} 块；"
              f"上下文平均 {avg:.0f} 字（语言={req_lang or '自动检测'}）")
        self.last_context_chars = avg

        wavs = [(audio[int(c.start * SR):int(c.end * SR)], SR) for c in chunks]
        t0 = time.time()
        # 按时长分批：同批块长相近，token 上限才能按本批收紧（混批时一个 30s 块
        # 会让同批的 1s 块也能跑满）。结果按原顺序放回。
        def load_group(i):
            # 同时长的轻、重上下文分开，避免一张长课件让整批限为 8。
            tier = _effective_batch_size(self._eff_batch_size, self._total_gib,
                                         max_dur=chunks[i].dur, max_ctx_chars=len(ctxs[i]))
            return -tier, chunks[i].dur

        order = sorted(range(len(chunks)), key=load_group)
        texts: list[str] = [""] * len(chunks)
        langs: list[str] = [req_lang or "Chinese"] * len(chunks)

        # Qwen 的 transcribe 已用 no_grad。纯推理再关闭视图追踪和版本计数，
        # 只包模型调用，不改 dtype、注意力、分段、词表、上下文和对齐器。
        gpu_mode = os.environ.get("L2T_GPU_ECONOMY") == "1" and str(self.device).startswith("cuda")
        inference = getattr(_torch, "inference_mode", None) if gpu_mode else None

        def transcribe_batch(b: list[int], ctx_of: Callable[[int], str]) -> list[tuple[str, str]]:
            nonlocal inference
            m.max_new_tokens = token_budget(max(chunks[i].dur for i in b))
            inputs = dict(audio=[wavs[i] for i in b], context=[ctx_of(i) for i in b], language=req_lang)
            if inference is not None:
                try:
                    with inference():
                        res = m.transcribe(**inputs)
                except RuntimeError as exc:
                    # 老版本算子可能依赖张量版本计数。仅该兼容性问题回退，OOM 仍走原有拆批。
                    message = str(exc).lower()
                    if "inference tensor" not in message or "cuda out of memory" in message:
                        raise
                    inference = None
                    print("[Qwen3-ASR] 当前算子需要张量版本追踪，恢复默认推理模式", flush=True)
            if inference is None:
                res = m.transcribe(**inputs)
            if os.environ.get("ASR_MEMLOG"):
                import torch
                print(f"    mem {torch.cuda.max_memory_allocated() / 2**30:.2f}G "
                      f"dur≤{max(chunks[i].dur for i in b):.1f}s "
                      f"ctx≤{max(len(ctx_of(i)) for i in b)}", flush=True)
                torch.cuda.reset_peak_memory_stats()
            out_pairs: list[tuple[str, str]] = []
            for r in res:
                det = (getattr(r, "language", None) or req_lang or "Chinese").split(",")[0].strip()
                out_pairs.append((r.text, det or "Chinese"))
            return out_pairs

        eff_bs = getattr(self, "_eff_batch_size", self.batch_size) or self.batch_size
        strict_bs = os.environ.get("ASR_BATCH_STRICT", "").strip() == "1"

        def run(idx: list[int], ctx_of: Callable[[int], str]) -> None:
            batches = _pack_batches(idx, chunks, ctx_of, eff_bs, self._total_gib, strict=strict_bs)
            done = 0
            while batches:
                b = batches.pop(0)
                try:
                    batch_start = time.monotonic()
                    result = transcribe_batch(b, ctx_of)
                except RuntimeError as exc:
                    if strict_bs or len(b) <= 1 or "cuda out of memory" not in str(exc).lower():
                        raise
                    result = None
                if result is None:
                    # 离开 except 释放异常栈中引用的张量。保留已完成的块，只拆尚未运行的批。
                    _release_cuda_memory()
                    limit = max(1, len(b) // 2)
                    batches = [part[i:i+limit] for part in [b, *batches]
                               for i in range(0, len(part), limit)]
                    print(f"  显存不足，剩余转写降至每批 {limit} 块", flush=True)
                    continue
                if len(result) != len(b):
                    # 批返回丢项时无法知道从哪一项起错位。只拆当前批，不复用可疑的部分结果。
                    if len(b) == 1:
                        raise RuntimeError("语音识别未返回该音频块的唯一结果")
                    batches[:0] = [[i] for i in b]
                    continue
                for i, (t, det_lang) in zip(b, result):
                    texts[i] = t
                    langs[i] = det_lang
                done += len(b)
                if gpu_mode or os.environ.get("ASR_MEMLOG"):
                    print(f"    本批 {len(b)} 块，耗时 {time.monotonic()-batch_start:.2f}s，"
                          f"最长音频 {max(chunks[i].dur for i in b):.1f}s，最长转写 {max(len(t) for t, _ in result)} 字")
                # 客户端用整行匹配提取进度，诊断信息必须另起一行。
                print(f"  转写 {done}/{len(idx)} 块", flush=True)

        from contextlib import nullcontext
        decoding = nullcontext()
        if (gpu_mode and inference is not None and sys.platform == "win32"
                and self._total_gib and self._total_gib >= 7.75 and eff_bs >= 12
                and os.getenv("L2T_ASR_CUDA_GRAPH", "1") == "1"):
            try:
                from asr_cuda_graph import accelerated
                decoding = accelerated(m)
            except ImportError:
                pass  # 兼容缺少新模块的旧版运行库。
        with decoding:
            run(order, lambda i: ctxs[i])
            echo = [i for i in order if echoes_context(texts[i], ctxs[i])]
            if echo:
                # 复述上下文的块不带上下文重转一次；还复述（不可能，但兜底）或转不出就丢掉
                echo_start = time.monotonic()
                run(echo, lambda i: "")
                for i in echo:
                    if echoes_context(texts[i], ctxs[i]):
                        texts[i] = ""
                print(f"[Qwen3-ASR] {len(echo)} 块复述了上下文，已去掉上下文重转 {time.monotonic()-echo_start:.1f}s", flush=True)
        self.last_echo_chunks = len(echo)
        m.max_new_tokens = TOKENS_MAX
        t_asr = time.time() - t0

        segments: list[Segment] = []
        aligner_obj = getattr(m, "forced_aligner", None)
        staged_loaded = False
        if aligner_obj is None and self.aligner_name and self.staged_aligner:
            # 先彻底释放 1.7B 转写模型显存，再单独加载 0.6B 对齐器，峰值显存直降 ~3.8 GiB
            self._model = None
            m = None
            _release_cuda_memory()
            aligner_obj = self._load_aligner()
            staged_loaded = True

        try:
            if aligner_obj is not None:
                tok = aligner_obj.aligner_processor
                # 按块时长排序 + 批量对齐（ForcedAligner 0.6B 非自回归单次 forward），
                # 减少长短块混批 padding 浪费；8G 显存卡默认限批 16 防 WDDM 换页。
                raw_align_bs = os.environ.get("ASR_ALIGN_BATCH", "").strip()
                try:
                    align_bs = int(raw_align_bs) if raw_align_bs else 0
                except ValueError:
                    align_bs = 0
                if align_bs <= 0:
                    total_gib = self._total_gib
                    align_bs = 16 if (total_gib is not None and total_gib <= 10.0) else max(eff_bs, 32)
                todo = sorted(
                    (i for i, t in enumerate(texts) if t.strip()),
                    key=lambda i: chunks[i].dur,
                )
                chunk_segs: dict[int, list[Segment]] = {}
                batches = [todo[j:j + align_bs] for j in range(0, len(todo), align_bs)]
                while batches:
                    idx = batches.pop(0)
                    batch_langs = [langs[i] for i in idx]
                    try:
                        aligned = list(aligner_obj.align(
                            audio=[wavs[i] for i in idx], text=[texts[i] for i in idx],
                            language=batch_langs))
                    except RuntimeError as exc:
                        if strict_bs or len(idx) == 1 or "cuda out of memory" not in str(exc).lower():
                            raise
                        aligned = None
                    if aligned is None:
                        _release_cuda_memory()
                        limit = max(1, len(idx) // 2)
                        batches = [part[j:j+limit] for part in [idx, *batches]
                                   for j in range(0, len(part), limit)]
                        continue
                    if len(aligned) != len(idx):
                        if len(idx) == 1:
                            # 保留有声段落原始时间和全文，不能把后一句的时间戳挪给这一句。
                            i = idx[0]
                            chunk_segs[i] = [Segment(start=chunks[i].start, end=chunks[i].end, text=texts[i].strip())]
                            print(f"  对齐未返回唯一结果，第 {i+1} 块沿用音频段边界", flush=True)
                        else:
                            batches[:0] = [[i] for i in idx]
                        continue
                    for i, al in zip(idx, aligned):
                        chunk_lang = langs[i]
                        chunk_segs[i] = sentences_with_times(
                            texts[i], al.items,
                            lambda s, _lg=chunk_lang: tok.encode_timestamp(s, _lg)[0],
                            chunks[i].start, chunks[i])
                for i in range(len(chunks)):
                    if i in chunk_segs:
                        segments.extend(chunk_segs[i])
            else:
                for c, t in zip(chunks, texts):
                    if t.strip():
                        segments.append(Segment(start=c.start, end=c.end, text=t.strip()))
        finally:
            if staged_loaded:
                aligner_obj = None
                _release_cuda_memory()
        print(f"[Qwen3-ASR] 转写 {t_asr:.0f}s，对齐 {time.time() - t0 - t_asr:.0f}s，"
              f"{len(segments)} 句")

        repair_boundaries(segments, duration)
        lang_counts: dict[str, int] = {}
        for i, t in enumerate(texts):
            if t.strip():
                lang_counts[langs[i]] = lang_counts.get(langs[i], 0) + len(t)
        dom_lang = max(lang_counts, key=lang_counts.get) if lang_counts else (req_lang or "Chinese")
        lang_code = _LANG_TO_CODE.get(dom_lang.lower(), dom_lang.lower())
        joiner = " " if lang_code == "en" else ""
        return Transcript(text=joiner.join(t.strip() for t in texts if t.strip()),
                          segments=segments, language=lang_code,
                          language_probability=1.0, duration=duration)


def to_dict(t: Transcript, meta: dict[str, Any]) -> dict[str, Any]:
    """与 asr_whisper 的 asr.json 同构，但**不写** avg_logprob 等 Whisper 专有字段——
    写 0 会让 ⑤ ingest 的置信度兜底误判（它只在字段存在时才判）。"""
    segs = []
    for s in t.segments:
        d = {"start": round(s.start, 3), "end": round(s.end, 3), "text": s.text.strip()}
        reason = s.suspect_reason()
        if reason.startswith("repeat"):
            d["suspect"] = reason
        segs.append(d)
    return {"text": t.text, "language": t.language, "language_probability": 1.0,
            "duration": round(t.duration, 3), "asr": meta, "segments": segs}


# ------------------------------------------------------------------ CLI
def _wait_for_capture():
    """允许先在 CPU 上切音频，直到采集进程释放显存才加载模型。"""
    sync = os.environ.get("JIXUE_ASR_OCR_BARRIER")
    if not sync:
        return
    path = Path(sync)
    deadline = time.monotonic() + 900
    while (path / "capture_pending").exists():
        if (path / "failed").exists() or time.monotonic() >= deadline:
            raise RuntimeError("板书采集未完成，停止加载语音模型")
        time.sleep(.1)
    if not path.is_dir() or (path / "failed").exists():
        raise RuntimeError("本次采集已停止")


def _prepare_context(args):
    sync = os.environ.get("JIXUE_ASR_OCR_BARRIER")
    if sync:
        path = Path(sync)
        deadline = time.monotonic() + 900
        while not (path / "ready").is_file():
            if not path.is_dir() or (path / "failed").exists() or time.monotonic() >= deadline:
                raise RuntimeError("首轮板书未就绪，停止本次转写")
            time.sleep(.1)
        if not args.ocr or not Path(args.ocr).is_file():
            raise RuntimeError("首轮板书文件缺失")
    terms: list[str] = []
    if args.hotwords_file:
        terms += load_terms(args.hotwords_file)
    if args.hotwords:
        terms += [w.strip() for w in args.hotwords.split(",") if w.strip()]
    terms = list(dict.fromkeys(terms))
    have_ocr = bool(args.ocr and Path(args.ocr).is_file())
    if have_ocr and args.no_terms_with_ocr:
        terms = []
    boards = ocr_boards(args.ocr) if have_ocr and args.ocr_scope == "local" else []
    if boards and not args.no_lecture_terms:
        # 本讲术语排在通用术语前面（build_context 按序拼、超长截尾）
        terms = list(dict.fromkeys(lecture_terms(args.ocr) + terms))
    if boards:
        focused = os.environ.get("L2T_GPU_ECONOMY") == "1" and os.environ.get("ASR_BACKEND") == "local"
        def context(c: Chunk) -> str:
            near = local_ocr_text(boards, c.start, c.end, focused=focused)
            out = build_context(terms, near, args.context)
            if focused and len(out) > 300 and terms:
                # 仅缩减追加的通用词表，不从词中间切断。
                main = build_context((), near, args.context)
                if len(main) <= 300:
                    stop = out.rfind("、", len(main), 301)
                    out = out[:stop] if stop > 0 else main
            return out
    else:
        context = build_context(terms, ocr_context(args.ocr) if have_ocr else "", args.context)

    return context, {"n_terms": len(terms),
                     "ocr_context": (args.ocr_scope if boards else "global") if have_ocr else None}


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Qwen3-ASR 中文讲课转写（带逐句时间戳）")
    ap.add_argument("audio", help="音频或视频文件")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--aligner", default=DEFAULT_ALIGNER,
                    help="强制对齐模型；传 none 只出块级时间戳（快，但对齐粗）")
    ap.add_argument("--language", default="auto",
                    help="语种（auto 自动检测中/英/日/韩，或显式传 Chinese / English 等）")
    ap.add_argument("--batch-size", type=int, default=8)
    ap.add_argument("--hotwords-file", help="术语表（一行一个或逗号分隔，自动去重）")
    ap.add_argument("--hotwords", help="逗号分隔的术语（与 run.sh 的 HOTWORDS 兼容）")
    ap.add_argument("--ocr", help="本讲板书 OCR（ocr.json），抽文字当上下文")
    ap.add_argument("--ocr-scope", choices=["local", "global"], default="local",
                    help="local=每块只给时间上附近的板（默认，短且贴题）；global=全讲板书")
    ap.add_argument("--no-lecture-terms", action="store_true",
                    help="不从本讲板书自动抽术语（默认抽 ~40 个，每块都带）")
    ap.add_argument("--no-terms-with-ocr", action="store_true",
                    help="有板书上下文时不再附通用术语表")
    ap.add_argument("--context", default="", help="额外上下文（课程名、主讲人等）")
    ap.add_argument("--no-normalize", action="store_true")
    ap.add_argument("--json", dest="json_out")
    ap.add_argument("--srt")
    ap.add_argument("--quiet", action="store_true", help="只输出纯文本")
    args = ap.parse_args(argv)

    aligner = None if str(args.aligner).lower() == "none" else args.aligner
    meta_ctx = {}

    def prepare():
        context, fields = _prepare_context(args)
        meta_ctx.update(fields)
        return context

    # __enter__ 会同步加载整个模型，抵消 transcribe 内部解码和加载的并发。
    asr = QwenASR(args.model, aligner, args.batch_size)
    try:
        t = asr.transcribe(args.audio, prepare_context=prepare, language=args.language,
                           normalize=not args.no_normalize)
    finally:
        asr.unload()

    if args.quiet:
        print(t.to_plain_text())
    else:
        for s in t.segments[:20]:
            print(f"[{s.start:8.2f} → {s.end:8.2f}] {s.text}")
        if len(t.segments) > 20:
            print(f"  … 共 {len(t.segments)} 句")

    meta = {"backend": "qwen3-asr", "model": args.model, "aligner": aligner,
            "context_chars_avg": round(getattr(asr, "last_context_chars", 0.0)),
            **meta_ctx}
    if args.json_out:
        Path(args.json_out).write_text(json.dumps(to_dict(t, meta), ensure_ascii=False, indent=2),
                                       encoding="utf-8")
        print(f"💾 JSON 已写入 {args.json_out}")
    if args.srt:
        Path(args.srt).write_text(t.to_srt(), encoding="utf-8")
        print(f"💾 字幕已写入 {args.srt}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
