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
    解码 16k → 响度归一（复用 asr_whisper）→ silero VAD 切语音段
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
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

sys.path.insert(0, str(Path(__file__).resolve().parent))
from asr_whisper import Segment, Transcript, _normalize_loudness  # noqa: E402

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

_SENT_END = re.compile(r"(?<=[。！？；!?;])")
_SOFT_BREAK = re.compile(r"(?<=[，,、：:])")
#: 超过这个长度的句子再按逗号切——⑤ 按句对齐板书，句子太长对齐就粗。
SENT_MAX_CHARS = 40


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


def local_ocr_text(boards: Sequence[BoardText], t0: float, t1: float) -> str:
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


# ------------------------------------------------------------------ 切块
@dataclass
class Chunk:
    start: float  # 秒
    end: float

    @property
    def dur(self) -> float:
        return self.end - self.start


def speech_chunks(audio: Any) -> list[Chunk]:
    """VAD 找语音段，再合并成 ≤CHUNK_MAX_S 的块；超长的单段在最静处硬切。"""
    from faster_whisper.vad import VadOptions, get_speech_timestamps

    spans = get_speech_timestamps(
        audio, VadOptions(speech_pad_ms=VAD_PAD_MS, min_silence_duration_ms=500)
    )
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


# ------------------------------------------------------------------ 主类
class QwenASR:
    """Qwen3-ASR + ForcedAligner 的封装，接口对齐 WhisperASR（load/transcribe/unload）。"""

    def __init__(self, model: str = DEFAULT_MODEL, aligner: str | None = DEFAULT_ALIGNER,
                 batch_size: int = 8, device: str = "cuda:0") -> None:
        self.model_name = model
        self.aligner_name = aligner
        self.batch_size = batch_size
        self.device = device
        self._model = None

    def load(self) -> "QwenASR":
        if self._model is not None:
            return self
        import torch
        from qwen_asr import Qwen3ASRModel

        kw = dict(dtype=torch.bfloat16, device_map=self.device)
        self._model = Qwen3ASRModel.from_pretrained(
            _local_or_repo(self.model_name),
            forced_aligner=_local_or_repo(self.aligner_name),
            forced_aligner_kwargs=kw if self.aligner_name else None,
            max_inference_batch_size=self.batch_size,
            max_new_tokens=384,
            **kw,
        )
        print(f"[Qwen3-ASR] 模型={self.model_name} 对齐器={self.aligner_name} 设备={self.device}")
        return self

    def unload(self) -> None:
        import gc

        self._model = None
        gc.collect()
        try:
            import torch

            torch.cuda.empty_cache()
        except Exception:
            pass

    def __enter__(self) -> "QwenASR":
        return self.load()

    def __exit__(self, *exc: Any) -> None:
        self.unload()

    def transcribe(self, path: str | Path, context: "str | Callable[[Chunk], str]" = "",
                   language: str = "Chinese", normalize: bool = True) -> Transcript:
        """``context`` 可以是一段固定文字，也可以是「块 → 文字」的函数（按时间给局部板书）。"""
        from faster_whisper.audio import decode_audio

        self.load()
        m = self._model
        audio = decode_audio(str(path), sampling_rate=SR)
        duration = len(audio) / SR
        if normalize:
            audio, gain = _normalize_loudness(audio)
            print(f"[Qwen3-ASR] 响度归一 {gain:+.1f} dB")

        chunks = speech_chunks(audio)
        speech = sum(c.dur for c in chunks)
        ctxs = [context(c) for c in chunks] if callable(context) else [context] * len(chunks)
        avg = sum(map(len, ctxs)) / max(1, len(ctxs))
        print(f"[Qwen3-ASR] 时长 {duration:.0f}s，语音 {speech:.0f}s，{len(chunks)} 块；"
              f"上下文平均 {avg:.0f} 字")
        self.last_context_chars = avg

        wavs = [(audio[int(c.start * SR):int(c.end * SR)], SR) for c in chunks]
        t0 = time.time()
        texts: list[str] = []
        for i in range(0, len(wavs), self.batch_size):
            res = m.transcribe(audio=wavs[i:i + self.batch_size],
                               context=ctxs[i:i + self.batch_size], language=language)
            texts.extend(r.text for r in res)
            print(f"  转写 {min(i + self.batch_size, len(wavs))}/{len(wavs)} 块", flush=True)
        t_asr = time.time() - t0

        segments: list[Segment] = []
        if m.forced_aligner is not None:
            tok = m.forced_aligner.aligner_processor
            todo = [i for i, t in enumerate(texts) if t.strip()]
            for j in range(0, len(todo), self.batch_size):
                idx = todo[j:j + self.batch_size]
                aligned = m.forced_aligner.align(
                    audio=[wavs[i] for i in idx], text=[texts[i] for i in idx],
                    language=language)
                for i, al in zip(idx, aligned):
                    segments.extend(sentences_with_times(
                        texts[i], al.items,
                        lambda s: tok.encode_timestamp(s, language)[0],
                        chunks[i].start, chunks[i]))
        else:
            for c, t in zip(chunks, texts):
                if t.strip():
                    segments.append(Segment(start=c.start, end=c.end, text=t.strip()))
        print(f"[Qwen3-ASR] 转写 {t_asr:.0f}s，对齐 {time.time() - t0 - t_asr:.0f}s，"
              f"{len(segments)} 句")

        return Transcript(text="".join(texts), segments=segments, language="zh",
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
def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Qwen3-ASR 中文讲课转写（带逐句时间戳）")
    ap.add_argument("audio", help="音频或视频文件")
    ap.add_argument("--model", default=DEFAULT_MODEL)
    ap.add_argument("--aligner", default=DEFAULT_ALIGNER,
                    help="强制对齐模型；传 none 只出块级时间戳（快，但对齐粗）")
    ap.add_argument("--language", default="Chinese")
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
        def context(c: Chunk) -> str:
            return build_context(terms, local_ocr_text(boards, c.start, c.end), args.context)
    else:
        context = build_context(terms, ocr_context(args.ocr) if have_ocr else "", args.context)

    aligner = None if str(args.aligner).lower() == "none" else args.aligner
    with QwenASR(args.model, aligner, args.batch_size) as asr:
        t = asr.transcribe(args.audio, context=context, language=args.language,
                           normalize=not args.no_normalize)

    if args.quiet:
        print(t.to_plain_text())
    else:
        for s in t.segments[:20]:
            print(f"[{s.start:8.2f} → {s.end:8.2f}] {s.text}")
        if len(t.segments) > 20:
            print(f"  … 共 {len(t.segments)} 句")

    meta = {"backend": "qwen3-asr", "model": args.model, "aligner": aligner,
            "context_chars_avg": round(getattr(asr, "last_context_chars", 0.0)),
            "n_terms": len(terms),
            "ocr_context": (args.ocr_scope if boards else "global") if have_ocr else None}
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
