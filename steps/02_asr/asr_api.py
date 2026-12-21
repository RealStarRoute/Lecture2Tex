#!/usr/bin/env python3
"""asr_api.py —— 无显卡用户专用的云端 ASR 转写模块（兼容 asr_qwen.py CLI 与输出格式）。

流程：
1. 音频解码为 16 kHz 单声道 float32（优先 PyAV，缺失时自动回退本地 ffmpeg）。
2. 复用内置离线 Silero VAD 切分语音段，合并为 ≤ 12s 的音频分片（自动跳过静音）。
3. 并发调用云端 ASR 接口（默认走托管网关 `https://10.129.246.27/api/asr/v1/chat/completions`，
   复用 `gateway_access` 的 `X-L2T-Session` 与 `l2t-edge.pem`；也支持 `ASR_API_BASE_URL` + `ASR_API_KEY` 直连）。
4. 按中英文句末标点切分句子并结合语音能量与停顿估算句界，输出与 `asr_qwen.py` 完全同构的
   `asr.json` 与 `.srt`，下游 ③/⑤/⑥/⑦ 零改动无缝衔接。
"""
from __future__ import annotations

import argparse
import base64
from concurrent.futures import ThreadPoolExecutor, as_completed
import io
import json
import os
from pathlib import Path
import re
import shutil
import ssl
import subprocess
import sys
import time
from typing import Any
import urllib.error
import urllib.request
import wave

import numpy as np

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
for _p in (str(HERE), str(ROOT)):
    if _p not in sys.path:
        sys.path.insert(0, _p)

import gateway_access  # noqa: E402
from asr_common import Segment, Transcript, _normalize_loudness  # noqa: E402
from asr_audio import (  # noqa: E402
    VadOptions,
    decode_audio as _pyav_decode_audio,
    get_speech_timestamps as _bundled_speech_timestamps,
    sanitize_no_proxy,
)

sanitize_no_proxy()

SR = 16000
CHUNK_MAX_S = 12.0
MERGE_GAP_S = 0.15
VAD_PAD_MS = 300
CONTEXT_MAX_CHARS = 1500
DEFAULT_API_MODEL = "qwen3-asr-flash"

_SENT_END = re.compile(r"(?<=[。！？；!?;])|(?<=\.)\s+")
_SOFT_BREAK = re.compile(r"(?<=[，,、：:])")
_SOFT_MAX_CHARS = 42


def _find_ffmpeg() -> str:
    exe = "ffmpeg.exe" if os.name == "nt" else "ffmpeg"
    for cand in (
        os.environ.get("LECTURE_FFMPEG", "").strip(),
        str(ROOT / "tools" / "bin" / exe),
        str(ROOT / "client" / "bin" / exe),
        shutil.which("ffmpeg") or "",
    ):
        if cand and Path(cand).is_file():
            return cand
    return "ffmpeg"


def _mac_filetrans_audio(media_path: Path) -> tuple[float, bytes]:
    """一次解码。一路保留原 MP3 编码参数，一路流式计算精确采样数。"""
    import tempfile
    with tempfile.TemporaryFile() as encoded:
        fd = encoded.fileno()
        cmd = [_find_ffmpeg(), "-loglevel", "error", "-i", str(media_path),
               "-vn", "-ac", "1", "-ar", "16000", "-b:a", "64k", "-f", "mp3", f"pipe:{fd}",
               "-vn", "-ac", "1", "-ar", "16000", "-f", "s16le", "pipe:1"]
        with subprocess.Popen(cmd, pass_fds=(fd,), stdout=subprocess.PIPE) as proc:
            size = 0
            while chunk := proc.stdout.read(262144):
                size += len(chunk)
            if proc.wait() or not size or not encoded.tell():
                raise RuntimeError("未能提取完整音轨")
        encoded.seek(0)
        return size / (2 * SR), encoded.read()


def decode_audio_16k(path: Path) -> np.ndarray:
    """解码音视频为 16 kHz float32 单声道数组，优先 PyAV，失败时回退 ffmpeg。"""
    try:
        return np.asarray(_pyav_decode_audio(str(path), sampling_rate=SR), dtype=np.float32)
    except Exception:
        pass
    ff = _find_ffmpeg()
    kw: dict[str, Any] = {"capture_output": True, "timeout": 300}
    if os.name == "nt":
        kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
    proc = subprocess.run(
        [ff, "-hide_banner", "-loglevel", "error", "-i", str(path),
         "-ar", str(SR), "-ac", "1", "-f", "s16le", "pipe:1"],
        **kw,
    )
    if proc.returncode != 0 or not proc.stdout:
        err = (proc.stderr or b"").decode("utf-8", errors="replace")[-300:]
        raise RuntimeError(f"ffmpeg 解码音频失败：{err}")
    pcm = np.frombuffer(proc.stdout, dtype=np.int16)
    return pcm.astype(np.float32) / 32768.0


def build_speech_chunks(audio: np.ndarray) -> list[tuple[int, int]]:
    """用内置 Silero VAD 切分并合并为 ≤ CHUNK_MAX_S 的语音块；若无 VAD 依赖则按固定时长切块。"""
    n = len(audio)
    if n == 0:
        return []
    spans: list[dict[str, int]] = []
    try:
        opts = VadOptions(
            threshold=0.45,
            max_speech_duration_s=CHUNK_MAX_S,
            min_speech_duration_ms=250,
            min_silence_duration_ms=400,
            speech_pad_ms=VAD_PAD_MS,
        )
        spans = _bundled_speech_timestamps(audio, opts, sampling_rate=SR)
    except Exception:
        spans = []

    max_samp = int(CHUNK_MAX_S * SR)
    gap_samp = int(MERGE_GAP_S * SR)

    if not spans:
        # 无语音或缺少 onnxruntime 时按固定 12s 滑窗兜底
        return [(i, min(n, i + max_samp)) for i in range(0, n, max_samp)]

    chunks: list[tuple[int, int]] = []
    cur_s = int(spans[0]["start"])
    cur_e = int(spans[0]["end"])
    for sp in spans[1:]:
        s, e = int(sp["start"]), int(sp["end"])
        if (s - cur_e) <= gap_samp and (e - cur_s) <= max_samp:
            cur_e = max(cur_e, e)
        else:
            chunks.append((cur_s, cur_e))
            cur_s, cur_e = s, e
    chunks.append((cur_s, cur_e))

    # 切分超长单块
    out: list[tuple[int, int]] = []
    for s, e in chunks:
        while (e - s) > max_samp:
            out.append((s, s + max_samp))
            s += max_samp
        if e - s >= int(0.2 * SR):
            out.append((s, e))
    return out


def _float_to_wav_bytes(samples: np.ndarray) -> bytes:
    clipped = np.clip(samples, -1.0, 1.0)
    pcm = (clipped * 32767.0).astype(np.int16)
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(SR)
        wf.writeframes(pcm.tobytes())
    return buf.getvalue()


def _load_context(ocr_path: str, hotwords_file: str, extra_context: str) -> str:
    parts: list[str] = []
    if extra_context.strip():
        parts.append(extra_context.strip())
    if ocr_path and Path(ocr_path).is_file():
        try:
            doc = json.loads(Path(ocr_path).read_text(encoding="utf-8"))
            boards = doc.get("boards") if isinstance(doc, dict) else []
            texts = []
            for b in boards or []:
                t = (b.get("text") or b.get("ocr_text") or "").strip()
                if t:
                    texts.append(t)
            if texts:
                parts.append(" ".join(texts))
        except Exception:
            pass
    if hotwords_file and Path(hotwords_file).is_file():
        try:
            words = [
                ln.strip() for ln in Path(hotwords_file).read_text(encoding="utf-8").splitlines()
                if ln.strip() and not ln.strip().startswith("#")
            ]
            if words:
                parts.append(" ".join(words))
        except Exception:
            pass
    joined = "\n".join(parts).strip()
    return joined[:CONTEXT_MAX_CHARS]


def _resolve_asr_endpoint() -> tuple[str, str, str]:
    """返回 (completions_url, model, api_key)。

    - 显式设置了 `ASR_API_BASE_URL` + `ASR_API_KEY` 时直连；
    - 否则默认走托管网关 `https://10.129.246.27/api/asr/v1/chat/completions`（自动携带 X-L2T-Session）。
    """
    direct_base = os.environ.get("ASR_API_BASE_URL", "").strip().rstrip("/")
    direct_key = os.environ.get("ASR_API_KEY", "").strip()
    model = os.environ.get("ASR_API_MODEL", DEFAULT_API_MODEL).strip() or DEFAULT_API_MODEL
    if direct_base and direct_key:
        url = direct_base if direct_base.endswith("/chat/completions") else f"{direct_base}/chat/completions"
        return url, model, direct_key
    gw = os.environ.get("L2T_GATEWAY_URL", "").strip().rstrip("/") or "https://10.129.246.27"
    return f"{gw}/api/asr/v1/chat/completions", model, ""


def _call_asr_chunk(
    wav_bytes: bytes,
    *,
    url: str,
    model: str,
    api_key: str,
    context: str,
    retries: int = 3,
) -> tuple[str, dict[str, Any]]:
    b64 = base64.b64encode(wav_bytes).decode("ascii")
    messages: list[dict[str, Any]] = []
    if context:
        messages.append({"role": "system", "content": [{"type": "text", "text": context}]})
    messages.append({
        "role": "user",
        "content": [{"type": "input_audio", "input_audio": {"data": f"data:audio/wav;base64,{b64}", "format": "wav"}}],
    })
    payload = {
        "model": model,
        "messages": messages,
        "extra_body": {"asr_options": {"enable_itn": False}},
    }
    raw = json.dumps(payload, ensure_ascii=False).encode("utf-8")

    last_err: Exception | None = None
    for attempt in range(retries):
        try:
            headers = {"Content-Type": "application/json", "Content-Length": str(len(raw))}
            if api_key:
                headers["Authorization"] = f"Bearer {api_key}"
                req = urllib.request.Request(url, data=raw, method="POST", headers=headers)
                ctx = ssl.create_default_context() if url.startswith("https://") else None
                opener = urllib.request.build_opener(
                    urllib.request.ProxyHandler({}),
                    gateway_access.NoRedirect(),
                    *([urllib.request.HTTPSHandler(context=ctx)] if ctx else []),
                )
                with opener.open(req, timeout=60) as resp:
                    doc = json.loads(resp.read().decode("utf-8"))
            else:
                req = urllib.request.Request(url, data=raw, method="POST", headers=headers)
                with gateway_access.open_request(req, timeout=60) as resp:
                    doc = json.loads(resp.read().decode("utf-8"))
            usage = doc.get("usage") or {}
            if isinstance(usage, dict):
                from client.app import usage as meter
                record = dict(base_url=url, model=model, usage=usage, stage="2/7 云端语音转写",
                              job=os.getenv("LECTURE_API_JOB", ""), created_at=time.time())
                if os.getenv("LECTURE_API_USAGE_LOG"):
                    with open(os.environ["LECTURE_API_USAGE_LOG"], "a", encoding="utf8") as log:
                        log.write(json.dumps(record) + "\n")
                elif os.getenv("LECTURE_USAGE_SKIP_SQLITE") != "1":
                    meter.record(**record)
            choices = doc.get("choices") or []
            if not choices or choices[0].get("finish_reason") in ("length", "content_filter"):
                raise ValueError("云端未返回完整转写")
            msg = (choices[0].get("message") or {}) if choices else {}
            content = msg.get("content") or ""
            if isinstance(content, list):
                content = "".join(str(p.get("text") or "") for p in content if isinstance(p, dict))
            if not isinstance(content, str) or not content.strip():
                raise ValueError("云端转写为空")
            return content.strip(), usage
        except urllib.error.HTTPError as exc:
            detail = exc.read().decode("utf-8", errors="replace")[:260]
            last_err = RuntimeError(f"HTTP {exc.code}: {detail}")
            if exc.code in (400, 401, 403, 413):
                raise last_err from exc
        except Exception as exc:
            last_err = exc
        time.sleep(min(8.0, 1.5 * (2 ** attempt)))
    raise RuntimeError(f"云端 ASR 分片转写失败：{last_err}")


def _split_sentences(text: str) -> list[str]:
    text = (text or "").strip()
    if not text:
        return []
    rough = [s.strip() for s in _SENT_END.split(text) if s.strip()]
    out: list[str] = []
    for sent in rough:
        if len(sent) <= _SOFT_MAX_CHARS:
            out.append(sent)
            continue
        cur = ""
        for piece in _SOFT_BREAK.split(sent):
            if cur and len(cur) + len(piece) > _SOFT_MAX_CHARS:
                out.append(cur.strip())
                cur = piece
            else:
                cur += piece
        if cur.strip():
            out.append(cur.strip())
    return out


def _chunk_to_segments(text: str, t_start: float, t_end: float,
                       samples: np.ndarray | None = None) -> list[Segment]:
    sents = _split_sentences(text)
    if not sents:
        return []
    dur = max(0.05, t_end - t_start)
    weights = [max(1, len(re.sub(r"\s+", "", s))) for s in sents]
    total_w = float(sum(weights))
    # 以 20ms 窗口估计有效发声时间。多句时优先落在相邻短停顿，不能当作模型强制对齐。
    frame = SR // 50
    active = None
    if samples is not None and len(sents) > 1 and len(samples) >= 10 * frame:
        frames = samples[:len(samples)//frame*frame].reshape(-1, frame)
        rms = np.sqrt(np.mean(np.square(frames), axis=1))
        audible = rms > max(0.001, np.percentile(rms, 90) * 0.08)
        if audible.sum() >= len(sents) * 3:
            active = np.flatnonzero(audible)
    consumed = 0
    segs: list[Segment] = []
    cursor = t_start
    for idx, (s, w) in enumerate(zip(sents, weights)):
        consumed += w
        seg_end = t_end
        if idx + 1 < len(sents):
            fraction = consumed / total_w
            offset = dur * fraction
            if active is not None:
                i = min(len(active)-1, int(len(active)*fraction))
                offset = active[i] / 50
                gaps = np.flatnonzero(np.diff(active) >= 6)
                if len(gaps):
                    k = min(gaps, key=lambda j: abs(j-i))
                    single_pause = len(sents) == 2 and len(gaps) == 1 and active[k+1]-active[k] >= 16
                    if single_pause or abs(k-i) <= min(30, len(active)*0.12):
                        offset = (active[k]+active[k+1]+1)/100
            reserve = min(0.05, dur / (2*len(sents)))
            seg_end = round(max(cursor+reserve, min(t_end-reserve*(len(sents)-idx-1),
                                                    t_start+offset)), 3)
        segs.append(Segment(start=round(cursor, 3), end=round(seg_end, 3), text=s))
        cursor = seg_end
    return segs


def _format_srt_ts(sec: float) -> str:
    ms = int(round(max(0.0, sec) * 1000))
    h, rem = divmod(ms, 3600000)
    m, rem = divmod(rem, 60000)
    s, ms = divmod(rem, 1000)
    return f"{h:02d}:{m:02d}:{s:02d},{ms:03d}"


def _write_srt(segments: list[Segment], out_path: Path) -> None:
    lines: list[str] = []
    for idx, seg in enumerate(segments, 1):
        lines.append(str(idx))
        lines.append(f"{_format_srt_ts(seg.start)} --> {_format_srt_ts(seg.end)}")
        lines.append(seg.text.strip())
        lines.append("")
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text("\n".join(lines), encoding="utf-8")


def transcribe_file(
    media_path: Path,
    *,
    json_out: Path | None = None,
    srt_out: Path | None = None,
    ocr_path: str = "",
    hotwords_file: str = "",
    context: str = "",
    language: str = "auto",
    workers: int = 4,
) -> Transcript:
    t0 = time.monotonic()
    local = os.getenv("JIXUE_SENSE_DIR") if sys.platform == "darwin" else None
    rows = None
    if local:
        try:
            from mac_sense import recognize as offline
            print("本地 SenseVoiceSmall · 提取音轨与句级时间戳", flush=True)
            if os.getenv("JIXUE_MAC_AUDIO_STREAM") == "1":
                from mac_sense import recognize_file
                try:
                    rows, duration = recognize_file(media_path, local, _find_ffmpeg())
                except OSError:
                    print("流式读取音轨失败，重试本地解码", flush=True)
            if rows is None:
                samples = decode_audio_16k(media_path)
                duration = len(samples) / SR
                rows = offline(samples, local)
        except Exception as exc:
            print(f"本地转写不可用（{type(exc).__name__}），切换 Filetrans", flush=True)
        finally:
            samples = None
    if rows:
        segments = [Segment(start=a, end=b, text=t) for a, b, t in rows]
    elif os.environ.get("ASR_MODE", "filetrans" if os.environ.get("L2T_GATEWAY_URL") and not os.environ.get("ASR_API_KEY") else "chunk") == "filetrans":
        from filetrans import recognize, gateway
        print("Filetrans · 正在提取音轨并请求句级时间戳", flush=True)
        audio = None
        if sys.platform == "darwin" and os.getenv("JIXUE_MAC_AUDIO_STREAM") == "1":
            try:
                audio = _mac_filetrans_audio(media_path)
            except (OSError, RuntimeError, ValueError):
                print("流式提取不可用，回退标准音轨提取", flush=True)
        if audio is not None:
            duration, mp3 = audio
            del audio
        else:
            duration = len(decode_audio_16k(media_path)) / SR
            mp3 = subprocess.check_output([_find_ffmpeg(), "-loglevel", "error", "-i", str(media_path),
                                           "-vn", "-ac", "1", "-ar", "16000", "-b:a", "64k", "-f", "mp3", "-"])
        result = recognize(mp3, gateway)
        segments = []
        for row in result["sentences"]:
            start, end = row["begin_time"]/1000, row["end_time"]/1000
            if start == end and row["text"].strip(" 。！？,.!?") in ("", "嗯", "啊", "呃"):
                continue
            if start == end and 0 <= start < duration and 0 < len(row["text"].strip()) <= 6:
                # 短应答有时只给时间点。保留原始记录，字幕使用最小毫秒刻度。
                end = start + 0.001
                print(f"Filetrans 短应答时间点 {start:.3f}s，按 1ms 标记")
            if not (0 <= start < end <= duration+1) or (segments and start < segments[-1].start):
                raise ValueError("Filetrans 时间戳异常")
            if row["text"].strip():
                # Filetrans 偶尔返回重叠的句尾。保留下句真实起点，不改原始响应。
                if segments and start < segments[-1].end:
                    prev = segments[-1]
                    if start == prev.start:
                        segments[-1] = Segment(start=start, end=max(prev.end, end),
                                               text=prev.text + " " + row["text"].strip())
                        continue
                    segments[-1] = Segment(start=prev.start, end=start, text=prev.text)
                segments.append(Segment(start=start, end=end, text=row["text"].strip()))
        if json_out and segments:
            json_out.parent.mkdir(parents=True, exist_ok=True)
            json_out.with_suffix(".filetrans.json").write_text(json.dumps(result, ensure_ascii=False), encoding="utf8")
        print("Filetrans", result["usage"], flush=True)
    else:
        url, model, api_key = _resolve_asr_endpoint()
        mode_tag = "直连" if api_key else "托管网关"
        print(f"[Cloud-ASR] 解码音频：{media_path.name}（模式={mode_tag}，模型={model}）", flush=True)

        audio = decode_audio_16k(media_path)
        duration = len(audio) / float(SR)
        chunks = build_speech_chunks(audio)
        spans = [{"start": s, "end": e} for s, e in chunks]
        audio, gain_db = _normalize_loudness(audio, speech_spans=spans)
        print(f"[Cloud-ASR] 时长 {duration:.1f}s，VAD 切分 {len(chunks)} 段（增益 {gain_db:+.1f} dB），并发 {workers}", flush=True)

        ctx_text = _load_context(ocr_path, hotwords_file, context)
        results: dict[int, tuple[float, float, str]] = {}
        done_cnt = 0

        def _run_one(idx: int, s: int, e: int) -> tuple[int, float, float, str]:
            wav = _float_to_wav_bytes(audio[s:e])
            txt, _ = _call_asr_chunk(wav, url=url, model=model, api_key=api_key, context=ctx_text)
            if not txt.strip():
                raise ValueError(f"语音片段 {idx+1} 无转写结果")
            return idx, s / float(SR), e / float(SR), txt

        with ThreadPoolExecutor(max_workers=max(1, int(workers))) as pool:
            futs = [pool.submit(_run_one, idx, s, e) for idx, (s, e) in enumerate(chunks)]
            for fut in as_completed(futs):
                idx, ts, te, txt = fut.result()
                results[idx] = (ts, te, txt)
                done_cnt += 1
                if done_cnt == len(chunks) or done_cnt % max(1, min(10, len(chunks))) == 0:
                    print(f"[Cloud-ASR] {done_cnt}/{len(chunks)} 段完成（耗时 {time.monotonic() - t0:.1f}s）", flush=True)

        segments: list[Segment] = []
        for idx in range(len(chunks)):
            ts, te, txt = results[idx]
            first, last = chunks[idx]
            segments.extend(_chunk_to_segments(txt, ts, te, audio[first:last]))

    if not segments:
        raise RuntimeError("没有识别出语音，未写入转写缓存")
    lang_out = "zh" if language in ("", "auto", "Chinese", "zh-cn") else language
    tr = Transcript(
        text="\n".join(s.text for s in segments),
        segments=segments,
        language=lang_out,
        language_probability=1.0,
        duration=duration,
    )

    if json_out is not None:
        json_out.parent.mkdir(parents=True, exist_ok=True)
        tmp = json_out.with_suffix(".json.tmp")
        payload = tr.to_dict()
        if rows:
            payload["asr"] = {"model": "sensevoice-small-int8"}
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(json_out)
        print(f"💾 已写入 {json_out}（{len(segments)} 句，耗时 {time.monotonic() - t0:.1f}s）", flush=True)
    if srt_out is not None:
        _write_srt(segments, srt_out)
    return tr


def main() -> int:
    ap = argparse.ArgumentParser(description="Lecture2Tex 第②步云端 ASR（无显卡自动模式）")
    ap.add_argument("media", help="音视频文件路径")
    ap.add_argument("--json", dest="json_out", default="", help="输出 asr.json 路径")
    ap.add_argument("--srt", dest="srt_out", default="", help="输出 .srt 路径")
    ap.add_argument("--ocr", default="", help="可选板书 OCR JSON（提取术语上下文）")
    ap.add_argument("--hotwords-file", default="", help="热词文件")
    ap.add_argument("--context", default="", help="附加领域上下文")
    ap.add_argument("--language", default="auto", help="语种（默认 auto）")
    ap.add_argument("--batch-size", type=int, default=4, help="兼容参数（映射为并发数上限）")
    ap.add_argument("--workers", type=int, default=4, help="并发请求数（默认 4）")
    args = ap.parse_args()

    workers = max(1, min(6, int(args.workers or 4)))
    transcribe_file(
        Path(args.media),
        json_out=Path(args.json_out) if args.json_out else None,
        srt_out=Path(args.srt_out) if args.srt_out else None,
        ocr_path=args.ocr,
        hotwords_file=args.hotwords_file,
        context=args.context,
        language=args.language,
        workers=workers,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
