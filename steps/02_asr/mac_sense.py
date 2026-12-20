"""Mac 离线中文转写。只读已验签组件，不调用网络或在本机编译扩展。"""
from pathlib import Path
import re
import time

import numpy as np

SR = 16000


def windows(audio):
    # 在 12–20 秒之间找最安静的 200 ms，避免等长硬切。
    pos = 0
    while pos < len(audio):
        end = min(len(audio), pos + 20 * SR)
        if end < len(audio):
            tail = audio[end - 8 * SR:end].reshape(-1, SR // 5)
            end -= 8 * SR
            end += int(np.argmin((tail ** 2).sum(axis=1))) * (SR // 5) + SR // 10
        yield pos, end
        pos = end


def correct(text):
    # 仅替换有学科限定的同音词，不全局替换“式”“含”等普通字。
    for wrong, right in (("感应电动式", "感应电动势"), ("棱次定律", "楞次定律"),
                         ("磁通梁", "磁通量"), ("勒沙特列原里", "勒沙特列原理"),
                         ("乐沙特列原理", "勒沙特列原理"), ("标准摩尔反应含的", "标准摩尔反应焓的")):
        text = text.replace(wrong, right)
    return text


def sentences(result, start, end):
    text = result.text.strip()
    stamps = result.timestamps
    tokens = result.tokens
    if not text:
        return []
    if (not stamps or len(stamps) != len(tokens)
            or any(not 0 <= x <= end-start+0.2 for x in stamps)
            or any(b < a for a, b in zip(stamps, stamps[1:]))):
        raise ValueError("本地识别时间戳异常")
    rows = []
    first = 0
    for i, token in enumerate(tokens):
        if i+1 < len(tokens) and not (re.search(r"[。？！!?]", token)
                                      or stamps[i+1] - stamps[i] > 0.85):
            continue
        part = "".join(tokens[first:i+1]).replace("▁", " ").strip()
        lo = start + stamps[first]
        hi = min(end, start + stamps[i] + 0.30)
        if i+1 < len(tokens):
            hi = min(hi, start + stamps[i+1])
        if part and hi > lo:
            rows.append((lo, hi, correct(part)))
        first = i+1
    if "".join(r[2] for r in rows).replace(" ", "") != correct(text).replace(" ", ""):
        # 子词解码可能改变空格、标点，保留整段原文而不猜测词边界。
        return [(start, end, correct(text))]
    return rows


def recognize(audio, folder, seconds=480):
    import sherpa_onnx
    folder = Path(folder)
    t0 = time.monotonic()
    rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(folder / "model.int8.onnx"), tokens=str(folder / "tokens.txt"),
        language="zh", num_threads=3, use_itn=True)
    rows = []
    missed = 0
    for idx, (a, b) in enumerate(windows(audio)):
        st = rec.create_stream()
        chunk = audio[a:b]
        st.accept_waveform(SR, chunk)
        rec.decode_stream(st)
        parts = sentences(st.result, a / SR, b / SR)
        if not parts and np.mean(chunk ** 2) > 1e-5:
            missed += b-a
        rows.extend(parts)
        elapsed = time.monotonic()-t0
        if elapsed > seconds or (elapsed > 35 and elapsed * len(audio) / b > seconds * 1.3):
            raise TimeoutError("本地转写速度不足")
        if idx % 15 == 0:
            print(f"本地 SenseVoice 已转写 {b/SR:.0f}/{len(audio)/SR:.0f} 秒", flush=True)
    if (not rows or missed > len(audio)*0.12
            or sum(len(r[2]) for r in rows) < len(audio)/SR*0.35):
        raise ValueError("本地转写覆盖不足")
    return rows
