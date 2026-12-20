"""Mac 离线中文转写。只读已验签组件，不调用网络或在本机编译扩展。"""
from pathlib import Path
import platform
import re
from collections import Counter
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
                         ("卡洛循环", "卡诺循环"), ("卡罗循环", "卡诺循环"),
                         ("卡洛热机", "卡诺热机"), ("卡罗热机", "卡诺热机"),
                         ("等商过程", "等熵过程"), ("摩尔热熔", "摩尔热容"),
                         ("定容热熔", "定容热容"), ("定压热熔", "定压热容"),
                         ("磁通梁", "磁通量"), ("棱子定律", "楞次定律"),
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


def usable_text(text):
    return bool(re.search(r"\w", text))


def align_terms(ocr, transcript):
    """并行 OCR 完成后用已印证的完整术语修正本地转写，保留分句和原时间轴。"""
    pages = [row.get("text", "") for row in ocr.get("lines", []) if row.get("keep", True)]
    segments = transcript.get("segments", [])
    if not pages or not segments or transcript.get("asr", {}).get("model") != "sensevoice-small-int8":
        return 0
    replacements = {
        "中直定理": "中值定理", "微分中指定理": "微分中值定理",
        "泰勒公示": "泰勒公式", "麦克劳林公示": "麦克劳林公式",
        "偏倒数": "偏导数", "二阶倒数": "二阶导数", "极限存再": "极限存在",
        "可逆绝对过程": "可逆绝热过程", "定容热熔": "定容热容",
        "摩尔反应含": "摩尔反应焓", "平衡常熟": "平衡常数",
    }
    rules = {a: b for a, b in replacements.items()
             if sum(b in page for page in pages) >= 2 and not any(a in page for page in pages)}
    if (sum("熵" in page for page in pages) >= 6
            and any("热力学" in page or "熵增" in page for page in pages)):
        # 热温商、两数之商、商品、商店等均可能为正确原文。
        for term in ("混合熵", "信息熵", "熵变", "熵增加", "熵减小", "熵值", "熵增原理",
                     "熵补偿", "熵达到", "熵是增加", "熵将趋于", "熵可能达到"):
            if any(term in page for page in pages):
                rules[term.replace("熵", "商")] = term
        if sum("熵增" in page for page in pages) >= 3:
            rules.update({"商争原理":"熵增原理", "商针原理":"熵增原理"})
    changed = 0
    for row in segments:
        before = row["text"]
        after = before
        for wrong, right in rules.items():
            after = after.replace(wrong, right)
        if after != before:
            row["text"] = after
            changed += 1
    if changed:
        transcript["text"] = "\n".join(row["text"] for row in segments)
        transcript["asr"]["aligned_segments"] = changed
    return changed


def save_aligned(transcript, path, subtitles):
    import json
    from asr_api import _write_srt, Segment

    temp_json = path.with_suffix(".align.tmp")
    temp_srt = subtitles.with_suffix(".align-srt.tmp")
    try:
        temp_json.write_text(json.dumps(transcript, ensure_ascii=False, indent=2), encoding="utf8")
        _write_srt([Segment(row["start"], row["end"], row["text"])
                    for row in transcript["segments"]], temp_srt)
        temp_json.replace(path)
        temp_srt.replace(subtitles)
    finally:
        temp_json.unlink(missing_ok=True)
        temp_srt.unlink(missing_ok=True)


def weak_vocabulary(ocr, transcript):
    """跨板重复出现的三字短语是否在语音中系统性缺失。少量板书不作判断。"""
    counts = Counter()
    entropy_pages = 0
    for line in ocr.get("lines", []):
        # 举报/版权水印不属于老师要念的词。只滤掉声明，保留同页的公式和正文。
        text = re.sub(r"课堂教学视频受知识产权保护.{0,50}?追究法律责任", "", line.get("text", ""))
        entropy_pages += int("熵" in text)
        counts.update(set(re.findall(r"(?=([\u4e00-\u9fff]{3}))", text)))
    # 三字词覆盖率无法反映单字核心概念被同音字大量替代的情况。
    if entropy_pages >= 6:
        unclear = re.sub(r"热温商|两数之商|商店|商品|商业|商标|商人|商家|商场", "", transcript).count("商")
        if unclear > max(10, 3 * transcript.count("熵")) or (unclear > 30 and unclear > transcript.count("熵")):
            return True
    terms = [k for k, n in counts.items() if n >= 4]
    return len(terms) >= 25 and sum(transcript.count(k) < 2 for k in terms) >= len(terms)*.60


def recognize(audio, folder, seconds=480):
    import sherpa_onnx
    folder = Path(folder)
    t0 = time.monotonic()
    rec = sherpa_onnx.OfflineRecognizer.from_sense_voice(
        model=str(folder / "model.int8.onnx"), tokens=str(folder / "tokens.txt"),
        language="zh", num_threads=4 if platform.machine() == "arm64" else 3, use_itn=True)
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
        rows.extend(part for part in parts if usable_text(part[2]))
        elapsed = time.monotonic()-t0
        if elapsed > seconds or (elapsed > 35 and elapsed * len(audio) / b > seconds * 1.3):
            raise TimeoutError("本地转写速度不足")
        if idx % 15 == 0:
            print(f"本地 SenseVoice 已转写 {b/SR:.0f}/{len(audio)/SR:.0f} 秒", flush=True)
    if (not rows or missed > len(audio)*0.12
            or sum(len(r[2]) for r in rows) < len(audio)/SR*0.35):
        raise ValueError("本地转写覆盖不足")
    return rows
