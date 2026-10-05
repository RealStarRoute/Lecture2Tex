#!/usr/bin/env python3
"""test.py —— 端到端试跑：图片 → OCR → 档2 的 prompt + LLM → 看它整理成什么样。

为什么放在 03_ocr
------------------
给识别环节做回归测试用：识别侧一有变动（换模型、改参数、换素材），
把结果直接送进下游的 prompt + LLM，一眼看它整理成什么样。

做三件事：
    ① 用 ocr_paddle 识别图片（多张只加载一次模型）
    ② 把识别结果当作"板书"，按 06_tier2_llm 的真实输入结构喂给 prompt
    ③ 调本地 LLM，打印并落盘整理结果

用法
----
    python steps/03_ocr/test.py steps/03_ocr/1.png
    python steps/03_ocr/test.py steps/03_ocr/1.png steps/03_ocr/2.png
    python steps/03_ocr/test.py 图.png --task formula --runs 3
    python steps/03_ocr/test.py 图.png --no-llm          # 只跑 OCR
    python steps/03_ocr/test.py 图.png --show-prompt     # 只看渲染出的 prompt

产物（默认 data/ocr_test/）
    <图名>.ocr.txt      OCR 原文
    <图名>.run1.tex     LLM 输出（--runs N 就有 N 份）
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent           # steps/03_ocr
ROOT = HERE.parents[1]                           # 仓库根

# ⚠️ 只为本地调用解除代理：有些 shell 设了 http_proxy/https_proxy 却没有 no_proxy，
#    于是发往 127.0.0.1:8080 的请求被塞给代理、拿到 502（experience.md §6.4）。
#    本脚本只连本机 LLM，所以在这里就地绕过，不动用户的全局配置。
for _var in ("no_proxy", "NO_PROXY"):
    _cur = [s for s in (os.environ.get(_var) or "").split(",") if s]
    for _h in ("127.0.0.1", "localhost", "::1"):
        if _h not in _cur:
            _cur.append(_h)
    os.environ[_var] = ",".join(_cur)

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT / "steps" / "06_tier2_llm"))
sys.path.insert(0, str(ROOT / "steps" / "05_tier1_tex"))

from ocr_paddle import TASKS, PaddleOCRVL            # noqa: E402
from polish_tex import (                             # noqa: E402
    DEFAULT_PROMPT_FILE, build_prompt, chat, load_prompt, strip_fences,
)


def health_ok(api: str) -> bool:
    base = api.rsplit("/v1", 1)[0]
    try:
        with urllib.request.urlopen(base + "/health", timeout=3) as r:
            return b"ok" in r.read()
    except Exception:                                     # noqa: BLE001
        return False


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="图片 → OCR → 档2 prompt+LLM → 输出整理结果",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="  例：python steps/03_ocr/test.py steps/03_ocr/1.png --runs 3")
    ap.add_argument("images", nargs="+", help="一张或多张图片")
    ap.add_argument("--task", default="ocr", choices=list(TASKS),
                    help="识别任务（默认 ocr；公式图可用 formula）")
    ap.add_argument("--out-dir", default=str(ROOT / "data" / "ocr_test"),
                    help="产物目录（默认 data/ocr_test）")
    ap.add_argument("--prompt-file", default=str(DEFAULT_PROMPT_FILE),
                    help="prompt 文件（做 A/B 时指向别的文件）")
    ap.add_argument("--api", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--temperature", type=float, default=0.2)
    ap.add_argument("--max-tokens", type=int, default=2048)
    ap.add_argument("--runs", type=int, default=1, help="同一输入跑几次（看稳定性）")
    ap.add_argument("--no-llm", action="store_true", help="只跑 OCR")
    ap.add_argument("--show-prompt", action="store_true", help="只打印渲染出的 prompt")
    ap.add_argument("--asr", default=None, help="可选：asr.json，用来配讲解")
    ap.add_argument("--t0", type=float, default=0.0, help="配讲解的时间窗起点（秒）")
    ap.add_argument("--t1", type=float, default=1e9, help="配讲解的时间窗终点（秒）")
    args = ap.parse_args(argv)

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    asr: list[dict] = []
    if args.asr:
        blob = json.loads(Path(args.asr).read_text(encoding="utf-8"))
        asr = blob.get("segments", blob) if isinstance(blob, dict) else blob

    system, template = load_prompt(args.prompt_file)
    llm = not args.no_llm
    if llm and not health_ok(args.api):
        print("❌ LLM 连不上：%s\n   先起 llama-server（experience.md §8.2），"
              "或加 --no-llm 只跑 OCR。" % args.api, file=sys.stderr)
        return 1

    print("=" * 74)
    print("端到端试跑    task=%s    prompt=%s" % (args.task, Path(args.prompt_file).name))
    print("  system %d 字 / user 模板 %d 字    LLM=%s  温度 %.2f  跑 %d 次"
          % (len(system), len(template), args.model, args.temperature, args.runs))
    print("=" * 74)

    model = PaddleOCRVL()
    summary: list[tuple[str, int, int]] = []
    try:
        for i, img in enumerate(args.images, 1):
            p = Path(img)
            print("\n[%d/%d] %s" % (i, len(args.images), p))
            if not p.exists():
                print("  ❌ 图片不存在，跳过")
                continue

            t0 = time.time()
            text = (model.recognize(str(p), task=args.task) or "").strip()
            dt = time.time() - t0
            stem = p.stem
            (out_dir / (stem + ".ocr.txt")).write_text(text, encoding="utf-8")
            print("  OCR %.0fs / %d 字 → %s" % (dt, len(text), out_dir / (stem + ".ocr.txt")))
            if not text:
                print("  ⚠️ 识别为空，跳过下游")
                continue

            lines = [{"text": l} for l in text.splitlines() if l.strip()]
            seg = {"index": 1, "label": 1, "t0": args.t0, "t1": args.t1, "lines": lines}
            user = build_prompt(seg, asr, template)

            if args.show_prompt:
                print("\n" + "-" * 74 + "\n渲染出的 prompt：\n" + "-" * 74)
                print(user)
                continue
            if not llm:
                continue

            n_char = 0
            for r in range(1, args.runs + 1):
                t0 = time.time()
                raw, _ = chat(args.api, args.model, system, user,
                              max_tokens=args.max_tokens, temperature=args.temperature)
                tex = strip_fences(raw)
                dt = time.time() - t0
                n_char = len(tex)
                (out_dir / ("%s.run%d.tex" % (stem, r))).write_text(tex, encoding="utf-8")
                print("\n  ── 第 %d/%d 次（%.1fs，%d 字）" % (r, args.runs, dt, len(tex)))
                print(tex)
            summary.append((p.name, len(lines), n_char))
    finally:
        model.unload()

    if summary:
        print("\n" + "=" * 74)
        print("  %-22s %-8s %-8s" % ("图", "板书行", "输出字数"))
        for name, n, n_char in summary:
            print("  %-22s %-8d %-8d" % (name, n, n_char))
        print("\n  产物在 %s" % out_dir)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
