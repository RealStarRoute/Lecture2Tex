#!/usr/bin/env python3
"""档1 → 档2 的**重复实验**脚手架：区分「prompt 改动真的有效」和「模型在抖」。

═══════════════════════════════════════════════════════════════════════════
为什么需要它（结论和直觉相反，先看这段）
═══════════════════════════════════════════════════════════════════════════

**温度 0 下输出并不是"只由 prompt 决定"的。** 实测同一个 prompt、
同一个温度，拿到了三个不同结果：

    干净服务直接问                  -> 594 字节
    中间问过 seg2 再问同一个 seg1   -> 543 字节
    中间问过 seg3 再问同一个 seg1   -> 549 字节
    之后连着再问两次                -> 543 / 543（又稳定了）

**9% 的文字差异，仅仅因为"前面问过什么"不同。** 原因是 llama.cpp 会复用
公共前缀的 KV 缓存，缓存状态不同则数值不同。

由此得到两条实操结论：

  ① **"跑 N 次取平均"是错的做法。** 温度 0 不是随机采样，多跑几次只会
     重复同一个历史状态下的同一个结果，取平均毫无统计意义。
  ② **必须让每次运行的"调用历史"完全一致**，否则你量到的是历史差异，
     不是 prompt 差异。本脚本默认每次 run 前先发一个固定的丢弃请求
     （`--warmup`）来钉死历史。

真实噪声地板 = `--context-noise` 量出来的那个跨度（实测约 1%）：
同一份 prompt，仅因为前置请求不同，输出就会动这么多。
**prompt 改动要明显超过它才算数。**

这个脚本做三件事：

  ① **冻结档1**：片段只切一次（走 polish_tex.load_segments），之后所有运行
     看到的是**逐字节相同**的输入。前面（抽帧/OCR/精筛）一律不参与测量——
     本脚本只测「档1 → 档2」这一步的能力。
  ② **量噪声地板**：同一个 prompt 跑 N 次，算逐段输出之间的自相似度。
     这就是这台模型/这个温度下的抖动幅度。
  ③ **A/B 对比**：两个 prompt 各跑 N 次，逐段算均值差和标准误，
     只有 |Δ| 明显超过抖动才算「可能真实」。

═══════════════════════════════════════════════════════════════════════════
用法
═══════════════════════════════════════════════════════════════════════════

    # 先量噪声地板（同一个 prompt 跑 5 次）
    python eval/repeat_tier2.py data/5 --runs 5

    # A/B 对比两个 prompt
    python eval/repeat_tier2.py data/5 --runs 5 \\
        --ab steps/08_tier2_llm/prompts/notes.zh.txt steps/08_tier2_llm/prompts/exp-a.txt

    # 快速看一眼（只测前 4 段）
    python eval/repeat_tier2.py data/5 --runs 3 --limit 4

⚠️ 跑之前先起 llama-server（见 experience.md §8.2）。显存要够，
   跑这个的时候别同时跑抽帧/OCR。
"""
from __future__ import annotations

import argparse
import json
import re
import statistics as st
import sys
import time
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
# 档1 / 档2 现在分处两个流程文件夹，两个都要进 sys.path。
sys.path.insert(0, str(ROOT / "steps" / "07_tier1_tex"))
sys.path.insert(0, str(ROOT / "steps" / "08_tier2_llm"))

from build_tex import check_tex  # noqa: E402  返回"问题列表"，空列表=没问题
from polish_tex import (  # noqa: E402
    build_prompt, chat, coverage, load_prompt, load_segments, strip_fences,
)

# ── 「照着抄板书的痕迹」和「模型的自言自语」 ───────────────────────────────
# 这两类是 prompt 改动最常影响、也最该被量化的东西。
META_PATTERNS = [
    r"讲解(中|里)?(提|说|讲)到", r"板书(中|上)?(写|显示)", r"根据(板|笔)书",
    r"视频中", r"老师(说|讲|提到)", r"可以看出", r"本段", r"以上(是|为)",
    r"希望(对|这)", r"如下所示", r"需要注意的是这", r"^\s*(好的|明白了|收到)",
]


def norm_grams(text: str, n: int = 2) -> set[str]:
    """去掉 LaTeX 命令和空白后的中文字符 n-gram 集合。"""
    t = re.sub(r"\\[a-zA-Z]+\*?", " ", text)
    t = re.sub(r"[\s${}&\\_^~%]", "", t)
    t = re.sub(r"[a-zA-Z0-9]+", " ", t)
    t = re.sub(r"\s+", "", t)
    return {t[i:i + n] for i in range(len(t) - n + 1)}


def jaccard(a: set, b: set) -> float:
    if not a and not b:
        return 1.0
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def metrics(out: str, seg: dict) -> dict:
    """对单段输出算一组指标。全部是确定性纯函数。

    ⚠️ coverage() 的返回口径（别猜，实测过）：
         {"math_hit": 3, "math_tot": 37, "math_miss": [...],
          "gram_hit": 3, "gram_tot": 90, "gram_miss": [...]}
       math_hit 是**整数**不是列表，而且**没有 gram_pct** —— 要自己算。
    """
    cov = coverage(seg, out)
    text = out or ""
    gt = cov["gram_tot"]
    return {
        "chars": len(text),
        "gram_pct": (100.0 * cov["gram_hit"] / gt) if gt else 0.0,
        "math_hit": float(cov["math_hit"]),
        "math_total": float(cov["math_tot"]),
        "secs": len(re.findall(r"\\section\*?\{", text)),
        "envs": len(re.findall(r"\\begin\{(?:definition|theorem|lemma|proof|"
                               r"example|remark|corollary|proposition)\}", text)),
        "meta": sum(len(re.findall(p, text, re.M)) for p in META_PATTERNS),
        "tex_ok": 1.0 if not check_tex(text) else 0.0,
    }


def health(api: str) -> bool:
    base = api.rstrip("/")
    if base.endswith("/v1"):
        base = base[:-3]
    try:
        with urllib.request.urlopen(base + "/health", timeout=3) as r:
            return b'"status":"ok"' in r.read() or r.status == 200
    except Exception:
        return False


def run_one(segs, asr, system, user_tpl, args, raw_dir: Path, run_id: int):
    """跑一遍所有片段，返回 [(seg, output, metrics)]，原始输出落盘。"""
    raw_dir.mkdir(parents=True, exist_ok=True)
    got = []
    for seg in segs:
        prompt = build_prompt(seg, asr["segments"], user_tpl)
        try:
            out, _usage = chat(args.api, args.model, system, prompt,
                               max_tokens=args.max_tokens,
                               temperature=args.temperature)
            out = strip_fences(out).strip()
        except Exception as e:
            print("      ❌ 片段 %d 调用失败：%s" % (seg["label"], e))
            out = ""
        (raw_dir / ("seg_%02d.tex" % seg["label"])).write_text(out, encoding="utf-8")
        m = metrics(out, seg)
        got.append((seg, out, m))
        print("      seg %-3d %5d 字  2gram %5.1f%%  公式 %.0f/%.0f  %s"
              % (seg["label"], m["chars"], m["gram_pct"],
                 m["math_hit"], m["math_total"],
                 "✅" if m["tex_ok"] else "⚠️ TeX 结构"))
    return got


def warm(system, user_tpl, args, segs, asr):
    """每次 run 前把调用历史钉死（见 --warmup 的说明）。"""
    for _ in range(args.warmup):
        try:
            chat(args.api, args.model, system,
                 build_prompt(segs[0], asr["segments"], user_tpl),
                 max_tokens=args.max_tokens, temperature=args.temperature)
        except Exception:
            pass


def context_noise(segs, asr, system, user_tpl, args, K: int):
    """量「调用历史」对输出的影响 —— 真正的噪声地板。

    温度 0 下同一 prompt 会因**前面问过什么**而给出不同结果（实测
    594/543/549 字节）。做法：对每段，先热身，再让它跟在一个**不同的**
    前缀段之后被问一次；K 次用 K 个不同前缀。

    返回 (逐段结果, 总体自相似度)。
    """
    print()
    print("── 调用历史效应测量（每段跟在 %d 个不同前缀之后各问一次）" % K)
    per = []
    for idx, seg in enumerate(segs):
        outs = []
        for k in range(K):
            # 前缀选一段**不等于**目标的（用相对偏移避免落在自己身上）
            pre = segs[(idx + 1 + k) % len(segs)]
            warm(system, user_tpl, args, segs, asr)
            try:
                chat(args.api, args.model, system,
                     build_prompt(pre, asr["segments"], user_tpl),
                     max_tokens=args.max_tokens, temperature=args.temperature)
                out, _ = chat(args.api, args.model, system,
                              build_prompt(seg, asr["segments"], user_tpl),
                              max_tokens=args.max_tokens,
                              temperature=args.temperature)
                outs.append(strip_fences(out).strip())
            except Exception as e:
                print("      ⚠️ seg %d 前缀 %d 失败：%s" % (seg["label"], k, e))
                outs.append("")
        chunks = [norm_grams(o) for o in outs]
        sims = [jaccard(chunks[a], chunks[b])
                for a in range(len(chunks)) for b in range(a + 1, len(chunks))]
        chars = [len(o) for o in outs]
        per.append({"label": seg["label"], "t0": seg["t0"], "t1": seg["t1"],
                    "n_lines": len(seg["lines"]),
                    "selfsim": st.fmean(sims) if sims else 1.0,
                    "chars_min": min(chars), "chars_max": max(chars),
                    "chars_mean": st.fmean(chars),
                    "spread_pct": (100.0 * (max(chars) - min(chars)) / max(chars))
                                  if max(chars) else 0.0})
        print("      seg %-3d 字数 %d~%d（跨度 %.0f%%）  自相似 %.2f"
              % (seg["label"], min(chars), max(chars),
                 per[-1]["spread_pct"], per[-1]["selfsim"]))
    allsim = st.fmean([x["selfsim"] for x in per]) if per else 1.0
    return per, allsim


def summarize(runs):
    """runs: list[list[(seg, out, m)]] -> 逐片段聚合。"""
    n = len(runs[0])
    per_seg = []
    for i in range(n):
        seg = runs[0][i][0]
        keys = runs[0][i][2].keys()
        agg = {}
        for k in keys:
            vals = [r[i][2][k] for r in runs]
            if k == "tex_ok":
                agg[k] = {"rate": sum(bool(v) for v in vals) / len(vals)}
            else:
                agg[k] = {
                    "mean": st.fmean(vals),
                    "std": st.pstdev(vals) if len(vals) > 1 else 0.0,
                    "min": min(vals), "max": max(vals),
                }
        # 同一 prompt 不同 run 之间的自相似度（噪声地板）
        chunks = [norm_grams(r[i][1]) for r in runs]
        sims = [jaccard(chunks[a], chunks[b])
                for a in range(len(chunks)) for b in range(a + 1, len(chunks))]
        agg["_selfsim"] = st.fmean(sims) if sims else 1.0
        agg["_chars"] = [len(r[i][1]) for r in runs]
        per_seg.append({"label": seg["label"], "t0": seg["t0"], "t1": seg["t1"],
                        "n_lines": len(seg["lines"]), "m": agg})
    return per_seg


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="档1→档2 重复实验：把 prompt 改动的效果和模型的抖动分开")
    ap.add_argument("data_dir")
    ap.add_argument("--runs", type=int, default=5, help="每个 prompt 跑几次")
    ap.add_argument("--ab", nargs=2, metavar=("A", "B"), default=None,
                    help="两个 prompt 文件做 A/B")
    ap.add_argument("--prompt-file", default=str(ROOT / "prompts" / "notes.zh.txt"))
    ap.add_argument("--api", default="http://127.0.0.1:8080/v1")
    ap.add_argument("--model", default="qwen3-8b")
    ap.add_argument("--cuts", default=None)
    ap.add_argument("--merge-gap", type=float, default=60.0)
    ap.add_argument("--max-tokens", type=int, default=2048)
    # 默认 0：要判断 prompt 改动是否真实，就该把采样噪声压到最低。
    # 想量「默认温度下的抖动」再显式给 0.2。
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--limit", type=int, default=0, help="只测前 N 段（0=全部）")
    # ⚠️⚠️ 这条是实测出来最反直觉的结论，务必读：
    #
    #    **温度 0 下输出不是"只由 prompt 决定"，而是"由 prompt + 它前面的
    #    调用历史"共同决定。**同一个 prompt、同一个温度，实测拿到过
    #    594 / 543 / 549 字节三个不同结果（最大差 9% 的文字）：
    #        干净服务直接问        -> 594
    #        中间问过 seg2 再问    -> 543
    #        中间问过 seg3 再问    -> 549
    #        之后连问两次          -> 543 / 543（又稳定了）
    #    原因是 llama.cpp 复用了公共前缀的 KV 缓存，缓存状态不同则数值不同。
    #
    #    所以：**光"跑 N 次"是不够的，必须让每次 run 的调用历史完全一致**，
    #    否则你量到的是历史差异而不是 prompt 差异。默认每次 run 前先发一个
    #    固定的丢弃请求，把历史钉死。
    ap.add_argument("--warmup", type=int, default=1,
                    help="**每次 run 之前**发几次固定的丢弃请求，钉死调用历史"
                         "（默认 1；设 0 可以自己观察历史效应）")
    ap.add_argument("--out", default=None, help="报告写到哪里（默认 <data>/eval_repeat）")
    ap.add_argument("--context-noise", type=int, default=0, metavar="K",
                    help="额外测「调用历史」的影响：每段在 K 个不同的前缀之后各问"
                         "一次，看输出差多少。这才是真实噪声地板（默认 0=不测）")
    args = ap.parse_args(argv)

    if not health(args.api):
        print("❌ 连不上 %s —— 先起 llama-server（见 experience.md §8.2）" % args.api)
        print("   提示：llama-server 加载模型期间 /health 返回 503，要等它变 ok。")
        return 2

    # ── ① 冻结档1：片段只切一次 ────────────────────────────────────────
    cuts = None
    if args.cuts:
        cuts = [float(x) for x in args.cuts.split(",") if x.strip()]
    elif (Path(args.data_dir) / "cuts.json").exists():
        cuts = json.loads((Path(args.data_dir) / "cuts.json").read_text(encoding="utf-8"))
        print("   （用 %s/cuts.json，跳过全片硬切检测）" % args.data_dir)
    if cuts is None:
        print("⚠️ 没给 --cuts 也没有 cuts.json，会去扫全片检测硬切点（很慢）。")
    segs, asr = load_segments(args.data_dir, cuts=cuts, merge_gap=args.merge_gap)
    if args.limit:
        segs = segs[:args.limit]

    variants = []
    if args.ab:
        variants = [("A", Path(args.ab[0])), ("B", Path(args.ab[1]))]
    else:
        variants = [("base", Path(args.prompt_file))]

    d = Path(args.data_dir)
    outdir = Path(args.out) if args.out else d / "eval_repeat"
    outdir.mkdir(parents=True, exist_ok=True)

    print("=" * 74)
    print("档1→档2 重复实验")
    print("  输入（冻结）：%s   %d 个片段   %d 行板书   %d 句讲解"
          % (args.data_dir, len(segs), sum(len(s["lines"]) for s in segs),
             len(asr["segments"])))
    print("  运行：%d 个 prompt × %d 次   温度 %.2f   上限 %d tokens"
          % (len(variants), args.runs, args.temperature, args.max_tokens))
    print("  档1 输入对所有运行**逐字节相同**（走 polish_tex.load_segments，只切一次）")
    print("=" * 74)

    results = {}
    t_start = time.time()
    for tag, pf in variants:
        system, user_tpl = load_prompt(pf)
        print()
        print("── 变体 %s：%s（system %d 字 / user 模板 %d 字）"
              % (tag, pf, len(system), len(user_tpl)))
        runs = []
        for r in range(1, args.runs + 1):
            t0 = time.time()
            print("   第 %d/%d 次…%s"
                  % (r, args.runs,
                     "（先热身 %d 次钉死历史）" % args.warmup if args.warmup else ""))
            warm(system, user_tpl, args, segs, asr)
            got = run_one(segs, asr, system, user_tpl, args,
                          outdir / ("raw_%s_run%02d" % (tag, r)), r)
            runs.append(got)
            print("     └ %.0fs" % (time.time() - t0))
        results[tag] = {"prompt_file": str(pf), "runs": runs,
                        "per_seg": summarize(runs)}

    # ── ② 调用历史效应（真正的噪声地板）────────────────────────────────
    ctx = None
    if args.context_noise > 0:
        system0, user0 = load_prompt(variants[0][1])
        per, allsim = context_noise(segs, asr, system0, user0, args,
                                    args.context_noise)
        ctx = {"k": args.context_noise, "selfsim": allsim, "per_seg": per}

    # ── ③ 写逐段报告 ────────────────────────────────────────────────────
    lines = ["# 档1→档2 重复实验报告", "",
             "- 数据：`%s`（%d 个片段）" % (args.data_dir, len(segs)),
             "- 每个变体跑 **%d** 次，温度 **%.2f**" % (args.runs, args.temperature),
             "- 档1 输入对所有运行逐字节相同", ""]

    if ctx:
        lines += ["## 调用历史效应（**这才是真正的噪声地板**）", "",
                  "对每段，让它跟在 **%d 个不同的前缀**之后各问一次"
                  "（同一份 prompt、温度 0）：" % ctx["k"], "",
                  "- 总体自相似度 **%.3f**" % ctx["selfsim"],
                  "- 逐段字数跨度：中位 %.0f%%，最大 %.0f%%"
                  % (st.median([x["spread_pct"] for x in ctx["per_seg"]]),
                     max(x["spread_pct"] for x in ctx["per_seg"])),
                  "",
                  "| 段 | 时间 | 行 | 字数 min~max | 跨度 | 自相似 |",
                  "|---|---|---|---|---|---|"]
        for x in ctx["per_seg"]:
            lines.append("| %d | %.0f–%.0fs | %d | %d~%d | %.0f%% | %.2f |"
                         % (x["label"], x["t0"], x["t1"], x["n_lines"],
                            x["chars_min"], x["chars_max"], x["spread_pct"],
                            x["selfsim"]))
        lines += ["",
                  "> **含义**：同一个 prompt，仅仅因为「前面问过的东西不同」，输出就变了这么多。",
                  "> 所以 prompt 改动带来的差异**必须明显超过这个跨度**才算数。",
                  "> 本脚本默认每次 run 前热身以钉死历史，让同一变体的多次运行可比。", ""]

    for tag, res in results.items():
        ps = res["per_seg"]
        lines += ["## 变体 %s" % tag, "",
                  "prompt：`%s`" % res["prompt_file"], "",
                  "### 噪声地板（最关键的一行）", "",
                  "同一个 prompt 跑 %d 次，**逐段输出两两之间的 2-gram Jaccard 相似度**："
                  % args.runs, ""]
        sims = [s["m"]["_selfsim"] for s in ps]
        lines += ["- 平均 **%.3f**（越低越抖）" % st.fmean(sims),
                  "- 最稳的段 %.3f，最抖的段 %.3f" % (max(sims), min(sims)), ""]
        mean_sim = st.fmean(sims)
        if mean_sim > 0.95:
            lines += ["> 同一 prompt 的输出几乎一致 —— 这个温度下模型很稳，"
                      "小改动也测得出来。", ""]
        elif mean_sim > 0.8:
            lines += ["> 有抖动但不大。**改动要让多数片段都有同向变化**才可信，"
                      "单看一两个片段会被骗。", ""]
        else:
            lines += ["> ⚠️ **抖动很大**：同一个 prompt 两次运行就有 %.0f%% 的文字不同。"
                      % (100 * (1 - mean_sim)),
                      "> 这种情况下**单次对比毫无意义**，只有「多数片段同向 + 幅度"
                      "明显超过抖动」的改动才算数。", ""]

        lines += ["### 逐片段", "",
                  "| 段 | 时间 | 行 | 字数 mean±std | 2gram% mean±std | "
                  "公式 mean/total | meta | 自相似 |",
                  "|---|---|---|---|---|---|---|---|"]
        for s in ps:
            m = s["m"]
            lines.append("| %d | %.0f–%.0fs | %d | %.0f±%.0f | %.1f±%.1f | "
                         "%.1f/%d | %.1f | %.2f |"
                         % (s["label"], s["t0"], s["t1"], s["n_lines"],
                            m["chars"]["mean"], m["chars"]["std"],
                            m["gram_pct"]["mean"], m["gram_pct"]["std"],
                            m["math_hit"]["mean"], m["math_total"]["mean"],
                            m["meta"]["mean"], m["_selfsim"]))
        lines.append("")

    # ── ③ A/B 对比 ──────────────────────────────────────────────────────
    if args.ab and "A" in results and "B" in results:
        pa, pb = results["A"]["per_seg"], results["B"]["per_seg"]
        lines += ["## A/B 对比", "",
                  "- A = `%s`" % results["A"]["prompt_file"],
                  "- B = `%s`" % results["B"]["prompt_file"], "",
                  "`t = Δ / 标准误`。**|t| > 2 才值得看一眼**，"
                  "而且要看多数片段是不是同向。", "",
                  "| 指标 | A 均值 | B 均值 | Δ(B−A) | t | 结论 |",
                  "|---|---|---|---|---|---|"]

        def ab_row(name, key, sub=None):
            va = [s["m"][key][sub] if sub else s["m"][key] for s in pa]
            vb = [s["m"][key][sub] if sub else s["m"][key] for s in pb]
            da = [s["m"][key]["std"] for s in pa]
            db = [s["m"][key]["std"] for s in pb]
            n = args.runs
            delta = st.fmean(vb) - st.fmean(va)
            se = (st.fmean([x * x for x in da]) / n
                  + st.fmean([x * x for x in db]) / n) ** 0.5
            t = delta / se if se > 1e-9 else 0.0
            # 逐片段同向比例
            same = sum(1 for s in range(len(pa))
                       if (vb[s] - va[s]) * delta > 0)
            verdict = "—"
            if abs(t) > 2 and same >= 0.7 * len(pa):
                verdict = "**可能真实**（%d/%d 段同向）" % (same, len(pa))
            elif abs(t) > 2:
                verdict = "幅度大但方向乱（%d/%d 同向）" % (same, len(pa))
            return ("| %s | %.1f | %.1f | %+.1f | %+.2f | %s |"
                    % (name, st.fmean(va), st.fmean(vb), delta, t, verdict))

        lines.append(ab_row("字数", "chars"))
        lines.append(ab_row("中文 2-gram 覆盖率 %", "gram_pct"))
        lines.append(ab_row("公式命中数", "math_hit"))
        lines.append(ab_row("section 数", "secs"))
        lines.append(ab_row("定理环境数", "envs"))
        lines.append(ab_row("自言自语次数", "meta"))
        lines.append("")
        lines.append("> 公式命中率的**分母**（板书里共出现几个公式）是固定的，"
                     "所以「命中数」可以直接比。覆盖率那行受 prompt 里"
                     "「不要照抄板书」（B3b）和「跳过示意图残渣」（D0）影响 ——"
                     "**照着 prompt 做的好输出天然低分**，别只看这一个数。")
        lines.append("")

    rep = outdir / "report.md"
    rep.write_text("\n".join(lines), encoding="utf-8")

    # ── ④ 机器可读的 json ───────────────────────────────────────────────
    dump = {tag: {"prompt_file": r["prompt_file"],
                  "per_seg": [{"label": s["label"], "t0": s["t0"], "t1": s["t1"],
                               "n_lines": s["n_lines"],
                               "selfsim": s["m"]["_selfsim"],
                               "chars": s["m"]["chars"],
                               "gram_pct": s["m"]["gram_pct"],
                               "math_hit": s["m"]["math_hit"],
                               "math_total": s["m"]["math_total"],
                               "secs": s["m"]["secs"], "envs": s["m"]["envs"],
                               "meta": s["m"]["meta"],
                               "tex_ok_rate": s["m"]["tex_ok"]["rate"]}
                              for s in r["per_seg"]]}
            for tag, r in results.items()}
    (outdir / "report.json").write_text(
        json.dumps({"runs": args.runs, "temperature": args.temperature,
                    "n_segments": len(segs), "variants": dump,
                    "context_noise": ctx},
                   ensure_ascii=False, indent=2), encoding="utf-8")

    print()
    print("=" * 74)
    print("总耗时 %.0f 分钟" % ((time.time() - t_start) / 60))
    print("报告：%s" % rep)
    print("原始输出：%s/raw_*/" % outdir)
    for tag, r in results.items():
        sims = [s["m"]["_selfsim"] for s in r["per_seg"]]
        print("  变体 %s 的同序自相似度（应接近 1.000）：%.3f"
              % (tag, st.fmean(sims)))
    if ctx:
        print("  调用历史效应（真正的噪声地板）：自相似 %.3f，"
              "字数跨度中位 %.0f%%"
              % (ctx["selfsim"],
                 st.median([x["spread_pct"] for x in ctx["per_seg"]])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
