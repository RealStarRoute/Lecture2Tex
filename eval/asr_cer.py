#!/usr/bin/env python3
"""ASR 字错率（CER）评测 —— 与 `asr_terms.py` 配套。

为什么需要它
------------
`asr_terms.py` 只量**术语**召回（集合、无理数、映射…），回答的是
「专业词听对没有」。但换模型（如 large-v3 → large-v3-turbo）时，
还需要一个**整体**指标回答「是不是整体变差了」——那就是 CER。

CER = (替换 + 删除 + 插入) / 参考文本字数。
中文按**字**算，所以叫 CER（character error rate）而不是 WER。

⚠️ 读数字时的两个前提
--------------------
1. **参考文本必须是「整理稿」的性质要心里有数**。本项目的
   `data/4/4.ref.txt` 是**人工整理过的**（补了标点、理顺了语序），
   而 ASR 输出是**口语逐字**。两边天生对不齐，所以**绝对值会偏高**，
   不能当成「模型准确率」。**但两个模型比同一份参考，相对高低是可信的。**
2. 归一化用的是 `asr_terms.py::load_text()`，它会把标点、空白、
   数字、拉丁字母全去掉，只留可比对的汉字。这样上面的格式差异
   不会污染指标，但**纯数字内容（如「2.0 版」）也会被抹掉**。

用法
----
    python eval/asr_cer.py --ref data/4/4.ref.txt --hyp /tmp/a.txt

    # 两个模型对比
    python eval/asr_cer.py --ref data/4/4.ref.txt \\
        --hyp /tmp/largev3.txt --label large-v3 \\
        --hyp2 /tmp/turbo.txt  --label2 large-v3-turbo

⚠️ 参考文本是【受版权保护的课程内容】，不能进仓库；
放在 `data/` 下（已 gitignore），本脚本只读不写。
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

# 复用 asr_terms.py 的归一化，避免两份实现漂移
sys.path.insert(0, str(Path(__file__).resolve().parent))
from asr_terms import load_text  # noqa: E402


def edit_ops(ref: str, hyp: str) -> tuple[int, int, int]:
    """返回 (替换 S, 删除 D, 插入 I)。

    标准 Levenshtein 动态规划 + 回溯。

    ⚠️ **行内循环必须顺序做，不能向量化**。第一版我用 numpy 把整行
    `np.minimum(上, 左, 对角)` 一次算完，但「左」是**同一行正在写**的格子——
    numpy 先把整个右边求值，读到的还是初始的 0，顺序依赖被破坏。
    结果把 948 字对 1767 字算成「0 替换 + 941 删 + 1760 插」，
    CER 284.92% —— 而**替换 1 次、删+插 2 次**，任何最优路径都该用替换。
    现在改成 Python 顺序循环，矩阵用 `array('i')` 存（2000×2000 约 16 MB）。
    """
    n, m = len(ref), len(hyp)
    if n == 0:
        return 0, 0, m
    if m == 0:
        return 0, n, 0

    from array import array

    dp = [array("i", range(m + 1))]
    for i in range(1, n + 1):
        ri = ref[i - 1]
        prev = dp[i - 1]
        cur = array("i", bytes(4 * (m + 1)))
        cur[0] = i
        for j in range(1, m + 1):
            sub = prev[j - 1] + (0 if hyp[j - 1] == ri else 1)
            dele = prev[j] + 1
            ins = cur[j - 1] + 1
            best = sub if sub < dele else dele
            cur[j] = best if best < ins else ins
        dp.append(cur)

    # 回溯
    s = d = ins_n = 0
    i, j = n, m
    while i > 0 or j > 0:
        if i > 0 and j > 0:
            same = ref[i - 1] == hyp[j - 1]
            if dp[i][j] == dp[i - 1][j - 1] + (0 if same else 1):
                if not same:
                    s += 1
                i, j = i - 1, j - 1
                continue
        if i > 0 and dp[i][j] == dp[i - 1][j] + 1:
            d += 1
            i -= 1
        else:
            ins_n += 1
            j -= 1
    return s, d, ins_n


def lcs_len(ref: str, hyp: str) -> int:
    """最长公共子序列长度（顺序敏感）。

    为什么需要它：本项目的参考文本是**压缩整理稿**（`data/4/4.ref.txt`
    948 字，而 ASR 逐字输出 1767 字，比值 0.54——对齐验证过它
    单调覆盖了 ASR 的 94%，删掉的是「那么 / 所以呢 / 课本上说」这类口语填充）。

    这种前提下 **CER 主要量的是「谁更啰嗦」而不是「谁听错了」**：
    多说的字全算「插入」。所以再报一对 LCS 指标：

        真值召回率 = LCS / len(ref)   —— 参考内容**捞回来多少**（不罚多说）
        输出接地率 = LCS / len(hyp)   —— 输出里**有多少是确实讲过的**（罚编造）

    召回率对压缩鲁棒，是换模型时最该看的那个数。
    """
    n, m = len(ref), len(hyp)
    if n == 0 or m == 0:
        return 0
    from array import array

    prev = array("i", bytes(4 * (m + 1)))
    for i in range(1, n + 1):
        ri = ref[i - 1]
        cur = array("i", bytes(4 * (m + 1)))
        for j in range(1, m + 1):
            if hyp[j - 1] == ri:
                cur[j] = prev[j - 1] + 1
            else:
                a, b = prev[j], cur[j - 1]
                cur[j] = a if a > b else b
        prev = cur
    return prev[m]


def report(ref_path: str, hyp_path: str, label: str) -> dict:
    ref = load_text(ref_path)
    hyp = load_text(hyp_path)
    s, d, ins = edit_ops(ref, hyp)
    cer = (s + d + ins) / len(ref) if ref else 0.0
    lcs = lcs_len(ref, hyp)
    return {
        "label": label,
        "ref_chars": len(ref),
        "hyp_chars": len(hyp),
        "sub": s,
        "del": d,
        "ins": ins,
        "errors": s + d + ins,
        "cer": cer,
        "lcs": lcs,
        "recall": lcs / len(ref) if ref else 0.0,
        "grounding": lcs / len(hyp) if hyp else 0.0,
    }


def _line(r: dict) -> str:
    return (
        f"    {r['label']:<18} 召回 {r['recall'] * 100:6.2f}%   "
        f"接地 {r['grounding'] * 100:5.2f}%   "
        f"CER {r['cer'] * 100:6.2f}%   "
        f"(替 {r['sub']:>4} 删 {r['del']:>3} 插 {r['ins']:>4})   "
        f"参考 {r['ref_chars']} 字 / 输出 {r['hyp_chars']} 字"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="ASR 字错率评测")
    ap.add_argument("--ref", required=True, help="人工校对的参考文本")
    ap.add_argument("--hyp", required=True, help="ASR 输出（可带时间戳）")
    ap.add_argument("--hyp2", default=None, help="第二个 ASR 输出，用于对比")
    ap.add_argument("--label", default="当前", help="--hyp 的标签")
    ap.add_argument("--label2", default="对比", help="--hyp2 的标签")
    ap.add_argument("--json", default=None, help="把结果写到这里")
    args = ap.parse_args(argv)

    rows = [report(args.ref, args.hyp, args.label)]
    if args.hyp2:
        rows.append(report(args.ref, args.hyp2, args.label2))

    print()
    for r in rows:
        print(_line(r))

    if len(rows) == 2:
        a, b = rows
        dr = (b["recall"] - a["recall"]) * 100
        better, worse = (b, a) if dr > 0 else (a, b)
        print()
        print(
            f"    → 真值召回：{better['label']} 更高 "
            f"({better['recall'] * 100:.2f}% vs {worse['recall'] * 100:.2f}%)，"
            f"差 {abs(dr):.2f} 个百分点"
        )
        dc = (b["cer"] - a["cer"]) * 100
        print(
            f"    → CER    ：{b['label'] if dc > 0 else a['label']} 更高 "
            f"({max(a['cer'], b['cer']) * 100:.2f}% vs {min(a['cer'], b['cer']) * 100:.2f}%)"
        )
        print("       ⚠️ 参考是压缩稿时，CER 高可能只是「更啰嗦」，不能当识别错误率。")

    print()
    print("    ⚠️ 参考文本是人工整理稿、ASR 是口语逐字，CER 绝对值偏高；")
    print("       换模型时优先看【真值召回率】——它对压缩鲁棒。")

    if args.json:
        Path(args.json).write_text(
            json.dumps(rows, ensure_ascii=False, indent=2), encoding="utf-8"
        )
        print(f"    💾 JSON 已写入 {args.json}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
