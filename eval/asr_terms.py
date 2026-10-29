"""ASR 术语召回评测。

为什么要单独写这个
------------------
本项目前面所有 ASR 调参（响度归一、VAD、幻觉过滤）都只有一两句话的样本，
我因此得出过互相矛盾的结论（见 `experience.md` §7.6）。
`--hotwords` 把术语召回从 25% 提到 98%，是**第一个有真值支撑的量化结论**——
靠的就是这个脚本。以后每次改 ASR 都应该先跑它。

⚠️ 参考文本是【受版权保护的课程内容】，不能进仓库。
把它放在 `data/` 下（已 gitignore），本脚本只读不写。
术语表本身只是词汇，可以安全入库。

用法
----
    # 1) 跑 ASR，导出纯文本
    python steps/02_asr/asr_whisper.py data/4/4.mp4 --language zh --quiet > /tmp/a.txt

    # 2) 对比
    python eval/asr_terms.py --ref data/4/4.ref.txt --hyp /tmp/a.txt

    # 3) 两个版本对比（如 默认 vs 加热词）
    python eval/asr_terms.py --ref data/4/4.ref.txt \
        --hyp /tmp/default.txt --hyp2 /tmp/hotwords.txt
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

#: 术语表：正确写法 -> 已知的错法（同音/近音字）。
#: 按课程维护。新增一讲课时照抄这份结构再改。
#:
#: ⚠️ **这张表漏一个错法，分母就被少算**（实测，2026-10-10）：
#: `原像` 原本只列了 `原相`/`原向`，而 large-v3 在 data/4 上先写 `原相`、
#: 后写 `原项` —— 那个 `原项` 因为不在表里，**对指标完全隐形**，
#: 于是它的分母从 2 变成 1。**看某个术语 0% 时，先确认错法表齐不齐。**
DEFAULT_TERMS: dict[str, list[str]] = {
    "映射": ["影射"],
    "定义域": ["定义语", "定意域"],
    "值域": ["直语", "直域", "值语"],
    "原像": ["原相", "原向", "原项", "原象"],
    "像": ["相", "向"],
    "对应法则": ["对应发则"],
    "专升本": ["专业本", "专生本"],
    "线性代数": ["现代数", "线性带数"],
}

#: 时间戳行首。⚠️ **分隔符要认多种写法**：本项目自己的 JSON/SRT 走的是
#: `[12.3 → 18.7]`，而队友/外部转写常见 `[   2.32 -   23.88]`。
#: 早期只认 `→`，于是外部转写的时间戳没被剥掉——`[` `]` 和数字虽然后面
#: 会被 `_STRIP` 清掉，**但分隔符 `-` 会留下**（实测 `data/test` 的转写
#: 残留 94 个 `-`，每行一个），污染所有字级指标。
_TIMESTAMP = re.compile(r"^\[\s*[\d.]+\s*[-–—→]+\s*[\d.]+\]\s*", re.M)
_STRIP = re.compile(r"[\s，。、；：？！“”‘’（）()\[\]0-9A-Za-z.\-–—]")


def load_text(path: str | Path, aliases: dict[str, str] | None = None) -> str:
    """读入转写文本并去掉时间戳与标点，只留可比对的字。

    ⚠️ JSON 必须单独处理。`asr_whisper.py --json` 的产物里，`text` 是全文、
    `segments[].text` 是逐段文本——**两者内容重复**。第一版这里直接当纯文本读，
    于是同一句话被算了两遍：4.asr.json 实际 1858 字，却被统计成 5031 字，
    术语次数也跟着翻倍。虽然召回率（比值）碰巧还接近，但次数是错的。
    """
    path = Path(path)
    raw = path.read_text(encoding="utf-8")
    if path.suffix.lower() == ".json":
        try:
            d = json.loads(raw)
        except json.JSONDecodeError:
            pass
        else:
            if isinstance(d, dict):
                segs = d.get("segments") or d.get("chunks")
                if isinstance(segs, list) and segs:
                    # 用逐段文本（带时间边界，比全文更贴近原始输出）
                    t = "".join(str(x.get("text", "")) for x in segs
                                if isinstance(x, dict))
                else:
                    t = str(d.get("text", ""))
            else:
                t = raw
            return _clean(t, aliases)
    return _clean(raw, aliases)


def _clean(t: str, aliases: dict[str, str] | None) -> str:
    """去时间戳、套别名、去标点与拉丁字母。

    别名要在剥拉丁字母**之前**套：板书写 `Cauchy`、有的模型也直接输出
    `Cauchy`，不先换成「柯西」的话它会被 `_STRIP` 整个吃掉，被算成漏听。
    """
    t = _TIMESTAMP.sub("", t)
    for src, dst in (aliases or {}).items():
        t = re.sub(re.escape(src), dst, t, flags=re.I)
    return _STRIP.sub("", t)


def term_recall(hyp: str, terms: dict[str, list[str]]) -> dict[str, tuple[int, int]]:
    """算每个术语的 (正确次数, 总提及次数)。

    「总提及」= 正确次数 + 所有已知错法次数。这样即使模型全听错，
    分母也能反映老师实际讲了多少次。
    """
    out: dict[str, tuple[int, int]] = {}
    for right, wrongs in terms.items():
        n_right = hyp.count(right)
        n_wrong = sum(hyp.count(w) for w in wrongs)
        out[right] = (n_right, n_right + n_wrong)
    return out


def term_recall_pinyin(hyp: str, terms: dict[str, list[str]]) -> dict[str, tuple[int, int]]:
    """同上，但「总提及」按**无声调拼音**数，不依赖错法表。

    为什么：错法表是照着某一个模型的错误抄的（科西/科系 是 Whisper 的错法），
    换一个模型它会错成别的字，按错法表数分母就会把新模型的错误漏掉、
    召回虚高。按拼音数则对任何模型同口径：凡是读音等于「柯西」的两个字
    都算一次提及，其中字面正确的才算对。错法表里另列的近音错法（如
    收领≠收敛 的拼音）仍并入分母。
    """
    from pypinyin import lazy_pinyin

    # 逐字转（传 list）：保证与 hyp 一一对齐——整串转时非汉字会被并成一项
    py = lazy_pinyin(list(hyp))
    out: dict[str, tuple[int, int]] = {}
    for right, wrongs in terms.items():
        key = lazy_pinyin(list(right))
        n = len(right)
        hit = [i for i in range(len(hyp) - n + 1) if py[i:i + n] == key]
        n_right = sum(1 for i in hit if hyp[i:i + n] == right)
        extra = sum(hyp.count(w) for w in wrongs if lazy_pinyin(list(w)) != key)
        out[right] = (n_right, len(hit) + extra)
    return out


def _fmt(stats: dict[str, tuple[int, int]]) -> tuple[list[str], float]:
    lines, tot_r, tot_n = [], 0, 0
    for term, (r, n) in stats.items():
        if n == 0:
            continue
        tot_r += r
        tot_n += n
        lines.append("    %-8s %3d/%-3d  %5.0f%%" % (term, r, n, 100 * r / n))
    return lines, (100 * tot_r / tot_n if tot_n else 0.0)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="ASR 术语召回评测",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=__doc__,
    )
    ap.add_argument("--ref", required=True, help="人工校对的参考文本（没有就传 -）")
    ap.add_argument("--hyp", required=True, help="ASR 输出（可带时间戳）")
    ap.add_argument("--hyp2", default=None, help="第二个 ASR 输出，用于对比")
    ap.add_argument("--label", default="当前", help="--hyp 的标签")
    ap.add_argument("--label2", default="对比", help="--hyp2 的标签")
    ap.add_argument("--json", default=None, help="把结果写到这里")
    ap.add_argument("--terms", default=None,
                    help="术语表 JSON：{\"terms\": {正确: [错法…]}, \"aliases\": {Cauchy: 柯西}}；"
                         "默认用内置 DEFAULT_TERMS（data/4）")
    ap.add_argument("--pinyin", action="store_true",
                    help="分母按无声调拼音数（换模型对比时用，不依赖错法表）")
    args = ap.parse_args(argv)

    terms, aliases = DEFAULT_TERMS, {}
    if args.terms:
        spec = json.loads(Path(args.terms).read_text(encoding="utf-8"))
        terms, aliases = spec["terms"], spec.get("aliases", {})
    recall = term_recall_pinyin if args.pinyin else term_recall

    ref = load_text(args.ref, aliases) if args.ref != "-" else ""
    h1 = load_text(args.hyp, aliases)
    h2 = load_text(args.hyp2, aliases) if args.hyp2 else None

    s1 = recall(h1, terms)
    l1, t1 = _fmt(s1)

    print("  参考文本 %d 字    %s %d 字" % (len(ref), args.label, len(h1)))
    if h2 is not None:
        print("  %s %d 字" % (args.label2, len(h2)))
    print()
    print("  术语召回（正确/提及）")
    print("  " + "-" * 46)
    print("  【%s】" % args.label)
    for ln in l1:
        print(ln)
    print("    合计 %.0f%%" % t1)

    s2 = None
    if h2 is not None:
        s2 = recall(h2, terms)
        l2, t2 = _fmt(s2)
        print()
        print("  【%s】" % args.label2)
        for ln in l2:
            print(ln)
        print("    合计 %.0f%%" % t2)
        print()
        print("  " + "-" * 46)
        print("  %-8s %10s %10s" % ("术语", args.label, args.label2))
        for term in terms:
            a, b = s1.get(term, (0, 0)), s2.get(term, (0, 0))
            if a[1] == 0 and b[1] == 0:
                continue
            pa = 100 * a[0] / a[1] if a[1] else 0
            pb = 100 * b[0] / b[1] if b[1] else 0
            mark = "  ⬆" if pb > pa else ("  ⬇" if pb < pa else "")
            print("  %-8s %9.0f%% %9.0f%%%s" % (term, pa, pb, mark))
        print("  %-8s %9.0f%% %9.0f%%" % ("合计", t1, t2))

    if args.json:
        Path(args.json).write_text(json.dumps(
            {"ref_chars": len(ref),
             args.label: {"chars": len(h1), "terms": s1, "recall": t1},
             **({args.label2: {"chars": len(h2), "terms": s2, "recall": t2}}
                if h2 is not None else {})},
            ensure_ascii=False, indent=2), encoding="utf-8")
        print("\n  结果已写入 %s" % args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
