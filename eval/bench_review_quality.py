"""小型人工标注基准。原型来自高代 12/10 第 2–5 页、数分 12/07 第 2、4 页。
仅重建判别所需的最小片段，不作为整课召回率估计。运行时显式传入评审入口。
"""
import argparse
import json
from pathlib import Path
import sys
import tempfile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps/06b_content_review"))
import content_review as cr

CASES = [
    ("高代12月10日", {
        2: r"\section{有限域乘法群是循环群}",
        3: r"设 $F$ 为有限域，$|F|=p^n$，记 $F^*=F\setminus\{0\}$。",
        224: r"对 $\alpha\in F^*$ 定义元素的阶",
        225: r"\[o(\alpha)=\min\{i\in\mathbb Z_{\geq 0}\mid\alpha^i=1\}\]",
        231: r"对 $\alpha,\beta\in F^*$，若 $\gcd(o(\alpha),o(\beta))=1$，则 $o(\alpha\beta)=o(\alpha)o(\beta)$。",
        420: r"在 $F^*$ 中取阶最大的元素 $\beta$，设 $o(\beta)=m$。",
        442: r"若能构造一个阶大于 $m$ 的元素，就与 $\beta$ 的阶最大矛盾。",
        471: r"列出 $F^*$ 的全部元素 $d_1,\ldots,d_{p^n-1}$，于是",
        472: r"\[o(\beta)=\max\{o(d_i)\mid i=1,\ldots,p^n-1\}.\]",
    }, {225: True, 231: False, 472: False}),
    ("数分12月7日", {
        2: r"\section{凸性与导函数单调性}",
        3: r"$y=|x|$ 在实数轴上是凸函数，在原点左右导数不相等，故不可导。",
        4: r"设 $f\in C([a,b])$，在 $(a,b)$ 上可导且为凸函数。已证 $f'$ 在开区间上单调不减。",
        5: r"导函数具有介值性，而单调函数只可能有跳跃间断点，故 $f'$ 在 $(a,b)$ 上连续。",
    }, {3: False, 5: False}),
]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--api", default="shared")
    parser.add_argument("--model")
    args = parser.parse_args()
    fp, fn, tp, tn = [], [], [], []
    for name, rows, labels in CASES:
        lines = [""] * (max(rows)+1)
        lines[0], lines[-1] = r"\begin{document}", r"\end{document}"
        for n, text in rows.items():
            lines[n-1] = text
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root/"notes.tex").write_bytes("\n".join(lines).encode())
            rc = cr.main([tmp, "--api", args.api, "--quiet"] + (["--model", args.model] if args.model else []))
            if rc not in (0, 1):
                raise RuntimeError(f"{name} 评审执行失败")
            report = json.loads((root/cr.REPORT_NAME).read_text("utf8"))
            if report["coverage"]["review"]["status"] != "ok":
                raise RuntimeError(f"{name} 未完整评审，不计入指标")
            hits = {e["tex_line"] for e in report["confirmed_errors"]}
            print(name, "未标注行的指控", sorted(hits-labels.keys()))
            for n, bad in labels.items():
                (tp if bad and n in hits else fn if bad else fp if n in hits else tn).append((name, n))
    print(json.dumps(dict(TP=tp, TN=tn, FP=fp, FN=fn, FPR=len(fp)/(len(fp)+len(tn)),
                          FNR=len(fn)/(len(fn)+len(tp))), ensure_ascii=False))


if __name__ == "__main__":
    main()
