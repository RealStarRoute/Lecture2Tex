r"""整板 OCR 打分：拿 ocr.json 跟人工（或初稿）真值比，出可比的数。

为什么不能直接比字符串
----------------------
同一块板，不同模型/提示词的「写法」差异远大于「识别」差异：
`\text{证：}` vs `证：`、`\leq` vs `\le`、`a_{n}` vs `a_n`、`\overline{\lim}` vs
`\varlimsup`、`$...$` vs `\(...\)`……直接算编辑距离，量到的全是格式噪声。

所以先把两边**规范化成同一套 token**（去格式、合并同义写法、括号 `{}` 只当
分组不计分，集合括号 `\{ \}` 保留），再算：

* **TER**（token error rate）= 编辑距离 / 真值 token 数 —— 越低越好，主指标；
* **中文召回**：真值里的汉字按 LCS 找回多少（文字部分）；
* **数学召回**：真值里的非汉字 token 按 LCS 找回多少（公式部分）；
* **关键记号**：上/下极限这类「丢了就意思全反」的记号，单独数命中。

用法
----
    python eval/board_ocr_score.py data/1/ocr_gt.json data/1/ocr.json
    python eval/board_ocr_score.py data/1/ocr_gt.json run_a/ocr.json run_b/ocr.json   # 多版本并排

ocr.json 是 collect_board_ocr.py 的汇总格式（lines[].image / text），同一板的
多个区域按出现顺序拼接。
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path

_CJK = re.compile(r"[\u3400-\u9fff]")

# 先整体替换的同义写法（顺序有关：长的在前）
_SYNONYMS: list[tuple[str, str]] = [
    (r"\varlimsup", " LIMSUP "), (r"\limsup", " LIMSUP "),
    (r"\varliminf", " LIMINF "), (r"\liminf", " LIMINF "),
    (r"\Longleftrightarrow", " ⇔ "), (r"\Leftrightarrow", " ⇔ "), (r"\iff", " ⇔ "),
    (r"\Longrightarrow", " ⇒ "), (r"\Rightarrow", " ⇒ "), (r"\implies", " ⇒ "),
    (r"\Leftarrow", " ⇐ "), (r"\Downarrow", " ⇓ "),
    (r"\leqslant", " ≤ "), (r"\leq", " ≤ "), (r"\le", " ≤ "),
    (r"\geqslant", " ≥ "), (r"\geq", " ≥ "), (r"\ge", " ≥ "),
    (r"\varepsilon", " ε "), (r"\epsilon", " ε "),
    (r"\cdots", " … "), (r"\ldots", " … "), (r"\dots", " … "),
    (r"\rightarrow", " → "), (r"\to", " → "),
    (r"\forall", " ∀ "), (r"\exists", " ∃ "), (r"\in", " ∈ "),
    (r"\infty", " ∞ "), (r"\square", " □ "), (r"\Box", " □ "),
    (r"\{", " ⦃ "), (r"\}", " ⦄ "), (r"\|", " | "),
    (r"\lbrace", " ⦃ "), (r"\rbrace", " ⦄ "),
]
_LIM_BAR = [
    (re.compile(r"\\overline\s*\{\s*\\lim\s*\}"), " LIMSUP "),
    (re.compile(r"\\underline\s*\{\s*\\lim\s*\}"), " LIMINF "),
    (re.compile(r"\\mathbb\s*\{\s*R\s*\}|\\mathbf\s*\{\s*R\s*\}|ℝ"), " ℝ "),
    (re.compile(r"\\d?frac"), r" \\frac "),
    (re.compile(r"\\boxed\s*\{\s*\}|\\blacksquare|\\qed"), " □ "),
]
_WRAPPERS = re.compile(r"\\(?:text|textbf|textit|mathrm|mathbf|mathit|operatorname|textrm|mbox)\s*\{")
_DROP_CMDS = re.compile(
    r"\\(?:left|right|big|Big|bigg|Bigg|displaystyle|limits|nolimits|quad|qquad|"
    r"hspace\{[^}]*\}|vspace\{[^}]*\}|,|;|:|!|\s)"
)
_ENV = re.compile(r"\\(?:begin|end)\s*\{[^}]*\}(?:\{[^}]*\})?")
_PREAMBLE = re.compile(r"\\documentclass(?:\[[^\]]*\])?\{[^}]*\}|\\usepackage(?:\[[^\]]*\])?\{[^}]*\}")
_PUNCT = re.compile(r"[\s，。,.、；;：:“”\"'‘’`$&~]|\\\\|\\\[|\\\]|\\\(|\\\)")
_FULLWIDTH = str.maketrans({"（": "(", "）": ")", "＜": "<", "＞": ">", "＝": "=", "｜": "|",
                            "＋": "+", "－": "-", "−": "-", "【": "[", "】": "]", "ε": "ε"})
_TOKEN = re.compile(r"\\[A-Za-z]+|LIMSUP|LIMINF|.")


def _unwrap(s: str) -> str:
    """\\text{…} → …（平衡括号；只剥包装，内容保留）。"""
    out, i = [], 0
    while True:
        m = _WRAPPERS.search(s, i)
        if not m:
            out.append(s[i:])
            return "".join(out)
        out.append(s[i:m.start()])
        depth, j = 1, m.end()
        while j < len(s) and depth:
            depth += {"{": 1, "}": -1}.get(s[j], 0)
            j += 1
        out.append(" " + s[m.end():j - 1] + " ")
        i = j


def canon(s: str) -> list[str]:
    s = s or ""
    s = re.sub(r"```[a-z]*", "", s)
    s = _PREAMBLE.sub(" ", s)
    s = _ENV.sub(" ", s)
    s = _unwrap(s)
    for rx, rep in _LIM_BAR:
        s = rx.sub(rep, s)
    s = s.replace("\\\\", " ")  # 换行 \\ 先去掉，否则下面会剩半个反斜杠
    for a, b in _SYNONYMS:
        guard = r"(?![A-Za-z])" if a[-1].isalpha() else ""  # 只给字母命令加词界
        s = re.sub(re.escape(a) + guard, b, s)
    s = _DROP_CMDS.sub(" ", s)
    s = s.translate(_FULLWIDTH)
    s = _PUNCT.sub("", s)
    s = s.replace("{", "").replace("}", "")
    return _TOKEN.findall(s)


def edit_distance(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i] + [0] * len(b)
        for j, y in enumerate(b, 1):
            cur[j] = min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y))
        prev = cur
    return prev[-1]


def lcs(a: list[str], b: list[str]) -> int:
    prev = [0] * (len(b) + 1)
    for x in a:
        cur = [0]
        for j, y in enumerate(b, 1):
            cur.append(prev[j - 1] + 1 if x == y else max(prev[j], cur[-1]))
        prev = cur
    return prev[-1]


KEY_TOKENS = ("LIMSUP", "LIMINF", "⇔", "∀", "∃", "\\sum", "\\frac", "\\sup")


def score_board(gt: str, hyp: str) -> dict:
    g, h = canon(gt), canon(hyp)
    gc = [t for t in g if _CJK.match(t)]
    hc = [t for t in h if _CJK.match(t)]
    gm = [t for t in g if not _CJK.match(t)]
    hm = [t for t in h if not _CJK.match(t)]
    keys = {}
    for k in KEY_TOKENS:
        n = g.count(k)
        if n:
            keys[k] = (min(n, h.count(k)), n)
    return {"n": len(g), "ed": edit_distance(g, h), "cjk": (lcs(gc, hc), len(gc)),
            "math": (lcs(gm, hm), len(gm)), "keys": keys, "hyp_n": len(h)}


def load_hyp(path: Path) -> dict[str, str]:
    doc = json.loads(path.read_text(encoding="utf-8"))
    by: dict[str, list[str]] = {}
    for ln in doc.get("lines", []):
        stem = Path(str(ln.get("image", ""))).stem
        by.setdefault(stem, []).append(str(ln.get("text") or ""))
    return {k: "\n".join(v) for k, v in by.items()}


def evaluate(gt: dict[str, str], hyp: dict[str, str]) -> dict:
    per = {stem: score_board(text, hyp.get(stem, "")) for stem, text in gt.items()}
    tot = {"n": 0, "ed": 0, "cjk": [0, 0], "math": [0, 0], "keys": {}}
    for r in per.values():
        tot["n"] += r["n"]
        tot["ed"] += r["ed"]
        for f in ("cjk", "math"):
            tot[f][0] += r[f][0]
            tot[f][1] += r[f][1]
        for k, (a, b) in r["keys"].items():
            x = tot["keys"].setdefault(k, [0, 0])
            x[0] += a
            x[1] += b
    return {"per": per, "total": tot}


def _pct(a: int, b: int) -> str:
    return f"{100 * a / b:5.1f}%" if b else "   — "


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="整板 OCR 打分（规范化 token 编辑距离）")
    ap.add_argument("gt", type=Path, help="真值 JSON（{boards: {板名: 文本}}）")
    ap.add_argument("hyps", type=Path, nargs="+", help="一个或多个 ocr.json")
    ap.add_argument("--per-board", action="store_true", help="逐板列 TER")
    ap.add_argument("--json", type=Path, help="把结果写到这里")
    args = ap.parse_args(argv)

    gt_doc = json.loads(args.gt.read_text(encoding="utf-8"))
    gt = gt_doc["boards"]
    if gt_doc.get("status", "").startswith("draft"):
        print(f"  ⚠️ 真值状态 {gt_doc['status']}：未经人工复核，只宜做版本间相对比较\n")

    def label(h: Path) -> str:  # run_x/ocr.json → run_x；其它用文件名
        return h.parent.name if h.name == "ocr.json" else h.stem

    results = {label(h): evaluate(gt, load_hyp(h)) for h in args.hyps}
    w = max(len(k) for k in results)
    print(f"  {'输出':<{w}}  {'TER↓':>6}  {'中文召回':>8}  {'数学召回':>8}  关键记号（命中/真值）")
    for name, r in results.items():
        t = r["total"]
        keys = "  ".join(f"{k}:{a}/{b}" for k, (a, b) in t["keys"].items())
        print(f"  {name:<{w}}  {_pct(t['ed'], t['n'])}  {_pct(*t['cjk']):>8}  {_pct(*t['math']):>8}  {keys}")
    if args.per_board:
        print()
        stems = list(gt)
        print("  " + "板".ljust(12) + "".join(f"{n[-14:]:>16}" for n in results))
        for s in stems:
            print("  " + s.ljust(12) + "".join(
                f"{_pct(r['per'][s]['ed'], r['per'][s]['n']):>16}" for r in results.values()))
    if args.json:
        args.json.write_text(json.dumps(results, ensure_ascii=False, indent=1), encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
