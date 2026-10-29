#!/usr/bin/env python3
"""讲义成品体检：比较两份 notes.tex（及其 PDF）时用的硬指标。

不评文采，只数「明显坏了」的东西——这些都是 2026-10-28 在 data/1 上实际遇到过的：

- 节数、重复节标题（同一知识点写了几遍）
- 被 ⑦ autoheal 注释掉的行、被 ⑥ 守卫丢掉的「板书碎片」行（内容丢失）
- 行间公式数（守卫 bug 会把它们清零）
- 转录腔残留（对吧/是吧/我们来看…）、「待核对」标注
- PDF 页数、时间锚点行数（竖排 bug 会让页数虚胖）

用法：
    python eval/notes_check.py old/notes.tex new/notes.tex [--pdf old.pdf new.pdf]
"""
from __future__ import annotations

import argparse
import re
from collections import Counter
from pathlib import Path

FILLERS = ("对吧", "是吧", "对不对", "我们来看", "我们先看", "大家注意", "这个这个", "就是说")


def check(tex: str) -> dict:
    titles = re.findall(r"\\section\*?\{([^{}]*)\}", tex)
    norm = [re.sub(r"\s+", "", t).lower() for t in titles]
    dup = sum(c - 1 for c in Counter(norm).values() if c > 1)
    body = "\n".join(ln for ln in tex.split("\n") if not ln.lstrip().startswith("%"))
    # 时间标签点开层里是讲话原话（故意保留口语），不算正文
    body = re.sub(r"\\tstamp\{[^{}]*\}\{[^{}]*\}", "", body)
    display = (len(re.findall(r"\\\[", body)) + body.count("$$") // 2
               + len(re.findall(r"\\begin\{(?:align|equation|gather)\*?\}", body)))
    return {
        "节数": len(titles),
        "重复节标题": dup,
        "autoheal 注释行": tex.count("% [autoheal]"),
        "守卫丢弃碎片行": sum(int(n) for n in re.findall(r"已省略 (\d+) 行", tex)),
        "公式补录跳过": tex.count("公式补录跳过"),
        "行间公式": display,
        "定理类环境": len(re.findall(r"\\begin\{(?:theorem|definition|proposition|example|"
                                   r"lemma|corollary|remark|proof)\}", body)),
        # 「也就是说/这就是说」是书面语，不算
        "转录腔残留": sum(len(re.findall(("(?<![也这那])" if w == "就是说" else "")
                                     + re.escape(w), body)) for w in FILLERS),
        "待核对": body.count("待核对"),
        "插图": body.count("\\includegraphics"),
        "白底纸面图": len(re.findall(r"\\includegraphics[^{}]*\{[^{}]*_clean\.png\}", body)),
    }


def pdf_pages(path: Path) -> int | None:
    try:
        import pymupdf as fitz
    except ImportError:
        try:
            import fitz  # type: ignore
        except ImportError:
            return None
    return fitz.open(str(path)).page_count


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("tex", nargs="+")
    ap.add_argument("--pdf", nargs="*", default=[])
    ap.add_argument("--labels", nargs="*", default=[])
    args = ap.parse_args(argv)
    rows = [check(Path(t).read_text(encoding="utf-8")) for t in args.tex]
    labels = args.labels or [Path(t).parent.name + "/" + Path(t).name for t in args.tex]
    for i, p in enumerate(args.pdf[:len(rows)]):
        rows[i]["PDF 页数"] = pdf_pages(Path(p))
    keys = list(rows[0])
    w = max(len(k) for k in keys) + 2
    print("".ljust(w) + "".join(lb[:22].rjust(24) for lb in labels))
    for k in keys:
        print(k.ljust(w) + "".join(str(r.get(k, "")).rjust(24) for r in rows))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
