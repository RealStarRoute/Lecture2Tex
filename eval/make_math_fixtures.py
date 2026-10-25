#!/usr/bin/env python3
r"""生成多类型数学互证测试集：ASR + 板级 OCR + 金标时间。

用法：
    python eval/make_math_fixtures.py data/math_cases_1018
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

CASES = [
    ("映射符号", "f: X \\to Y", "formula",
     "设 f 是从 X 到 Y 的一个映射"),
    ("量词", "\\forall x \\in X,\\ \\exists! y \\in Y,\\ f(x)=y", "formula",
     "任意 x 属于 X，存在唯一的 y 属于 Y，使得 f x 等于 y"),
    ("分数", "\\frac{a}{b}", "formula", "b 分之 a"),
    ("上标", "x^2+1", "formula", "x 平方加一"),
    ("反函数", "f^{-1}(5)=\\{2,-2\\}", "formula",
     "f 逆五等于正负二"),
    ("集合包含", "A \\subset B", "formula", "A 是 B 的子集"),
    ("希腊字母", "\\alpha+\\beta", "formula", "阿尔法加贝塔"),
    ("极限", "\\lim_{n\\to\\infty} a_n", "formula",
     "n 趋于无穷时 a n 的极限"),
    ("求和", "\\sum_{i=1}^n i", "formula", "从一加到 n 的求和"),
    ("矩阵", "\\begin{pmatrix}1&2\\\\3&4\\end{pmatrix}", "formula",
     "矩阵 一 二 三 四"),
    ("分段函数", "\\begin{cases}x>0\\\\x<1\\end{cases}", "formula",
     "x 大于零，x 小于一"),
    ("中英混排", "定义域：X，值域：Y", "text",
     "这里 X 叫定义域，Y 叫值域"),
    ("积分", "\\int_0^1 x^2\\,dx", "formula",
     "从零到一 x 平方的积分"),
    ("根号", "\\sqrt{x+1}", "formula", "根号 x 加一"),
]


def main(argv: list[str] | None = None) -> int:
    out = Path(argv[1] if argv and len(argv) > 1 else "data/math_cases_1018")
    out.mkdir(parents=True, exist_ok=True)
    (out / "board_ocr").mkdir(exist_ok=True)
    segs: list[dict] = []
    boards: list[dict] = []
    gold: list[dict] = []
    for i, (name, latex, kind, spoken) in enumerate(CASES, 1):
        t_done = float(i * 60)
        image = "b%02d.png" % i
        boards.append({"image": image, "t_start": max(0.0, t_done - 50),
                       "t_done": t_done, "state_id": i})
        a0, a1 = t_done - 30, t_done - 12
        b0, b1 = t_done - 12, t_done - 4
        segs.append({"start": a0, "end": a1, "text": spoken})
        segs.append({"start": b0, "end": b1, "text": "这里注意这个结论"})
        doc = {"schema_version": 1, "image": image, "regions": [{
            "id": "r001", "bbox": [20, 20, 1180, 120], "kind": kind,
            "text": latex, "latex": latex if kind == "formula" else None,
            "source": "spotting",
        }]}
        (out / "board_ocr" / ("b%02d.board_ocr.json" % i)).write_text(
            json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
        gold.append({"case": name, "line": "B%03dL001" % i,
                     "t": [a0, b1], "text": latex, "kind": kind})
    (out / "asr.json").write_text(json.dumps({
        "text": "数学多类型互证测试集", "language": "zh",
        "duration": len(CASES) * 60.0 + 10.0, "segments": segs,
    }, ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "boards.json").write_text(json.dumps(
        {"video": "math_cases.mp4", "boards": boards},
        ensure_ascii=False, indent=2), encoding="utf-8")
    (out / "gold.json").write_text(json.dumps(
        {"items": gold}, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"生成 {len(CASES)} 个数学样本 → {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
