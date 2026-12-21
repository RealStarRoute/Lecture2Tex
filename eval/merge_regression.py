"""对已人工核验的整讲合稿做回归。只读取外部夹具，不执行讲义或模型输出。
python eval/merge_regression.py cases.json
每例指定原始合稿路径、SHA256 及逐行核准的修订后摘要。比较完整输出，不以没有报错为通过。
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "steps/06_dsh_writer"))
import efficient_writer as writer


def digest(text):
    return hashlib.sha256(text.encode("utf8")).hexdigest()


def check(text, manifest, transform):
    if digest(text) != manifest["source_sha256"]:
        raise ValueError("原稿与标注版本不一致")
    before = text.split("\n")
    expected = {int(line): sha for line, sha in manifest["expected_lines"].items()}
    if any(not 1 <= line <= len(before) or digest(before[line-1]) == sha
           for line, sha in expected.items()):
        raise ValueError("修订位置无效或标注未改变原文")
    fixed = transform(text)
    after = fixed.split("\n")
    if len(before) != len(after):
        raise ValueError("行数变化，必须重新逐段核验")
    missed = []
    unexpected = []
    for i, (old, new) in enumerate(zip(before, after), 1):
        if i in expected:
            if digest(new) != expected[i]:
                missed.append(i)
        elif new != old:
            unexpected.append(i)
    stable = transform(fixed) == fixed
    return dict(lines=len(before), required=len(expected), missed=missed,
                unexpected=unexpected, stable=stable, ok=stable and not missed and not unexpected)


def replay(path):
    cases = json.loads(path.read_text("utf8"))
    if not cases:
        raise ValueError("缺少核准样本")
    results = []
    for case in cases:
        raw = (path.parent / case["source"]).read_text("utf8")
        result = check(writer.sync_grouped_figures(raw), case, writer.reconcile_definitions)
        results.append(result)
    return results


if __name__ == "__main__":
    results = replay(Path(sys.argv[1]))
    print(json.dumps(results, indent=2))
    raise SystemExit(0 if all(r["ok"] for r in results) else 1)
