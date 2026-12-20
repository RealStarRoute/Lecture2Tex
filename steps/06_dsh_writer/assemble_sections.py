"""DSH workspace utility. No model requests, command execution or external dependencies."""
from pathlib import Path
import json
import re
import sys


def assemble(root: Path, status_only=False):
    ws = root / "workspace"
    files = sorted((ws / "sections").glob("*.tex"))
    expected = set(range(1, len((ws / "evidence/index.txt").read_text(encoding="utf8").splitlines())))
    coverage = {}
    pieces = []
    for path in files:
        body = path.read_text(encoding="utf8").strip()
        mark = re.match(r"%\s*packets:\s*(\d+)\s*-\s*(\d+)\s*$", body.split("\n", 1)[0])
        if not mark or not any(s.strip() and not s.strip().startswith("%") for s in body.splitlines()):
            raise ValueError(f"{path.name} 缺正文或首行 % packets: 1-3")
        first, last = map(int, mark.groups())
        if not 1 <= first <= last <= len(expected):
            raise ValueError(f"{path.name} 包号越界")
        for n in range(first, last+1):
            if n in coverage:
                raise ValueError(f"重复覆盖第{n}包")
            coverage[n] = path.name
        pieces.append(body)
    missing = sorted(expected - coverage.keys())
    progress = {"sections": [p.name for p in files], "missing": missing}
    (ws / "progress.json").write_text(json.dumps(progress, ensure_ascii=False), encoding="utf8")
    if status_only:
        return progress
    if not files or missing:
        raise ValueError(f"尚未覆盖 {missing}")
    header = (root / "template/preamble.tex").read_text(encoding="utf8")
    tex = "\n\n".join([header, *pieces, r"\end{document}"]) + "\n"
    if tex.count(r"\begin{document}") != 1 or tex.count(r"\end{document}") != 1:
        raise ValueError("章节只能包含正文")
    tmp = root / "output/notes.tex.tmp"
    tmp.write_text(tex, encoding="utf8")
    tmp.replace(tmp.with_suffix(""))
    return progress


if __name__ == "__main__":
    print(assemble(Path(__file__).resolve().parent.parent, "--status" in sys.argv))
