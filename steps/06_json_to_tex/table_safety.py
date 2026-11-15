"""Conservative repair for plain tabular column under-declarations; never drop cells."""
import re


def repair_tabular_columns(text: str) -> str:
    # Only plain l/c/r tables. Complex specs, nested environments and multicolumn
    # need a real TeX parser, so leave them untouched rather than guessing.
    pat = re.compile(r"(\\begin\{tabular\}(?:\[[^\]]*\])?\s*\{)([lcr| ]+)(\})(.*?)(\\end\{tabular\})", re.S)

    def fix(m):
        head, spec, close, body, tail = m.groups()
        if re.search(r"\\(?:begin|multicolumn|multirow)\b", body):
            return m.group(0)
        body = re.sub(r"(?m)^\s*% \[autoheal\] (.*&.*)$", r"\1", body)
        counts = []
        for row in re.split(r"\\\\(?:\[[^\]]*\])?", body):
            row = re.sub(r"(?m)(?<!\\)%.*$", "", row)
            amps = len(re.findall(r"(?<!\\)&", row))
            if amps:
                counts.append(amps + 1)
        declared = len(re.findall(r"[lcr]", spec))
        # Require repeated evidence; one malformed row must not rewrite a table.
        width = max(counts, default=declared)
        if width <= declared or counts.count(width) < 2:
            return m.group(0)
        return head + spec + "c" * (width - declared) + close + body + tail

    return pat.sub(fix, text)
