"""Conservative repair for plain tabular column under-declarations; never drop cells."""
import re


def _simple_row_spans(text):
    """Use native LaTeX for natural-width merged cells in regular-height tables."""
    if r"\multirow" not in text or re.search(
            r"\\(?:usepackage|RequirePackage)(?:\[[^]]*\])?\{[^}]*\bmultirow\b|"
            r"\\(?:providecommand|newcommand|def)\s*\{?\\multirow\b", text):
        return text

    def convert(m):
        count, value = int(m[1]), m[2]
        if count == 1:
            return "{"+value+"}"
        # One tabular row has the height of the array strut. The continuation
        # cells are already empty, so keep the group label centered over them.
        return (r"\raisebox{-"+f"{(count-1)/2:g}"+r"\normalbaselineskip}"
                r"[0pt][0pt]{"+value+"}")

    def table(m):
        if re.search(r"\\(?:begin|verb|multirow\s*\[)|(?<!\\)%", m[2]):
            return m[0]
        return m[1]+re.sub(r"\\multirow\s*\{([1-9]\d?)\}\s*\{\*\}\s*"
                           r"\{((?:[^{}\n]|\{[^{}\n]*\})+)\}",convert,m[2])+m[3]

    return re.sub(r"(\\begin\{tabular\}(?:\[[^\]]*\])?\s*\{[lcr| ]+\})(.*?)(\\end\{tabular\})",
                  table, text, flags=re.S)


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

    return _simple_row_spans(pat.sub(fix, text))
