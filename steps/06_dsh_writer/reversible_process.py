"""Narrow clarifications for irreversible processes and embedded slide exercises."""
import json
import re
from pathlib import Path


_CAUTION = re.compile(r"判断|错误|反例|误区|辨析|是否|[？?]|反驳|不正确|误说|误解|原话|引文|不成立|有误")
_DIRECT = r"(?m)(?:^|(?<=。)|(?<=\}\{))"
_WORK = re.compile(
    _DIRECT + r"功转(?:化)?为热的过程是不可逆的?，这(?:就)?是热力学第二定律的开尔文表述。"
)
_SLOW = re.compile(
    _DIRECT + r"若(?:该|此)?过程无限慢，即为准静态过程，则\s*"
    r"(\\\(\s*A_1\s*=\s*p\s*\\Delta\s*V\s*=\s*A_2\s*\\\))\s*，耗散为零，过程可逆。"
)
_EXERCISE = re.compile(
    r"(?:讨论[：:]?)?(?:[0-9]+[)）.、])?(?:也)?可(?:以)?设计其[他它](?:的)?"
    r"路径(?:过程)?来?计算[（(](?:课后)?作业[：:]?([1-9][0-9]?)[-－–]([1-9][0-9]{0,2})[）)]。?"
)


def _assignment(tex, lecture):
    end = re.search(r"(?m)^[ \t]*\\end\{document\}\s*\Z", tex)
    if not end or not lecture or "自由膨胀" not in tex or "熵" not in tex:
        return tex
    try:
        source = json.loads((Path(lecture) / "fuse.json").read_bytes())
    except (OSError, ValueError, TypeError):
        return tex
    if not isinstance(source, dict) or not isinstance(source.get("sections"), list):
        return tex
    body = re.sub(r"(?m)%.*$", "", tex[:end.start()]).split(r"\begin{document}")[-1]
    refs = re.sub(r"\s+", "", body).replace("–", "-").replace("－", "-")
    found = {}
    for sec in source["sections"]:
        if not isinstance(sec, dict) or not isinstance(sec.get("blocks"), list):
            continue
        boards = {}
        for b in sec["blocks"]:
            if (isinstance(b, dict) and isinstance(b.get("board"), str) and b["board"]
                    and isinstance(b.get("text"), str) and str(b.get("src")).startswith("ocr:")):
                boards.setdefault(b["board"], []).append(b)
        for items in boards.values():
            evidence = "".join(re.sub(r"\s+", "", b["text"]) for b in items)
            if ("自由膨胀" not in evidence or "熵变" not in evidence or "可逆等温" not in evidence
                    or re.search(r"作废|更正|不用|不必|上次|无需|选做|取消|不做|不要求|[?？]", evidence)):
                continue
            for b in items:
                m = _EXERCISE.fullmatch(re.sub(r"\s+", "", b["text"]))
                t = b.get("t")
                if m and type(t) in (int, float) and 0 <= t < 86400:
                    found.setdefault("-".join(m.groups()), int(t))
    if len(found) != 1:
        return tex
    ref, t = next(iter(found.items()))
    if re.search(r"(?<![0-9])" + re.escape(ref) + r"(?![0-9])", refs):
        return tex
    h, rem = divmod(t, 3600)
    stamp = (f"{h}:" if h else "") + f"{rem//60:02}:{rem%60:02}"
    heads = re.findall(r"(?m)^\\(?:sub)*section\*?\{([^{}]+)\}", body)
    nl = "\r\n" if "\r\n" in tex else "\n"
    insert = ""
    if not heads or not re.fullmatch(r"(?:课后)?作业(?:与预习)?", heads[-1]):
        insert = (r"\subsection" if heads else r"\section") + "{作业与预习}" + nl*2
    insert += rf"\tsmarkcopy{{{stamp}}}{{作业 {ref}：另选一条可逆路径，计算自由膨胀前后两平衡态的熵差。}}"
    return tex[:end.start()].rstrip("\r\n") + nl*2 + insert + nl*2 + tex[end.start():]


def repair(tex: str, lecture=None) -> str:
    def clarify(m):
        before = tex[max(0, m.start()-800):m.start()]
        after = tex[m.end():m.end()+65]
        if "%" in before.rsplit("\n", 1)[-1] or _CAUTION.search(before[-65:] + after):
            return m[0]
        if m.re is _WORK:
            return ("若唯一效果是把功完全转为传给单一热源的热量，这一过程不可逆，"
                    "否则逆过程将违反热力学第二定律的开尔文表述。")
        if "活塞" not in before or "压缩" not in before or "膨胀" not in before:
            return m[0]
        return (f"在无摩擦且无其他耗散的准静态极限下，对同一微小体积变化有 {m[1]}，"
                "过程可逆。仅让活塞运动得慢并不能排除摩擦耗散。")

    tex = _WORK.sub(clarify, tex)
    tex = _SLOW.sub(clarify, tex)
    return _assignment(tex, lecture)
