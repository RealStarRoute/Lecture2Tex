"""Small, local repairs to thermal-transport and cycle examples."""
import json
from pathlib import Path
import re

_UNIT = re.compile(r"(?m)(?=^\\(?:chapter|(?:sub)*section|paragraph)\*?\{|^\\end\{document\})")
_SKIP = re.compile(r"辨析|判断正误|纠错|错误示例|有误|误以为|反例|原文|verbatim|lstlisting|minted|\\begin\{quote\}")
_MARK = re.compile(r"\\tsmarkcopy\{(\d{1,2}:\d\d(?::\d\d)?)\}")


def _speech(lecture):
    if not lecture:
        return []
    try:
        data = json.loads((Path(lecture) / "asr.json").read_bytes())
    except (TypeError, OSError, ValueError):
        return []
    if not isinstance(data, dict) or not isinstance(data.get("segments"), list):
        return []
    return [(int(s["start"]), s["text"]) for s in data["segments"]
            if isinstance(s, dict) and isinstance(s.get("text"), str)
            and type(s.get("start")) in (int, float) and 0 <= s["start"] < 86400]


def _seconds(clock):
    return sum(int(x)*60**i for i,x in enumerate(reversed(clock.split(":"))))


def _tag(t, text):
    h, rem = divmod(t, 3600)
    stamp = (f"{h}:" if h else "") + f"{rem//60:02}:{rem%60:02}"
    return rf"\tsmarkcopy{{{stamp}}}{{{text}}}"


def _restore(unit, spoken):
    # Add only a question or apparatus explicitly present in nearby speech.
    # No transcript text is inserted into TeX.
    marks = list(_MARK.finditer(unit))
    if not marks:
        return unit
    last = _seconds(marks[-1][1])
    body = re.sub(r"(?m)^% packets:[^\n]*\s*\Z", "", unit)
    if (re.search(r"绝热线.{0,6}不相交", unit) and "反证" in unit and "等温线" in unit
            and not re.search(r"思考|下方|下面|下侧", unit)
            and re.search(r"绝热线[^{}。]{0,8}相交。\}\s*\Z", body)):
        for t, msg in spoken:
            if (last < t < last+100 and re.search(r"思考.{0,24}等温线.{0,8}(?:下面|下方|下侧).{0,12}(?:如何|怎样).{0,4}证",msg)
                    and not re.search("不要|不必|取消|不用",msg)):
                question = _tag(t,"思考题：若所作的等温线在两条绝热线交点的下方，如何证明同一结论？")
                return body.rstrip() + "\n\n" + question + "\n\n" + unit[len(body):]
    if "制冷机" in unit and "制冷系数" in unit and not re.search(r"压缩机|换热器|节流",unit):
        for i,(t,msg) in enumerate(spoken):
            if "压缩机" not in msg or not re.search(r"制冷|四大件",msg):
                continue
            nearby = "".join(x for u,x in spoken[i:i+4] if t <= u < t+18)
            if not re.search(r"(?:两|2)个换热器.{0,12}毛细(?:管|芯)",nearby):
                continue
            for before, after in zip(marks, marks[1:]):
                if not t-70 < _seconds(before[1]) < t < _seconds(after[1]) < t+70:
                    continue
                prefix = unit[:after.start()]
                if not prefix.endswith("\n\n") or not re.search(r"(?:制冷系数|制冷机)",unit[after.end():after.end()+12]):
                    continue
                note = _tag(t, "典型蒸气压缩式制冷系统包括压缩机、两个换热器（蒸发器和冷凝器）及节流元件（如毛细管）。")
                return prefix + note + "\n\n" + unit[after.start():]
    return unit


def repair(tex: str, lecture=None) -> str:
    if not re.search(r"热扩散|热机|制冷|绝热线|内燃机", tex):
        return tex
    units = _UNIT.split(tex)
    spoken = _speech(lecture) if "制冷机" in tex or "绝热线" in tex else []
    for i,unit in enumerate(units):
        if _SKIP.search(unit):
            continue
        compact = re.sub(r"\s+|\\[,;!]", "",unit)
        # Compare the equations after dividing through by volumetric heat capacity.
        if (r"C\frac{\partialT}{\partialt}=\kappa" in compact
                and (r"\nabla^2T" in compact or r"\partialx^2" in compact)
                and "扩散系数" in unit):
            unit = re.sub(r"热扩散系数\s*\\\(\\kappa\\\)(?=\s*对应(?:粒子)?扩散系数)",
                          lambda _: r"热扩散系数 \(\kappa/C\)（热导率除以体积热容）",unit)
        if all(x in unit for x in ("热机","低温热源","高温热源",r"\eta")):
            unit = re.sub(r"(?<=[；。])温度越高[，、]效率越(?:好|高)。",
                          "冷源温度固定时，提高高温热源的温度可提高热机效率的理论上限。",unit)
        if "制热" in unit and "制冷系数" in unit and "空调" in unit:
            unit = re.sub(r"空调(?:用)?一度电可(?:转换|换来|得到)四度热量，约为三四倍的制冷效率[^。{}\\]{0,22}。",
                          "以供热系数为 4 的空调为例，每耗一度电从环境搬入相当于三度电的热量，合计供热相当于四度电。", unit)
        if "内燃机" in unit and "四冲程" in unit:
            unit = re.sub(r"内燃机的工作过程为(?:吸气|进气)、喷油、点燃、燃烧、膨胀做功、(?:放气|排气)，再吸气，分为两冲程与四冲程。",
                          "内燃机有两冲程和四冲程之分。典型四冲程依次为进气、压缩、做功（燃烧膨胀）和排气。",unit)
        if "飞机" in unit and "机翼" in unit:
            unit = re.sub(r"飞机(?:燃油|油)放在机翼中以平衡重量，迫降前(?:必须|需)放油。", "部分飞机将燃油储存在机翼油箱内。",unit)
            unit = unit.replace("机翼结冰会改变形貌，两侧速度差消失则升力消失。",
                                "机翼结冰会改变翼型，可能削弱升力。")
        units[i] = _restore(unit, spoken) if spoken else unit
    return "".join(units)
