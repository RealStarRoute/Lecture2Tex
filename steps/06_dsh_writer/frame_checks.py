"""Small evidence-gated checks for inertial-frame examples in lecture notes."""

import json
from pathlib import Path
import re


_BOUNDARY = re.compile(r"(?=\\(?:sub)*section\*?\{|\\end\{document\})")
_CAUTION = re.compile(
    r"反例|辨析|判断正误|错误|不正确|有误|误区|不成立|是否成立|误以为|请判断|原话|逐字|并非|不能认为"
    r"|\\begin\{(?:verbatim|quote|quotation|lstlisting|minted)\}|\\verb\b|%[^\n]*[\u4e00-\u9fff]")
_STAMP = re.compile(r"\\tsmarkcopy\{((?:\d{1,2}:)?\d{1,2}:\d{2})\}")


def _latitude(unit, flat):
    """The outward centrifugal force makes the supplementary angle at the tail."""
    angle = re.search(r"纬度(?:为|是)?\\\((\\(?:var)?phi)\\\)", flat)
    if not angle or "离心力" not in unit or "指向地心" not in unit or "自转轴向外" not in unit:
        return unit
    phi = angle[1]
    if (r"R\cos" + phi not in flat or not re.search(
            r"-2F_\{?\\text\{引\}\}?F_\{?\\text\{惯\}\}?\\cos" + re.escape(phi), flat)):
        return unit
    return re.sub(
        r"两力(?:的)?夹角为\s*\\\(" + re.escape(phi) + r"\\\)(?=，由余弦定理)",
        lambda _: rf"在非极点处，两力共起点时的夹角为 \(\pi-|{phi}|\)", unit)


def _centroid(unit, flat):
    """Zero horizontal force fixes velocity, not position. Qualify the equality."""
    if (not re.search(r"x_?\{?[Cc]\}?=\\frac\{m_1x_1\+m_2x_2", flat)
            or not re.search(r"=\\frac\{m_1x(?:_1'|'_1)\+m_2x(?:_2'|'_2)", flat)
            or re.search(r"初速|初始|静止|动量为零|动量为\s*\\\(0|匀速|质心系", unit)):
        return unit
    return re.sub(
        r"(?:水平(?:方向|上)不受外力|不受水平外力)，(?:则|故|因此)质心(?:的)?水平位置保持不变(?=[：。])",
        "不受水平外力，故质心水平速度不变。若初始水平总动量为零，则质心水平位置保持不变", unit)


def _wedge(unit, flat):
    """Infer the downward reaction on the wedge from the partner's vertical force."""
    if not re.search(r"斜面|楔块|三角形物块", unit) or not re.search(r"光滑|摩擦力均可忽略", unit):
        return unit
    force = re.search(r"(F_(?:N|\{N\}))\\cos(\\(?:alpha|theta|beta))-m_2g=", flat)
    if not force or "-" + force[1] + r"\sin" + force[2] + "+m_1a_1=0" not in flat:
        return unit
    return re.sub(
        r"(对\s*\\\(m_1\\\)[：，][^。%\n]{0,95}压力[^。%\n]{0,65}，)竖直方向重力与支持力平衡(?=，|。)",
        lambda m: m[1] + rf"竖直方向地面的支持力平衡重力和滑块压力的竖直分量 \({force[1]}\cos{force[2]}\)",
        unit)


def _equivalence(unit):
    # Leave the attributed historical statement in place, qualify the inference.
    if ("引力场" not in unit or "加速参考系" not in unit or "弱等效原理" not in unit
            or re.search(r"局部|潮汐|曲率|均匀引力|匀强|自由落体|小范围", unit)):
        return unit
    claim = re.compile(
        r"(?:由于宇宙中存在引力，其|引力的)(?:等效)?效果(?:都|均)可(?:以)?(?:折合成|等效为)相对运动的效果"
        r"(?:，所以找不到完全不受任何引力效果的绝对惯性系)?。")
    if not claim.search(unit) or "这就是弱等效原理" not in unit:
        return unit
    unit = unit.replace("这就是弱等效原理", "这里的等效限于局部、可忽略潮汐效应的情形")
    unit = claim.sub("弱等效原理指相同初始条件下试验物体自由落体的运动与其质量和组成无关。"
                     "一般引力场的潮汐效应不能靠选取加速参考系消除。", unit)
    return re.sub(r"加速度方向一致，不能由“后引力”随位置变化解释，",
                  "加速度方向一致，仅凭方向不能判断力的大小是否随位置变化，", unit)


def _seconds(stamp):
    return sum(int(n)*60**i for i, n in enumerate(reversed(stamp.split(":"))))


def _demo(lecture, unit):
    """Summarize only an attested three-axis counting demonstration in this time span."""
    marks = list(_STAMP.finditer(unit))
    if (not lecture or len(marks) < 2 or "加速度传感器" not in unit or "计步" not in unit
            or "电信号" not in unit or re.search(r"三轴|波形|周期|频率|步频|步数|跌倒", unit)):
        return unit
    lo, hi = _seconds(marks[0][1]), _seconds(marks[-1][1])
    if not 0 < hi-lo <= 600 or not unit[marks[-1].start():].rstrip().endswith("。}"):
        return unit
    try:
        data = json.loads((Path(lecture)/"asr.json").read_text(encoding="utf-8-sig"))
        segments = data.get("segments") if isinstance(data, dict) else None
        if not isinstance(segments, list):
            return unit
        evidence = [(float(t["start"]), t["text"]) for t in segments if lo <= float(t["start"]) <= hi]
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        return unit
    if (not evidence or any(not isinstance(text, str) for _, text in evidence)
            or any(x[0] > y[0] for x, y in zip(evidence, evidence[1:]))):
        return unit
    words = "".join(text for _, text in evidence).lower()
    axes = re.search(r"(?:三条|3条).{0,35}x\s*轴.{0,15}y\s*轴.{0,15}z\s*轴.{0,25}加速度", words)
    if (not axes or not re.search(r"波动.{0,160}周期.{0,50}频率.{0,70}(?:走多少步|步数|计步)", words[axes.end():])
            or re.search(r"(?<!是)不是|不能|不可|无关|无法|反例|错误|不准确", words[axes.start():])):
        return unit
    times = [t for t, text in evidence if "周期" in text]
    if len(times) != 1 or times[0] < _seconds(marks[-2][1]):
        return unit
    t = int(times[0])
    stamp = (f"{t//3600}:" if t >= 3600 else "") + f"{t//60%60:02}:{t%60:02}"
    note = ("课堂演示中，三条曲线分别记录三个坐标轴方向的加速度。"
            "从波动明显的曲线读出周期，取倒数得到运动频率，再结合步态估计步数。")
    if re.search(r"信号.{0,12}更强.{0,45}(?:警告|预警).{0,15}(?:摔倒|跌倒)", words):
        note += "异常强的信号还可作为跌倒预警的线索。"
    pos = marks[-1].start()
    if pos and unit[pos-1] not in "\r\n}":
        return unit
    return unit[:pos] + rf"\tsmarkcopy{{{stamp}}}{{{note}}}" + unit[pos:]


def repair(lecture, tex):
    """Preserve formulae and existing navigation marks; abstain on mixed evidence."""
    units = _BOUNDARY.split(tex)
    for i, unit in enumerate(units):
        if ("盘上观察者看到小球静止" in unit and "地面参考系中，转盘上小球" in unit
                and "加速度" in unit and "亦指向圆心" in unit and not re.search("反例|辨析|判断正误",unit)):
            unit = unit.replace(r"转盘参考系中，小球受拉力 $\vec{F}'_T$ 但加速度 $\vec{a}'=0$。",
                                r"向心加速度相对于地面，向心箭头应读作 $\vec{a}$。小球相对转盘静止，$\vec{a}'=0$。")
            units[i] = unit
        if _CAUTION.search(unit):
            continue
        flat = re.sub(r"\s+", "", unit)
        unit = _latitude(unit, flat)
        unit = _centroid(unit, flat)
        unit = _wedge(unit, flat)
        if (r"ma=k\Deltax+k\Deltax=2k\Deltax" in flat and "向右的加速度" in flat
                and "左侧弹簧被压缩" in flat and "右侧弹簧被拉伸" in flat):
            unit = unit.replace(r"随框架以加速度 $a$ 运动产生位移 $\Delta x$。",
                                r"框架向右加速，平衡位置相对框架左移。以左移为准，图中 $\Delta x$ 只取大小。")
        if "斜面" in unit and "压力分量" in unit and "惯性力" in unit and "滑块" in unit:
            unit = unit.replace("PPT：斜面受力示意图，标有支持力", "PPT：斜面受力示意图，标有滑块对斜面的压力")
        unit = _equivalence(unit)
        units[i] = _demo(lecture, unit)
    return "".join(units)
