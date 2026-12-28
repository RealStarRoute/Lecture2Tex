"""有物理条件或图像证据的局部陈述修正；不改独立公式和一般引文。"""
from pathlib import Path
import re


def _vortex_directions(lecture, before):
    """Use only an adjacent local graphic with three red centers and opposed yellow arrows."""
    if lecture is None:
        return
    ref = re.search(r"\\includegraphics(?:\[[^\]\n]*\])?\{pictures/([\w.-]+\.png)\}[^\n]*\n(?:[^\n]*\n)?\\end\{center\}\s*$", before)
    begin = before.rfind(r"\begin{center}")
    if (not ref or begin < 0 or ref.start() < begin or before.count(r"\includegraphics", begin) != 1
            or re.search("rotate|angle|reflect|trim|clip|scale", before[begin:ref.start(1)])):
        return
    try:
        from PIL import Image
        import cv2
        import numpy as np
    except (ImportError, OSError):
        return
    try:
        root = Path(lecture).resolve()
        file = (root / 'pictures' / ref[1]).resolve(strict=True)
        if file.parent != root / 'pictures' or file.name != ref[1] or not file.is_file():
            return
        with Image.open(file) as image:
            if image.format != 'PNG' or image.width * image.height > 5_000_000:
                return
            if image.mode not in ("RGB","RGBA") or (image.mode == "RGBA" and image.getextrema()[3][0] < 255):
                return
            r, g, b = np.asarray(image.convert("RGB"), dtype=np.int16).transpose(2, 0, 1)
    except (OSError, RuntimeError, ValueError, Image.DecompressionBombError):
        return

    def components(mask):
        return cv2.connectedComponentsWithStats(mask.astype("uint8"))[2][1:]

    # A laser pointer or other red mark outside the center row is not a vortex.
    height, width = r.shape
    centers = sorted((x+w/2, y+h/2) for x,y,w,h,n in components((r>120)&(g<70)&(r-b>40))
                     if 6 <= min(w,h) and max(w,h) <= width/25 and .65 < w/h < 1.5 and n >= 24
                     and .25*height < y+h/2 < .7*height)
    if len(centers) != 3 or max(y for _,y in centers)-min(y for _,y in centers) > .15*height:
        return
    gap = min(centers[i+1][0]-centers[i][0] for i in range(2))
    if not .15*width < gap < .43*width:
        return

    yellow = (g>130)&(r>130)&(b<90)
    arrows = []
    for x,y,w,h,n in components(yellow):
        if not (9 <= w <= gap/5 and h >= 3 and w >= 1.8*h and n >= 14):
            continue
        # A shaft alone is not enough. The wider arrowhead must be unambiguous.
        cols = yellow[y:y+h,x:x+w].sum(axis=0)
        left, right = cols[:w//2].max(), cols[-(w//2):].max()
        if abs(left-right) >= 2 and max(left,right) >= min(left,right)*1.5:
            arrows.append((x+w/2,y+h/2,1 if right>left else -1))
    result = []
    for cx,cy in centers:
        for sign in (1,-1):
            votes = [direction*sign for x,y,direction in arrows
                     if abs(x-cx) < .2*gap and .05*height < (cy-y)*sign < .4*height]
            if len(votes) < 2 or abs(sum(votes)) < .6*len(votes):
                return
            if sign == 1:
                result.append(sum(votes)>0)
            elif result[-1] != (sum(votes)>0):
                return
    return tuple(result)


# Accept only self-contained affirmative prose. Do not touch displayed equations,
# counterfactuals, attributed statements, or claims followed by qualifications.
_UNCERTAIN = re.compile(r"[?？“”‘’「」《》\"!！]|错误|误区|反例|假设|下列|是否|若非|并非|难道|哪|吗|对错|说法|认为是|有人|判断题|未必|不一定|能否|为何|为什么|其实|不对|不成立")
_VORTEX = re.compile(
    r"(图中黄色箭头(?:阵列)?表示流速场[：，](?:左侧(?:与|和|、)右侧|左右两侧)(?:区域)?(?:的)?箭头(?:呈|为))"
    r"([逆顺]时针)(旋转，(?:中间|中部)(?:区域)?(?:的)?箭头(?:呈|为))([逆顺]时针)(旋转，红色星号(?:标出|标记)三个涡旋中心。)")
_FLOW = re.compile(r"其中\s*\\\(\\Delta\s*S_1\s*v_1\\\)\s*[与和、]\s*\\\(\\Delta\s*S_2\s*v_2\\\)\s*"
                   r"(?:代表|表示)同一块液体，体积相等。")
_FLUID = r"(?:许多)?(?:常见)?流体(?:（如[^（）。，]+）)?"
_GRAVITY = re.compile(r"(?:进动方向(?:由|取决于)(?:外)?力矩(?:和自转角速度的方向共同决定)?。)?若(?:使|让)?陀螺(?:反向自转|自转反向|自转反转)，"
                      r"(?:则\s*)?(?:\\\(\\vec\s*L\\\)\s*反向，)?"
                      r"\\\(\\mathrm\s*d\\vec\s*L\\\)\s*(?:[及与和]\s*\\\(\\omega_\{\\mathrm\s*p\}\\\)\s*)?"
                      r"(?:随之|也)?(?:反号|反向)，进动方向(?:反转|反向)。")



# v Δt measures the displacement along the ray. When the base is the
# projection normal to the ray it really IS the height, so insist on ΔS
# being the original surface element and an explicit oblique prism.
_AREA = r"\\\(\\Delta\s*S\\\)"
_PATH = r"\\\(v\s*(?:\\,|\\cdot)?\s*\\Delta\s*t\\\)"
_WALL = re.compile(r"(?:墙面|壁面|器壁|墙壁)(?:上)?(?:取|选取|取一|选一)(?:一个|一)?(?:面积元|面元|小面元)\s*" + _AREA)
_BASE = r"(?:以|取)\s*" + _AREA + r"\s*(?:作为|为)底(?:面)?"
_HINT = re.compile(
    r"(?P<head>提示[：:][^。\n]{0,54}?" + _BASE +
    r"[，、](?:(?:以|取)?\s*\\\(v\\\)\s*(?:为轴线|为轴|方向为轴线)[，、])?"
    r"(?:以|取)?\s*" + _PATH + r"\s*(?:作为|为))高(?:度)?"
    r"(?=[，、](?:作|构造|画出|做)(?:一个|一)?斜(?:柱体|棱柱))")
_HEIGHT = re.compile(
    r"((?:斜)?(?:柱体|棱柱))(?:的)?高(?:度)?((?:为|是|等于)\s*" + _PATH +
    r"，底(?:面)?在垂直于(?:入射)?速度方向上的投影(?:面积)?为\s*\\\(\\Delta\s*S\\(?:sin|cos)[^。]{1,28}?\\\)，"
    r"(?:故|所以)(?:该)?(?:斜)?(?:柱体|棱柱)体积为[^。]{1,120}。?)")


def _beam_hint(m):
    problem = m[0]
    if (_UNCERTAIN.search(problem) or "分子" not in problem or "碰撞" not in problem
            or re.search("投影|法向速|法线速度|垂直分量|速度分量|正入射", problem)):
        return problem

    def edit(hint):
        if not _WALL.search(hint["head"]):
            return hint[0]
        return hint["head"] + r"斜棱长（垂直高度为法向速率 \(|v_n|\) 乘以 \(\Delta t\)）"

    return _HINT.sub(edit, problem)


def _beam_and_heat(s, before, after):
    if "柱体" in s or "棱柱" in s:
        height = _HEIGHT.fullmatch(s)
        near = before[-380:]
        if (height and _WALL.search(near) and "分子" in near
                and re.search(_BASE + r"[，、]沿(?:入射)?速度方向(?:的)?长(?:度)?为\s*" + _PATH
                              + r"\s*的斜(?:柱体|棱柱)", near)
                and not re.search("改取|改用|投影为底|速度分量|法向速|错误|不对|并非", near)):
            return height[1] + "沿入射方向的斜棱长" + height[2]

    if re.fullmatch(r"(?:故|因此|所以)?内能(?:的)?(?:增量|变化量|增加量)(?:为末态内能减(?:去)?初态内能|为|等于)?[：:]", s):
        # Restrict this to the very same problem and its equipartition
        # solution. A reacting system's full change requires energy references.
        task = before.rsplit(r"\begin{problem}", 1)
        if len(task) != 2 or task[1].count(r"\end{problem}") != 1:
            return s
        question, solution = task[1].split(r"\end{problem}")
        if (re.search(r"分解(?:成|为|生成)|发生分解", question)
                and re.search(r"\\(?:to|rightarrow|longrightarrow|ce\{)|分解(?:成|为)[^。\n]{1,45}(?:气|分子|原子)", question)
                and re.search(r"(?:不计|忽略|不考虑)(?:分子)?振动(?:自由度|能)", question+solution)
                and "平动自由度" in solution and "转动自由度" in solution
                and not re.search(r"化学能|化学键|反应热|键能|反应能|基态能|零点能|生成焓|热内能|仅计|只计|只考虑|不分解|未分解|能量零点", task[1])
                and re.match(r"\s*\\\[\s*\\Delta\s*U\s*=", after)
                and re.search(r"(?:RT|R\\cdot.*?T)", after.split(r"\]", 1)[0])):
            return "此处仅计分子平动和转动对内能的贡献。求实际分解反应的总内能变化还需考虑反应物与生成物的基态能差等。按此模型，" + s
    return s


def _maxwell_shape(sentence, before):
    """Read the mass and temperature notation from the directly preceding dimensional law."""
    if "最概然速率" not in sentence or "麦克斯韦" not in before or _UNCERTAIN.search(before[-240:]):
        return sentence
    if re.search(r"无量纲|归一化速率|约化速率|低速|近似|%|\\(?:begin|end)\{(?:verbatim|lstlisting|minted)\}",
                 before[-400:]):
        return sentence
    claim = re.fullmatch(
        r"(?:其中|由于)?\s*\\\(f\(v\)\s*\\propto\s*v\^2\\\)，(?:又|同时)(?:含有?|包含)因子\s*"
        r"\\\(e\^\{-v\^2\}\\\)(，(?:故|因此).{0,80}最概然速率。)", sentence)
    if not claim:
        return sentence
    compact = re.sub(r"\s+|\\[,;!]|\\(?:left|right)", "", before)
    law = re.search(
        r"\\\[f\(v\)=4\\pi\(\\frac\{(m(?:_0)?)\}\{2\\pi(k(?:_B)?)T\}\)\^\{3/2\}"
        r"(e\^\{-\\frac\{\1v\^2\}\{2\2T\}\})v\^2[.,]?\\\]$", compact)
    if not law:
        return sentence
    return rf"其中 \(f(v)\propto v^2{law[3]}\)" + claim[1]


def _shell_width(tex):
    """In a velocity-space caption dv is the radial increment, not the shell volume."""
    if "体积元" not in tex:
        return tex

    def describe(match):
        before = tex[max(0, match.start()-700):match.start()]
        after = tex[match.end():match.end()+360]
        context = before + match[0] + after
        if ("速度空间" not in before or _UNCERTAIN.search(context)
                or re.search(r"%|\\(?:chapter|(?:sub)*section|paragraph)\b|无量纲|二维|反例|verbatim|lstlisting|minted", context)):
            return match[0]
        compact = re.sub(r"\s+|\\[,;!]", "", after)
        if r"厚度为\(dv\)" not in compact or r"球壳体积元\(4\piv^2dv\)" not in compact:
            return match[0]
        return match[1] + r"速度空间中半径为 $v$、厚度为 $dv$ 的球壳，体积元为 $4\pi v^2\,dv$。"

    return re.sub(
        r"(?m)^(\\\\\[[^\]\n]+\]\{\\small\\textbf\{图\s*\d+\}\\quad\s*PPT[：:]\s*)"
        r"速度空间示意图，展示球壳层?体积元\s*\$dv\$\s*与速率\s*\$v\$\s*的关系。", describe, tex)


def _repair(s, before, after, lecture):
    if len(s) > 360 or _UNCERTAIN.search(s):
        return s
    if r"e^{-v^2}" in s and "最概然速率" in s:
        return _maxwell_shape(s, before)
    if _GRAVITY.fullmatch(s) and "重力矩" in before and not re.search("反向力矩|重力矩反向|支点改变|外力矩反向", before):
        return (r"固定支点，仅考虑重力矩。在相同姿态下反转陀螺自转，重力矩不变，故 \(\mathrm d\vec L=\vec M\,\mathrm dt\) 不反向。"
                r"高速自转、匀速进动近似下 \(\vec L\) 反向，由 \(\vec M=\vec\Omega_{\rm p}\times\vec L\) 可知进动方向反转。")
    speed = re.fullmatch(r"平均速度的?(?:大小|模长?)(?:与|和|跟)平均速率(?:不等|不相等|不同)(；瞬时速度的大小与瞬时速率相等)?。", s)
    if speed:
        return "平均速度的大小不超过平均速率，沿直线不折返时取等号" + (speed[1] or "") + "。"
    axis = re.fullmatch(r"(?:在)?定轴转动(?:中|时)，?角动量(?:沿轴|沿转轴|的轴向)的?分量(?:保持不变|不变|守恒)"
                        r"(；进动中自转轴本身可以改变方向，角动量方向随之改变)?。", s)
    if axis:
        return "定轴转动中，只有合外力矩沿轴的分量为零时，角动量沿轴的分量才保持不变" + (axis[1] or "") + "。"
    if re.fullmatch(r"(?:定轴转动中，)?力矩(?:所做的功|的功|做功)(?:可写成|为|等于|是)力矩(?:乘以|乘)(?:角度的变化|转角|角位移)。", s):
        return r"定轴转动中，力矩的功为 \(\int M_z\,\mathrm d\theta\)，轴向力矩恒定时即为 \(M_z\Delta\theta\)。"
    if re.fullmatch(r"质心运动定理：质点系的运动可(?:以)?描述为质心的运动(?:，质心加速度等于合外力除以总质量)?[：。]", s):
        return re.sub("质点系的运动可(?:以)?描述为质心的运动", "质心运动描述质点系整体的平动", s)
    if re.fullmatch(r"(?:相对运动：)?经典力学中不同参考系的位移、速度、加速度关系为伽利略变换(?:，是线性叠加，需注意角标对应关系，不可搞反)?。", s):
        return s.replace("不同参考系", "坐标轴平行、相互匀速平移的惯性系")
    if re.fullmatch(r"(?:由于瞬心是瞬时的，套用该定理须注意其适用条件：)?瞬心(?:的)?加速度(?:不为零|非零)时，"
                    r"对瞬心的角动量定理需(?:要)?计入瞬心平动带来的附加项。", s):
        return (r"平面运动中，在惯性系取几何瞬心 \(O\)，用绝对动量计算角动量，有"
                r" \(\vec M_O=\mathrm d\vec L_O/\mathrm dt+\vec v_O\times\vec P\)。"
                r"这里 \(\vec v_O\) 是瞬心位置的迁移速度，\(\vec P\) 是总动量；不能只凭接触点的加速度判断修正项。")
    if (re.fullmatch(r"(?:结合势能，)?摩擦力是非保守力，其余为保守力。", s)
            and re.search(r"(?:常见)?作用力：重力、引力、弹力、摩擦力。\}\s*$",before)):
        return "在固定引力场和理想弹性模型中，重力、万有引力和理想弹力为保守力；滑动摩擦力一般为非保守力。"
    if _FLOW.fullmatch(s):
        return re.split("代表|表示",s)[0] + r"是两截面的体积流量。定常不可压缩流动中二者相等，乘以同一时间间隔 \(\Delta t\) 即得相等的通过体积。"
    if re.fullmatch(r"理想流体无[黏粘]滞性，流管内相邻流体微元间无切向内力，(?:故|所以)内力不做功。", s):
        return "理想流体无黏性且不可压缩时，既无黏性耗散也无压缩功，内力的总功为零。"
    if re.fullmatch(r"其中\s*\\\(\\rho\s*g\s*h\\\)\s*项表示位置越深、上方液柱越高，压强越大；"
                    r"\s*\\\(\\frac12\\rho\s*v\^2\\\)\s*项表示流速对压强的修正。", s):
        return r"其中 \(\rho gh\) 和 \(\frac12\rho v^2\) 分别是单位体积的重力势能和动能。在同一流线上按伯努利方程比较时，若两处流速相同，低处压强较大。"
    if (re.fullmatch(r"对\s*\\\(A\\\)\s*[、和与]\s*\\\(B\\\)\s*两点(?:写|列出)伯努利方程：", s)
            and re.search(r"液面\s*\\\(A\\\)[^。]{1,65}小孔\s*\\\(B\\\)[^。]{1,85}小孔流速[^。]{1,18}。\}\s*$", before)
            and re.match(r"\s*\\\[\s*p_A\+\\rho\s*g\s*h_A=p_B\+\\rho\s*g\s*h_B\+\\frac12\\rho\s*v\^2\.?\s*\\\]", after)):
        return "当自由液面面积远大于孔口面积时，忽略液面下降速率，" + s
    vortex = _VORTEX.fullmatch(s)
    if vortex:
        directions = _vortex_directions(lecture, before)
        if directions:
            turn = ["顺时针" if right else "逆时针" for right in directions]
            if directions[0] == directions[2]:
                return vortex[1] + turn[0] + vortex[3] + turn[1] + vortex[5]
            return "图中黄色箭头表示流速场，红色星号标出三个涡旋中心。从左至右，三个涡旋的旋向依次为" + "、".join(turn) + "。"
        return "图中黄色箭头表示流速场，红色星号标出三个涡旋中心。可看各中心正上方的切向速度判断旋向：向右对应顺时针，向左对应逆时针。"
    if (re.fullmatch(r"左侧截面处标注\s*\\\(\\Delta S_1\\\)，蓝色粗箭头指向右方进入截面，红色粗箭头水平向右标注\s*\\\(v_1\\\)；"
                     r"右侧截面处标注\s*\\\(p_2\\Delta S_2\\\)，蓝色粗箭头沿管壁切线方向指向右下方离开截面，"
                     r"红色粗箭头沿管壁切线方向指向右下方标注\s*\\\(v_2\\\)。", s)
            and "右端面压力逆流动方向做负功" in after):
        return s.replace("蓝色粗箭头沿管壁切线方向指向右下方离开截面", "蓝色压力箭头指向流管内部，与出口速度反向")
    if re.fullmatch(r"(?:当压强和流速较小时，" + _FLUID + "|" + _FLUID + r"在压强和流速较小时，)"
                    r"可近似认为没有压缩性和[黏粘]滞性，称为理想流体。", s):
        return s.replace("压强和流速较小时","密度变化与黏性效应均可忽略时")
    return _beam_and_heat(s, before, after)


def qualify_statements(tex, lecture=None):
    """Limit edits to explicit problem hints, timed prose and whole list items."""
    tex = _shell_width(tex)
    tex = re.sub(r"(?ms)^\\begin\{problem\}(?:(?!^\\begin\{problem\}).)*?^\\end\{problem\}", _beam_hint, tex)

    def qualify(m):
        start = m.start()
        line = tex[tex.rfind("\n", 0, start)+1:start]
        if line.strip() and (not line.startswith(r"\tsmarkcopy") or _UNCERTAIN.search(line)):
            return m[0]
        if re.search(r"(?:试判断|反例|说法|错误|误区|辨析|问[:：]|是否正确)[^。\n]{0,42}\}?\s*$", tex[max(0,start-72):start]):
            return m[0]
        before = re.split(r"\\(?:sub)*section\{", tex[max(0,start-1300):start])[-1]
        after = re.split(r"\\(?:sub)*section\{", tex[m.end():m.end()+700])[0]
        return m[1] + _repair(m[2], before, after, lecture) + m[3]

    tex = re.sub(r"(\\tsmarkcopy\{[\d:]+\}\{)((?:(?!\\tsmarkcopy)[^\n])*?)(\})(?=\\tsmarkcopy|[ \t]*$)", qualify, tex, flags=re.M)
    return re.sub(r"^(\\item[ \t]+)((?:进动方向[^。\n]*。)?若[^。\n]*。)()$", qualify, tex, flags=re.M)
