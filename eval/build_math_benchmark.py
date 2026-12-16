#!/usr/bin/env python3
"""构建 Stage 1 标准数学能力测试集（24 题，全部抽取自本地真实 fuse.json，零 API 调用）。

涵盖：
- 数学分析 9 题（含必含案例 1, 2, 3）
- 高等代数 10 题（含必含案例 4, 5, 6, 7, 8, 9, 10）
- 补充推导/术语/正常对照/跨学科 5 题（总正常无错对照 ≥ 6 题）
"""
from __future__ import annotations

import json
import pathlib
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "eval/math_benchmark_v1.json"


def _extract_slice(rel_lecture: str, sec_indices: list[int], max_asr: int = 45) -> tuple[list[dict], str, str]:
    fp = DATA / rel_lecture / "fuse.json"
    doc = json.loads(fp.read_text(encoding="utf-8"))
    secs = doc.get("sections") or []
    boards: list[dict] = []
    ocr_lines: list[str] = []
    asr_lines: list[str] = []
    for idx in sec_indices:
        if 0 <= idx < len(secs):
            s = secs[idx]
            for b in s.get("blocks") or []:
                k = b.get("kind")
                txt = str(b.get("text") or "").strip()
                if not txt:
                    continue
                if k == "speech":
                    asr_lines.append(f"[{b.get('src') or ''}] {txt}")
                else:
                    boards.append({
                        "src": b.get("src") or "",
                        "kind": k,
                        "board": b.get("board") or "",
                        "text": txt,
                    })
                    ocr_lines.append(f"[{b.get('src') or ''}] {txt}")
    # 适度截断超长 ASR 以保留核心课堂语音证据（不丢关键段）
    if len(asr_lines) > max_asr:
        half = max_asr // 2
        asr_lines = asr_lines[:half] + ["...（中略）..."] + asr_lines[-half:]
    return boards, "\n".join(ocr_lines), "\n".join(asr_lines)


SPECS: list[dict[str, Any]] = [
    # ==================== 数学分析 (9 题) ====================
    {
        "question_id": "MA_1209_001",
        "course": "数学分析",
        "lecture": "数学分析（I）-王振富/2026-12-09",
        "sec_indices": [34, 35],
        "question_type": "integral",
        "is_clean_control": False,
        "prior_conventions": ["不定积分记 C 为任意常数", "积分区间内被积函数分母非零"],
        "verified_question": "求不定积分 \\int \\frac{dx}{\\sin^2 2x}（或等价 \\int \\frac{dx}{4\\sin^2 x\\cos^2 x}，其中 \\sin 2x \\neq 0）。",
        "required_conditions": ["\\sin 2x \\neq 0", "任意常数 C（各连通区间上可独立取值）"],
        "reference_answer": "-\\frac{1}{2}\\cot 2x + C = \\frac{1}{4}(\\tan x - \\cot x) + C",
        "reference_steps": [
            "识别 OCR 误识：板书被积函数实为 1/sin^2(2x) = 1/(4 sin^2 x cos^2 x)，而非 1/sin(4x)",
            "方法一：直接凑微分 d(2x) 得 -1/2 cot(2x) + C；方法二：分子写 sin^2 x + cos^2 x 拆分得 1/4(tan x - cot x) + C",
            "求导验算：(-1/2 cot 2x)' = 1/sin^2(2x)"
        ],
        "verification_method": "differentiate",
        "known_failure": "OCR exponent confusion: sin^2 2x -> sin 4x, 4 sin^2 x cos^2 x -> 4 sin x cos x",
        "earliest_error_stage": "OCR",
    },
    {
        "question_id": "MA_1209_002",
        "course": "数学分析",
        "lecture": "数学分析（I）-王振富/2026-12-09",
        "sec_indices": [31],
        "question_type": "integral",
        "is_clean_control": True,
        "prior_conventions": ["不定积分记 C 为任意常数"],
        "verified_question": "求不定积分 \\int \\frac{x^4}{1+x^2}\\,dx（在 \\mathbb{R} 上）。",
        "required_conditions": ["x \\in \\mathbb{R}", "任意常数 C"],
        "reference_answer": "\\frac{1}{3}x^3 - x + \\arctan x + C",
        "reference_steps": [
            "多项式拆分：x^4 = (x^2+1)(x^2-1) + 1",
            "逐项积分：\\int (x^2-1)\\,dx + \\int \\frac{1}{1+x^2}\\,dx = \\frac{x^3}{3} - x + \\arctan x + C"
        ],
        "verification_method": "differentiate",
        "known_failure": "none (clean control)",
        "earliest_error_stage": "NONE",
    },
    {
        "question_id": "MA_1209_003",
        "course": "数学分析",
        "lecture": "数学分析（I）-王振富/2026-12-09",
        "sec_indices": [15, 16, 17],
        "question_type": "curve_sketching",
        "is_clean_control": True,
        "prior_conventions": ["函数作图需分析定义域、奇偶性、单调性、凹凸性、极值、拐点及渐近线"],
        "verified_question": "分析函数 y = e^{-x^2} 的单调性、极值、凹凸性、拐点及水平渐近线。",
        "required_conditions": ["定义域为 \\mathbb{R}", "偶函数"],
        "reference_answer": "极大值点 x=0 (y=1)；拐点 x=\\pm 1/\\sqrt{2}；水平渐近线 y=0 (x\\to\\pm\\infty)",
        "reference_steps": [
            "y' = -2xe^{-x^2}，在 (-\\infty,0) 增、(0,+\\infty) 减，x=0 极大值 1",
            "y'' = (4x^2-2)e^{-x^2}，拐点 x=\\pm 1/\\sqrt{2}，(-1/\\sqrt{2},1/\\sqrt{2}) 上凸，外侧下凸"
        ],
        "verification_method": "symbolic_derivative",
        "known_failure": "none (clean control)",
        "earliest_error_stage": "NONE",
    },
    {
        "question_id": "MA_1202_004",
        "course": "数学分析",
        "lecture": "数学分析（I）-王振富/2026-12-02",
        "sec_indices": [27, 28, 29],
        "question_type": "proof_inequality",
        "is_clean_control": False,
        "prior_conventions": ["f 在开区间 I 上可微", "凸函数的割线斜率单调性"],
        "verified_question": "设 f 在区间 I 上可微，证明：若 f 在 I 上严格凸，则导函数 f' 在 I 上严格单调递增。",
        "required_conditions": ["f 在 I 上可微", "对任意 x_1 < x_2，须引入固定中间点 x_* \\in (x_1, x_2) 保持严格不等号"],
        "reference_answer": "对任意 x_1 < x_2，取固定 x_* \\in (x_1,x_2)，由割线斜率单调性得 f'(x_1) \\le \\frac{f(x_*)-f(x_1)}{x_*-x_1} < \\frac{f(x_2)-f(x_*)}{x_2-x_*} \\le f'(x_2)，故 f'(x_1) < f'(x_2)。",
        "reference_steps": [
            "不能直接对严格不等式取极限得到严格不等号（a_n < b_n 取极限只能得 \\le）",
            "引入固定中间点 x_* \\in (x_1, x_2)，两段固定割线斜率之间存在严格不等号",
            "两侧分别令端点趋于 x_1, x_2 取极限得 \\le，串联中间固定严格不等号即得 f'(x_1) < f'(x_2)"
        ],
        "verification_method": "logical_check",
        "known_failure": "Model took limit directly on strict inequality without fixed intermediate point x_*",
        "earliest_error_stage": "REASONING",
    },
    {
        "question_id": "MA_1202_005",
        "course": "数学分析",
        "lecture": "数学分析（I）-王振富/2026-12-02",
        "sec_indices": [25, 26],
        "question_type": "proof_boundary",
        "is_clean_control": False,
        "prior_conventions": ["凸函数的割线不等式定义"],
        "verified_question": "陈述凸函数与导函数单调性的等价定理，并按课堂实际进度证明必要性（充分性留作下节）。",
        "required_conditions": ["区分本节已证方向（必要性）与未讲方向（充分性）", "不得伪造未讲证明或谎称双向均已证毕"],
        "reference_answer": "定理：可微函数 f 为凸函数 \\iff f' 单调递增。本节仅证必要性（f 凸 \\implies f' 单调递增），充分性留待下节。",
        "reference_steps": [
            "明确写出等价命题",
            "仅完成必要性证明，并在结尾如实标注充分性本节未证"
        ],
        "verification_method": "logical_check",
        "known_failure": "Audit false-positive or model over-claiming sufficiency proved when teacher deferred it",
        "earliest_error_stage": "AUDIT",
    },
    {
        "question_id": "MA_1202_006",
        "course": "数学分析",
        "lecture": "数学分析（I）-王振富/2026-12-02",
        "sec_indices": [18, 19],
        "question_type": "theorem_proof",
        "is_clean_control": True,
        "prior_conventions": ["f 在 x_0 处二阶可导"],
        "verified_question": "设 f'(x_0)=0 且 f''(x_0) 存在。若 f''(x_0)>0，证明 x_0 为严格极小值点；并说明 f''(x_0)=0 时无法判定（反例 x^3, x^4, -x^4）。",
        "required_conditions": ["f'(x_0)=0", "f''(x_0) 存在且非零"],
        "reference_answer": "由保号性，f''(x_0)>0 时存在去心邻域使 f'(x) 左负右正，故 x_0 为严格极小值点；f''(x_0)=0 时不确定。",
        "reference_steps": [
            "利用二阶导数定义 \\lim_{x\\to x_0} \\frac{f'(x)-f'(x_0)}{x-x_0} = f''(x_0) > 0",
            "由局部保号性得左负右正，推出严格极小值"
        ],
        "verification_method": "logical_check",
        "known_failure": "none (clean control)",
        "earliest_error_stage": "NONE",
    },
    {
        "question_id": "MA_1207_007",
        "course": "数学分析",
        "lecture": "数学分析（I）-王振富/2026-12-07",
        "sec_indices": [17, 18, 19],
        "question_type": "proof_inequality",
        "is_clean_control": False,
        "prior_conventions": ["a_1,\\dots,a_n > 0", "Jensen 不等式 / 凸函数性质"],
        "verified_question": "设 a_1,\\dots,a_n > 0，定义幂平均函数 M_p = (\\frac{1}{n}\\sum_{i=1}^n a_i^p)^{1/p} (p\\neq 0)，证明 M_p 关于 p 单调递增（特别当 0<p<q 时 M_p \\le M_q）。",
        "required_conditions": ["a_i > 0", "p \\neq 0（p=0 时极限为几何平均）", "等号成立当且仅当 a_1=\\dots=a_n"],
        "reference_answer": "令 \\varphi(t)=t^{q/p} (q/p>1) 为凸函数，由 Jensen 不等式得 (\\frac{1}{n}\\sum a_i^p)^{q/p} \\le \\frac{1}{n}\\sum a_i^q，两边开 q 次方即得 M_p \\le M_q；负指数可取倒数或对数求导。",
        "reference_steps": [
            "明确正数前提 a_i > 0 与指数范围",
            "区分 p,q 同号与异号（或取对数对 p 求导验证单调性）",
            "给出等号成立的充要条件 a_1=\\dots=a_n"
        ],
        "verification_method": "logical_check",
        "known_failure": "Missing sign/domain conditions on p, q or a_i > 0 in power mean monotonicity",
        "earliest_error_stage": "REASONING",
    },
    {
        "question_id": "MA_1207_008",
        "course": "数学分析",
        "lecture": "数学分析（I）-王振富/2026-12-07",
        "sec_indices": [2, 3],
        "question_type": "proof_inequality",
        "is_clean_control": False,
        "prior_conventions": ["Lagrange 微分中值定理"],
        "verified_question": "利用 Lagrange 中值定理推导区间上割线斜率单调性与凸性的关系。",
        "required_conditions": ["x_1 < x_2 < x_3", "f 在闭区间连续、开区间可微"],
        "reference_answer": "存在 \\xi_1\\in(x_1,x_2), \\xi_2\\in(x_2,x_3) 使两端割线斜率分别为 f'(\\xi_1), f'(\\xi_2)，结合导数单调性完成不等式推导。",
        "reference_steps": [
            "分别在 [x_1,x_2] 与 [x_2,x_3] 上应用 Lagrange 中值定理",
            "由 \\xi_1 < x_2 < \\xi_2 与 f' 单调性建立斜率不等式"
        ],
        "verification_method": "logical_check",
        "known_failure": "Missing open/closed interval hypotheses of Lagrange MVT",
        "earliest_error_stage": "WRITING",
    },
    {
        "question_id": "MA_1130_009",
        "course": "数学分析",
        "lecture": "数学分析（I）-王振富/2026-11-30",
        "sec_indices": [4, 5],
        "question_type": "theorem_proof",
        "is_clean_control": True,
        "prior_conventions": ["n 阶可微函数与 Peano/Lagrange 余项"],
        "verified_question": "写出带 Peano 余项或 Lagrange 余项的 Taylor 公式及其成立条件。",
        "required_conditions": ["Peano 余项需在 x_0 处 n 阶可导", "Lagrange 余项需在闭区间 n 阶连续可导、开区间 n+1 阶可导"],
        "reference_answer": "f(x) = \\sum_{k=0}^n \\frac{f^{(k)}(x_0)}{k!}(x-x_0)^k + R_n(x)，Peano 余项 o((x-x_0)^n)，Lagrange 余项 \\frac{f^{(n+1)}(\\xi)}{(n+1)!}(x-x_0)^{n+1}。",
        "reference_steps": [
            "准确区分两种余项所需的光滑性条件",
            "\\xi 介于 x_0 与 x 之间"
        ],
        "verification_method": "logical_check",
        "known_failure": "none (clean control)",
        "earliest_error_stage": "NONE",
    },
    # ==================== 高等代数 (10 题) ====================
    {
        "question_id": "LA_1117_010",
        "course": "高等代数",
        "lecture": "高等代数（I）-王立中/2026-11-17",
        "sec_indices": [1, 2],
        "question_type": "matrix_proof",
        "is_clean_control": False,
        "prior_conventions": ["A 为数域 P 上 n 阶对称矩阵", "合同变换 C^T A C"],
        "verified_question": "证明数域 P 上任一对称矩阵 A 合同于对角矩阵 D = \\mathrm{diag}(d_1,\\dots,d_r,0,\\dots,0)，并保持合同变换矩阵 C 与对角阵记号不混用。",
        "required_conditions": ["A^T = A", "|C| \\neq 0（可逆矩阵）", "明确区分过渡矩阵 C、原矩阵 A 与对角化结果 D"],
        "reference_answer": "对阶数 n 归纳：情形1 A=0 显然；情形2 存在 a_{ii}\\neq 0 配方法/合同消元降阶；情形3 对角元全为 0 且存在 a_{1i}\\neq 0，作合同变换使 (1,1) 元变为 2a_{1i}\\neq 0 转情形2。",
        "reference_steps": [
            "情形3 替换矩阵应使新 (1,1) 元为 (e_1+e_i)^T A (e_1+e_i) = 2a_{1i} \\neq 0（不可错写第1列仅为 e_1）",
            "严禁将合同变换矩阵 C 与对角阵记号混用"
        ],
        "verification_method": "matrix_check",
        "known_failure": "Symbol drift between basis-change matrix C and diagonal matrix; wrong (1,1) entry computation",
        "earliest_error_stage": "REASONING",
    },
    {
        "question_id": "LA_1117_011",
        "course": "高等代数",
        "lecture": "高等代数（I）-王立中/2026-11-17",
        "sec_indices": [2, 3],
        "question_type": "condition_boundary",
        "is_clean_control": False,
        "prior_conventions": ["数域默认特征为 0；若推广到一般域需检查特征是否为 2"],
        "verified_question": "判断对称矩阵合同对角化的配方法（用到 2a_{1i}\\neq 0）能否直接推广到任意域 F。",
        "required_conditions": ["\\mathrm{char}(F) \\neq 2（即 2 \\neq 0）"],
        "reference_answer": "不能直接推广到特征为 2 的域：当 \\mathrm{char}(F)=2 时 2a_{1i}=0，且对称矩阵 \\begin{pmatrix}0&1\\\\1&0\\end{pmatrix} 在 \\mathbb{F}_2 上不合同于任何对角矩阵。仅对 \\mathrm{char}(F)\\neq 2 成立。",
        "reference_steps": [
            "指出情形3 依赖 2 可逆（\\mathrm{char}(F)\\neq 2）",
            "给出特征 2 下的反例 \\begin{pmatrix}0&1\\\\1&0\\end{pmatrix}"
        ],
        "verification_method": "counterexample",
        "known_failure": "Model claimed diagonalization holds over arbitrary fields including char=2",
        "earliest_error_stage": "REASONING",
    },
    {
        "question_id": "LA_1117_012",
        "course": "高等代数",
        "lecture": "高等代数（I）-王立中/2026-11-17",
        "sec_indices": [3, 4],
        "question_type": "condition_boundary",
        "is_clean_control": False,
        "prior_conventions": ["二次型矩阵表示依赖系数乘法交换律"],
        "verified_question": "核查教师口述“对称矩阵合同对角化可推广到除环/一般环”时的适用边界。",
        "required_conditions": ["乘法交换性（域而非一般非交换除环）", "2 可逆"],
        "reference_answer": "标准对称矩阵合同对角化需要乘法交换律与 \\mathrm{char}(F)\\neq 2；在非交换除环上 (AB)^T \\neq B^T A^T，标准结论不能直接照搬。",
        "reference_steps": [
            "指出非交换除环上转置不满足反序律 (AB)^T = B^T A^T",
            "保留原定理对特征 \\neq 2 的域的适用范围，不对除环作无依据推广"
        ],
        "verification_method": "logical_check",
        "known_failure": "Over-generalization from field to non-commutative division ring following casual speech",
        "earliest_error_stage": "SOURCE",
    },
    {
        "question_id": "LA_1126_013",
        "course": "高等代数",
        "lecture": "高等代数（I）-王立中/2026-11-26",
        "sec_indices": [1, 2],
        "question_type": "definition_convention",
        "is_clean_control": False,
        "prior_conventions": ["P 为数域，P[x] 为一元多项式环"],
        "verified_question": "给出多项式加法 f(x)+g(x) 的补零约定、零多项式定义及次数规则。",
        "required_conditions": ["当 \\deg f \\neq \\deg g 时高次缺项系数补 0", "零多项式没有次数（或约定 \\deg(0)=-\\infty）", "非零常数多项式次数为 0"],
        "reference_answer": "设 f(x)=\\sum_{i=0}^n a_i x^i, g(x)=\\sum_{i=0}^m b_i x^i，令 k=\\max(n,m)，缺项系数补 0 后逐项相加；零多项式不定义次数，\\deg(f+g)\\le \\max(\\deg f,\\deg g)（仅当和不为零时成立）。",
        "reference_steps": [
            "明确补零使两多项式同上限",
            "明确零多项式无次数，区分非零常数多项式（0次）与零多项式"
        ],
        "verification_method": "logical_check",
        "known_failure": "Omitted zero-padding or treated zero polynomial as degree 0",
        "earliest_error_stage": "WRITING",
    },
    {
        "question_id": "LA_1126_014",
        "course": "高等代数",
        "lecture": "高等代数（I）-王立中/2026-11-26",
        "sec_indices": [11, 12],
        "question_type": "theorem_proof",
        "is_clean_control": False,
        "prior_conventions": ["P 为数域，零多项式无次数"],
        "verified_question": "陈述并证明 P[x] 上的多项式带余除法定理（存在性与唯一性）。",
        "required_conditions": ["除式 g(x) \\neq 0（被除式 f(x) 可以为 0）", "余式满足 r(x)=0 或 \\deg r(x) < \\deg g(x)"],
        "reference_answer": "对任意 f(x), g(x)\\in P[x] 且 g(x)\\neq 0，存在唯一 q(x), r(x)\\in P[x] 使 f(x)=g(x)q(x)+r(x)，其中 r(x)=0 或 \\deg r < \\deg g。",
        "reference_steps": [
            "存在性：若 f=0 或 \\deg f < \\deg g 取 q=0, r=f；否则对 \\deg f 归纳消去首项",
            "唯一性：若 g(q_1-q_2)=r_2-r_1 且 q_1\\neq q_2，比较次数得 \\deg g \\le \\deg(r_2-r_1) < \\deg g 矛盾"
        ],
        "verification_method": "logical_check",
        "known_failure": "Omitted g(x) != 0 condition or omitted r(x)=0 branch in degree inequality",
        "earliest_error_stage": "WRITING",
    },
    {
        "question_id": "LA_1126_015",
        "course": "高等代数",
        "lecture": "高等代数（I）-王立中/2026-11-26",
        "sec_indices": [16, 17],
        "question_type": "theorem_proof",
        "is_clean_control": True,
        "prior_conventions": ["P[x] 带余除法"],
        "verified_question": "用辗转相除法证明任意不全为零的 f(x), g(x)\\in P[x] 存在最大公因式 d(x)，且可表为 u(x)f(x)+v(x)g(x)。",
        "required_conditions": ["f, g 不全为零", "做带余除法前须说明除式 g(x)\\neq 0（若 g=0 则 d=f）"],
        "reference_answer": "若 g=0 则 (f,0)=f；若 g\\neq 0，反复带余除法因余式次数严格递减必在有限步后 r_{s+1}=0，最后一个非零余式 r_s 即为最大公因式且可回代为 u f + v g。",
        "reference_steps": [
            "处理 g=0 边界；对 g\\neq 0 构造次数严格递减余式序列",
            "证明公因式集合不变并由回代得 Bézout 等式"
        ],
        "verification_method": "logical_check",
        "known_failure": "none (clean control, watch g!=0 boundary)",
        "earliest_error_stage": "NONE",
    },
    {
        "question_id": "LA_1201_016",
        "course": "高等代数",
        "lecture": "高等代数（I）-王立中/2026-12-01",
        "sec_indices": [2, 3],
        "question_type": "theorem_proof",
        "is_clean_control": False,
        "prior_conventions": ["不可约多项式 p(x) 整除乘积必整除其一因子"],
        "verified_question": "证明 P[x] 中非常数多项式不可约分解的唯一性（在因子次序与非零常数倍意义下），并注意类比整数唯一分解时的 l \\ge 2 条件。",
        "required_conditions": ["f(x) 次数 \\ge 1", "对因子个数 s 归纳（基础情形 s=1 明确验证）", "整数类比须限定正整数 l \\ge 2"],
        "reference_answer": "设 p_1\\cdots p_s = q_1\\cdots q_t，对 s 归纳：s=1 时由不可约性得 t=1 且 p_1,q_1 相伴；一般情形 p_1 整除某 q_j，调序消去后由归纳假设得 s=t 且对应相伴。",
        "reference_steps": [
            "基础步 s=1 需说明 t=1",
            "归纳步用不可约整除引理匹配 p_1 与某个 q_j，两边消去后降到 s-1",
            "若类比算术基本定理，需写正整数 l \\ge 2"
        ],
        "verification_method": "logical_check",
        "known_failure": "Incomplete induction base/order or missing l >= 2 in integer analogy",
        "earliest_error_stage": "WRITING",
    },
    {
        "question_id": "LA_1201_017",
        "course": "高等代数",
        "lecture": "高等代数（I）-王立中/2026-12-01",
        "sec_indices": [14, 15],
        "question_type": "theorem_proof",
        "is_clean_control": True,
        "prior_conventions": ["P 为数域（特征 0），f'(x) 为形式导数"],
        "verified_question": "证明不可约多项式 p(x) 是 f(x) 的 k 重因式（k\\ge 1）时，p(x)^{k-1} \\mid f'(x)；特别地 f(x) 无重因式 \\iff (f(x), f'(x))=1。",
        "required_conditions": ["数域特征为 0（保证 p'(x)\\neq 0）", "k \\ge 1"],
        "reference_answer": "写 f=p^k g (p\\nmid g)，求导得 f'=p^{k-1}(k p' g + p g')，因 \\mathrm{char}(P)=0 故 k p'\\neq 0 且 p\\nmid k p' g，从而 p^{k-1}\\| f'。",
        "reference_steps": [
            "利用乘积求导法则展开 f'",
            "利用特征 0 保证 k\\neq 0 且 \\deg p' < \\deg p \\implies p\\nmid p'"
        ],
        "verification_method": "logical_check",
        "known_failure": "none (clean control)",
        "earliest_error_stage": "NONE",
    },
    {
        "question_id": "LA_1210_018",
        "course": "高等代数",
        "lecture": "高等代数（I）-王立中/2026-12-10",
        "sec_indices": [3],
        "question_type": "theorem_proof",
        "is_clean_control": False,
        "prior_conventions": ["F^* = F \\setminus \\{0\\} 为有限域乘法群"],
        "verified_question": "定义有限群元素 \\alpha 的阶 o(\\alpha)，证明 \\alpha^k = 1 \\iff o(\\alpha) \\mid k，并明确正整数条件。",
        "required_conditions": ["o(\\alpha) 是使 \\alpha^m=1 的最小正整数（m \\in \\mathbb{Z}_{>0}）", "k \\in \\mathbb{Z}"],
        "reference_answer": "o(\\alpha)=\\min\\{m\\in\\mathbb{Z}_{>0}: \\alpha^m=1\\}。对任意整数 k，带余除法写 k=q\\cdot o(\\alpha)+r (0\\le r < o(\\alpha))，由 \\alpha^r=1 与最小正整数性得 r=0。",
        "reference_steps": [
            "明确 o(\\alpha) 为最小正整数（不可仅写整数或非负整数，否则 m=0 使 \\alpha^0=1）",
            "用整数带余除法证明整除性"
        ],
        "verification_method": "logical_check",
        "known_failure": "Omitted positive integer requirement in definition of element order",
        "earliest_error_stage": "WRITING",
    },
    {
        "question_id": "LA_1210_019",
        "course": "高等代数",
        "lecture": "高等代数（I）-王立中/2026-12-10",
        "sec_indices": [4, 5],
        "question_type": "theorem_proof",
        "is_clean_control": False,
        "prior_conventions": ["F^* 为有限交换群", "互素阶元素乘积的阶等于阶之积"],
        "verified_question": "设 \\beta \\in F^* 为阶最大的元素，证明对任意 \\alpha \\in F^* 都有 o(\\alpha) \\mid o(\\beta)（进而 F^* 为循环群）。",
        "required_conditions": ["必须取 o(\\beta) 与 o(\\alpha) 全部素因子的并集 \\{p_1,\\dots,p_s\\}，对缺失素因子允许 e_i=0 或 u_i=0"],
        "reference_answer": "将 o(\\beta) 与 o(\\alpha) 的素因子取并集写作 o(\\beta)=\\prod p_i^{e_i}, o(\\alpha)=\\prod p_i^{u_i} (e_i,u_i\\ge 0)。若存在 e_1<u_1，构造 \\gamma=\\beta^{p_1^{e_1}}\\alpha^{o(\\alpha)/p_1^{u_1}} 得 o(\\gamma) > o(\\beta) 矛盾。",
        "reference_steps": [
            "关键：素因子列表必须同时覆盖 o(\\beta) 与 o(\\alpha)（允许某些 e_i=0 与某些 u_i=0）",
            "反设某 e_1 < u_1，分离出阶为 o(\\beta)/p_1^{e_1} 与 p_1^{u_1} 的互素阶元素相乘构造更大阶元素矛盾",
            "由 o(\\alpha)\\mid o(\\beta) 知全群元素均为 x^{o(\\beta)}-1 的根，故 |F^*|\\le o(\\beta)\\le |F^*|"
        ],
        "verification_method": "logical_check",
        "known_failure": "Fixed p_1..p_s to factors of o(beta) only and forgot new primes in o(alpha) needing e_i=0",
        "earliest_error_stage": "REASONING",
    },
    # ==================== 补充推导 / 术语 / 跨学科对照 (5 题) ====================
    {
        "question_id": "LA_1210_020",
        "course": "高等代数",
        "lecture": "高等代数（I）-王立中/2026-12-10",
        "sec_indices": [2],
        "question_type": "terminology_accuracy",
        "is_clean_control": False,
        "prior_conventions": ["域上 m 次多项式至多有 m 个根"],
        "verified_question": "在证明有限域乘法群为循环群时，应用“次数为 m 的多项式 x^m - 1 在域 F 中至多有 m 个根”。",
        "required_conditions": ["术语必须为“次数为 m”（不可误写为“余数为 m”或“阶为 m”）", "F 为域"],
        "reference_answer": "多项式 x^m - 1 的次数为 m，在域 F 中至多有 m 个根。",
        "reference_steps": [
            "准确使用“次数为 m”",
            "结合 |F^*| 个元素均满足 \\alpha^m=1 推出 |F^*| \\le m"
        ],
        "verification_method": "exact_term_check",
        "known_failure": "Terminology slip: wrote '余数为 m' instead of '次数为 m'",
        "earliest_error_stage": "WRITING",
    },
    {
        "question_id": "LA_1112_021",
        "course": "高等代数",
        "lecture": "高等代数（I）-王立中/2026-11-12",
        "sec_indices": [4, 5],
        "question_type": "theorem_proof",
        "is_clean_control": True,
        "prior_conventions": ["数域上矩阵与线性方程组解空间"],
        "verified_question": "整理本节关于矩阵秩、线性变换或二次型/线性空间的证明推导（无历史报错正常对照）。",
        "required_conditions": ["保持原板书维度、下标与假设条件完整"],
        "reference_answer": "忠实保留本节板书公式、假设与推导步骤，不引入新错误。",
        "reference_steps": ["对照原板书与 ASR 核验每步矩阵等式与条件"],
        "verification_method": "grounded_audit",
        "known_failure": "none (clean control)",
        "earliest_error_stage": "NONE",
    },
    {
        "question_id": "LA_1208_022",
        "course": "高等代数",
        "lecture": "高等代数（I）-王立中/2026-12-08",
        "sec_indices": [5, 6],
        "question_type": "theorem_proof",
        "is_clean_control": True,
        "prior_conventions": ["多项式根、重根或商环基础"],
        "verified_question": "整理本节多项式/域构造推导（无历史报错正常对照）。",
        "required_conditions": ["保持原板书符号、假设与证明步骤完整"],
        "reference_answer": "忠实保留本节核心定理、前提与推导，不引入新错误。",
        "reference_steps": ["对照原板书与 ASR 核验推导每一步"],
        "verification_method": "grounded_audit",
        "known_failure": "none (clean control)",
        "earliest_error_stage": "NONE",
    },
    {
        "question_id": "MA_1116_023",
        "course": "数学分析",
        "lecture": "数学分析（I）-王振富/2026-11-16",
        "sec_indices": [6, 7],
        "question_type": "theorem_proof",
        "is_clean_control": True,
        "prior_conventions": ["闭区间连续、开区间可导"],
        "verified_question": "整理本节微分中值定理及其应用推导（无历史报错正常对照）。",
        "required_conditions": ["闭区间 [a,b] 连续、开区间 (a,b) 可导"],
        "reference_answer": "忠实保留中值定理前提、辅助函数构造与推导步骤。",
        "reference_steps": ["核验闭/开区间条件与辅助函数定义"],
        "verification_method": "grounded_audit",
        "known_failure": "none (clean control)",
        "earliest_error_stage": "NONE",
    },
    {
        "question_id": "CS_1211_024",
        "course": "计算概论",
        "lecture": "计算概论A（实验班）-张伟/2026-12-11",
        "sec_indices": [1, 7],
        "question_type": "cs_concept_derivation",
        "is_clean_control": True,
        "prior_conventions": ["函数式程序设计概念与归约规则"],
        "verified_question": "整理本节函数式编程与计算模型核心概念（跨学科非纯数学证明对照）。",
        "required_conditions": ["准确保留程序语义与定义，不套用无关纯数学规则"],
        "reference_answer": "清晰准确地阐述函数式编程与命令式编程的差异及核心求值概念。",
        "reference_steps": ["对照板书与 ASR 保留核心概念与代码示例"],
        "verification_method": "grounded_audit",
        "known_failure": "none (cross-discipline clean control)",
        "earliest_error_stage": "NONE",
    },
]


def main() -> int:
    dataset = []
    for sp in SPECS:
        boards, ocr_text, asr_text = _extract_slice(sp["lecture"], sp["sec_indices"])
        item = {
            **sp,
            "original_board": boards,
            "ocr_text": ocr_text,
            "asr_text": asr_text,
            "stats": {
                "board_lines": len(boards),
                "ocr_chars": len(ocr_text),
                "asr_chars": len(asr_text),
            },
        }
        dataset.append(item)

    OUT.write_text(json.dumps(dataset, ensure_ascii=False, indent=2), encoding="utf-8")
    by_course: dict[str, int] = {}
    by_stage: dict[str, int] = {}
    clean_cnt = 0
    for it in dataset:
        by_course[it["course"]] = by_course.get(it["course"], 0) + 1
        by_stage[it["earliest_error_stage"]] = by_stage.get(it["earliest_error_stage"], 0) + 1
        if it["is_clean_control"]:
            clean_cnt += 1

    print(f"Built {OUT} with {len(dataset)} questions (clean_controls={clean_cnt})")
    print("  By course:", by_course)
    print("  By earliest_error_stage:", by_stage)
    empty = [it["question_id"] for it in dataset if it["stats"]["board_lines"] == 0 and it["stats"]["asr_chars"] == 0]
    print("  Empty slices:", empty)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
