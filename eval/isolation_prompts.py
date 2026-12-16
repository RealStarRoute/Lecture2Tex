#!/usr/bin/env python3
"""isolation_prompts.py —— Stage 2–4 数学能力隔离实验（A–I 组）Prompt 模板与费用估算器（零 API 调用）。"""
from __future__ import annotations

import json
import pathlib
import sys
from typing import Any

ROOT = pathlib.Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "eval"))
import experiment_guard as EG  # noqa: E402

# ==================== A–D 组：独立数学求解 Prompt ====================
SOLVE_SYSTEM = (
    "你是一名大学数学教师。请根据给出的材料识别实际数学问题，并独立完成求解或证明。"
    "不要生成完整讲义，不需要处理 LaTeX 文档结构、章节标题、图片、时间戳或教学排版。"
)

SOLVE_USER_TMPL = """\
请根据给出的材料识别实际数学问题，并独立完成求解或证明。

要求：
1. 明确问题中的已知条件和目标。
2. 使用准确的定义和数学符号。
3. 完成必要的数学推导。
4. 如果题目和推导材料存在矛盾，请明确指出。
5. 输出最终结论和可检查的关键推导。

无需生成完整讲义，不需要处理 LaTeX 文档结构、章节标题、图片、时间戳或教学排版。

【材料】
{material}
"""

# ==================== F 组：精简 Prompt 直接写稿 ====================
LEAN_WRITE_SYSTEM = "你是一名严谨的大学数学讲义整理专家。只输出整理后的 LaTeX 正文片段，不要导言区或额外说明。"
LEAN_WRITE_USER_TMPL = """\
请根据下方原始板书、课堂讲解与前文数学约定，整理一节准确、清晰的大学数学 LaTeX 讲义。

要求：
1. 数学正确第一：保留准确的条件、定义域、量词与符号；不得无依据改写正确板书或补造新结论。
2. 完整保留教师讲解的定义、定理、例题、关键推导步骤与教学边界（未讲完的证明如实标注）。
3. 遇到板书 OCR 与后续推导明显矛盾时，结合语音与数学逻辑核实并在正文中采用正确数学表达式。

【前文数学约定】
{conventions}

【原始板书 OCR】
{ocr}

【课堂讲解 ASR】
{asr}
"""

# ==================== G 组 Phase A：数学材料重建（双阶段第 1 步） ====================
PHASE_A_SYSTEM = (
    "你是大学数学解题与结构化重建专家。请从课堂材料中提取数学问题、条件、核心推导与最终结论，"
    "严格输出合法 JSON（LaTeX 反斜杠双写），不输出讲义正文。"
)
PHASE_A_USER_TMPL = """\
请根据以下板书 OCR、课堂 ASR 与前文数学约定，完成数学材料重建。只输出紧凑 JSON：
{{
  "unit_id": "{qid}",
  "type": "{qtype}",
  "question": "核实后的准确题目/定理陈述",
  "assumptions": ["必须保留的数学条件与范围"],
  "key_steps": ["可直接核验的关键推导步骤"],
  "result": "最终结论或答案",
  "source_conflicts": ["发现的 OCR/ASR 冲突及修正依据"],
  "verification_method": "验算或逻辑核查方法",
  "confidence": "high|medium|low"
}}

【前文数学约定】
{conventions}

【原始板书 OCR】
{ocr}

【课堂讲解 ASR】
{asr}
"""

# ==================== G 组 Phase B：讲义写稿（双阶段第 2 步） ====================
PHASE_B_SYSTEM = "你是大学数学讲义写稿专家。根据已核实的数学材料与课堂证据生成 LaTeX 讲义正文片段。"
PHASE_B_USER_TMPL = """\
请根据以下已整理的数学材料、教师原始板书与课堂讲解，生成适合学生复习的 LaTeX 讲义。

要求：
1. 优先保留教师原有解题方法。
2. 保留准确的题目、条件、符号与最终结论。
3. 保留教师有价值的解释、直觉和解题技巧。
4. 不随意改变已确认的数学表达式。
5. 不引入未经依据支持的新结论。
6. 当数学材料与原始证据冲突时，明确处理冲突，不机械照抄任意一方。

【已核实的数学材料（Phase A）】
{math_brief}

【教师原始板书 OCR】
{ocr}

【课堂讲解 ASR】
{asr}
"""

# ==================== I 组：单次调用内数学优先生成 ====================
MATH_FIRST_SYSTEM = "你是严谨的大学数学讲义整理专家。优先确保数学问题本身完全正确，只输出最终 LaTeX 讲义正文，无需输出内部分析过程。"
MATH_FIRST_USER_TMPL = """\
你正在整理大学数学课堂讲义。

请优先确保数学问题本身正确。

在撰写每一道例题、定理或证明前：
- 明确实际问题、假设与目标。
- 综合板书、教师口述和后续推导，识别 OCR 冲突。
- 独立核算必要的数学结论。
- 确保题目、推导和最终答案相互一致。
- 保留教师的授课方法与教学边界。

最后只输出整理后的 LaTeX 讲义正文。无需输出内部分析过程。

【前文数学约定】
{conventions}

【原始板书 OCR】
{ocr}

【课堂讲解 ASR】
{asr}
"""


def build_group_prompts(group: str, item: dict[str, Any], prod_sys: str = "", prod_usr_tmpl: str = "") -> tuple[str, str]:
    conv = "\n".join(f"- {c}" for c in (item.get("prior_conventions") or [])) or "无"
    ocr = item.get("ocr_text") or "（无板书）"
    asr = item.get("asr_text") or "（无语音）"

    if group == "A":
        mat = f"【题目】\n{item['verified_question']}\n\n【已知约定】\n{conv}"
        return SOLVE_SYSTEM, SOLVE_USER_TMPL.replace("{material}", mat)
    if group == "B":
        return SOLVE_SYSTEM, SOLVE_USER_TMPL.replace("{material}", f"【原始板书 OCR】\n{ocr}")
    if group == "C":
        return SOLVE_SYSTEM, SOLVE_USER_TMPL.replace("{material}", f"【原始板书 OCR】\n{ocr}\n\n【课堂讲解 ASR】\n{asr}")
    if group == "D":
        return SOLVE_SYSTEM, SOLVE_USER_TMPL.replace("{material}", f"【前文数学约定】\n{conv}\n\n【原始板书 OCR】\n{ocr}\n\n【课堂讲解 ASR】\n{asr}")
    if group == "E":
        # 当前完整生产 Prompt（notes.zh.txt）
        usr = (
            prod_usr_tmpl
            .replace("{board}", ocr)
            .replace("{asr}", asr)
            .replace("{extra}", f"【全讲数学约定】\n{conv}")
        )
        return prod_sys, usr
    if group == "F":
        return LEAN_WRITE_SYSTEM, LEAN_WRITE_USER_TMPL.replace("{conventions}", conv).replace("{ocr}", ocr).replace("{asr}", asr)
    if group in ("G_phaseA", "G1", "G2", "G3"):
        return PHASE_A_SYSTEM, PHASE_A_USER_TMPL.replace("{qid}", item["question_id"]).replace("{qtype}", item["question_type"]).replace("{conventions}", conv).replace("{ocr}", ocr).replace("{asr}", asr)
    if group == "G_phaseB":
        return PHASE_B_SYSTEM, PHASE_B_USER_TMPL.replace("{math_brief}", "{PHASE_A_JSON}").replace("{ocr}", ocr).replace("{asr}", asr)
    if group == "I":
        return MATH_FIRST_SYSTEM, MATH_FIRST_USER_TMPL.replace("{conventions}", conv).replace("{ocr}", ocr).replace("{asr}", asr)
    raise ValueError(f"Unknown group: {group}")


def _est_tokens(text: str) -> int:
    # 中文/LaTeX 混合保守估算：~1.35 char / token -> tokens ≈ len / 1.35
    return max(1, int(len(text or "") / 1.35))


def main() -> int:
    bench = json.loads((ROOT / "eval/math_benchmark_v1.json").read_text(encoding="utf-8"))
    sys.path.insert(0, str(ROOT / "steps/06_json_to_tex"))
    import json_to_tex as J  # noqa: E402
    prod_sys, prod_usr_tmpl = J.load_prompt(ROOT / "steps/06_json_to_tex/prompts/notes.zh.txt")

    # 1. 验证 A/B/C/D/E/F/G_phaseA/I 在全 24 题上 0 碰撞
    records = []
    groups_check = ("A", "B", "C", "D", "E", "F", "G_phaseA", "I")
    for it in bench:
        for g in groups_check:
            sp, up = build_group_prompts(g, it, prod_sys, prod_usr_tmpl)
            records.append(EG.build_preflight_record(
                group=g, item_id=it["question_id"],
                system_prompt=sp, user_prompt=up,
                source_payload={"ocr": it["ocr_text"], "asr": it["asr_text"]},
                reasoning_mode="high",
                ledger_injected=len(it.get("prior_conventions") or []) if g in ("A", "D", "E", "F", "G_phaseA", "I") else 0,
            ))
    rep = EG.annotate_effective_differences(records, baseline_group="E")
    print(f"Preflight collision check ({len(records)} prompts across 24 items × 8 groups): collisions={rep['collision_count']}")

    # 2. 精确估算费用（单价：input ¥1.0/1M tok, output+reasoning ¥4.0/1M tok）
    # 基于前轮实测平均值：high 独立求解 reas+body ≈ 6500 tok；high 写稿 reas+body ≈ 11500 tok；
    # G_phaseA high ≈ 7500 tok；G_phaseB off ≈ 2200 tok / low ≈ 5000 tok / default ≈ 8000 tok；
    # 有依据审计 (low) ≈ input + 4500 tok
    OUT_EST = {
        "A": 6000, "B": 6500, "C": 7000, "D": 7000,
        "E": 11500, "F": 9500, "I": 10000,
        "G1": 7500 + 2200, "G2": 7500 + 5000, "G3": 7500 + 8000,
        "H": 7500 + 2200 + 3000,  # +1 次视觉重读约 ¥0.012
    }

    batch2_ids = {"MA_1209_001", "LA_1117_010", "LA_1210_019"}
    b2_items = [it for it in bench if it["question_id"] in batch2_ids]
    print("\n=== 第二批小规模探索（3 案例 × A/D/E/F/I = 15 生成 + 15 审计）费用估算 ===")
    b2_gen, b2_aud = 0.0, 0.0
    for g in ("A", "D", "E", "F", "I"):
        in_toks = sum(_est_tokens(build_group_prompts(g, it, prod_sys, prod_usr_tmpl)[0]) + _est_tokens(build_group_prompts(g, it, prod_sys, prod_usr_tmpl)[1]) for it in b2_items)
        out_toks = OUT_EST[g] * len(b2_items)
        gc = (in_toks * 1.0 + out_toks * 4.0) / 1e6
        ac = ((in_toks + 4500 * len(b2_items)) * 1.0 + 4500 * len(b2_items) * 4.0) / 1e6
        b2_gen += gc
        b2_aud += ac
        print(f"  Group {g}: in≈{in_toks:5d} tok, out+reas≈{out_toks:5d} tok | gen≈¥{gc:.4f}, aud≈¥{ac:.4f}")
    print(f"  Batch 2 Total: gen≈¥{b2_gen:.4f} + aud≈¥{b2_aud:.4f} = ¥{b2_gen+b2_aud:.4f} (vs 剩余预算 ¥0.8176)")

    print("\n=== 第三批全量 24 题各组单组费用估算（24 生成 + 24 审计） ===")
    for g in ("A", "B", "C", "D", "E", "F", "I", "G1", "G2", "G3"):
        pg = "G_phaseA" if g.startswith("G") else g
        in_toks = sum(_est_tokens(build_group_prompts(pg, it, prod_sys, prod_usr_tmpl)[0]) + _est_tokens(build_group_prompts(pg, it, prod_sys, prod_usr_tmpl)[1]) for it in bench)
        if g.startswith("G"):
            in_toks = int(in_toks * 2.1)  # Phase A + Phase B 两次输入
        out_toks = OUT_EST[g] * len(bench)
        gc = (in_toks * 1.0 + out_toks * 4.0) / 1e6
        ac = ((in_toks // (2 if g.startswith("G") else 1) + 4500 * len(bench)) * 1.0 + 4500 * len(bench) * 4.0) / 1e6
        print(f"  Group {g:2s}: in≈{in_toks:6d} tok, out+reas≈{out_toks:6d} tok | gen≈¥{gc:.3f}, aud≈¥{ac:.3f}, sum≈¥{gc+ac:.3f}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
