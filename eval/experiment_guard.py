#!/usr/bin/env python3
"""experiment_guard.py —— 实验变量控制前检与请求指纹落盘模块。

职责：
1. 在每次调用 API 之前生成标准 preflight 记录：
   system_prompt_sha256 / user_prompt_sha256 / source_sha256 / reasoning_mode /
   ledger_injected / inventory_injected / domain_rules_enabled / effective_difference。
2. 对同一题目/章节的多个实验组执行请求去重检测：若两组实际发送内容完全一致，
   自动标记 effective_difference=False 并给出碰撞警告，严禁混为不同消融变量。
"""
from __future__ import annotations

import hashlib
import json
from typing import Any


def sha256_text(text: str) -> str:
    return hashlib.sha256((text or "").encode("utf-8")).hexdigest()


def build_preflight_record(
    *,
    group: str,
    item_id: str,
    system_prompt: str,
    user_prompt: str,
    source_payload: Any,
    reasoning_mode: str,
    ledger_injected: int = 0,
    inventory_injected: int = 0,
    domain_rules_enabled: bool = False,
) -> dict[str, Any]:
    src_str = json.dumps(source_payload, ensure_ascii=False, sort_keys=True) if not isinstance(source_payload, str) else source_payload
    return {
        "group": group,
        "item_id": item_id,
        "system_prompt_sha256": sha256_text(system_prompt),
        "user_prompt_sha256": sha256_text(user_prompt),
        "source_sha256": sha256_text(src_str),
        "reasoning_mode": reasoning_mode,
        "ledger_injected": int(ledger_injected),
        "inventory_injected": int(inventory_injected),
        "domain_rules_enabled": bool(domain_rules_enabled),
        "effective_difference": True,
    }


def annotate_effective_differences(records: list[dict[str, Any]], baseline_group: str | None = None) -> dict[str, Any]:
    """按 item_id 检查各组实际请求指纹；若与对照组或前置组完全一致，标记 effective_difference=False。"""
    by_item: dict[str, list[dict[str, Any]]] = {}
    for r in records:
        by_item.setdefault(r["item_id"], []).append(r)

    collisions: list[dict[str, Any]] = []
    for item_id, grp_rows in by_item.items():
        seen_sig: dict[tuple[str, str, str], str] = {}
        # 若指定 baseline_group，先登记 baseline
        ordered = sorted(grp_rows, key=lambda x: (0 if x["group"] == baseline_group else 1, x["group"]))
        for r in ordered:
            sig = (r["system_prompt_sha256"], r["user_prompt_sha256"], r["reasoning_mode"])
            if sig in seen_sig:
                r["effective_difference"] = False
                r["identical_to_group"] = seen_sig[sig]
                collisions.append({
                    "item_id": item_id,
                    "group": r["group"],
                    "identical_to_group": seen_sig[sig],
                })
            else:
                r["effective_difference"] = True
                r["identical_to_group"] = None
                seen_sig[sig] = r["group"]

    return {
        "total_records": len(records),
        "collision_count": len(collisions),
        "collisions": collisions,
    }
