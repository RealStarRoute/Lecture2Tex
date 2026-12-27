"""离线对比单次桌面验收的用量。只读 SQLite，不联网，不读取密钥或讲义。

python eval/compare_qiniu_usage.py usage.sqlite3 [--include-unlabeled-edition]
应使用隔离的单次运行库。仅在确认旧版未标注导读/精简属于本讲后才加上该选项。
按原始每次请求的 token 数换价，换模型不继承缓存。计价变化不代表质量或耗时变化。
"""
import argparse
from collections import Counter, defaultdict
from contextlib import closing
import json
import math
from pathlib import Path
import sqlite3


PLUS = "qwen/qwen3.5-plus"
FLASH = "qwen/qwen3.7-flash"
DS = "deepseek/deepseek-v4.1-flash-1214"
UNLABELED = "（未标注视频）"

# 2026-12-26 七牛模型广场 https://www.qiniu.com/ai/models
# 单请求输入上限（含）、未缓存输入、普通缓存命中、输出，元/百万 token。
PRICES = {
    "z-ai/glm-5.4": [(1000000, 8, 2, 28)],
    FLASH: [(32000, .2, .04, .8), (256000, .6, .12, 2.4), (1000000, 1.2, .24, 4.8)],
    "doubao-seed-2.0-mini": [(32000, .2, .04, 2), (128000, .4, .08, 4), (256000, .8, .16, 8)],
    "tencent/hy4.1-flash": [(1048576, .5, .02, 2)],
}


def load_rows(db, include_unlabeled_edition=False):
    with closing(sqlite3.connect(Path(db).resolve().as_uri() + "?mode=ro", uri=True)) as conn:
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA query_only=ON")
        rows = conn.execute(
            "SELECT job,stage,model,prompt_tokens,cached_tokens,completion_tokens,call_count,"
            "cost_cny,price_source,latency_ms,status FROM api_usage ORDER BY id"
        ).fetchall()
    if len({r["job"] for r in rows} - {UNLABELED, "", None}) != 1:
        raise ValueError("请使用只有一个已标注任务的隔离用量库")
    selected = []
    for row in rows:
        if row["job"] in (UNLABELED, "", None):
            if row["stage"] not in ("讲义重点导读", "精简讲义"):
                raise ValueError("另有未标注调用，无法确认归属")
            if not include_unlabeled_edition:
                continue
        p, hit, out = row["prompt_tokens"], row["cached_tokens"], row["completion_tokens"]
        cost = row["cost_cny"]
        if cost is None or not math.isfinite(cost) or cost < 0 or row["price_source"] in ("", None, "unknown"):
            raise ValueError("存在报价不明的调用，无法给出完整成本")
        if row["call_count"] != 1 or not 0 <= hit <= p or out < 0 or p + out == 0:
            raise ValueError("需要逐次请求的有效 token 记录，聚合行无法判断单次价格档位")
        selected.append(row)
    return selected, len(rows) - len(selected)


def category(stage):
    if "板级 OCR" in stage:
        return "首轮" if "首轮" in stage else "终稿与提图"
    for name in ("分章写稿", "内容校验", "局部纠错", "讲义重点导读", "精简讲义"):
        if name in stage:
            return name
    return "其他"


def price(model, prompt, output, cached=0):
    for upper, raw, hit, generated in PRICES[model]:
        if prompt <= upper:
            return ((prompt - cached) * raw + cached * hit + output * generated) / 1e6
    raise ValueError("输入超过候选模型的定价区间")


def compare(rows, fallback=0.1):
    if not 0 <= fallback <= 1:
        raise ValueError("复跑费用比例须在 0 和 1 之间")
    grouped = defaultdict(list)
    ds = []
    for r in rows:
        grouped[category(r["stage"]), r["model"]].append(r)
        if r["model"] == DS:
            ds.append(r)
    total = math.fsum(r["cost_cny"] for r in rows)
    # https://www.qiniu.com/ai/model/deepseek/deepseek-v4.1-flash-1214
    # 对不变的 DeepSeek 请求保留实测缓存，分别按整场闲时和高峰重算。
    ds_base = math.fsum(r["cost_cny"] for r in ds)
    ds_low = math.fsum((r["prompt_tokens"] - .98*r["cached_tokens"] +
                        4*r["completion_tokens"]) / 1e6 for r in ds)
    summary = []
    for (stage, model), group in grouped.items():
        latency = sorted(r["latency_ms"] for r in group if r["latency_ms"] is not None)
        summary.append(dict(stage=stage, model=model, requests=len(group),
                            prompt=sum(r["prompt_tokens"] for r in group),
                            cached=sum(r["cached_tokens"] for r in group),
                            output=sum(r["completion_tokens"] for r in group),
                            p95_ms=latency[math.ceil(len(latency)*.95)-1] if latency else None,
                            recorded_cny=round(math.fsum(r["cost_cny"] for r in group), 6)))
    ocr = {"首轮", "终稿与提图"}
    review = {"内容校验", "局部纠错"}
    scenarios = {"首轮": {"首轮"}, "OCR与提图": ocr, "内容校验": {"内容校验"}, "评审与纠错": review,
                 "OCR与提图及内容校验": ocr | {"内容校验"},
                 "OCR与提图及评审纠错": ocr | review,
                 "再含分章阶段的Plus调用": ocr | review | {"分章写稿"}}
    alternatives = []
    for name, targets in scenarios.items():
        affected = [r for r in rows if r["model"] == PLUS and category(r["stage"]) in targets]
        if not affected:
            continue
        replaced = math.fsum(r["cost_cny"] for r in affected)
        for candidate in PRICES:
            new = math.fsum(price(candidate, r["prompt_tokens"], r["completion_tokens"])
                            for r in affected)
            est = total - replaced + new
            peak = est - ds_base + 2*ds_low
            alternatives.append(dict(scope=name, candidate=candidate, requests=len(affected),
                                     candidate_cny=round(new, 6), total_cny=round(est, 6),
                                     ds_offpeak_cny=round(est - ds_base + ds_low, 6),
                                     ds_peak_cny=round(peak, 6),
                                     ds_peak_plus_fallback_cny=round(peak + fallback * replaced, 6)))
    return dict(requests=len(rows), errors=sum(r["status"] != "ok" for r in rows),
                price_sources=Counter(r["price_source"] for r in rows),
                recorded_cny=round(total, 6), baseline_ds_peak_cny=round(total - ds_base + 2*ds_low, 6),
                fallback_fraction_of_replaced_cost=fallback, stages=summary, scenarios=alternatives)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("db", type=Path)
    parser.add_argument("--include-unlabeled-edition", action="store_true")
    parser.add_argument("--fallback", type=float, default=.1, help="额外重跑 Plus 的费用占被替换费用的比例")
    args = parser.parse_args()
    rows, excluded = load_rows(args.db, args.include_unlabeled_edition)
    result = compare(rows, args.fallback)
    result["excluded_unlabeled"] = excluded
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
