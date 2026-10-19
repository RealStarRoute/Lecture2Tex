r"""⑥ assemble：把 04 提图的结果按**时间戳**合并进 fuse.json。

为什么放在 fuse 层而不是改 tex
=============================
旧方案（`emit_figures.py`，git 208d754）是在 `notes.tex` 生成之后插
`% >>> FIG` 标记块——要额外做幂等、要处理「同一张图插两次」、还得和图注/
编号抢位置。而 fuse.json 本来就是「按节+时间轴组织的块」，图只是另一种块
（`kind: "figure"`）：
    匹配 → 插块 → 档1 自然渲染 → 档2 自然消费
所以本步只做一件事：**给每张图找到它该在的那一节、那个时间点，插一个块**。

时间取自哪里（按可信度降序）
===========================
1. `pictures.json` 的 `t_picked`（选中帧的真实时刻，最准）；
2. `t_first`（首次出现）；
3. `source_image` → `boards.json` 里该板的 `t_done`（板写完的时刻）——
   现行 04 的图都带 `source_image`，所以这条是主力；
4. 都没有 → 进「未定位」附录节（不静默丢，也不硬塞到错的地方）。

幂等：每次先删掉已有的 `kind == "figure"` 块再重插，重复跑不会叠加。

用法
----
    python steps/06_assemble/assemble_figures.py data/1
    python steps/06_assemble/assemble_figures.py data/1 --dry-run   # 只看分配结果
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

FIGURE_KIND = "figure"
APPENDIX_TITLE = "板书图（未定位到片段）"


def _t(pic: dict) -> float | None:
    for k in ("t_picked", "t_first"):
        v = pic.get(k)
        if isinstance(v, (int, float)):
            return float(v)
    return None


def _board_window(workdir: Path, pic: dict) -> tuple[float | None, float | None]:
    """按 source_image 去 boards.json 找板的 (t_start, t_done)。"""
    import_path = workdir / "boards.json"
    if not import_path.is_file():
        return None, None
    try:
        doc = json.loads(import_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None, None
    src = str(pic.get("source_image") or "")
    for b in doc.get("boards", []):
        if str(b.get("image") or "") == src:
            t0 = b.get("t_start")
            t1 = b.get("t_done")
            return (float(t0) if isinstance(t0, (int, float)) else None,
                    float(t1) if isinstance(t1, (int, float)) else None)
    return None, None


def _caption(pic: dict) -> str:
    kind = str(pic.get("type") or "图形")
    src = Path(str(pic.get("source_image") or "")).stem
    return f"{kind}（取自板页 {src}）" if src else kind


def _figure_block(pic: dict, workdir: Path) -> dict:
    t = _t(pic)
    t0, t1 = _board_window(workdir, pic)
    quality = "unit"
    if t is None:
        t = t1                       # 退到板写完时刻
        quality = "board_only"
    elif t0 is not None and t1 is not None and t0 <= t <= t1:
        quality = "unit"
    fid = f"fig_{int(pic.get('id') or 0):04d}"
    return {
        "kind": FIGURE_KIND,
        "text": _caption(pic),
        "src": f"figure:{fid}",
        "sources": [f"figure:{fid}"],
        "t": t,
        "t_span": [t0, t1] if (t0 is not None and t1 is not None) else None,
        "time_quality": quality,
        # 档1 靠这个字段出 \includegraphics；相对工作目录
        "image": str(pic.get("image") or ""),
        "board": pic.get("source_image"),
        "bbox": pic.get("bbox_native"),
    }


def _pick_section(sections: list[dict], t: float) -> dict | None:
    """时间落在哪一节；落在缝里/外面就取最近的一节。"""
    best, best_d = None, None
    for s in sections:
        a = s.get("t_start")
        b = s.get("t_end")
        if not isinstance(a, (int, float)) or not isinstance(b, (int, float)):
            continue
        if a <= t <= b:
            return s
        d = min(abs(t - a), abs(t - b))
        if best_d is None or d < best_d:
            best, best_d = s, d
    return best


def _sort_blocks(blocks: list[dict]) -> list[dict]:
    # 同一时刻：讲稿 → 公式 → 图（图放在被讲到的内容之后更自然）
    order = {"speech": 0, "text": 1, "formula": 2, "example": 3, "figure": 4}
    return sorted(blocks, key=lambda b: (b.get("t") is None, b.get("t") or 0.0,
                                         order.get(str(b.get("kind")), 5)))


def assemble(workdir: Path, fuse_name: str = "fuse.json",
             pictures_name: str = "pictures.json", dry_run: bool = False) -> dict:
    wd = workdir
    fuse_path = wd / fuse_name
    if not fuse_path.is_file():
        raise SystemExit(f"找不到 {fuse_path}（先跑 ④.5 互证）")
    fuse = json.loads(fuse_path.read_text(encoding="utf-8"))
    sections = fuse.get("sections") or []

    # 幂等：先摘掉上次插的图块
    removed = 0
    for s in sections:
        keep = []
        for b in s.get("blocks") or []:
            if str(b.get("kind")) == FIGURE_KIND:
                removed += 1
            else:
                keep.append(b)
        s["blocks"] = keep
    sections = [s for s in sections if s.get("id") != 9999 or s.get("blocks")]

    pics = []
    pf = wd / pictures_name
    if pf.is_file():
        doc = json.loads(pf.read_text(encoding="utf-8"))
        pics = [p for p in (doc.get("pictures") or []) if p.get("figure", True)]
    stats = {"figures": 0, "placed": 0, "appendix": 0, "skipped_no_image": 0,
             "removed_previous": removed}
    misplaced: list[dict] = []

    for pic in pics:
        if not pic.get("image"):
            stats["skipped_no_image"] += 1
            continue
        blk = _figure_block(pic, wd)
        stats["figures"] += 1
        t = blk["t"]
        if t is None:
            misplaced.append(blk)
            continue
        sec = _pick_section(sections, float(t))
        if sec is None:
            misplaced.append(blk)
            continue
        sec.setdefault("blocks", []).append(blk)
        stats["placed"] += 1

    for s in sections:
        s["blocks"] = _sort_blocks(s.get("blocks") or [])
    if misplaced:
        sections.append({
            "id": 9999, "title": APPENDIX_TITLE, "title_evidence": {"sources": [], "t": None},
            "t_start": None, "t_end": None, "boards": [], "token_estimate": 0,
            "blocks": _sort_blocks(misplaced), "unknown_time": True,
            "coverage": {"window_units": 0, "matched_units": 0, "block_units": 0},
        })
        stats["appendix"] = len(misplaced)

    fuse["sections"] = sections
    meta = fuse.setdefault("meta", {})
    meta["assemble"] = {"figures": stats["figures"], "placed": stats["placed"],
                        "appendix": stats["appendix"],
                        "removed_previous": removed}
    if not dry_run:
        fuse_path.write_text(json.dumps(fuse, ensure_ascii=False, indent=2),
                             encoding="utf-8")
    return stats


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="⑥ 把 pictures.json 按时间戳并进 fuse.json")
    ap.add_argument("workdir", type=Path)
    ap.add_argument("--fuse", default="fuse.json")
    ap.add_argument("--pictures", default="pictures.json")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args(argv)
    st = assemble(args.workdir, args.fuse, args.pictures, args.dry_run)
    print(f"  图片 {st['figures']} 张：插入 {st['placed']} 张"
          f"，未定位 {st['appendix']} 张"
          + (f"，无图片路径跳过 {st['skipped_no_image']}" if st["skipped_no_image"] else "")
          + (f"（清掉上次插入 {st['removed_previous']} 块）" if st["removed_previous"] else ""))
    return 0


if __name__ == "__main__":
    sys.exit(main())
