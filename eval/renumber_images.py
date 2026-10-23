#!/usr/bin/env python3
r"""把目录里「还没编号」的图片按阿拉伯数字接着编号（幂等，可反复跑）。

为什么需要
==========
图是一批批丢进来的（先 1–9，后来 25 张 UUID 命名的，可能还有下一批）。手工改名
容易撞号、也不方便回溯，所以统一用这个脚本：**只动非数字名的文件**，接着当前最大
编号往后排，并写一份 `_rename_map.json` 记录原名（可回溯、可 git 复原）。

用法
----
    python eval/renumber_images.py data/test/picture              # 只看会改成什么
    python eval/renumber_images.py data/test/picture --apply      # 真改

已经在用的编号（纯数字名）**一律不动**——标注文件引用的是这些名字，改了就对不上。
"""
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

DERIVED = ("_src", "_ocr", "_revealed", "_ink")


def plan(directory: Path, prefixes: tuple[str, ...]) -> tuple[list[tuple[Path, Path]], int]:
    files = [p for p in sorted(directory.iterdir())
             if p.suffix.lower() in (".png", ".jpg", ".jpeg")
             and not p.stem.endswith(DERIVED)]
    numeric = [p for p in files if re.fullmatch(r"\d+", p.stem)]
    others = [p for p in files if not re.fullmatch(r"\d+", p.stem)]
    start = max((int(p.stem) for p in numeric), default=0) + 1
    moves = [(old, directory / f"{start + i}.png") for i, old in enumerate(others)]
    return moves, len(numeric)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="按阿拉伯数字给未编号的图片接着编号")
    ap.add_argument("directory", type=Path)
    ap.add_argument("--apply", action="store_true", help="真的改名（默认只预览）")
    args = ap.parse_args(argv)

    d = args.directory
    if not d.is_dir():
        print(f"目录不存在：{d}")
        return 2
    # ⚠️ 保护采集产物：板页名（b00e00_s00.png 这种）被 boards.json / pictures.json
    #    引用，改名会直接把整条链路打断。检测到就拒绝。
    board_like = [p for p in d.glob("b*e*s*.png")]
    if (d.parent / "boards.json").is_file() or board_like:
        print(f"  ⛔ {d} 看起来是采集产物（有 boards.json 或 b??e??_s??.png），"
              "板页名被引用，拒绝批量改名")
        return 3
    moves, n_num = plan(d, ())
    if not moves:
        print(f"  {d}: 已有 {n_num} 张编号图，没有未编号的 → 无需改动")
        return 0
    print(f"  {d}: 已有 {n_num} 张编号图；待编号 {len(moves)} 张")
    for old, new in moves:
        print(f"    {old.name}  →  {new.name}")
    if not args.apply:
        print("\n  这是预览。确认无误后加 --apply 执行。")
        return 0

    mapping = {}
    for old, new in moves:
        if new.exists():
            print(f"  ⚠️ 目标已存在，跳过：{new.name}")
            continue
        if old.suffix.lower() in (".jpg", ".jpeg") and new.suffix == ".png":
            from PIL import Image
            Image.open(old).convert("RGB").save(new)
            old.unlink()
        else:
            old.rename(new)
        mapping[old.name] = new.name
    map_path = d.parent / f"rename_map_{d.name}.json"
    if map_path.is_file():
        try:
            mapping = {**json.loads(map_path.read_text(encoding="utf-8")), **mapping}
        except json.JSONDecodeError:
            pass
    map_path.write_text(json.dumps(mapping, ensure_ascii=False, indent=1), encoding="utf-8")
    print(f"\n  ✓ 改名 {len(mapping)} 个；映射表 → {map_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
