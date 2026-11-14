#!/usr/bin/env bash
# 从源视频重建 data/3。除了可选的 ASR 缓存，不手工拷贝任何板图/图片/中间产物。
#
#   ./eval/reproduce_data3.sh <video> <workdir> [asr.json]
#
# 不传 asr.json 时连 ②ASR 一起跑（约 60 分钟）；传入时复用该转写，
# 只跳过 ②，①③④⑤⑥⑦ 全部重跑（约 16 分钟）。
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
VIDEO="${1:?usage: $0 <video> <workdir> [asr.json]}"
WORKDIR="${2:?usage: $0 <video> <workdir> [asr.json]}"
ASR_CACHE="${3:-}"

VIDEO="$(readlink -f "$VIDEO")"
mkdir -p "$WORKDIR"
WORKDIR="$(readlink -f "$WORKDIR")"
NAME="$(basename "$VIDEO")"

# run.sh 以 workdir 为根；视频放进去，避免不同机器上的路径差异
ln -sfn "$VIDEO" "$WORKDIR/$NAME"

SKIP_ARG=""
if [[ -n "$ASR_CACHE" ]]; then
  ASR_CACHE="$(readlink -f "$ASR_CACHE")"
  cp "$ASR_CACHE" "$WORKDIR/asr.json"
  SKIP_ARG="SKIP=2"
  echo "复用 ASR：$ASR_CACHE（只跳过 ②）"
else
  echo "未提供 ASR 缓存：②ASR 也会重跑"
fi

cd "$ROOT"
if [[ -n "$SKIP_ARG" ]]; then
  env "$SKIP_ARG" ./run.sh "$WORKDIR" "$NAME" --OCRapi --TEXapi
else
  ./run.sh "$WORKDIR" "$NAME" --OCRapi --TEXapi
fi

python3 - "$WORKDIR" <<'PY'
import json
import sys
from pathlib import Path

wd = Path(sys.argv[1])
boards = json.loads((wd / "boards.json").read_text())["boards"]
pics = [p for p in json.loads((wd / "pictures.json").read_text())["pictures"]
        if p.get("figure", True)]
fuse = json.loads((wd / "fuse.json").read_text())
figs = sum(1 for s in fuse["sections"] for b in s.get("blocks", [])
           if b.get("kind") == "figure")
print(f"复现完成：{len(boards)} 板 / {len(pics)} 张真图 / PDF {wd/'build/notes.pdf'}")
print(f"入稿图：{figs} 张，placed={fuse['meta'].get('figures', {}).get('placed')}")
PY
