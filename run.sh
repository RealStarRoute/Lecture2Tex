#!/usr/bin/env bash
# 当前正式入口：新整板采集 + ASR。OCR/排版下游待后续迁移。
# 用法：./run.sh <工作目录> <视频文件名>
# 例子：./run.sh data/1010 1.ts
#
# SKIP=1 跳过整板采集；SKIP=2 跳过 ASR。
set -euo pipefail

V=${1:?用法: ./run.sh <工作目录> <视频文件名>}
NAME=${2:?用法: ./run.sh <工作目录> <视频文件名>}
VID="$V/$NAME"
ROOT="$(cd "$(dirname "$0")" && pwd)"
S="$ROOT/steps"
cd "$ROOT"

[[ -f "$VID" ]] || { echo "找不到视频: $VID" >&2; exit 1; }

CONDA_ENV=${CONDA_ENV:-20260930}
CONDA_ROOT=${CONDA_ROOT:-$HOME/miniconda3}
PY=${PY:-}
if [[ -z "$PY" || ! -x "$PY" ]]; then
  for candidate in "$CONDA_ROOT/envs/$CONDA_ENV/bin/python" \
                   "$HOME/venvs/scinote/bin/python"; do
    if [[ -x "$candidate" ]]; then PY="$candidate"; break; fi
  done
fi
PY=${PY:-$(command -v python3)}
HOTWORDS=${HOTWORDS:-$(paste -sd, "$S/02_asr/hotwords-default.txt")}
SKIP=",${SKIP:-},"
skip() { [[ "$SKIP" == *",$1,"* ]]; }
say() { printf '\n\033[1m═══ %s ═══\033[0m\n' "$*"; }

mkdir -p "$V/logs"
echo "环境: PY=$PY"

if ! skip 1; then
  say "1/2 新整板采集"
  "$PY" -u "$S/01_wholeboard_capture/capture.py" "$VID" \
      --outdir "$V" --repair-sample-interval 1.5 --repair-sample-limit 12 \
      > "$V/logs/wholeboard_capture.log" 2>&1
  tail -8 "$V/logs/wholeboard_capture.log"
fi

if ! skip 2; then
  say "2/2 ASR 转写"
  "$PY" -u "$S/02_asr/asr_whisper.py" "$VID" \
      --language zh --model large-v3-turbo --beam-size 5 \
      --hotwords "$HOTWORDS" \
      --json "$V/asr.json" --srt "$V/${NAME%.*}.srt" \
      > "$V/logs/asr.log" 2>&1
  tail -3 "$V/logs/asr.log"
fi

say "当前阶段完成"
echo "整板图：$V/boards/"
echo "板表：  $V/boards.json"
echo "语音：  $V/asr.json"
echo "旧的 lines.json 下游已从正式入口移除，尚未迁移到 boards.json。"
