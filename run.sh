#!/usr/bin/env bash
# 一个视频 -> 一份 TeX 笔记。完整说明见 运行流程.md
#
#   ./run.sh data/5 5.mp4
#   HOTWORDS='极限,极限,极限,导数' ./run.sh data/6 6.mp4
#
# 环境变量：
#   PY        主 Python 解释器（默认 ~/venvs/scinote/bin/python）
#   HOTWORDS  ASR 热词（最要紧的词重复三遍；默认按"映射"这一讲给）
#   TECTONIC  tectonic 路径（默认 /tmp/tectonic）
#   SKIP      逗号分隔要跳过的步骤，例如 SKIP=2,4
#   START_LLM =1 时自动拉起 llama-server（跑档2 前）
set -euo pipefail

V=${1:?用法: ./run.sh <工作目录> <视频文件名>}
NAME=${2:?用法: ./run.sh <工作目录> <视频文件名>}
VID="$V/$NAME"
PY=${PY:-$HOME/venvs/scinote/bin/python}
TECTONIC=${TECTONIC:-/tmp/tectonic}
HOTWORDS=${HOTWORDS:-'映射,映射,映射,定义域,定义域,定义域,值域,值域,值域,对应法则,原像,陪域,函数'}
SKIP=",${SKIP:-},"

cd "$(dirname "$0")"
mkdir -p "$V/logs"

skip() { [[ "$SKIP" == *",$1,"* ]]; }
say()  { printf '\n\033[1m═══ %s ═══\033[0m\n' "$*"; }

[[ -f "$VID" ]] || { echo "找不到视频: $VID" >&2; exit 1; }

# ─────────────────────────────────────────────────────────── 1 抽板书行
if ! skip 1; then
  say "1/6 抽板书行（最慢，34.6min 视频约 31 分钟）"
  "$PY" -u src/board_lines_batch.py "$VID" \
      --outdir "$V" --chunk 50 --frames 30 > "$V/logs/batch.log" 2>&1
  tail -3 "$V/logs/batch.log"
fi

# ─────────────────────────────────────────────────────────── 2 ASR
if ! skip 2; then
  say "2/6 ASR 转写"
  "$PY" -u src/asr_whisper.py "$VID" \
      --language zh --model large-v3 --beam-size 5 \
      --hotwords "$HOTWORDS" \
      --json "$V/asr.json" --srt "$V/${NAME%.*}.srt" > "$V/logs/asr.log" 2>&1
  tail -3 "$V/logs/asr.log"
fi

# ─────────────────────────────────────────────────────────── 3 OCR
# 必须在第 4 步之前：refine_lines 的包含关系去重要用 OCR 文本算相似度
if ! skip 3; then
  say "3/6 OCR 板书行"
  "$PY" -u src/ocr_lines.py "$V" > "$V/logs/ocr.log" 2>&1
  tail -3 "$V/logs/ocr.log"
fi

# ─────────────────────────────────────────────────────────── 4 精筛
if ! skip 4; then
  say "4/6 精筛（水印 / 播放器 UI / 重复）"
  "$PY" -u src/refine_lines.py "$V" --video "$VID" --dry-run \
      > "$V/logs/refine_dry.log" 2>&1
  grep -E "判据|合计剔除|丢掉|最终保留" "$V/logs/refine_dry.log" || true
  echo "── 上面是要删的，确认后再删 ──"
  "$PY" -u src/refine_lines.py "$V" --video "$VID" --prune \
      > "$V/logs/refine.log" 2>&1
  tail -2 "$V/logs/refine.log"
fi

# ─────────────────────────────────────────────────────────── 5 档1
if ! skip 5; then
  say "5/6 档1：素材稿（确定性，不用 LLM）"
  "$PY" -u src/build_tex.py "$V" --out "$V/notes.tex" > "$V/logs/build1.log" 2>&1
  tail -4 "$V/logs/build1.log"
fi

# 硬切点缓存：不缓存的话每次都要重扫全部帧（5.mp4 是 62195 帧 / 约 15 分钟）
if [[ ! -f "$V/cuts.json" ]]; then
  say "缓存硬切点 -> $V/cuts.json"
  "$PY" - "$V" <<'PYEOF'
import re, pathlib, json, sys
V = sys.argv[1]
seg = pathlib.Path(V + '/logs/build1.log').read_text(errors='ignore')
i = seg.index('硬切检测'); seg = seg[i:i+400]
n = int(re.search(r'->\s*(\d+)\s*处', seg).group(1))
cuts = [float(x) for x in re.findall(r'([\d.]+)s', seg.split('\n', 1)[1])][:n]
assert len(cuts) == n, '切点解析出 %d 个，日志说 %d 个' % (len(cuts), n)
pathlib.Path(V + '/cuts.json').write_text(json.dumps(cuts))
print('%d 处切点：%s' % (n, ', '.join('%.0fs' % c for c in cuts)))
PYEOF
fi
CUTS=$("$PY" -c "import json;print(','.join(map(str,json.load(open('$V/cuts.json')))))")
echo "复用切点 $(wc -c <<<"$CUTS") 字节"

if ! skip 5; then
  say "档1 重跑（复用切点，秒级）"
  "$PY" -u src/build_tex.py "$V" --out "$V/notes.tex" --cuts "$CUTS" \
      > "$V/logs/build1.log" 2>&1
  tail -3 "$V/logs/build1.log"
  "$TECTONIC" -X compile "$V/notes.tex" --outdir "$V/build" >/dev/null 2>&1 \
      && echo "✅ $V/build/notes.pdf"
fi

# ─────────────────────────────────────────────────────────── 6 档2
if ! skip 6; then
  say "6/6 档2：本地 LLM 生成笔记"
  if [[ "${START_LLM:-0}" == "1" ]]; then
    curl -s --max-time 2 http://127.0.0.1:8080/health | grep -q ok || {
      echo "拉起 llama-server…"
      ( cd "$HOME/llm" && nohup ./bin13/llama-b11382/llama-server \
          -m models/Qwen3-8B-Q4_K_M.gguf --host 127.0.0.1 --port 8080 \
          -ngl 99 -c 8192 -ctk q8_0 -ctv q8_0 -t 8 --jinja -a qwen3-8b \
          > logs/server.log 2>&1 & )
      for _ in $(seq 1 60); do
        curl -s --max-time 2 http://127.0.0.1:8080/health | grep -q ok && break
        sleep 3
      done
    }
  fi
  curl -s --max-time 2 http://127.0.0.1:8080/health | grep -q ok \
    || { echo "❌ llama-server 没起，先跑 运行流程.md §0.6" >&2; exit 1; }

  "$PY" -u src/polish_tex.py "$V" --out "$V/notes2.tex" --cuts "$CUTS" --compile \
      > "$V/logs/build2.log" 2>&1
  grep -E "公式 |结构校验|错误" "$V/logs/build2.log" || true
  echo "✅ 成品: $V/build2/notes2.pdf"
fi

say "全部完成"
ls -la "$V/notes.tex" "$V/notes2.tex" "$V/build2/notes2.pdf" 2>/dev/null || true
