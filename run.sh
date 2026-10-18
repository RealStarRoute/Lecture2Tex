#!/usr/bin/env bash
# 当前正式入口：整板采集 → ASR → 板级 OCR → 手绘图提取 → 档1 素材稿 → 档2 LLM 笔记。
# 用法：./run.sh <工作目录> <视频文件名>
# 例子：./run.sh data/1 1.mp4
#
# SKIP 逗号分隔跳步（1-6），例如 SKIP=1,3；START_LLM=1 自动拉起 llama-server（第⑥步）；
# KEEP_LLM=1 跑完不关（连续实验时留着，省十几秒加载）。
# 旧的按行切下游（lines.json）已从正式入口移除；05_refine / 06_assemble 仍是占位。
set -euo pipefail

# ─────────────────────────────────────────────── llama-server 生命周期
# 以前是「只起不关」：跑完档2 那个 8G 显存的进程一直挂着。后果很实际 ——
# 显存被占着，下一次跑第①步的 YOLOE/DBNet 没显存可用。
# 补上关闭，但**只关自己拉起的那个进程**。
#
# ⚠️ 这里踩过一个真实的坑，别再改回去：
#    第一版用的是 `pkill -x llama-server`。它的语义是**杀掉所有**同名进程 ——
#    于是把用户自己在 8099 端口开的两个调试服务一起杀了（实测发生）。
#    「只关自己拉起的」用 pkill 根本做不到，必须**记下自己的 PID 再按 PID 杀**。
LLM_STARTED=0
LLM_PID=""

# 判断 PID 是否**活着**。/proc 条目存在 ≠ 活着：正在退出的进程和僵尸进程
# 都有 /proc 条目，而且对僵尸发 SIGKILL 也没用（它已经死了）。
# 所以要读 /proc/<pid>/stat 的第 3 个字段看状态，Z 就是僵尸。
_llm_alive() {
  [ -n "${1:-}" ] && [ -d "/proc/$1" ] || return 1
  [ "$(awk '{print $3}' "/proc/$1/stat" 2>/dev/null)" != "Z" ]
}

_cleanup_llm() {
  if [ "$LLM_STARTED" = "1" ] && [ -n "$LLM_PID" ] && [ "${KEEP_LLM:-0}" != "1" ]; then
    echo "关闭 llama-server（PID $LLM_PID，本次由 run.sh 拉起；KEEP_LLM=1 可保留）"
    kill "$LLM_PID" 2>/dev/null || true
    for _ in $(seq 1 40); do               # 最多等 20s，别让下一步抢不到显存
    _llm_alive "$LLM_PID" || break
    sleep 0.5
  done
  if _llm_alive "$LLM_PID"; then           # SIGTERM 不理会时兜底
    echo "  SIGTERM 未退出，改用 SIGKILL"
    kill -9 "$LLM_PID" 2>/dev/null || true
    sleep 1
  fi
fi
}
# EXIT 覆盖正常结束与 `exit 1`；INT/TERM 覆盖 Ctrl-C。trap 里再判一次标志，
# 所以重复触发也无害。
trap _cleanup_llm EXIT INT TERM

V=${1:?用法: ./run.sh <工作目录> <视频文件名>}
NAME=${2:?用法: ./run.sh <工作目录> <视频文件名>}
# ⚠️ V 必须绝对化：llama-server 那步的子 shell 会先 cd ~/llm 再用
#    "$V/logs/llama-server.log" 重定向日志——相对路径会写到 ~/llm 下
#    不存在的目录，重定向失败 → 服务起不来 → 档2 白等 5 分钟（实测踩过）。
V=$(cd "$V" && pwd)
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

# ── ① 整板采集：视频 → boards/ + boards.json ──────────────────────────
if ! skip 1; then
  say "1/6 整板采集"
  "$PY" -u "$S/01_wholeboard_capture/capture.py" "$VID" \
      --outdir "$V" --repair-sample-interval 1.5 --repair-sample-limit 12 \
      > "$V/logs/wholeboard_capture.log" 2>&1
  tail -8 "$V/logs/wholeboard_capture.log"
fi

# ── ② ASR 转写 ────────────────────────────────────────────────────────
if ! skip 2; then
  say "2/6 ASR 转写"
  "$PY" -u "$S/02_asr/asr_whisper.py" "$VID" \
      --language zh --model large-v3-turbo --beam-size 5 \
      --hotwords "$HOTWORDS" \
      --json "$V/asr.json" --srt "$V/${NAME%.*}.srt" \
      > "$V/logs/asr.log" 2>&1
  tail -3 "$V/logs/asr.log"
fi

# ── ③ 板级 OCR：整板图 → 每板的区域 LaTeX（board_ocr/*.board_ocr.json）─
# 大型数学对象（矩阵/行列式/方程组）为识别单位；spotted 区域分组后整组识别。
# 末尾把每板结果汇成单文件 ocr.json（人工核对 + ④ 的文字擦除都吃它）。
if ! skip 3; then
  say "3/6 板级 OCR（大型数学对象）"
  "$PY" -u "$S/03_ocr/board_ocr.py" "$V/boards" \
      --mode hybrid --task auto --outdir "$V/board_ocr" \
      > "$V/logs/board_ocr.log" 2>&1
  tail -5 "$V/logs/board_ocr.log"
  "$PY" -u "$S/03_ocr/collect_board_ocr.py" "$V" \
      > "$V/logs/collect_ocr.log" 2>&1
  tail -2 "$V/logs/collect_ocr.log"
fi

# ── ④ 板书手绘图提取：整板图 → pictures/ + pictures.json ──────────────
# 04 回链（2026-10-17）：整板图虽含手绘图，但独立裁片 + 时间戳是 06 按时间
# 嵌图的前提。extract 自动发现只认旧 board_state_N 命名，板名要显式传。
if ! skip 4; then
  say "4/6 板书手绘图提取"
  IMAGES=()
  for f in "$V"/boards/*.png; do IMAGES+=(--image "$f"); done
  "$PY" -u "$S/04_pictures/extract_pictures.py" "$V" "${IMAGES[@]}" \
      --lines-json ocr.json > "$V/logs/pictures.log" 2>&1
  "$PY" -u "$S/04_pictures/filter_pictures.py" "$V" --prune \
      >> "$V/logs/pictures.log" 2>&1
  tail -3 "$V/logs/pictures.log"
fi

# ── ⑤ 档1 素材稿（确定性，零 LLM）：板 × 片段配对（键 t_done）─────────
# 首跑会扫全片帧检测硬切点并缓存 cuts.json，之后秒级出稿。
if ! skip 5; then
  say "5/6 档1：素材稿（板级配对）"
  "$PY" -u "$S/07_tier1_tex/build_tex_boards.py" "$V" --video "$VID" \
      --compile > "$V/logs/tier1.log" 2>&1
  tail -6 "$V/logs/tier1.log"
fi

# ── ⑥ 档2：本地 LLM 写成真笔记 ────────────────────────────────────────
if ! skip 6; then
  say "6/6 档2：LLM 笔记"
  if [[ "${START_LLM:-0}" == "1" ]]; then
    curl -s --max-time 2 http://127.0.0.1:8080/health | grep -q ok || {
      echo "拉起 llama-server…"
      # `exec` 让子 shell **被 llama-server 取代**，这样 $! 就是服务自己的 PID。
      # 有了 PID 才能只关自己拉起的那个（用 pkill 会误杀别人的服务，见上面）。
      ( cd "$HOME/llm" && exec nohup ./bin13/llama-b11382/llama-server \
          -m models/Qwen3-8B-Q4_K_M.gguf --host 127.0.0.1 --port 8080 \
          -ngl 99 -c 8192 -ctk q8_0 -ctv q8_0 -t 8 --jinja -a qwen3-8b \
          > "$V/logs/llama-server.log" 2>&1 ) &
      LLM_PID=$!
      LLM_STARTED=1
      echo "  等 llama-server 就绪（PID $LLM_PID）…"
      for _ in $(seq 1 60); do
        curl -s --max-time 2 http://127.0.0.1:8080/health | grep -q ok && break
        sleep 2
      done
    }
  fi
  "$PY" -u "$S/08_tier2_llm/polish_tex.py" "$V" --boards \
      --out "$V/notes_polished.tex" --compile \
      > "$V/logs/tier2.log" 2>&1
  tail -6 "$V/logs/tier2.log"
fi

say "全链路完成"
echo "整板图：$V/boards/"
echo "板表：  $V/boards.json"
echo "板书 LaTeX：$V/board_ocr/"
echo "语音：  $V/asr.json"
echo "素材稿：$V/notes.tex（档1，确定性）"
echo "成稿：  $V/notes_polished.tex（档2，需第⑤步）"
