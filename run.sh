#!/usr/bin/env bash
# 当前正式入口：整板采集 → ASR → 板级 OCR → 手绘图提取 → ⑤ 互证 → 档1 → 档2。
# 用法：./run.sh <工作目录> <视频文件名>
# 例子：./run.sh data/1 1.mp4
#
# SKIP 逗号分隔跳步（1-6），例如 SKIP=1,3；START_LLM=1 自动拉起 llama-server（⑤/⑥需要时）；
# KEEP_LLM=1 跑完不关（连续实验时留着，省十几秒加载）。
# REFINE 默认 1：在 ③ 后跑 ⑤ OCR×ASR 互证，档1 随后直接读 fuse.json；
# REFINE=0 关闭互证，档1 才回退到 boards.json / board_ocr / asr.json。
#   REFINE_PROFILE=stub（默认，离线）| local | api
#   REFINE_APPLY=1 另写 asr.guard.json / ocr.guard.json（原文件仍不改）
# 旧的按行切下游（lines.json）已从正式入口移除；06_assemble 仍是占位。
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

_ensure_llm() {
  [[ "${START_LLM:-0}" == "1" ]] || return 0
  if curl -s --max-time 2 http://127.0.0.1:8080/health | grep -q ok; then
    return 0
  fi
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
    curl -s --max-time 2 http://127.0.0.1:8080/health | grep -q ok && return 0
    sleep 2
  done
  echo "  ⚠️ llama-server 未在 120s 内就绪"
  return 1
}
# EXIT 覆盖正常结束与 `exit 1`；INT/TERM 覆盖 Ctrl-C。trap 里再判一次标志，
# 所以重复触发也无害。
trap _cleanup_llm EXIT INT TERM

V=${1:?用法: ./run.sh <工作目录> <视频文件名>}
NAME=${2:?用法: ./run.sh <工作目录> <视频文件名>}
# ⚠️ V 必须绝对化：llama-server 那步的子 shell 会先 cd ~/llm 再用
#    "$V/logs/llama-server.log" 重定向日志——相对路径会写到 ~/llm 下
#    不存在的目录，重定向失败 → 服务起不来 → 档2 白等 5 分钟（实测踩过）。
OCR_BACKEND=api
# 档2 默认用**本地** llama-server（离线可跑）；--TEXapi 才走云端。
TEX_BACKEND=${TEX_BACKEND:-local}
for arg in "${@:3}"; do
  case "$arg" in
    --OCRapi) OCR_BACKEND=api ;;
    --OCRlocal) OCR_BACKEND=local ;;
    --TEXapi) TEX_BACKEND=api ;;
    --TEXlocal) TEX_BACKEND=local ;;
    *)
      echo "usage: ./run.sh <workdir> <video> [--OCRapi|--OCRlocal] [--TEXapi|--TEXlocal]" >&2
      exit 2 ;;
  esac
done
# 全链路默认整图 API；--OCRlocal 只切换识别后端，不改变整图输入。
OCR_MODE=whole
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
# 默认 large-v3-turbo（2026-10-18 换）：本机缓存的是 deepdml 的 CT2 转换版；
#   faster-whisper 的别名 large-v3-turbo 指向 mobiuslabsgmbh 那个（本机没缓存、
#   会联网下），所以这里直接写 repo id。50 分钟全片实测 5~8 分钟（large-v3 要 33 分钟）。
#   要回退：ASR_MODEL=large-v3 ./run.sh ...
ASR_MODEL=${ASR_MODEL:-deepdml/faster-whisper-large-v3-turbo-ct2}
ASR_VAD=${ASR_VAD:-0}   # 1=开 VAD；实测能显著减少长段幻觉
VAD_ARG=()
[[ "$ASR_VAD" == "1" ]] && VAD_ARG=(--vad)
SKIP=",${SKIP:-},"
skip() { [[ "$SKIP" == *",$1,"* ]]; }
say() { printf '\n\033[1m═══ %s ═══\033[0m\n' "$*"; }

# ── 板页主图清单（按 01 RUNBOOK：只有 {板名}.png 是给下游的主图）──────────
# capture 会在 boards/ 里同时写 *_src / *_ocr / *_revealed / *_ink 等派生图；
# 直接扫目录会把它们都当板页，OCR 与提图会被喂进好几倍的垃圾。优先按
# boards.json 登记的 image 列表取（只列保留的板页）；没有 boards.json 时
# 退回扫描并过滤掉派生后缀。
board_images() {
  "$PY" - "$V" <<'PY_SNIPPET'
import json, sys
from pathlib import Path

v = Path(sys.argv[1])
bj = v / "boards.json"
if bj.is_file():
    try:
        doc = json.loads(bj.read_text(encoding="utf-8"))
        found = 0
        for b in doc.get("boards", []):
            img = str(b.get("image") or "")
            if img and (v / img).is_file():
                print(img)
                found += 1
        if found:
            sys.exit(0)
    except Exception:
        pass
for p in sorted((v / "boards").glob("*.png")):
    if not p.stem.endswith(("_src", "_ocr", "_revealed", "_ink")):
        print(p.relative_to(v).as_posix())
PY_SNIPPET
}

mkdir -p "$V/logs"
echo "环境: PY=$PY"

# ── ① 整板采集：视频 → boards/ + boards.json ──────────────────────────
if ! skip 1; then
  say "1/6 整板采集"
  "$PY" -u "$S/01_wholeboard_capture/capture.py" "$VID" \
      --outdir "$V" --repair-sample-interval 1.5 --repair-sample-limit 12 \
      > "$V/logs/wholeboard_capture.log" 2>&1 &
  CAPTURE_PID=$!
fi

# ── ② ASR 转写 ────────────────────────────────────────────────────────
if ! skip 2; then
  say "2/6 ASR 转写"
  "$PY" -u "$S/02_asr/asr_whisper.py" "$VID" \
      --language zh --model "$ASR_MODEL" --beam-size 5 "${VAD_ARG[@]}" \
      --hotwords "$HOTWORDS" \
      --json "$V/asr.json" --srt "$V/${NAME%.*}.srt" \
      > "$V/logs/asr.log" 2>&1 &
  ASR_PID=$!
fi

# 整板采集和 ASR 只依赖输入视频，因此并行运行；在进入 OCR 前统一等待。
# 两个 wait 都放在条件分支中，避免 set -e 让第一个失败直接跳过另一个任务。
_wait_parallel_step() {
  local label="$1" pid="$2" log="$3" tail_lines="$4" rc=0
  if [ -n "$pid" ]; then
    if wait "$pid"; then
      echo "  $label 完成"
    else
      rc=$?
      echo "  $label 失败（退出码 $rc），日志：$log" >&2
      tail -8 "$log" >&2 || true
      return "$rc"
    fi
    tail -n "$tail_lines" "$log"
  fi
  return 0
}

_capture_rc=0
_wait_parallel_step "整板采集" "${CAPTURE_PID:-}" "$V/logs/wholeboard_capture.log" 8 || _capture_rc=$?
_asr_rc=0
_wait_parallel_step "ASR" "${ASR_PID:-}" "$V/logs/asr.log" 3 || _asr_rc=$?
if [ "$_capture_rc" -ne 0 ] || [ "$_asr_rc" -ne 0 ]; then
  [ "$_capture_rc" -ne 0 ] && exit "$_capture_rc"
  exit "$_asr_rc"
fi

# ── ③ 板级 OCR：整板图 → 每板的区域 LaTeX（board_ocr/*.board_ocr.json）─
# 大型数学对象（矩阵/行列式/方程组）为识别单位；spotted 区域分组后整组识别。
# 末尾把每板结果汇成单文件 ocr.json（人工核对 + ④ 的文字擦除都吃它）。
if ! skip 3; then
  say "3/6 板级 OCR（大型数学对象）"
  # board_ocr 收目录时会把 *_src/_ocr/_revealed/_ink 一起识别（RUNBOOK 里这些
  # 都是派生图），所以用一个只含主图的临时 staging 目录（符号链接，不复制）。
  STAGE=$(mktemp -d)
  while read -r rel; do
    [ -n "$rel" ] && ln -sf "$V/$rel" "$STAGE/$(basename "$rel")"
  done < <(board_images)
  echo "  板页主图 $(ls -1 "$STAGE" | wc -l) 张（已排除 _src/_ocr/_revealed/_ink）"
  "$PY" -u "$S/03_ocr/board_ocr.py" "$STAGE" \
      --mode "$OCR_MODE" --task auto --ocr-backend "$OCR_BACKEND" --outdir "$V/board_ocr" \
      > "$V/logs/board_ocr.log" 2>&1
  _rc=$?
  rm -rf "$STAGE"
  [ $_rc -eq 0 ] || exit $_rc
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
  while read -r rel; do
    [ -n "$rel" ] && IMAGES+=(--image "$V/$rel")
  done < <(board_images)
  echo "  板页主图 $(( ${#IMAGES[@]} / 2 )) 张（不含派生图）"
  "$PY" -u "$S/04_pictures/extract_pictures.py" "$V" "${IMAGES[@]}" \
      --lines-json ocr.json > "$V/logs/pictures.log" 2>&1
  "$PY" -u "$S/04_pictures/filter_pictures.py" "$V" --prune \
      >> "$V/logs/pictures.log" 2>&1
  tail -3 "$V/logs/pictures.log"
fi

# ── ④.5 ⑤ 互证：OCR × ASR 对齐 + 纠错 → fuse.json ─────────────────────
# 默认跑；失败不阻断后续档1/档2，档1 会自动回退上游。
if [[ "${REFINE:-1}" == "1" ]]; then
  say "4.5/6 OCR × ASR 互证"
  # --OCRapi selects the same shared API configuration for cross-validation.
  # Keep the historical offline stub as the default for --OCRlocal; users can
  # explicitly request the local llama-server with REFINE_PROFILE=local.
  if [[ -z "${REFINE_PROFILE:-}" ]]; then
    if [[ "$OCR_BACKEND" == "api" ]]; then
      REFINE_PROFILE=api
    else
      REFINE_PROFILE=stub
    fi
  fi
  # 把上一轮成品挪开：互证失败时档1 应回退上游，而不是悄悄读旧 fuse.json。
  if [ -f "$V/fuse.json" ]; then
    mv -f "$V/fuse.json" "$V/fuse.prev.json"
  fi
  if [ -f "$V/fuse.audit.json" ]; then
    mv -f "$V/fuse.audit.json" "$V/fuse.prev.audit.json"
  fi
  REFINE_ARGS=("$V" --profile "$REFINE_PROFILE" --video "$VID")
  if [[ "${REFINE_APPLY:-0}" == "1" ]]; then
    REFINE_ARGS+=(--apply)
  fi
  if [[ "$REFINE_PROFILE" == "local" ]]; then
    _ensure_llm || echo "  ⚠️ 本地模型没起来，互证将继续尝试（失败则跳过）"
  fi
  if "$PY" -u "$S/05_refine/tune_ocr_asr.py" "${REFINE_ARGS[@]}" \
      > "$V/logs/refine.log" 2>&1; then
    tail -12 "$V/logs/refine.log"
    # 人能读的版本（节/时间轴/讲稿原话/公式，逐条带来源 id 与时间质量）
    "$PY" -u "$S/05_refine/report.py" "$V" >> "$V/logs/refine.log" 2>&1 \
      || echo "  ⚠️ 互证报告生成失败（不影响 fuse.json）"
    tail -1 "$V/logs/refine.log"
    # ⑥ assemble：把 04 提图的结果按时间戳并进 fuse.json（有 pictures.json 才做；
    # 纯公式板没有图，这一句就是 no-op，不会污染 fuse.json）
    if [ -f "$V/pictures.json" ]; then
      "$PY" -u "$S/06_assemble/assemble_figures.py" "$V" \
          >> "$V/logs/refine.log" 2>&1 \
        && tail -1 "$V/logs/refine.log" \
        || echo "  ⚠️ 图片合并失败（不影响纯文字笔记）"
    fi
  else
    echo "⚠️  互证失败，已跳过（不影响后续档1/档2）；详见 $V/logs/refine.log"
    tail -12 "$V/logs/refine.log" || true
  fi
fi

# ── ⑤ 档1 素材稿：只读 ④.5 的 fuse.json → notes.tex + tier1.json ────────
# --verify-formulas：逐条公式试编译（~1.5s/条，32 条约 1 分钟）——OCR 的
# latex 常有花括号/$ 不配平（2026-10-18 实测 fuse 审计 166 条），不逐条
# 验证降级的话整篇编译必挂。这是 row_tex 的 raw→sanitize→转义引用三级
# 兜底，验证不过的条目降级展示，tier-2 拿到的仍是原始 latex。
if ! skip 5; then
  say "5/6 档1：素材稿（读 fuse.json）"
  "$PY" -u "$S/07_tier1_tex/build_tex_boards.py" "$V" --video "$VID" \
      --compile --verify-formulas > "$V/logs/tier1.log" 2>&1 || \
      echo "⚠️ 档1 编译失败/超时，notes.tex 已生成；详见 $V/logs/tier1.log"
  tail -6 "$V/logs/tier1.log"
fi

# ── ⑥ 档2：本地 LLM 写成真笔记 ────────────────────────────────────────
if ! skip 6; then
  say "6/6 档2：LLM 笔记"
  # 档2 后端：默认**本地** qwen3-8b（离线、2 分钟出 10 节、排版零瑕疵）；
  # --TEXapi 才走云端 GLM-4.6（结构更完整：定理/定义环境多、公式更全，
  # 实测同输入 8966 字 vs 本地 7290 字）。
  TIER2_ARGS=()
  if [[ "$TEX_BACKEND" == "api" ]]; then
    if [[ -z "${TIER2_API:-}" ]]; then
      echo "⚠️  --TEXapi 需要先设 TIER2_API（OpenAI 兼容基地址），已回退本地" >&2
      START_LLM=${START_LLM:-1}
      _ensure_llm
    else
      TIER2_ARGS+=(--api "$TIER2_API" --model "${TIER2_MODEL:-GLM-4.6}"
                   --max-tokens "${TIER2_MAX_TOKENS:-8192}")
      echo "  档2 走云端：$TIER2_API / ${TIER2_MODEL:-GLM-4.6}"
    fi
  else
    # 档2 默认本地 → 默认**自动拉起** llama-server（原来是 START_LLM=1 才拉，
    # 换默认后会 5 分钟超时 Connection refused）。要用自己管理的服务就 START_LLM=0。
    START_LLM=${START_LLM:-1}
    _ensure_llm || echo "  ⚠️ 本地 llama-server 没起来：检查 ~/llm 与 START_LLM=0 时 8080 是否有服务" >&2
  fi
  "$PY" -u "$S/08_tier2_llm/polish_tex.py" "$V" --tier1 "$V/tier1.json" \
      --out "$V/notes_polished.tex" --compile "${TIER2_ARGS[@]}" \
      > "$V/logs/tier2.log" 2>&1 || \
      echo "⚠️ 档2 编译失败/超时，notes_polished.tex 已生成；详见 $V/logs/tier2.log"
  tail -6 "$V/logs/tier2.log"
fi

say "全链路完成"
echo "整板图：$V/boards/"
echo "板表：  $V/boards.json"
echo "板书 LaTeX：$V/board_ocr/"
echo "语音：  $V/asr.json"
echo "素材稿：$V/notes.tex（档1，确定性）"
echo "结构化：$V/tier1.json（档1 → 档2 契约）"
if [ -f "$V/notes_polished.tex" ]; then
  echo "成稿：  $V/notes_polished.tex（档2）"
else
  echo "成稿：  未生成（第⑥步被跳过或未跑）"
fi
