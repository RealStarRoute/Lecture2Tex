#!/usr/bin/env bash
# 当前正式入口：整板采集 → ASR → 板级 OCR → 手绘图提取 → ⑤ 互证(含嵌图)
#                 → ⑥ JSON to TeX（API）→ ⑦ Text to PDF（本地编译）。
# 用法：./run.sh <工作目录> <视频文件名> [--audio-only]
# 例子：./run.sh data/1 1.mp4
#
# SKIP 逗号分隔跳步（1-9，其中 6 已并入 5），例如 SKIP=1,3；
#   9 = ⑥b 内容校验（在 ⑥ 写稿与 ⑦ 编译之间；仅供调试，正常断点也会自动补跑）；
# START_LLM=1 自动拉起 llama-server（⑤/⑥需要时）；
# KEEP_LLM=1 跑完不关（连续实验时留着，省十几秒加载）。
# REFINE 默认 1：在 ④ 后跑 ⑤ OCR×ASR 互证（同时把 ④ 的图按 ASR 时间并进 fuse.json），
# ⑥ 随后直接读 fuse.json；
# REFINE=0 关闭互证，⑥ 会报找不到 fuse.json。
#   REFINE_PROFILE=stub（默认，离线）| local | api
#   REFINE_APPLY=1 另写 asr.guard.json / ocr.guard.json（原文件仍不改）
# 旧的按行切下游（lines.json）已从正式入口移除；独立 06 已并入 ⑤。
#
# ASR 使用独立 venv 的 Qwen3-ASR + ForcedAligner。启用 API OCR 时，
# 先用板书辅助转写，再用转写完善板书识别。
#
# ⑥b 内容校验（SKIP=9 可关）：notes.tex（+ fuse.json）→ content_review.json。
#   确认错误 → **只对错误所在的最小单元打局部补丁**（不重写全文），补丁写进
#   暂存副本 notes.patch.tex，逐条验收并复查全文，复查通过才由
#   Python 原子替换到 notes.tex；任一环节不成立就整份放弃，正式 TeX 与旧 PDF
#   都保持原样，非 0 退出。暂存文件归 Python 所有，本脚本不读也不复制它们。
#   CONTENT_REVIEW=0 降级：仅初评程序故障降级，有共识问题仍暂停（报告里照样记录）；
#   CONTENT_PATCH=0：只报告，连局部补丁也不打（等价于旧的只报告模式）。
set -euo pipefail

# ─────────────────────────────────────────────── 硬件自适应防卡顿调度
# 默认开启 GENTLE_MODE=1：按本机 CPU 核数与显存动态分配线程/批大小，
# 并把流水线进程降为低 CPU/IO 优先级，确保前台桌面、浏览器与鼠标不卡顿。
# 如需满血跑分，可设 GENTLE_MODE=0 或显式指定 SCAN_WORKERS / ASR_BATCH。
GENTLE_MODE="${GENTLE_MODE:-1}"
if [[ "$GENTLE_MODE" != "0" ]]; then
  _TOTAL_CPUS="$(nproc 2>/dev/null || echo 4)"
  _BUDGET=$(( _TOTAL_CPUS / 3 ))
  (( _BUDGET < 2 )) && _BUDGET=2
  (( _BUDGET > 6 )) && _BUDGET=6
  export OMP_NUM_THREADS="${OMP_NUM_THREADS:-$_BUDGET}"
  export OPENBLAS_NUM_THREADS="${OPENBLAS_NUM_THREADS:-$_BUDGET}"
  export MKL_NUM_THREADS="${MKL_NUM_THREADS:-$_BUDGET}"
  export NUMEXPR_NUM_THREADS="${NUMEXPR_NUM_THREADS:-$_BUDGET}"
  export TORCH_NUM_THREADS="${TORCH_NUM_THREADS:-$_BUDGET}"
  if [[ -z "${SCAN_WORKERS:-}" ]]; then
    if (( _TOTAL_CPUS <= 8 )); then SCAN_WORKERS=1; else SCAN_WORKERS=2; fi
  fi
  if [[ -z "${BOARDSCAN_RENDER_MAX_FRAMES:-}" ]]; then
    _MEM_KB="$(awk '/^MemTotal:/ {print $2; exit}' /proc/meminfo 2>/dev/null || true)"
    if [[ -n "$_MEM_KB" ]] && (( _MEM_KB <= 10485760 )); then
      export BOARDSCAN_RENDER_MAX_FRAMES=16
    else
      export BOARDSCAN_RENDER_MAX_FRAMES=24
    fi
  fi
  export FFMPEG_THREADS="${FFMPEG_THREADS:-2}"
  if [[ -z "${ASR_BATCH:-}" ]]; then
    _VRAM_MB="$(nvidia-smi --query-gpu=memory.total --format=csv,noheader,nounits 2>/dev/null | head -n 1 | tr -dc '0-9' || true)"
    if [[ -n "$_VRAM_MB" ]] && (( _VRAM_MB >= 14000 )); then
      ASR_BATCH=8
    elif [[ -n "$_VRAM_MB" ]] && (( _VRAM_MB >= 8000 )); then
      ASR_BATCH=6
    else
      ASR_BATCH=4
    fi
  fi
  renice -n 10 -p $$ >/dev/null 2>&1 || true
  command -v ionice >/dev/null 2>&1 && ionice -c 2 -n 6 -p $$ >/dev/null 2>&1 || true
fi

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
  # ⑤ 拉起的那个 120s 内没就绪、⑥ 又来调用：接着等它，不要再起一个。
  # 以前会再起一个并覆盖 LLM_PID，第一个就成了没人关的孤儿（data/1 断网实测：
  # 3 个孤儿 llama-server 占着 7G 显存，后面的采集只能和它们抢）。
  if [ "$LLM_STARTED" = "1" ] && _llm_alive "$LLM_PID"; then
    echo "  继续等 llama-server 就绪（PID $LLM_PID）…"
    for _ in $(seq 1 60); do
      curl -s --max-time 2 http://127.0.0.1:8080/health | grep -q ok && return 0
      _llm_alive "$LLM_PID" || break
      sleep 2
    done
    echo "  ⚠️ llama-server 仍未就绪"
    return 1
  fi
  echo "拉起 llama-server…"
  # `exec` 让子 shell **被 llama-server 取代**，这样 $! 就是服务自己的 PID。
  # 有了 PID 才能只关自己拉起的那个（用 pkill 会误杀别人的服务，见上面）。
  ( cd "$HOME/llm" && exec nohup ./bin13/llama-b11382/llama-server \
      -m models/Qwen3-8B-Q4_K_M.gguf --host 127.0.0.1 --port 8080 \
      -ngl 99 -c 24576 -np 1 -ctk q8_0 -ctv q8_0 -t 8 --jinja -a qwen3-8b \
      > "$V/logs/llama-server.log" 2>&1 ) &
  LLM_PID=$!
  LLM_STARTED=1
  echo "  等 llama-server 就绪（PID $LLM_PID）…"
  for _ in $(seq 1 60); do
    curl -s --max-time 2 http://127.0.0.1:8080/health | grep -q ok && return 0
    _llm_alive "$LLM_PID" || { echo "  ⚠️ llama-server 已退出，见 $V/logs/llama-server.log"; return 1; }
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
AUDIO_ONLY=0
# ⑥ 写稿后端：默认跟 OCR 走——OCR 用 API 时写稿也用同一个网关（与 ⑤ 互证一致），
# --OCRlocal 时用本地 llama-server（离线可跑）。--TEXapi / --TEXlocal 显式指定。
TEX_BACKEND=${TEX_BACKEND:-}
for arg in "${@:3}"; do
  case "$arg" in
    --OCRapi) OCR_BACKEND=api ;;
    --OCRlocal) OCR_BACKEND=local ;;
    --TEXapi) TEX_BACKEND=api ;;
    --TEXlocal) TEX_BACKEND=local ;;
    --audio-only) AUDIO_ONLY=1 ;;
    *)
      echo "usage: ./run.sh <workdir> <video> [--OCRapi|--OCRlocal] [--TEXapi|--TEXlocal] [--audio-only]" >&2
      exit 2 ;;
  esac
done
[[ -z "$TEX_BACKEND" ]] && { [[ "$OCR_BACKEND" == "api" ]] && TEX_BACKEND=api || TEX_BACKEND=local; }
# 全链路默认整图 API。本地 PaddleOCR-VL 整图会把整块板当成一个公式（乱码、循环），
# 改走 hybrid（先找文字行再逐块识别，找不到就退回切片）。data/1 对 ocr_gt.json（10 板）：
# whole TER 46.6% / 中文召回 70.4% / 数学 60.8%；hybrid 21.3% / 88.7% / 81.8%，耗时 7→14 分钟。
if [[ "$OCR_BACKEND" == "local" ]]; then OCR_MODE=${OCR_MODE:-hybrid}; else OCR_MODE=${OCR_MODE:-whole}; fi
V=$(cd "$V" && pwd)
VID="$V/$NAME"
ROOT="$(cd "$(dirname "$0")" && pwd)"
S="$ROOT/steps"
cd "$ROOT"

# 本地 API 用量记账标签：视频名默认取「课程/讲次」或文件名，阶段在每一步开始时由 say() 写入。
if [[ -z "${LECTURE_API_JOB:-}" ]]; then
  _v_base="$(basename "$V")"
  _v_parent="$(basename "$(dirname "$V")")"
  _v_grand="$(basename "$(dirname "$(dirname "$V")")")"
  if [[ "$_v_base" == "audio-only" && "$_v_parent" =~ ^[0-9]+$ && -n "$_v_grand" && "$_v_grand" != "data" && "$_v_grand" != "." ]]; then
    export LECTURE_API_JOB="${_v_grand} · 第 ${_v_parent} 讲（仅语音）"
  elif [[ "$_v_base" =~ ^[0-9]+$ && -n "$_v_parent" && "$_v_parent" != "data" && "$_v_parent" != "." ]]; then
    if [[ "$AUDIO_ONLY" == "1" ]]; then
      export LECTURE_API_JOB="${_v_parent} · 第 ${_v_base} 讲（仅语音）"
    else
      export LECTURE_API_JOB="${_v_parent} · 第 ${_v_base} 讲"
    fi
  else
    if [[ "$AUDIO_ONLY" == "1" ]]; then
      export LECTURE_API_JOB="${NAME%.*}（仅语音）"
    else
      export LECTURE_API_JOB="${NAME%.*}"
    fi
  fi
fi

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
# 加载统一配置中心 lecture2tex.json 的默认值（显式传入的环境变量优先级永远最高）
if [[ -f "$S/config_center.py" ]]; then
  _cfg_env="$("$PY" "$S/config_center.py" --shell-defaults 2>/dev/null || true)"
  if [[ -n "$_cfg_env" ]]; then
    # 本地后端，或已通过 DEEPSEEK_MODEL 指定共用网关模型（且未单独配 TIER2_API）时，
    # 不注入 lecture2tex.json 的默认中转模型名，让 ⑥/⑥b 自动继承 DEEPSEEK_MODEL。
    if [[ "$TEX_BACKEND" != "api" ]] || { [[ -n "${DEEPSEEK_MODEL:-}" ]] && [[ -z "${TIER2_API:-}" ]]; }; then
      _cfg_env="$(printf '%s\n' "$_cfg_env" | grep -vE 'TIER2_MODEL|CONTENT_REVIEW_MODEL' || true)"
    fi
    eval "$_cfg_env"
  fi
fi
SKIP=",${SKIP:-},"
skip() { [[ "$SKIP" == *",$1,"* ]]; }
ASR_PY=${ASR_PY:-$HOME/venvs/asr/bin/python}
if ! skip 2 && ! "$ASR_PY" -c "import qwen_asr, onnxruntime" >/dev/null 2>&1; then
  echo "Qwen3-ASR 环境不可用：请按 steps/02_asr/README.md 配置 $ASR_PY" >&2
  exit 3
fi
RUN_T0=$(date +%s)
LAST_T=$RUN_T0
LAST_STEP=""
# 每进入一步打印上一步耗时；客户端按「═══ N/7 … ═══」解析进度，计时行另起一行
say() {
  local now; now=$(date +%s)
  [ -n "$LAST_STEP" ] && printf '  ⏱ %s 用时 %ds（累计 %ds）\n' "$LAST_STEP" $((now - LAST_T)) $((now - RUN_T0))
  LAST_T=$now; LAST_STEP="$*"
  export LECTURE_API_STAGE="$*"      # 之后启动的子进程都继承：直连 API 本地按阶段记账
  printf '\n\033[1m═══ %s ═══\033[0m\n' "$*"
  if [[ -n "${PIPELINE_EVENTS_FILE:-}" ]]; then
    "$PY" -c 'import json,sys,time; open(sys.argv[1],"a",encoding="utf-8").write(json.dumps({"event":"stage","label":sys.argv[2],"ts":round(time.time(),3)},ensure_ascii=False)+"\n")' \
      "$PIPELINE_EVENTS_FILE" "$*" 2>/dev/null || true
  fi
}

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

# ── ① 整板采集（+ 可选并行 ② ASR）────────────────────────────────────
# PARALLEL_PIPELINE=1（默认）时：
#   • 当无需两轮 OCR→ASR（--OCRlocal / SKIP=3）且 ①② 都未跳过时，① ‖ ② 并行；
#   • 当 --OCRapi 且 ③④ 都未跳过时，③b（或单轮 ③）‖ ④ 并行（③ 为纯云端 HTTP，零显存冲突）。
# 设为 PARALLEL_PIPELINE=0 可回退严格串行。
PARALLEL_PIPELINE=${PARALLEL_PIPELINE:-1}
ASR_ALREADY_RAN=0
PICTURES_ALREADY_RAN=0

_run_asr() {
  local ocr_ctx=() terms_arg=()
  if [[ "${TWO_PASS:-0}" == "1" && -f "$V/ocr.pass1.json" ]]; then
    ocr_ctx=(--ocr "$V/ocr.pass1.json")
  elif [ -f "$V/ocr.json" ]; then
    ocr_ctx=(--ocr "$V/ocr.json")
  fi
  [ ${#ocr_ctx[@]} -eq 0 ] && terms_arg=(--hotwords-file "$S/02_asr/hotwords-default.txt")
  "$ASR_PY" -u "$S/02_asr/asr_qwen.py" "$VID" "${ocr_ctx[@]}" "${terms_arg[@]}" \
      --batch-size "${ASR_BATCH:-16}" \
      --json "$V/asr.json" --srt "$V/${NAME%.*}.srt" \
      > "$V/logs/asr.log" 2>&1
}

_run_pictures() {
  local lines_arg="${1:-ocr.json}"
  local images=()
  while read -r rel; do
    [ -n "$rel" ] && images+=(--image "$V/$rel")
  done < <(board_images)
  echo "  板页主图 $(( ${#images[@]} / 2 )) 张（不含派生图）" > "$V/logs/pictures.log"
  "$PY" -u "$S/04_pictures/extract_pictures.py" "$V" "${images[@]}" \
      --lines-json "$lines_arg" >> "$V/logs/pictures.log" 2>&1 || return $?
  "$PY" -u "$S/04_pictures/filter_pictures.py" "$V" --prune \
      >> "$V/logs/pictures.log" 2>&1 || return $?
  if [[ "$OCR_BACKEND" == "api" && "${FIG_REFINE:-1}" == "1" ]]; then
    local fig_args=()
    if [[ "${FIG_TIKZ:-0}" == "1" ]]; then
      fig_args=(--tikz --tikz-k "${FIG_TIKZ_K:-2}" --tikz-rounds "${FIG_TIKZ_ROUNDS:-2}"
                --tikz-mode "${FIG_TIKZ_MODE:-critic}")
    fi
    "$PY" -u "$S/04_pictures/refine_figures.py" "$V" "${fig_args[@]}" \
        >> "$V/logs/pictures.log" 2>&1 || echo "  ⚠️ ④b 精修失败（图保持原样）；详见 $V/logs/pictures.log" >> "$V/logs/pictures.log"
  fi
  if [[ "${FIG_BEAUTIFY:-1}" == "1" ]]; then
    "$PY" -u "$S/04_pictures/beautify.py" "$V" \
        >> "$V/logs/pictures.log" 2>&1 || echo "  ⚠️ ④c 美化失败（用纸面图）；详见 $V/logs/pictures.log" >> "$V/logs/pictures.log"
  fi
}

if [[ "$AUDIO_ONLY" == "1" ]]; then
  # 下游与实际采集到 0 块板的讲义走同一条路径。
  "$PY" - "$V/boards.json" "$NAME" <<'PY_SNIPPET'
import json
import sys
from pathlib import Path

path = Path(sys.argv[1])
manifest = {"video": sys.argv[2], "boards": []}
if path.is_file():
    previous = json.loads(path.read_text(encoding="utf-8"))
    if previous.get("boards") != []:
        sys.exit("仅语音讲义请使用独立工作目录，此目录已包含板书。")
else:
    previous = None
if previous != manifest:
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(manifest, ensure_ascii=False, indent=1), encoding="utf-8")
    temp.replace(path)
PY_SNIPPET
  echo "  仅语音讲义：按 0 板处理"
elif ! skip 1; then
  CAN_PAR_12=0
  if [[ "$PARALLEL_PIPELINE" == "1" ]] && ! skip 2 && { [[ "$OCR_BACKEND" != "api" ]] || skip 3; }; then
    CAN_PAR_12=1
  fi
  if [[ "$CAN_PAR_12" == "1" ]]; then
    say "1/7 整板采集 ‖ 2/7 ASR 转写（并行）"
  else
    say "1/7 整板采集"
  fi
  "$PY" -u "$S/01_wholeboard_capture/boardscan.py" "$VID" --outdir "$V" \
      --workers "${SCAN_WORKERS:-4}" \
      > "$V/logs/wholeboard_capture.log" 2>&1 &
  CAPTURE_PID=$!
  ASR_PID=""
  if [[ "$CAN_PAR_12" == "1" ]]; then
    _run_asr &
    ASR_PID=$!
    ASR_ALREADY_RAN=1
  fi
  _wait_parallel_step "整板采集" "$CAPTURE_PID" "$V/logs/wholeboard_capture.log" 8 || exit $?
  if [ -n "$ASR_PID" ]; then
    _wait_parallel_step "ASR 转写" "$ASR_PID" "$V/logs/asr.log" 4 || exit $?
  fi
fi

# 注：幕布假板过滤已内置进 boardscan.py（受 FILTER_SCREEN_BOARDS / SCREEN_CLS_MODEL 控制），无需再起子进程。

# ── ③ 板级 OCR：整板图 → 每板的区域 LaTeX（board_ocr/*.board_ocr.json）─
# 大型数学对象（矩阵/行列式/方程组）为识别单位；spotted 区域分组后整组识别。
# 末尾把每板结果汇成单文件 ocr.json（人工核对 + ④ 的文字擦除都吃它）。
# OCR 一轮：run_ocr <输出目录> <汇总文件> [board_ocr 额外参数…]
# API 后端默认 board 任务（逐行转写 + 行内 $…$）、关思考、放大 2 倍：
#   data/1 十块板 TER 6.8% → 2.7%，再加讲话上下文 → 1.7%；每板 68s → ~5s。
#   见 steps/03_ocr/OCR_优化评测.md。OCR_TASK=auto 可回到旧的 formula 提示词。
if [[ "$OCR_BACKEND" == "api" ]]; then
  # --workers：API 每张图 4~15s 都在等网关，并发 4 张（data/2 24 张：串行 152s）
  OCR_ARGS=(--task "${OCR_TASK:-board}" --no-think --upscale "${OCR_UPSCALE:-2}"
            --workers "${OCR_WORKERS:-4}")
else
  OCR_ARGS=(--task auto)
fi
run_ocr() {
  local outdir="$1" out_json="$2"; shift 2
  # board_ocr 收目录时会把 *_src/_ocr/_revealed/_ink 一起识别（RUNBOOK 里这些
  # 都是派生图），所以用一个只含主图的临时 staging 目录（符号链接，不复制）。
  local stage _rc
  stage=$(mktemp -d)
  while read -r rel; do
    [ -n "$rel" ] && ln -sf "$V/$rel" "$stage/$(basename "$rel")"
  done < <(board_images)
  echo "  板页主图 $(ls -1 "$stage" | wc -l) 张（已排除 _src/_ocr/_revealed/_ink）"
  _rc=0
  "$PY" -u "$S/03_ocr/board_ocr.py" "$stage" \
      --mode "$OCR_MODE" "${OCR_ARGS[@]}" --ocr-backend "$OCR_BACKEND" --outdir "$outdir" "$@" \
      > "$V/logs/$(basename "$outdir").log" 2>&1 || _rc=$?
  rm -rf "$stage"
  [ $_rc -eq 0 ] || { tail -5 "$V/logs/$(basename "$outdir").log" >&2; exit $_rc; }
  tail -2 "$V/logs/$(basename "$outdir").log"
  "$PY" -u "$S/03_ocr/collect_board_ocr.py" "$V" --ocr-dir "$outdir" --out "$out_json" \
      > "$V/logs/collect_ocr.log" 2>&1
  tail -1 "$V/logs/collect_ocr.log"
}
# OCR ⇄ ASR 互为上下文，排成无环的三步：
#   ③a OCR 首轮（无语音）→ ②' ASR（用 ③a 的板书）→ ③b OCR 终稿（用 ② 的讲话）
# 云端识别且需要重新转写时分两轮。已有 asr.json 时可直接带上讲话上下文。
TWO_PASS=0
[[ "$OCR_BACKEND" == "api" ]] && ! skip 2 && TWO_PASS=1
# ── 无板书降级：口授课/考试课黑板全程无字，① 会产出 0 板。此时 ③ 没有
# 输入（0 图会让 board_ocr 报错退出）、④ 无图可提、⑤ 没有 OCR 行
# （no OCR lines loaded）。自动切纯音频讲义模式：跳 ③④，⑤ 按语音切节，
# ⑥⑦ 照跑——讲义只剩讲解文字，没有板书。
N_BOARDS=-1
if [[ -f "$V/boards.json" ]]; then
  N_BOARDS=$("$PY" -c "import json,sys; print(len(json.load(open(sys.argv[1], encoding='utf-8')).get('boards', [])))" "$V/boards.json")
fi
NO_BOARD=0
if [[ "$N_BOARDS" == "0" ]]; then
  NO_BOARD=1
  TWO_PASS=0
  echo "  ⚠️ 0 板（口授课/考试课）：自动切纯音频讲义模式（跳过 ③④）"
fi
ASR_CTX=()
asr_ctx() {
  ASR_CTX=()
  if [[ "$OCR_BACKEND" == "api" && -f "$V/asr.json" && -f "$V/boards.json" ]]; then
    ASR_CTX=(--asr "$V/asr.json" --boards-json "$V/boards.json")
  fi
}

if ! skip 3 && [[ "$NO_BOARD" == "0" ]]; then
  if [[ "$TWO_PASS" == "1" ]]; then
    say "3/7 板级 OCR · 首轮（给 ASR 当上下文）"
    if [[ "${OCR_PASS1_READY:-0}" == "1" && -s "$V/ocr.pass1.json" ]]; then
      echo "  复用已校验的首轮 OCR"
    else
      run_ocr "$V/board_ocr_pass1" "$V/ocr.pass1.json"
    fi
  else
    if [[ "$PARALLEL_PIPELINE" == "1" && "$OCR_BACKEND" == "api" ]] && ! skip 4; then
      say "3/7 板级 OCR ‖ 4/7 板书手绘图提取（并行）"
      asr_ctx
      run_ocr "$V/board_ocr" "$V/ocr.json" "${ASR_CTX[@]}" &
      OCR_PID=$!
      _run_pictures "ocr.json" &
      PIC_PID=$!
      PICTURES_ALREADY_RAN=1
      _wait_parallel_step "板级 OCR" "$OCR_PID" "$V/logs/board_ocr.log" 3 || exit $?
      _wait_parallel_step "板书手绘图提取" "$PIC_PID" "$V/logs/pictures.log" 4 || exit $?
    else
      say "3/7 板级 OCR"
      # shellcheck disable=SC2046
      asr_ctx
      run_ocr "$V/board_ocr" "$V/ocr.json" "${ASR_CTX[@]}"
    fi
  fi
fi

# ── ②' Qwen3-ASR（③a 之后串行）：时间局部板书当上下文 ─────────────────
if ! skip 2 && [[ "$ASR_ALREADY_RAN" == "0" ]]; then
  say "2/7 ASR 转写（Qwen3-ASR，板书上下文）"
  if ! _run_asr; then
    echo "  ASR 失败，日志：$V/logs/asr.log" >&2
    tail -8 "$V/logs/asr.log" >&2 || true
    exit 1
  fi
  grep -E "^\[Qwen3-ASR\]" "$V/logs/asr.log" | tail -3
fi

# ── ③b OCR 终稿（+ 可选并行 ④ 手绘图提取）──────────────────────────────
_run_ocr_final() {
  asr_ctx
  run_ocr "$V/board_ocr" "$V/ocr.json" "${ASR_CTX[@]}"
  if [[ "$OCR_BACKEND" == "api" && "${ARBITRATE:-1}" == "1" ]]; then
    if "$PY" -u "$S/03_ocr/arbitrate.py" "$V/board_ocr_pass1" "$V/board_ocr" \
        --images "$V/boards" > "$V/logs/arbitrate.log" 2>&1; then
      tail -1 "$V/logs/arbitrate.log"
      "$PY" -u "$S/03_ocr/collect_board_ocr.py" "$V" --ocr-dir "$V/board_ocr" \
          --out "$V/ocr.json" > "$V/logs/collect_ocr.log" 2>&1
    else
      echo "  ⚠️ ③c 仲裁失败（保留终稿原样）；详见 $V/logs/arbitrate.log"
    fi
  fi
}

if ! skip 3 && [[ "$TWO_PASS" == "1" ]]; then
  if [[ "$PARALLEL_PIPELINE" == "1" && "$OCR_BACKEND" == "api" ]] && ! skip 4 && [[ "$NO_BOARD" == "0" ]]; then
    say "3/7 板级 OCR · 终稿 ‖ 4/7 板书手绘图提取（并行）"
    _run_ocr_final &
    OCR_PID=$!
    _run_pictures "ocr.pass1.json" &
    PIC_PID=$!
    PICTURES_ALREADY_RAN=1
    _wait_parallel_step "板级 OCR 终稿" "$OCR_PID" "$V/logs/board_ocr.log" 3 || exit $?
    _wait_parallel_step "板书手绘图提取" "$PIC_PID" "$V/logs/pictures.log" 4 || exit $?
  else
    say "3/7 板级 OCR · 终稿（讲话上下文）"
    _run_ocr_final
  fi
fi

# ── ④ 板书手绘图提取：整板图 → pictures/ + pictures.json ──────────────
if ! skip 4 && [[ "$NO_BOARD" == "0" && "$PICTURES_ALREADY_RAN" == "0" ]]; then
  say "4/7 板书手绘图提取"
  _run_pictures "ocr.json" || exit $?
  tail -3 "$V/logs/pictures.log"
fi

# ── ⑤ 互证：OCR × ASR 对齐 + 纠错 + 按 ASR 嵌图 → fuse.json ─────────────
# 默认跑；失败不阻断后续 ⑥/⑦（⑥ 会明确报找不到 fuse.json）。
# 图片不再是独立一步：pictures.json 在这里作为第三路输入，按「板窗口内的 ASR
# 证据」定位，图片自带时间只作兜底。
if [[ "${REFINE:-1}" == "1" ]] && ! skip 5; then
  if [[ "$NO_BOARD" == "1" ]]; then
    say "5/7 语音分节"
  else
    say "5/7 OCR × ASR 互证 + 嵌图"
  fi
  # 默认走离线确定性 stub（完整保留去重、幻觉过滤、嵌图、切节与 fuse.json 生成，
  # 省去 ⑤ 阶段 ~60 次低收益 LLM 互证调用）；如需开启 LLM 互证可显式设
  # REFINE_PROFILE=api 或 REFINE_PROFILE=local。
  if [[ -z "${REFINE_PROFILE:-}" ]]; then
    REFINE_PROFILE=stub
  fi
  # 把上一轮成品挪开：互证失败时 ⑥ 应明确失败，而不是悄悄读旧 fuse.json。
  if [ -f "$V/fuse.json" ]; then
    mv -f "$V/fuse.json" "$V/fuse.prev.json"
  fi
  if [ -f "$V/fuse.audit.json" ]; then
    mv -f "$V/fuse.audit.json" "$V/fuse.prev.audit.json"
  fi
  REFINE_ARGS=("$V" --profile "$REFINE_PROFILE" --video "$VID")
  [[ "$NO_BOARD" == "1" ]] && REFINE_ARGS+=("--audio-only")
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
    # 图已在 ⑤ 内部按 ASR 证据并入 fuse.json（不再有独立 ⑥）
  else
    echo "⚠️  互证失败，已跳过（⑥ 会因此找不到 fuse.json）；详见 $V/logs/refine.log"
    tail -12 "$V/logs/refine.log" || true
  fi
fi

# ── ⑥ JSON to TeX：fuse.json → notes.tex（调用 API；带可点击时间戳）────
# 参数在这里定好：⑥b 的「按报告重写」要复用同一套端点/模型/预算，只重跑写稿。
TEX_ARGS=()
if [[ "$TEX_BACKEND" == "api" ]]; then
  if [[ -z "${TIER2_API:-}" ]]; then
    # 没单独指定写稿端点：与 ③ OCR / ⑤ 互证共用 api_config.json（密钥不上命令行）
    TEX_ARGS+=(--api shared --max-tokens "${TIER2_MAX_TOKENS:-8192}")
    [[ -n "${TIER2_MODEL:-}" ]] && TEX_ARGS+=(--model "$TIER2_MODEL")
  else
    TEX_ARGS+=(--api "$TIER2_API" --model "${TIER2_MODEL:-GLM-4.6}"
               --max-tokens "${TIER2_MAX_TOKENS:-8192}")
    [[ -n "${TIER2_API_KEY:-}" ]] && TEX_ARGS+=(--api-key "$TIER2_API_KEY")
  fi
fi
[[ -n "${TIER2_PROFILE:-}" ]] && TEX_ARGS+=(--profile "$TIER2_PROFILE")
[[ -n "${TIER2_REASONING_MODE:-}" ]] && TEX_ARGS+=(--reasoning-mode "$TIER2_REASONING_MODE")
[[ "${TIER2_COURSE_LEDGER:-}" == "0" ]] && TEX_ARGS+=(--no-course-ledger)
[[ "${TIER2_COURSE_LEDGER:-}" == "1" ]] && TEX_ARGS+=(--course-ledger)
[[ -n "${TIER2_SECTION_SUMMARY:-}" ]] && TEX_ARGS+=(--section-summary "$TIER2_SECTION_SUMMARY")
WRITER_BACKEND="${WRITER_BACKEND:-dsh_remote}"
if ! skip 7; then
  if [[ "$WRITER_BACKEND" == "dsh_remote" || ( "$WRITER_BACKEND" == "dsh" && "${DSH_FORCE_REMOTE:-0}" == 1 ) ]]; then
    say "6/7 DSH 云端 Agent 讲义生成（完成后独立审校）"
    "$PY" -u "$S/06_dsh_writer/remote_dsh_client.py" "$V" --video "$VID" --out "$V/notes.tex" \
      --mark-mode "${MARK_MODE:-copy}" --timeout "${DSH_TIMEOUT:-1800}" > "$V/logs/dsh_writer.log" 2>&1 || {
        tail -n 12 "$V/logs/dsh_writer.log" >&2
        exit 1
      }
  elif [[ "$WRITER_BACKEND" == "dsh" || "$WRITER_BACKEND" == "dsh_local" ]]; then
    say "6/7 DSH 原生 Agent 讲义生成（自动断点续写，完成后独立审校）"
    DSH_ARGS=(--out "$V/notes.tex" --pdf-dir "$V/build" --mark-mode "${MARK_MODE:-copy}" --timeout "${DSH_TIMEOUT:-1800}")
    [[ -n "${TIER2_API:-}" ]] && DSH_ARGS+=(--api "$TIER2_API")
    [[ -n "${TIER2_MODEL:-}" ]] && DSH_ARGS+=(--model "$TIER2_MODEL")
    "$PY" -u "$S/06_dsh_writer/dsh_writer.py" "$V" "${DSH_ARGS[@]}" \
        > "$V/logs/dsh_writer.log" 2>&1 || {
          echo "⚠️ DSH 讲义生成失败；详见 $V/logs/dsh_writer.log" >&2
          tail -n 12 "$V/logs/dsh_writer.log" >&2
          exit 1
        }
    tail -6 "$V/logs/dsh_writer.log"
  else
    say "6/7 JSON to TeX（$TEX_BACKEND：通读分节 → 逐节写稿）"
    if [[ "$TEX_BACKEND" == "api" ]]; then
      if [[ -z "${TIER2_API:-}" ]]; then
        echo "  ⑥ 走云端：共用 api_config.json${TIER2_MODEL:+ / $TIER2_MODEL}"
      else
        echo "  ⑥ 走云端：$TIER2_API / ${TIER2_MODEL:-GLM-4.6}"
      fi
    else
      START_LLM=${START_LLM:-1}
      _ensure_llm || echo "  ⚠️ 本地 llama-server 没起来：检查 ~/llm 与 START_LLM=0 时 8080 是否有服务" >&2
    fi
    # 句级时间戳形态：link=内部超链接（默认，任何阅读器可点）；
    # copy=PDF JavaScript 复制到剪贴板（Acrobat/PDF-XChange 才有效）
    "$PY" -u "$S/06_json_to_tex/json_to_tex.py" "$V" \
        --mark-mode "${MARK_MODE:-copy}" \
        --out "$V/notes.tex" "${TEX_ARGS[@]}" \
        > "$V/logs/json_to_tex.log" 2>&1 || {
          echo "⚠️ JSON to TeX 失败；详见 $V/logs/json_to_tex.log" >&2
          tail -n 12 "$V/logs/json_to_tex.log" >&2
          exit 1
        }
    tail -6 "$V/logs/json_to_tex.log"
  fi
fi

# ── ⑥b 内容校验（写稿之后、编译之前）──────────────────────────────────
# 只读评审 notes.tex：按真实行号切块，交给 steps/06b_content_review 的多路独立
# 评审（默认 decompose-then-judge + 两次互不可见的 judge），产出
# content_review.json/.md。判定**只看项级证据**：同一条真实行、同一段逐字引文、
# 同一问题类别被 ≥2 条独立评审同时指出且都给了可复核依据，才算「共识通过的可
# 重写问题」；分数只作参考，永远不单独触发报错。
# 有共识问题时：**不再重写全文**，而是只对错误所在的最小单元（行间公式整块 /
# 段落）打补丁 —— 同节前提与相邻推导只作只读上下文。补丁先落在
# notes.patch.tex，**逐条验收并复查全文**，通过后才原子替换 notes.tex；
# 任何一步不通过（范围越界/引文不符/有被拒补丁/复查未过）都保留原 TeX 与旧 PDF，
# 非 0 退出。CONTENT_PATCH=0 退回「只报告，不改稿」。
# SKIP=9 跳过；CONTENT_REVIEW=0 不绕过已确认的问题。
# CONTENT_REVIEW_NO_MODEL=1 离线：只出报告（状态 not_reviewed），不算「已检查」，
# 按既有约定不阻断编译；端点连不上同理（状态 unavailable），绝不冒充通过。
# ⚠️ 断点续跑（SKIP=…,7 只编译）也要过校验：报告不存在、状态不是 pass、或者
#    评审配置/覆盖范围与本次不一致时照样重跑，绝不因为「TeX 已存在」就跳过。
REVIEW_STATE="skipped"

# 端点/模型/预算/评审配置只在这里拼一次：run（真评审）与 query（查报告/查指纹）
# 共用同一份参数。两边各写一份迟早会漂移（比如只给其中一边加超时、或者查指纹
# 时漏了 --aggregate，缓存就会把不匹配的旧报告当「可复用」）。
# 密钥**不进 argv**：评审端自己读 TIER2_API_KEY 环境变量（--api-key 仍保留给
# 直接调 CLI 的场景），这样 `ps` 里看不到 key。
review_common_args() {                 # 把公共参数写进全局数组 REVIEW_COMMON
  REVIEW_COMMON=()
  if [[ -f "$V/chapter_request.json" ]]; then
    local bound
    bound=$("$PY" "$S/06_dsh_writer/numeric_evidence.py" --bound "$V") || exit 1
    [[ "$bound" == "yes" ]] && REVIEW_COMMON+=(--fuse "$V/fuse.verified.json")
  fi
  if [[ "${CONTENT_REVIEW_NO_MODEL:-0}" == "1" ]]; then
    REVIEW_COMMON+=(--skip-model)      # 离线：不调模型，只出报告
  elif [[ "$TEX_BACKEND" == "api" ]]; then
    # 与 ⑥ 同一端点/模型；评审自己的 prompt 与多路调用在内核里
    if [[ -z "${TIER2_API:-}" ]]; then
      REVIEW_COMMON+=(--api shared)
    else
      REVIEW_COMMON+=(--api "$TIER2_API")
    fi
    # 评审模型默认跟随 ⑥，可用 CONTENT_REVIEW_MODEL 单独覆盖
    [[ -n "${CONTENT_REVIEW_MODEL:-${TIER2_MODEL:-}}" ]] && \
      REVIEW_COMMON+=(--model "${CONTENT_REVIEW_MODEL:-$TIER2_MODEL}")
  else
    REVIEW_COMMON+=(--api "http://127.0.0.1:8080/v1"
                    --model "${CONTENT_REVIEW_MODEL:-${TIER2_MODEL:-qwen3-8b}}")
  fi
  # 评审配置：工作流/轮数/聚合方式（改了就换指纹，旧报告不再复用）
  [[ -n "${CONTENT_REVIEW_WORKFLOW:-}" ]] && \
    REVIEW_COMMON+=(--workflow "$CONTENT_REVIEW_WORKFLOW")
  [[ -n "${CONTENT_REVIEW_RUNS:-}" ]] && \
    REVIEW_COMMON+=(--runs "$CONTENT_REVIEW_RUNS")
  [[ -n "${CONTENT_REVIEW_AGGREGATE:-}" ]] && \
    REVIEW_COMMON+=(--aggregate "$CONTENT_REVIEW_AGGREGATE")
  # 预算：块大小一并进指纹，避免改了分块还去复用旧覆盖范围
  [[ -n "${CONTENT_REVIEW_BLOCK_LINES:-}" ]] && \
    REVIEW_COMMON+=(--block-lines "$CONTENT_REVIEW_BLOCK_LINES")
  [[ -n "${CONTENT_REVIEW_BLOCK_CHARS:-}" ]] && \
    REVIEW_COMMON+=(--block-chars "$CONTENT_REVIEW_BLOCK_CHARS")
  [[ -n "${CONTENT_REVIEW_MAX_TOKENS:-}" ]] && \
    REVIEW_COMMON+=(--review-max-tokens "$CONTENT_REVIEW_MAX_TOKENS")
  [[ -n "${CONTENT_REVIEW_TIMEOUT:-}" ]] && \
    REVIEW_COMMON+=(--review-timeout "$CONTENT_REVIEW_TIMEOUT")
  # 多轮独立评审必须非零温度，否则同模型同提示会复用同一决定
  [[ -n "${CONTENT_REVIEW_TEMPERATURE:-}" ]] && \
    REVIEW_COMMON+=(--review-temperature "$CONTENT_REVIEW_TEMPERATURE")
  return 0                         # 末尾的 [[ ]] 为假会让 set -e 直接退出
}

review_run() {                         # review_run <attempt> [额外参数…]
  local attempt="$1"; shift
  review_common_args
  REVIEW_ARGS=("$V" --attempt "$attempt" "${REVIEW_COMMON[@]}" "$@")
  [[ "${CONTENT_REVIEW:-1}" == "0" ]] && REVIEW_ARGS+=(--unblocked)
  return 0
}

review_query() {                       # review_query <--check-report|--check-rewrite|--status-word>
  local mode="$1"; shift
  review_common_args
  "$PY" -u "$S/06b_content_review/content_review.py" "$V" "$mode" "${REVIEW_COMMON[@]}"
}

review_current()  { review_query --check-report; }
review_rewrite_ok() { review_query --check-rewrite; }
review_status_word() { review_query --status-word; }

if [[ "${L2T_IGNORE_REVIEW:-0}" == "1" ]]; then
  TEX_TO_COMPILE="$V/notes.annotated.tex"
  "$PY" -u "$S/06b_content_review/annotate_tex.py" "$V" --out "$TEX_TO_COMPILE" --state manual || exit 1
  [[ -f "$TEX_TO_COMPILE" ]] || exit 1
  echo "  内容校验状态：annotated（用户选择保留标红疑点）"
elif ! skip 9; then
  if [[ ! -f "$V/notes.tex" ]]; then
    if ! skip 7; then
      echo "  ⚠️ 没有 notes.tex（⑥ 被跳过？）：校验无输入，已跳过" >&2
    fi
    REVIEW_STATE="no_notes"
  elif skip 7 && review_current; then
    # 只编译的断点：TeX、fuse、评审配置与「通过态」报告都对得上，才算检查已完成
    REVIEW_STATE="reused"
    echo "  复用已有校验报告：$V/content_review.json（notes.tex 与评审配置均未变）"
  else
    say "6/7 内容校验（分块多路独立评审）"
    review_run 1
    set +e
    "$PY" -u "$S/06b_content_review/content_review.py" "${REVIEW_ARGS[@]}" \
        > "$V/logs/content_review.log" 2>&1
    REVIEW_RC=$?
    set -e
    tail -6 "$V/logs/content_review.log" || true
    # 状态词由 Python 从报告里读（同一份规则，不在这里再判一次版本/哈希）
    REVIEW_WORD="$(review_status_word 2>/dev/null || echo missing)"
    case "$REVIEW_RC:$REVIEW_WORD" in
      4:*)                       REVIEW_STATE="failed";;
      2:*)                       REVIEW_STATE="failed";;
      *:errors)                  REVIEW_STATE="errors";;
      *:pass)                    REVIEW_STATE="pass";;
      *:not_reviewed)            REVIEW_STATE="unverified";;
      *:unavailable)             REVIEW_STATE="unavailable";;
      *:partial)                 REVIEW_STATE="failed";;
      *:stale|*:missing)         REVIEW_STATE="failed";;
      *)                         REVIEW_STATE="failed";;
    esac
    case "$REVIEW_STATE" in
      unverified)
        if [[ "${CONTENT_REVIEW_NO_MODEL:-0}" == "1" ]]; then
          echo "  ⚠️ CONTENT_REVIEW_NO_MODEL=1：只出报告未评审，本次不算「已检查」"
        else
          echo "  ⚠️ 本次未做模型评审：不算「已检查」（见报告 coverage.review）" >&2
        fi
        ;;
      unavailable)
        echo "  ⚠️ 评审端点不可用：本次不算「已检查」，按既有约定不阻断编译" >&2
        echo "     原因见 $V/content_review.json 的 coverage.review" >&2
        ;;
      failed)
        echo "  ⚠️ 内容校验未能完成（退出码 $REVIEW_RC / 状态 $REVIEW_WORD）；详见 $V/logs/content_review.log" >&2
        ;;
    esac

    # 有共识通过的可重写问题 → 先局部纠错，再重写例题或小节（不重写全文）
    if [[ "$REVIEW_STATE" == "errors" ]]; then
      echo "  ❌ 校验发现共识问题：报告 $V/content_review.json"
      if [[ "${CONTENT_REWRITE:-1}" != "1" || "${CONTENT_PATCH:-1}" != "1" ]]; then
        [[ "${CONTENT_PATCH:-1}" != "1" ]] && \
          echo "  ⚠️ CONTENT_PATCH=0：只报告，不做局部纠错" >&2
        REVIEW_STATE="errors_no_rewrite"
      elif ! review_rewrite_ok; then
        # 评审没完整跑完 / 报告不是当前版本：宁可不改，也不能拿半份结论改稿
        echo "  ⚠️ 报告不满足自动改稿条件（评审不完整或版本不符）：只报告，不改稿" >&2
        REVIEW_STATE="errors_no_rewrite"
      else
        say "6/7 按报告做局部纠错（最多三轮，末轮扩大到例题或小节）"
        review_common_args
        # 补丁端点与评审共用；本地后端先确保服务在，否则连不上等于白跑
        if [[ "$TEX_BACKEND" != "api" ]]; then
          START_LLM=${START_LLM:-1}
          _ensure_llm || echo "  ⚠️ 本地 llama-server 没起来：局部纠错可能失败" >&2
        fi
        set +e
        "$PY" -u "$S/06b_content_review/content_review.py" "$V" --auto-repair \
            "${REVIEW_COMMON[@]}" > "$V/logs/content_patch.log" 2>&1
        REVIEW_RC=$?
        set -e
        tail -8 "$V/logs/content_patch.log" || true
        REVIEW_WORD="$(review_status_word 2>/dev/null || echo missing)"
        case "$REVIEW_RC:$REVIEW_WORD" in
          0:partial|0:unavailable|0:not_reviewed)
                            REVIEW_STATE="unverified_after_patch";;
          0:pass)           REVIEW_STATE="patched";;
          0:*)              REVIEW_STATE="patch_failed";;
          1:*|3:*)          REVIEW_STATE="errors_after_patch";;
          5:*)              REVIEW_STATE="patch_refused";;
          6:*)              REVIEW_STATE="unverified_after_patch";;
          4:*|2:*)          REVIEW_STATE="patch_failed";;
          *:errors)         REVIEW_STATE="errors_after_patch";;
          *:unavailable|*:not_reviewed|*:partial)
                            REVIEW_STATE="unverified_after_patch";;
          *)                REVIEW_STATE="patch_failed";;
        esac
        # 注意：这里**不做**任何「备份复制回正式稿」的动作。提交补丁是 Python 的
        # 唯一职责（提交前核对原稿哈希 + 暂存文件哈希，原子替换），shell 一旦用
        # notes.review0.tex 覆盖 notes.tex，就会绕过哈希保护、覆盖并发修改。
        # 失败分支只清理由 Python 自己留下的东西；正式 TeX 与旧 PDF 原样保留。
        if [[ "$REVIEW_STATE" != "patched" ]]; then
          echo "  notes.tex 未被改动（局部补丁未提交）；旧 PDF 原样保留"
        fi
      fi
    fi
  fi
  echo "  内容校验状态：$REVIEW_STATE（报告 $V/content_review.json）"

  TEX_TO_COMPILE="$V/notes.tex"


  case "$REVIEW_STATE" in
    pass|reused|patched)
      "$PY" -u "$S/06b_content_review/annotate_tex.py" "$V" --clear >/dev/null 2>&1 || true
      ;;
    errors|errors_after_patch|patch_refused|errors_no_rewrite)
      [[ "$REVIEW_STATE" == "errors_no_rewrite" ]] && \
        echo "  ⚠️ CONTENT_REWRITE=0 / CONTENT_PATCH=0：只报告，不自动改稿" >&2
      echo "内容校验暂停：仍有共识问题，不编译新 PDF，保留旧 PDF。请重试或手动选择标红编译。" >&2
      exit 1
      ;;
    patch_failed)
      echo "内容校验暂停：纠错或复查未完成（$REVIEW_STATE），不覆盖旧 PDF。" >&2
      exit 1
      ;;
    failed)
      if [[ "${CONTENT_REVIEW:-1}" == "0" ]]; then
        echo "  ⚠️ CONTENT_REVIEW=0：校验自身失败，仍继续编译"
      else
        echo "❌ 内容校验未能完成：无法确认本稿可编译（旧 PDF 原样保留）" >&2
        echo "   排查：$V/logs/content_review.log；报告 $V/content_review.json" >&2
        exit 1
      fi
      ;;
    unverified_after_patch)
      echo "内容校验暂停：纠错或复查未完成（$REVIEW_STATE），不覆盖旧 PDF。" >&2
      exit 1
      ;;
    unavailable)
      [[ "${CONTENT_REVIEW:-1}" == "0" ]] || { echo "评审端点不可用，保留旧 PDF" >&2; exit 1; }
      ;;
    unverified)
      if [[ -n "${L2T_GATEWAY_URL:-}" && "${CONTENT_REVIEW:-1}" != "0" ]]; then
        echo "内容校验未完成，保留旧 PDF，请稍后重试" >&2
        exit 1
      fi
      # 首次评审未完成（离线/端点不可用）：报告存在且如实标注，按既有「宽松」
      # 约定不阻断编译，但状态绝不是 pass —— 下次续跑不会拿它当「已检查」跳过。
      echo "  ⚠️ 本次未完成模型评审：报告已注明未覆盖，继续编译但不视为已检查" >&2
      ;;
  esac
fi

# ── ⑦ Text to PDF：本地编译，内容/格式零改动 ──────────────────────────
TEX_TO_COMPILE="${TEX_TO_COMPILE:-$V/notes.tex}"
if ! skip 8; then
  if [[ -f "$V/chapter_request.json" ]]; then
    "$PY" "$S/06_dsh_writer/numeric_evidence.py" --bound "$V" "$TEX_TO_COMPILE" >/dev/null || exit 1
  fi
  say "7/7 TeX to PDF（本地编译）"
  "$PY" -u "$S/07_tex_to_pdf/tex_to_pdf.py" "$TEX_TO_COMPILE" \
      --outdir "$V/build" > "$V/logs/tex_to_pdf.log" 2>&1 || {
        echo "⚠️ PDF 编译失败；详见 $V/logs/tex_to_pdf.log" >&2
        tail -n 12 "$V/logs/tex_to_pdf.log" >&2
        exit 1
      }
  tail -5 "$V/logs/tex_to_pdf.log"
fi

# 自动生成端到端质量评分卡（不阻断流水线）
if [[ -f "$ROOT/eval/quality_scorecard.py" ]]; then
  "$PY" -u "$ROOT/eval/quality_scorecard.py" "$V" > "$V/logs/quality_scorecard.log" 2>&1 || true
fi
# 自动生成逐讲全链路成本账单 cost_report.json / cost_report.md（不阻断流水线）
if [[ -f "$ROOT/eval/cost_report.py" ]]; then
  "$PY" -u "$ROOT/eval/cost_report.py" "$V" > "$V/logs/cost_report.log" 2>&1 || true
fi

say "全链路完成"
VID_DUR=$(ffprobe -v error -show_entries format=duration -of csv=p=0 "$VID" 2>/dev/null || echo 0)
"$PY" - "$RUN_T0" "$VID_DUR" <<'PY_SNIPPET'
import sys, time
t0, dur = float(sys.argv[1]), float(sys.argv[2] or 0)
tot = time.time() - t0
ratio = f"，占视频时长 {tot / dur * 100:.0f}%" if dur > 0 else ""
print(f"总耗时 {tot / 60:.1f} 分钟（视频 {dur / 60:.1f} 分钟{ratio}）")
PY_SNIPPET
if [[ "$NO_BOARD" == "0" ]]; then
  echo "整板图：$V/boards/"
  echo "板书 LaTeX：$V/board_ocr/"
fi
echo "板表：  $V/boards.json"
echo "语音：  $V/asr.json"
echo "TeX：   $V/notes.tex（⑥ JSON to TeX，含可点击时间戳）"
echo "结构化：$V/tier1.json（调试/评测快照）"
PDF_OUT="$(find "$V/build" -maxdepth 1 -type f -name '*.pdf' 2>/dev/null | sort | tail -n 1)"
if [ -n "$PDF_OUT" ] && [ -f "$PDF_OUT" ]; then
  echo "成稿：  $PDF_OUT（⑦ Text to PDF）"
  if ! skip 8 && [[ "${LECTURE_CLOUD_PUBLISH_IN_CLIENT:-0}" != "1" ]]; then
    PYTHONPATH="$ROOT/client${PYTHONPATH:+:$PYTHONPATH}" "$PY" -m app.cloud_sync "$V" "$PDF_OUT" ||
      echo "⚠️ 云端同步未完成，本地 PDF 已生成" >&2
  fi
else
  echo "成稿：  未生成（第⑦步被跳过或编译失败）"
fi
