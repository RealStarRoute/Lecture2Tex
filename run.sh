#!/usr/bin/env bash
# 当前正式入口：整板采集 → ASR → 板级 OCR → 手绘图提取 → ⑤ 互证(含嵌图)
#                 → ⑥ JSON to TeX（API）→ ⑦ Text to PDF（本地编译）。
# 用法：./run.sh <工作目录> <视频文件名> [--audio-only]
# 例子：./run.sh data/1 1.mp4
#
# SKIP 逗号分隔跳步（1-8，其中 6 已并入 5），例如 SKIP=1,3；
# START_LLM=1 自动拉起 llama-server（⑤/⑥需要时）；
# KEEP_LLM=1 跑完不关（连续实验时留着，省十几秒加载）。
# REFINE 默认 1：在 ④ 后跑 ⑤ OCR×ASR 互证（同时把 ④ 的图按 ASR 时间并进 fuse.json），
# ⑥ 随后直接读 fuse.json；
# REFINE=0 关闭互证，⑥ 会报找不到 fuse.json。
#   REFINE_PROFILE=stub（默认，离线）| local | api
#   REFINE_APPLY=1 另写 asr.guard.json / ocr.guard.json（原文件仍不改）
# 旧的按行切下游（lines.json）已从正式入口移除；独立 06 已并入 ⑤。
#
# ASR_BACKEND=qwen（默认，2026-10-28 起）| whisper
#   qwen：Qwen3-ASR-1.7B + ForcedAligner，跑在独立 venv（ASR_PY，默认 ~/venvs/asr）。
#         **挪到 ③ 之后串行跑**：一是拿本讲板书 OCR 当上下文（术语召回 37%→9x%，
#         见 steps/02_asr/ASR_换模型评测.md），二是峰值 7.7GB 显存不能和 ① 并行。
#         venv 不可用时自动退回 whisper。
#   whisper：旧路径，与 ① 并行。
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

# 统一 API 记账标签：视频名默认取文件名（去扩展名），阶段在每一步开始时由 say() 写入。
# 只有把 base_url 指到网页版的 /v1 中转时，这两个标签才会被用来按视频/阶段记费用；
# 直连服务商、本地 llama-server 不受影响。
export LECTURE_API_JOB="${LECTURE_API_JOB:-${NAME%.*}}"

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
ASR_BACKEND=${ASR_BACKEND:-qwen}
ASR_PY=${ASR_PY:-$HOME/venvs/asr/bin/python}
if [[ "$ASR_BACKEND" == "qwen" ]] && ! "$ASR_PY" -c "import qwen_asr" >/dev/null 2>&1; then
  echo "⚠️ ASR_BACKEND=qwen 但 $ASR_PY 里没有 qwen_asr（见 steps/02_asr/README.md 安装），退回 whisper" >&2
  ASR_BACKEND=whisper
fi
VAD_ARG=()
[[ "$ASR_VAD" == "1" ]] && VAD_ARG=(--vad)
SKIP=",${SKIP:-},"
skip() { [[ "$SKIP" == *",$1,"* ]]; }
RUN_T0=$(date +%s)
LAST_T=$RUN_T0
LAST_STEP=""
# 每进入一步打印上一步耗时；客户端按「═══ N/7 … ═══」解析进度，计时行另起一行
say() {
  local now; now=$(date +%s)
  [ -n "$LAST_STEP" ] && printf '  ⏱ %s 用时 %ds（累计 %ds）\n' "$LAST_STEP" $((now - LAST_T)) $((now - RUN_T0))
  LAST_T=$now; LAST_STEP="$*"
  export LECTURE_API_STAGE="$*"      # 之后启动的子进程都继承：经统一 API 中转时按阶段记账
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

# ── ① 整板采集：视频 → boards/ + boards.json ──────────────────────────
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
  say "1/7 整板采集"
  # 收尾的轨迹重绘 + 换位检测、每板诊断曲线图是纯诊断（2 小时视频约 6 分钟；曲线图里的
  # 中文标注 matplotlib 排字很慢，每板 ~10 秒），默认跳过；CAPTURE_DIAG=1 打开
  # 默认 v2（boardscan.py：粗扫全片 → 按擦除出快照 → 原图合成 + 去重，任意板型/板数）；
  # CAPTURE_ENGINE=v1 用旧的逐帧跟踪（capture.py）
  if [[ "${CAPTURE_ENGINE:-v2}" == "v1" ]]; then
    CAPTURE_EXTRA=()
    [[ "${CAPTURE_DIAG:-0}" == "1" ]] || CAPTURE_EXTRA=(--no-post-analysis --no-diag)
    "$PY" -u "$S/01_wholeboard_capture/capture.py" "$VID" \
        --outdir "$V" --repair-sample-interval 1.5 --repair-sample-limit 12 "${CAPTURE_EXTRA[@]}" \
        > "$V/logs/wholeboard_capture.log" 2>&1 &
  else
    "$PY" -u "$S/01_wholeboard_capture/boardscan.py" "$VID" --outdir "$V" \
        > "$V/logs/wholeboard_capture.log" 2>&1 &
  fi
  CAPTURE_PID=$!
  if [[ "${SERIAL_CAPTURE_ASR:-0}" == "1" ]]; then
    _wait_parallel_step "整板采集" "$CAPTURE_PID" "$V/logs/wholeboard_capture.log" 8 || exit $?
    unset CAPTURE_PID
  fi
fi

# ── ② ASR 转写 ────────────────────────────────────────────────────────
# qwen 后端不在这里跑：推迟到 ③ 之后（要板书当上下文，且不能和 ① 抢显存）。
if ! skip 2 && [[ "$ASR_BACKEND" == "whisper" ]]; then
  say "2/7 ASR 转写"
  "$PY" -u "$S/02_asr/asr_whisper.py" "$VID" \
      --language zh --model "$ASR_MODEL" --beam-size 5 "${VAD_ARG[@]}" \
      --chunk-seconds "${ASR_CHUNK_SECONDS:-0}" \
      --hotwords "$HOTWORDS" \
      --json "$V/asr.json" --srt "$V/${NAME%.*}.srt" \
      > "$V/logs/asr.log" 2>&1 &
  ASR_PID=$!
fi

# 默认并行时先收齐两个子进程的退出状态，再决定是否进入 OCR。
_capture_rc=0
_wait_parallel_step "整板采集" "${CAPTURE_PID:-}" "$V/logs/wholeboard_capture.log" 8 || _capture_rc=$?
_asr_rc=0
_wait_parallel_step "ASR" "${ASR_PID:-}" "$V/logs/asr.log" 3 || _asr_rc=$?
if [ "$_capture_rc" -ne 0 ] || [ "$_asr_rc" -ne 0 ]; then
  [ "$_capture_rc" -ne 0 ] && exit "$_capture_rc"
  exit "$_asr_rc"
fi

# ── ①b 幕布假板过滤（默认开启；FILTER_SCREEN_BOARDS=0 关闭）─────────────
# 过滤照片栏拍到的投影幕布/投屏桌面/讲台照；有二分类权重时同时覆盖黑蓝板讲次。
if [[ "$AUDIO_ONLY" == "0" ]] && ! skip 1 && [[ "${FILTER_SCREEN_BOARDS:-1}" == "1" ]] && [[ -f "$V/boards.json" ]]; then
  FSB_ARGS=("$V" --apply)
  for _cls_cand in "${SCREEN_CLS_MODEL:-}" \
                   "$ROOT/models/blackboard_cls.pt" \
                   "$ROOT/runs/cls/blackboard_v1/weights/best.pt"; do
    if [[ -n "$_cls_cand" && -f "$_cls_cand" ]]; then
      FSB_ARGS+=(--classifier "$_cls_cand")
      break
    fi
  done
  if "$PY" -u "$ROOT/eval/filter_screen_boards.py" "${FSB_ARGS[@]}" \
      >> "$V/logs/wholeboard_capture.log" 2>&1; then
    tail -2 "$V/logs/wholeboard_capture.log"
  else
    echo "  ⚠️ 幕布假板过滤失败（保留原 boards.json）；详见 $V/logs/wholeboard_capture.log"
  fi
fi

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
# 只有 API + qwen 时才分两轮（API 关思考后一轮 ~1 分钟）；其余情况单轮，
# 有现成 asr.json（whisper 已并行跑完）就直接带上讲话上下文。
TWO_PASS=0
[[ "$OCR_BACKEND" == "api" && "$ASR_BACKEND" == "qwen" ]] && ! skip 2 && TWO_PASS=1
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
    say "3/7 板级 OCR"
    # shellcheck disable=SC2046
    asr_ctx
    run_ocr "$V/board_ocr" "$V/ocr.json" "${ASR_CTX[@]}"
  fi
fi

# ── ②' Qwen3-ASR（③a 之后串行）：时间局部板书当上下文 ─────────────────
if ! skip 2 && [[ "$ASR_BACKEND" == "qwen" ]]; then
  say "2/7 ASR 转写（Qwen3-ASR，板书上下文）"
  OCR_CTX=()
  if [[ "$TWO_PASS" == "1" && -f "$V/ocr.pass1.json" ]]; then
    OCR_CTX=(--ocr "$V/ocr.pass1.json")
  elif [ -f "$V/ocr.json" ]; then
    OCR_CTX=(--ocr "$V/ocr.json")
  fi
  # 没有板书时退回通用术语表（有板书时术语表只会拖慢 3~4 倍、不提准确率）
  TERMS_ARG=()
  [ ${#OCR_CTX[@]} -eq 0 ] && TERMS_ARG=(--hotwords-file "$S/02_asr/hotwords-default.txt")
  # batch 16：data/5（35 分钟）转写+对齐 213s → 168s，显存峰值不变（~7.8G），文本 99.98% 相同；
  # 32 反而更慢（显存不够来回腾挪）。ASR_BATCH 可改
  if ! "$ASR_PY" -u "$S/02_asr/asr_qwen.py" "$VID" "${OCR_CTX[@]}" "${TERMS_ARG[@]}" \
      --batch-size "${ASR_BATCH:-16}" \
      --json "$V/asr.json" --srt "$V/${NAME%.*}.srt" \
      > "$V/logs/asr.log" 2>&1; then
    echo "  ASR 失败，日志：$V/logs/asr.log" >&2
    tail -8 "$V/logs/asr.log" >&2 || true
    exit 1
  fi
  grep -E "^\[Qwen3-ASR\]" "$V/logs/asr.log" | tail -3
fi

# ── ③b OCR 终稿：带上 ② 的讲话当辨认参考（ASR→OCR 方向的互证）──────────
if ! skip 3 && [[ "$TWO_PASS" == "1" ]]; then
  say "3/7 板级 OCR · 终稿（讲话上下文）"
  # shellcheck disable=SC2046
  asr_ctx
  run_ocr "$V/board_ocr" "$V/ocr.json" "${ASR_CTX[@]}"
  # ③c 两轮读法在数学记号上不一致的行，看图（不给讲话）仲裁一次：终稿会把
  # 式子往讲话/常理上靠（n=N+2→N+1、上下极限写反），而下游写稿模型照抄。
  # ARBITRATE=0 关闭。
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
fi

# ── ④ 板书手绘图提取：整板图 → pictures/ + pictures.json ──────────────
# 04 回链（2026-10-17）：整板图虽含手绘图，但独立裁片 + 时间戳是 06 按时间
# 嵌图的前提。extract 自动发现只认旧 board_state_N 命名，板名要显式传。
if ! skip 4 && [[ "$NO_BOARD" == "0" ]]; then
  say "4/7 板书手绘图提取"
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
  # ④b 精修：补全被切的笔画 → 白底纸面图；看图写一句说明、找出所配的那行板书
  # （⑤ 据此把图插到那一行后面，不再按板窗口时间猜）。FIG_REFINE=0 关闭；
  # FIG_TIKZ=1 试做 TikZ 重绘（编译 + 看图复核把关，data/2 三张全被拒，默认关）。
  if [[ "$OCR_BACKEND" == "api" && "${FIG_REFINE:-1}" == "1" ]]; then
    FIG_ARGS=()
    [[ "${FIG_TIKZ:-0}" == "1" ]] && FIG_ARGS=(--tikz)
    if "$PY" -u "$S/04_pictures/refine_figures.py" "$V" "${FIG_ARGS[@]}" \
        >> "$V/logs/pictures.log" 2>&1; then
      tail -1 "$V/logs/pictures.log"
    else
      echo "  ⚠️ ④b 精修失败（图保持原样）；详见 $V/logs/pictures.log"
    fi
  fi
  # ④c 美化（全本地）：DBNet 文字检测剔掉混进图里的正文 → 骨架化统一笔宽 → 矢量 PDF。
  # 没有 ~/venvs/paddle_det 时只做重描、不剔正文。FIG_BEAUTIFY=0 关闭。
  if [[ "${FIG_BEAUTIFY:-1}" == "1" ]]; then
    if "$PY" -u "$S/04_pictures/beautify.py" "$V" >> "$V/logs/pictures.log" 2>&1; then
      tail -1 "$V/logs/pictures.log"
    else
      echo "  ⚠️ ④c 美化失败（用纸面图）；详见 $V/logs/pictures.log"
    fi
  fi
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
if ! skip 7; then
  say "6/7 JSON to TeX（$TEX_BACKEND：通读分节 → 逐节写稿）"
  TEX_ARGS=()
  if [[ "$TEX_BACKEND" == "api" ]]; then
    if [[ -z "${TIER2_API:-}" ]]; then
      # 没单独指定写稿端点：与 ③ OCR / ⑤ 互证共用 api_config.json（密钥不上命令行）
      TEX_ARGS+=(--api shared --max-tokens "${TIER2_MAX_TOKENS:-8192}")
      [[ -n "${TIER2_MODEL:-}" ]] && TEX_ARGS+=(--model "$TIER2_MODEL")
      echo "  ⑥ 走云端：共用 api_config.json${TIER2_MODEL:+ / $TIER2_MODEL}"
    else
      TEX_ARGS+=(--api "$TIER2_API" --model "${TIER2_MODEL:-GLM-4.6}"
                 --max-tokens "${TIER2_MAX_TOKENS:-8192}")
      [[ -n "${TIER2_API_KEY:-}" ]] && TEX_ARGS+=(--api-key "$TIER2_API_KEY")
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

# ── ⑦ Text to PDF：本地编译，内容/格式零改动 ──────────────────────────
if ! skip 8; then
  say "7/7 TeX to PDF（本地编译）"
  "$PY" -u "$S/07_tex_to_pdf/tex_to_pdf.py" "$V/notes.tex" \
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
if [ -f "$V/build/notes.pdf" ]; then
  echo "成稿：  $V/build/notes.pdf（⑦ Text to PDF）"
else
  echo "成稿：  未生成（第⑦步被跳过或编译失败）"
fi
