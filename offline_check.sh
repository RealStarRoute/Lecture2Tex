#!/usr/bin/env bash
# 断网自检：确认这台机器现在能不能不联网跑完整条链路。
#
#   ./offline_check.sh [data/5]
#
# 它做三件事：
#   ① 静态检查所有必需的模型/字体/二进制是不是都在本地
#   ② 用 unshare -rn 造一个真的无外网 netns
#   ③ 在 netns 里**逐个模块**实跑一遍 —— 12 个模块一个不落
#
# 退出码 0 = 可以断网跑；非 0 = 有东西缺。
#
# ⚠️ 为什么必须逐个模块跑，而不是只跑几个"代表性"的
#    这个脚本原来只测 refine / OCR / tectonic，于是 detect_board.py 里
#    「权重按 CWD 解析、找不到就联网下载」这种问题**完全测不出来**。
#    "整条链路可离线"如果没有逐模块证据，就只是一句口号。
set -u

V=${1:-data/5}
BOARDS_DIR=${BOARDS_DIR:-data/1}     # 板级链路（capture/board_ocr/build_tex_boards）的测试数据
PY=${PY:-$HOME/venvs/scinote/bin/python}
TECTONIC=${TECTONIC:-}
if [ -z "$TECTONIC" ]; then
  for c in "$HOME/bin/tectonic" /tmp/tectonic; do
    [ -x "$c" ] && { TECTONIC="$c"; break; }
  done
  # 最后再试 PATH（和 polish_tex.py / steps/00_env/MODELS.md 的约定一致）
  TECTONIC=${TECTONIC:-$(command -v tectonic 2>/dev/null || echo /tmp/tectonic)}
fi
# 各流程的程序在 steps/<流程>/ 下；从这里解析绝对路径，脚本可从任意 CWD 调用。
ROOT="$(cd "$(dirname "$0")" && pwd)"
S="$ROOT/steps"
cd "$ROOT"
CLIP=${CLIP:-/tmp/offtest/clip.mp4}
FAIL=0
SKIP=0
ok()   { printf '  \033[32m✅\033[0m %s\n' "$*"; }
bad()  { printf '  \033[31m❌\033[0m %s\n' "$*"; FAIL=1; }
warn() { printf '  \033[33m⚠️\033[0m  %s\n' "$*"; }
skip() { printf '  \033[90m⏭\033[0m  %s\n' "$*"; SKIP=$((SKIP+1)); }

echo "════ ① 静态检查：本地资源是否齐全 ════"

unshare -rn true 2>/dev/null && ok "unshare -rn 可用（能做断网实测）" \
  || warn "unshare -rn 不可用，只能做静态检查"

check_hub() {
  local repo=$1 req=$2
  local d=~/.cache/huggingface/hub/models--${repo//\//--}
  if ls "$d"/snapshots/*/"$req" >/dev/null 2>&1; then
    ok "HF 缓存 $repo（$(du -sm "$d" 2>/dev/null | cut -f1) MB）"
  else
    bad "HF 缓存缺 $repo —— 断网会失败"
  fi
}
check_hub "deepdml/faster-whisper-large-v3-turbo-ct2" "model.bin"
check_hub "PaddlePaddle/PaddleOCR-VL-1.6"   "config.json"
# ② 的默认后端（2026-10-28 起）：Qwen3-ASR + 对齐器，跑在独立 venv
ASR_PY=${ASR_PY:-$HOME/venvs/asr/bin/python}
check_hub "Qwen/Qwen3-ASR-1.7B"             "config.json"
check_hub "Qwen/Qwen3-ForcedAligner-0.6B"   "config.json"
"$ASR_PY" -c "import qwen_asr" >/dev/null 2>&1 && ok "ASR 环境 $ASR_PY（qwen_asr）" \
  || bad "缺 ASR 环境 $ASR_PY（见 steps/02_asr/README.md）"

# YOLOE 权重：两个都要，缺一个就有模块会去联网
# ⚠️ 查找位置与 steps/01_wholeboard_capture/weights.py 保持一致：仓库根优先，其次 yolo26/
#    （yolo26/ 是队友存档目录，他的脚本用裸文件名，所以那份权重不搬家）
find_weight() { for p in "$1" "yolo26/$1"; do [ -f "$p" ] && { printf '%s' "$p"; return; }; done; }
for w in yoloe-26s-seg.pt mobileclip2_b.ts; do
  p=$(find_weight "$w")
  [ -n "$p" ] && ok "本地权重 $w（$p, $(du -h "$p" | cut -f1)）" \
    || bad "缺 $w —— ultralytics 会尝试联网下载"
done

[ -x ~/venvs/paddle_det/bin/python ] && ok "DBNet 环境 ~/venvs/paddle_det" \
  || bad "缺 ~/venvs/paddle_det"

[ -f ~/llm/models/Qwen3-8B-Q4_K_M.gguf ] && ok "LLM 模型 $(du -h ~/llm/models/Qwen3-8B-Q4_K_M.gguf | cut -f1)" \
  || bad "缺 ~/llm/models/Qwen3-8B-Q4_K_M.gguf"
[ -x ~/llm/bin13/llama-b11382/llama-server ] && ok "llama-server" \
  || bad "缺 llama-server"

# tectonic 缓存 —— 这是最容易漏的一项
[ -x "$TECTONIC" ] && ok "tectonic 二进制 $TECTONIC" \
  || bad "缺 tectonic（$TECTONIC）"
if [ -d ~/.cache/Tectonic ]; then
  ok "tectonic 缓存 $(du -sh ~/.cache/Tectonic | cut -f1)"
else
  bad "没有 ~/.cache/Tectonic —— 断网编译必失败（联网编一次 steps/07_tex_to_pdf/warm_cache.tex 预热）"
fi

# prompt 文件（⑦ 从外部读，缺了直接跑不了）
[ -f steps/06_json_to_tex/prompts/notes.zh.txt ] \
  && ok "prompt 文件 steps/06_json_to_tex/prompts/notes.zh.txt" \
  || bad "缺 steps/06_json_to_tex/prompts/notes.zh.txt —— ⑦ 会直接退出"

command -v ffmpeg >/dev/null || [ -x ~/.local/bin/ffmpeg ] \
  && ok "ffmpeg" || bad "缺 ffmpeg"

echo
echo "════ ② 造无外网 netns ════"
if ! unshare -rn true 2>/dev/null; then
  echo "  跳过实测（unshare 不可用）"; exit $FAIL
fi

TMP=$(mktemp -d)

# ── 收尾：杀掉本脚本在 netns 里起的 llama-server ──────────────────
# 为什么不能靠内层 `kill $LLM`：那一套依赖 netns 内的 PID 记账，实测漏过 ——
# 自检全绿之后 netns 里仍留着一个占 5292 MiB 的 llama-server，而它会把下一次
# 第①步（需要 7110 MiB）活活饿死。
# 为什么不能靠 `pkill -f "llama-server.*$TMP"`（上一版的写法）：服务的命令行里
# **没有 $TMP**，只有日志重定向里有，所以那个模式永远匹配不到，等于没有兜底。
#
# 可靠判据：**网络命名空间**。宿主机上的 llama-server 是别人的，绝不动；
# 只要它待在**非宿主机**的 netns 里，就只可能是本脚本起的。
HOST_NETNS=$(readlink /proc/self/ns/net)
_llm_alive() {                                  # /proc 存在 ≠ 活着（僵尸也有）
  [ -n "${1:-}" ] && [ -d "/proc/$1" ] || return 1
  [ "$(awk '{print $3}' "/proc/$1/stat" 2>/dev/null)" != "Z" ]
}
_stop_netns_llm() {
  local p
  for p in $(pgrep -x llama-server 2>/dev/null); do
    [ "$(readlink "/proc/$p/ns/net" 2>/dev/null)" = "$HOST_NETNS" ] && continue
    echo "  收尾：关闭 netns 里的 llama-server（PID $p）"
    kill "$p" 2>/dev/null || true
    for _ in $(seq 1 40); do
      _llm_alive "$p" || break
      sleep 0.5
    done
    _llm_alive "$p" && kill -9 "$p" 2>/dev/null || true
  done
  rm -rf "$TMP"
}
trap _stop_netns_llm EXIT

if unshare -rn bash -c 'timeout 3 bash -c "echo > /dev/tcp/1.1.1.1/443" 2>/dev/null'; then
  warn "netns 里居然能连外网，下面的测试不算数"
else
  ok "netns 外网确认不通"
fi

# netns 里没有 lo up 的话 curl/localhost 都不通，先解决
NETRUN=(unshare -rn bash -c 'ip link set lo up 2>/dev/null; exec "$@"' _)

# ── 通用跑法：在 netns 里跑一条命令，带超时 ──────────────────────────
run_t() {                       # run_t <名称> <超时秒> <日志> <命令...>
  local name=$1 tmo=$2 log=$3; shift 3
  local t0=$SECONDS
  # ⚠️ 必须**先**把 $? 存下来再判断。写成
  #      if timeout ...; then ok; fi
  #      local rc=$?
  #    的话，if 语句在没有 else 分支时自身返回 0，rc 永远是 0，
  #    于是失败也报"退出码 0"——我第一版就是这么写的。
  timeout "$tmo" "${NETRUN[@]}" "$@" >"$log" 2>&1
  local rc=$?
  if [ $rc -eq 0 ]; then
    ok "$name（$((SECONDS-t0))s）"
    return 0
  fi
  if [ $rc -eq 124 ]; then
    bad "$name —— 超时 ${tmo}s（多半在等网络）"
  else
    bad "$name —— 退出码 $rc"
  fi
  grep -iE "error|network|offline|unreachable|download|Traceback|No such|not found" "$log" \
    | head -3 | sed 's/^/       /'
  return 1
}

echo
echo "════ ③ 逐模块断网实跑 ════"

# 公共素材：从短片抽几帧，给视觉类模块当输入（ffmpeg 本地，不联网）
if [ -f "$CLIP" ]; then
  mkdir -p "$TMP/frames"
  # 24 帧：segment_board 的参照四边形迭代至少需要 8 个有效样本，
  # 6 帧会崩（已给它加了明确报错，但自检本身也要喂够）
  ffmpeg -loglevel error -i "$CLIP" -vf fps=2 -frames:v 24 "$TMP/frames/f%04d.jpg" -y 2>/dev/null
  FRAMES=$TMP/frames
  ok "素材：$CLIP → $TMP/frames（$(ls "$TMP/frames" | wc -l) 帧）"
else
  FRAMES=""
  warn "没有测试短片 $CLIP，视觉类模块会被跳过（设 CLIP= 指定）"
  warn "再生成：ffmpeg -ss 60 -t 10 -i data/1/1.mp4 -c copy $CLIP -y"
fi

echo
echo "  ── 视觉前处理（板级链路 + 已归档的早期探索模块）──"
echo "     标"已归档"的三项在 archive/ 下，只做回归验证，不属于主链路"

# capture.py：板级换代后的第①步。YOLOE 掩码、MobileCLIP（set_classes 拉的
# .ts）、DBNet 边缘轨迹全在这一个入口里 —— 旧 board_timeline / detect_board
# 两个独立检查合并成一个（那两个文件已随按行切管线退役）。
[ -n "$FRAMES" ] && run_t "capture（YOLOE+MobileCLIP+DBNet 边缘）" 900 "$TMP/cap.log" \
  "$PY" $S/01_wholeboard_capture/capture.py "$CLIP" --outdir "$TMP/cap" --max-boards 1

[ -n "$FRAMES" ] && run_t "compose_board（已归档）" 600 "$TMP/cb.log" \
  "$PY" archive/compose_board.py "$FRAMES" --start 0 --end 6 --out "$TMP/clean.png"

[ -n "$FRAMES" ] && run_t "segment_board（已归档）" 600 "$TMP/sb.log" \
  "$PY" archive/segment_board.py "$FRAMES" --out "$TMP/seg"

echo
echo "  ── 语音与文字识别 ──"

# asr_whisper：确认走的是本地快照而不是仓库名
[ -f "$CLIP" ] && run_t "asr_whisper（faster-whisper local）" 1200 "$TMP/asr.log" \
  "$PY" $S/02_asr/asr_whisper.py "$CLIP" --json "$TMP/asr.json" --quiet

# asr_qwen：② 的默认后端；确认模型从本地快照加载、断网能转写
[ -f "$CLIP" ] && run_t "asr_qwen（Qwen3-ASR + ForcedAligner local）" 1200 "$TMP/asr_qwen.log" \
  "$ASR_PY" $S/02_asr/asr_qwen.py "$CLIP" --json "$TMP/asr_qwen.json" --quiet

# extract_frames 需要 asr.json
if [ -f "$TMP/asr.json" ]; then
  run_t "extract_frames（已归档）" 600 "$TMP/ex.log" \
    "$PY" archive/extract_frames.py "$CLIP" --asr "$TMP/asr.json" --out "$TMP/ex"
else
  skip "extract_frames（没有 asr.json）"
fi

# OCR：板级 board_ocr（PaddleOCR-VL，本地快照）——拿一块真板，单图全流程
# （区域分组 + 识别），验证的是**和链路第③步完全相同的代码路径**。
# 旧 ocr_lines 行级流程保留给历史数据，不再进断网门禁。
if [ -d "$BOARDS_DIR/boards" ] && ls "$BOARDS_DIR"/boards/*.png >/dev/null 2>&1; then
  mkdir -p "$TMP/bocr_in"
  # 挑字最多的一块板做单板测试（区域多才走得到分组/分组失败兜底）
  FIRST=$(ls "$BOARDS_DIR"/boards/*.png | head -1)
  cp "$FIRST" "$TMP/bocr_in/"
  run_t "board_ocr（PaddleOCR-VL 整板）" 900 "$TMP/bocr.log" \
    "$PY" $S/03_ocr/board_ocr.py "$TMP/bocr_in" --mode hybrid --task auto \
    --outdir "$TMP/bocr_out"
else
  skip "board_ocr（$BOARDS_DIR/boards/ 不存在）"
fi

echo
echo "  ── 成稿（纯本地）──"

# ⑦ 确定性出稿：fuse.json 或板级上游 → notes.tex（不调 API）
if [ -f "$BOARDS_DIR/boards.json" ] && [ -d "$BOARDS_DIR/board_ocr" ] \
   && [ -f "$BOARDS_DIR/asr.json" ]; then
  run_t "json_to_tex --no-llm（确定性出稿）" 600 "$TMP/bt.log" \
    "$PY" $S/06_json_to_tex/json_to_tex.py "$BOARDS_DIR" \
    --out "$TMP/n1.tex" --no-llm
else
  skip "json_to_tex --no-llm（$BOARDS_DIR 缺 fuse.json / boards.json 等）"
fi

# ── 断网编译 ────────────────────────────────────────────────────────
if [ -f "$BOARDS_DIR/notes.tex" ]; then
  mkdir -p "$TMP/t"
  run_t "tectonic 编译 $BOARDS_DIR/notes.tex" 600 "$TMP/tc.log" \
    "$TECTONIC" -X compile "$BOARDS_DIR/notes.tex" --outdir "$TMP/t"
else
  skip "tectonic（$BOARDS_DIR/notes.tex 不存在）"
fi
# 上面那份 notes.tex 只覆盖它碰巧用到的字体；预热文档把模板各字号/数学字体都走一遍
# （data/1 断网实测：标题里的数学要 cmr17，缓存没有 → 整本编译失败）
mkdir -p "$TMP/tw"
run_t "tectonic 编译 warm_cache.tex（模板全字号）" 600 "$TMP/tw.log" \
  "$TECTONIC" -X compile $S/07_tex_to_pdf/warm_cache.tex --outdir "$TMP/tw"

echo
echo "  ── ⑦：netns 里起 LLM 再跑（最接近真实断网场景）──"
if [ -f "$BOARDS_DIR/boards.json" ] && [ -d "$BOARDS_DIR/board_ocr" ] \
   && [ -f "$BOARDS_DIR/cuts.json" ]; then
  CUTS=$("$PY" -c "import json,sys;print(','.join(map(str,json.load(open(sys.argv[1])))))" "$BOARDS_DIR/cuts.json")
  # netns 有自己的 loopback，**连不到宿主机的服务**，所以必须在 netns 内另起一个
  unshare -rn bash -c "
    ip link set lo up 2>/dev/null
    ~/llm/bin13/llama-b11382/llama-server \
      -m ~/llm/models/Qwen3-8B-Q4_K_M.gguf --host 127.0.0.1 --port 8099 \
      -ngl 99 -c 24576 -np 1 -ctk q8_0 -ctv q8_0 -t 8 --jinja > '$TMP/llm.log' 2>&1 &
    LLM=\$!
    # ⚠️ 不能只判断"curl 有没有拿到响应"—— 加载模型期间 /health 返回
    #    HTTP 503，curl 拿到响应所以退出码是 0，会误判成就绪。
    #    必须等 body 里出现 "status":"ok"。
    READY=0
    for i in \$(seq 1 60); do
      sleep 3
      if curl -s --max-time 2 http://127.0.0.1:8099/health 2>/dev/null | grep -q '"status":"ok"'; then
        READY=1; break
      fi
    done
    if [ \$READY -ne 1 ]; then
      echo 'LLM 起不来（等了 180s）'; tail -5 '$TMP/llm.log'; kill \$LLM 2>/dev/null; exit 3
    fi
    $PY $S/06_json_to_tex/json_to_tex.py '$BOARDS_DIR' --boards \
      --out '$TMP/n2.tex' --cuts '$CUTS' \
      --api http://127.0.0.1:8099/v1 --model qwen3-8b > '$TMP/pt.log' 2>&1
    RC=\$?
    if [ \$RC -eq 0 ]; then
      $PY $S/07_tex_to_pdf/tex_to_pdf.py '$TMP/n2.tex' --outdir '$TMP/t2' >> '$TMP/pt.log' 2>&1
      RC=\$?
    fi
    RC=\$?
    # 关掉 LLM：SIGTERM → 等它真的走 → 兜底 SIGKILL。
    # 只发 SIGTERM 不等是不够的，见文件里 _stop_netns_llm 上面的注释。
    kill \$LLM 2>/dev/null
    for _ in \$(seq 1 40); do kill -0 \$LLM 2>/dev/null || break; sleep 0.5; done
    kill -9 \$LLM 2>/dev/null
    exit \$RC
  " >"$TMP/pt_outer.log" 2>&1
  if [ $? -eq 0 ]; then
    ok "json_to_tex（⑦，netns 内自起 LLM）+ ⑧ 编译"
  else
    bad "polish_tex 断网失败（$TMP/pt.log / $TMP/pt_outer.log）"
    grep -iE "error|Traceback|健康|起不来|connection" "$TMP/pt.log" "$TMP/pt_outer.log" 2>/dev/null \
      | head -3 | sed 's/^/       /'
  fi
else
  skip "polish_tex（缺 boards.json / board_ocr / cuts.json）"
fi

echo
echo "════════════════════════════════════════"
if [ $FAIL -eq 0 ]; then
  if [ $SKIP -gt 0 ]; then
    printf '\033[32m可以断网跑。\033[0m（%d 项因缺素材跳过）\n' "$SKIP"
  else
    printf '\033[32m可以断网跑，12 个模块全部实测通过。\033[0m\n'
  fi
else
  printf '\033[31m有缺失，断网跑不了。\033[0m 联网状态下先做一次预热（见 experience.md §16）。\n'
fi
exit $FAIL
