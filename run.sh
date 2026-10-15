#!/usr/bin/env bash
# 一个视频 -> 一份 TeX 笔记。怎么跑见 运行手册.md；环境/坑/评测见 experience.md
#
#   ./run.sh data/5 5.mp4
#   HOTWORDS='极限,极限,极限,导数' ./run.sh data/6 6.mp4
#
# 项目结构（每个流程一个文件夹，程序都在里面）：
#   steps/00_env                环境自检        test_env.py
#   steps/01_wholeboard_capture ① 抽板书行      board_lines_batch.py -> board_timeline.py / detect_board.py
#   steps/02_asr                ② 语音转写      asr_whisper.py
#   steps/03_ocr                ③ 板书行 OCR    ocr_lines.py -> ocr_paddle.py
#   steps/04_pictures           ④ 板书手绘图    extract_pictures.py（程序未就位时本步自动跳过）
#   steps/05_refine             ⑤ 精筛          refine_lines.py
#   steps/06_tuneOcrAsr         ⑥ OCR/ASR 调优  tune_ocr_asr.py（程序未就位时本步自动跳过）
#   steps/07_tier1_tex          ⑦ 档1 素材稿    build_tex.py
#   steps/08_tier2_llm          ⑧ 档2 LLM 笔记  polish_tex.py + prompts/
#
#   steps/09_test               —— 逐步骤评测算法。**不在本脚本里** ——
#                            评测只测性能，绝不能影响算法正常的运行流程，单独跑。
#
# 环境变量：
#   PY        主 Python 解释器（覆盖自动解析，默认见下）
#   CONDA_ENV 本机默认 conda 环境名（默认 20260930）
#   HOTWORDS  ASR 热词；默认读 steps/02_asr/hotwords-default.txt（每行一个词，
#             最要紧的词重复三遍）。给了就覆盖默认值。
#   TECTONIC  tectonic 路径（默认解析 ~/bin/tectonic → /tmp/tectonic）
#   SKIP      逗号分隔要跳过的步骤，例如 SKIP=2,4
#   START_LLM =1 时自动拉起 llama-server（跑档2 前）
#   KEEP_LLM  =1 时跑完**不关** llama-server（连续做实验时留着，省十几秒加载）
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
    if _llm_alive "$LLM_PID"; then         # SIGTERM 不理会时兜底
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
VID="$V/$NAME"
TECTONIC=${TECTONIC:-}
if [ -z "$TECTONIC" ]; then            # 本机 /tmp 每次调用都重建，优先 ~/bin
  for c in "$HOME/bin/tectonic" /tmp/tectonic; do
    [ -x "$c" ] && { TECTONIC="$c"; break; }
  done
  TECTONIC=${TECTONIC:-/tmp/tectonic}
fi

ROOT="$(cd "$(dirname "$0")" && pwd)"      # 仓库根目录，从这里解析所有路径
S="$ROOT/steps"                            # 各流程文件夹
cd "$ROOT"

# ── 解释器：本机默认用 conda 环境 20260930 ───────────────────────────────
# 解析顺序：显式 PY → conda $CONDA_ENV → ~/venvs/scinote → python3
CONDA_ENV=${CONDA_ENV:-20260930}
CONDA_ROOT=${CONDA_ROOT:-$HOME/miniconda3}
_pick_py() {
  local c
  for c in "${PY:-}" "$CONDA_ROOT/envs/$CONDA_ENV/bin/python" \
           "$HOME/venvs/scinote/bin/python"; do
    [ -n "$c" ] && [ -x "$c" ] && { printf '%s' "$c"; return; }
  done
  command -v python3
}
PY=$(_pick_py)

# 默认热词放在 02_asr/ 里（和用它的程序同目录），改热词只改那个文件。
HOTWORDS=${HOTWORDS:-$(paste -sd, "$S/02_asr/hotwords-default.txt")}
SKIP=",${SKIP:-},"

mkdir -p "$V/logs"

skip() { [[ "$SKIP" == *",$1,"* ]]; }
say()  { printf '\n\033[1m═══ %s ═══\033[0m\n' "$*"; }

[[ -f "$VID" ]] || { echo "找不到视频: $VID" >&2; exit 1; }

# ── 预检：解释器 + 外部资源。只警告不中断（缺的项联网时会自己下）──────
echo "环境: PY=$PY"
ASSETS=$("$S/00_env/download_models.sh" --check 2>&1) || true
if ! grep -q '全部就位' <<<"$ASSETS"; then
  echo "      ⚠️ 外部资源不全："
  grep '❌' <<<"$ASSETS" | sed 's/^/      /'
  echo "      补齐：$S/00_env/download_models.sh   （清单见 steps/00_env/MODELS.md）"
fi
unset ASSETS

# ─────────────────────────────────────────────────────────── 1 抽板书行
if ! skip 1; then
  say "1/8 抽板书行（最慢，34.6min 视频约 31 分钟）"
  "$PY" -u "$S/01_wholeboard_capture/board_lines_batch.py" "$VID" \
      --outdir "$V" --chunk 50 --frames 30 > "$V/logs/batch.log" 2>&1
  tail -3 "$V/logs/batch.log"
fi

# ─────────────────────────────────────────────────────────── 2 ASR
if ! skip 2; then
  say "2/8 ASR 转写"
  "$PY" -u "$S/02_asr/asr_whisper.py" "$VID" \
      --language zh --model large-v3-turbo --beam-size 5 \
      --hotwords "$HOTWORDS" \
      --json "$V/asr.json" --srt "$V/${NAME%.*}.srt" > "$V/logs/asr.log" 2>&1
  tail -3 "$V/logs/asr.log"
fi

# ─────────────────────────────────────────────────────────── 3 OCR
# 必须在精筛之前：refine_lines 的包含关系去重要用 OCR 文本算相似度
if ! skip 3; then
  say "3/8 OCR 板书行"
  "$PY" -u "$S/03_ocr/ocr_lines.py" "$V" > "$V/logs/ocr.log" 2>&1
  tail -3 "$V/logs/ocr.log"
fi

# ─────────────────────────────────────────────────────────── 4 板书手绘图
# 第 1 步用 DBNet 做**文字行**检测，切的是「一行字」；手绘图不是一行字 ——
# DBNet 在图上要么漏检，要么把一条曲线切成十几个碎片（实测 data/test2 的 68 个
# "行"里有 43 个是 bbox 高 <40px 的矮碎片，宽高比最小到 2.4）。所以图单独走一路。
# 它拿第 1 步融合板面的笔画掩码减去 lines.json 的文字框，剩下的笔画就是图的候选，
# 不再重新抽帧、不重跑模型。
# 排在精筛之前：精筛那套「水印 / 播放器 UI / 重复」判据要连图一起过。
# 和调优那步一样，它**不产出下游必需的文件**，程序没就位时跳过而不是报错。
# ⚠️ 接线前先看 steps/04_pictures/README.md：第 1 步成功结束时会把 _chunks/ 删掉，
#    board_state_XX.png 不在工作目录里 —— 入口程序需要先拿到板面图。
PICS="$S/04_pictures/extract_pictures.py"
FILT="$S/04_pictures/filter_pictures.py"
if ! skip 4; then
  if [[ -f "$PICS" ]]; then
    say "4/8 板书手绘图"
    "$PY" -u "$PICS" "$V" --video "$VID" > "$V/logs/pictures.log" 2>&1
    tail -3 "$V/logs/pictures.log"
    # 筛选手绘图（去纯文字）。实测 22 张里 18 张是文字——不筛会插进
    # 一堆认不出的文字行。注意 codex 把 pictures.json 写在 **$V 根**，
    # 不在 $V/pictures/ 里 —— 传 "$V" 不是 "$V/pictures"（传错过一次，
    # 筛选静默没跑、只打了个警告）。没跑出 pictures.json 就跳过。
    if [[ -f "$FILT" && -f "$V/pictures.json" ]]; then
      # --prune：工作目录只留最终真图（被拒裁片/孤儿文件/中间 manifest 全删）。
      # 候选是确定性输出，以后要重新调阈值重跑 extract 即可回来。
      "$PY" -u "$FILT" "$V" --prune >> "$V/logs/pictures.log" 2>&1 \
        && echo "  ✅ 筛选手绘图完成（最终图集见 $V/pictures/，manifest=$V/pictures.json）" \
        || echo "  ⚠️ 筛选失败，看 $V/logs/pictures.log"
    fi
  else
    say "4/8 板书手绘图（程序未就位，跳过）"
    echo "  入口约定：$PICS —— 见 steps/04_pictures/README.md"
  fi
fi

# ─────────────────────────────────────────────────────────── 5 精筛
if ! skip 5; then
  say "5/8 精筛（水印 / 播放器 UI / 重复）"
  "$PY" -u "$S/05_refine/refine_lines.py" "$V" --video "$VID" --dry-run \
      > "$V/logs/refine_dry.log" 2>&1
  grep -E "判据|合计剔除|丢掉|最终保留" "$V/logs/refine_dry.log" || true
  echo "── 上面是要删的，确认后再删 ──"
  "$PY" -u "$S/05_refine/refine_lines.py" "$V" --video "$VID" --prune \
      > "$V/logs/refine.log" 2>&1
  tail -2 "$V/logs/refine.log"
fi

# ─────────────────────────────────────────────────────────── 6 OCR/ASR 调优
# 位置是卡死的，两侧都有硬依赖：
#   必须在第 5 步**之后** —— 精筛的包含式去重要拿 OCR 文本算相似度，
#     文本得先校正；在第 5 步前改文本，判据就作用在未校正的数据上。
#   必须在第 7 步**之前** —— 档1 把 OCR 文本和 ASR 讲解拼进素材稿，
#     拼进去之后再改就得连第 7、8 步一起重跑。
# 这一步只校正/标注 ocr.json / asr.json，**不产出下游必需的文件**，
# 所以程序没就位时跳过而不是报错 —— 整条流水线仍然能跑完。
TUNE="$S/06_tuneOcrAsr/tune_ocr_asr.py"
if ! skip 6; then
  if [[ -f "$TUNE" ]]; then
    say "6/8 OCR/ASR 调优"
    "$PY" -u "$TUNE" "$V" --video "$VID" > "$V/logs/tune.log" 2>&1
    tail -3 "$V/logs/tune.log"
  else
    say "6/8 OCR/ASR 调优（程序未就位，跳过）"
    echo "  入口约定：$TUNE —— 见 steps/06_tuneOcrAsr/README.md"
  fi
fi

# ─────────────────────────────────────────────────────────── 7 档1
if ! skip 7; then
  say "7/8 档1：素材稿（确定性，不用 LLM）"
  # 第 7 步为什么要跑两遍 build_tex：第一遍不带 --cuts，它会重扫全片帧做硬切检测
  # 并把结果落盘成 cuts.json —— 这是整步唯一的慢环节（5.mp4 是 62195 帧，**实测 1:41**）;
  # 第二遍带上切点，秒级出稿（实测出稿 0.7s + tectonic 编译 3.3s）。**已经有缓存就别再扫了。**
  if [[ -f "$V/cuts.json" ]]; then
    echo "  已有切点缓存，跳过重扫全片帧（下面复用切点那一遍生成 notes.tex）"
  else
    "$PY" -u "$S/07_tier1_tex/build_tex.py" "$V" --out "$V/notes.tex" \
        > "$V/logs/build1.log" 2>&1
    tail -4 "$V/logs/build1.log"
  fi
fi

# 硬切点缓存：不缓存的话每次都要重扫全部帧（5.mp4 是 62195 帧，实测 1:41）。
# 切点由第 7 步的 build_tex.py 自己落盘 —— 它是算出切点的地方，是唯一真源。
# 这里只读，不再从 build1.log 里正则抠：抠日志那段曾因为窗口只开 400 字符，
# 在 100 处切点的 6.mp4 上只解析出 55 个而 assert 崩溃。
if [[ ! -f "$V/cuts.json" ]]; then
  echo "❌ 没找到 $V/cuts.json —— 第 7 步会生成它，请先跑第 7 步。" >&2
  exit 1
fi
CUTS=$("$PY" -c "import json;print(','.join(map(str,json.load(open('$V/cuts.json')))))")
echo "复用切点：$(wc -c <<<"$CUTS") 字节"

if ! skip 7; then
  say "档1 重跑（复用切点，秒级）"
  "$PY" -u "$S/07_tier1_tex/build_tex.py" "$V" --out "$V/notes.tex" --cuts "$CUTS" \
      > "$V/logs/build1.log" 2>&1
  tail -3 "$V/logs/build1.log"
  # 把筛过的手绘图插进 notes.tex。必须在 build_tex **之后**（build 会重建
  # notes.tex，先插会被抹掉）、tectonic **之前**（图要进编译出的 PDF）。
  # emit 幂等，build_tex 重跑后重发一次即恢复。没筛过的图不插。
  if [[ -f "$V/pictures.json" ]]; then
    "$PY" -u "$S/04_pictures/emit_figures.py" "$V" >> "$V/logs/pictures.log" 2>&1 \
      && grep -E "定位|未定位" "$V/logs/pictures.log" | tail -2 \
      || echo "  ⚠️ 插图失败，看 $V/logs/pictures.log"
  fi
  # tectonic **不会自己建输出目录**（报 error: output directory ... does not exist），
  # 而这一步的报错原来被 >/dev/null 2>&1 吞掉，于是全新目录上编译静默失败、只有
  # data/4、data/5 因为目录是以前留下的才碰巧能出 PDF。
  mkdir -p "$V/build"
  "$TECTONIC" -X compile "$V/notes.tex" --outdir "$V/build" \
      > "$V/logs/tex1.log" 2>&1 \
      && echo "✅ $V/build/notes.pdf" \
      || { echo "❌ tectonic 编译失败，看 $V/logs/tex1.log"; tail -5 "$V/logs/tex1.log"; }
fi

# ─────────────────────────────────────────────────────────── 8 档2
if ! skip 8; then
  say "8/8 档2：本地 LLM 生成笔记"
  if [[ "${START_LLM:-0}" == "1" ]]; then
    curl -s --max-time 2 http://127.0.0.1:8080/health | grep -q ok || {
      echo "拉起 llama-server…"
      # `exec` 让子 shell **被 llama-server 取代**，这样 $! 就是服务自己的 PID。
      # 有了 PID 才能只关自己拉起的那个（用 pkill 会误杀别人的服务，见文件顶部）。
      ( cd "$HOME/llm" && exec nohup ./bin13/llama-b11382/llama-server \
          -m models/Qwen3-8B-Q4_K_M.gguf --host 127.0.0.1 --port 8080 \
          -ngl 99 -c 8192 -ctk q8_0 -ctv q8_0 -t 8 --jinja -a qwen3-8b \
          > logs/server.log 2>&1 ) &
      LLM_PID=$!
      # 记下「是我们拉起的」，退出时才好决定要不要关（见文件顶部的 trap）
      LLM_STARTED=1
      for _ in $(seq 1 60); do
        curl -s --max-time 2 http://127.0.0.1:8080/health | grep -q ok && break
        sleep 3
      done
    }
  fi
  curl -s --max-time 2 http://127.0.0.1:8080/health | grep -q ok \
    || { echo "❌ llama-server 没起，先跑 experience.md §8.2" >&2; exit 1; }

  "$PY" -u "$S/08_tier2_llm/polish_tex.py" "$V" --out "$V/notes2.tex" \
      --cuts "$CUTS" --compile \
      > "$V/logs/build2.log" 2>&1
  grep -E "公式 |结构校验|错误" "$V/logs/build2.log" || true
  echo "✅ 成品: $V/build2/notes2.pdf"
fi

say "全部完成"
ls -la "$V/notes.tex" "$V/notes2.tex" "$V/build2/notes2.pdf" 2>/dev/null || true
