#!/usr/bin/env bash
# 一键下载 / 检查 steps/ 需要的全部外部资源。清单与说明见同目录 MODELS.md。
#
#   ./download_models.sh --check        # 只看缺什么（不下载，随时可跑）
#   ./download_models.sh                # 补齐缺的
#   ./download_models.sh --only llm     # 只处理某一项
#   ./download_models.sh --dry-run      # 只打印将要执行的命令
#
# 资源代号：asr ②  ocr ③  yoloe ①  mobileclip ①  dbnet ①  llm ⑥  llama ⑥  tectonic ⑧
set -uo pipefail

ROOT="$(cd "$(dirname "$0")/../.." && pwd)"
cd "$ROOT"

# ── 解释器：与 run.sh 同一套解析顺序（本机默认 conda 20260930）──────────
CONDA_ENV=${CONDA_ENV:-20260930}
pick_py() {
  local c
  for c in "${PY:-}" "$HOME/miniconda3/envs/$CONDA_ENV/bin/python" \
           "$HOME/venvs/scinote/bin/python"; do
    [ -n "$c" ] && [ -x "$c" ] && { printf '%s' "$c"; return; }
  done
  command -v python3
}
PY=$(pick_py)
# ⚠️ 2026-11 实测 hf-mirror 对 Qwen/* 一律 308 跳回 huggingface.co，huggingface_hub 认为
#    「不是 Hub」直接报 LocalEntryNotFoundError。有代理时用 HF_ENDPOINT=https://huggingface.co 。
export HF_ENDPOINT=${HF_ENDPOINT:-https://hf-mirror.com}

# ⚠️ no_proxy 里的 `[::1]` 会让 httpx 崩（InvalidURL: Invalid port: ':1]'），
#    而 snapshot_download 正是走 httpx。这里先把它拆成裸 `::1` 再去重。
#    同一个坑的说明见 experience.md §6.3。
_fix_no_proxy() {
  local v
  v=$(printf '%s' "${no_proxy:-${NO_PROXY:-}}" | tr ',' '\n' \
      | sed 's/^\[\(.*\)\]$/\1/' | awk 'NF && !seen[$0]++' | paste -sd,)
  [ -n "$v" ] && export no_proxy="$v" NO_PROXY="$v"
}
_fix_no_proxy

HF_HUB=${HF_HUB:-${HF_HUB_CACHE:-${HF_HOME:-$HOME/.cache/huggingface}/hub}}
LLM_DIR=${LLM_DIR:-$HOME/llm}
# ⚠️ 装到 ~/bin 而不是 /tmp：本机 /tmp 是每次调用都重建的 tmpfs，
#    装 /tmp 里下一分钟就没了（普通机器上 /tmp 重启才清）。
TECTONIC=${TECTONIC:-$HOME/bin/tectonic}
ONLY=""
CHECK=0
DRY=0
while [ $# -gt 0 ]; do
  case "$1" in
    --check)   CHECK=1; shift ;;
    --dry-run) DRY=1; shift ;;
    --only)    ONLY=${2:-}; shift 2 ;;
    --only=*)  ONLY=${1#--only=}; shift ;;
    -h|--help) sed -n '2,12p' "$0"; exit 0 ;;
    *)         shift ;;
  esac
done

ok()   { printf '  \033[32m✅\033[0m %s\n' "$*"; }
bad()  { printf '  \033[31m❌\033[0m %s\n' "$*"; }
info() { printf '  \033[36m·\033[0m %s\n' "$*"; }
miss=0
MISSING=()

want() { [ -z "$ONLY" ] || [ "$ONLY" = "$1" ]; }
run()  { if [ "$DRY" = 1 ]; then info "将执行: $*"; else eval "$@"; fi; }

# ① 各资源的「在不在」判据 —— run.sh 的预检也复用这里的判断
have_asr()       {
  ls "$HF_HUB"/models--deepdml--faster-whisper-large-v3-turbo-ct2/snapshots/*/model.bin >/dev/null 2>&1 \
    || ls "$HF_HUB"/models--Systran--faster-whisper-large-v3/snapshots/*/model.bin >/dev/null 2>&1
}
# ② 默认后端 Qwen3-ASR（run.sh ASR_BACKEND=qwen）：识别模型 + 逐字对齐模型都要在
have_qwen_asr()  {
  ls "$HF_HUB"/models--Qwen--Qwen3-ASR-1.7B/snapshots/*/config.json >/dev/null 2>&1 \
    && ls "$HF_HUB"/models--Qwen--Qwen3-ForcedAligner-0.6B/snapshots/*/config.json >/dev/null 2>&1
}
have_ocr()       { ls "$HF_HUB"/models--PaddlePaddle--PaddleOCR-VL-1.6/snapshots/*/config.json >/dev/null 2>&1; }
have_yoloe()     { [ -f "$ROOT/yoloe-26s-seg.pt" ] || [ -f "$ROOT/yolo26/yoloe-26s-seg.pt" ]; }
have_mobileclip(){ [ -f "$ROOT/mobileclip2_b.ts" ]; }
have_llm()       { [ -f "$LLM_DIR/models/Qwen3-8B-Q4_K_M.gguf" ]; }
have_llama()     { find -L "$LLM_DIR" -name llama-server -type f 2>/dev/null | head -1 | grep -q .; }
have_tectonic()  { [ -x "$TECTONIC" ] || [ -x /tmp/tectonic ]; }
have_dbnet()     {   # 只看包在不在（find_spec 不真 import，省几秒启动时间）
  local p
  for p in "$HOME/venvs/paddle_det/bin/python" "$PY"; do
    [ -x "$p" ] || continue
    "$p" -c 'import importlib.util as u,sys; sys.exit(0 if u.find_spec("paddleocr") and u.find_spec("paddle") else 1)' >/dev/null 2>&1 && return 0
  done
  return 1
}

# ② 下载动作
dl_asr() {
  "$PY" - <<'PY'
from huggingface_hub import snapshot_download
# run.sh 默认 large-v3（本机缓存也是它）；要 turbo 可把 ASR_REPO 设为
# deepdml/faster-whisper-large-v3-turbo-ct2（turbo 没有 Systran 官方 CT2 版）。
import os
repo = os.environ.get("ASR_REPO", "Systran/faster-whisper-large-v3")
print("→", snapshot_download(repo))
PY
}
dl_qwen_asr() {
  # 用 ASR 独立 venv 的 huggingface_hub（run.sh 的 ASR_PY 也是它）
  "${ASR_PY:-$HOME/venvs/asr/bin/python}" - <<'PY'
from huggingface_hub import snapshot_download
for repo in ("Qwen/Qwen3-ASR-1.7B", "Qwen/Qwen3-ForcedAligner-0.6B"):
    print("→", snapshot_download(repo))
PY
}
dl_ocr() {
  "$PY" - <<'PY'
from huggingface_hub import snapshot_download
print("→", snapshot_download("PaddlePaddle/PaddleOCR-VL-1.6"))
PY
}
dl_llama() {
  mkdir -p "$LLM_DIR" && cd "$LLM_DIR"
  # 本机驱动只到 CUDA 12.8；13.4 构建会直接起不来。
  run "curl -L -o llama128.tar.gz https://github.com/ggml-org/llama.cpp/releases/download/b11382/llama-b11382-bin-ubuntu-cuda-12.8-x64.tar.gz"
  run "mkdir -p bin13 && tar -xzf llama128.tar.gz -C bin13"
}
dl_llm() {
  mkdir -p "$LLM_DIR/models" && cd "$LLM_DIR"
  # 走 ModelScope：hf-mirror 实测 308 跳回 hf.co 且断流，ModelScope 6.15 MB/s
  run "curl -L -C - -o models/Qwen3-8B-Q4_K_M.gguf https://modelscope.cn/models/Qwen/Qwen3-8B-GGUF/resolve/master/Qwen3-8B-Q4_K_M.gguf"
}
dl_dbnet() {
  # ⚠️ 关键：`--proxy ""` 绕过代理。
  #    paddlepaddle.org.cn 是国内 CDN，走 Clash 代理只有 ~10 kB/s 且反复 SSL 断流
  #    （curl 直接拿还会被 BAIDU_WAF 挡成 200 + 0 字节）；直连实测 23.5 MB/s，
  #    1364 MB 的 wheel 58 秒下完。同一课见 experience.md §6.4。
  # 为什么单独一个 venv：paddleocr 与主环境的 torch 版本打架（experience.md §3.7）。
  local VENV=${PADDLE_VENV:-$HOME/venvs/paddle_det}
  run "mkdir -p \"$HOME/venvs\""
  [ -x "$VENV/bin/python" ] || run "\"$PY\" -m venv \"$VENV\""
  run "\"$VENV/bin/python\" -m pip install -q -U pip"
  # 本机 CUDA 12.8；用 cu126 索引里的 3.3.1（cu128 的 3.2.0 链接是相对路径，pip 会 404）。
  run "\"$VENV/bin/python\" -m pip install --proxy \"\" --index-url https://www.paddlepaddle.org.cn/packages/stable/cu126/ 'paddlepaddle-gpu==3.3.1'"
  run "\"$VENV/bin/python\" -m pip install paddleocr"
  info "装完验证：\"$VENV/bin/python\" -c 'from paddleocr import TextDetection'"
}

dl_tectonic() {
  run "mkdir -p \"$HOME/bin\""
  run "curl -L -o /tmp/tectonic.tar.gz https://github.com/tectonic-typesetting/tectonic/releases/download/tectonic%400.15.0/tectonic-0.15.0-x86_64-unknown-linux-musl.tar.gz"
  run "tar -xzf /tmp/tectonic.tar.gz -C \"$HOME/bin\" tectonic"
  # tectonic 按需下载宏包/字体：联网把讲义模板全字号编一遍，之后断网才编得动
  run "mkdir -p /tmp/tectonic_warm && \"$HOME/bin/tectonic\" -X compile \"$ROOT/steps/07_tex_to_pdf/warm_cache.tex\" --outdir /tmp/tectonic_warm"
}

check_one() {  # $1 代号  $2 判据函数  $3 说明  $4 下载函数
  want "$1" || return 0
  if "$2"; then
    ok "$3"
  else
    bad "$3 —— 缺"
    MISSING+=("$1")
    miss=$((miss+1))
    [ "$CHECK" = 1 ] || "$4"
  fi
}

echo "════ 外部资源检查（解释器: $PY）════"
echo "  HF 镜像: $HF_ENDPOINT   HF 缓存: $HF_HUB"
echo
check_one asr        have_asr        "① ② faster-whisper large-v3 / turbo（1.6G）"  dl_asr
check_one qwen_asr   have_qwen_asr   "② Qwen3-ASR-1.7B + ForcedAligner-0.6B（~6G，默认 ASR）"  dl_qwen_asr
check_one ocr        have_ocr        "③ PaddleOCR-VL-1.6（1.8G）"                  dl_ocr
check_one yoloe      have_yoloe      "① yoloe-26s-seg.pt（30M）"                   true
check_one mobileclip have_mobileclip "① mobileclip2_b.ts（253M）"                 true
check_one dbnet      have_dbnet      "① PP-OCRv5 DBNet（paddle 环境 ~/venvs/paddle_det）"  dl_dbnet
check_one llama      have_llama      "⑥ llama-server（152M）"                     dl_llama
check_one llm        have_llm        "⑥ Qwen3-8B-Q4_K_M.gguf（4.7G）"            dl_llm
check_one tectonic   have_tectonic   "⑤⑥ tectonic（TeX 引擎）"                    dl_tectonic

echo
if [ "$miss" = 0 ]; then
  echo "✅ 全部就位，可以断网跑。"
  exit 0
fi
if [ "$CHECK" = 1 ]; then
  echo "缺 $miss 项：${MISSING[*]}"
  echo "补齐全部缺项：$0        （或用 --only <代号> 只下一项）"
  echo "清单与说明见 steps/00_env/MODELS.md"
  exit 1
fi
echo "处理完毕；建议再跑一次 $0 --check 确认。"
