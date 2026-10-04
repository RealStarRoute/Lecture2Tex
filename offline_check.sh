#!/usr/bin/env bash
# 断网自检：确认这台机器现在能不能不联网跑完整条链路。
#
#   ./offline_check.sh data/5
#
# 它做两件事：
#   ① 静态检查所有必需的模型/字体/二进制是不是都在本地
#   ② 用 unshare -rn 造一个真的无外网 netns，把各步骤实跑一遍
#
# 退出码 0 = 可以断网跑；非 0 = 有东西缺。
set -uo pipefail
cd "$(dirname "$0")"

V=${1:-data/5}
PY=${PY:-$HOME/venvs/scinote/bin/python}
TECTONIC=${TECTONIC:-/tmp/tectonic}
FAIL=0
ok()   { printf '  \033[32m✅\033[0m %s\n' "$*"; }
bad()  { printf '  \033[31m❌\033[0m %s\n' "$*"; FAIL=1; }
warn() { printf '  \033[33m⚠️\033[0m  %s\n' "$*"; }

echo "════ ① 静态检查：本地资源是否齐全 ════"

# unshare
unshare -rn true 2>/dev/null && ok "unshare -rn 可用（能做断网实测）" \
  || warn "unshare -rn 不可用，只能做静态检查"

# 模型缓存（三个都要）
check_hub() {
  local repo=$1 req=$2
  local d=~/.cache/huggingface/hub/models--${repo//\//--}
  if [ -f "$d/snapshots" ] || ls "$d"/snapshots/*/"$req" >/dev/null 2>&1; then
    ok "HF 缓存 $repo（$(du -sm "$d" 2>/dev/null | cut -f1) MB）"
  else
    bad "HF 缓存缺 $repo —— 断网会失败"
  fi
}
check_hub "Systran/faster-whisper-large-v3" "model.bin"
check_hub "PaddlePaddle/PaddleOCR-VL-1.6"   "config.json"

# yolo 权重
ls ./*.pt >/dev/null 2>&1 && ok "YOLOE 权重 $(ls ./*.pt | tr '\n' ' ')" \
  || bad "缺 ./*.pt（YOLOE 分割权重）"

# DBNet 环境
[ -x ~/venvs/paddle_det/bin/python ] && ok "DBNet 环境 ~/venvs/paddle_det" \
  || bad "缺 ~/venvs/paddle_det"

# LLM
[ -f ~/llm/models/Qwen3-8B-Q4_K_M.gguf ] && ok "LLM 模型 $(du -h ~/llm/models/Qwen3-8B-Q4_K_M.gguf | cut -f1)" \
  || bad "缺 ~/llm/models/Qwen3-8B-Q4_K_M.gguf"
[ -x ~/llm/bin13/llama-b11382/llama-server ] && ok "llama-server" \
  || bad "缺 llama-server"

# tectonic 缓存 —— 这是最容易漏的一项
if [ -d ~/.cache/Tectonic ]; then
  ok "tectonic 缓存 $(du -sh ~/.cache/Tectonic | cut -f1)"
else
  bad "没有 ~/.cache/Tectonic —— 断网编译必失败"
fi

# ffmpeg
command -v ffmpeg >/dev/null || [ -x ~/.local/bin/ffmpeg ] \
  && ok "ffmpeg" || bad "缺 ffmpeg"

echo
echo "════ ② 实测：造无外网 netns 跑一遍 ════"
if ! unshare -rn true 2>/dev/null; then
  echo "  跳过（unshare 不可用）"; exit $FAIL
fi

TMP=$(mktemp -d)
trap 'rm -rf "$TMP"' EXIT

# 确认 netns 真的没外网
if unshare -rn bash -c 'timeout 3 bash -c "echo > /dev/tcp/1.1.1.1/443" 2>/dev/null'; then
  warn "netns 里居然能连外网，下面的测试不算数"
else
  ok "netns 外网确认不通"
fi

# ── 编译：最容易失败的一步
mkdir -p "$TMP/t"
if [ -f "$V/notes.tex" ]; then
  if unshare -rn "$TECTONIC" -X compile "$V/notes.tex" --outdir "$TMP/t" >"$TMP/t.log" 2>&1; then
    ok "断网编译 $V/notes.tex"
  else
    bad "断网编译 $V/notes.tex 失败 —— 看 $TMP/t.log，多半要联网预热字体"
    grep -iE "network|font|error" "$TMP/t.log" | head -3 | sed 's/^/       /'
  fi
else
  warn "$V/notes.tex 不存在，跳过编译测试"
fi

# ── refine（纯 cv2，应该永远能过）
if [ -f "$V/lines.json" ]; then
  unshare -rn "$PY" src/refine_lines.py "$V" --video "$V"/*.mp4 --dry-run \
      >"$TMP/r.log" 2>&1 && ok "断网跑 refine_lines" \
      || bad "断网跑 refine_lines 失败（看 $TMP/r.log）"
fi

# ── OCR（取 2 张，只验能不能加载模型）
if ls "$V"/line_*.png >/dev/null 2>&1; then
  if timeout 600 unshare -rn "$PY" src/ocr_lines.py "$V" --limit 2 \
       --out "$TMP/o.json" >"$TMP/o.log" 2>&1; then
    ok "断网跑 OCR（模型从本地缓存加载）"
  else
    bad "断网跑 OCR 失败（看 $TMP/o.log）"
    grep -iE "error|network|offline" "$TMP/o.log" | head -3 | sed 's/^/       /'
  fi
fi

echo
if [ $FAIL -eq 0 ]; then
  printf '\033[32m可以断网跑。\033[0m\n'
else
  printf '\033[31m有缺失，断网跑不了。\033[0m 联网状态下先做一次预热（见 运行流程.md §5）。\n'
fi
exit $FAIL
