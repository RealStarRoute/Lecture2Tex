#!/usr/bin/env bash
# 从 ModelScope 下模型，按 HF 缓存结构落到 ~/.cache/huggingface/hub（refs/main → snapshots/modelscope），
# 之后 snapshot_download(..., local_files_only=True) / HF_HUB_OFFLINE=1 都能直接找到。
#
# 为什么要它：2026-11 实测 hf-mirror 对 Qwen/* 308 跳回 huggingface.co，经代理下大文件
# 卡在 ~400MB 不动；ModelScope 国内直连（--noproxy）几分钟下完。
#   steps/00_env/ms_to_hf_cache.sh Qwen/Qwen3-ASR-1.7B Qwen/Qwen3-ForcedAligner-0.6B PaddlePaddle/PaddleOCR-VL-1.6
set -euo pipefail
HUB=${HF_HUB:-$HOME/.cache/huggingface/hub}
for repo in "$@"; do
  d="$HUB/models--${repo//\//--}"
  snap="$d/snapshots/modelscope"
  mkdir -p "$snap" "$d/refs"
  files=$(curl -s --noproxy '*' "https://modelscope.cn/api/v1/models/$repo/repo/files?Recursive=true" \
    | python3 -c "import json,sys;[print(f['Path']) for f in json.load(sys.stdin)['Data']['Files'] if f['Type']=='blob']")
  for f in $files; do
    [ "$f" = ".gitattributes" ] && continue
    mkdir -p "$snap/$(dirname "$f")"
    echo "[$repo] $f"
    curl -sSL --noproxy '*' --retry 5 -C - -o "$snap/$f" "https://modelscope.cn/models/$repo/resolve/master/$f"
  done
  printf 'modelscope' > "$d/refs/main"
  echo "[$repo] done -> $snap"
done
