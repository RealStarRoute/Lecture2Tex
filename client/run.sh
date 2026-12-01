#!/usr/bin/env bash
# 客户端 API 服务启动脚本。
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"

# 1) 补齐用户级可执行目录（ffmpeg / tectonic 等常装在 ~/.local/bin）
export PATH="$HOME/.local/bin:$HOME/bin:$PATH"

# 1b) 查找客户端 Python 环境
PY="${PYTHON:-}"
if [ -z "$PY" ]; then
  for c in \
    "$HOME/ChallengeCup/venv/bin/python" \
    "$HOME/venvs/scinote/bin/python" \
    "$HOME/miniconda3/envs/20260930/bin/python" \
    "$HOME/anaconda3/envs/20260930/bin/python" \
    "$HOME/miniconda3/bin/python" \
    "$(command -v python3 || true)"; do
    if [ -n "$c" ] && [ -x "$c" ]; then PY="$c"; break; fi
  done
fi
[ -n "$PY" ] || { echo "错误：未找到 Python，可用 PYTHON=/path/to/python 启动" >&2; exit 1; }

# 3) 讲义任务走独立 Worker + SQLite 队列；设为 0 可退回旧的内存 JobManager
export WEBUI_QUEUE="${WEBUI_QUEUE:-1}"

# 4) 默认完全离线（模型已在本地）；首次在新机器上下载模型时：
#    HF_HUB_OFFLINE=0 ./run.sh
export HF_HUB_OFFLINE="${HF_HUB_OFFLINE:-1}"
export TOKENIZERS_PARALLELISM=false

# 5) GLM 走国内直连，绕过系统代理（代理软件掉线曾导致请求挂死）
export no_proxy="${no_proxy:+$no_proxy,}llmapi.paratera.com,open.bigmodel.cn,.paratera.com,.bigmodel.cn"
export NO_PROXY="$no_proxy"

cd "$DIR"
exec "$PY" server.py "$@"
