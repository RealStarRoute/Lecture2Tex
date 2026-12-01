#!/usr/bin/env bash
# 独立流水线 Worker：与 server.py 分进程，共用 SQLite 队列。
# 先启动 ./run.sh，再另开终端运行本脚本。
set -euo pipefail
DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PY="${PYTHON:-$HOME/venvs/scinote/bin/python}"
export PATH="$HOME/.local/bin:$PATH"
export WEBUI_QUEUE=1
export WEBUI_QUEUE_DB="${WEBUI_QUEUE_DB:-$HOME/lecture2tex-webui/queue.sqlite3}"
export no_proxy="${no_proxy:+$no_proxy,}llmapi.paratera.com,open.bigmodel.cn,.paratera.com,.bigmodel.cn"
export NO_PROXY="$no_proxy"
cd "$DIR"
exec "$PY" worker.py "$@"
