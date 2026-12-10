#!/usr/bin/env bash
# Windows 客户端在独立的 WSL 进程组中调用此脚本。
set -eu
printf 'LECTURE_WSL_PID=%s\n' "$$"
runner=$1
work=$2
media=$3
shift 3
name=${media##*/}
mkdir -p -- "$work"
if [[ ! -f "$work/$name" ]]; then
  ln -sfn -- "$media" "$work/$name"
fi
# 将 run.sh 一次性读入内存后以 bash -c 执行（保留 $0=$runner），
# 彻底避免运行期间 Windows 侧 git pull 更新 run.sh 导致 WSL 9P 报错 "error reading input file: No data available"。
script_body="$(cat -- "$runner")"
exec bash -c "$script_body" "$runner" "$work" "$name" "$@"
