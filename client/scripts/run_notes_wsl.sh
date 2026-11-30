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
exec bash "$runner" "$work" "$name" "$@"
