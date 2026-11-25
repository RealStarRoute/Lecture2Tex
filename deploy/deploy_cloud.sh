#!/usr/bin/env bash
# 云端安全发布脚本：强制通过 Git 拉取、导入自检、核心单测、重启与探活，失败自动回滚。
# 用法（在云端仓库根目录执行）：
#   ./deploy/deploy_cloud.sh
#   ./deploy/deploy_cloud.sh --allow-dirty   # 仅在明确确认工作区有本地临时改动时使用
set -euo pipefail

ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"

ALLOW_DIRTY=0
for arg in "$@"; do
  case "$arg" in
    --allow-dirty) ALLOW_DIRTY=1 ;;
    *) echo "未知参数: $arg" >&2; exit 2 ;;
  esac
done

PY="${PY:-$HOME/venvs/webui/bin/python}"
[[ -x "$PY" ]] || PY="$(command -v python3)"
SERVICE="${SERVICE:-lecture2tex-web}"
HEALTH_URL="${HEALTH_URL:-http://127.0.0.1:8322/login}"

if [[ "$ALLOW_DIRTY" -ne 1 ]] && [[ -n "$(git status --porcelain)" ]]; then
  echo "❌ 检测到工作区存在未提交改动，已中止发布（防止跨分支覆盖）。" >&2
  echo "   请先提交/清理，或确认无误后传 --allow-dirty。" >&2
  git status -sb >&2
  exit 1
fi

# 旧单元不会随 Git 更新；检查旧路径后再拉取代码。
for unit in "$SERVICE" lecture2tex-worker; do
  paths="$(systemctl show "$unit" -p WorkingDirectory -p ExecStart --value 2>/dev/null || true)"
  if [[ "$paths" == *"$ROOT/webui/"* || "$paths" == "$ROOT/webui"$'\n'* || "$paths" == "$ROOT/webui" ]]; then
    echo "服务 $unit 仍引用旧目录，请先按 client/SERVICE.md 迁移配置。" >&2
    exit 1
  fi
done

PREV_REV="$(git rev-parse HEAD)"
echo ">>> 当前版本: $PREV_REV"

rollback() {
  echo "⚠️  发布验证失败，正在回滚到 $PREV_REV ..." >&2
  if [[ "$ALLOW_DIRTY" -ne 1 ]]; then
    git reset --hard "$PREV_REV"
  fi
  sudo systemctl restart "$SERVICE" || true
  journalctl -u "$SERVICE" -n 25 --no-pager >&2 || true
  exit 1
}

echo ">>> 拉取 origin/main ..."
git fetch origin main
if [[ "$ALLOW_DIRTY" -ne 1 ]]; then
  git pull --ff-only origin main
else
  echo "⚠️  --allow-dirty 模式跳过 git pull，仅执行本地自检与重启"
fi

NEW_REV="$(git rev-parse HEAD)"
echo ">>> 目标版本: $NEW_REV"

echo ">>> 1/3 导入自检 ..."
(cd client && "$PY" -c "import server; from app import vault, reader, store; print('import ok, vault_rev=', vault.VAULT_API_REV)") || rollback

echo ">>> 2/3 核心单测 ..."
(cd client && "$PY" -m unittest tests.test_reader tests.test_vault tests.test_queue) || rollback

echo ">>> 3/3 重启 $SERVICE 并探活 $HEALTH_URL ..."
sudo systemctl restart "$SERVICE"
sleep 1.5
systemctl is-active --quiet "$SERVICE" || rollback

CODE="$(curl -s -o /dev/null -w '%{http_code}' --max-time 5 "$HEALTH_URL" || echo 000)"
if [[ "$CODE" != "200" ]]; then
  echo "❌ 健康探活失败: $HEALTH_URL -> HTTP $CODE" >&2
  rollback
fi

echo "✅ 云端发布成功：$PREV_REV -> $NEW_REV（$SERVICE active，HTTP $CODE）"
