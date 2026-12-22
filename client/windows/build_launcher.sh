#!/usr/bin/env bash
# WSL/Linux 下复用经过校验的原版 desktop 资源，构建并验收 Windows x64 启动器。
set -euo pipefail
[[ $# == 3 ]] || { echo "用法: build_launcher.sh desktop.zip client.zip 输出.exe" >&2; exit 2; }
src="$(cd "$(dirname "$0")" && pwd)"
desktop="$(realpath "$1")"
client="$(realpath "$2")"
out="$(realpath -m "$3")"
[[ $out == *.exe && ! -e $out ]] || { echo "请指定新的 .exe 文件" >&2; exit 2; }
# 校验当前发布机的运行库和历史已分发的原始运行库。
case "$(sha256sum < "$desktop" | cut -d' ' -f1)" in
    5c656a3c212db76d2c0dd7c9afde45dab476549f2eb1219b0b457ff6e06a84ae|\
    6cf1e156320220d4783d5827e8f5096b7109eb24b2c9287b42c7f96adaaf9701) ;;
    *) echo "桌面运行库校验失败" >&2; exit 1 ;;
esac
work="$(mktemp -d)"
trap 'rm -rf -- "$work"' EXIT
cd "$work"
"${PY:-python3}" - "$src" "$client" <<'PY'
import pathlib, sys, zipfile
src = pathlib.Path(sys.argv[1])
sys.path.insert(0, str(src.parent))
from app import updater
client = pathlib.Path(sys.argv[2])
files = updater._validate_zip(client)
with zipfile.ZipFile(client) as z, zipfile.ZipFile("boot.zip", "w", zipfile.ZIP_DEFLATED) as boot:
    if not z.read("app_version.txt").strip() or "online_start.py" not in files:
        raise ValueError("客户端版本或入口缺失")
    boot.write(src / "update_boot.py", "update_boot.py")
    boot.writestr("recovery.py", z.read("client/app/updater.py"))
PY
compiler=(mcs)
if [[ -n "${MCS_EXE:-}" ]]; then compiler=(mono "$MCS_EXE"); fi
"${compiler[@]}" -nologo -target:winexe -platform:x64 -optimize+ -out:Jixue.exe \
    -r:System.Windows.Forms -r:System.Drawing -r:System.IO.Compression -r:System.IO.Compression.FileSystem \
    -resource:boot.zip,boot -resource:"$desktop",desktop -resource:"$client",client "$src/Online.cs"
mono Jixue.exe --prepare "$work/preview"
cmp preview/desktop/bundled.zip "$client"
cmp preview/desktop/update_boot.py "$src/update_boot.py"
cmp preview/desktop/recovery.py preview/client/app/updater.py
test -s preview/desktop/python/pythonw.exe
test -s preview/client/web/index.html
mkdir -p "$(dirname "$out")"
cp Jixue.exe "$out"
sha256sum "$out"
