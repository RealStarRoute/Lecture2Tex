#!/usr/bin/env bash
# 在 WSL/Linux 发布机运行。SSH 别名和目录必须指向 Mac 入口机。
set +x
set -euo pipefail
umask 077
repo=$(cd -- "$(dirname -- "$0")/.." && pwd -P)
exec "${PY:-python3}" -E -B - "$repo" "$@" <<'PYTHON'
import argparse
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tempfile

repo = Path(sys.argv.pop(1))
home = Path.home()
parser = argparse.ArgumentParser(prog="install_mac_publisher.sh")
parser.add_argument("host", help="Mac 入口机 SSH 别名")
parser.add_argument("directory", help="入口机上存放 Mac latest.json 的绝对目录")
parser.add_argument("--key", type=Path, default=home / ".config/jixue-publisher/keys/teammate_priv.pem",
                    help="使用指定的仓库外签名私钥")
parser.add_argument("--gateway", default="https://10.129.246.27")
args = parser.parse_args()
directory = args.directory.rstrip("/")
gateway = args.gateway.rstrip("/")
if not re.fullmatch(r"[a-zA-Z0-9][\w.@-]*", args.host):
    parser.error("SSH 别名无效")
if not directory.startswith("/") or re.search(r"//|[\x00-\x1f\\]|(?:^|/)\.{1,2}(?:/|$)", directory):
    parser.error("请指定 Mac 入口机上的绝对目录")
if not re.fullmatch(r"https://[a-zA-Z0-9.-]+(:\d+)?", gateway):
    parser.error("请指定 HTTPS 入口")
if sys.version_info < (3, 10):
    sys.exit("发布器需要 Python 3.10 或更高版本")
try:
    import requests
except ImportError:
    sys.exit("请先在发布器使用的 Python 环境中安装 requests")

ctl = ["systemctl", "--user"]
if not shutil.which("systemctl") or subprocess.run(ctl + ["show", "--property=Version"],
                                                  stdout=subprocess.DEVNULL).returncode:
    sys.exit("当前用户无法连接 systemd，请先启动用户级服务管理器")
key = args.key.expanduser().absolute()
if not key.is_file() or key.is_relative_to(repo) or key.resolve().is_relative_to(repo):
    sys.exit("请通过 --key 指定项目目录以外的签名文件")
cfg = dict(host=args.host, directory=directory, gateway=gateway, key=str(key.resolve()))
for name in ("git", "ssh", "openssl"):
    path = shutil.which(name)
    if not path:
        sys.exit("缺少命令 " + name)
    cfg[name] = os.path.abspath(path)

unit = "jixue-mac-publisher"
target = home / ".local/share" / unit
units = Path(os.environ.get("XDG_CONFIG_HOME") or home / ".config") / "systemd/user"
files = {name: repo / "deploy" / name for name in
         ("mac_publisher.py", "mac_store.py", "mac_package.py", "student_publisher.py")}
files.update({name: repo / "client/macos" / name for name in
              ("mac_update.py", "update.pem", "teammate_pub.pem")})
files["edge.pem"] = repo / "client/app/l2t-edge.pem"
target.parent.mkdir(parents=True, exist_ok=True)
with tempfile.TemporaryDirectory(dir=target.parent) as tmp:
    stage = Path(tmp)
    for name, path in files.items():
        shutil.copyfile(path, stage / name)
    (stage / "settings.json").write_text(json.dumps(cfg), encoding="utf8")
    check = subprocess.run([sys.executable, "-E", "-B", "mac_publisher.py", "--check"], cwd=stage)
    if check.returncode:
        sys.exit("预检失败，原发布器和定时任务均未修改")
    target.mkdir(exist_ok=True)
    for name in (*files, "settings.json"):
        (stage / name).replace(target / name)

# 保留虚拟环境的解释器路径。systemd 对百分号和美元符号另有展开规则。
python = json.dumps(sys.executable.replace("%", "%%").replace("$", "$$"), ensure_ascii=False)
units.mkdir(parents=True, exist_ok=True)
(units / (unit + ".service")).write_text(f"""[Unit]
Description=Jixue Mac publisher

[Service]
Type=oneshot
WorkingDirectory=%h/.local/share/{unit}
ExecStart={python} -E -B mac_publisher.py
UMask=0077
TimeoutStartSec=10min
""", encoding="utf8")
(units / (unit + ".timer")).write_text("""[Unit]
Description=Check main for Jixue Mac updates

[Timer]
OnActiveSec=1min
OnUnitActiveSec=5min
AccuracySec=1s

[Install]
WantedBy=timers.target
""", encoding="utf8")
subprocess.run(ctl + ["daemon-reload"], check=True)
subprocess.run(ctl + ["enable", "--now", unit + ".timer"], check=True)
PYTHON
