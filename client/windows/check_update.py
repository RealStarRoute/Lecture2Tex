"""用真实候选包在临时目录验证发布、网关回读、更新确认和启动失败回滚。"""
from __future__ import annotations

import argparse
import contextlib
import os
from pathlib import Path
import secrets
import subprocess
import sys
import tempfile
import threading
from http.server import ThreadingHTTPServer
from unittest.mock import patch
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "client"), str(ROOT)]
import publish_update
from client import server
from cloud_hub import server as hub
from app import updater


@contextlib.contextmanager
def serve(handler):
    with ThreadingHTTPServer(("127.0.0.1", 0), handler) as srv:
        t = threading.Thread(target=srv.serve_forever, args=(0.05,), daemon=True)
        t.start()
        try:
            yield f"http://127.0.0.1:{srv.server_port}"
        finally:
            srv.shutdown()
            t.join()


def check(pkg: Path):
    version = publish_update._zip_version(pkg)
    if updater.parse_version(version) <= updater.parse_version("0"):
        raise ValueError("版本必须大于 0")
    with tempfile.TemporaryDirectory() as temp, patch.dict(os.environ, HUB_QUIET="1"):
        root = Path(temp)
        secret = secrets.token_urlsafe()
        handler = hub.make_handler(hub.HubStore(root / "hub"), read_token=secrets.token_urlsafe(),
                                   admin_token=secret)
        with serve(handler) as origin, serve(server.Handler) as gateway:
            os.environ.update(LECTURE_HOSTED_SERVICE="1", L2T_HUB_READ_URL=origin,
                              LECTURE_UPDATE_URL=gateway + "/api/v1/client/latest")
            os.environ.pop("LECTURE_DISABLE_UPDATE", None)
            publish_update.publish_zip(pkg, version=version, hub_url=origin,
                                       admin_token=secret, public_base=gateway)
            for failure in (False, True):
                app = root / ("rollback" if failure else "success")
                old = app / "client/launch_client.py"
                old.parent.mkdir(parents=True)
                old.write_bytes(b"# baseline")
                keep = [app / name for name in ("client/config.json", "desktop/keep", "data/keep", "models/keep")]
                for path in keep:
                    path.parent.mkdir(exist_ok=True)
                    path.write_bytes(b"{}")
                status = updater.enforce_update(app)
                if not status["updated"] or updater.current_version(app) != version:
                    raise RuntimeError("未自动升级到目标版本")
                if failure:
                    if (updater.recover_failed_boot(app) != version or old.read_bytes() != b"# baseline"
                            or (app / "client/app/updater.py").exists()
                            or updater.enforce_update(app)["status"] != "skipped_failed_version"):
                        raise RuntimeError("回滚或故障版本隔离失败")
                else:
                    with ZipFile(pkg) as z:
                        for name in z.namelist():
                            if z.read(name) != (app / name).read_bytes():
                                raise RuntimeError(f"安装结果与包不一致：{name}")
                    # 全新解释器只从已安装的客户端导入，模拟窗口加载后的确认回调。
                    env = dict(os.environ, LECTURE_HOSTED_SERVICE="0")
                    subprocess.run([sys.executable, "-E", "-B", "-c",
                                    "import online_start; online_start.configure(); "
                                    "from client import launch_client, server, worker; "
                                    "import sys; sys.path.insert(0, 'steps/06_dsh_writer'); "
                                    "import efficient_writer; "
                                    "from app import updater; updater.mark_boot_ok()"],
                                   cwd=app, env=env, check=True, timeout=60)
                    if updater.load_state(app)["boot_trial"] or updater.enforce_update(app)["status"] != "up_to_date":
                        raise RuntimeError("确认版本后出现重复更新")
                if any(path.read_bytes() != b"{}" for path in keep):
                    raise RuntimeError("配置、运行库、模型或课程目录被改写")
    print(f"v{version} 通过隔离验收：上传、双端回读、逐文件比对、入口导入、确认、回滚及重试保护")


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("package", type=Path)
    check(ap.parse_args().package)
