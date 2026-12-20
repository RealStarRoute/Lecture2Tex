"""给 Windows CPython 3.11 学生版打包独立的 OpenVINO 粗扫运行库。"""
import hashlib
import json
from pathlib import Path
import sys
import zipfile


WHEELS = {
    "openvino-2025.4.0-20398-cp311-cp311-win_amd64.whl":
        "8c716f4a19da08a8a10302add01a2cd11de129815e86e7922f265f1f18514294",
    "openvino_telemetry-2026.5.1-py3-none-any.whl":
        "84f5bebf40a70fd442c78fdd7b2c62087cee05594610c538c85917819a6a65cf",
}
NAME = "board_cpu_2025_4"


def build(wheels, out):
    dest = out / (NAME + ".zip")
    unpack = 0
    with zipfile.ZipFile(dest, "w") as target:
        for filename, expected in WHEELS.items():
            wheel = wheels / filename
            if hashlib.sha256(wheel.read_bytes()).hexdigest() != expected:
                raise ValueError("运行库校验失败 " + filename)
            with zipfile.ZipFile(wheel) as archive:
                for name in sorted(archive.namelist()):
                    if name.endswith("/"):
                        continue
                    data = archive.read(name)
                    unpack += len(data)
                    info = zipfile.ZipInfo("python/Lib/site-packages/" + name)
                    target.writestr(info, data, zipfile.ZIP_DEFLATED, compresslevel=4)
    return {NAME: dict(size=dest.stat().st_size, unpack=unpack, sha256=hashlib.sha256(dest.read_bytes()).hexdigest())}


if __name__ == "__main__":
    print(json.dumps(build(Path(sys.argv[1]), Path(sys.argv[2])), indent=2))
