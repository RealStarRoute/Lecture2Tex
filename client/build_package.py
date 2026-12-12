"""打包 Windows 客户端源文件和离线前端资源。"""
from pathlib import Path
import sys
from zipfile import ZIP_DEFLATED, ZipFile

client = Path(__file__).resolve().parent
target = Path(sys.argv[1]) if len(sys.argv) > 1 else client.parent / "Lecture2TeX-client.zip"
files = (
    "Lecture2TeX.bat", "setup_client.bat", "setup_client.py", "launch_client.py", "build_package.py",
    "README.md", "SERVICE.md", "requirements.txt", "server.py", "worker.py", "config.example.json",
)
with ZipFile(target, "w", compression=ZIP_DEFLATED) as archive:
    archive.write(client.parent / "gateway_access.py", "gateway_access.py")
    for name in files:
        archive.write(client / name, "client/" + name)
    for dirname in ("app", "web"):
        for entry in sorted((client / dirname).rglob("*")):
            if entry.is_file() and "__pycache__" not in entry.parts:
                archive.write(entry, "client/" + entry.relative_to(client).as_posix())
print(target.resolve())
