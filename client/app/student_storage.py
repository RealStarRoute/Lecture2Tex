"""学生版文件位置。只有本地目录选择框可以更改偏好。"""
import json
import os
from pathlib import Path
import sys
import tempfile

ROOT = (Path.home() / "Library/Application Support/记学" if sys.platform == "darwin"
        else Path(__file__).resolve().parents[2])
PREFS = ROOT / "folders.json"
NAMES = {"vault": "课程资料", "exports": "导出讲义"}
ENV = {"vault": "LECTURE_VAULT_DIR", "exports": "JIXUE_EXPORT_DIR"}


def defaults():
    if sys.platform == "darwin":
        home = Path.home() / "记学"
    else:
        home = Path((ROOT / ".storage-v2").read_text(encoding="utf-8-sig").strip())
    if not home.is_absolute():
        raise ValueError("记学文件位置无效")
    return {key: str(home / name) for key, name in NAMES.items()}


def selected():
    paths = defaults()
    if PREFS.exists():
        overrides = json.loads(PREFS.read_text("utf8"))
        for key in NAMES:
            if key in overrides:
                paths[key] = overrides[key]
    return paths


def _check(paths):
    for value in paths.values():
        folder = Path(value)
        if not folder.is_absolute() or folder.parent == folder or not folder.is_dir():
            raise ValueError(f"文件夹不可用，请检查磁盘或目录：{folder}")
        if ROOT.resolve().is_relative_to(folder.resolve()) or folder.resolve().is_relative_to(ROOT.resolve()):
            raise ValueError("请选择运行环境以外的独立文件夹")
    courses, exports = (Path(paths[k]).resolve() for k in NAMES)
    if courses.is_relative_to(exports) or exports.is_relative_to(courses):
        raise ValueError("课程和导出目录不能相同或互相包含")


def configure():
    if sys.platform == "darwin":
        for folder in defaults().values():
            Path(folder).mkdir(mode=0o700, parents=True, exist_ok=True)
    paths = selected()
    try:
        _check(paths)
    except ValueError as exc:
        # 不能静默把课程库切换到空目录。
        raise ValueError(f"{exc}。恢复目录或将 {PREFS} 改名后重启可恢复默认设置。") from exc
    for key, var in ENV.items():
        os.environ[var] = paths[key]


def save_choice(key, directory):
    if key not in NAMES:
        raise ValueError("无效目录")
    paths = selected()
    paths[key] = str(Path(directory).resolve()) if directory else defaults()[key]
    _check(paths)
    with tempfile.NamedTemporaryFile(dir=paths[key]):
        pass
    with tempfile.NamedTemporaryFile(dir=ROOT, mode="w", encoding="utf8", delete=False) as fp:
        json.dump(paths, fp, ensure_ascii=False)
    Path(fp.name).replace(PREFS)
    return paths
