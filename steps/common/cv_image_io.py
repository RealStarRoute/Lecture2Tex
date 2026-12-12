"""由 Python 处理文件路径，避免 Windows OpenCV 对中文路径的编码限制。"""
from pathlib import Path


def imread(path, flags=None):
    import cv2
    import numpy as np

    try:
        data = Path(path).read_bytes()
    except OSError:
        return None
    if not data:
        return None
    return cv2.imdecode(np.frombuffer(data, dtype=np.uint8),
                        cv2.IMREAD_COLOR if flags is None else flags)


def imwrite(path, image, params=None):
    import cv2

    dest = Path(path)
    ok, data = cv2.imencode(dest.suffix, image, params or [])
    if not ok:
        raise OSError(f"无法编码图像：{dest}")
    dest.write_bytes(data.tobytes())
    return True
