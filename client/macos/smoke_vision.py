#!/usr/bin/env python3
"""离线自检：用一帧合成黑板执行整板分割、插图检测与分类，不要求命中目标。"""
from contextlib import chdir
import os
from pathlib import Path
import sys
import tempfile

ROOT = Path(__file__).resolve().parents[2]
DETECTORS = ("diagram_pages_yolo11s.pt", "diagram_v7_yolo11s.pt", "diagram_ppt_yolo11s.pt")
CLASSIFIER = "diagram_cls_v2.pt"


def offline(event, args):
    if event in ("socket.connect", "socket.getaddrinfo"):
        raise RuntimeError("视觉自检禁止联网")


def smoke(tmp: Path):
    # 先检查全部权重，避免 Ultralytics 在缺失时自动下载。
    for path in [ROOT / "yoloe-26s-seg.pt", ROOT / "mobileclip2_b.ts",
                 *(ROOT / "models" / name for name in (*DETECTORS, CLASSIFIER))]:
        if not path.is_file():
            raise FileNotFoundError(f"缺少本地视觉模型：{path}")

    os.environ.update(HOME=str(tmp), YOLO_CONFIG_DIR=str(tmp),
                      MPLCONFIGDIR=str(tmp / "mpl"), YOLO_OFFLINE="true",
                      YOLO_AUTOINSTALL="false", L2T_CPU_ONLY="1", CUDA_VISIBLE_DEVICES="-1")
    sys.path[:0] = [str(ROOT / "steps/01_wholeboard_capture"), str(ROOT / "steps/04_pictures")]
    import cv2
    import numpy as np
    import torch
    import boardscan  # noqa: F401  同时检查板面采集入口及依赖
    from detect_board import load_detector
    from extract_pictures import _load_classifier, _load_detector

    torch.set_num_threads(min(4, os.cpu_count() or 1))
    frame = np.full((360, 640, 3), 215, dtype=np.uint8)
    cv2.rectangle(frame, (20, 25), (620, 335), (43, 64, 39), -1)
    chalk = (245, 245, 245)
    cv2.putText(frame, "x^2 + y^2 = 1", (55, 115), cv2.FONT_HERSHEY_SIMPLEX, 1, chalk, 2)
    cv2.circle(frame, (445, 180), 100, chalk, 3)
    cv2.line(frame, (445, 180), (545, 180), chalk, 2)

    detector = load_detector(device="cpu")
    detector.conf = 0.0001  # 合成帧与实景不同，降低阈值以覆盖掩码还原路径。
    batches = detector.detect_batch([frame])
    if (detector.model.task != "segment" or detector.model.device.type != "cpu"
            or len(batches) != 1 or any(b.mask.shape != frame.shape[:2] for b in batches[0])):
        raise RuntimeError("YOLOE 分割结果异常")
    detector.unload()
    print(f"YOLOE 与 MobileCLIP 通过，返回 {len(batches[0])} 个掩码", flush=True)

    # 直接调用模型，避免常规提图流程捕获异常后回退到启发式检测。
    for name in (*DETECTORS, CLASSIFIER):
        classify = name == CLASSIFIER
        model = (_load_classifier if classify else _load_detector)(ROOT / "models" / name)
        result, = model.predict(frame, imgsz=128 if classify else 320, device="cpu", verbose=False)
        output = result.probs if classify else result.boxes
        if (output is None or output.data.device.type != "cpu" or not torch.isfinite(output.data).all()
                or (classify and "figure" not in result.names.values())):
            raise RuntimeError(f"{name} 推理结果异常")
        print(f"{name} CPU 推理通过", flush=True)


if __name__ == "__main__":
    sys.dont_write_bytecode = True
    sys.addaudithook(offline)
    # MobileCLIP 按当前工作目录查找文本编码器。
    with tempfile.TemporaryDirectory(prefix="jixue-vision-") as directory, chdir(ROOT):
        smoke(Path(directory))
