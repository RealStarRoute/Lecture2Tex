"""YOLOE-26 黑板/幻灯片检测模块（开放词汇实例分割，零样本）。

设计说明
--------
**第一版不训练。** YOLOE-26 是开放词汇（open-vocabulary）模型，写一行
`set_classes([...])` 就能检测任意类别，不需要标注数据、不需要微调。
本项目要检测的「黑板 / 白板 / 投影幕布 / 老师」都是常见概念，零样本足够。

为什么必须是 `-seg` 而不是普通检测版：我们需要**实例分割掩码**，因为它能给出
黑板的四角/轮廓，用于后续透视矫正；检测框只能给正矩形，遇到斜拍的板书会把
无关背景一起裁进去。

为什么还必须同时检测 `person`：多块黑板的教室里，老师会**挡住正在写的那块板**。
项目要求 OCR 只送**未被遮挡的那块板**，所以必须先算出遮挡比例。
（多面板策略见 `黑板与幻灯片识别方案.md`）

⚠️ 坑一：掩码分辨率与原图不一致
--------------------------------
`results[0].masks.data` 的形状是 **(N, 352, 640)——固定的模型输出尺寸**，
和原图分辨率**没有关系**（实测原图 944x1790，掩码仍是 352x640）。
直接拿掩码的像素个数当面积，会**低估 7.5 倍**。

本模块统一用 `cv2.resize(..., INTER_NEAREST)` 把掩码放大回原图尺寸再比较。
校验：放大后 黑板掩码面积/框面积 = 93~98%、person = 68%，符合直觉。

⚠️ 坑三：遮挡**不能**用 `person掩码 ∩ 黑板掩码` 算
--------------------------------------------------
这是最容易想当然踩进去的坑，实测数据：

    person 框 与 左黑板框 重叠   = 24494 px
    person 掩码 ∩ 左黑板掩码     =   676 px   ← 几乎为 0

**因为实例分割的掩码是按外观分的**：老师挡住的那些像素，在黑板掩码里
**本来就是个洞**，不会被标成黑板。两个掩码天然互斥，交集恒等于 0——
这个算法得不到任何信息（实测三帧全给出 0.0~0.2% 的假"干净"）。

**正确量法是「凸包亏空」**：黑板是凸的（矩形），所以它的真实外接范围
可以用掩码的凸包近似，凸包里没被标成黑板的面积就是被挡掉的部分。

    遮挡比例 = (凸包面积 - 掩码面积) / 凸包面积

实测（f20.jpg）：

    左黑板  掩码 315164  凸包 333118  亏空  5.4%   ← 老师挡着
    右黑板  掩码 232902  凸包 232542  亏空 -0.2%   ← 干净（负值是噪声，截断为 0）
    person  掩码  21976  凸包  23567  亏空  6.8%

5.4% 与「框重叠 24494 / 凸包 333118 = 7.4%」量级吻合，说明算对了。
（人工人的凸包亏空 6.8% 属于四肢凹凸，对**凸的**黑板不适用这个问题。）

⚠️ 坑二：`set_classes()` 会联网
------------------------------
首次调用会下载文本编码器 `mobileclip2:b`，并且会 `git clone` 一份
`ultralytics/CLIP` 来构建。**这一步走 GitHub + HuggingFace，没有代理/镜像会卡住。**

如果只想跑通、不想联网：改用
    yoloe-26s-seg-pf.pt
`-pf` = prompt-free（固定 LVIS 类别表），**不需要文本编码器**。代价是不能自定义
类别名，要用它自己的 `model.names` 去查。

⚠️ 许可
-------
Ultralytics 代码与权重是 **AGPL-3.0**。挑战杯属非商用学术竞赛可自由使用；
一旦商用，须履行 AGPL 开源义务（整个衍生作品都要开源）。

用法
----
    from detect_board import BoardDetector

    det = BoardDetector()
    boards = det.detect("frame.jpg")
    for b in boards:
        print(b.label, b.conf, b.visible_ratio)
    best = det.best_board("frame.jpg")   # 挑一块最干净、最该送去 OCR 的板
    det.unload()

命令行自测：

    python steps/01_wholeboard_capture/detect_board.py 帧.jpg
    python steps/01_wholeboard_capture/detect_board.py data/frames/ --json 结果.json
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Sequence

import numpy as np

# 权重定位（与本文件同目录，见 weights.py 的说明）
sys.path.insert(0, str(Path(__file__).resolve().parent))
from weights import find as find_weights  # noqa: E402

# ---------------------------------------------------------------- 常量

#: 零样本类别表。顺序会影响类别 id，改动后请重新验证。
DEFAULT_CLASSES: tuple[str, ...] = (
    "blackboard",
    "whiteboard",
    "projection screen",
    "person",
)

#: 属于「板书载体」的类别（会被送去 OCR 的候选）。
BOARD_LABELS: frozenset[str] = frozenset(
    {"blackboard", "whiteboard", "projection screen"}
)

#: 凸包亏空超过这个值就认为这块板「不干净」，应换另一块板或等老师走开。
#: 实测依据（3 帧）：干净板 0.0~0.2%，被老师挡的板 5.4%。
#: ⚠️ 只在 3 帧上标定过，样本一变要重新验证——见 `experience.md` 的方法论提醒。
OCCLUSION_TOLERANCE = 0.03  # 3%

#: 权重文件名（放在仓库根目录，已由 .gitignore 的 *.pt 排除）。
# ⚠️ 用相对 __file__ 的绝对路径，不要裸文件名。
#    裸文件名按 CWD 解析，换个目录运行就找不到；而 ultralytics 找不到权重时
#    会**自己去 GitHub 下载**，断网直接失败（失败还会被上层吞掉，掩码静默丢失）。
DEFAULT_WEIGHTS = str(Path(__file__).resolve().parents[2] / "yoloe-26s-seg.pt")
# 实际用哪个由 weights.find() 决定（仓库根找不到会退回 yolo26/，见 weights.py）。

#: 模型输出掩码的固定尺寸（见模块文档「坑一」）。
_MASK_HW = (352, 640)


# ---------------------------------------------------------------- 数据结构


@dataclass
class Board:
    """一块被检出的板书载体（或老师）。"""

    label: str
    conf: float
    bbox: tuple[float, float, float, float]  # x1, y1, x2, y2（原图坐标）
    polygon: np.ndarray                      # (N, 2) 原图坐标轮廓
    mask: np.ndarray                         # (H, W) bool，原图尺寸
    occlusion: float = 0.0                   # 被 person 遮住的面积比

    @property
    def is_board(self) -> bool:
        return self.label in BOARD_LABELS

    @property
    def area(self) -> int:
        # 掩码生成后不再改；整帧 1080p 求和每帧要被读好几次（排序、遮挡、选板）
        a = self.__dict__.get("_area")
        if a is None:
            a = self.__dict__["_area"] = int(self.mask.sum())
        return a

    @property
    def visible_ratio(self) -> float:
        """未被遮挡的面积比（1.0 = 完全干净）。"""
        return max(0.0, 1.0 - self.occlusion)

    @property
    def is_clean(self) -> bool:
        return self.occlusion <= OCCLUSION_TOLERANCE

    def corners(self) -> np.ndarray:
        """黑板四角（用于透视矫正）。

        取轮廓上离「左上/右上/右下/左下」四个方向最近的点，
        对斜拍或梯形变形的黑板比外接矩形准确得多。
        """
        p = self.polygon
        if len(p) < 4:
            x1, y1, x2, y2 = self.bbox
            return np.array([[x1, y1], [x2, y1], [x2, y2], [x1, y2]], np.float32)
        s, d = p[:, 0] + p[:, 1], p[:, 0] - p[:, 1]
        return np.array(
            [p[s.argmin()], p[d.argmax()], p[s.argmax()], p[d.argmin()]],
            np.float32,
        )

    def crop(self, image: np.ndarray, margin: int = 0) -> np.ndarray:
        """按掩码裁出这块板书（掩码外的像素置白）。"""
        x1, y1, x2, y2 = (int(v) for v in self.bbox)
        x1, y1 = max(0, x1 - margin), max(0, y1 - margin)
        x2 = min(image.shape[1], x2 + margin)
        y2 = min(image.shape[0], y2 + margin)
        out = image[y1:y2, x1:x2].copy()
        m = self.mask[y1:y2, x1:x2]
        if out.ndim == 3:
            out[~m] = 255
        else:
            out[~m] = 255
        return out

    def to_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "conf": round(self.conf, 4),
            "bbox": [round(v, 1) for v in self.bbox],
            "occlusion": round(self.occlusion, 4),
            "visible_ratio": round(self.visible_ratio, 4),
            "area": self.area,
        }


# ---------------------------------------------------------------- 主类


class BoardDetector:
    """YOLOE-26 零样本板书检测器。

    参数
    ----
    weights : 权重路径，默认 `yoloe-26s-seg.pt`（仓库根目录）。
    classes : 自定义类别表；None 用 DEFAULT_CLASSES。
    device  : 'cuda' / 'cpu' / None（自动）。
    conf    : 置信度阈值。
    imgsz   : 推理分辨率，默认 640（ultralytics 默认）。
              ⚠️ 实测调大**没有好处**：1280 时视频 1 反而多出 5 个
              低置信度重复框（0.34/0.30/0.23/0.21/0.17/0.16 混着原本的
              0.69/0.58），且救不了彻底检不出的画面。默认就好。
    """

    def __init__(
        self,
        weights: str | Path = DEFAULT_WEIGHTS,
        classes: Sequence[str] | None = None,
        device: str | None = None,
        conf: float = 0.25,
        imgsz: int = 640,
        verbose: bool = False,
    ) -> None:
        from ultralytics import YOLOE  # 延迟导入：不跑检测就不用付这个开销

        self.classes = list(classes) if classes else list(DEFAULT_CLASSES)
        self.conf = conf
        self.imgsz = imgsz
        self.verbose = verbose

        # 权重在本地就传本地路径，避免 ultralytics 联网找文件
        w = Path(weights)
        if w.exists():
            self.model = YOLOE(str(w))
        else:
            self.model = YOLOE(str(weights))  # 让 ultralytics 自己下载

        # 文本编码和其他步骤继续使用 CPU。仅自动选择板书检测的 Metal 后端。
        import platform
        self._mps = False
        if (device is None and platform.system() == "Darwin" and platform.machine() == "arm64"
                and os.environ.get("JIXUE_MAC_MPS") == "auto"):
            import torch
            self._mps = torch.backends.mps.is_available()
            self._weights = str(w)
        if os.environ.get("L2T_CPU_ONLY") == "1":
            device = "cpu"
        if device:
            self.model.to(device)
        else:
            # ultralytics 在本机默认把模型留在 CPU；有 CUDA 时显式搬过去，
            # 否则「用 GPU 跑」不会真正生效（--device 可覆盖）。
            try:
                import torch
                if torch.cuda.is_available():
                    self.model.to("cuda")
            except Exception:  # noqa: BLE001  没有 CUDA 就保持 CPU
                pass

        # set_classes() 首次会联网下文本编码器，见模块文档「坑二」
        self.model.set_classes(self.classes)

    # ------------------------------------------------------------ 检测

    def _predict(self, *args, **kwargs):
        if not self._mps:
            return self.model.predict(*args, **kwargs)
        try:
            results = self.model.predict(*args, device="mps", half=False, **kwargs)
            if self.model.predictor.device.type != "mps":
                raise RuntimeError("未使用 Metal")
            # 及时转回 CPU，避免跨批次持有 Metal 缓冲区。
            cpu = [r.cpu() for r in results]
            if not getattr(self, "_announced", False):
                print("[板书] Apple GPU · MPS FP32", flush=True)
                self._announced = True
            return cpu
        except (RuntimeError, NotImplementedError, TypeError, ValueError, AssertionError) as exc:
            from ultralytics import YOLOE
            print(f"[板书] MPS 不可用（{type(exc).__name__}），以 CPU 重试同批帧", flush=True)
            self._mps = False
            self.model = YOLOE(self._weights)
            self.model.to("cpu")
            self.model.set_classes(self.classes)
            return self.model.predict(*args, device="cpu", **kwargs)

    def _result_to_boards(self, r, *, compute_occlusion: bool = True) -> list[Board]:
        if r.boxes is None or len(r.boxes) == 0:
            return []
        h, w = r.orig_shape
        masks = self._upscale_masks(r, h, w)
        boards: list[Board] = []
        for i, box in enumerate(r.boxes):
            label = self.classes[int(box.cls)] if int(box.cls) < len(self.classes) \
                else str(int(box.cls))
            xyxy = tuple(float(v) for v in box.xyxy[0])
            poly = (r.masks.xy[i] if r.masks is not None and len(r.masks.xy) > i
                    else np.empty((0, 2), np.float32))
            boards.append(Board(
                label=label,
                conf=float(box.conf),
                bbox=xyxy,                      # type: ignore[arg-type]
                polygon=np.asarray(poly, np.float32),
                mask=masks[i],
                occlusion=0.0,
            ))
        if compute_occlusion:
            self._compute_occlusion(boards)
        boards.sort(key=lambda b: b.area, reverse=True)
        return boards

    def detect(self, image: str | Path | np.ndarray, *, compute_occlusion: bool = True) -> list[Board]:
        """检测一帧，返回所有目标（按面积从大到小）。"""
        results = self._predict(
            image, conf=self.conf, imgsz=self.imgsz, verbose=self.verbose)
        if not results:
            return []
        return self._result_to_boards(results[0], compute_occlusion=compute_occlusion)

    def detect_batch(
        self,
        images: list[np.ndarray],
        *,
        batch_size: int = 16,
        compute_occlusion: bool = False,
    ) -> list[list[Board]]:
        """批量检测多帧（供校准等阶段使用），默认跳过耗时的轮廓/凸包遮挡计算。"""
        if not images:
            return []
        bs = max(1, int(batch_size))
        out: list[list[Board]] = []
        for start in range(0, len(images), bs):
            chunk = images[start:start + bs]
            results = self._predict(
                chunk,
                conf=self.conf,
                imgsz=self.imgsz,
                batch=len(chunk),
                verbose=self.verbose,
            )
            for r in results:
                out.append(self._result_to_boards(r, compute_occlusion=compute_occlusion))
        return out

    def detect_person_masks_batch(
        self,
        images: Sequence[np.ndarray],
        *,
        batch_size: int = 16,
    ) -> list[np.ndarray]:
        """批量仅提取每帧的 ``person`` 并集掩码（与原图同尺寸 bool）。

        相比逐帧调用 :meth:`detect`：
        1. GPU 侧按 ``batch_size`` 合并推理，消除单帧 kernel 启动开销；
        2. 跳过非 ``person`` 目标（黑板/白板/幕布）的掩码放大；
        3. 跳过粗扫/渲染不需要的 ``findContours`` + ``convexHull`` 遮挡计算。
        """
        import cv2

        if not images:
            return []
        bs = max(1, int(batch_size))
        person_cls = self.classes.index("person") if "person" in self.classes else -1
        out: list[np.ndarray] = []

        for start in range(0, len(images), bs):
            chunk = list(images[start:start + bs])
            results = self._predict(
                chunk, conf=self.conf, imgsz=self.imgsz, verbose=self.verbose
            )
            for img, r in zip(chunk, results):
                h, w = img.shape[:2]
                if r.boxes is None or len(r.boxes) == 0 or r.masks is None:
                    out.append(np.zeros((h, w), bool))
                    continue
                cls_ids = r.boxes.cls.cpu().numpy().astype(int)
                if person_cls >= 0:
                    p_idx = np.where(cls_ids == person_cls)[0]
                else:
                    p_idx = np.array([
                        i for i, cid in enumerate(cls_ids)
                        if cid < len(self.classes) and self.classes[cid] == "person"
                    ], dtype=int)
                if len(p_idx) == 0:
                    out.append(np.zeros((h, w), bool))
                    continue
                raw = r.masks.data[p_idx].cpu().numpy()
                union_low = (raw > 0.5).any(axis=0).astype(np.uint8)
                out.append(cv2.resize(union_low, (w, h), interpolation=cv2.INTER_NEAREST) > 0)
        return out

    @staticmethod
    def _upscale_masks(r: Any, h: int, w: int) -> np.ndarray:
        """把 (N, 352, 640) 的掩码放大回 (N, h, w)。

        见模块文档「坑一」——不做这一步，面积计算会错 7.5 倍。
        """
        import cv2

        raw = r.masks.data.cpu().numpy()          # (N, 352, 640) uint8
        out = np.zeros((raw.shape[0], h, w), bool)
        for i in range(raw.shape[0]):
            out[i] = cv2.resize(raw[i], (w, h),
                                interpolation=cv2.INTER_NEAREST).astype(bool)
        return out

    @staticmethod
    def _compute_occlusion(boards: list[Board]) -> None:
        """算每块板书被挡掉的比例。

        用**凸包亏空**，不是用 person 掩码求交集——见模块文档「坑三」。
        """
        import cv2

        for b in boards:
            if not b.is_board or b.area == 0:
                continue
            m = b.mask.astype(np.uint8)
            cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL,
                                       cv2.CHAIN_APPROX_SIMPLE)
            if not cnts:
                b.occlusion = 0.0
                continue
            # 取最大轮廓的凸包：黑板是凸的，凸包≈真实外接范围
            hull = cv2.convexHull(max(cnts, key=cv2.contourArea))
            hull_area = float(cv2.contourArea(hull))
            if hull_area <= 0:
                b.occlusion = 0.0
                continue
            # 负值（掩码略超出凸包的数值噪声）截断为 0
            b.occlusion = max(0.0, (hull_area - b.area) / hull_area)

    @staticmethod
    def _person_overlap(boards: list[Board]) -> dict[int, int]:
        """person 与各黑板的**框**重叠像素数——仅作交叉验证，不用于判定。

        掩码交集恒为 0（见「坑三」），框重叠是唯一能反映"人和板确实在同一区域"
        的廉价信号。调试时用 `--debug` 打印。
        """
        out: dict[int, int] = {}
        people = [b for b in boards if b.label == "person"]
        for i, b in enumerate(boards):
            if not b.is_board:
                continue
            tot = 0
            for p in people:
                ix = max(0.0, min(p.bbox[2], b.bbox[2]) - max(p.bbox[0], b.bbox[0]))
                iy = max(0.0, min(p.bbox[3], b.bbox[3]) - max(p.bbox[1], b.bbox[1]))
                tot += int(ix * iy)
            out[i] = tot
        return out

    # ------------------------------------------------------------ 选择

    def boards(self, image: str | Path | np.ndarray) -> list[Board]:
        """只要板书载体（不含人）。"""
        return [b for b in self.detect(image) if b.is_board]

    def best_board(self, image: str | Path | np.ndarray) -> Board | None:
        """挑最该送去 OCR 的那块板。

        排序依据（依次）：
          1. 没被遮挡的优先（遮挡比例 <= 3%）
          2. 其次选面积大的（板书面积大 = 内容多）

        这是「多面板黑板」策略的最小实现：老师挡住左板时，自动选右板。
        更完整的方案（时序累积、关键帧选择）见 `黑板与幻灯片识别方案.md` §3。

        ⚠️ 这会**重新跑一次 detect()**。批量处理时请直接用 pick_best(detect(x))，
        否则每帧要推理两遍。
        """
        return self.pick_best(self.detect(image))

    @staticmethod
    def pick_best(boards: list[Board]) -> Board | None:
        """从**已经检测好**的列表里挑最优板，不重新推理。"""
        bs = [b for b in boards if b.is_board]
        if not bs:
            return None
        return sorted(bs, key=lambda b: (not b.is_clean, -b.area))[0]

    # ------------------------------------------------------------ 清理

    def unload(self) -> None:
        """释放显存。8 GB 卡上常与 OCR / ASR 串行使用，用完即卸。"""
        import torch

        self.model = None       # type: ignore[assignment]
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def load_detector(weights: str | None = None, device: str | None = None) -> BoardDetector:
    """加载默认 YOLOE 检测器（自动通过 weights.find() 定位权重）。"""
    from weights import find as find_weights
    return BoardDetector(weights=find_weights(weights), device=device, verbose=False)


# ---------------------------------------------------------------- 命令行


def _iter_images(paths: Iterable[str]) -> list[Path]:
    out: list[Path] = []
    exts = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}
    for p in paths:
        q = Path(p)
        if q.is_dir():
            out += sorted(f for f in q.iterdir() if f.suffix.lower() in exts)
        elif q.exists():
            out.append(q)
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="YOLOE-26 零样本检测黑板 / 白板 / 幕布 / 老师",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="  python steps/01_wholeboard_capture/detect_board.py data/frames/\n"
               "  python steps/01_wholeboard_capture/detect_board.py 帧.jpg --json out.json",
    )
    ap.add_argument("images", nargs="+", help="图片路径或目录")
    ap.add_argument("--weights", default=None,
                    help="YOLOE 权重路径（默认自动找仓库根 / yolo26/）")
    ap.add_argument("--conf", type=float, default=0.25, help="置信度阈值（默认 0.25）")
    ap.add_argument("--imgsz", type=int, default=640,
                    help="推理分辨率（默认 640；实测调大没好处，见类文档）")
    ap.add_argument("--device", default=None, help="cuda / cpu（默认自动）")
    ap.add_argument(
        "--classes", default=None,
        help="自定义类别，逗号分隔（默认 %s）" % ",".join(DEFAULT_CLASSES),
    )
    ap.add_argument("--json", default=None, help="把结果写到 JSON 文件")
    ap.add_argument("--crop", default=None, help="把最优板裁出存到这个目录")
    ap.add_argument("--quiet", action="store_true")
    args = ap.parse_args(argv)

    files = _iter_images(args.images)
    if not files:
        print("没有找到图片", file=sys.stderr)
        return 1

    classes = args.classes.split(",") if args.classes else None
    det = BoardDetector(weights=find_weights(args.weights), classes=classes,
                        device=args.device, conf=args.conf, imgsz=args.imgsz)

    all_out: dict[str, Any] = {}
    crop_dir = Path(args.crop) if args.crop else None
    if crop_dir:
        crop_dir.mkdir(parents=True, exist_ok=True)

    try:
        import cv2

        img_cache = None
        for f in files:
            boards = det.detect(str(f))
            all_out[str(f)] = [b.to_dict() for b in boards]
            # 从已经检测好的列表里挑，不要再调 best_board()（那会重跑一遍推理）
            best = det.pick_best(boards)

            # ⚠️ --quiet 只该关掉打印，绝不能跳过裁剪。
            # （之前 continue 放在裁剪之前，导致 --quiet 时一张图都不导出。）
            if crop_dir and best is not None:
                img_cache = cv2.imread(str(f))
                if img_cache is not None:
                    cv2.imwrite(str(crop_dir / ("%s_board.png" % f.stem)),
                                best.crop(img_cache))

            if args.quiet:
                continue

            print("=" * 60)
            print("文件: %s" % f.name)
            if not boards:
                print("  （未检出任何目标）")
                continue
            for b in boards:
                flag = ""
                if b.is_board:
                    flag = "  ✅ 干净" if b.is_clean else \
                           "  ⚠️ 遮挡 %.1f%%" % (b.occlusion * 100)
                print("  %-18s conf %.3f  框 [%.0f,%.0f,%.0f,%.0f]%s"
                      % (b.label, b.conf, *b.bbox, flag))

            if best:
                print("  → 送去 OCR 的板: %s (遮挡 %.1f%%, 面积 %d)"
                      % (best.label, best.occlusion * 100, best.area))
    finally:
        det.unload()

    if args.json:
        Path(args.json).write_text(
            json.dumps(all_out, ensure_ascii=False, indent=2), encoding="utf-8")
        print("\n结果已写入 %s" % args.json)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
