"""阶段 ①-2：1 fps 粗扫特征提取、ffmpeg 预缩放管道、批量人形检测与 scan.npz 缓存。"""
from __future__ import annotations

import json
from collections import deque
import os
import sys
import threading
import queue
from concurrent.futures import Future, ThreadPoolExecutor
from pathlib import Path
from time import perf_counter

import cv2
import numpy as np

from calibrate import _is_sidebar_ppt_frame
from scan_config import EDGE_SEGS, GRID, INK_THR, OCC_OPEN, SCAN_SCHEMA, TOPHAT_K, WS

# ───────────────────────────────────────────────────────────── 2. 粗扫
class _GpuBatches:
    """单个推理线程合并多路解码的小批量请求，各路按原帧序取结果。"""

    def __init__(self, detector, lock, size):
        self.detector, self.lock = detector, lock
        self.size = size
        # 每路最多两批在途，避免缓存整段视频。短尾也须及时返回，不能等满批。
        self.depth = 2 * size
        self.queue = queue.SimpleQueue()
        self.thread = threading.Thread(target=self._run, name="board-gpu-batches")
        self.thread.start()

    def submit(self, frame):
        future = Future()
        self.queue.put((frame, future))
        return future

    def _run(self):
        while True:
            item = self.queue.get()
            if item is None:
                return
            batch = [item]
            closing = False
            while len(batch) < self.size:
                try:
                    item = self.queue.get(timeout=.003)
                except queue.Empty:
                    break
                if item is None:
                    closing = True
                    break
                batch.append(item)
            frames, futures = zip(*batch)
            try:
                with self.lock:
                    masks = self.detector.detect_person_masks_batch(list(frames), batch_size=len(frames))
                if len(masks) != len(frames):
                    raise RuntimeError("遮挡掩码与输入帧数不符")
            except Exception as exc:
                for f in futures:
                    f.set_exception(exc)
            else:
                for f, mask in zip(futures, masks):
                    f.set_result(mask)
            if closing:
                return

    def close(self):
        self.queue.put(None)
        self.thread.join()


def _sidebar_present(gray: np.ndarray) -> bool:
    """扫描只需要分栏与否。边界或候选判断有歧义时使用校准的逐列判定。"""
    w = gray.shape[1]
    if w != 960 or gray.dtype != np.uint8:
        return _is_sidebar_ppt_frame(gray)[0]
    # 列均值沿用原 float32 值。用 float64 前缀和估算各候选，右侧最多 384 列，
    # float32 逐项求和的最大均值误差 < 255 * 385 * 2**-24 / (1 - 385 * 2**-24)
    # 即 0.006，左 5 列误差 < 0.0001。用 0.02 覆盖两侧误差和除法舍入。
    col = gray.mean(axis=0).astype(np.float32)
    prefix = np.empty(w + 1, np.float64)
    prefix[0] = 0
    np.cumsum(col, dtype=np.float64, out=prefix[1:])
    x = np.arange(int(w * .60), int(w * .85))
    left = (prefix[x] - prefix[x - 5]) / 5
    right = (prefix[-1] - prefix[x]) / (w - x)
    drop = left - right
    best = drop.max()
    margin = .02
    if best < 70 - margin:
        return False
    # 原计算的最优位置必在此集合中。并列候选跨过亮度阈值时仍按原顺序选。
    possible = right[drop >= best - 2 * margin]
    if np.all(possible > 120 + margin):
        return False
    if best > 70 + margin and np.all(possible < 120 - margin):
        return True
    return _is_sidebar_ppt_frame(gray)[0]


class Feat:
    """一帧的粗扫特征提取器（无状态，可多线程）。"""

    def __init__(self, cal: dict, det=None):
        self.det = det
        self.accelerator = None
        self._lock = threading.Lock()
        self.ppt_layout = cal.get("ppt_layout")
        W, H = cal["size"]
        self.s = WS / W
        self.hs = int(round(H * self.s))
        self.med = np.array(cal["med"], np.float32)
        self.mad = np.maximum(np.array(cal["mad"], np.float32), [8, 3, 3])
        # Lab 是三通道 uint8。按原来的浮点严格不等式枚举一次边界，
        # 后续每帧用 inRange，避免创建整帧浮点差值和布尔中间数组。
        levels = np.arange(256, dtype=np.int16)[:, None]
        valid = np.abs(levels - self.med) < self.mad * (3, 3.5, 3.5)
        self.lab_min = tuple(int(x) for x in valid.argmax(axis=0))
        self.lab_max = tuple(int(x) for x in np.where(valid.any(axis=0), 255 - valid[::-1].argmax(axis=0), -1))
        pad = 12                                   # 检测器的框常切掉板的上下沿
        self.rois = [[max(0, int(round(r[0] * self.s))), max(0, int(round(r[1] * self.s)) - pad),
                      min(WS, int(round(r[2] * self.s))), min(self.hs, int(round(r[3] * self.s)) + pad)]
                     for r in cal["rois"]]
        self.gh, self.gw = self.hs // GRID, WS // GRID
        self.k_th = np.ones((TOPHAT_K, TOPHAT_K), np.uint8)
        # 「非板面颜色的大块」= 遮挡物。开运算核要比最粗的粉笔笔画大：data/5 的黄粉笔在
        # 960 宽下 5~8px，9×9 去不掉，整片字被当成遮挡、再被填成底色抹掉
        self.k_occ = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (OCC_OPEN, OCC_OPEN))
        self.k_pad = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (9, 9))

    def masks(self, frame: np.ndarray):
        if frame.shape[0] == self.hs and frame.shape[1] == WS:
            small = frame
        else:
            small = cv2.resize(frame, (WS, self.hs), interpolation=cv2.INTER_AREA)
        lab = cv2.cvtColor(small, cv2.COLOR_BGR2LAB)
        board = cv2.inRange(lab, self.lab_min, self.lab_max) != 0
        g = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
        th = cv2.morphologyEx(g, cv2.MORPH_TOPHAT, self.k_th)
        # 暗笔画 = 底帽：亮底（投影幕/白板）上的深色字。粉笔字是「亮笔画」（tophat），
        # 幻灯片是「暗笔画」（bottom-hat）——两者极性相反，扫描时都存下来，
        # 分页时按这块区域是板书还是幕布选用哪一种。
        bh = cv2.morphologyEx(g, cv2.MORPH_BLACKHAT, self.k_th)
        nb = (~board).astype(np.uint8)
        blob = cv2.morphologyEx(nb, cv2.MORPH_OPEN, self.k_occ)
        return small, board, th > INK_THR, blob > 0, g, bh > INK_THR

    def _is_ppt_frame(self, g: np.ndarray) -> bool:
        """明确属于 PPT 录屏帧（无真人遮挡黑板）时返回 True，用于跳过冗余人形检测。"""
        if self.ppt_layout == "pip" and float((g > 175).mean()) >= 0.40:
            return True
        if self.ppt_layout == "sidebar" and _sidebar_present(g):
            return True
        return False

    def _person_from_detect(self, small: np.ndarray) -> np.ndarray:
        m = np.zeros(small.shape[:2], bool)
        dets = self.det.detect(small)
        for b in dets:
            if b.label == "person" and b.mask is not None:
                m |= b.mask
        return m

    def person(self, small: np.ndarray) -> np.ndarray:
        """检测器给的人形掩码（粗扫分辨率，外扩一圈）。颜色判不出穿得和板一个颜色的人
        （data/5 灰板 + 深灰西装：人被当成「没字的板面」→ 字被挡 = 被擦，提前翻页）。"""
        if self.det is None:
            return np.zeros(small.shape[:2], bool)
        with self._lock:                       # 检测器（GPU）不并发；解码/特征在各线程里
            m = self._person_from_detect(small)
        return cv2.dilate(m.astype(np.uint8), self.k_pad) > 0 if m.any() else m

    def person_batch(self, smalls: list[np.ndarray]) -> list[np.ndarray]:
        """批量获取多帧人形掩码（外扩一圈）；若检测器无批接口则自动回退逐帧 detect()。"""
        if not smalls:
            return []
        if self.det is None:
            return [np.zeros(s.shape[:2], bool) for s in smalls]
        with self._lock:
            if hasattr(self.det, "detect_person_masks_batch"):
                raw_masks = self.det.detect_person_masks_batch(smalls, batch_size=len(smalls))
            else:
                raw_masks = [self._person_from_detect(s) for s in smalls]
        return [
            (cv2.dilate(m.astype(np.uint8), self.k_pad) > 0 if m.any() else m)
            for m in raw_masks
        ]

    def _finalize(self, board: np.ndarray, ink: np.ndarray, blob: np.ndarray,
                  g: np.ndarray, dark: np.ndarray, per_m: np.ndarray, grids=None, *, ppt=None) -> dict:
        blob = blob | per_m
        nb = ~board
        sy = np.abs(cv2.Sobel(g, cv2.CV_16S, 0, 1, ksize=3))
        prof = []
        for x0, y0, x1, y1 in self.rois:
            sub = nb[y0:y1, x0:x1]
            # 横边剖面：每行纵向梯度在各列上的**中位数**。文字的边稀疏 → 0；贯穿全宽的
            # 板边哪怕只是一道暗沿也 > 0（data/2 实测噪声 4~9、板边 ≥ 100）；人挡不到
            # 一半宽度时不受影响。
            # 宽度分 8 段各取中位数，再取第 3 小的：要 ≥6/8 的宽度上都有这条边。人最多挡
            # 两段；老师画的下划线到不了这个跨度（data/2 右下板一条跨半块板的横线曾被当成板边）。
            sub_e = sy[y0:y1, x0:x1]
            sw = sub_e.shape[1] // EDGE_SEGS
            seg = np.median(sub_e[:, :sw * EDGE_SEGS].reshape(sub_e.shape[0], EDGE_SEGS, sw), axis=2)
            edge = np.minimum(np.partition(seg, 2, axis=1)[:, 2] / 2, 255).astype(np.uint8)
            prof.append((sub.mean(1).astype(np.float32), sub.mean(0).astype(np.float32), edge))
        H4, W4 = self.gh * GRID, self.gw * GRID

        def pool(m, index):
            # 二值输入在 4×4 块的计数为 0..16，乘 16 再面积缩小与整数求和等价。
            return cv2.resize(m[:H4, :W4].view(np.uint8) * (GRID * GRID),
                              (self.gw, self.gh), dst=None if grids is None else grids[index],
                              interpolation=cv2.INTER_AREA)

        def pool_mean(m):
            # 用整数和再向下取整，不能直接对灰度做会四舍五入的 INTER_AREA。
            sums = cv2.boxFilter(m[:H4, :W4], cv2.CV_16U, (GRID, GRID),
                                 anchor=(0, 0), normalize=False)
            if grids is not None:
                # 每格只含 GRID² 个 uint8，整数平均值一定在 0..255。
                return np.floor_divide(sums[::GRID, ::GRID], GRID * GRID, out=grids[4], casting="unsafe")
            return (sums[::GRID, ::GRID] // (GRID * GRID)).astype(np.uint8)
        # 墨迹 = 亮的细笔画（话筒等暗的固定物不算）
        # 画中画 PPT 混合课的 med/mad 按绿黑板标定，亮白 PPT 帧会被 ~board 全标成 blob；
        # PPT 录屏帧上不存在真人遮挡，因此暗色文字网格（dark）不能被 ~blob 抹零。
        if ppt is None:
            ppt = self._is_ppt_frame(g)
        dark_eff = dark if ppt else (dark & ~blob)
        gmean = [float(g[y0:y1, x0:x1].mean()) for x0, y0, x1, y1 in self.rois]
        return {"prof": prof, "ink": pool(ink & ~blob, 0), "dark": pool(dark_eff, 1),
                "occ": pool(blob, 2), "nb": pool(nb, 3), "gmean": gmean, "gray": pool_mean(g)}

    def __call__(self, frame: np.ndarray) -> dict:
        small, board, ink, blob, g, dark = self.masks(frame)
        skip_ppt = os.environ.get("BOARDSCAN_SKIP_PPT_PERSON", "1") != "0"
        ppt = self._is_ppt_frame(g)
        if skip_ppt and ppt:
            per_m = np.zeros(small.shape[:2], bool)
        else:
            per_m = self.person(small)
        return self._finalize(board, ink, blob, g, dark, per_m, ppt=ppt)

    def process_batch(self, frames: list[np.ndarray], prev_state: dict) -> list[dict]:
        """批量提取特征 + 批量人形检测（自动跳过 PPT 帧与相邻静止帧的冗余 YOLO 推理）。"""
        if not frames:
            return []
        return self.finish_batch(self.prepare_batch(frames, prev_state), prev_state)

    def prepare_batch(self, frames, prev_state):
        """按时间顺序判断哪些帧需要检测，允许后续批次提前提交推理。"""
        skip_ppt = os.environ.get("BOARDSCAN_SKIP_PPT_PERSON", "1") != "0"
        try:
            static_thr = float(os.environ.get("BOARDSCAN_STATIC_THR", "1.5"))
        except ValueError:
            static_thr = 1.5

        bases = [self.masks(fr) for fr in frames]
        ppt = [self._is_ppt_frame(base[4]) for base in bases]
        n = len(bases)
        kinds: list[str] = ["zero"] * n
        need_idx: list[int] = []

        if self.det is not None:
            ref_g = prev_state.get("g")
            streak = int(prev_state.get("streak", 0))
            for i, (_small, _board, _ink, _blob, g, _dark) in enumerate(bases):
                if skip_ppt and ppt[i]:
                    kinds[i] = "zero"
                    ref_g = None
                    streak = 0
                elif (
                    static_thr > 0.0
                    and ref_g is not None
                    and streak < 5
                    and float(cv2.absdiff(g, ref_g).mean()) < static_thr
                ):
                    kinds[i] = "reuse"
                    streak += 1
                else:
                    kinds[i] = "detect"
                    need_idx.append(i)
                    ref_g = g
                    streak = 0
            prev_state["g"] = ref_g
            prev_state["streak"] = streak

        smalls = [bases[i][0] for i in need_idx]
        engine = self.accelerator
        pending = [engine.submit(fr) for fr in smalls] if engine is not None else []
        return bases, kinds, smalls, pending, ppt

    def finish_batch(self, batch, prev_state):
        """即使推理乱序完成，掩码复用和写入特征也必须保持原帧序。"""
        bases, kinds, smalls, pending, ppt = batch
        if pending:
            try:
                det_masks = []
                for future in pending:
                    m = future.result()
                    det_masks.append(cv2.dilate(m.astype(np.uint8), self.k_pad) > 0 if m.any() else m)
            except Exception as exc:
                self.accelerator = None
                print(f"[粗扫] 批处理加速失败，回退原模型：{exc}", flush=True)
                det_masks = self.person_batch(smalls)
        else:
            det_masks = self.person_batch(smalls) if smalls else []
        det_iter = iter(det_masks)
        last_mask = prev_state.get("mask")
        out: list[dict] = []
        # Windows 上数万块小网格在跨线程集中释放时可能耗时十几秒。
        # 每个批次独立持有一块连续内存，后续批次不能覆盖前面帧的特征。
        arena = (np.empty((len(bases), 5, self.gh, self.gw), np.uint8)
                 if os.name == "nt" and isinstance(self.accelerator, _GpuBatches) else None)
        for i, (small, board, ink, blob, g, dark) in enumerate(bases):
            if kinds[i] == "zero":
                per_m = np.zeros(small.shape[:2], bool)
                last_mask = None
            elif kinds[i] == "reuse" and last_mask is not None:
                per_m = last_mask
            else:
                per_m = next(det_iter)
                last_mask = per_m
            out.append(self._finalize(board, ink, blob, g, dark, per_m,
                                      None if arena is None else arena[i], ppt=ppt[i]))
        prev_state["mask"] = last_mask
        return out


def _faster_mac_decoder(cmd, frame_bytes, sample_s):
    """同一片段、同一缩放和色彩转换，只有逐字节一致且更快才走 VideoToolbox。"""
    import subprocess
    import time
    accelerated = cmd[:4] + ["-xerror", "-hwaccel", "videotoolbox"] + cmd[4:]
    # 两条命令均从原分段起点解码，保留原采样时钟；只取少量帧用于对照。
    def bench(args):
        probe = args.copy()
        probe[probe.index("-t") + 1] = str(8 * sample_s)
        start = time.monotonic()
        result = subprocess.run(probe, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                check=True, timeout=6)
        return result.stdout, time.monotonic() - start

    try:
        hw, elapsed = bench(accelerated)
        if len(hw) != 8 * frame_bytes:
            return cmd
        sw, baseline = bench(cmd)
        if hw == sw and elapsed < .95 * baseline:
            print(f"[粗扫] VideoToolbox 校验 8 帧一致，耗时 {elapsed:.2f}s / 软件 {baseline:.2f}s",
                  flush=True)
            return accelerated
    except (OSError, subprocess.SubprocessError):
        pass
    return cmd


def _ffmpeg_decode_segment(video: str, t0: float, t1: float, sample_s: float,
                           w: int, h: int, feat, *, batch_size: int = 16, progress=None) -> list[tuple[float, dict]] | None:
    """用 ffmpeg 管道按 1/sample_s fps 预缩放到 (w, h) 解码一段视频并批量提取特征。"""
    import shutil
    if os.environ.get("BOARDSCAN_USE_FFMPEG", "1") == "0" or not shutil.which("ffmpeg"):
        return None
    dur = max(0.0, t1 - t0)
    if dur <= 0.0:
        return []
    fps_expr = f"1/{sample_s}" if sample_s != 1.0 else "1"
    thr_env = os.environ.get("FFMPEG_THREADS", "").strip()
    thr = int(thr_env) if (thr_env.isdigit() and int(thr_env) > 0) else 2
    cmd = [
        "ffmpeg", "-hide_banner", "-loglevel", "error",
        "-threads", str(thr),
        "-ss", f"{t0:.3f}", "-t", f"{dur:.3f}", "-i", str(video),
        "-vf", f"fps={fps_expr},scale={w}:{h}",
        "-threads", str(thr),
        "-f", "rawvideo", "-pix_fmt", "bgr24", "-",
    ]
    frame_bytes = int(w) * int(h) * 3
    software = cmd
    if os.environ.get("BOARDSCAN_NVDEC") == "1":
        # 在显存中先按原时钟抽帧，仅将入选帧传回内存。CPU 缩放、颜色和特征算法不变。
        cmd = software[:4] + ["-hwaccel", "cuda", "-hwaccel_output_format", "cuda"] + software[4:]
        cmd[cmd.index("-vf")+1] = f"fps={fps_expr},hwdownload,format=nv12,scale={w}:{h}"
    elif (sys.platform == "darwin" and os.getenv("JIXUE_MAC_PREFETCH") == "1"
            and dur >= 300 and 0.1 <= sample_s <= 2):
        cmd = _faster_mac_decoder(cmd, frame_bytes, sample_s)
    rows = _read_segment(cmd, frame_bytes, w, h, t0, sample_s, feat, batch_size, progress)
    if cmd is software:
        return rows
    if rows is not None and len(rows) >= int(dur / sample_s) - 1:
        return rows
    # 硬件解码可能遇到不支持的位深、切换分辨率或提前退出。重新开管道并清空跨帧状态，
    # 保留 fps 滤镜的采样时钟，软件管道也失败才走较慢的 OpenCV 回退。
    print("[粗扫] 硬件解码中断或帧数不足，使用软件解码同一片段", flush=True)
    return _read_segment(software, frame_bytes, w, h, t0, sample_s, feat, batch_size, progress)


def _read_segment(cmd, frame_bytes, w, h, t0, sample_s, feat, batch_size, progress):
    import subprocess
    bs = max(1, int(batch_size))
    out: list[tuple[float, dict]] = []
    prev_state: dict = {}
    ts_buf: list[float] = []
    fr_buf: list[np.ndarray] = []

    queued = deque()

    def _collect():
        times, batch = queued.popleft()
        out.extend(zip(times, feat.finish_batch(batch, prev_state)))
        if progress:
            progress(len(out))

    def _flush():
        if not fr_buf:
            return
        engine = getattr(feat, "accelerator", None)
        if engine is not None:
            queued.append((ts_buf.copy(), feat.prepare_batch(fr_buf, prev_state)))
            if len(queued) * bs >= engine.depth:
                _collect()
        else:
            while queued:
                _collect()
            feats = feat.process_batch(fr_buf, prev_state) if hasattr(feat, "process_batch") else [feat(f) for f in fr_buf]
            out.extend(zip(ts_buf, feats))
            if progress:
                progress(len(out))
        ts_buf.clear()
        fr_buf.clear()

    proc = None
    try:
        proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
        idx = 0
        assert proc.stdout is not None
        if ((os.getenv("JIXUE_MAC_PREFETCH") == "1" and sys.platform == "darwin")
                or ("-hwaccel_output_format" in cmd and bs * frame_bytes <= 32 * 1024**2)):
            # 只预读下一批，保持单个推理线程、原批大小、原时间戳和跨批状态。
            with ThreadPoolExecutor(max_workers=1) as reader:
                pending = reader.submit(proc.stdout.read, frame_bytes * bs)
                while True:
                    buf = pending.result()
                    count = len(buf) // frame_bytes
                    if not count:
                        break
                    pending = reader.submit(proc.stdout.read, frame_bytes * bs)
                    fr_buf.extend(np.frombuffer(buf, dtype=np.uint8, count=count * frame_bytes)
                                  .reshape(count, h, w, 3))
                    ts_buf.extend(t0 + j * sample_s for j in range(idx, idx + count))
                    idx += count
                    _flush()
        else:
            while True:
                buf = proc.stdout.read(frame_bytes)
                if len(buf) < frame_bytes:
                    break
                fr = np.frombuffer(buf, dtype=np.uint8).reshape((h, w, 3))
                ts_buf.append(t0 + idx * sample_s)
                fr_buf.append(fr)
                idx += 1
                if len(fr_buf) >= bs:
                    _flush()
        _flush()
        while queued:
            _collect()
        rc = proc.wait()
        if rc != 0 or not out:
            return None
        return out
    except Exception:  # noqa: BLE001
        return None
    finally:
        if proc is not None:
            if proc.poll() is None:
                proc.kill()
                proc.wait()
            if proc.stdout:
                proc.stdout.close()


def _resolve_batch_size(det=None) -> int:
    """解析人形检测批大小：显式环境变量优先；否则 CUDA 用 16，CPU 用 4 以避免内存翻倍与线程争用。"""
    raw = os.environ.get("BOARDSCAN_BATCH_SIZE")
    if raw is not None and raw.strip():
        try:
            return max(1, int(raw))
        except ValueError:
            pass
    dev = getattr(det, "device", None)
    if dev is not None and str(dev).lower().startswith("cpu"):
        return 4
    try:
        import torch  # noqa: PLC0415
        if torch.cuda.is_available():
            return 16
    except Exception:  # noqa: BLE001
        pass
    return 4


def scan(video: str, cal: dict, sample_s: float = 1.0, workers: int = 4, det=None, *, progress=None) -> dict:
    """分段并行解码，每 sample_s 秒取一帧算特征。返回按时间排序的数组。"""
    fps, n = cal["fps"], cal["n_frames"]
    step = max(1, int(round(sample_s * fps)))
    n_samp = n // step
    feat = Feat(cal, det)
    bounds = [(n_samp * k) // workers for k in range(workers)] + [n_samp]
    warm = int(round(2.0 * fps))
    size = cal.get("size")
    cal_w = int(cal.get("w") or (size[0] if size else 0))
    cal_h = int(cal.get("h") or (size[1] if size else 0))
    use_ffmpeg = bool(os.environ.get("BOARDSCAN_USE_FFMPEG", "1") != "0" and cal_w > 0 and cal_h > 0)
    batch_size = _resolve_batch_size(det)

    counts = [0] * workers
    count_lock = threading.Lock()
    last_report = None
    if progress:
        progress(0, n_samp)

    def work(k: int):
        def report(count):
            nonlocal last_report
            # 解码回退时同一段从头读，不能重复累计。
            with count_lock:
                counts[k] = max(counts[k], min(count, j1 - j0))
                start = perf_counter()
                progress(sum(counts), n_samp)
                last_report = start, perf_counter()

        j0, j1 = bounds[k], bounds[k + 1]
        if use_ffmpeg and j1 > j0:
            t0_seg = (j0 * step) / fps
            t1_seg = (j1 * step) / fps
            # 直接在 ffmpeg 管道内缩放到粗扫尺寸 (WS, feat.hs)，省去 4× 管道拷贝与 Python resize
            ff_rows = _ffmpeg_decode_segment(
                video, t0_seg, t1_seg, sample_s, WS, int(feat.hs), feat,
                batch_size=batch_size, **({"progress": report} if progress else {}))
            if ff_rows is not None:
                return ff_rows
        cap = cv2.VideoCapture(video)
        idx = max(0, j0 * step - warm)
        if idx:
            cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        out: list[tuple[float, dict]] = []
        prev_state: dict = {}
        ts_buf: list[float] = []
        fr_buf: list[np.ndarray] = []

        def _flush_cv():
            if not fr_buf:
                return
            for ts_val, fv in zip(ts_buf, feat.process_batch(fr_buf, prev_state)):
                out.append((ts_val, fv))
            if progress:
                report(len(out))
            ts_buf.clear()
            fr_buf.clear()

        while True:
            j, r = divmod(idx, step)
            if j >= j1:
                break
            if r or j < j0:
                if not cap.grab():
                    break
                idx += 1
                continue
            ok, fr = cap.read()
            if not ok:
                break
            ts_buf.append(idx / fps)
            fr_buf.append(fr)
            if len(fr_buf) >= batch_size:
                _flush_cv()
            idx += 1
        _flush_cv()
        cap.release()
        return out

    engine = None
    if (os.getenv("BOARDSCAN_GPU_BATCH") == "1" and workers > 1 and batch_size > 1
            and hasattr(det, "detect_person_masks_batch")
            and str(getattr(getattr(det, "model", None), "device", "")).startswith("cuda")):
        engine = _GpuBatches(det, feat._lock, batch_size)
        feat.accelerator = engine
        print(f"[粗扫] CUDA 跨片段合批 · 上限 {batch_size} 帧", flush=True)
    elif (det is not None and os.environ.get("L2T_CPU_ONLY") == "1"
            and os.environ.get("BOARDSCAN_OPENVINO", "1") != "0"):
        try:
            from cpu_scan import CpuScan
            engine = CpuScan(det, (feat.hs, WS, 3), workers)
            feat.accelerator = engine
            print(f"[粗扫] OpenVINO CPU FP32 · {engine.size} 路推理", flush=True)
        except Exception as exc:
            print(f"[粗扫] 使用 PyTorch CPU：{exc}", flush=True)
    try:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            parts = list(pool.map(work, range(workers)))
    finally:
        joined = perf_counter()
        if engine is not None:
            engine.close()
    closed = perf_counter()
    rows = [x for p in parts for x in p]
    T = np.array([t for t, _ in rows], np.float32)
    result = {
        "t": T,
        "ink": np.stack([f["ink"] for _, f in rows]),
        "dark": np.stack([f["dark"] for _, f in rows]),
        "gmean": np.stack([np.array(f["gmean"], np.float32) for _, f in rows]),
        "gray": np.stack([f["gray"] for _, f in rows]),
        "occ": np.stack([f["occ"] for _, f in rows]),
        "nb": np.stack([f["nb"] for _, f in rows]),
        "rowp": [np.stack([f["prof"][i][0] for _, f in rows]) for i in range(len(feat.rois))],
        "colp": [np.stack([f["prof"][i][1] for _, f in rows]) for i in range(len(feat.rois))],
        "edge": [np.stack([f["prof"][i][2] for _, f in rows]) for i in range(len(feat.rois))],
    }
    if last_report:
        # 单独计入逐帧字典及其数组的析构，避免把这段时间误判为缓存写盘。
        merged = perf_counter()
        del parts, rows
        start, reported = last_report
        print(f"[粗扫收尾] 末次进度回调 {reported-start:.3f}s，分段结束 {joined-reported:.3f}s，"
              f"引擎关闭 {closed-joined:.3f}s，合并 {merged-closed:.3f}s，"
              f"释放 {perf_counter()-merged:.3f}s", flush=True)
    return result


def save_scan(path: Path, cal: dict, sc: dict) -> None:
    d = {"t": sc["t"], "ink": sc["ink"], "dark": sc["dark"], "gmean": sc["gmean"],
         "gray": sc["gray"], "occ": sc["occ"], "nb": sc["nb"], "schema": np.int32(SCAN_SCHEMA)}
    for i, (r, c, sp) in enumerate(zip(sc["rowp"], sc["colp"], sc["edge"])):
        d[f"rowp{i}"], d[f"colp{i}"], d[f"edge{i}"] = r, c, sp
    # 仍是标准 NPZ。大数组按块写入，避免在低内存设备上复制整个扫描结果。
    import tempfile
    import zipfile
    path = Path(path)
    with tempfile.NamedTemporaryFile(dir=path.parent, suffix=".npz", delete=False) as tmp:
        pending = Path(tmp.name)
    try:
        with zipfile.ZipFile(pending, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for key, value in {"cal": json.dumps(cal), **d}.items():
                with archive.open(key + ".npy", "w", force_zip64=True) as stream:
                    np.lib.format.write_array(stream, np.asanyarray(value), allow_pickle=False)
        pending.replace(path)
    finally:
        pending.unlink(missing_ok=True)


def load_scan(path: Path) -> tuple[dict, dict]:
    with np.load(path, allow_pickle=False) as z:
        return _decode_scan(z)


def _decode_scan(z):
    cal = json.loads(str(z["cal"]))
    k = len(cal["rois"])
    if int(z["schema"]) not in (2, SCAN_SCHEMA):
        raise ValueError("scan.npz 格式太旧，请重新粗扫")
    return cal, {"t": z["t"], "ink": z["ink"], "dark": z["dark"], "gmean": z["gmean"],
                 "gray": (z["gray"] if "gray" in z else None), "occ": z["occ"], "nb": z["nb"],
                 "rowp": [z[f"rowp{i}"] for i in range(k)],
                 "colp": [z[f"colp{i}"] for i in range(k)],
                 "edge": [z[f"edge{i}"] for i in range(k)]}

