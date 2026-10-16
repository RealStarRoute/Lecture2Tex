"""board_lines_batch.py —— 整片批量切割：把整个视频里出现过的板书行全部切出来。

═══════════════════════════════════════════════════════════════════════
为什么需要这个文件
═══════════════════════════════════════════════════════════════════════
`board_timeline.py` 每跑一次只产出**一个内容状态**：它把全片帧累积成一张图，
DBNet 跑在「全片中值底板」上——而中值只反映**多数时间存在**的那个状态。
实测 data/4/4.mp4 全片只剩 3 行，但视频里黑板被写过、擦过、重写过多次，
大部分内容都不在那 3 行里。

队友的完整设计里，这一步是 `m3_boards.py` 产出**多张候选板图**
（`board_XX_candK.png`），再由 `m3_lines.py` 的 ⑦⑧⑨ 做跨照片去重、选优、
书写顺序。本文件当初就是在他**还没提交** `m3_boards.py` 时补上这一环的。

⚠️ 2026-10 补记：他后来补交了 `m3_boards.py`，接进主链路实测过，**结论是不适用**，
所以又退回本文件。原因**不是**他写得差，而是他那条链的四个环节都建立在同一个前提上：

    「整段视频里板面不动，内容是基本不变的一个状态」

`m3_boards.py` 自己的 docstring 就写明了「不划分板面稳定段（A1）——现在假定整段视频里
板面不动」。一块写了 34 分钟、写了擦擦了写的黑板不满足这个前提，于是：

  ① 候选照片按画质取前 K 张 → 画质最好的帧天然相邻 → 400s 的段只覆盖约 12s（3%）
  ② first_seen 是「本次输入内第一次变动」→ 分段后变成段内相对 → t_first 错，
     而 build_tex 正是拿 t_first 决定「这几行板书配哪段讲解」→ 板书与讲稿配错
  ③ 行带量化把全部候选的框叠在一张掩模上 → 板面竖着只塞得下约 10 条带 →
     不同时刻的内容互相挤占（实测 115 框 → 10 行）
  ④ 裁剪像素**一律取自唯一那张 board_clean.png** → 不在这帧上的内容裁出空白图
     （①②③ 都是这一条的上游表现）

四处诊断都做过实测、都写进了 git 提交（43d5d02 / 2c00719，以及存档的
`yolo26/reference/m3_boards.py` / `m3_lines.py` 的改动记录）。
这段分析对新版方案的写作有用，不要在文档里丢掉。

所以本文件继续用「**按时间分块 → 每块跑一遍链路 → 跨块去重 → 按书写顺序编号**」
这条更粗但匹配真实问题的路子。

═══════════════════════════════════════════════════════════════════════
流程
═══════════════════════════════════════════════════════════════════════
  ① 把视频按 --chunk 秒分块（块间不重叠；已完成的块会跳过，可断点续跑）
  ② 每块调一次 `board_timeline.py`（**复用已经验证过的代码路径，不重写算法**）
     -> 得到该块的若干行图 + bbox_native + t_picked
  ③ **跨块去重**（队友 m3_lines.py 第 ⑦ 步的两级判据）
     几何键：板本地像素框 IoU  >= --iou
     视觉键：48x48 灰度 NCC     >= --ncc
     两个都过才算重复。同一条内容保留**质量分最高**的那份
     （质量分 = 清晰度 × (1 - 洞占比)，队友第 ⑧ 步）
  ④ **书写顺序**（队友第 ⑨ 步）：t_first 取自「该行框内像素最早出现的时间」
     在中值附近取样；按 t_first 排序后编号
  ⑤ 存 `line_0001.png` …（编号即书写顺序）+ `lines.json`

用法：
    python steps/01_wholeboard_capture/board_lines_batch.py data/4/4.mp4 --outdir data/4
    python steps/01_wholeboard_capture/board_lines_batch.py data/4/4.mp4 --outdir data/4 \\
        --chunk 50 --frames 30
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent      # steps/01_wholeboard_capture
SRC = HERE                                  # board_timeline.py 与本文件同目录

sys.path.insert(0, str(HERE))
from weights import find as find_weights  # noqa: E402  权重定位，见 weights.py
from pyenv import pick_paddle_python      # noqa: E402  DBNet 解释器定位，见 pyenv.py
from video_sampling import sampled_frames  # noqa: E402


# ═══════════════════════════════════════════════════════════════════════════
# 跨块去重的两个键（队友 m3_lines.py 第 ⑦ 步）
# ═══════════════════════════════════════════════════════════════════════════
def bbox_iou(a, b) -> float:
    ix1, iy1 = max(a[0], b[0]), max(a[1], b[1])
    ix2, iy2 = min(a[2], b[2]), min(a[3], b[3])
    iw, ih = max(0, ix2 - ix1), max(0, iy2 - iy1)
    inter = iw * ih
    if inter == 0:
        return 0.0
    aa = (a[2] - a[0]) * (a[3] - a[1])
    bb = (b[2] - b[0]) * (b[3] - b[1])
    return inter / float(aa + bb - inter)


def visual_key(bgr: np.ndarray, n: int = 48) -> np.ndarray:
    """48x48 灰度归一化图，用于确认「几何上重叠的两份是不是同一内容」。

    为什么要两级：几何键会把「同一位置但不同时刻写的不同内容」判成重复
    （老师在同一行位置擦掉重写），所以必须再用视觉键确认一次。
    """
    g = cv2.cvtColor(cv2.resize(bgr, (n, n), interpolation=cv2.INTER_AREA),
                     cv2.COLOR_BGR2GRAY).astype(np.float32)
    g -= g.mean()
    s = float(g.std())
    return g / s if s > 1e-6 else g


def ncc(a: np.ndarray, b: np.ndarray) -> float:
    """归一化互相关（两个 key 都已零均值、单位方差时就是逐元素均值）。"""
    return float((a * b).mean())


def quality_score(bgr: np.ndarray) -> float:
    """质量分 = 清晰度 × (1 - 洞占比)（队友第 ⑧ 步）。

    洞占比：行图里「被掩码清零」的像素比例——它同时反映遮挡与残缺。
    """
    g = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    sharp = float(cv2.Laplacian(g, cv2.CV_64F).var())
    hole = float((g == 0).mean())
    return sharp * (1.0 - hole)


# ═══════════════════════════════════════════════════════════════════════════
# t_first：该行内容最早出现的时间（队友第 ⑨ 步的书写顺序依据）
# ═══════════════════════════════════════════════════════════════════════════
def _norm_patch(bgr: np.ndarray, n: int = 32) -> np.ndarray:
    """把一小块图归一化成零均值单位方差的 n×n 灰度，用于互相关。"""
    g = cv2.cvtColor(cv2.resize(bgr, (n, n), interpolation=cv2.INTER_AREA),
                     cv2.COLOR_BGR2GRAY).astype(np.float32)
    g -= g.mean()
    s = float(g.std())
    return g / s if s > 1e-6 else g


def first_appearance(video: Path, crops: list[np.ndarray],
                     boxes: list[list[int]], fps: float,
                     thresh: float = 0.45, verbose: bool = True):
    """扫一遍视频，为每个行框找「**这一行内容**最早出现的时刻」。

    ⚠️ 我第一版用的是「框内粉笔占比达到自身峰值的 50%」——**这个是错的**：
    视频开头黑板上本来就有旧内容，于是任何位置都判成"一开始就有"，
    23 行里 17 行都成了 t_first=0s。

    正确做法是**内容匹配**：拿该行自己的图（32x32 归一化灰度）去和每一时刻
    框内的图做互相关，第一次超过阈值才算"这一行出现了"。
    这样量的是"**这行字**在不在"，而不是"这个位置有没有粉笔"。
    """
    keys = [_norm_patch(c) for c in crops]
    cap = cv2.VideoCapture(str(video))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    vfps = float(cap.get(cv2.CAP_PROP_FPS))
    if not np.isfinite(vfps) or vfps <= 0:
        cap.release()
        raise ValueError(f"视频帧率无效，无法按真实时间扫描: {video} (fps={vfps})")
    dur = total / vfps if vfps > 0 else 0.0
    n = max(2, int(dur * fps))
    ts = np.linspace(0, max(0.0, dur - 1.0 / max(vfps, 1)), n)

    out: list[float | None] = [None] * len(boxes)
    n_done = 0
    for t, ok, fr in sampled_frames(cap, ts, vfps):
        if n_done >= len(boxes):
            break
        if not ok or fr is None:
            continue
        H, W = fr.shape[:2]
        for bi, (x1, y1, x2, y2) in enumerate(boxes):
            if out[bi] is not None:
                continue
            x1c, y1c = max(0, x1), max(0, y1)
            x2c, y2c = min(W, x2), min(H, y2)
            if x2c - x1c < 6 or y2c - y1c < 6:
                continue
            score = float((_norm_patch(fr[y1c:y2c, x1c:x2c]) * keys[bi]).mean())
            if score >= thresh:
                out[bi] = float(t)
                n_done += 1
    cap.release()
    if verbose:
        found = sum(1 for v in out if v is not None)
        print(f"  t_first 内容匹配：{len(ts)} 个时刻 × {len(boxes)} 行，"
              f"命中 {found}/{len(boxes)}（阈值 NCC>={thresh}）")
    return out


# ═══════════════════════════════════════════════════════════════════════════
# 主流程
# ═══════════════════════════════════════════════════════════════════════════
def video_duration(video: Path) -> float:
    cap = cv2.VideoCapture(str(video))
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    cap.release()
    return total / fps if np.isfinite(fps) and fps > 0 else 0.0


def _scan_warnings(text: str) -> list[str]:
    """从内层输出里捞出降级/警告行（去重）。"""
    raw = [ln.strip() for ln in (text or "").splitlines()
           if ("[警告]" in ln or "[错误]" in ln or "回退" in ln or "失败" in ln)]
    return list(dict.fromkeys(raw))


def _print_warnings(warn: list[str], prefix: str = "      ") -> None:
    if not warn:
        return
    print("%s⚠️ 内层有 %d 条降级/警告（可能影响行框质量）：" % (prefix, len(warn)))
    for w in warn[:5]:
        print("%s   %s" % (prefix, w[:110]))
    if len(warn) > 5:
        print("%s   …还有 %d 条" % (prefix, len(warn) - 5))


def _load_rows(outdir: Path, t0: float, t1: float) -> list[dict]:
    """读一个块目录里的 lines/lines.json，转成跨块去重用的行字典。"""
    lines_json = outdir / "lines" / "lines.json"
    if not lines_json.exists():
        return []
    rows = json.loads(lines_json.read_text(encoding="utf-8"))
    out = []
    for r in rows:
        p = outdir / r["crop"]
        if not p.exists():
            continue
        fused = outdir / r["crop_fused"] if r.get("crop_fused") else None
        out.append({"src": str(p), "bbox_native": r["bbox_native"],
                    "fused_src": str(fused) if fused and fused.exists() else None,
                    "t_picked": r["t_picked"], "sharpness": r["sharpness"],
                    "chunk": [t0, t1]})
    return out


def run_chunks(video: Path, specs: list[dict], extra: list[str]
               ) -> dict[int, dict]:
    """**一个子进程**跑完所有需要重跑的块。

    specs: [{"t0":..,"t1":..,"outdir":Path}, ...]，索引即返回值里的键。

    为什么要合并：`board_timeline.py` 每起一次都要读 YOLOE 权重、用 MobileCLIP
    编码类名（`set_classes` 实测 6.6 秒）、再起一次 DBNet 子进程。
    42 块的整片切割如果逐块起进程，这套开销就要付 42 遍。
    合并成一个进程 + 进程内模型缓存后，实测三块省 20%。

    返回 {索引: {"rows": [...], "warn": [...], "err": str|None}}
    """
    if not specs:
        return {}
    cl = Path(tempfile.mkdtemp(prefix="bl_chunks_")) / "chunks.json"
    cl.write_text(json.dumps(
        [{"start": s["t0"], "end": s["t1"], "frames": s["frames"],
          "outdir": str(s["outdir"])}
         for s in specs], ensure_ascii=False), encoding="utf-8")

    cmd = [sys.executable, str(SRC / "board_timeline.py"), str(video),
           "--chunk-list", str(cl)]
    cmd += extra
    proc = subprocess.run(cmd, capture_output=True, text=True)

    # 内层每块前后打 @@CHUNK_BEGIN i / @@CHUNK_END i rc=N，
    # 这样整段 capture 的 stdout 也能按块切分，把警告归到正确的块上。
    out = (proc.stdout or "").splitlines()
    blocks: dict[int, list[str]] = {}
    cur = None
    for ln in out:
        if ln.startswith("@@CHUNK_BEGIN "):
            cur = int(ln.split()[1])
            blocks[cur] = []
        elif ln.startswith("@@CHUNK_END "):
            cur = None
        elif cur is not None:
            blocks[cur].append(ln)
    if not blocks:
        # 连标记都没有 → 内层整体崩了，把所有输出当错误抛出来
        tail = ((proc.stderr or "") + (proc.stdout or ""))[-800:]
        raise RuntimeError(f"批处理失败（退出码 {proc.returncode}），内层无块标记:\n{tail}")

    res: dict[int, dict] = {}
    for i, s in enumerate(specs):
        body = "\n".join(blocks.get(i, []))
        warn = _scan_warnings(body)
        if i not in blocks:
            res[i] = {"rows": [], "warn": warn,
                      "err": "内层没有产出这一块的标记（该块被跳过）"}
            continue
        res[i] = {"rows": _load_rows(s["outdir"], s["t0"], s["t1"]),
                  "warn": warn, "err": None}
    try:
        cl.unlink()
        cl.parent.rmdir()
    except Exception:
        pass
    return res


def run_chunk(video: Path, outdir: Path, t0: float, t1: float,
              frames: int, extra: list[str], quiet: bool = True) -> list[dict]:
    """跑一个时间块的完整链路，返回该块切出的行。"""
    cmd = [sys.executable, str(SRC / "board_timeline.py"), str(video),
           "--outdir", str(outdir), "--start", str(t0), "--end", str(t1),
           "--frames", str(frames)]
    cmd += extra
    # 子进程 stdout/stderr 都被 capture，不会再往外刷
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout or "")[-600:]
        raise RuntimeError(f"block {t0:.0f}~{t1:.0f}s 失败（{proc.returncode}）:\n{tail}")
    # ⚠️ 子进程成功时 stdout/stderr 原来被整段丢掉。但内层把大量**降级**
    #    信息只打在 stdout 上：
    #      [警告] DBNet 失败（...），回退到形态学行切分
    #      [警告] 未能得到黑板掩码，退回纯启发式路径
    #      [提示] 内容累积为空，回退到单帧极性分割
    #    这些一旦发生，行框质量会明显变差，而外层只打印 "→ N 行"，
    #    用户完全无感（中间产物默认还被 rmtree 删掉）。
    #    所以这里扫一遍内层输出，把降级/警告捞出来报给用户。
    _print_warnings(_scan_warnings(proc.stdout))
    return _load_rows(outdir, t0, t1)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="整片批量切割：整个视频里出现过的板书行全部切出来，按书写顺序编号",
        formatter_class=argparse.RawDescriptionHelpFormatter, epilog=__doc__)
    ap.add_argument("video")
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--chunk", type=float, default=50.0, help="每块多少秒（默认 50）")
    ap.add_argument("--frames", type=int, default=30, help="每块抽多少帧（默认 30）")
    ap.add_argument("--adaptive-frames", action=argparse.BooleanOptionalAction,
                    default=True, help="自适应选帧（默认开；可用 --no-adaptive-frames 对照旧模式）")
    ap.add_argument("--adaptive-min-frames", type=int, default=12,
                    help="每块至少保留多少帧（默认 12）")
    ap.add_argument("--adaptive-change-fraction", type=float, default=0.10,
                    help="局部变化触发补帧的比例阈值（默认 0.10）")
    ap.add_argument("--fuse-board", action=argparse.BooleanOptionalAction,
                    default=True, help="每块导出去人物板面融合图（默认开）")
    # 逐帧 ECC 迭代次数，直接决定第①步的耗时。
    # 实测 200→30：单帧 447→129 ms（省 71%），全片 data/5 第①步 18:52→12:53（省 32%）。
    # ⚠️ 但不是零代价：232 张行图里 1 张（0.43%）因「挑最清晰帧」的近似平局被翻转
    #    而 OCR 变差（详见 board_timeline.py::ecc_align 的 docstring）。
    # 暴露出来是为了复现旧行为、以及做对照实验；它会进缓存指纹，改了会重跑对应块。
    ap.add_argument("--ecc-iters", type=int, default=30, metavar="N",
                    help="ECC 最大迭代次数（默认 30；旧行为 200，慢 3.5 倍）")
    ap.add_argument("--line-method", choices=["dbnet", "morph"], default="dbnet",
                    help="行检测方法；缺少 DBNet 权重时可用 morph")
    ap.add_argument("--no-yolo", action="store_true",
                    help="跳过 YOLOE 板面/人物检测，使用融合笔画行检测时可用")
    ap.add_argument("--fps", type=float, default=1.0,
                    help="t_first 扫描的采样率（默认 1 fps）")
    ap.add_argument("--first-ncc", type=float, default=0.45,
                    help="t_first 的内容匹配阈值：框内图与该行图的 NCC 超过此值"
                         "就算这一行出现了（默认 0.45）")
    ap.add_argument("--iou", type=float, default=0.45,
                    help="几何键：板本地框 IoU 超过此值才算候选重复（默认 0.45）")
    ap.add_argument("--ncc", type=float, default=0.72,
                    help="视觉键：48x48 灰度 NCC 超过此值才确认重复（默认 0.72）")
    ap.add_argument("--reuse", action="store_true", default=True,
                    help="复用已完成的块（默认开，可断点续跑）")
    ap.add_argument("--no-reuse", dest="reuse", action="store_false")
    ap.add_argument("--no-batch", action="store_true",
                    help="逐块起子进程（原行为）。默认会把所有要重跑的块合到"
                         "一个进程里，模型只加载一次；代价是拿不到每块的单独耗时。"
                         "要逐块计时或定位某一块的问题时用这个。")
    ap.add_argument("--keep-tmp", action="store_true", help="保留每块的中间产物")
    # 透传给 board_timeline.py 的参数。
    #
    # ⚠️ 这里**不是**"内层原值的照抄"，三个值是有实测依据的刻意覆盖，
    #    原因见方案 §3.10（都在 data/4/4.mp4 上验证过）：
    #      · --polarity light  内层默认 auto，但在 4.mp4 上 auto **判反**
    #      · --person-filter 1.0  内层默认 0.5，但人掩码并集会盖住 49% 的板面
    #      · --panels 1        内层默认 0，强制切 4 格会让 DBNet 漏掉 8~9 个框
    #    三个全关掉（用内层原值）实测从 7 行掉到 1 行。
    ap.add_argument("--polarity", default="light",
                    help="内层默认 auto（在 4.mp4 上判反，故这里用 light）")
    ap.add_argument("--panels", type=int, default=1,
                    help="内层默认 0=不切；强制切格会漏检，故用 1")
    ap.add_argument("--person-filter", type=float, default=1.0,
                    help="1.0=关闭人掩码过滤（内层默认 0.5，会盖住 49%% 板面）")
    ap.add_argument("--pad-x", type=float, default=16.0,
                    help="行框左右各扩多少**工作分辨率**像素（内层默认 0）")
    # ⚠️ 这个原来写成 `action="store_true", default=True` —— 那是个**死开关**：
    #    恒为 True，用户没有任何办法关掉它。而内层 board_timeline.py 明确
    #    把"合并碎片"默认关掉，注释写着"独立验证显示不合并的结果明显更好"。
    #    于是外层偷偷开着内层已经否掉的功能，行为和内层验证过的路径不一致。
    #    改用 BooleanOptionalAction：既能 --merge-fragments 也能 --no-merge-fragments，
    #    默认跟随内层（关）。
    ap.add_argument("--merge-fragments", action=argparse.BooleanOptionalAction,
                    default=False,
                    help="合并同行的相邻碎片（内层默认关；开启易链式过度合并）")
    ap.add_argument("--line-upscale", type=float, default=2.0)
    ap.add_argument("--line-sharpen", type=float, default=0.6)
    # 内层默认写死 ~/venvs/paddle_det/bin/python（DBNet 跑在另一个 venv 里）。
    # 不暴露的话换台机器 DBNet 子进程起不来，内层会**静默**退回形态学行切分，
    # 行框质量明显下降而外层看不到任何提示。
    # None = 交给 pyenv.pick_paddle_python() 解析（独立环境 → 本机 conda 环境）。
    ap.add_argument("--paddle-python", default=None,
                    help="跑 DBNet 的解释器（需要 paddleocr）；默认独立环境，其次 conda 环境")
    # ⚠️ 内层 ultralytics 的 YOLOE(weights) 在文件不存在时会**自己去 GitHub
    #    下载权重**，断网就失败；而失败被 extract_board_person_masks 吞掉后
    #    板面/人掩码会静默丢失。所以这里解析成**存在的绝对路径**
    #    （None = 在仓库根 / yolo26/ 里找，见 weights.py），再原样传给内层。
    ap.add_argument("--yolo-weights", default=None,
                    help="YOLOE 权重路径（默认自动找仓库根 / yolo26/）")
    args = ap.parse_args(argv)
    args.yolo_weights = find_weights(args.yolo_weights)
    args.paddle_python = pick_paddle_python(args.paddle_python)

    video = Path(args.video)
    if not video.exists():
        print(f"[错误] 找不到视频: {video}")
        return 2
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    tmp = outdir / "_chunks"
    tmp.mkdir(parents=True, exist_ok=True)

    dur = video_duration(video)
    if dur <= 0:
        print("[错误] 读不到视频时长")
        return 2
    bounds = []
    t = 0.0
    while t < dur:
        e = min(dur, t + args.chunk)
        if e - t >= 3.0:                    # 太短的尾块不要
            bounds.append((t, e))
        t = e

    print("=" * 70)
    print(f"视频    : {video}   时长 {dur:.1f}s")
    print(f"分块    : {len(bounds)} 块，每块 {args.chunk:.0f}s，每块 {args.frames} 帧")
    print(f"去重    : 几何 IoU>={args.iou}  且  视觉 NCC>={args.ncc}")
    print("=" * 70)

    extra = ["--line-method", args.line_method,
             "--adaptive-frames" if args.adaptive_frames else "--no-adaptive-frames",
             "--adaptive-min-frames", str(args.adaptive_min_frames),
             "--adaptive-change-fraction", str(args.adaptive_change_fraction),
             "--fuse-board" if args.fuse_board else "--no-fuse-board",
             "--ecc-iters", str(args.ecc_iters),
             "--polarity", args.polarity,
             "--panels", str(args.panels),
             "--person-filter", str(args.person_filter),
             "--pad-x", str(args.pad_x),
             "--line-upscale", str(args.line_upscale),
             "--line-sharpen", str(args.line_sharpen),
             "--yolo-weights", args.yolo_weights,
             "--paddle-python", args.paddle_python]
    if args.no_yolo:
        extra.append("--no-yolo")
    if args.merge_fragments:
        extra.append("--merge-fragments")

    # ---------- ① 逐块跑 ----------
    # 分两趟：先判定哪些块能复用、哪些要重跑，再把要重跑的块**合到一个
    # board_timeline 进程**里跑完。
    #
    # 为什么要合并：board_timeline 每起一次都要读 YOLOE 权重、并用 MobileCLIP
    # 文本编码器把类名编成向量（set_classes 实测 6.6 秒），还要再起一次 DBNet
    # 子进程。42 块的整片切割逐块起进程 = 这套完全相同的开销付 42 遍。
    # 合成一个进程后模型走进程内缓存，实测三块省 20%。
    #
    # 代价：合批后**拿不到每块各自的耗时**（大家是一起跑完的），
    #       只报总耗时。要逐块计时用 --no-batch。
    all_lines: list[dict] = []
    todo: list[dict] = []
    reuse_rows: dict[int, list[dict]] = {}

    for k, (t0, t1) in enumerate(bounds, 1):
        cdir = tmp / f"chunk_{k:03d}"
        marker = cdir / "lines" / "lines.json"
        # ⚠️ 复用前必须比对**产生这块时用的参数**。原来只看 marker 在不在，
        #    于是 `--chunk 50` 跑过一次后改成 `--chunk 30` 重跑时，
        #    chunk_001 仍是旧的 0~50s 产物，却被当成 0~30s 复用：
        #      30~50s 的内容被错记进 chunk_001（且往往去重不掉），
        #      30~50s 又被 chunk_002 覆盖一遍 —— 行数虚高、chunk 字段是错的。
        #    改 --frames/--polarity/--pad-x 同理全部静默失效。
        #    现在把参数指纹写进块目录，不一致就忽略缓存重跑该块。
        sig_p = cdir / "batch_sig.json"
        sig = {"video": video.name, "size": video.stat().st_size,
               "chunk": args.chunk, "frames": args.frames, "extra": extra,
               "board_fusion_version": 3}
        reuse_ok = False
        if args.reuse and marker.exists() and sig_p.exists():
            try:
                reuse_ok = json.loads(sig_p.read_text(encoding="utf-8")) == sig
            except Exception:
                reuse_ok = False
            if not reuse_ok:
                print(f"  [{k}/{len(bounds)}] {t0:6.0f}~{t1:6.0f}s"
                      f"  参数变了，忽略旧缓存重跑")
        if reuse_ok:
            got = _load_rows(cdir, t0, t1)
            reuse_rows[k] = got
            print(f"  [{k}/{len(bounds)}] {t0:6.0f}~{t1:6.0f}s  复用 → {len(got)} 行")
        else:
            todo.append({"k": k, "t0": t0, "t1": t1, "cdir": cdir,
                         "sig_p": sig_p, "sig": sig})

    new_rows: dict[int, list[dict]] = {}

    if todo and args.no_batch:
        # 逐块子进程（保留原行为，便于定位某一块的问题 / 逐块计时）
        for s in todo:
            t_start = time.time()
            try:
                got = run_chunk(video, s["cdir"], s["t0"], s["t1"],
                                args.frames, extra)
            except RuntimeError as e:
                print(f"  [{s['k']}/{len(bounds)}] {s['t0']:6.0f}~{s['t1']:6.0f}s  ✗ {e}")
                continue
            try:
                s["sig_p"].write_text(json.dumps(s["sig"], ensure_ascii=False),
                                      encoding="utf-8")
            except Exception:
                pass
            new_rows[s["k"]] = got
            print(f"  [{s['k']}/{len(bounds)}] {s['t0']:6.0f}~{s['t1']:6.0f}s"
                  f"  → {len(got)} 行   ({time.time()-t_start:.0f}s)")

    elif todo:
        print(f"\n  待跑 {len(todo)} 块 → 合到一个进程（模型只加载一次）")
        t_all = time.time()
        specs = [{"t0": s["t0"], "t1": s["t1"], "frames": args.frames,
                  "outdir": s["cdir"]} for s in todo]
        try:
            res = run_chunks(video, specs, extra)
        except RuntimeError as e:
            print(f"  ✗ 批处理整体失败：{e}")
            res = {}
        dt_all = time.time() - t_all
        n_ok = 0
        for i, s in enumerate(todo):
            r = res.get(i, {"rows": [], "warn": [], "err": "批处理没有返回这一块"})
            if r.get("err"):
                print(f"  [{s['k']}/{len(bounds)}] {s['t0']:6.0f}~{s['t1']:6.0f}s"
                      f"  ✗ {r['err']}")
                continue
            _print_warnings(r.get("warn") or [])
            try:
                s["sig_p"].write_text(json.dumps(s["sig"], ensure_ascii=False),
                                      encoding="utf-8")
            except Exception:
                pass
            got = r["rows"]
            new_rows[s["k"]] = got
            n_ok += 1
            print(f"  [{s['k']}/{len(bounds)}] {s['t0']:6.0f}~{s['t1']:6.0f}s"
                  f"  → {len(got)} 行")
        if n_ok:
            print(f"  ── {n_ok} 块合计 {dt_all:.0f}s"
                  f"（平均 {dt_all/max(n_ok,1):.1f}s/块，合批后只有总耗时）")

    for k, (t0, t1) in enumerate(bounds, 1):
        all_lines.extend(reuse_rows.get(k) or new_rows.get(k) or [])

    if not all_lines:
        print("[错误] 一块都没切出内容")
        return 2
    print(f"\n  合并前共 {len(all_lines)} 行")

    # ---------- ② 跨块去重（几何键 → 视觉键）----------
    print("\n[跨块去重]")
    items = []
    for r in all_lines:
        img = cv2.imread(r["src"])
        if img is None:
            continue
        items.append({**r, "img": img, "key": visual_key(img),
                      "q": quality_score(img)})
    items.sort(key=lambda x: (x["chunk"][0], -(x["bbox_native"][2] - x["bbox_native"][0])
                              * (x["bbox_native"][3] - x["bbox_native"][1])))
    kept: list[dict] = []
    n_geo = n_vis = 0
    for it in items:
        dup = None
        for k in kept:
            if bbox_iou(it["bbox_native"], k["bbox_native"]) < args.iou:
                continue
            n_geo += 1
            if len(it["key"]) != len(k["key"]) or \
                    it["key"].shape != k["key"].shape:
                continue
            if ncc(it["key"], k["key"]) >= args.ncc:
                dup = k
                break
        if dup is None:
            kept.append(it)
        else:
            n_vis += 1
            if it["q"] > dup["q"]:          # 队友第 ⑧ 步：质量选优
                # ⚠️ 必须带上 "chunk"。少了它的话：后出现的那份质量更高、
                #    替换掉先出现的那份之后，image 指向赢家的图，但导出的
                #    chunk（时间范围）仍是输家所在块的 —— 元数据自相矛盾。
                dup.update({kk: it[kk] for kk in
                            ("src", "img", "key", "q", "bbox_native",
                             "t_picked", "sharpness", "chunk", "fused_src")})
    print(f"  {len(items)} → {len(kept)}（几何命中 {n_geo} 次，视觉确认重复 {n_vis} 次）")

    # ---------- ③ 书写顺序 ----------
    print("\n[书写顺序] t_first = 该行内容最早出现的时刻")
    boxes = [k["bbox_native"] for k in kept]
    crops = [k["img"] for k in kept]
    tf = first_appearance(video, crops, boxes, args.fps,
                          thresh=args.first_ncc)
    for k, v in zip(kept, tf):
        k["t_first"] = v
    kept.sort(key=lambda x: (x["t_first"] if x["t_first"] is not None else 1e9,
                             x["bbox_native"][1], x["bbox_native"][0]))

    # ---------- ④ 落盘 ----------
    # 布局：图片一律放 <outdir>/lines/，image 字段带 "lines/" 前缀；
    # 行表 <outdir>/lines.json 留在顶层。这样 refine_lines / ocr_lines 只要
    # 拿 `lines_dir / r["image"]` 就能取到图，和 board_timeline.py 的
    # `crop: "lines/xxx.png"` 口径一致。
    #
    # ⚠️ 原来是图片直接写到 outdir 顶层、image 只存裸文件名，建了 lines/ 却不用，
    #    导致 data/4 和 data/5 两个数据集布局不一样（只能手工搬）。
    lines_dir = outdir / "lines"
    lines_dir.mkdir(exist_ok=True)
    old = list(lines_dir.glob("line_*.png")) + list(outdir.glob("line_*.png"))
    for f in old:                       # 后一项是清理旧布局的残留
        f.unlink()
    manifest = []
    for i, k in enumerate(kept, 1):
        name = f"line_{i:04d}.png"
        cv2.imwrite(str(lines_dir / name), k["img"])
        fused_name = None
        if k.get("fused_src"):
            fused_name = f"line_{i:04d}_fused.png"
            (lines_dir / fused_name).write_bytes(Path(k["fused_src"]).read_bytes())
        manifest.append({
            "id": i, "image": f"lines/{name}",
            "image_fused": f"lines/{fused_name}" if fused_name else None,
            "t_first": k["t_first"], "t_picked": k["t_picked"],
            "bbox_native": [int(v) for v in k["bbox_native"]],
            "sharpness": k["sharpness"], "quality": round(k["q"], 1),
            "w": int(k["img"].shape[1]), "h": int(k["img"].shape[0]),
            "chunk": [round(k["chunk"][0], 1), round(k["chunk"][1], 1)],
        })
    (outdir / "lines.json").write_text(json.dumps({
        "video": str(video), "duration": round(dur, 1),
        "params": {k: v for k, v in vars(args).items()},
        "n_before_dedup": len(items), "n_lines": len(manifest),
        "n_geo_hits": n_geo, "n_vis_dups": n_vis,
        "lines": manifest}, ensure_ascii=False, indent=2), encoding="utf-8")

    print(f"\n  最终 {len(manifest)} 行 → {outdir.resolve()}/lines/line_0001.png …")
    print(f"  行表: {outdir.resolve()}/lines.json")
    print()
    print("  %-24s %9s %9s %6s %8s" % ("文件", "t_first", "t_picked", "尺寸", "质量分"))
    for m in manifest:
        print("  %-24s %8s %8s %6s %8.0f"
              % (m["image"],
                 ("%.0fs" % m["t_first"]) if m["t_first"] is not None else "?",
                 ("%.0fs" % m["t_picked"]) if m["t_picked"] is not None else "?",
                 "%dx%d" % (m["w"], m["h"]), m["quality"]))
    if not args.keep_tmp:
        import shutil
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
