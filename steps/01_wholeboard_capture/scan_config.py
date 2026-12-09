"""阶段 ① 整板采集共享参数常量。"""
from __future__ import annotations

from pathlib import Path

HERE = Path(__file__).resolve().parent

WS = 960          # 粗扫分辨率（宽）
GRID = 4          # 网格：WS/GRID = 240 宽
SEP = 0.80        # 一行/列里非板面比例 ≥ 它 = 分隔（横梁/边框）
TOPHAT_K = 13
OCC_OPEN = 17        # 遮挡开运算核（粗扫分辨率）
INK_THR = 18
EDGE_SEGS = 8

EDGE_THR = 20      # 横边剖面（已 /2）≥ 它 = 板边/横梁
PERSIST_S = 15     # 一条线要在前后这么多秒里 ≥60% 的时间都在
MERGE_GAP_S = 40   # 相邻同布局的段，间隔不超过它就并起来
SETTLE = 20        # 换布局后线集合连续这么多个采样不变才算稳定
MIN_EPOCH_S = 8    # 布局稳定至少这么久才算一段（推拉过程中的过渡帧丢掉）
MIN_BAND = 0.12    # 一块板至少占 ROI 高度的比例
BAND_NB_MAX = 0.5  # 板带内部非板面比例的中位数上限（露出来的墙不是板）

INK_ON = 2          # 一格（GRID×GRID 像素）里墨迹像素 ≥ 它 = 有字
INK_STRONG = 4      # ≥ 它 = 明显有字（分页的滞回上沿）
OCC_ON = 3          # 一格里遮挡像素 ≥ 它 = 被挡（再外扩一格）
CONFIRM = 3         # 一格要连续这么多次「看清」同一状态才改
ERASE_WINDOW = 20   # 采样：一次擦除在这么长的窗口里累计
ERASE_PART = 0.12   # 窗口里擦掉的格数 ≥ 当前页峰值的这个比例 = 一次擦除（擦一半也算）
ERASE_MIN_CELLS = 60
ERASE_QUIET = 0.03  # 窗口累计擦除 < 峰值的这个比例 = 安静（没在擦）
MIN_PAGE_CELLS = 40 # 一页至少这么多格有字，否则当空板

MAX_LOST = 0.05      # A 的笔画像素至多这么大比例不在 B 里 = A ⊆ B
LOW_SEEN = 0.6       # 看清的像素不到这个比例 = 低可见度页
LOW_SEEN_MAX_LOST = 0.2
EARLIER_MARGIN = 0.05  # 更早的页要吞掉更晚的页，B 多出来的至少要比 A 多出来的多这么多
LOST_STRIPS = 8
STROKE_BORDER = 18
MIN_STROKE_FRAC = 0.004   # 一页的笔画像素至少占这么大比例，否则当空板

# ── 幻灯片（PPT/投影）模式 ──────────────────────────────────────────────
# 板页课看「哪一批字被擦掉」，投影课不能这么看：翻页是整屏替换、动画是一步步加内容，
# 按「擦除」分页会把动画中间态、翻页残影全截下来（data/3 两小时截出 121 页，大量半页）。
# 投影课只认一件事：**整页静止显示够久** = 这一页已经放完，此时取一帧。
SCAN_SCHEMA = 3          # scan.npz 格式版本（dark/gmean + 分区亮度 gray）
SLIDE_BRIGHT = 170.0     # ROI 平均灰度 ≥ 它 = 亮底（投影幕/白板）
SLIDE_BRIGHT_FRAC = 0.5  # 一个板位里亮底采样占比 ≥ 它 → 整段按幻灯片处理
SLIDE_SETTLE_S = 4.0     # 整页连续不变 ≥ 这么久 = 已放完
SLIDE_QUIET = 0.01       # 相邻两帧变化 ≤ 1% 格子 = 静止（抖动/压缩噪声不算变）
SLIDE_MIN_PAGE_S = 8.0   # 一页至少完整展示 8 s；4~7 s 的淡入淡出稳定段不算一页
SLIDE_MERGE_CHANGE = 0.20  # 相邻稳定画面内容变化 ≤20% = 同页动画，不算翻页
SLIDE_CUT = 0.20        # 整页灰度直方图差异 ≥5% 且连续两帧 = 真正翻页

STATIC_NB = 8        # 一格（16 像素）里非板面像素 ≥ 它、且多数时刻如此 = 固定结构
OCC_PAD = 0.012     # 遮挡外扩（占画面宽度）：手、手里拿的书、衣服边
INSET = -6          # 原图像素；负 = 向外留边（带上板框，与真值裁法一致）
MAX_VIEWS = 16      # 一页最多取几帧原图来补被挡住的地方
