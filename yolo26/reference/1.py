from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLOE

# ------------------ 与 1.py 一致的配置 ------------------
MODEL = "yoloe-26s-seg.pt"
SOURCE = "5.png"
CLASSES = ["blackboard", "person", "projection screen"]
CONF = 0.25
TARGETS = ["blackboard", "projection screen"]   
# -------------------------------------------------------

# ------------------ 新增：重叠删除配置 ------------------
OVERLAP_MODE = "person_inside"
OVERLAP_THRESHOLD = 0.30
#"any"            —— 只要有交集就删（最激进）
#"iou"            —— 交并比 >= 阈值
#"person_inside"  —— person 框有多大比例落在该框内 >= 阈值（默认，"人站在板前"最适用）
#"target_covered" —— 该框有多大比例被 person 盖住 >= 阈值
# -------------------------------------------------------

SAVE_DIR = Path("materials/crops")
BATCH_SIZE = (224, 224)  # 统一尺寸数组的目标大小

# ------------------ 新增：识别前图像处理（只针对 projection screen） ------------------
OCR_PREP_TARGETS = ["projection screen"]  # 只对这些类别做识别前处理
OCR_SAVE_DIR = Path("materials/crops_ocr")

# —— 几何矫正（解决"整体倾斜"）——
# 实测：文本行倾角 -1.06°，但左右竖直边相差 4.7° —— 说明主因是【梯形/透视畸变】，不是旋转。
# 所以先按文本行做小幅去倾斜，再按屏幕四条边做四点透视矫正。
DO_DESKEW = True         # 按文本行角度做旋转校正
DESKEW_MAX_ANGLE = 8.0   # 只在该角度内校正，超过认为估计不可靠
DO_PERSPECTIVE = True    # 四点透视矫正（用 Hough 找上下左右边，求交点得四角）
INSET = 0.01             # 校正后内缩，去掉残余边框

# —— 清晰度（解决"糊"）——
# 实测：拉普拉斯方差 71.7（偏低）、笔画半宽 2.32px（正常 12px 字应约 1.5~2px）→ 源图本身就糊。
# 插值放大不会产生任何新信息，只是把模糊放大；这里改为"先去模糊锐化，再放大供货给 OCR"。
DEBLUR_AMOUNT = 1.2      # 去模糊锐化强度（USM）
DEBLUR_RADIUS = 1.0      # 锐化半径，小半径更适合细笔画
DO_ILLUM_NORM = False    # 光照归一化：板书很需要，投影幕大片纯色容易出光晕，默认关

# —— 其他 ——
GLARE_ON = True          # 去高光（投影幕反光）
GLARE_V, GLARE_S = 253, 25    # 高光判据：亮度 >= V 且饱和度 <= S。必须严格：
                              # 投影幕大片白底本身也是"高亮低饱和"，阈值松了会把整张图判成高光
GLARE_MAX_RATIO = 0.05   # 高光像素占比超过这个值就认为"不是高光"，跳过该步
DENOISE_D = 5            # 双边滤波邻域（保边去噪 / 压摩尔纹）
DENOISE_SIGMA = 20       # 双边 sigmaColor：低对比照片上取大了会把笔画抹平
BG_BLUR = 61             # 光照背景估计的高斯核（奇数）
CLAHE_CLIP, CLAHE_TILE = 2.5, 8   # 局部对比度增强；实测可把文字区动态范围从 ~45 提到 ~90
UPSCALE = 2.0            # 上采样倍数（只为给 OCR 足够输入尺寸，不产生新信息）
MAKE_BIN_VARIANT = True  # 额外产出二值化版本：模糊低对比图二值化后往往比灰度更好认
# -------------------------------------------------------

model = YOLOE(MODEL)
model.set_classes(CLASSES)
results = model.predict(SOURCE, conf=CONF, verbose=False)


# ------------------ 新增：重叠判定工具 ------------------
def _area(b):
	return max(0.0, b[2] - b[0]) * max(0.0, b[3] - b[1])


def _inter(a, b):
	x1, y1 = max(a[0], b[0]), max(a[1], b[1])
	x2, y2 = min(a[2], b[2]), min(a[3], b[3])
	return max(0.0, x2 - x1) * max(0.0, y2 - y1)


def overlap_with_person(box, person_boxes):
	"""box 与任一 person 框判定重叠则返回 (person框, 指标 dict)，否则 None。"""
	for p in person_boxes:
		it = _inter(box, p)
		if it <= 0:
			continue
		a_b, a_p = _area(box), _area(p)
		iou = it / (a_b + a_p - it)
		person_inside = it / a_p      # person 有多少比例落进该框
		target_covered = it / a_b     # 该框有多少比例被 person 盖住

		if OVERLAP_MODE == "any":
			hit = True
		elif OVERLAP_MODE == "iou":
			hit = iou >= OVERLAP_THRESHOLD
		elif OVERLAP_MODE == "person_inside":
			hit = person_inside >= OVERLAP_THRESHOLD
		elif OVERLAP_MODE == "target_covered":
			hit = target_covered >= OVERLAP_THRESHOLD
		else:
			raise ValueError(f"未知 OVERLAP_MODE: {OVERLAP_MODE}")

		if hit:
			return p, dict(iou=iou, person_inside=person_inside, target_covered=target_covered)
	return None


# ------------------ 新增：识别前图像处理工具 ------------------
def _inset_crop(img, ratio):
	"""四周内缩，去掉屏幕外框/黑边。"""
	h, w = img.shape[:2]
	dx, dy = int(round(w * ratio)), int(round(h * ratio))
	if dx * 2 >= w or dy * 2 >= h:
		return img
	return img[dy:h - dy, dx:w - dx]


def _remove_glare(img, v_thresh, s_thresh, max_ratio):
	"""把过曝反光区域用 inpaint 补掉：亮度高且饱和度低的像素判为高光。

	重要：投影幕的大片白底本身也"高亮低饱和"，所以阈值必须严格，并加占比保护——
	一旦判定出来的高光面积超过 max_ratio，就认为"这不是高光"，直接原样返回，
	否则 inpaint 会把整张幻灯片糊掉。
	"""
	hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
	mask = ((hsv[:, :, 2] >= v_thresh) & (hsv[:, :, 1] <= s_thresh)).astype(np.uint8)
	ratio = float(mask.mean())
	if mask.sum() == 0 or ratio > max_ratio:
		return img, ratio
	mask = cv2.dilate(mask * 255, np.ones((3, 3), np.uint8), iterations=1)
	return cv2.inpaint(img, mask, 3, cv2.INPAINT_TELEA), ratio


def _illumination_normalize(img, ksize):
	"""估计板面/屏幕的照度场（大核高斯）后做除法归一化，压掉光照不均。"""
	if ksize % 2 == 0:
		ksize += 1
	bg = cv2.GaussianBlur(img, (ksize, ksize), 0).astype(np.float32)
	bg = np.clip(bg, 1.0, 255.0)
	out = img.astype(np.float32) / bg * float(bg.mean())
	return np.clip(out, 0, 255).astype(np.uint8)


def _clahe(img, clip, tile):
	"""在 LAB 的 L 通道上做限制对比度的自适应直方图均衡。"""
	lab = cv2.cvtColor(img, cv2.COLOR_BGR2LAB)
	lab[:, :, 0] = cv2.createCLAHE(clipLimit=clip, tileGridSize=(tile, tile)).apply(lab[:, :, 0])
	return cv2.cvtColor(lab, cv2.COLOR_LAB2BGR)


def _unsharp(img, amount, radius=1.2):
	"""USM 反锐化掩模。小半径 + 大强度 = 去模糊，比单纯放大有用得多。"""
	blur = cv2.GaussianBlur(img, (0, 0), radius)
	return cv2.addWeighted(img, 1 + amount, blur, -amount, 0)


def _order_quad(pts):
	"""把四个角点排成 左上/右上/右下/左下。"""
	pts = pts.reshape(4, 2).astype(np.float32)
	s = pts.sum(axis=1)
	d = np.diff(pts, axis=1).ravel()
	return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)


def _perspective_correct(img):
	"""可选：找屏幕四角做透视矫正；找不到合适的四边形就原样返回。"""
	gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
	mask = cv2.morphologyEx(cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)[1],
	                        cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
	cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
	if not cnts:
		return img
	c = max(cnts, key=cv2.contourArea)
	if cv2.contourArea(c) < 0.3 * img.shape[0] * img.shape[1]:
		return img
	approx = cv2.approxPolyDP(c, 0.02 * cv2.arcLength(c, True), True)
	if len(approx) != 4:
		return img
	tl, tr, br, bl = _order_quad(approx)
	wA = np.linalg.norm(br - bl)
	wB = np.linalg.norm(tr - tl)
	hA = np.linalg.norm(tr - br)
	hB = np.linalg.norm(tl - bl)
	W, H = int(max(wA, wB)), int(max(hA, hB))
	if W < 32 or H < 32:
		return img
	dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
	return cv2.warpPerspective(img, cv2.getPerspectiveTransform(np.array([tl, tr, br, bl]), dst), (W, H))


def _estimate_skew(img, max_angle):
	"""用文字掩码的 Hough 直线估计倾斜角（度）。估计不可靠时返回 0。"""
	g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
	th = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY_INV, 31, 10)
	lines = cv2.HoughLinesP(th, 1, np.pi / 720, 60,
	                        minLineLength=max(40, img.shape[1] // 8), maxLineGap=12)
	if lines is None:
		return 0.0
	angs = []
	for x1, y1, x2, y2 in lines.reshape(-1, 4):
		a = np.degrees(np.arctan2(float(y2 - y1), float(x2 - x1)))
		if abs(a) <= max_angle:
			angs.append(a)
	if len(angs) < 5:
		return 0.0
	return float(np.median(angs))


def _rotate(img, angle):
	"""按角度旋转并扩边，避免裁掉四角。"""
	h, w = img.shape[:2]
	M = cv2.getRotationMatrix2D((w / 2.0, h / 2.0), angle, 1.0)
	cos, sin = abs(M[0, 0]), abs(M[0, 1])
	nW, nH = int(h * sin + w * cos), int(h * cos + w * sin)
	M[0, 2] += nW / 2.0 - w / 2.0
	M[1, 2] += nH / 2.0 - h / 2.0
	return cv2.warpAffine(img, M, (nW, nH), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE)


def _line_of(seg):
	"""线段的 ax+by+c=0 表示。"""
	x1, y1, x2, y2 = [float(v) for v in seg]
	return np.array([y2 - y1, x1 - x2, x2 * y1 - x1 * y2], float)


def _intersect(l1, l2):
	p = np.cross(l1, l2)
	if abs(p[2]) < 1e-6:
		return None
	return np.array([p[0] / p[2], p[1] / p[2]], np.float32)


def _quad_from_bright_region(img, block=101, c=-10, close=25):
	"""首选方案：投影幕是画面里最大的一块亮区，取它的最大轮廓逼近四边形。

	实测比 Hough 直线法稳得多（Hough 只找到 3 条可用竖直线，此法则稳定给出 4 个顶点）。
	返回 (四点, 面积占比) 或 None。
	"""
	g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
	bw = cv2.adaptiveThreshold(g, 255, cv2.ADAPTIVE_THRESH_MEAN_C, cv2.THRESH_BINARY, block, c)
	bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((close, close), np.uint8))
	cnts, _ = cv2.findContours(bw, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
	if not cnts:
		return None
	cnt = max(cnts, key=cv2.contourArea)
	ratio = cv2.contourArea(cnt) / float(g.shape[0] * g.shape[1])
	if not (0.30 <= ratio <= 0.98):
		return None
	approx = cv2.approxPolyDP(cnt, 0.02 * cv2.arcLength(cnt, True), True)
	if len(approx) != 4:
		return None
	return _order_quad(approx), ratio


def _auto_perspective(img, max_angle=25.0):
	"""四点透视矫正：先试亮区四边形，不行再退回 Hough 找边求交点。

	两条路都失败时原样返回（宁可不动，也不要改坏）。
	"""
	h, w = img.shape[:2]
	quad, ratio = None, None

	got = _quad_from_bright_region(img)
	if got is not None:
		quad, ratio = got

	if quad is None:
		g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
		edges = cv2.Canny(g, 50, 150)
		lines = cv2.HoughLinesP(edges, 1, np.pi / 720, 80,
		                        minLineLength=min(h, w) // 4, maxLineGap=30)
		if lines is not None:
			hor, ver = [], []
			for seg in lines.reshape(-1, 4):
				x1, y1, x2, y2 = [float(v) for v in seg]
				a = abs(np.degrees(np.arctan2(y2 - y1, x2 - x1)))
				if a < max_angle:
					hor.append(seg)
				elif 90.0 - max_angle < a < 90.0 + max_angle:
					ver.append(seg)
			if len(hor) >= 2 and len(ver) >= 2:
				hor_s = sorted(hor, key=lambda s: (s[1] + s[3]) / 2.0)
				ver_s = sorted(ver, key=lambda s: (s[0] + s[2]) / 2.0)
				corners = [_intersect(_line_of(hor_s[0]), _line_of(ver_s[0])),
				           _intersect(_line_of(hor_s[0]), _line_of(ver_s[-1])),
				           _intersect(_line_of(hor_s[-1]), _line_of(ver_s[-1])),
				           _intersect(_line_of(hor_s[-1]), _line_of(ver_s[0]))]
				if all(c is not None for c in corners):
					quad = _order_quad(np.array(corners, np.float32))
					ratio = 0.0

	if quad is None:
		return img, False, "未找到屏幕四角"

	tl, tr, br, bl = quad
	if quad.min() < -0.25 * max(h, w) or quad.max() > 1.25 * max(h, w):
		return img, False, "四角越界"
	W = int(max(np.linalg.norm(br - bl), np.linalg.norm(tr - tl)))
	H = int(max(np.linalg.norm(tr - br), np.linalg.norm(tl - bl)))
	if W < 64 or H < 64 or W * H < 0.2 * w * h:
		return img, False, "四边形不合理"
	dst = np.array([[0, 0], [W - 1, 0], [W - 1, H - 1], [0, H - 1]], np.float32)
	warped = cv2.warpPerspective(img, cv2.getPerspectiveTransform(quad, dst), (W, H))
	return warped, True, f"占画面{ratio:.0%}"


def _binarize_for_ocr(img):
	"""给模糊低对比图用的二值化：先背景归一化，再自适应阈值 + 轻度闭运算接断笔。"""
	g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
	ksize = max(5, (min(g.shape) // 8) | 1)
	bg = cv2.GaussianBlur(g, (0, 0), ksize)
	norm = cv2.divide(g, np.clip(bg, 1, 255), scale=255)
	bw = cv2.adaptiveThreshold(norm, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
	                           cv2.THRESH_BINARY, 31, 12)
	bw = cv2.morphologyEx(bw, cv2.MORPH_CLOSE, np.ones((2, 2), np.uint8))
	return cv2.cvtColor(bw, cv2.COLOR_GRAY2BGR)


def prep_for_ocr(img):
	"""投影幕照片 -> 供 OCR 使用的若干候选版本。返回 (dict[标签]=图像, 步骤说明)。

	产出多个版本是刻意的：这张图到底是"灰度"还是"二值"更好认，应该由 OCR 结果决定，
	不该凭肉眼猜。三个版本：
	  raw —— 只做几何矫正 + 对比度，未放大
	  ocr —— 在 raw 基础上做去模糊锐化 + 放大（主推）
	  bin —— 在 ocr 基础上二值化（模糊图常常靠它救回来）
	"""
	steps = []
	out = img

	# 1) 几何矫正：先做透视（治梯形畸变），再重新测一次倾斜并转正。
	#    实测透视四边形的角点有误差，会把文字行转出 1~2°，所以"透视后再测一次角度"是必要的，
	#    这样无论四边形准不准，最终文字行都保证水平。
	if DO_PERSPECTIVE:
		warped, ok, note = _auto_perspective(out)
		if ok:
			out = warped
			steps.append(f"透视矫正({note})→{out.shape[1]}x{out.shape[0]}")
		else:
			steps.append(f"透视矫正跳过({note})")
	if DO_DESKEW:
		ang = _estimate_skew(out, DESKEW_MAX_ANGLE)
		if abs(ang) > 0.2:
			out = _rotate(out, ang)
			steps.append(f"去倾斜{ang:+.2f}°")
	out = _inset_crop(out, INSET)
	steps.append(f"内缩{INSET:.1%}")

	# 2) 成像质量
	if GLARE_ON:
		out, ratio = _remove_glare(out, GLARE_V, GLARE_S, GLARE_MAX_RATIO)
		steps.append(f"去高光({ratio:.1%})" if ratio <= GLARE_MAX_RATIO else f"跳过去高光(占比{ratio:.1%}过大)")
	out = cv2.bilateralFilter(out, DENOISE_D, DENOISE_SIGMA, DENOISE_SIGMA)
	steps.append("双边去噪")
	if DO_ILLUM_NORM:
		out = _illumination_normalize(out, BG_BLUR)
		steps.append("光照归一化")
	out = _clahe(out, CLAHE_CLIP, CLAHE_TILE)
	steps.append("CLAHE对比度")

	# 3) 去模糊 + 放大（放大只为给 OCR 足够输入尺寸，不产生新信息）
	variants = {"raw": out.copy()}
	if DEBLUR_AMOUNT > 0:
		out = _unsharp(out, DEBLUR_AMOUNT, DEBLUR_RADIUS)
		steps.append(f"去模糊锐化 x{DEBLUR_AMOUNT:g}")
	if UPSCALE != 1.0:
		out = cv2.resize(out, None, fx=UPSCALE, fy=UPSCALE, interpolation=cv2.INTER_CUBIC)
		steps.append(f"上采样x{UPSCALE:g}")
	variants["ocr"] = out
	if MAKE_BIN_VARIANT:
		variants["bin"] = _binarize_for_ocr(out)
		steps.append("输出二值化版本")
	return variants, steps


def _side_by_side(a, b, sep=6):
	"""把原图与处理后图上下对齐拼在一起，用于肉眼对比。"""
	h = max(a.shape[0], b.shape[0])
	pad = lambda im: cv2.copyMakeBorder(im, 0, h - im.shape[0], 0, 0, cv2.BORDER_CONSTANT, value=(32, 32, 32))
	bar = np.full((h, sep, 3), 255, np.uint8)
	return np.hstack([pad(a), bar, pad(b)])


# 先扫一遍收集所有 person 框
person_boxes = []
for res in results:
	for box, cls in zip(res.boxes.xyxy, res.boxes.cls):
		if res.names[int(cls)] == "person":
			person_boxes.append(box.cpu().numpy().astype(float))
print(f"检出 person {len(person_boxes)} 个；重叠判定 mode={OVERLAP_MODE}, threshold={OVERLAP_THRESHOLD}")
# -------------------------------------------------------

crops_by_class = {name: [] for name in TARGETS}
dropped = []            # 新增：被删除的目标

for res in results:
	img = res.orig_img                      # BGR ndarray，检测器实际看到的图
	h, w = img.shape[:2]
	names = res.names
	masks = res.masks.data.cpu().numpy() if res.masks is not None else None

	for idx, (box, cls, cf) in enumerate(zip(res.boxes.xyxy, res.boxes.cls, res.boxes.conf)):
		name = names[int(cls)]
		# print(f"{name:20s} conf={float(cf):.3f} box={[round(v, 1) for v in box.tolist()]}")
		if name not in TARGETS:
			continue

		box_np = box.cpu().numpy().astype(float)

		# 新增：若与 person 重叠，删除该框（不裁剪、不保存）
		hit = overlap_with_person(box_np, person_boxes)
		if hit is not None:
			p, s = hit
			dropped.append((name, float(cf), box_np, p, s))
			continue

		x1, y1, x2, y2 = (int(round(v)) for v in box_np.tolist())
		x1, y1 = max(0, x1), max(0, y1)
		x2, y2 = min(w, x2), min(h, y2)

		crop = img[y1:y2, x1:x2]

		# if crop.size == 0:
		#     continue
		crops_by_class[name].append(crop)

# ------------------ 整理为数组 ------------------
batch_by_class = {}
for name in TARGETS:
	crops = crops_by_class[name]
	if crops:
		batch_by_class[name] = np.stack(
			[cv2.resize(c, BATCH_SIZE, interpolation=cv2.INTER_AREA) for c in crops]
		).astype(np.uint8)
	else:
		batch_by_class[name] = np.empty((0, *BATCH_SIZE, 3), dtype=np.uint8)

# ------------------ 落盘 ------------------
for name in TARGETS:
	safe = name.replace(" ", "_")
	out_dir = SAVE_DIR / safe
	out_dir.mkdir(parents=True, exist_ok=True)
	for i, crop in enumerate(crops_by_class[name], 1):
		cv2.imwrite(str(out_dir / f"{safe}_{i:02d}.png"), crop)
	if len(batch_by_class[name]):
		np.save(out_dir / f"{safe}_batch.npy", batch_by_class[name])

# ------------------ 新增：对 projection screen 做识别前处理并保存 ------------------
ocr_ready = {}
for name in OCR_PREP_TARGETS:
	safe = name.replace(" ", "_")
	out_dir = OCR_SAVE_DIR / safe
	out_dir.mkdir(parents=True, exist_ok=True)
	processed = []
	for i, crop in enumerate(crops_by_class[name], 1):
		variants, steps = prep_for_ocr(crop)
		processed.append(variants)
		# 每个候选版本各存一份，交给 OCR 分别试，用识别结果选优
		for tag, im in variants.items():
			cv2.imwrite(str(out_dir / f"{safe}_{i:02d}_{tag}.png"), im)
		cv2.imwrite(str(out_dir / f"{safe}_{i:02d}_compare.png"),
		            _side_by_side(crop, variants["ocr"]))
		print(f"[识别前处理] {name} #{i}: {crop.shape} -> {variants['ocr'].shape}")
		print(f"             步骤: {' / '.join(steps)}")
		print(f"             候选: " + ", ".join(f"{t}{im.shape[:2]}" for t, im in variants.items()))
	ocr_ready[name] = processed

# ------------------ 报告 ------------------
print("\n" + "=" * 56)
for name in TARGETS:
	shapes = [c.shape for c in crops_by_class[name]]
	print(f"{name:18s} 数量={len(crops_by_class[name])}  裁剪形状={shapes}")
	print(f"{'':18s} batch 数组形状={batch_by_class[name].shape}")

for name in OCR_PREP_TARGETS:
	print(f"{'':18s} 识别前处理: {len(ocr_ready[name])} 张 -> {(OCR_SAVE_DIR / name.replace(' ', '_')).resolve()}")

# # 新增：被删除的目标
# print("-" * 56)
# print(f"因与 person 重叠而删除: {len(dropped)} 个")
# for name, cf, box, p, s in dropped:
# 	print(f"  [删除] {name:18s} conf={cf:.3f} box={[round(float(v), 1) for v in box]}")
# 	print(f"          ↳ 与 person box={[round(float(v), 1) for v in p]} 重叠: "
# 	      f"IoU={s['iou']:.3f}  人员落入比例={s['person_inside']:.3f}  被遮盖比例={s['target_covered']:.3f}")
# print("=" * 56)
# print(f"\n已写出到: {SAVE_DIR.resolve()}")
