# AGENTS.md — 讲义生成项目共用上下文

> 最后更新：2026-11-15  
> 读者：所有在本仓库工作的 agent / 维护者。  
> 目的：一次读完就知道项目怎么跑、数据在哪、最近改过什么、哪些坑不能再踩。  
> 本文件是当前操作事实；根目录其他优化记录/报告可能早于本文件。

---

## 0. 红线与工作规则

1. **不改手工产物**：`notes.tex`、`pictures.json`、`boards.json`、PDF 都是流水线产物。发现问题修代码后重跑，不要手工改 JSON/TeX/图片来“修好”。
2. **不覆盖正式数据**：验证先放独立目录（如 `data/3_fusion_check`、`data/3_quality_check`）。正式目录只通过 `run.sh` 更新。
3. **删除前先归档**：低版本、实验目录、旧日志移到 `/mnt/d/CS230/data_archive_2026-11-15/`，不要直接 `rm -rf`。
4. **data/ 不进 git**：课程视频和产物受版权保护；`data/` 被 `.gitignore` 忽略。唯一例外是 `data/README.md`。
5. **绝不打印 API key**：`steps/03_ocr/api_config.json` 被忽略，key 只留在本地。
6. **改完必须跑对应测试**，至少跑受影响步骤的 unittest（见 §7）。
7. **当前第 3 讲工作目录是 `data/3/1`，不是 `data/3`**。`data/3` 现在只是容器。
8. 文档、提交信息用中文；提交里不要带 `data/`、模型缓存、密钥。

---

## 1. 仓库与环境

| 项 | 值 |
|---|---|
| 仓库 | `/mnt/d/CS230/my-project` |
| 远端 | `https://github.com/RealStarRoute/Lecture2Tex`（main） |
| Python | `/home/lenovo/venvs/scinote/bin/python` |
| TeX 引擎 | `/home/lenovo/bin/tectonic` |
| ASR venv | `~/venvs/asr`（Qwen3-ASR） |
| OCR 视觉 | `steps/03_ocr/api_config.json`（gitignored） |
| 文本模型 | `DeepSeek-V4.1-Flash`（云端） |
| 视觉模型 | `GLM-4.6V` / `GLM-4V`（云端；`GLM-4.6V` 有时 reasoning 吃光 token，回退 GLM-4V） |

推送到 GitHub 用 WSL 的 `git push origin main` 通常可用；Windows git 必要时加 `-c http.proxy=`。提交身份：`RealStarRoute <2559971910@qq.com>`。

---

## 2. 全链路入口

### 2.1 命令

```bash
./run.sh <workdir> <video> --OCRapi --TEXapi
./run.sh data/3/1 3.mp4 --OCRapi --TEXapi
SKIP=1,2 ./run.sh data/3/1 3.mp4 --OCRapi --TEXapi
```

### 2.2 实际步骤编号与 SKIP

界面显示 1/7…7/7，但 `SKIP` 使用内部 1–8：

| SKIP 编号 | 步骤 | 说明 |
|---|---|---|
| 1 | ① 整板采集 | `boardscan.py` |
| 2 | ② ASR | Qwen3-ASR；有 `asr.json` 时可跳过 |
| 3 | ③ 板级 OCR | 两轮：pass1 + 终稿（仅 API+Qwen 且未跳过 2 时两轮） |
| 4 | ④ 手绘图提取 | extract → filter → refine → beautify |
| 5 | ⑤ OCR×ASR 互证 + 嵌图 | 生成 `fuse.json`；旧“6”已并入这里 |
| 6 | 未使用 | 保留编号 |
| 7 | ⑥ JSON→TeX | 生成 `notes.tex` |
| 8 | ⑦ TeX→PDF | 生成本地 PDF |

常见组合：

- `SKIP=1,2`：复用板图和 ASR，只重跑 ③–⑦。
- `SKIP=1,2,3,4`：只重跑 ⑤⑥⑦。
- `SKIP=1,2,3,4,5`：只重跑 ⑥⑦。
- 跳过 2 时 `TWO_PASS=0`，只跑终稿 OCR；⑤ 直接读 `board_ocr/`。

### 2.3 常用开关

| 环境变量 | 作用 |
|---|---|
| `OCR_BACKEND` | `api`（默认）/`local`；用 `--OCRapi`/`--OCRlocal` 设置 |
| `TEX_BACKEND` | `api`/`local`；用 `--TEXapi`/`--TEXlocal` |
| `SKIP` | 上述 1–8 跳步 |
| `FIG_REFINE=0` | 关闭 ④b 图注/纸面精修 |
| `FIG_BEAUTIFY=0` | 关闭 ④c 美化/矢量化 |
| `REFINE=0` | 关闭 ⑤（⑥ 会找不到 fuse.json） |
| `START_LLM` / `KEEP_LLM` | 本地 llama-server 生命周期 |

### 2.4 复现脚本

```bash
./eval/reproduce_data3.sh data/3/1/3.mp4 data/3_repro data/3/1/asr.json
# 不传 asr.json 则连 ②ASR 一起跑
```

脚本不手工拷贝板图/图片；结束打印板数/真图数/入稿图数。

---

## 3. 当前数据布局

`data/` 顶层为 10 个目录（`data/3` 是课程容器，内含 18 个讲次子目录 `1/`…`18/`）：

```text
data/
├── 1/ … 9/     九个讲次
├── 3/          信息科学中的物理学（上）：18 讲录像（3/1…3/18），已全部跑完流水线
├── test/       回归夹具
└── README.md
```

### data/3 各讲状态（2026-11-20，全部完成 ①–⑦）

| 目录 | 日期 | 板 | PDF 页 | 图 | 说明 |
|---|---|---|---|---|---|
| `3/1/` | 参照讲 | 46 | 22 | 7 | 旧参照版，正式产物未动 |
| `3/2` | 09-09 | 40 | 20 | 22 | ① 三轮修复的来源讲 |
| `3/3` | 09-14 | 54 | 28 | 10 | |
| `3/4` | 09-16 | 34 | 30 | 25 | |
| `3/5` | 09-21 | 36 | 31 | 26 | |
| `3/6` | 09-23 | 48 | 26 | 9 | |
| `3/7` | 09-28 | 56 | 15 | 7 | 幕布过滤+v3 重跑 |
| `3/8` | 09-30 | 65 | 26 | 27 | 幕布过滤+重跑 |
| `3/9` | 10-12 | 49 | 36 | 23 | 分类器过滤+重跑 |
| `3/10` | 10-14 | 56 | 24 | 23 | |
| `3/11` | 10-19 | 72 | 30 | 39 | |
| `3/12` | 10-21 | 59 | 28 | 23 | |
| `3/13` | 10-26 | 46 | 25 | 25 | 分类器过滤+重跑 |
| `3/14` | 10-28 | 91 | 26 | 13 | |
| `3/15` | 11-02 | 40 | 16 | 0 | 校准兜底二的来源讲 |
| `3/16` | 11-04 | 0 | 2 | 0 | **考试课**：无板书降级路径实测 |
| `3/17` | 11-09 | 56 | 15 | 7 | |
| `3/18` | 11-11 | 81 | 24 | 12 | |

（板数为幕布假板过滤后的保留数；诊断帧、cls 数据集、旧训练目录已归档至 `/mnt/d/CS230/data_archive_2026-11-20`。）

### 其余讲次

| 目录 | 当前内容 | PDF |
|---|---|---|
| `1/` | 完整成稿（旧完整版，8 页） | `build/notes.pdf` |
| `2/` | 原 `2_e2e` 完整成稿（10 页） | `build/notes.pdf` |
| `4/` | 行级板书完整成稿（3 页） | `notes.pdf` |
| `5/` | 行级板书完整成稿（18 页，主力测试集） | `notes.pdf` |
| `6/` | 行级板书完整成稿（33 页） | `notes.pdf` |
| `7/` | 整板采集 + 提图（30 板） | 无 |
| `8/` | 整板采集 + 提图（40 板） | 无 |
| `9/` | 整板采集 + 提图（30 板） | 无 |
| `test/` | 小样本、图片、ASR 夹具 | — |

每讲常用产物：

```text
N.mp4 / N.srt       源视频/字幕
asr.json            语音
ocr.json            板书 OCR 汇总
boards/ boards.json 整板图（① v2）
lines/ lines.json   行图（4/5/6 旧行级流程）
pictures/ pictures.json 手绘图
fuse.json           互证后的结构化讲义
notes.tex           ⑥ 产物
build/notes.pdf     ⑦ 产物
logs/               分步日志
```

低版本/实验目录已归档到：

```text
/mnt/d/CS230/data_archive_2026-11-15/
```

包括 `1_off2/`、`1_v2/`、`2_old/`、`2_v2*/`、`3_*` 校验目录、`4_v2/`…`9_v2/`、`_parked/`，以及各讲内部 `boards_v1/`、`notes2.*`、`fuse.prev.*`、`board_ocr_pass1/`、旧运行日志等。归档约 3.9 GB，可回滚。

---

## 4. 关键实现与已做的修改

### ① 整板采集：`steps/01_wholeboard_capture/boardscan.py`

- `calibrate` → 1 fps 粗扫（960 宽，多 worker）→ 版面分段 → 分页 → 渲染/去重。
- `scan.npz` 缓存 schema 3：`ink/dark/occ/nb/gmean/gray`；支持 `--reuse-scan`。
- **布局模式**（`layout_modes`）：按画面 60%–85% 宽度内的**竖直亮度断崖**判断 PPT 录屏布局；断崖 >80 且右侧 <120 为 PPT。不再用绝对亮度。
- **校准兜底一**（data/3/2 实测）：纯 PPT 录屏课检测器只认出照片栏小幕布（<2% 门槛）时 ROI 为空 → 按列亮度断崖裁掉右侧照片栏、ROI 内重算板面颜色；无断崖才退回整幅。
- **校准兜底二**（data/3/15 实测）：ROI 钉在照片栏黑板条（左侧 30% 画面覆盖率 <50%）时，补一个断崖左侧的全高 ROI 并重算颜色；断崖左侧的旧 ROI 丢弃（假板）。
- **slide 翻页信号**：灰度直方图距离之外补「旧内容消失率」与「内容大幅重组（Jaccard ≥0.55）」——纯文字白底 PPT 页间直方图几乎不动，25 次翻页曾整段漏掉。pick 帧内容不足时改取本页时段内 dark 最多的一帧（翻页瞬间旧页已撤、新页未显）。
- **空板过滤**（classroom 分支）：黑板条内墨迹 <40 格时，有亮底大块转 slide 取课件页，否则丢页。
- **防御**：`slide_bbox` 深色列搜索可能落到亮块左侧产生 x1≤x0 乱序框 → 返回 None；deliver 对无序 rect 页兜底过滤（写盘会崩）。
- **PPT 页**：只裁左侧投影区，右边界由右侧栏目分界线决定（data/3 实测约 75%）；**单帧直裁**，不做多帧合成/补洞，避免动画/翻页重影。
- **教室页**：按深色列剖面找黑板，排除亮投影幕；data/3 的黑板是**上下两块**，`split_classroom_page` 在横梁中线拆成上/下两个板页，各自 OCR/提图。
- **空白半板**：`is_blank_split_panel` 用板内 5×5 白 top-hat 局部对比，排除 5 格边框/横梁；至少 2 个内部格对比 ≥6 才保留；缺失/被裁/遮挡不确定时保守保留。不要再用固定 `mean<52/std<22` 一刀切。
- **遮挡融合**：教室模式先用人形掩码外扩做安全边；再用**未外扩人形掩码 + 5px 边界**从真实帧补回安全边像素；所有帧都不可见的像素保留原帧，**不再填纯色**（data/3 b01e01_s02 实测纯色 6499px→未恢复 558px）。

### ② ASR：`steps/02_asr/`

- Qwen3-ASR-1.7B + ForcedAligner，`asr.json` 缓存；重跑很慢（2h 视频约 60min）。
- 除非要改转写，一般复用 `asr.json`。

### ③ 板级 OCR：`steps/03_ocr/`

- 每板一个 `board_ocr/<stem>.board_ocr.json`；`collect_board_ocr.py` 汇总。
- **旧板过滤**：只汇总当前 `boards.json` 中仍存在的板，忽略上一轮残留文件。
- **OCR 说明过滤**：短文本含“图片中…没有/未识别/未检测/无法/被大面积遮挡”视为说明，不是板书；⑤ 的 `ingest.py` 也做同样过滤（⑤ 直接读逐板文件）。
- **`[?]` 占位过滤**：整块板只返回 `[?]`/`[？]` 时视为空文本，不进入 `ocr.json`/`fuse.json`。b01e01_s02 只有手绘曲线、无文字，OCR 曾整板返回 `[?]`，已清理。
- 不要依赖 `ocr.pass1.json`；它可能是旧轮次。重跑 ③ 会同时更新终稿 `ocr.json`。

### ④ 手绘图：`steps/04_pictures/`

- 输入是 `boards/` 整板图，不是 `pictures/`。
- 检测器：
  - 黑板：`models/diagram_pages_yolo11s.pt` + `models/diagram_v7_yolo11s.pt`；
  - PPT：`models/diagram_ppt_yolo11s.pt`（`--diagram-ppt-model`，**v3，2026-11-17 重训**：973 张标注（label_app 人工框，426 框+623 负样本）以 v2 为底座微调 60 epochs，验证集 P=0.91/R=1.00/mAP50=0.976；图少讲次实测检出 4→45 框。旧权重备份 `models/diagram_ppt_yolo11s_v2_backup.pt`，训练目录 `runs/diagram/ppt_v3_labels3`）；
  - 分类器：`models/diagram_cls_v2.pt`（`figure/text`，阈值 0.10）。
- **模式分流**：PPT 页跳过粉笔文字擦除/启发式/全景/窗口/YOLOE，只用 PPT 检测器；`board_mode=ppt` 的图在 filter 中不受粉笔跨度/墨迹/AR 判据限制，只拒绝“几乎整页”。④b 对 PPT 只做 `is_figure`+图注+锚点，**不改像素**；④c 对 PPT 不美化/不矢量化。黑板仍走原精修/美化。
- **候选去重**：`deduplicate` 先按面积大→小保留，包含关系 ≥75% 的大框吞掉小框；再按 IoU ≥0.45 去重。
- 重要 bug 已修：`merge_window_clusters(_win + _std)` 曾用**未去重**的 `_std`，对无 window 的板把重复框重新塞回；现在只接收已去重 `candidates`。
- 分类器反样本：`fig_0007/0008/0009/0010/0011/0012/0023`（墨迹过少）、`fig_0032/0033`（意味不明）已加入训练；新模型对它们 `figure` 概率 ≤0.003，有效图仍保留。
- 注意：`fig_XXXX` 是每轮动态编号，不是稳定 ID；不要用旧编号当内容标识。
- **标注飞轮**：`eval/label_app.py`（浏览器拖框，8099 端口）→ `labels/labels.json` → `eval/train_diagram_detector.py`（组切分按讲次层、命名用全相对路径——旧版同名板互相覆盖 1075→192 张，已修）。重训即重复上图流程。

### ⑤ 互证 + 图去重：`steps/05_refine/`

- `ingest.py` 读取 `boards.json` + `board_ocr/`；过滤说明/占位符。
- `figures.py` 负责把图插进 `fuse.json`。
- 图去重规则（全局，保留**最早**）：
  1. 同一物理板组（`bXXXXX_sNN` 去后缀）+ 图注相同/相似 ≥0.45；
  2. 同一板 bbox 包含 ≥80%；
  3. 同一物理板组 64×64 灰度 MAE ≤10（低对比黑板 dHash 会失效；b01e01_s02/03/04 的 MAE 仅 5–7，dHash 27–32）；
  4. dHash ≤8 仅在**有视觉相似证据**时使用；
  5. 图注相同/相似不能单独判重，必须有视觉证据，避免同名不同图误删。
- 图注统一带来源前缀：`PPT：...` / `板书：...`；无模型图注时用锚点/具体类型兜底，禁止出现“板书手绘图（other）”。
- **已知限制**：内容几乎相同、时段不同的两页，去重保留更全的一页，另一页的讲解时间窗口不并入（data/3/2 3394–3750s 全屏课件 6 分钟窗口并入 3916–3946s 页）；⑤ 按板窗口对齐语音时该段对齐会偏移。
- **无板书降级**（`--audio-only`）：0 板讲次（口授课/考试课）按 ASR unit 纯语音切节出讲义，节标题带时间范围。run.sh 在 ③ 前自动检测 0 板并跳过 ③④。
- **幕布假板过滤**（`eval/filter_screen_boards.py`，在 ① 之后手动/脚本调用）：删 boards/ 里照片栏裁出的投影幕布、投屏桌面、讲台照——内容主屏已有清晰版。v1 颜色启发式（亮/蓝主导且绿板<40%、暗中性<40%）+ 讲次级绿板保护（绿板页 ≥2 才启用）；**黑蓝黑板 vs 深蓝幕布颜色不可分**（data/3/2 蓝占比 85~93%），这类讲次用 `--classifier runs/cls/blackboard_v1/weights/best.pt`（yolo11n-cls 二分类，data/3/2 验收 4/4）逐页判定。默认 dry-run，`--apply` 真删（同步删 board_ocr json）。

### ⑥ JSON→TeX：`steps/06_json_to_tex/`

- `table_safety.py`：只修**简单 `tabular`** 的列声明不足：连续多行比声明多列时补 `c` 列，保留所有单元格；复杂表/`multicolumn`/`multirow` 不动，单行异常不猜。
- `autoheal` 只应在真正源码错误时注释行；**缺字体/宏包属于资源问题，不能删正文**。
- 图号：正文里的“图 N”来自讲稿原话，和自动编号不一定对应；这是已知限制，不要靠手改编号。

### ⑦ TeX→PDF：`steps/07_tex_to_pdf/`

- `tex_to_pdf.py` 只编译，不改内容。
- 新增资源错误识别：`not loadable`/`TFM`/`font not found`/网络等 → 联网重试；仍失败则**失败退出**，不再 autoheal 注释正文。
- 表格修复在编译前执行；验证稿 `autoheal` 注释应保持 0。
- **`$$…\tag{N}$$` 无损修复**：⑥ 偶尔把 `\tag` 写进 `$$…$$`（amsmath 不允许），autoheal 会整条注释公式（data/3/7 一次丢 12 条）。编译前转成 `\begin{equation}…\end{equation}`（公式与编号无损保留）；对已注释的同类行撤销注释并转换。

---

## 5. 模型与关键文件

| 路径 | 用途 |
|---|---|
| `models/diagram_pages_yolo11s.pt` | 黑板图检测（页面域） |
| `models/diagram_v7_yolo11s.pt` | 黑板图检测（第二 detector） |
| `models/diagram_ppt_yolo11s.pt` | PPT 图检测（**v3**：973 标注微调，P0.91/R1.0/mAP0.976；v2 备份 `*_v2_backup.pt`） |
| `models/diagram_cls_v2.pt` | `figure/text` 裁片分类器；阈值 0.10 |
| `runs/cls/blackboard_v1/weights/best.pt` | 黑板/非黑板二分类（黑蓝板讲次幕布过滤用） |
| `steps/01_wholeboard_capture/boardscan.py` | ① 核心 |
| `steps/03_ocr/collect_board_ocr.py` | ③ 汇总与过滤 |
| `steps/04_pictures/extract_pictures.py` | ④ 候选生成/模式分流 |
| `steps/04_pictures/filter_pictures.py` | ④ 筛选 |
| `steps/04_pictures/refine_figures.py` | ④b 图注/纸面精修 |
| `steps/04_pictures/beautify.py` | ④c 美化/矢量化 |
| `steps/05_refine/figures.py` | ⑤ 图去重/嵌入 |
| `steps/06_json_to_tex/table_safety.py` | ⑥ 表格无损修复 |
| `steps/07_tex_to_pdf/tex_to_pdf.py` | ⑦ 编译 |
| `eval/filter_screen_boards.py` | 幕布假板过滤（dry-run 默认，--apply 真删） |
| `eval/label_app.py` | 手绘图标注服务（8099 端口） |
| `eval/train_diagram_detector.py` | 检测器重训（组切分按讲次层） |
| `eval/reproduce_data3.sh` | 干净复现入口 |
| `data/README.md` | data 目录结构 |

---

## 6. 当前验证结果（data/3 系列，2026-11-20）

data/3/2–3/18 十七讲全流程完成（3/16 考试课走无板书降级）：

- 讲次规模：40~100 板/讲（PPT 布局为主），成稿 12~36 页
- 图入稿（幕布过滤+检测器 v3 后）：3/8=27、3/10=23、3/11=39、3/12=23、3/14=13、3/18=12、3/17=7、3/2=22、3/4=25、3/5=26、3/9=23、3/13=25
- `autoheal`：除 3/10 有 1 行（⑥ 孤立公式片段）外全部为 0
- 幕布假板累计删除 66 页（7 个绿板讲次 52 页 + 8 个分类器讲次 14 页）
- data/3/16 考试课：0 板 → 降级路径出 2 页讲义（如实标注课堂事务/考试收尾）
- data/3/1（参照）：46 板 / 22 页 / 7 图，正式产物未动

检测器 v3 验证集：P=0.91 / R=1.00 / mAP50=0.976（72 图，15% 讲次组）
黑板二分类器验收：data/3/2 四页 4/4 正确

---

### ⑥ JSON→TeX：`steps/06_json_to_tex/`

- `table_safety.py`：只修**简单 `tabular`** 的列声明不足：连续多行比声明多列时补 `c` 列，保留所有单元格；复杂表/`multicolumn`/`multirow` 不动，单行异常不猜。
- `autoheal` 只应在真正源码错误时注释行；**缺字体/宏包属于资源问题，不能删正文**。
- 图号：正文里的“图 N”来自讲稿原话，和自动编号不一定对应；这是已知限制，不要靠手改编号。

### ⑦ TeX→PDF：`steps/07_tex_to_pdf/`

- `tex_to_pdf.py` 只编译，不改内容。
- 新增资源错误识别：`not loadable`/`TFM`/`font not found`/网络等 → 联网重试；仍失败则**失败退出**，不再 autoheal 注释正文。
- 表格修复在编译前执行；验证稿 `autoheal` 注释应保持 0。

---

## 5. 模型与关键文件

| 路径 | 用途 |
|---|---|
| `models/diagram_pages_yolo11s.pt` | 黑板图检测（页面域） |
| `models/diagram_v7_yolo11s.pt` | 黑板图检测（第二 detector） |
| `models/diagram_ppt_yolo11s.pt` | PPT 图检测（9 个标注 + 页面数据微调；30 张标注 7/9 命中，0 误报） |
| `models/diagram_cls_v2.pt` | `figure/text` 裁片分类器；阈值 0.10 |
| `steps/01_wholeboard_capture/boardscan.py` | ① 核心 |
| `steps/03_ocr/collect_board_ocr.py` | ③ 汇总与过滤 |
| `steps/04_pictures/extract_pictures.py` | ④ 候选生成/模式分流 |
| `steps/04_pictures/filter_pictures.py` | ④ 筛选 |
| `steps/04_pictures/refine_figures.py` | ④b 图注/纸面精修 |
| `steps/04_pictures/beautify.py` | ④c 美化/矢量化 |
| `steps/05_refine/figures.py` | ⑤ 图去重/嵌入 |
| `steps/06_json_to_tex/table_safety.py` | ⑥ 表格无损修复 |
| `steps/07_tex_to_pdf/tex_to_pdf.py` | ⑦ 编译 |
| `eval/reproduce_data3.sh` | 干净复现入口 |
| `data/README.md` | data 目录结构 |

---

## 6. 当前验证结果（data/3/1）

- 板页：46（32 PPT + 14 教室半板）
- OCR：46 板 / 37 区域，`[?]` 0
- 入稿图：7（`placed=7`，`appendix=0`，`deduped=2`）
- PDF：22 页
- `notes.tex` 中 `autoheal` 注释：0
- b01e01_s02：纯色填补已消除；仍有约 0.44% 像素在所有候选帧不可见，保留原帧而非伪造底色

干净复现（`data/3_repro`，复用 ASR、不手工拷贝）：

- 44→46 板、6 张图、22 页（早期版本）
- 板图逐字节一致；图裁片 5/6 逐字节一致
- 剩余 1 张差异来自 ④b 的 VLM `is_figure` 抖动，不是手工替换
- 彻底逐字节复现仍需固定 VLM 判断或缓存其输出

---

## 7. 测试

```bash
PY=~/venvs/scinote/bin/python
$PY -m unittest discover -s steps/01_wholeboard_capture -p 'test_*.py' -t steps/01_wholeboard_capture
$PY -m unittest discover -s steps/04_pictures -p 'test_*.py' -t steps/04_pictures
$PY -m unittest discover -s steps/05_refine/tests -p 'test_*.py' -t steps/05_refine/tests
$PY -m unittest discover -s steps/06_json_to_tex -p 'test_*.py' -t steps/06_json_to_tex
$PY -m unittest discover -s steps/07_tex_to_pdf/tests -p 'test_*.py' -t steps/07_tex_to_pdf/tests
```

最近已知：01 约 149 项、04 约 17 项、05 约 84 项（含 5 项纯音频降级）、06 约 52 项、07 约 8 项（含 4 项 `\tag` 修复）通过。改动后以实际输出为准。

---

## 8. 已知限制 / 未完成

1. **LLM/VLM 非确定性**：图注措辞、`is_figure` 判断可能变化；干净复现的图数/页数稳定，但个别图可能换成同主题另一张裁片。
2. **图号引用**：正文“如图 N 所示”来自讲稿原话，不保证与自动图号一致。
3. **遮挡不可恢复区域**：保留原始帧，不伪造笔画；该区域 OCR 可能不完整。
4. **去重时间窗口偏移**：内容几乎相同、时段不同的两页，去重保留更全的一页，另一页的讲解时间窗口不并入（data/3/2 3394–3750s → 3916–3946s）；⑤ 互证该段对齐会偏移，内容不丢。
5. **黑蓝黑板讲次仍有个别假板**：二分类器 conf 阈值 0.75 保守保留（如 data/3/2 曾有暗蓝幕布页漏删需人工复核）；彻底解决需补标难样本再训。
6. **⑥ 偶发输出缺陷**：`$$…\tag{}` 已无损修复；孤立公式片段、未加载命令（`\textcelsius`）仍会触发 autoheal 注释（data/3/17 曾 1 行），属内容级小缺陷。
7. **归档位置更新**：`/mnt/d/CS230/data_archive_2026-11-20`（本轮归档：诊断帧、cls 数据集、旧 runs）。旧归档 `/mnt/d/CS230/data_archive_2026-11-15` 若需回滚请先确认存在。不要直接 `rm -rf`。

---

## 9. 最近提交（main）

```text
ee3be23 ⑤ 无板书降级：0 板（口授课/考试课）自动切纯音频讲义
313078c 幕布过滤接入黑板二分类器，覆盖黑蓝板讲次
652076a 检测器 v3（973 张标注重训）+ 幕布假板过滤工具
83a1dd4 ① 校准兜底二：ROI 钉在照片栏黑板条时补左侧亮区 ROI
1d21b62 ⑦ 无损修复 $$…\tag{}$$ → equation 环境
82dad14 ① 修翻页瞬间丢页、空图崩溃与全屏课件误丢
63890de ① 修复纯 PPT 录屏课整段零出页
f5d0e3c Filter whole-board placeholder OCR output instead of treating [?] as text
```

---

## 10. 给下一个 agent 的建议流程

1. 先读本文件 + 受影响步骤的 README/测试。
2. `git status` 确认没有未提交改动；有则先判断归属。
3. 数据操作前确认路径：第 3 讲用 `data/3/1`。
4. 改代码 → 跑对应 unittest → 在独立目录跑受影响步骤 → 对照现有产物。
5. 不手工修 `notes.tex`/`pictures.json`/`boards.json`/PDF；如确需修，改代码并重跑。
6. 提交前 `git diff --check`；提交信息说明“改了什么/验证了什么/仍有什么限制”。
7. 大体积/版权数据只留在 `data/`，不提交。

---

## 11. WebUI 服务化（批次 1，2026-11-20）

目标：把 WebUI 的讲义任务从 Server 线程拆成独立 Worker + SQLite 队列；浏览器关闭或 API Server 重启不影响已启动的 Worker。

```bash
cd webui
./run.sh            # API Server + 静态前端；run.sh 默认 WEBUI_QUEUE=1
./run_worker.sh     # 另开终端：单 GPU 流水线 Worker
```

- 队列 DB：`~/lecture2tex-webui/queue.sqlite3`（Linux FS，WAL；`WEBUI_QUEUE_DB` 覆盖）。
- 表：`uploads / jobs / job_stages / job_events`；事件自增 ID 游标，`GET /api/jobs/{id}?after=N`。
- `POST /api/jobs` 的 notes/summary 都入队并返回 202；`WEBUI_QUEUE=0` 时 summary 才走旧内存 JobManager。
- Worker：`webui/worker.py`，`claim_next` 短事务 + 30s 租约、5s 心跳；取消写 `cancel_requested`；失败/取消/中断用 `/retry` 开新 attempt。
- 每次执行目录：`webui/outputs/<job_id>/work/`；PDF 在 `work/build/notes.pdf`。
- `WEBUI_QUEUE=0 ./run.sh` 可回退旧内存执行。
- 实测 data/4（8m）3m39s；data/3/2（2h）45.5m/26 页；data/3/16（2h，0 板）10m36s/2 页，audio-only 降级成功。
- 当前限制：单 Worker/单 GPU；阶段级复用：Worker 在阶段切换写 `work/.pipeline_manifest.json`（已完成步骤/视频指纹/backend+mode/关键产物 SHA-256），重试按 SKIP 从对应阶段续跑；任一哈希或参数不匹配则整条重跑；Worker 被杀后任务需显式 retry；事件/任务归属已按 owner 隔离（队列任务）；`WEBUI_QUEUE=0` 的旧 summary 任务仍未隔离。
- 浏览器刷新：`tests.test_browser_queue`（Playwright/Chromium，缺浏览器自动 skip）；测试：`python -m unittest tests.test_queue tests.test_integration tests.test_browser_queue`（其余全量测试中 `test_upload.test_over_limit_rejected` 在 Python 3.14 偶发 BrokenPipe，属既有 flaky）。
