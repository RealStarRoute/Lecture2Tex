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

`data/` 顶层严格为 10 个目录：

```text
data/
├── 1/ … 9/     九个讲次
├── test/       回归夹具
└── README.md
```

第 3 讲特殊：`data/3/` 只包含 `1/`，实际工作目录是 `data/3/1/`。

| 目录 | 当前内容 | PDF |
|---|---|---|
| `1/` | 完整成稿（旧完整版，8 页） | `build/notes.pdf` |
| `2/` | 原 `2_e2e` 完整成稿（10 页） | `build/notes.pdf` |
| `3/1/` | 最新 PPT+上下分板教室黑板成稿（22 页，46 板，7 图） | `build/notes.pdf` |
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
  - PPT：`models/diagram_ppt_yolo11s.pt`（`--diagram-ppt-model`）；
  - 分类器：`models/diagram_cls_v2.pt`（`figure/text`，阈值 0.10）。
- **模式分流**：PPT 页跳过粉笔文字擦除/启发式/全景/窗口/YOLOE，只用 PPT 检测器；`board_mode=ppt` 的图在 filter 中不受粉笔跨度/墨迹/AR 判据限制，只拒绝“几乎整页”。④b 对 PPT 只做 `is_figure`+图注+锚点，**不改像素**；④c 对 PPT 不美化/不矢量化。黑板仍走原精修/美化。
- **候选去重**：`deduplicate` 先按面积大→小保留，包含关系 ≥75% 的大框吞掉小框；再按 IoU ≥0.45 去重。
- 重要 bug 已修：`merge_window_clusters(_win + _std)` 曾用**未去重**的 `_std`，对无 window 的板把重复框重新塞回；现在只接收已去重 `candidates`。
- 分类器反样本：`fig_0007/0008/0009/0010/0011/0012/0023`（墨迹过少）、`fig_0032/0033`（意味不明）已加入训练；新模型对它们 `figure` 概率 ≤0.003，有效图仍保留。
- 注意：`fig_XXXX` 是每轮动态编号，不是稳定 ID；不要用旧编号当内容标识。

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
- 当前 `data/3/1`：7 张入稿图，`placed=7`、`appendix=0`。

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
```

最近已知：01 约 149 项、04 约 17 项、05 约 79 项、06 约 52 项通过。改动后以实际输出为准。

---

## 8. 已知限制 / 未完成

1. **LLM/VLM 非确定性**：图注措辞、`is_figure` 判断可能变化；干净复现的图数/页数稳定，但个别图可能换成同主题另一张裁片。
2. **data/7/8/9 尚未跑 ⑥⑦**，只有采集/提图。
3. **PPT 检测器**在 30 张标注上 7/9 命中，仍有 2 张漏检；继续改模型前先补标注。
4. **图号引用**：正文“如图 N 所示”来自讲稿原话，不保证与自动图号一致。
5. **遮挡不可恢复区域**：保留原始帧，不伪造笔画；该区域 OCR 可能不完整。
6. **`data/2` 是旧完整版 `2_e2e`**，不是最新 v2 板图；v2 板图已归档。
7. **不要直接 `rm -rf data/*_v2`**：先查归档；当前归档在 `/mnt/d/CS230/data_archive_2026-11-15`。

---

## 9. 最近提交（main）

```text
f5d0e3c Filter whole-board placeholder OCR output instead of treating [?] as text
8da5cac Recover classroom mask halos from real frames without solid colour fill
961ceee Improve blank-panel filtering, visual dedup safety and lossless TeX repair
7dbb5c7 ① 过滤空白教室半板；⑤ 同物理板缩略图 MAE 去重
d6e7354 ① 教室黑板按上下两块分板
392292e ④ 修同一块板重复图：嵌套框去重 + 不再把未去重候选塞回
1993120 新增 eval/reproduce_data3.sh
80d6ea1 ④/⑤ 反样本重训分类器 + 全局“只留最早一张”去重
0e40f73 测试：图注统一加来源前缀后更新断言
a2af3fc ⑤ 图注加来源，兜底具体化
d425135 ④/⑤ 图分流收尾：PPT 只写图注不改图；相邻时间去重
098c89c ③/⑤ 清理“没有黑板”的 OCR 说明
562280f ①/④ PPT 单帧直裁、深色 PPT 结构判据、04 模式标记修复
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
