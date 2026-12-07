# AGENTS.md — 讲义生成项目共用上下文

> 最后更新：2026-12-07
> 读者：所有在本仓库工作的 agent / 维护者。  
> 目的：一次读完就知道项目怎么跑、数据在哪、最近改过什么、哪些坑不能再踩。  
> 本文件是当前操作事实；根目录其他优化记录/报告可能早于本文件。

\---

## 0\. 红线与工作规则

- **问答、调研和纯规划**由 Codex 直接处理。
- **编程、修复和测试实施**由 Codex 确定范围、派工和验收，DeepSeek 负责实现和自测。派工使用本机的 `deepseek-worker` 技能，执行通道沿用现有 `dsh-bridge`。
- 用户对当前任务明确指定执行方式时，按用户的要求执行。

1. **不改手工产物**：`notes.tex`、`pictures.json`、`boards.json`、PDF 都是流水线产物。发现问题修代码后重跑，不要手工改 JSON/TeX/图片来“修好”。
2. **不覆盖正式数据**：验证先放独立目录（如 `data/3\_fusion\_check`、`data/3\_quality\_check`）。正式目录只通过 `run.sh` 更新。
3. **删除前先归档**：低版本、实验目录、旧日志移到 `/mnt/d/CS230/data\_archive\_2026-11-15/`，不要直接 `rm -rf`。
4. **data/ 不进 git**：课程视频和产物受版权保护；`data/` 被 `.gitignore` 忽略。唯一例外是 `data/README.md`。
5. **绝不打印 API key**：`steps/03\_ocr/api\_config.json` 被忽略，key 只留在本地。
6. **改完必须跑对应测试**，至少跑受影响步骤的 unittest（见 §7）。
7. **所有课程目录按「课程名 / 连续数字讲次」组织**（如 `data/信物/1`、`data/数学分析/3`、`data/高等代数/1`），课程顶层只是容器。
8. 文档、提交信息用中文；提交里不要带 `data/`、模型缓存、密钥。

\---

## 1\. 仓库与环境

|项|值|
|-|-|
|仓库|当前 Git 工作树根目录（`git rev-parse --show-toplevel`）|
|远端|`https://github.com/RealStarRoute/Lecture2Tex`（main）|
|Python|`\~/venvs/scinote/bin/python`|
|TeX 引擎|`\~/bin/tectonic`|
|ASR venv|`\~/venvs/asr`（Qwen3-ASR）|
|OCR 视觉|`steps/03\_ocr/api\_config.json`（gitignored）|
|文本模型|`DeepSeek-V4.1-Flash`（云端）|
|视觉模型|`GLM-4.6V` / `GLM-4V`（云端；`GLM-4.6V` 有时 reasoning 吃光 token，回退 GLM-4V）|

推送到 GitHub 用 WSL 的 `git push origin main` 通常可用；Windows git 必要时加 `-c http.proxy=`。提交身份：`RealStarRoute <2559971910@qq.com>`。

\---

## 2\. 全链路入口

### 2.1 命令

```bash
./run.sh <workdir> <video> --OCRapi --TEXapi
./run.sh data/信物/1 1.mp4 --OCRapi --TEXapi
SKIP=1,2 ./run.sh data/信物/1 1.mp4 --OCRapi --TEXapi
```

### 2.2 实际步骤编号与 SKIP

界面显示 1/7…7/7，但 `SKIP` 使用内部 1–9（其中 6 保留、9 为 ⑥b 内容校验）：

|SKIP 编号|步骤|说明|
|-|-|-|
|1|① 整板采集 + 幕布过滤|`boardscan.py` + `eval/filter\_screen\_boards.py`|
|2|② ASR|Qwen3-ASR + 内置离线 Silero VAD；有 `asr.json` 时可跳过|
|3|③ 板级 OCR|两轮：pass1 + 终稿 + 视觉仲裁（仅 API 且未跳过 2 时两轮）|
|4|④ 手绘图提取|extract → filter → refine → beautify / 重绘 Critic 闭环|
|5|⑤ OCR×ASR 互证 + 嵌图|生成 `fuse.json`；旧“6”已并入这里；支持 0 板 `--audio-only`|
|6|未使用|保留编号|
|7|⑥ JSON→TeX|生成 `notes.tex`（含 `tex\_clean.py` 与 `figure\_numbering.py`）|
|8|⑦ TeX→PDF|生成本地 PDF|
|9|⑥b 内容校验与局部纠错|`steps/06b\_content\_review/content\_review.py`（位于 ⑥ 与 ⑦ 之间）|

常见组合：

* `SKIP=1,2`：复用板图和 ASR，只重跑 ③–⑦（含 ⑥b）。
* `SKIP=1,2,3,4`：只重跑 ⑤⑥⑥b⑦。
* `SKIP=1,2,3,4,5`：只重跑 ⑥⑥b⑦。
* `SKIP=9`：仅调试时跳过 ⑥b 内容校验。
* 跳过 2 时 `TWO\_PASS=0`，只跑终稿 OCR；⑤ 直接读 `board\_ocr/`。
* 另提供 Python 显式 DAG 编排器 `pipeline\_dag.py`（支持 `--dry-run` / `--audio-only` / `--events-file`）与基于内容哈希的增量重跑器 `run\_incremental.py`。

### 2.3 常用开关

|环境变量 / 参数|作用|
|-|-|
|`OCR\_BACKEND`|`api`（默认）/`local`；用 `--OCRapi`/`--OCRlocal` 设置|
|`TEX\_BACKEND`|`api`/`local`；用 `--TEXapi`/`--TEXlocal`|
|`--audio-only`|跳过 ①③④，按 0 板纯音频模式直接生成讲义|
|`SKIP`|上述 1–9 跳步|
|`PARALLEL\_PIPELINE`|默认 `1`（开启 `①‖②` 与 `③‖④` 阶段并行）；设 `0` 回退严格串行|
|`FILTER\_SCREEN\_BOARDS`|默认 `1`（在 ① 后自动运行幕布假板过滤）；设 `0` 关闭|
|`ARBITRATE`|默认 `1`（API 两轮 OCR 后运行视觉仲裁）；设 `0` 关闭|
|`FIG\_REFINE=0`|关闭 ④b 图注/纸面精修|
|`FIG\_BEAUTIFY=0`|关闭 ④c 美化/矢量化|
|`REFINE=0`|关闭 ⑤（⑥ 会找不到 fuse.json）|
|`CONTENT\_REVIEW=0`|⑥b 降级：照常评审并出报告，但不阻断 ⑦ 编译|
|`CONTENT\_PATCH=0`|⑥b 只出报告，不执行局部纠错补丁|
|`START\_LLM` / `KEEP\_LLM`|本地 llama-server 生命周期|

### 2.4 复现脚本

```bash
./eval/reproduce\_data3.sh data/3/1/3.mp4 data/3\_repro data/3/1/asr.json
# 不传 asr.json 则连 ②ASR 一起跑
```

脚本不手工拷贝板图/图片；结束打印板数/真图数/入稿图数。

\---

## 3\. 当前数据布局

`data/` 按「课程名 / 连续数字讲次（`1`, `2`, `3`…）」组织，共 4 门课 + 回归测试目录 `test/`（新上传自动在对应课程下顺编续号）：

```text
data/
├── 信物/          1…18（《信息科学中的物理学（上）》，原 data/3）
├── 数学分析/      1…5（原 data/8, 9, 1, 2, 7 按 Lecture 2/5/8/9/12 顺序编号）
├── 高等数学/      1…2（宋浩《高等数学》，原 data/5, 6）
├── 高等代数/      1（原 data/10/1）
├── test/          回归夹具（含短切片测试样本 short\_lecture\_4，原 data/4）
└── README.md
```

### `data/信物/` 各讲状态（原 `data/3/`，全部完成 ①–⑦）

|目录|日期|板|PDF 页|图|说明|
|-|-|-|-|-|-|
|`信物/1`|参照讲|46|22|7|旧参照版，正式产物未动|
|`信物/2`|09-09|40|20|22|① 三轮修复的来源讲|
|`信物/3`|09-14|54|28|10||
|`信物/4`|09-16|34|30|25||
|`信物/5`|09-21|36|31|26||
|`信物/6`|09-23|48|26|9||
|`信物/7`|09-28|56|15|7|幕布过滤+v3 重跑|
|`信物/8`|09-30|65|26|27|幕布过滤+重跑|
|`信物/9`|10-12|49|36|23|分类器过滤+重跑|
|`信物/10`|10-14|56|24|23||
|`信物/11`|10-19|72|30|39||
|`信物/12`|10-21|59|28|23||
|`信物/13`|10-26|46|25|25|分类器过滤+重跑|
|`信物/14`|10-28|91|26|13||
|`信物/15`|11-02|40|16|0|校准兜底二的来源讲|
|`信物/16`|11-04|0|2|0|**考试课**：无板书降级路径实测|
|`信物/17`|11-09|56|15|7||
|`信物/18`|11-11|81|24|12||

（板数为幕布假板过滤后的保留数；诊断帧、cls 数据集、旧训练目录已归档至 `/mnt/d/CS230/data\_archive\_2026-11-20`。）

### 其余课程与测试目录

|目录|原路径|当前内容|PDF|
|-|-|-|-|
|`数学分析/1`|原 `8/`|Lecture 2 集合论：整板采集 + 提图（40 板）|无|
|`数学分析/2`|原 `9/`|Lecture 5 上确界原理：整板采集 + 提图（30 板）|无|
|`数学分析/3`|原 `1/`|Lecture 8 Cauchy 准则：完整成稿（8 页）|`build/notes.pdf`|
|`数学分析/4`|原 `2/`|Lecture 9 Heine-Borel 紧集：完整成稿（10 页，无 `.mp4`）|`build/notes.pdf`|
|`数学分析/5`|原 `7/`|Lecture 12 函数极限与连续：整板采集 + 提图（30 板）|无|
|`高等数学/1`|原 `5/`|宋浩《高等数学 2.0》第一讲（34m，旧行级，18 页）|`notes.pdf`|
|`高等数学/2`|原 `6/`|宋浩《高等数学》极限与导数（51m，旧行级，33 页）|`notes.pdf`|
|`高等代数/1`|原 `10/1/`|域与数域、纠错码、数域与多项式（双黑板，13 页）|`build/notes.pdf`|
|`test/short\_lecture\_4`|原 `4/`|宋浩高数第一讲 8 分钟短切片回归测试样本（3 页）|`notes.pdf`|
|`test/`|`test/`|小样本、图片、ASR 夹具|—|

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
/mnt/d/CS230/data\_archive\_2026-11-15/
```

包括 `1\_off2/`、`1\_v2/`、`2\_old/`、`2\_v2\*/`、`3\_\*` 校验目录、`4\_v2/`…`9\_v2/`、`\_parked/`，以及各讲内部 `boards\_v1/`、`notes2.\*`、`fuse.prev.\*`、`board\_ocr\_pass1/`、旧运行日志等。归档约 3.9 GB，可回滚。

\---

## 4\. 关键实现与已做的修改

### ① 整板采集：`steps/01\_wholeboard\_capture/boardscan.py`

* `calibrate` → ffmpeg 无损 1 fps 粗扫（960 宽，多 worker）→ 版面分段 → 分页 → 渲染/去重（去重保留合并后的多时间窗 `time\_spans`）。
* `scan.npz` 缓存 schema 3：`ink/dark/occ/nb/gmean/gray`；支持 `--reuse-scan`。
* **布局模式**（`layout\_modes`）：按画面 60%–85% 宽度内的**竖直亮度断崖**判断 PPT 录屏布局；断崖 >80 且右侧 <120 为 PPT。不再用绝对亮度。
* **校准兜底一**（data/3/2 实测）：纯 PPT 录屏课检测器只认出照片栏小幕布（<2% 门槛）时 ROI 为空 → 按列亮度断崖裁掉右侧照片栏、ROI 内重算板面颜色；无断崖才退回整幅。
* **校准兜底二**（data/3/15 实测）：ROI 钉在照片栏黑板条（左侧 30% 画面覆盖率 <50%）时，补一个断崖左侧的全高 ROI 并重算颜色；断崖左侧的旧 ROI 丢弃（假板）。
* **slide 翻页信号**：灰度直方图距离之外补「旧内容消失率」与「内容大幅重组（Jaccard ≥0.55）」——纯文字白底 PPT 页间直方图几乎不动，25 次翻页曾整段漏掉。pick 帧内容不足时改取本页时段内 dark 最多的一帧（翻页瞬间旧页已撤、新页未显）。
* **空板过滤**（classroom 分支）：黑板条内墨迹 <40 格时，有亮底大块转 slide 取课件页，否则丢页。
* **防御**：`slide\_bbox` 深色列搜索可能落到亮块左侧产生 x1≤x0 乱序框 → 返回 None；deliver 对无序 rect 页兜底过滤（写盘会崩）。
* **PPT 页**：只裁左侧投影区，右边界由右侧栏目分界线决定（data/3 实测约 75%）；**单帧直裁**，不做多帧合成/补洞，避免动画/翻页重影。
* **教室页**：按深色列剖面找黑板，排除亮投影幕；data/3 的黑板是**上下两块**，`split\_classroom\_page` 在横梁中线拆成上/下两个板页，各自 OCR/提图。
* **空白半板**：`is\_blank\_split\_panel` 用板内 5×5 白 top-hat 局部对比，排除 5 格边框/横梁；至少 2 个内部格对比 ≥6 才保留；缺失/被裁/遮挡不确定时保守保留。不要再用固定 `mean<52/std<22` 一刀切。
* **遮挡融合**：教室模式先用人形掩码外扩做安全边；再用**未外扩人形掩码 + 5px 边界**从真实帧补回安全边像素；所有帧都不可见的像素保留原帧，**不再填纯色**（data/3 b01e01\_s02 实测纯色 6499px→未恢复 558px）。

### ② ASR：`steps/02\_asr/`

* Qwen3-ASR-1.7B + ForcedAligner + **随库内置离线 Silero VAD**，支持中/英自动语种检测；旧 Whisper 文件已彻底移除。
* `asr.json` 缓存；重跑较慢（2h 视频约 60min），除非要改转写，一般复用 `asr.json`。

### ③ 板级 OCR：`steps/03\_ocr/`

* 每板一个 `board\_ocr/<stem>.board\_ocr.json`；`collect\_board\_ocr.py` 汇总。
* **旧板过滤**：只汇总当前 `boards.json` 中仍存在的板，忽略上一轮残留文件。
* **OCR 说明过滤**：短文本含“图片中…没有/未识别/未检测/无法/被大面积遮挡”视为说明，不是板书；⑤ 的 `ingest.py` 也做同样过滤（⑤ 直接读逐板文件）。
* **`\[?]` 占位过滤**：整块板只返回 `\[?]`/`\[？]` 时视为空文本，不进入 `ocr.json`/`fuse.json`。b01e01\_s02 只有手绘曲线、无文字，OCR 曾整板返回 `\[?]`，已清理。
* 不要依赖 `ocr.pass1.json`；它可能是旧轮次。重跑 ③ 会同时更新终稿 `ocr.json`。

### ④ 手绘图：`steps/04\_pictures/`

* 输入是 `boards/` 整板图，不是 `pictures/`。
* 检测器：

  * 黑板：`models/diagram\_pages\_yolo11s.pt` + `models/diagram\_v7\_yolo11s.pt`；
  * PPT：`models/diagram\_ppt\_yolo11s.pt`（`--diagram-ppt-model`，**v3，2026-11-17 重训**：973 张标注（label\_app 人工框，426 框+623 负样本）以 v2 为底座微调 60 epochs，验证集 P=0.91/R=1.00/mAP50=0.976；图少讲次实测检出 4→45 框。旧权重备份 `models/diagram\_ppt\_yolo11s\_v2\_backup.pt`，训练目录 `runs/diagram/ppt\_v3\_labels3`）；
  * 分类器：`models/diagram\_cls\_v2.pt`（`figure/text`，阈值 0.10）。
* **模式分流**：PPT 页跳过粉笔文字擦除/启发式/全景/窗口/YOLOE，只用 PPT 检测器；`board\_mode=ppt` 的图在 filter 中不受粉笔跨度/墨迹/AR 判据限制，只拒绝“几乎整页”。④b 对 PPT 只做 `is\_figure`+图注+锚点，**不改像素**；④c 对 PPT 不美化/不矢量化。黑板仍走原精修/美化。
* **候选去重**：`deduplicate` 先按面积大→小保留，包含关系 ≥75% 的大框吞掉小框；再按 IoU ≥0.45 去重。
* 重要 bug 已修：`merge\_window\_clusters(\_win + \_std)` 曾用**未去重**的 `\_std`，对无 window 的板把重复框重新塞回；现在只接收已去重 `candidates`。
* 分类器反样本：`fig\_0007/0008/0009/0010/0011/0012/0023`（墨迹过少）、`fig\_0032/0033`（意味不明）已加入训练；新模型对它们 `figure` 概率 ≤0.003，有效图仍保留。
* 注意：`fig\_XXXX` 是每轮动态编号，不是稳定 ID；不要用旧编号当内容标识。
* **标注飞轮**：`eval/label\_app.py`（浏览器拖框，8099 端口）→ `labels/labels.json` → `eval/train\_diagram\_detector.py`（组切分按讲次层、命名用全相对路径——旧版同名板互相覆盖 1075→192 张，已修）。重训即重复上图流程。
* **PPT 清理与手绘重绘闭环**：新增 PPT 截图 vs 手绘图视觉判别与边缘残字擦除（`ppt\_cleaner.py` / `ppt\_edge\_clean.py`）；黑板手绘图支持 ASR 语境增强的出版级重绘与 TikZ/SVG Critic 闭环（`diagram\_redraw.py` / `tikz\_critic.py` / `image\_api.py`：分类隔离提示词、多色粉笔保色白底、双模型分流修补 + Render-and-Compare Critic）。

### ⑤ 互证 + 图去重：`steps/05\_refine/`

* `ingest.py` 读取 `boards.json` + `board\_ocr/`；过滤说明/占位符。
* `figures.py` 负责把图插进 `fuse.json`。
* 图去重规则（全局，保留**最早**）：

  1. 同一物理板组（`bXXXXX\_sNN` 去后缀）+ 图注相同/相似 ≥0.45；
  2. 同一板 bbox 包含 ≥80%；
  3. 同一物理板组 64×64 灰度 MAE ≤10（低对比黑板 dHash 会失效；b01e01\_s02/03/04 的 MAE 仅 5–7，dHash 27–32）；
  4. dHash ≤8 仅在**有视觉相似证据**时使用；
  5. 图注相同/相似不能单独判重，必须有视觉证据，避免同名不同图误删。
* 图注统一带来源前缀：`PPT：...` / `板书：...`；无模型图注时用锚点/具体类型兜底，禁止出现“板书手绘图（other）”。
* **多时间窗对齐与重绘产物继承**：嵌图对齐已支持去重合并的多时间窗口（`board.time\_spans`）；同图去重自动继承手绘重绘产物（`image\_redraw`），避免重绘图丢失。
* **无板书降级**（`--audio-only`）：0 板讲次（口授课/考试课）按 ASR unit 纯语音切节出讲义，节标题带时间范围。run.sh 在 ③ 前自动检测 0 板并跳过 ③④。
* **幕布假板过滤**（`eval/filter\_screen\_boards.py`，已默认集成进 `run.sh` 阶段 ① 之后，`FILTER\_SCREEN\_BOARDS=0` 可关）：删 boards/ 里照片栏裁出的投影幕布、投屏桌面、讲台照，并扩展几何过滤覆盖全景双幕布与半高摄像头假 PPT 页。v1 颜色启发式（亮/蓝主导且绿板<40%、暗中性<40%）+ 讲次级绿板保护（绿板页 ≥2 才启用）；黑蓝黑板 vs 深蓝幕布可选 `--classifier` 二分类逐页判定。默认 dry-run，`--apply` 真删（同步删 board\_ocr json）。

### ⑥ JSON→TeX：`steps/06\_json\_to\_tex/`

* `tex\_clean.py`：拆分出的确定性排版清洗模块（含多余板书下划线清理、行间排版统一、课堂事务杂讯清洗与档 2 公式补录严控）。
* `table\_safety.py`：只修**简单 `tabular`** 的列声明不足：连续多行比声明多列时补 `c` 列，保留所有单元格；复杂表/`multicolumn`/`multirow` 不动，单行异常不猜。
* `figure\_numbering.py`：自动同步正文图号引用（覆盖图前/图后引用与 TikZ 图）并注入 `\label{fig:K}` 锚点。
* **渐进式实时预览**：配合 WebUI 在生成阶段输出 ASR 转写大纲与逐节 KaTeX 流式渲染，避免长任务黑盒等待。
* `autoheal` 只应在真正源码错误时注释行；**缺字体/宏包属于资源问题，不能删正文**。

### ⑥b 内容校验与局部纠错：`steps/06b\_content\_review/`

* **核心引擎**：`proofgrader\_lite.py` + `content\_review.py`（位于 ⑥ 与 ⑦ 之间，`SKIP=9` 跳过），对 `notes.tex`（+ `fuse.json`）做分块多路独立评审（默认 `decompose-then-judge`，支持严格共识与定点复核），跨块注入前文符号与定理账本（Symbol & Theorem Ledger）。
* **轻量确定性符号验算**：`sympy\_check.py` 对 `formula\_error` 引文中的纯代数/三角/根式等式做本地 SymPy 验算，拦截把正确恒等式误报为错误的「错改对」（缺 `sympy` 时优雅降级）。
* **最小单元局部纠错**：`local\_patch.py` 仅修改共识错误所在最小单元，写入暂存副本并复查改动区 ± 邻近上下文，通过后原子替换 `notes.tex`；仍有共识问题时默认阻断 ⑦ 编译（`CONTENT\_REVIEW=0` 可降级放行，WebUI 亦支持忽略争议继续编译或行内微调 TeX 重编）。

### ⑦ TeX→PDF：`steps/07\_tex\_to\_pdf/`

* `tex\_to\_pdf.py` 只编译，不改内容。
* 新增资源错误识别：`not loadable`/`TFM`/`font not found`/网络等 → 联网重试；仍失败则**失败退出**，不再 autoheal 注释正文。
* 表格修复在编译前执行；验证稿 `autoheal` 注释应保持 0。
* **`$$…\\tag{N}$$` 无损修复**：⑥ 偶尔把 `\\tag` 写进 `$$…$$`（amsmath 不允许），autoheal 会整条注释公式（data/3/7 一次丢 12 条）。编译前转成 `\\begin{equation}…\\end{equation}`（公式与编号无损保留）；对已注释的同类行撤销注释并转换。

\---

## 5\. 模型与关键文件

|路径|用途|
|-|-|
|`models/diagram\_pages\_yolo11s.pt`|黑板图检测（页面域）|
|`models/diagram\_v7\_yolo11s.pt`|黑板图检测（第二 detector）|
|`models/diagram\_ppt\_yolo11s.pt`|PPT 图检测（**v3**：973 标注微调，P0.91/R1.0/mAP0.976；v2 备份 `\*\_v2\_backup.pt`）|
|`models/diagram\_cls\_v2.pt`|`figure/text` 裁片分类器；阈值 0.10|
|`models/blackboard\_cls.pt`|黑板/非黑板二分类（可选，黑蓝板讲次幕布过滤用；原 `runs/cls/blackboard\_v1/weights/best.pt` 已不在当前工作区，缺失时自动退回绿板颜色启发式保护）|
|`pipeline\_dag.py`|Python 显式 DAG 编排器与 JSONL 事件流（与 `run.sh` 阶段/并行/SKIP 1–9 对齐）|
|`run\_incremental.py`|按内容哈希决定重跑步骤的增量编排器|
|`steps/01\_wholeboard\_capture/boardscan.py`|① 核心|
|`steps/02\_asr/asr\_qwen.py`|② Qwen3-ASR + 内置离线 Silero VAD|
|`steps/03\_ocr/collect\_board\_ocr.py`|③ 汇总与过滤|
|`steps/04\_pictures/extract\_pictures.py`|④ 候选生成/模式分流|
|`steps/04\_pictures/filter\_pictures.py`|④ 筛选|
|`steps/04\_pictures/refine\_figures.py`|④b 图注/纸面精修|
|`steps/04\_pictures/beautify.py`|④c 美化/矢量化|
|`steps/04\_pictures/diagram\_redraw.py`|④ 手绘重绘 + Critic 闭环（配套 `tikz\_critic.py` / `image\_api.py`）|
|`steps/05\_refine/figures.py`|⑤ 图去重/多时间窗对齐/嵌入|
|`steps/06\_json\_to\_tex/tex\_clean.py`|⑥ 确定性排版清洗|
|`steps/06\_json\_to\_tex/figure\_numbering.py`|⑥ 图号同步与 `\label{fig:K}` 锚点注入|
|`steps/06\_json\_to\_tex/table\_safety.py`|⑥ 表格无损修复|
|`steps/06b\_content\_review/content\_review.py`|⑥b 内容校验与局部纠错入口（配套 `proofgrader\_lite.py` / `local\_patch.py` / `sympy\_check.py`）|
|`steps/07\_tex\_to\_pdf/tex\_to\_pdf.py`|⑦ 编译|
|`eval/filter\_screen\_boards.py`|幕布假板过滤（dry-run 默认，--apply 真删）|
|`eval/quality\_scorecard.py`|端到端 5 维质量评分卡（`quality\_report.json`）|
|`eval/bench\_06b\_regression.py`|跨学科 06/06b 一键回归评测|
|`eval/run\_all\_tests.sh`|一键全链路单元测试与脚本语法检查|
|`eval/label\_app.py`|手绘图标注服务（8099 端口）|
|`eval/train\_diagram\_detector.py`|检测器重训（组切分按讲次层）|
|`eval/reproduce\_data3.sh`|干净复现入口|
|`data/README.md`|data 目录结构|

\---

## 6\. 当前验证结果（data/3 系列，2026-11-20）

data/3/2–3/18 十七讲全流程完成（3/16 考试课走无板书降级）：

* 讲次规模：40\~100 板/讲（PPT 布局为主），成稿 12\~36 页
* 图入稿（幕布过滤+检测器 v3 后）：3/8=27、3/10=23、3/11=39、3/12=23、3/14=13、3/18=12、3/17=7、3/2=22、3/4=25、3/5=26、3/9=23、3/13=25
* `autoheal`：除 3/10 有 1 行（⑥ 孤立公式片段）外全部为 0
* 幕布假板累计删除 66 页（7 个绿板讲次 52 页 + 8 个分类器讲次 14 页）
* data/3/16 考试课：0 板 → 降级路径出 2 页讲义（如实标注课堂事务/考试收尾）
* data/3/1（参照）：46 板 / 22 页 / 7 图，正式产物未动

检测器 v3 验证集：P=0.91 / R=1.00 / mAP50=0.976（72 图，15% 讲次组）
黑板二分类器验收：data/3/2 四页 4/4 正确

\---

## 7\. 测试

推荐使用一键全链路测试脚本（覆盖脚本语法、`pipeline\_dag`、`01`–`07`、`06b` 及 `client` 核心套件）：

```bash
./eval/run\_all\_tests.sh
```

也可按模块单独运行：

```bash
PY=\~/venvs/scinote/bin/python
$PY -m unittest test\_pipeline\_dag
$PY -m unittest discover -s steps/01\_wholeboard\_capture -p 'test\_\*.py' -t steps/01\_wholeboard\_capture
$PY -m unittest discover -s steps/02\_asr -p 'test\_\*.py' -t steps/02\_asr
$PY -m unittest discover -s steps/03\_ocr -p 'test\_\*.py' -t steps/03\_ocr
$PY -m unittest discover -s steps/04\_pictures -p 'test\_\*.py' -t steps/04\_pictures
$PY -m unittest discover -s steps/05\_refine/tests -p 'test\_\*.py' -t steps/05\_refine/tests
$PY -m unittest discover -s steps/06\_json\_to\_tex -p 'test\_\*.py' -t steps/06\_json\_to\_tex
$PY -m unittest discover -s steps/06b\_content\_review/tests -p 'test\_\*.py' -t steps/06b\_content\_review/tests
$PY -m unittest discover -s steps/07\_tex\_to\_pdf/tests -p 'test\_\*.py' -t steps/07\_tex\_to\_pdf/tests
```

注：`steps/06b\_content\_review/tests/test\_run\_sh.py` 需要本地 `tectonic`，`eval/run\_all\_tests.sh` 会在未检测到 `tectonic` 时自动跳过该文件并照常跑其余 4 个 06b 套件。改动后以实际输出为准。

\---

## 8\. 已知限制 / 未完成

1. **LLM/VLM 非确定性**：图注措辞、`is\_figure` 判断可能变化；干净复现的图数/页数稳定，但个别图可能换成同主题另一张裁片。
2. **复杂口语图号引用**：`figure\_numbering.py` 已覆盖大部分图前/图后引用与 TikZ 图号同步，但跨节非相邻引用或模型自由改写措辞仍可能有极少数偏差。
3. **遮挡不可恢复区域**：保留原始帧，不伪造笔画；该区域 OCR 可能不完整。
4. **多时间窗内容对齐**：⑤ 嵌图已支持去重合并的 `board.time\_spans` 多时间窗口，但长讲次跨时段复用同一课件页时，段落叙事顺序仍以主出现时段为准。
5. **黑蓝黑板讲次仍有个别假板**：二分类器 conf 阈值 0.75 保守保留（如 data/3/2 曾有暗蓝幕布页漏删需人工复核）；彻底解决需补标难样本再训。
6. **⑥ 偶发输出缺陷**：`$$…\\tag{}` 已无损修复，`tex\_clean.py` 与 ⑥b 局部纠错拦截了大部分公式/下划线问题；极少数生僻宏包命令仍可能触发 autoheal 注释。
7. **归档位置更新**：`/mnt/d/CS230/data\_archive\_2026-11-20`（本轮归档：诊断帧、cls 数据集、旧 runs）。旧归档 `/mnt/d/CS230/data\_archive\_2026-11-15` 若需回滚请先确认存在。不要直接 `rm -rf`。

\---

## 9\. 最近提交（main）

```text
eca5e36 eval/filter\_screen\_boards: 扩展几何过滤覆盖全景双幕布与半高摄像头假 ppt 页
30e39fd 05+06+reader: 修复 load\_segments\_tier1 漏传 image\_redraw 及同图去重继承重绘产物
8446439 client/vault: 修复课程名尾随或包含下划线时 resolve\_lecture\_dir 误切路径
c6221d8 01+06+06b: 接入 ffmpeg 无损 1fps 粗扫、保守漏斗分流与兜底下划线清理
854b201 06+WebUI: 渐进式实时预览（ASR 转写大纲 + 逐节 KaTeX 流式渲染）
3866a0c 06+eval: 拆分确定性清洗模块 tex\_clean.py 并沉淀一键跨学科回归评测脚本
8a733cf 06: 图号同步扩展至图后引用与 TikZ 图并注入 \label{fig:K} 锚点
3345e0d 05: 嵌图对齐支持去重合并的多时间窗口（board.time\_spans）
be74417 06b: 新增本地 SymPy 确定性符号验算（拦截恒等式误报、缺依赖优雅降级）
657558f 06b: 跨块评审注入前文符号与定理账本（Symbol & Theorem Ledger）
bf63499 WebUI: 校验阻断支持忽略争议继续编译 PDF 与行内微调 TeX 重编
0b58831 run.sh: 支持 ①‖② 与 ③‖④ 阶段并行（PARALLEL\_PIPELINE=1）并复用幕布假板过滤
```

\---

## 10\. 给下一个 agent 的建议流程

1. 先读本文件 + 受影响步骤的 README/测试。
2. `git status` 确认没有未提交改动；有则先判断归属。
3. 数据操作前确认路径：按 `data/<课程名>/<讲次号>` 组织（如 `data/信物/1`、`data/数学分析/3`、`data/高等数学/1`、`data/高等代数/1`）。
4. 改代码 → 跑对应 unittest → 在独立目录跑受影响步骤 → 对照现有产物。
5. 不手工修 `notes.tex`/`pictures.json`/`boards.json`/PDF；如确需修，改代码并重跑。
6. 提交前 `git diff --check`；提交信息说明“改了什么/验证了什么/仍有什么限制”。
7. 大体积/版权数据只留在 `data/`，不提交。

\---

## 11\. WebUI 服务化（批次 1，2026-11-20）

目标：把 WebUI 的讲义任务从 Server 线程拆成独立 Worker + SQLite 队列；浏览器关闭或 API Server 重启不影响已启动的 Worker。

```bash
cd client
./run.sh            # API Server + 静态前端；run.sh 默认 WEBUI\_QUEUE=1
./run\_worker.sh     # 另开终端：单 GPU 流水线 Worker
```

* 队列 DB：`\~/lecture2tex-webui/queue.sqlite3`（Linux FS，WAL；`WEBUI\_QUEUE\_DB` 覆盖）。
* 表：`uploads / jobs / job\_stages / job\_events`；事件自增 ID 游标，`GET /api/jobs/{id}?after=N`。
* `POST /api/jobs` 的 notes/summary 都入队并返回 202；`WEBUI\_QUEUE=0` 时 summary 才走旧内存 JobManager。
* Worker：`client/worker.py`，`claim\_next` 短事务 + 30s 租约、5s 心跳；取消写 `cancel\_requested`；失败/取消/中断用 `/retry` 开新 attempt。
* 每次执行目录：`client/outputs/<job\_id>/work/`；PDF 在 `work/build/notes.pdf`。
* `WEBUI\_QUEUE=0 ./run.sh` 可回退旧内存执行。
* 实测 data/4（8m）3m39s；data/3/2（2h）45.5m/26 页；data/3/16（2h，0 板）10m36s/2 页，audio-only 降级成功。
* 当前限制：单 Worker/单 GPU；阶段级复用：Worker 在阶段切换写 `work/.pipeline\_manifest.json`（已完成步骤/视频指纹/backend+mode/关键产物 SHA-256），重试按 SKIP 从对应阶段续跑；任一哈希或参数不匹配则整条重跑；Worker 被杀后任务需显式 retry；事件/任务归属已按 owner 隔离（队列任务）；`WEBUI\_QUEUE=0` 的旧 summary 任务仍未隔离。
* 浏览器刷新与校验交互：`tests.test\_browser\_queue` / `tests.test\_browser\_review`（Playwright/Chromium，缺浏览器自动 skip）；其余核心测试已统一纳入 `./eval/run\_all\_tests.sh`（注：`test\_upload.test\_over\_limit\_rejected` 在 Python 3.14 偶发 BrokenPipe，属既有 flaky）。
* 近期 WebUI 新增：渐进式实时预览（ASR 大纲 + 逐节 KaTeX 流式渲染）、⑥b 校验阻断时支持「忽略争议继续编译 PDF」与「行内微调 TeX 重编」，以及本地讲义阅读联动（`reader.py` / `vault.py`）、知识库/资料生成（`knowledge.py` / `generate.py`）、PDF 考点提取（`exam\_extract.py`）、刷题/闪卡/错题本（`practice.py`）与本地 RAG 问答（`qa.py`）。

## 12\. 本地 API 用量统计与看板（原中转系统已移除）

中转 Key / 积分代理（旧 `relay.py`）已于 `2a451b9` 彻底移除；当前改为**本地 API 实际开销统计**：

* 实现：`client/app/usage.py`（`server.py` 挂载 `/api/usage/\*`）与 `steps/03\_ocr/api\_base.py`（`record\_api\_usage(...)`）；数据落盘至本地 SQLite（`LECTURE\_USAGE\_DB` 覆盖，`LECTURE\_USAGE\_SKIP\_SQLITE=1` 可跳过写库，Windows-WSL 流水线经 JSONL 临时日志自动回传同步）。
* 按视频/阶段记账：`run.sh` 自动导出 `LECTURE\_API\_JOB`（课程/讲次或视频名）和 `LECTURE\_API\_STAGE`（`say()` 当前步），覆盖 OCR、手绘精修/重绘、互证、写稿、内容校验及纯语音模式全部 API 调用边界。
* 前端入口：顶栏/侧边栏「用量看板」（`client/web/js/usage.js`）。
* 测试：`cd client && python -m unittest tests.test\_usage`。

