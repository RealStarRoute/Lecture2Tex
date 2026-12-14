# ⑤ refine —— OCR × ASR 互证互补 + 按 ASR 时间嵌图

> 路线图第 5 项。施工图是仓库根目录的 `ASR与OCR互证方案.md`。
> **状态：L1–L4 已实现**（2026-10-17）；**2026-10-20 起 L5 嵌图并入本步**。
> 默认只产出派生文件，不改上游证据。
>
> **2026-11-20 无板书降级**：口授课/考试课没有板书输入时，`--audio-only` 跳过
> OCR 要求，按 ASR 句间停顿纯语音切节（>8s 且过 192s 切、480s 硬切兜底），
> 节标题带时间范围；`run.sh` 在 ① 产出 0 板时自动带上此参数。实测
> data/3/16 考试课（2 小时仅 18s 语音）出 2 页事务纪要讲义。
>
> **2026-10-28**：① API 调用补上 `thinking: {type: disabled}`——网关上的 DeepSeek 不认
> `chat_template_kwargs`，原来每次调用都在思考（一道乘法 30s）；② 各节的对齐/整合
> 并发调用（`FUSE_LLM_WORKERS`，默认 6）。data/1：23 次调用 **7 分钟 → 1 分 54 秒**，
> 产物不变（板书行有 ASR 证据 64/76，与串行一致）。api 档相对 stub 档：
> 板书行配上讲话 67% → 84%，`interpolated` 时间 25 → 12 行。

## 运行目标

把「听到的话」和「看到的板书」对一遍：

1. **时间对齐**：板级 `t_done` 是一块板写完的时刻，不是老师讲它的时刻；
   用板时间窗内的 ASR 证据，把行级时间细化到 `phrase` / `unit`。
2. **互相纠错**：用 OCR 的术语修 ASR 的同音错字，用 ASR 的讲解修 OCR 的固有误识。
3. **整合成节**：产出 `fuse.json`，按节分块，每块带来源 id 和代码装配的时间戳。
4. **把图放进正确的位置**：读 ④ 的 `pictures.json`，按"图所在的板 → 板窗口内的
   ASR 证据单元 → 该单元所属的节"插入 `kind: figure` 块。**时间以 ASR 为主**，
   图片自带的 `t_picked`/`t_first` 只作兜底并记录差异；`source_image` 对不上
   任何板时直接进「板书图（未定位到片段）」附录，不拿图片时间猜节。
5. **可追溯**：原文、纠正前后、命中的证据句、夹紧过程、图的定位证据全部进 `fuse.audit.json`。

三条硬边界：

- **默认不改上游**：`asr.json` / `ocr.json` / `board_ocr/` 一个字节都不动；
  `--apply` 也只写 `asr.guard.json` / `ocr.guard.json` 派生文件。
- **模型不写时间**：LLM 只选证据单元编号（`u0001`）或来源 id（`ocr:B001L001`），
  秒数由代码换算；越界编号直接丢弃并告警。
- **不做主识别**：本步只校正/标注，不重新识别、不做符号计算验证、不生成 LaTeX。

## 四层结构

| 层 | 文件 | 做什么 | 调模型 |
|---|---|---|---|
| L1 | `guard.py` | 词库纠错、LaTeX 结构体检、热词回归/污染检查 | 否 |
| L2 | `ingest.py` | 字段别名归一、ASR 区间重建/粒度判定/证据单元、板级或行级 OCR 装载、分节 | 否 |
| L3 | `align.py` | 公式口头读法归一、候选召回、LLM 选编号、短语夹紧、单调性校验 | 可选 |
| L4 | `fuse.py` + `prompts/` | 逐节整合、来源 id → 时间戳装配、audit | 可选 |
| L5 | `figures.py` | 读 `pictures.json`，按板窗口内的 ASR 证据把图插进节（幂等） | 否 |

> 方案里写的 `io.py` 在 Python 里会与标准库 `io` 冲突（`sys.modules` 里已存在），
> 所以实现文件叫 `ingest.py`；接口与职责不变。

## 输入 / 输出

| | |
|---|---|
| 输入 | `asr.json`（新链路 `start`/`end`，旧链路只有 `end` 也能吃） |
| 输入 | 板级：`boards.json` + `board_ocr/<stem>.board_ocr.json` |
| 输入 | 行级：`ocr.json` + `lines.json` |
| 输入 | `pictures.json` + `pictures/`（④ 的产物；没有则跳过嵌图） |
| 输入 | `lexicon/terms.zh.json`、`lexicon/normalize.zh.json`、`steps/02_asr/hotwords-default.txt` |
| 输出 | `fuse.json` —— 成品，按节分块（含 `kind: figure` 图块），可直喂 ⑦ |
| 输出 | `fuse.audit.json` —— 原文 / 纠正 / 证据 / 夹紧 / LLM 调用 |
| 输出 | `tune.json`、`tune_report.txt`、`refine_report.txt` |
| 可选 | `--no-figures` 关闭嵌图；`--pictures <path>` 指定其他 manifest |
| 可选 | `--apply` → `asr.guard.json`、`ocr.guard.json`、`board_ocr_guard/*.board_ocr.json`（原文件不动） |

## 怎么跑

```bash
source ~/ChallengeCup/env.sh
cd ~/ChallengeCup/Lecture2Tex

# 先看输入识别到了什么（不调模型）
$PY steps/05_refine/tune_ocr_asr.py data/1 --inspect

# 离线确定性路径：L2+L3 对齐 + L4 代码装配（不调 LLM）
$PY steps/05_refine/tune_ocr_asr.py data/1 --no-llm

# 用本地 llama-server（先确保 8080 健康）
$PY steps/05_refine/tune_ocr_asr.py data/1 --profile local --apply

# 用任意 OpenAI 兼容云端
FUSE_LLM_BASE_URL=... FUSE_LLM_MODEL=... FUSE_LLM_API_KEY=... \
  $PY steps/05_refine/tune_ocr_asr.py data/1 --profile api

# 分层调试
$PY steps/05_refine/tune_ocr_asr.py data/1 --stop-after align
$PY steps/05_refine/tune_ocr_asr.py data/1 --limit-sections 2 --profile stub

# 词库自检 / 单测
$PY steps/05_refine/tune_ocr_asr.py data/1 --check-lexicon
$PY -m unittest discover -s steps/05_refine/tests -t steps/05_refine
```

`--profile stub` 会保留 L2–L4 全部代码路径，但模型返回空结果，于是走确定性回退；
它适合在没有 llama-server 时验收 schema 和时间装配。

接进整条链路时用 `REFINE=1`（`run.sh` **默认就是开**；失败也不会拖垮 ⑦/⑧）：

```bash
REFINE=1 REFINE_PROFILE=stub ./run.sh data/1 1.mp4
REFINE=1 REFINE_PROFILE=local ./run.sh data/1 1.mp4
```

主链也支持统一的 OCR/API 开关：

```bash
./run.sh data/1 1.mp4             # 默认：整图 API OCR + API 互证
./run.sh data/1 1.mp4 --OCRlocal  # 本地整图 OCR；互证默认保持离线 stub
```

默认入口会让第 ⑤ 步使用 `api` profile；仍可用 `REFINE_PROFILE` 显式
覆盖。API profile 优先读取 `FUSE_LLM_*`，缺失时回退到 03_ocr 的
`api_config.json` 和 `DEEPSEEK_*` 环境变量。

## 时间质量阶梯

| 值 | 含义 |
|---|---|
| `phrase` | 夹紧到证据句内的短语窗口（最好） |
| `unit` | 只到证据单元级（误差约一句） |
| `interpolated` | 无直接证据：相邻行锚点插值，或按板内阅读顺序定位（见下） |
| `board_only` | 只有板时间窗，行级时刻未知 |
| `unknown` | 连板时间戳都没有（`t_done=None`），绝不当 0 |

同一块板内行时间默认非递减。小幅回退（≤ 90 s）夹紧并记
`line_time_conflict`；跨度更大的回退视为老师回讲（或跨板误配），保留证据时间
并记 `line_time_out_of_order`，不伪造时间。

⚠️ 板级 OCR 的每一行都带同一个 `board.t_done`。它是「这块板被拍下来的时刻」，
不是这一行的书写时刻：未匹配行**不得**回落到它，否则窗口首行会被当成写在
窗口末尾，后续所有命中都会变成假冲突（test1 实测因此产生 36 条）。

`align._TERM_ALIASES` 负责板书 Latin 术语 → 中文读音的桥接
（Cauchy→柯西、Riemann→黎曼 …）。没有这层桥，「Cauchy 列」和「柯西列」
只能靠「列」字相认。注意用 ASCII lookaround 而不是 `\b`：Python 把汉字算
`\w`，「Cauchy列」后面没有词边界。

## 并集语义（2026-10-19 修订，test1.mp4 实测）

早期实现把互证当成「交集」：只有 OCR 行和 ASR 单元**都**命中的内容才进
`fuse.json`。实测这会把一节课剪成碎片。现在改为**证据并集**：

- 每条 OCR 行都进成品，命中的带 `matched=true` / `matched_units`；
- 本节分配到的每个 ASR 单元都进成品，`role` 为 `corroborated`（有板书）
  或 `speech_only`（纯语音）；
- LLM 可以合并、改写，但不允许让并集变小：`_assemble_section` 会把模型漏掉的
  来源逐条补回，标 `added_by="union_guard"` 并记 `union_guard_added` 警告；
- 板书时间窗外的语音不再丢弃，而是形成「讲解（无板书）」小节；
- 多块板时间窗重叠时，ASR 单元按**最大重叠**归属，而不是先到先得；
- 小节按 `t_start` 排序后再落盘（纯语音小节也是）。

因此 `meta.alignment` 同时给三种口径，**别混用**：

| 指标 | 分母 | test1 实测（LLM 路径） |
|---|---|---|
| `ocr_line_match_rate` | 板书行 | 77.5%（62/80） |
| `asr_unit_match_rate` | ASR 证据单元 | 36.0%（45/125） |
| `union_match_rate` | 板书行 + ASR 单元 | 52.2%（107/205） |
| `retained_union_rate` | 同上 | 100%（205/205） |

「对齐率 7%」这类数字必须先问清分母：ASR 切得更碎（长音频不加 VAD、幻觉段
变多）会让分母暴涨，看起来像对齐崩了；交集口径又会把 100% 的成品压成几十条。

配套命令：

```bash
python eval/refine_coverage.py data/test1          # 优先读 fuse.meta.alignment
python eval/refine_coverage.py data/test1 --json
```

**位置先验（2026-10-18 增补）**：词面匹配失败的行（真实课上 OCR「Couchy」/ASR
「客系列」这类同音误拼很常见），按 **(y,x) 阅读顺序在 `[节起点, 板写完]` 内插值
定位**到最近的候选单元，标 `interpolated` + `positional_prior` 警告，`t_span`
给整段窗口。板内书写自上而下是常态，这比把所有行堆在同一个 `t_done` 上更可排。

**匹配用纠正形（`match_text`）**：词库纠错在**匹配之前**生效（OCR 与 ASR 两侧
都算一份 `match_text`，只用于 token 匹配，不改产物文本），否则技术词对不上，
大量行只能停在 `board_only`（实测 13/23 → 修正后 0）。

## 内容是并集，不是交集（2026-10-18 修正）

`fuse.json` 的 `blocks` 必须是**本节时间窗内的全部内容**：OCR 行 + 全部 ASR
单元。对齐结果只用来给 OCR 行标注证据（`sources` / `aligned`），**不能当过滤
条件**——第一版只输出被行命中的单元，真实课上 378 段讲稿只有 10 段进产物
（7.3%），⑦/⑧ 只见零碎片段，而 14 例合成数据全绿没暴露。

- 单元→节**归属制**（`_assign_units`）：每个单元恰好进一节，窗口重叠不重复
- 未被任何行命中的讲稿以 `aligned=False` 追加，**不过 LLM**（确定性，不丢内容）
- 每节报 `coverage`：`window_units` / `matched_units` / `block_units`
- 首块板之前的开场、末块板之后的收尾也归入首/末节（窗口外沿补齐）
- 回归测试：`tests/test_coverage.py`（7 段讲稿必须全部出现在产物里）

## API profile 的思考开关

`profiles.json` 的 `api` 默认 `send_template_kwargs: true`，会带
`chat_template_kwargs.enable_thinking=false`：**推理模型（如 DeepSeek-V4.1-Flash）
不关思考会把 completion 预算全烧在推理上、永远吐不出 JSON**（实测：关思考
12s/1523tok 出 JSON；不关 24s/4096tok 空内容）。严格按 OpenAI 规范、不认这个
参数的端点请改回 `false`。`stub` 的调用记录标 `skipped`，`meta.llm_calls` 只
统计真实调用。

## 嵌图（L5，2026-10-20 并入，原独立 ⑥）

图片没有自己的可靠时钟：`t_picked`/`t_first` 只说明"这一帧出现在视频里"，
不说明老师正在讲它。所以本步把图当第三路证据，和 OCR 行用同一套时间基准：

1. 由 `source_image` 找到图所在的板；
2. 在该板的 `[t_start, t_done]` 窗口里找**重叠最多**的 ASR 单元；
   窗口里没有语音时，取距 `t_done` 最近（30s 内）的单元；
3. 图的时间 = 该 ASR 单元的 `start`，`time_quality = unit`，
   `t_source = asr`，`time_evidence = uXXXX`；
4. 用"这个 ASR 单元已经被归到哪一节"决定图落在哪一节（不是按图片时间猜）；
5. 没有语音才退到板的 `t_done`（`board_only`）；连板都没有才用图片时间
   （`picture_only`，并记 `figure_time_from_picture` 警告）；再没有就进
   「板书图（未定位到片段）」附录节。

图片自带时间与 ASR 证据相差 > 60s 时，会记一条 `figure_time_from_asr` 说明
"按 ASR 定位"，原图片时间保存在 `picture_t` 里，方便追查。

幂等：每次先摘掉已有的 `kind == "figure"` 块再重插；重复跑不会叠加。
统计写在 `fuse.meta.figures`（`placed` / `appendix` / `asr_timed` /
`board_timed` / `picture_timed` / `removed_previous`）。

## 与旧精筛的关系

旧精筛（水印 / 播放器 UI / 包含式重复判据，就地改写 `lines.json` / `ocr.json`）
整目录归档在 `archive/refine_lines.py` 与 `archive/refine_lines_README.md`。
本步不再做精筛；它在整板采集 / OCR 之后运行。

## 多类型数学回归

```bash
python eval/make_math_fixtures.py data/math_cases_1018
python steps/05_refine/tune_ocr_asr.py data/math_cases_1018 --no-llm
python eval/fuse_eval.py data/math_cases_1018
```

当前样本覆盖：映射符号、量词、分数、上标、反函数、集合、希腊字母、极限、
求和、矩阵、分段函数、中英混排、积分、根号。确定性路径实测 **14/14 对齐、
13/13 公式保真**；本地 Qwen3-8B 同样 14/14。失败项会由
`eval/fuse_eval.py` 逐条列出，不再靠肉眼看 `fuse.json`。

## 互证可靠性修正（2026-10-24）

- 召回、LLM 选择校验、续句校验和短语定位统一使用词库纠正后的
  match_text；audit 同时保留 ASR 原句和匹配形。候选 token 在每节内缓存。
- LaTeX 命令按完整名称处理，避免 leq / subseteq 被短命令截断；
  分数按“分母分之分子”归一，上标 {2} 与 2 一致，数学变量不会被误拼成单词。
- LLM 的重复单元编号去重，单个泛词不能独自证明多词板书的匹配；
  对齐分数只反映实际选中的证据。
- 公式原文由代码校验。改写公式、把公式换成 text、把公式和讲解合并、
  或凭语音生成公式的输出会被拒绝，并回填原始证据。
  补回的板书保留 board/bbox。普通文字仍允许模型整理。
- fuse.audit.json 的 corrections 记录普通文字改写前后及来源；
  拒绝的公式候选标 action=rejected，不能当成已接受纠错。
  meta.quality 分别统计词库修正、LLM 改写和被拒绝的公式候选。
  这些检查保证来源和公式保留；普通文字的语义正确性仍需人工标注评估。

离线回归：python -B -m unittest discover -s steps/05_refine/tests -t steps/05_refine

## 混合课数学板书复核

在启动流水线前设置环境变量 `MATH_REVIEW_MODE`。项目默认使用 `smart`。

| 值 | 使用已有 OCR 和语音 | 本地 OCR 额外读取 | API 后端 |
|---|---|---|---|
| off | 关闭专项复核 | 无 | 沿用原流程 |
| light | 是 | 无 | 复用原图两轮结果 |
| smart | 是 | 高风险局部最多 10 次，42 秒后停止派发 | 只在已有争议仲裁中使用同尺寸增强图 |
| full | 是 | 对混合局部尝试多种视图，最多 48 次，240 秒后停止派发 | 与 smart 相同 |

本地复读在 ③ 已加载的 PaddleOCR-VL 卸载前运行。额外视图可来自原图增强、减弱圈线、同一位置的较早帧或多帧中值。覆盖率不足或镜头变化时舍弃回看帧。原图不改写。计时包含取帧与局部识别，最后一次已发起的识别可能超时结束。纯课件跳过。普通板书仅在相应时间窗关联相同的口述等式。

⑤ 可单独重跑。没有当前图片对应的 `board_ocr/math_views.json` 时只用已有证据，不为补齐视图加载模型。复核不单独请求付费接口，专项 API 增量目标为每视频平均不超过 0.20 元、上限 0.30 元。基础 OCR、仲裁、写作及重跑整阶段的费用另计。写作提示不包含新增的 `math:` 公式块，排版时将公式与原图放在一起。禁止根据课件猜测板上没有写出的推导。

- `fuse.json → meta.math_review` 记录模式、复读用时、复读次数、新增公式数和待核对图片。时间不含基础流程或加载模型。每个相关块的 `math_review` 提供原图、课件、口述与回放时间。
- `fuse.audit.json → math_events` 保留原始候选、上下标歧义、互证来源、冲突原因与插入的公式。`teaching_timeline` 记录同页连续变化、术语、比较、作图与推导线索。口述线索本身不能证明画面中存在图形。
- 高置信度可直接排版，中置信度对照原图。证据弱或冲突时保留局部图待查。阅读器内点击公式可展开证据，点击“只看待复核板书”可筛选。未启用插图时不主动加图。
- 口述解析限简单等式、数字系数、上下标、转置与有限的矩阵维度检查。保留疑问和反例。无法看清的后续证明需人工核对。

离线回归可在仓库根目录运行 `python -m unittest discover -s steps/05_refine/tests -p test_math_review.py`。
