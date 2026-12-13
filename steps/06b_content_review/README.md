# ⑥b 内容校验（ProofGrader Lite）

## 第五版验收规则

- 桌面任务至多自动纠错三轮。A 类为数学错误，B 类为有实质依据的逻辑错误。C 类推导省略、D 类表达建议和 E 类不确定线索均不触发修补。评审覆盖不完整与发现错误分开记账，单路诊断不得作为通过凭据。
- 评审按主节、逻辑环境和公式边界分块，附带前文行号及节标题。评审员的严重指控需核对证据并单独辩护，明确分歧才触发仲裁。各角色可以共用模型，独立调用不保证统计独立。
- 规则仅处理能识别的阶定义、独立行间多项式求导与积分、整数矩阵乘积等。匹配不到不代表正确。标注样例可用 `python eval/bench_review_quality.py` 在已配置模型的开发环境复测，五个标注点只用于回归。
- 正式稿与候选稿分别记入 `issue_history` 和 `candidate_reviews`。未再检出不算解决。暂存稿必须覆盖全部原问题、逐条通过两次验收，且候选全文通过，才能整体提交。回滚保留原稿及旧 PDF。
- 默认不带疑点编译。学生显式选择保留疑点后以 `CONTENT_REVIEW_ANNOTATE=1` 标红编译，原始 TeX 保持干净。手动改稿后重新检验。



> 位于 ⑥ 写稿与 ⑦ 编译之间：只读 `notes.tex`（+ `fuse.json`），产出评审报告
> `content_review.json` / `.md`，**决定这份稿子能不能拿去编译**。
> 本身不写稿、不编译；确认问题后**可选**打一次局部补丁并逐条验收并复查全文。

## 1. 它解决什么

⑥ 写完的稿子可能有**数学上讲不通**的地方，最典型的是变形写错：

```latex
a^2-b^2 = (a+b)^2        % 讲的是平方差，抄成了完全平方
```

以前这种稿子直接进 ⑦，编出 PDF 就当成"成功"。现在多一道闸：**多路模型独立评审 →
输出评审报告 → 严格共识确认的问题可选打一次局部补丁 → 逐条验收并复查全文**。
仍有共识问题就不编译新 PDF（旧 PDF 原样保留）。

### 判定只认项级证据，不认分数

分数（0–7）只是整体印象，**永远不单独产生错误**。要按严格共识确认，必须同时满足：

1. 至少 **2 条独立评审线**在**同一真实行号**、**同一段逐字引文**、**同一问题类别**上一致；
2. 同意票**严格过半**（`同意独立票 × 2 > 有效评审线数`）；
3. 每票都是 `high` 置信，且给出**具体可复核依据**（`check` 反例/变形说明，或有效的 `src` 来源）；
4. 类别属于**可重写三类**之一（见下）；`source_conflict` 永远只进待复核。

不满足任一条 → 进 `pending`（待复核），**不阻断、不改稿**。行号编造、引文改写、
来源对不上（不在本块的 `fuse` 证据里）的结论一律判为无效条目，同样只进 `pending`。

> **共识 ≠ 形式化证明。** 报告与 UI 里统一写「共识通过的可重写问题」，
> 不写「已证明正确」。多次模型意见一致只说明「值得按它改」，不等于数学上已核验。

### 定点复核（严格共识之外的一条补充路径）

严格共识要求「同一行 + 同一段逐字引文 + 同一类别」，实测里模型经常**看得出问题、
却写不成三同**：同一处错误一条线标 `formula_error`、另一条标 `proof_gap`，引文各取
半句；或者只有一条线发现了问题。这类线索证据充分却永远进不了补丁。为此加一层：

* 触发条件：块内有**已定位**的首审线索（行号在本块、引文能在该行逐字找到），但没形成
  严格共识。**一次请求处理该块的全部候选**，不逐条追问。
* 复核只在这条线索上判「成立 / 否定」，**可以否定首审**；也可以把根因归到邻居行
  （如 L38 的非法消去 ↔ L36 缺前提），但引文必须出自它自己报的那一行。
* 成立项必须给出：原行 + 逐字引文、类别、**可复核依据**（反例 / 明确变形 / 缺失的
  逻辑步骤）。依据不具体的照样不算。
* 复核**不能**凭空报候选之外的问题：未知 id、行号对不上、引文找不到一律判格式失败。
* 成立项在报告里记 `provenance="focus_review"`、`agreement="focus"`、`votes=1`，
  并保留首审出处 `clue_origins` / `clue_tex_line`——**绝不伪装成两轮严格一致**。
* 复核请求失败（端点/超时/格式）→ 该块记 `partial`，候选原样留在待复核，报告
  保留原始 `kind`；**绝不写成「已检查、没问题」**，也绝不据此改稿。

**不做**这些事：在已说明前提下的标准一步可逆运算（如同节已给 $a\neq0$ 后从
$ab=ac$ 消去 $a$）、明显的展开/化简、措辞与排版偏好，都不算证明漏洞。

### 四类问题

| 类别 | 含义 | 可自动重写 |
|---|---|---|
| `formula_error` | 公式算错、代数变形错误、等式本身不成立 | ✅ |
| `proof_gap` | 证明跳步：结论用到了一步没写出来的推导 | ✅ |
| `missing_condition` | 缺前提/条件（分母非零、收敛、定义域、可导…） | ✅ |
| `source_conflict` | 讲义与板书/讲解证据互相矛盾 | ❌ 只待复核（需先对齐来源） |

## 2. 四种工作流与五种聚合

| `workflow` | 做什么 | 独立票 |
|---|---|---|
| `single` | 一次评审 | 无（永远无法单独确认） |
| `decompose-then-judge`（**默认**） | 先拆推导步骤，再交 N 个**互不可见**的 judge | N |
| `repeat-and-aggregate` | 同一提示重复 N 次，分数按 `aggregate` 聚合 | N |
| `reflect-and-revise` | 初审 → 质疑 → 终审；终审与原判**同一条线** | 无（刻意不造假共识） |

| `aggregate` | 规则 |
|---|---|
| `mean`（默认） | 算术平均 |
| `middle` | 中位数（偶数个取**较低**的那个） |
| `min` / `max` | 最小 / 最大 |
| `consistency` | 0–7 整数票取众数；**只有票数 > 2 才算众数**，平票取较低分，否则退回平均 |

`single` 与 `reflect-and-revise` 恒定只有一条评审线（`runs` 归一为 1），
因此**结构上不可能**产生确认错误 —— 这是刻意的：一条线的自我反思不能冒充独立共识。

## 3. Python API

`proofgrader_lite.review()` 是独立可导入的入口，**只用标准库**，不依赖 ⑦/⑥ 的
任何模块（写稿端的反馈逻辑反过来依赖它，不是它依赖写稿端）：

```python
import sys; sys.path.insert(0, "steps/06b_content_review")
import proofgrader_lite as PGL

block = {
    "title": "平方差公式",
    "lines": [
        {"line": 11, "text": "由平方差公式可得"},
        {"line": 12, "text": "a^2-b^2 = (a+b)^2"},
    ],
    "evidence": [{"src": "ocr:B001L001", "t": 30.0,
                  "text": "a^2-b^2=(a-b)(a+b)"}],
}

def complete(messages):                 # 测试里注入假回调，不联网
    return '{"score": 2, "findings": [{"line": 12, ' \
           '"quote": "a^2-b^2 = (a+b)^2", "category": "formula_error", ' \
           '"reason": "右边应为 (a-b)(a+b)", "check": "取 a=1,b=2 不等", ' \
           '"confidence": "high"}], "summary": "一处变形错误"}'

res = PGL.review(block, complete=complete, workflow="single")
print(res["status"])                    # -> ok（评审完成）
print(res["score"])                     # {"value": 2.0, "n_valid": 1, ...}
print(res["pending"][0]["why_pending"]) # 只有 1 票，无独立共识 → 待复核
```

最小可跑示例（真实路径）：

```bash
cd /path/to/Lecture2Tex
~/venvs/scinote/bin/python - <<'PY'
import sys; sys.path.insert(0, "steps/06b_content_review")
import proofgrader_lite as PGL

def complete(messages):
    return '{"score": 7, "findings": [], "summary": "未见问题"}'

block = {"title": "t", "lines": [{"line": 1, "text": "a^2-b^2=(a-b)(a+b)"}],
         "evidence": []}
# workflow="single"：一次评审、不拆解，示例最省事（默认工作流会先拆解步骤，
# 假回调得同时能答两种提示，见 tests/test_core.py）
print(PGL.review(block, complete=complete, workflow="single")["status"])   # -> ok
PY
```

### 签名

```python
review(block, *, complete=None, workflow="decompose-then-judge",
       runs=None, aggregate="mean", reference=None, rubric=None,
       focus=False) -> dict
```

| 参数 | 说明 |
|---|---|
| `block` | `{"title", "lines": [{"line", "text"}], "evidence": [...]}`；`line` 必须是**原文件真实行号** |
| `complete` | `complete(messages) -> str`，返回模型原文；**缺省（`None`）= 不评审**：返回 `status="not_run"`、`checked=false`、`score.value=None` |
| `workflow` / `aggregate` | 见上表；非法值抛 `ValueError` |
| `runs` | 评审线数；`single`/`reflect-and-revise` 强制 1 |
| `reference` / `rubric` | 可选的参考解答 / 评分细则（只作旁证） |
| `focus` | 是否启用**定点复核**（默认 `False` = 严格共识，与旧行为逐字节一致）。CLI 默认开启；仅 `decompose-then-judge` / `repeat-and-aggregate` 生效，`single` / `reflect-and-revise` 是诊断用单线评审，恒不启用 |

返回 `{"status", "score", "findings", "pending", "rejected", "focus", "trace", ...}`，
`status ∈ {ok, partial, failed, unavailable, not_run}`。**解析不出的模型响应算失败**
（`ModelFormatError` / `CallFailure`），绝不产出空结果冒充「没问题」；响应里缺
`findings`、或 reflect 工作流的质疑阶段缺 `judgements`，同样按格式失败处理。

注意 `complete=None` **不是**「离线评审」而是「没评审」：不调模型也不产出结论。
真正要出报告又不调模型，用 CLI 的 `--skip-model`（报告记 `not_reviewed`）。

每条 finding / pending 都带 `confidence`（`high|medium|low`）与 `uncertainty`
（自评置信度未达 high 时的具体说明，high 时为空串）；被核验驳回的条目为
`invalid: true`，`uncertainty` 写明驳回原因，永远不进重写清单。

### 端点适配

`openai_complete()` 复用 `steps/03_ocr/api_base.py` 的配置与用量记账：

```python
from proofgrader_lite import resolve_endpoint, openai_complete
ep = resolve_endpoint("shared", "DeepSeek-V4.1-Flash")     # 读 api_config.json / 环境变量
complete = openai_complete(ep["base_url"], ep["model"], api_key=ep["api_key"],
                           timeout=90, max_tokens=1200, retries=3)
```

* 只用 `urllib`；限超时、限 `max_tokens`、限响应体长度；
* 503/连接被拒**有限次**重试后抛 `Unavailable`（端点不可用），
  响应格式不对抛 `ModelFormatError`（格式失败）—— 两类分开统计；
* **任何路径都不打印/不抛出密钥**；
* 用量经 `record_api_usage(...)` 记账（拿不到就跳过，不影响评审）。

## 4. CLI

```bash
PY=~/venvs/scinote/bin/python

# 离线：只出报告，不调模型（status=not_reviewed，不算「已检查」）
$PY steps/06b_content_review/content_review.py <V> --skip-model

# 完整评审：与 ⑥ 共用端点（api_config.json）或显式指定
$PY steps/06b_content_review/content_review.py <V> --api shared --model DeepSeek-V4.1-Flash
$PY steps/06b_content_review/content_review.py <V> --api http://host/v1 --model m \
    --workflow repeat-and-aggregate --runs 3 --aggregate consistency

# 报告查询（run.sh 用的就是这三个，Bash 不再自己判版本/哈希）
$PY steps/06b_content_review/content_review.py <V> --check-report   # 能否复用（0/1）
$PY steps/06b_content_review/content_review.py <V> --check-rewrite  # 能否据此改稿（0/1）
$PY steps/06b_content_review/content_review.py <V> --status-word    # pass/errors/…

# 局部纠错：只改共识错误所在的最小单元，复查通过才提交（不重写全文）
$PY steps/06b_content_review/content_review.py <V> --patch
```

| 退出码 | 含义 |
|---|---|
| `0` | 通过，或「未评审/端点不可用」这类**不阻断**的未覆盖；`--patch` 时为**已提交** |
| `1` | 有共识通过的可重写问题（阻断）；`--patch` 时为复查后仍有问题、**未提交** |
| `2` | 缺输入（没有 `notes.tex`） |
| `3` | 有共识问题但给了 `--unblocked`（`CONTENT_REVIEW=0`） |
| `4` | **程序自身**出错（与端点不可用区分开） |
| `5` | `--patch`：补丁被拒（越界/引文不符/模型拒改/有一处被拒即整份放弃），原稿不动 |
| `6` | `--patch`：复查本身没跑完（端点不可用/离线），无法确认改对了，原稿不动 |

### 局部纠错（`--patch`，替代整篇重写）

有共识错误时**不再让 ⑥ 重写全文**：`--patch` 按报告里的真实行号 + 逐字引文
定位最小可改单元（完整公式环境或整段），只让模型回一段**结构化替换**，
校验通过后写暂存副本 `<stem>.patch.tex`，再**逐项进行两次独立验收并重新检查候选全文**，
复查通过才把暂存副本原子替换到 `notes.tex`。

* **改哪一段**：`local_patch.plan_ranges()`；跨节、越界、引文对不上、命中
  导言区/`\section`/`\input` 等结构行的候选一律**拒绝**；
* **怎么校验**：`local_patch.validate()` 检查 `start_line`/`end_line` 落在可改
  范围内、`quote` 逐字命中、替换段括号与环境自平衡、不得回抄只读上下文；
* **字节级安全**：`read_strict()` 严格解码（拒绝 CRLF / 非法 UTF-8 / NUL，
  不做 `errors="replace"`、不转换换行）；范围之外的字节由 `apply_patches()`
  直接复用原字节，`outside_unchanged()` 再逐字节复核一遍；
* **不做部分提交**：任何一处被拒，整份补丁作废（这一轮不改稿，保留原稿与旧 PDF）；
* **提交前双重核对**：`commit_patch()` 校验 `notes.tex` 仍是补丁前的 sha256、
  暂存文件仍是补丁后的 sha256，然后才 `rename` 原子替换。原稿在补丁期间被人改过
  → 放弃提交。`run.sh` **不做**任何「把备份复制回去」的动作，暂存文件由
  Python 自己创建、自己清理（`notes.patch.tex` / `notes.patch.json`）；
* **复查范围**：`local_patch.re_review_regions()` = 改动行 ± `CONTEXT_LINES`(8) 行，
  限制在正文内、不跨节、不把节标题包进来；相邻区域重叠就合并。报告
  `coverage.scope.kind = "changed_regions"`，并写明「这是 N 行 / 全文 M 行，
  **不是全文复查**」；
* **旧报告不能冒充全文复查**：`verdict()` 见到 `scope.kind == "changed_regions"`
  就判「不可复用」，下次续跑仍会重新评审全文。

## 5. 报告

`content_review.json` 的 `status` 只有五种：

| `status` | 含义 | 能否复用（续跑跳过校验） | 能否据此重写 |
|---|---|---|---|
| `pass` | 完整跑完，没有共识问题 | ✅（且配置/哈希一致） | — |
| `errors` | 有共识通过的可重写问题 | ❌ | ✅ 局部打补丁（评审需 `ok`） |
| `partial` | 部分分块失败，但已有结论 | ❌ | ❌ |
| `not_reviewed` | 没做模型评审（`--skip-model` / `CONTENT_REVIEW_NO_MODEL=1`） | ❌ | ❌ |
| `unavailable` | 端点不可用 / 响应无法解析 | ❌ | ❌ |

关键字段：

* `notes.sha256` / `notes.sections[{title,line}]` / `fuse.sha256` —— 复用与证据定位的依据；
* `confirmed_errors[]`：`tex_line`、`section`、`quote`、`reason`、`check`、
  `counterexample`（= `check`，兼容写稿端字段名）、`evidence{src,t,clock,excerpt}`、
  `confidence: "high"`、`confirmed: true`；
* `pending[]`：待复核条目，含 `why_pending`（为什么不够格）、`confidence`、
  `uncertainty`（不确定性说明）与 `invalid`（是否核验未通过）；
* `attempts[]` / `rewrite{performed,run,reason,report_before}` —— 每次尝试的定位与依据
  （每条带 `scope`：`full_document` 或 `changed_regions`）；
* `patch{performed,scope,committed,commit_reason,before_sha256,after_sha256,
  applied[],refused[],candidates,errors,regions[],re_review{status,scope}}` ——
  局部纠错这一轮改了什么、拒了什么、复查了什么。**不是全文重写**；
* `coverage.scope{kind,note,regions[],covered_lines,lecture_lines}` ——
  `kind=changed_regions` 表示**只复查了改动区域**，这种报告不能当全文复查复用；
* `coverage.blocks` / `coverage.review` / `coverage.evidence` / `coverage.failures` /
  `coverage.not_covered` —— 覆盖范围与限制。

`report_version`（当前 `pgl-5`）与 `review.config.id`（评审配置指纹）一变，
旧报告立刻作废 —— 旧版本留下的「通过」报告**不能**用来跳过本版校验。
`pgl-4` = `pgl-3` 之上追加定点复核：`pgl-3` 的「通过」报告没经过这层复核，语义不同。

`coverage.review.focus_review` 汇总复核轨迹：`candidates` / `promoted` / `refused` /
`failed_blocks` / `failure_kinds`。`failed_blocks > 0` 时报告读起来必须像「有块没复核完」，
不能像「都干净」。

### 覆盖限制（报告里也会写）

* 分块独立评审，**看不到块外上下文**：跨块的推导结构可能被判为跳步，这类只能待复核；
* 分块按节标题与行/字符预算切分，行间公式整块保留，但超长公式块可能占满一块预算；
* 没有 `fuse.json` 时只能按正文自检，**来源一致性未覆盖**；
* 来源冲突一律待复核，不自动改稿；
* 共识是多次模型评审的一致意见，**不等同于形式化证明**。

## 6. 与 run.sh 的接口

`run.sh` **不保存任何版本常量**，参数只在一个函数 `review_common_args()` 里拼一次，
真评审（`review_run`）与查询（`review_query`）共用同一份 —— 否则「查指纹」和
「跑校验」看到的配置会不一致，缓存就会把不匹配的旧报告当可复用。

```bash
review_current    () { review_query --check-report;  }   # 0 = 可复用
review_rewrite_ok () { review_query --check-rewrite; }   # 0 = 可据此重写
review_status_word() { review_query --status-word;  }    # pass/errors/…
```

| 环境变量 | 作用 |
|---|---|
| `CONTENT_REVIEW=0` | 初评程序故障时允许降级，已确认的问题仍阻断编译 |
| `CONTENT_REWRITE=0` / `CONTENT_PATCH=0` | 只报告，不自动改稿（`errors_no_rewrite`） |
| `CONTENT_REVIEW_NO_MODEL=1` | 离线，只出报告（`not_reviewed`） |
| `CONTENT_REVIEW_WORKFLOW` / `_RUNS` / `_AGGREGATE` | 覆盖工作流/轮数/聚合（进配置指纹） |
| `CONTENT_REVIEW_BLOCK_LINES` / `_BLOCK_CHARS` | 覆盖分块大小（进配置指纹） |
| `CONTENT_REVIEW_MODEL` / `_MAX_TOKENS` / `_TIMEOUT` | 覆盖模型与预算 |
| `CONTENT_REVIEW_TEMPERATURE` | 采样温度（默认 0.6；多轮必须非零，见 §8） |
| `TIER2_API` / `TIER2_MODEL` / `TIER2_API_KEY` | 与 ⑥ 共用端点 |

密钥只走环境变量 `TIER2_API_KEY`（`run.sh` 不把它放进 argv，`ps` 里看不到）；
`--api-key` 仍保留给直接调 CLI 的场景。配置指纹只存端点 URL 的哈希，
**从不保存 URL 本体或密钥**。

流水线使用 `--auto-repair`，每次任务最多纠错三轮。前两轮局部纠错，格式错误时反馈原因重试。第三轮尝试重写完整例题或小节。每次有效改动先在暂存稿复审，通过才替换正式稿。三轮后仍有共识问题就暂停，保留旧 PDF。用户手动选择忽略后才编译标红副本，自动上传沿用现有规则。

`run.sh` 只认状态词，补丁分支的映射：

| 退出码 | 报告状态 | `REVIEW_STATE` | 默认行为 |
|---|---|---|---|
| `0` | `pass` | `patched` | 继续编译新 PDF |
| `1`/`3` | `errors` | `errors_after_patch` | 阻断，保留旧 PDF |
| `5` | 上轮 `errors` | `patch_refused` | 阻断，保留旧 PDF（正式 TeX 一字节未动） |
| `6` | `unavailable`/`partial` | `unverified_after_patch` | 阻断，保留旧 PDF |
| `4`/`2` | — | `patch_failed` | 阻断，保留旧 PDF（排查 `logs/content_patch.log`） |

补丁过程的详细输出在 `<workdir>/logs/content_patch.log`；暂存文件
`notes.patch.tex` / `notes.patch.json` 由 Python 创建并在提交或放弃时自行清理，
`run.sh` 不读、不写、不复制它们。

## 7. 测试

```bash
PY=~/venvs/scinote/bin/python
$PY -m unittest discover -s steps/06b_content_review/tests -p 'test_*.py' \
    -t steps/06b_content_review/tests
```

| 文件 | 条数 | 覆盖 |
|---|---|---|
| `test_core.py` | 63 | 归一化、JSON 解析、引文行号/TeX 控制词、五种聚合（含 `consistency` 值重复语义）、四种工作流（含 reflect 只取终审）、缺 `findings`/`judgements` 即失败、证据 src/摘录/时间编造一律驳回 |
| `test_pipeline.py` | 69 | 假 OpenAI 端点端到端：四工作流 × 五聚合、非零温度确实上线、坏 JSON→`failed` 与 503→`unavailable` 分流、`partial` 禁止重写、伪造投票、缓存指纹（配置/端点/参考/评分细则/fuse 消失）、adjustbox 不被切块、主节标题 |
| `test_local_patch.py` | 20 | 严格字节解码（CRLF/非法 UTF-8/NUL 全拒）、范围之外字节不变、一处被拒即整份放弃、暂存后提交（暂存不动正式稿 / 哈希过期拒提交 / 暂存被改拒提交）、暂存文件清理、复查失败与 CLI 失败都保留原稿、`changed_regions` 不可当全文复查复用、复查范围含邻近未改动正文且不跨节、相邻区域合并 |
| `test_run_sh.py` | 15 | `bash -n`、编译断点不能靠旧报告绕过、阻断时旧 PDF 不变、**评审→局部补丁→逐条验收并复查全文**（含邻近正文进复查提示、范围外字节不变、fuse 证据仍在）、补丁被拒/复查不可用都保留原稿与旧 PDF、`CONTENT_REVIEW_*` 覆盖真的进 argv、各降级开关 |
| `test_pipeline.py::FocusReviewTest` | 11 | 定点复核：跨类别候选收敛为一个、一块多条候选只发一次请求、首审来源被驳回仍需复核成立才成票、成立项标 `focus_review` 且 `votes=1`（不伪装两轮一致）、邻近根因归因（引文须出自归因行）、未知 id / 引文找不到 / 空列表 / 缺 verdict 一律判格式失败、`single`/`reflect` 不启用、复核失败记 `partial` 且保留原 `kind`、`focus=False` 行为与旧版一致 |

全部用**合成** TeX/fuse 与本地假端点：不联网、不调真实课程 API、不碰 `data/`。

## 8. 实现来源与差异（provenance）

本实现是**独立重写**，不是上游代码的搬运。

* 上游出处（固定到 commit，不跟 `main` 漂移）：
  `euclidgame/proofgrader`，commit `b1a7d0610de7ad0a2353ee2aaa3ed329a69be51c`。
  该 commit 由验收方在其环境中只读克隆并逐项比对；本仓库**不含上游源码**，
  也没有 `git submodule`／vendor 副本，本节只记录「对照了哪一条机制」。
* **未复制任何上游代码或提示词**：中文提示词、判定规则、报告结构、CLI 全部自写，
  面向本仓库的 `notes.tex` / `fuse.json` 数据形态。

对照上游后**按上游语义修正**的四处（这几条最容易「看起来像、其实不一样」）：

| 机制 | 上游 `b1a7d06` 的语义 | 本实现落点 |
|---|---|---|
| `consistency` 聚合 | 某个**分值**出现 >2 次才取该众数（并列取低），否则取均值——不是「总票数 >2」 | `reduce_scores()`；回归 `test_consistency_is_value_repetition_not_vote_count`（`[1,2,3]→2`、`[2,2,5]→3`、`[2,2,2,5]→2`） |
| `reflect-and-revise` | 成功时**终审（FINAL）**是唯一的正式分数与发现，初审只留在 trace | `review()` 的 reflect 分支：初审 `official=False`，不进投票、不进分数聚合 |
| 响应必填槽位 | 缺 `findings` / `judgements` 是**格式失败**，不能当空列表成功 | `validate_verdict()` / 质疑阶段：缺字段直接抛 `ModelFormatError` |
| 采样温度 | `config.py` 默认 `temperature=0.6` | `DEFAULT_TEMPERATURE = 0.6`，CLI `--review-temperature`，进配置指纹 |

与上游的其余差异（有意为之，不是没对齐）：

* 上游是独立评分服务；这里嵌进 Lecture2Tex 的 ⑥b，报告格式服从既有
  `content_review.json` 契约（`confirmed_errors` 直接喂给 `json_to_tex.load_feedback`）；
* 只有三类问题可自动重写（`source_conflict` 一律待复核），上游无此限制；
* 明确禁止「反思链自证」：`reflect-and-revise` 结构上不产生确认错误（只有一条
  评审线，不构成独立共识）；
* 分数不参与判定（上游部分变体用阈值），阈值在本实现中**永不直接产生错误**；
* 多轮评审是**同模型多次采样**，不是多个独立模型——报告里如实这么写，不冒充
  「独立评审员」。这也是温度必须非零的原因。
* 引文/来源核验比上游严格：`quote` 必须从声称的首行起逐字命中（忽略空白但保留
  TeX 控制词之间的分隔），`evidence.src` 必须真实出现在本块证据里，`excerpt`
  必须是该证据原文的子串，`t`/`clock` 一律回填**实际证据**的时间——编造的来源
  不算依据，也就不能拿来凑票。


## 9. 目录

```
steps/06b_content_review/
├── proofgrader_lite.py     评审内核（stdlib，可独立 import）
├── content_review.py       本仓库 CLI：分块、证据、报告、复用判定、局部纠错
├── local_patch.py          局部补丁的纯逻辑（定位最小单元、校验替换、字节级应用）
├── README.md               本文件
└── tests/
    ├── test_core.py
    ├── test_pipeline.py
    ├── test_local_patch.py
    └── test_run_sh.py
```

> 旧的离线实现（`mathcheck.py` 的 SymPy 校验、`cmdcheck.py` 的命令对照、
> `review_model.py` 的单次评审）已按任务要求从 ⑥b 移除，备份在
> `/mnt/d/CS230/data_archive_2026-11-15/lecture2tex-review-backup-fbec0473-bde5-4117-8b68-180a56e2808e/`。
