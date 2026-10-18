# 03_ocr 的 API 分支（deepseek-v4.1）

行级 OCR 的远端 API 分支：读 `lines.json`、调 OpenAI 兼容接口（当前网关
llmapi.paratera.com / `DeepSeek-V4.1-Flash`）、输出与 `ocr_lines.py`
**同一个 ocr.json schema**，行级下游（`build_tex.py`）无感切换。

> ⚠️ **2026-10-17 板级换代后**：主链第③步已换成整板的 `board_ocr.py`
> （本地 PaddleOCR-VL），本分支暂不在 run.sh 里（见下节）。行级产物
> 保留给历史数据；board 级接 API 是下一步。

```
行级 OCR（历史链路）
  ├─ 本地 ── ocr_lines.py ── PaddleOCR-VL → ocr.json
  └─ 远端 ── ocr_api.py ── deepseek-v4.1 → ocr.json
                ├─ direct：逐行直调（即时、全价）✅ 当前网关唯一可用
                └─ batch ：整批提交（约半价、24h 窗口）❌ 网关 /files 坏
```

## 一次性配置

```bash
cd steps/03_ocr
cp api_config.example.json api_config.json   # 已在 .gitignore
# 编辑 api_config.json：填 base_url / api_key / model
~/venvs/scinote/bin/python ocr_api.py test   # 连通性自检，应看到 [OK]
```

密钥也可以走环境变量 `DEEPSEEK_API_KEY`（优先级高于文件）；
换服务商只改 `base_url` 和 `endpoints`，代码不动。

## 在全链路里选分支（run.sh）

> ⚠️ **2026-10-17 板级换代后此节暂失效**：新 `run.sh` 是板级五步
> （采集→ASR→`board_ocr.py`→档1→档2），没有 `OCR_PROVIDER` 开关了。
> API 分支目前**只能单独跑**（见下节），行级产物（`ocr.json`）对应的
> `build_tex.py` 行级下游也还在。等 board 级 API 化（识别引擎换 deepseek、
> 区域仍来自本地 spotting/tiles）时再重新接回 run.sh。

## 通过 run.sh 选择整板 OCR 后端

当前主链支持：

```bash
./run.sh data/1 1.mp4 --OCRapi    # 默认，整板 API OCR + API 互证
./run.sh data/1 1.mp4 --OCRlocal  # 整板本地 PaddleOCR-VL
```

两种模式都直接识别完整黑板，不再运行 spotting；API 配置读取
`api_config.json` 或 `DEEPSEEK_*` 环境变量。

## 单独跑（不经 run.sh）

```bash
PY=~/venvs/scinote/bin/python                # 任何有 numpy+cv2 的解释器都行

$PY steps/03_ocr/ocr_api.py direct data/5            # 参数是含 lines.json 的工作目录
$PY steps/03_ocr/ocr_api.py direct data/5 --limit 2  # 只跑前 2 行（冒烟）
$PY steps/03_ocr/ocr_api.py batch  data/5            # 整批半价（当前网关不可用，见下）
$PY steps/03_ocr/ocr_api.py status  <batch_id>      # 查批次状态
$PY steps/03_ocr/ocr_api.py collect <batch_id> data/5 # 断线取回
```

batch 模式会写 `<工作目录>/api_batch_state.json`（batch_id、custom_ids），
进程被杀也能用 `collect` 找回结果，不重复计费。

## 当前网关（llmapi.paratera.com）实测结论（2026-10-17）

已配置 `DeepSeek-V4.1-Flash` 并全链路验证：连通自检 `[OK] 2.8s`；
`direct` 模式对 data/5 真实行图 2 行/2s，`line_0010.png` 正确识别出
「《高等数学》」，过小的坏图（106×22）诚实拒识。

| 事项 | 结论 |
|---|---|
| **模型名大小写敏感** | `deepseek-v4.1-flash` 报 400「no healthy deployments」；必须写 `DeepSeek-V4.1-Flash`。网关还有 `DeepSeek-V4-Flash-Vision-Exp`、`GLM-5.3`、`PaddleOCR-VL-1.5` 等 86 个（`GET /v1/models` 可查） |
| **推理模型** | usage 里 `reasoning_tokens` 单独计；`max_tokens` 给太小会被思考吃光、回复为空（test 探针因此从 8 提到 128） |
| **视觉可用** | 板书行图（JPEG+base64）识别正常，`chat_image()` 走通 |
| **batch 不可用** | `/v1/files` 端点是坏的：任何请求（带有效 Bearer）都回 500「Missing credentials」。`/v1/batches` 列表正常但上传不了文件，整条 batch 链路走不通 → **当前只能 direct** |

## 设计要点

* **基座与入口分离**：`api_base.py` 是通用 OpenAI 兼容基座（配置合并、
  重试退避、chat/视觉调用、batch 全生命周期、token 记账），不含任何
  板书业务；`ocr_api.py` 只是它上面的 03_ocr 入口。05_refine 的
  OCR×ASR 互证将来直接复用 `api_base.py`，不用再写一份 HTTP。
* **schema 逐字段对齐 `ocr_lines.py`**：行字段 `id/image/ocr_image/t_*/
  present_frac/w/h/quality/text` 完全一致；多出的 `engine`、`api_mode`、
  `usage` 是附加信息，下游只取已知字段。
* **图片走 JPEG+base64**：PNG 板书行约 1/3-1/5 体积（质量 85 可配），
  一堂课 100+ 行的一个 batch 也只有十几 MB。
* **重试语义**：429/5xx/网络断退避重试（尊重 Retry-After），400/401/404
  立刻失败——密钥错了等不来重试成功。
* **无 key 也能测全链路**：`api_mock.py` 起本地假服务器（chat/files/
  batches 全端点），`DEEPSEEK_BASE_URL=http://127.0.0.1:8464/v1
  DEEPSEEK_API_KEY=mock` 后 direct/batch/collect 都能走通。

## 边界与坑

* API 分支目前是**行级**（lines.json -> ocr.json），与旧 run.sh 第③步同位；
  整板大对象的 `board_ocr.py` 流程接 API 是下一步（区域仍来自本地
  spotting/tiles，只是识别引擎换 deepseek）。
* batch 的完成窗口 24h，`collect` 前别删 `api_batch_state.json`。
  （当前网关 `/files` 坏了，batch 实际走不通，只留协议实现。）
* 代理：API 请求走系统代理（HTTPS_PROXY）；不需要时记得 unset。
