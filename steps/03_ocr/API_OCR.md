# 03_ocr 的 API 分支（deepseek-v4.1）

本地 PaddleOCR-VL（`ocr_lines.py`）之外，第③步板书 OCR 可以整步换成远端
API。两条分支输出**同一个 ocr.json schema**，下游 07_tier1_tex 无感切换。

```
                 ┌─ OCR_PROVIDER=local（默认）── ocr_lines.py ── 本地 PaddleOCR-VL
第③步 板书行 OCR ┤
                 └─ OCR_PROVIDER=api ────────── ocr_api.py ─── deepseek-v4.1
                                                   ├─ direct：逐行直调（即时、全价）
                                                   └─ batch ：整批提交（约半价、24h 窗口）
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

```bash
./run.sh data/5 5.mp4                        # 默认：本地引擎
OCR_PROVIDER=api ./run.sh data/5 5.mp4       # API + direct
OCR_PROVIDER=api OCR_API_MODE=batch ./run.sh data/5 5.mp4   # API + batch
```

## 单独跑（不经 run.sh）

```bash
PY=~/venvs/scinote/bin/python                # 任何有 numpy+cv2 的解释器都行

$PY steps/03_ocr/ocr_api.py direct data/5/lines     # 读 lines.json -> ocr.json
$PY steps/03_ocr/ocr_api.py batch  data/5/lines     # 同上，整批半价
$PY steps/03_ocr/ocr_api.py status  <batch_id>      # 查批次状态
$PY steps/03_ocr/ocr_api.py collect <batch_id> data/5/lines   # 断线取回
```

batch 模式会写 `<lines_dir>/api_batch_state.json`（batch_id、custom_ids），
进程被杀也能用 `collect` 找回结果，不重复计费。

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

* API 分支目前是**行级**（lines.json -> ocr.json），与 run.sh 第③步同位；
  整板大对象的 `board_ocr.py` 流程接 API 是下一步（区域仍来自本地
  spotting/tiles，只是识别引擎换 deepseek）。
* batch 的完成窗口 24h，`collect` 前别删 `api_batch_state.json`。
* 代理：API 请求走系统代理（HTTPS_PROXY）；不需要时记得 unset。
