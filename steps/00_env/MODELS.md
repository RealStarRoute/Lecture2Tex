# 需要联网下载的资源清单（一次性）

> 这份清单由 `steps/` 各模块实际用到的模型/二进制反推得出 —— **改代码后如果新增了
> 模型，记得回来补一行**。
>
> 配好之后整条链路可以永久断网跑；用 `./download_models.sh --check` 随时查缺，
> `./download_models.sh` 一键补齐。断网可跑性的完整实测见 `experience.md` §16。

## 一览

| # | 资源 | 体积 | 哪一步用 | 必须落在 | 来源 |
|---|---|---|---|---|---|
| 1 | `deepdml/faster-whisper-large-v3-turbo-ct2` | 1.6 G | ② ASR | `~/.cache/huggingface/hub/` | HuggingFace ⚠️ Systran 无 turbo 版 |
| 1b | **`Qwen/Qwen3-ASR-1.7B` + `Qwen/Qwen3-ForcedAligner-0.6B`** | ~6 G | ② ASR（**默认后端**，跑在 `~/venvs/asr`） | `~/.cache/huggingface/hub/` | **ModelScope**：`steps/00_env/ms_to_hf_cache.sh Qwen/Qwen3-ASR-1.7B Qwen/Qwen3-ForcedAligner-0.6B`（按 HF 缓存结构落盘）。2026-11 hf-mirror 对它 308 跳回 hf.co、经代理下大文件卡住 |
| 2 | `PaddlePaddle/PaddleOCR-VL-1.6` | 1.8 G | ③ 板书行 OCR | `~/.cache/huggingface/hub/` | HuggingFace |
| 3 | `yoloe-26s-seg.pt` | 30 M | ① 黑板检测 | 仓库根 **或** `yolo26/` | ultralytics 自动 / 仓库自带 |
| 4 | `mobileclip2_b.ts` | 253 M | ① YOLOE `set_classes()` 的文本编码器 | **仓库根** | ultralytics 自动 |
| 5 | `paddlepaddle-gpu` + `paddleocr`（DBNet 行检测） | **1.4 G + 0.2 G** | ① 行检测 | `~/venvs/paddle_det/`（独立 venv） | **paddle 官方 cu130 源（必须绕过代理）** |
| 5b | `PP-OCRv5_mobile_det` 模型本身 | ~100 M | ① 行检测 | paddle 缓存目录 | paddleocr 首次运行时自动下 |
| 6 | **`Qwen3-8B-Q4_K_M.gguf`** | **4.7 G** | ⑦ 本地 LLM | `~/llm/models/` | **ModelScope**（HF 通道实测不可用） |
| 7 | llama.cpp（**CUDA 12.8 构建**；目录名仍叫 `bin13`） | 152 M | ⑦ 起服务 | `~/llm/bin13/` | GitHub Releases |
| 8 | tectonic + 宏包/字体缓存 | ~20 M + 缓存 | ⑧ 编译 TeX（⑦ 不再编译，`--compile` 已废弃） | `~/bin/tectonic`（也认 `/tmp/tectonic`） | GitHub Releases |

**全下完约 10 GB。** 只有第 6 项（LLM）是大头，且**只有 ⑦ 用得到** ——
只跑 ①–⑤ 出素材稿的话可以先不下。

## 显存预算（实测，本机 8151 MiB）

**核心约束：全程串行，任何两个模型都不能同时驻留。**

| 阶段 | 显存峰值 | 怎么测的 |
|---|---|---|
| ① 抽板书行（YOLOE + DBNet） | **7110 MiB** | 跑 `data/5` 全片时 `nvidia-smi` 采 8 次，稳定在 7110 |
| ② ASR（faster-whisper large-v3-turbo） | **2260 MiB** | 2026-10-10 在 `data/4` 实测峰值（large-v3 是 5236） |
| ③ 板书行 OCR（PaddleOCR-VL） | ~2 GB | 同上；权重 1.82 GB |
| ⑦（llama-server + Qwen3-8B-Q4_K_M） | **~6928 MiB** | 见 `experience.md` §8.2 |

**为什么这不是「建议」而是硬约束**：第①步要 7110 MiB，⑦ 的服务要约 6928 MiB，
加起来 12402 MiB —— **比 8151 MiB 多出 4251 MiB，物理上不可能共存**。
所以：

* 跑完 ⑦ **一定要把 llama-server 停掉**，否则下一次跑第①步必 OOM。
  `run.sh` 现在会在自己拉起的场合自动关（见文件顶部 trap），
  但**手动起的服务它不管** —— 手动起就手动 `pkill -x llama-server`。
* `pkill` **必须带 `-x`**（精确匹配进程名）。不带 `-x` 的写法会误伤命令行里
  含这个字符串的其它进程，本项目已经踩过。
* 直接跑 ⑦ 的脚本（`json_to_tex.py`）**不负责起停服务**，它假定服务已经在跑。

## 可选：云端 API（默认不用，用户显式开启）

> **默认路径是全本地**（`offline_check.sh` **12/12 通过**）。本节只是**可选增强**的候选清单，
> 对应路线图**第 3 项**。
>
> ⚠️ **API 不做主识别、默认关闭** —— 识别主体仍是上面第 2 项的 PaddleOCR-VL-1.6
> （与 `方案-挑战杯版.md` §9 一致）。
>
> ⚠️ 课程视频带版权水印：走云端等于**把板书图像送出本机**，必须显式开启并告知使用者。

### OCR 候选与单价

单价取自 OpenRouter 实时数据；**图片 token 数是估算**（只有 Gemini 公开了切图规则）。

| 方案 | 输入 $/M | 输出 $/M | **单图成本** | 一讲(92张) | 一讲(417张) | 20讲基准(5000张) |
|---|---|---|---|---|---|---|
| **deepseek-v4.1-flash (batch)** | 0.112 | 0.336 | **$0.000046** | $0.004 | $0.019 | **$0.23** |
| **qwen3.8-omni-flash** | 0.15 | 0.47 | **$0.000063** | $0.006 | $0.026 | $0.31 |
| **deepseek-v4.1-flash** | 0.30 | 1.20 | **$0.000138** | $0.013 | $0.058 | $0.69 |
| **gemini-3.8-flash** | 0.75 | 3.75 | **$0.000383** | $0.035 | $0.160 | $1.91 |
| **qwen3.8-max-0902** | 2.00 | 6.00 | **$0.000820** | $0.075 | $0.342 | $4.10 |
| *Mathpix（对照，按张计价）* | — | — | **$0.002000** | $0.184 | $0.834 | $10.00 |

**假设**：每张图 ≈ **260 输入 token**、输出 ≈ 50 token。
敏感性：即使按 **1000 token/图**，20 讲基准最贵也只有 **$11.50** ——
**怎么估都不影响结论：成本不是选型依据，准确率才是。**

> 💡 **`deepseek-v4.1-flash` 有 batch 模式，便宜约 3.7 折。** OCR 是离线批量任务、
> 不要求低延迟，**天然适合 batch**。
>
> ⚠️ **`qwen3.8-omni-flash`（$0.15/M）比 `deepseek-v4.1-flash`（$0.30/M）还便宜一半**，
> 但它是 omni-**flash**（小模型），**大概率准确率更低**——便宜和准在这里很可能不同边。

### ⚠️ Mathpix 不认手写中文

Mathpix 是公式 OCR 的行业标杆，但官网语言支持页写明：
**手写只支持 Hindi / English / 拉丁字母系；中文仅印刷体。**

而实测 `data/5` 的 92 行里：纯公式 39.1%、纯中文 26.1%、
**中文+公式混排 19.6%** —— **46% 的行含中文**。
所以 Mathpix 最多只能覆盖那 39% 的纯公式行，**混排那部分它两头不占**。

### 图片尺寸（算 token 用）

`data/5/lines/` 的 232 张真实裁片：**中位 455×130 = 59,364 px²**，最大 1678×240。

- **Gemini** 的切图规则是**公开的**：切成 768×768 的块、**每块 258 token**
  → 中位裁片正好装进一块 = **258 token（可靠值，不是估算）**
- **Qwen / DeepSeek** 的图片 token 化**没有公开文档** → 按同量级估算
- **唯一可靠的测法**：发一张真图，读回 `usage.prompt_tokens`

### 三条硬约束（与 `运行手册.md` §7.1 一致）

1. **不做主识别** —— 识别主体仍是本地模型
2. **响应必须落盘缓存**（键为 `sha256(model｜prompt｜输入｜参数)`）。
   否则 API 的非确定性会**让增量重跑与 manifest 溯源机制全部作废**
3. **发出去之前明确告知**：数据会离开本机

## 每项的说明与手动命令

> `./download_models.sh` 会把下面这些命令按需跑一遍；这里列出来是为了可追溯与排错。

### 1. faster-whisper large-v3-turbo（② ASR）

```bash
export HF_ENDPOINT=https://hf-mirror.com        # 国内必设
python -c "from huggingface_hub import snapshot_download as d; print(d('deepdml/faster-whisper-large-v3-turbo-ct2'))"
```

> ⚠️ **`Systran` 不发布 turbo** —— `Systran/faster-whisper-large-v3-turbo` 是 **404**。
> 用的是社区 CT2 转换版 `deepdml/faster-whisper-large-v3-turbo-ct2`。
> 短名 `large-v3-turbo` / `turbo` 由 `asr_whisper.py::_HF_REPO_ALIASES` 映射过去。

代码按 `~/.cache/huggingface/hub/models--deepdml--faster-whisper-large-v3-turbo-ct2/snapshots/*/model.bin`
找本地快照（`steps/02_asr/asr_whisper.py::_local_snapshot`），**找到就用本地目录、完全不联网**。

> 📌 **2026-10-10 从 `large-v3` 全量切到 turbo**：实测快 2.7–3.5×、
> 显存 **5236 → 2260 MiB**，而真值召回持平或更好。详见 `steps/02_asr/README.md`。
> large-v3（2.9 G）已从本机删除，代码里不再有引用。

### 2. PaddleOCR-VL-1.6（③ OCR）

```bash
python -c "from huggingface_hub import snapshot_download as d; print(d('PaddlePaddle/PaddleOCR-VL-1.6'))"
```

⚠️ 必须用 **transformers 5.x 原生实现**加载，**绝不要** `trust_remote_code=True` ——
原因见 `experience.md` §7.2 坑 2。代码查找时会**同时校验权重文件真的在**
（HF 是先落 `config.json` 的，中断会留下「有 config 没权重」的坏快照）。

### 3. `yoloe-26s-seg.pt`（① 黑板检测）

仓库里已自带一份，**位置在仓库根**（`yoloe-26s-seg.pt`，30 M）。
`steps/01_wholeboard_capture/weights.py` 按「仓库根 → `yolo26/`」顺序查找，
**⚠️ 本机实测 `yolo26/` 下没有这一份** —— 两处都没有就别指望 ultralytics 静默下载：
给不存在的路径它会联网，断网时失败还会被 `extract_board_person_masks()` 吞掉。

### 4. `mobileclip2_b.ts`（① YOLOE 文本编码器）

首次 `set_classes()` 时由 ultralytics 下载到 **当前工作目录**。因为主链路在仓库根运行，
所以规范位置是**仓库根**（`offline_check.sh` 也按这里检查）。

⚠️ 队友脚本若以 `yolo26/` 为 CWD 运行，需要 `yolo26/` 下另有一份。

### 5. `paddlepaddle-gpu` + `paddleocr`（① DBNet 行检测）

**✅ 本机已装好**：`~/venvs/paddle_det`（5.4 GB，paddle 3.3.0 + paddleocr 3.7.0）。
实测 `dbnet_detect.py` 在板书图上正常输出 17 个行框。复现：

```bash
$HOME/miniconda3/envs/20260930/bin/python -m venv ~/venvs/paddle_det
~/venvs/paddle_det/bin/python -m pip install -q -U pip

# ⚠️ --proxy "" 是关键！paddlepaddle.org.cn 是国内 CDN：
#    走代理 ~10 kB/s + 反复 SSL 断流；直连 23.5 MB/s（1364 MB 用 58 秒）
~/venvs/paddle_det/bin/python -m pip install --proxy "" \
    --index-url https://www.paddlepaddle.org.cn/packages/stable/cu130/ \
    "paddlepaddle-gpu==3.3.0"
~/venvs/paddle_det/bin/python -m pip install paddleocr
```

`./download_models.sh --only dbnet` 会跑上面这套。
为什么要独立 venv 且不能并进主环境：① paddle 与 torch 版本打架；
② **paddle 没有 cp314 轮子**。详见 `experience.md` §3.7 与 §6.4。

> ⚠️ 直接 `curl` 这个源会拿到 `HTTP 200` + **0 字节**（BAIDU_WAF 挡成空 HTML 页），
> 看着像"文件不存在"。别被骗 —— 用 pip 并加 `--proxy ""`。

### 6–7. 本地 LLM（⑦）—— 唯一需要显式下载的「LLM」

```bash
mkdir -p ~/llm/models && cd ~/llm

# llama.cpp：**必须选 cuda-12.8 版**。本机驱动 573.24 只到 CUDA 12.8，
# 13.4 构建会报 libcudart.so.13 找不到。另需配套的 cudart-...-cuda-12.8 包
# （提供 libcudart.so.12 / libcublas.so.12 / libcublasLt.so.12）。
curl -L -o llama12.tar.gz \
  https://github.com/ggml-org/llama.cpp/releases/download/b11382/llama-b11382-bin-ubuntu-cuda-12.8-x64.tar.gz
mkdir -p bin13 && tar -xzf llama12.tar.gz -C bin13

# 模型：走 ModelScope（hf-mirror 实测 308 跳回 hf.co 且断流；ModelScope 6.15 MB/s）
curl -L -o models/Qwen3-8B-Q4_K_M.gguf \
  https://modelscope.cn/models/Qwen/Qwen3-8B-GGUF/resolve/master/Qwen3-8B-Q4_K_M.gguf
```

起服务、显存占用、停服务的坑见 `experience.md` §8。

### 8. tectonic（⑧ 编译）

```bash
mkdir -p ~/bin      # ⚠️ 本机 /tmp 每次调用都重建，别装那儿
curl -L -o /tmp/tectonic.tar.gz \
  https://github.com/tectonic-typesetting/tectonic/releases/download/tectonic%400.15.0/tectonic-0.15.0-x86_64-unknown-linux-musl.tar.gz
tar -xzf /tmp/tectonic.tar.gz -C ~/bin tectonic
```

装完 `~/bin/tectonic --version` 能出版本号即可。`run.sh` / `json_to_tex.py` /
`offline_check.sh` 都按「`$TECTONIC` → `~/bin/tectonic` → `/tmp/tectonic` → PATH」
解析，所以放哪儿都能认到。

tectonic **按需联网**下宏包和字体。首次必须联网编译一次把字体拉进缓存，
否则断网编译会缺 `cmmi6.pfb` 而失败（`experience.md` §16.3）。
