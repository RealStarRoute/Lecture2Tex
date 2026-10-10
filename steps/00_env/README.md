# 00_env —— 环境自检

## 路线图位置

> 对应 `方案-挑战杯版.md` §5 第 9 项（非 API 调用处的离线自检脚本）。**状态**：✅ 已有。本目录的 `test_env.py` / `download_models.sh` 是它的一部分；仓库根的 `offline_check.sh` 当前 12/12 通过。

## 运行目标

**在跑任何流程之前，一次性确认这台机器具备跑完全程的条件。**
带着坏环境往下做，后面每一个报错都会让你误以为是算法问题——所以这一步的唯一目标是
**把环境问题和算法问题分开**。

自检不过就不要往下走。

## 输入 / 输出

| | |
|---|---|
| 输入 | 无（只读环境与文件系统） |
| 输出 | 终端报告；**不产出任何文件** |

## 怎么跑

```bash
cd <仓库根>
~/miniconda3/envs/20260930/bin/python steps/00_env/test_env.py
```

过关标志是看到 `✅ GPU 矩阵运算成功`。

最后会打印一张**按实测结果计算**的验收表（`✅` 通过 / `❌` 不通 / `⚠️` 当前环境
测不出来 —— 比如沙箱里看不到 GPU，那是隔离假象，不等于真有问题），并列出所有硬失败项。

## 检查哪 7 项，以及为什么每一项值得单列

| # | 检查 | 为什么这一项值得单列 |
|---|---|---|
| 1 | **PyTorch + GPU** | 不只看 `torch.cuda.is_available()`，而是**真跑一次矩阵乘法**。装错架构（如 RTX 5060 的 sm_120 装了非 cu130 版）时 `is_available()` 可能为真、一算就崩 |
| 2 | 依赖包 | `faster-whisper` / `ultralytics` / `transformers` / `opencv` / `pymupdf` 是否齐 |
| 3 | HuggingFace 镜像 | 是否设了 `HF_ENDPOINT`（国内直连 hf.co 基本不可用） |
| 4 | 磁盘空间 | 模型缓存 + 中间产物很占地方 |
| 5 | **WSL GPU 直通** | 检查 `/dev/dxg`。裸 WSL 有、容器/沙箱里没有——这是 `Failed to initialize NVML` 的真正原因 |
| 6 | ffmpeg / ffprobe | 抽帧与音频解码的外部依赖 |
| 7 | **外部资源** | 模型 / 权重 / **本地 LLM** / TeX 引擎齐不齐。**判据只由
`download_models.sh` 维护一份**，本脚本调它、不另写一套，避免两处漂移（清单见 `MODELS.md`）|

## 本目录的四个文件

| 文件 | 干什么 |
|---|---|
| `test_env.py` | **基础环境 6 项 + 外部资源 1 项**自检，末尾给验收表 |
| **`download_models.sh`** | **外部资源**（模型 / 权重 / LLM / tectonic）查缺与下载：`--check` 只看，不给参数就补齐，`--only <代号>` 只下一项 |
| **`MODELS.md`** | 需要联网下载的资源清单 —— 由 `steps/` 各模块实际用到的模型反推得出，**含档 2 的本地 LLM** |
| `README.md` | 本文件 |

**本机默认解释器是 conda 环境 `20260930`**（`run.sh` 自动解析；解析顺序与
`steps/01_wholeboard_capture/pyenv.py` 一致）。详见 `../../experience.md` §3.8。

```bash
./download_models.sh --check      # 缺什么一目了然
./download_models.sh              # 补齐（全下完约 10 GB）
```

## 相关

- 装环境看 `../../experience.md` §1–§14
- 资源清单与下载命令：`MODELS.md`；断网可跑性：`../../offline_check.sh`
  （比本目录脚本更严格：在真 netns 里逐个模块实跑）
- 整个流程怎么跑：`../../运行手册.md`
