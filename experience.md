# experience.md —— 经验手册（环境 / 参数依据 / 坑 / 评测）

> 这份文档收的是**环境怎么搭、每一步为什么这么设计、实测数字、踩过的坑、
> 以及怎么评测改动**。
> **只想把项目跑起来，看 `运行手册.md`**；这里是需要"为什么"或出问题要深挖时来的地方。
>
> **编号约定**：§1–§14 是环境搭建，编号与原《环境搭建》完全一致，所以代码注释和
> 其它文档里「§3.5」「§7.2」「§7.8」这类引用依然有效。§15 起是运行细节、排查与评测。

> 📌 **路线图位置**：本文是**经验手册**（"为什么"与踩过的坑）。
> 当前权威任务清单是 **`方案-挑战杯版.md` §5（12 项路线图）**；
> 自检指标的现状与口径见 **`eval/README.md`**。
>
> ⚠️ **读本文时的两条注意事项**：
>
> 1. **解释器路径不要照抄。** 本文多处示例写的是
>    `~/miniconda3/envs/20260930/bin/python` —— 那是**另一台机器**上的路径。
>    **一律以 `./run.sh` 启动时打印的 `环境: PY=…` 为准**（详见 §3.8）。
> 2. **§3.8 原来那句"默认解释器是 conda `20260930`"在本机是反的** ——
>    那台机器上 `~/venvs/scinote` 不存在，**这台机器上恰好相反**。
>    已就地更正，见 §3.8。

---

## 第一部分 · 环境搭建（一次性）

> 只有第一次需要做。已配好的机器可直接跳到 **§10 环境自检**。
> 新补的三块在 **§3.7（DBNet 环境）**、**§8（本地 LLM）**、**§9（tectonic）**。

---

## 1. ⚠️ 重要更正：为什么之前误判了 WSL

### 1.1 我之前的错误结论

前一版文档写着"WSL 里 `Failed to initialize NVML: GPU access blocked by the operating system`"，
并据此让你改用 Windows 原生 Python——**这个结论是错的。**

### 1.2 真实原因：**我是在沙箱里测的**

那次测量实际上运行在一个 **bubblewrap（bwrap）沙箱**里，证据：

```
PID 1        = bwrap              ← 不是 init，是沙箱
当前 shell   = PID 2              ← 全新的 PID 命名空间
/dev         = 只有 13 个条目     ← 最小合成目录，不是真实 /dev
devtmpfs     = ro（只读挂载）     ← 沙箱根本拿不到真实设备
/dev/dxg     = 不存在             ← 因为沙箱没暴露它
```

**`/dev/dxg` 是 WSL GPU 直通的设备节点。它在沙箱里不存在，不代表它在 WSL 里不存在。**

> **补记（2026-10）：沙箱为什么看不到 GPU，以及怎么让它看到。**
> DSH 的本地沙箱用 `bwrap`，参数由 `@deepseek-ai/dsh-sandbox-local` 里的
> `bwrapProfileArgs()` 生成，其中一行是 **`--dev /dev`** —— 它**不绑定宿主真实
> `/dev`**，而是造一个**只有 14 个节点的合成 /dev**：
> `core fd full null ptmx pts random shm stderr stdin stdout tty urandom zero`。
> 没有 `/dev/dxg`，于是 `nvidia-smi` 报
> `Failed to initialize NVML: GPU access blocked by the operating system`、
> `torch.cuda.is_available()` 为 `False`。
>
> **两条出路：**
> 1. **切换会话权限预设**：GUI 里 `/permission full-access`（中文「完全权限」）。
>    DSH 源码写明 `danger-full-access` **bypasses confinement**，命令直接跑在宿主机上。
>    代价：同时失去文件沙箱保护。（注意：Settings 里改默认预设**只影响以后新建的会话**。）
> 2. **给沙箱开一个设备口子**（保留文件沙箱）：在
>    `…/@deepseek-ai/dsh-sandbox-local/lib/index.js` 的 `"--dev", "/dev",` 之后插入
>    ```js
>    ...(existsSync("/dev/dxg") ? ["--dev-bind", "/dev/dxg", "/dev/dxg"] : []),
>    ```
>    **必须条件化** —— 设备不存在时加了会让 `bwrap` 探测 fail-closed，
>    把非 WSL 机器上的沙箱整个搞挂。改完**要重启 DSH**（模块在启动时定型），
>    `node --check` 可验语法。⚠️ **DSH 升级/重装会覆盖这个改动**，需重打。

### 1.3 放宽权限后的真实结果

```
NVIDIA-SMI 590.70    Driver 592.25    CUDA 13.1
RTX 5060 Laptop    8151 MiB    45°C    P8
/dev/dxg  →  crw-rw-rw- 1 root root 10, 258
```

**WSL 的 GPU 完全正常。**

### 1.4 ⭐ 你可以自己怎么验证（**以后也请这样验**）

**在你的 WSL 裸终端里直接跑**（不要在沙箱 / 容器 / 某些远程工具里跑）：

```bash
nvidia-smi              # 应看到 RTX 5060
ls -la /dev/dxg         # 应看到 crw-rw-rw-
```

**两条都通过 = GPU 可用。**

> **通用教训**：**容器/沙箱里测出来的硬件结论，不能当系统状态用。**
> 以后凡是涉及"设备""驱动""显卡"的判断，**一律在裸终端里验**。

### 1.5 这件事对本项目的实际影响

| 项 | 旧版（错误前提） | ✅ 现在 |
|---|---|---|
| 运行环境 | Windows 原生 Python | **WSL** |
| CUDA 通道 | cu128 | **cu130**（匹配本机 CUDA 13.0） |
| 额外好处 | — | **你已装好的 CUDA toolkit 能直接用** |

**WSL 反而更好**：你本机已经有 CUDA 13.0 toolkit（你在写 CUDA），
而且 Linux 是 PyTorch / Ultralytics 的原生平台，**坑比 Windows 少得多**。

---

## 2. 实测环境清单（2026-10-01 实测）

| 项 | 值 | 评价 |
|---|---|---|
| 发行版 | **Ubuntu 26.04.1 LTS** | ✅ |
| 内核 | `6.18.33.2-microsoft-standard-WSL2` | ✅ |
| WSL 版本 | 2.7.11.0 | ✅ |
| GPU | **RTX 5060 Laptop，8151 MiB** | ✅ sm_120（Blackwell） |
| 驱动 | 592.25，CUDA 13.1（驱动侧） | ✅ |
| `/dev/dxg` | **存在** | ✅ GPU 直通正常 |
| Python | **3.14.4**（系统） | ✅ **torch 2.14.1 支持 cp314** |
| pip | 26.2.1 | ✅ |
| **`ensurepip`** | ❌ **缺失**（需 `python3.14-venv` 包） | ⚠️ **建 venv 前要先处理，见 §3.1** |
| CUDA toolkit | **13.0**（`/usr/local/cuda`） | ✅ `nvcc` 可用 |
| CPU | **32 核** | ✅ 很充裕 |
| 内存 | 15 GiB | ✅ |
| 根分区可用 | **936 GB** | ✅ |
| `/mnt/d` 可用 | 423 GB | ✅（但见 §4） |
| **ffmpeg** | ❌ **未安装** | ⚠️ **要装** |
| torch / numpy / cv2 | ❌ **都未装** | 见 §3 |

> 🔒 **另外提醒**：你现有的 `D:\CS230\venv`（Python 3.8，吴恩达课程用）
> **不要动它**——它是 numpy 1.24 / scipy 1.10 的老版本环境。
> 本项目用**全新的独立环境**。

---

## 3. 安装步骤

### 3.1 建虚拟环境（⚠️ 两件事都重要）

**⚠️ 前提：本机缺 `ensurepip`，`python3 -m venv` 会直接失败**（实测）：

```
The virtual environment was not created successfully because ensurepip is not
available.  On Debian/Ubuntu systems, you need to install the python3-venv package
    apt install python3.14-venv
```

> **注意**：只测 `import venv` 是**测不出来**的——模块能导入，但**建环境时才会发现 `ensurepip` 缺失**。
> **正确判据是 `python3 -c "import ensurepip"`。**

#### 方式 A（推荐，需要 root）

```bash
sudo apt install -y python3.14-venv
python3 -c "import ensurepip" && echo "✅ 前提就绪"
```

#### 方式 B（无 root 时的引导法，实测可用）

如果拿不到 sudo 密码（或在学校机器上），用 `--without-pip` + `get-pip.py` 绕过：

```bash
mkdir -p ~/venvs
python3 -m venv --without-pip ~/venvs/scinote      # 不依赖 ensurepip

# 引导 pip 进去
curl -sSL https://bootstrap.pypa.io/get-pip.py -o ~/venvs/get-pip.py
~/venvs/scinote/bin/python ~/venvs/get-pip.py -i https://pypi.tuna.tsinghua.edu.cn/simple
```

#### 建好后（两种方式通用）

```bash
source ~/venvs/scinote/bin/activate
python -m pip install -U pip -i https://pypi.tuna.tsinghua.edu.cn/simple
pip -V
```

**验证**：`pip -V` 的路径应指向 `~/venvs/scinote/...`（**不是** `/usr/lib/python3/...`）。

> 💡 **国内源建议**：实测 `pypi.org` 索引响应要 **15 秒**，清华源只要 **0.57 秒**。
> 所以除 torch 以外的包都加 `-i https://pypi.tuna.tsinghua.edu.cn/simple`。
> torch 必须走 PyTorch 官方源（见 §3.2）。

### 3.2 装 PyTorch（**cu130，不是 cu128**）

```bash
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu130
```

**为什么是 cu130**：

| 通道 | cp314 最高 torch | 说明 |
|---|---|---|
| cu128 | 2.11.0 | 旧方案用的，**本机没装 CUDA 12.x** |
| cu129 | — | 可用 |
| **cu130** ⭐ | **2.14.1** | ✅ **匹配你本机的 CUDA 13.0 toolkit** |
| cu131 | 403 | ❌ 该通道不存在 |

**装完立刻验证**（这一步必须做）：

```bash
python -c "import torch; print(torch.__version__, torch.version.cuda, torch.cuda.is_available())"
# 期望：2.14.1+cu130 13.0 True
```

**再做一次真实矩阵乘法**（验证 Blackwell 内核真的能跑）：

```bash
python -c "
import torch
a = torch.randn(512, 512, device='cuda')
print('GPU 计算 OK:', (a @ a).sum().item())
"
```

> ⚠️ **为什么必须做矩阵乘法**：
> `cuda.is_available()` 只说明**显卡认出来了**，
> 但 RTX 5060 是 **Blackwell（sm_120）**，如果 wheel 里没有 sm_120 内核，
> 会在**真正计算时**才报 `no kernel image is available for execution on the device`。
> **只测 `is_available()` 是不够的，一定要算一次。**

### 3.3 装其余依赖

```bash
pip install opencv-python numpy sympy requests tqdm
pip install ultralytics                       # YOLOE-26 黑板检测
pip install faster-whisper                    # 语音转文字
pip install "av==16.1.0"                      # ⚠️ 必须锁，见 §7.1 坑 1
pip install nvidia-cublas-cu12 nvidia-cudnn-cu12   # ⚠️ CT2 按 CUDA 12 编译，见 §7.1 坑 3
pip install accelerate sentencepiece
# ⚠️ transformers 必须 >=5.0.0，见 §7.2 的坑
pip install "transformers>=5.0.0,<6"
```

> ⚠️ `ultralytics` 和 `transformers` 会顺带检查/升级 torch。
> **装完重新跑一遍 §3.2 的两条验证。**
>
> ⚠️ **不要装到 5.18+**：PaddleOCR-VL 的建模代码要求
> `create_causal_mask(..., inputs_embeds=..., cache_position=...)`，
> 而 5.9.0 起 transformers 把 `cache_position` 参数删了。
> 实测可用窗口是 **5.2.0 ~ 5.8.0**，本项目锁 **5.5.0**。
>
> ⚠️ **`av` 不要让它跟着 `faster-whisper` 自动装最新的**：`av>=19` 删了
> `metadata_errors` 参数，`faster-whisper 1.2.1` 还在传，会直接崩。
> 必须显式锁 `av==16.1.0`。详见 §7.1 坑 1。

> ⚠️ **不要为了推理装 vLLM** —— 系统是 Python 3.14，**没有 wheel**。

### 3.4 ✅ 实测安装结果（2026-10-01 已跑通）

按 §3.1 方式 B + §3.2 + §3.3 执行后，实际装成的版本：

| 包 | 版本 | 备注 |
|---|---|---|
| torch | **2.14.1+cu130** | 与预期一致 |
| torchvision | 0.29.1+cu130 | |
| CUDA 运行时 | 13.0 | 匹配本机 toolkit |
| cuDNN | 92400（9.24.0） | |
| **支持架构** | `sm_75, sm_80, sm_86, sm_90, sm_100,` **`sm_120`** | ⭐ **含 sm_120 = Blackwell 原生内核** |
| opencv-python | **5.0.0**（OpenCV 5！） | 注意是大版本升级 |
| numpy | 2.5.2 | |
| sympy | 1.14.0 | |
| ultralytics | 8.4.171 | |
| faster-whisper | 1.2.1 | 底层 ctranslate2 4.8.2；**不需要装 ffmpeg**（靠 PyAV） |
| **`av`（PyAV）** | **16.1.0** | ⚠️ **锁版本**：19+ 删了 `metadata_errors`，faster-whisper 会崩（§7.1 坑 1） |
| **nvidia-cublas-cu12** | 12.9.2.10 | ⚠️ CT2 要 CUDA **12** 的 cuBLAS，与 torch 的 cu13 共存（§7.1 坑 3） |
| **nvidia-cudnn-cu12** | 9.27.0.42 | 同上 |
| onnxruntime | 1.30.0 | faster-whisper 的 VAD（Silero）用它 |
| transformers | **5.5.0** | ⚠️ **锁版本**，原因见 §3.3 与 §7.2 |
| tokenizers | 0.22.2 | 随 transformers 5.5.0 |
| accelerate | 1.15.0 | |
| sentencepiece | 0.2.2 | |
| einops | 0.8.2 | PaddleOCR-VL 视觉塔的 remote code 需要 |

**验收输出**：

```
PyTorch : 2.14.1+cu130
CUDA 可用: True
显卡    : NVIDIA GeForce RTX 5060 Laptop GPU
显存    : 8.0 GB
✅ GPU 矩阵运算成功
```

> ⭐ **为什么 `sm_120` 这一行值得单独看**：
> `cuda.is_available()` 只说明**显卡被认出来了**；
> **`get_arch_list()` 里有没有 `sm_120`，才说明 wheel 里有没有 Blackwell 的原生内核。**
> 本机实测**有**，所以不会出现 `no kernel image is available`。
> **把这一条记下来**——以后换机器/换 torch 版本时，它是最快的确诊手段。

**依赖体积参考**：

| 包 | 体积 |
|---|---|
| torch + torchvision（含全部 nvidia-* CUDA 运行时） | ~3–4 GB |
| faster-whisper + ctranslate2 | ~200 MB（权重另下） |
| ultralytics | ~50 MB（权重另下） |
| opencv-python | ~90 MB |
| 其他 | ~200 MB |
| **合计** | **约 4 GB**（根分区 926 GB 剩余，完全够） |

### 3.5 黑板检测模型（YOLOE-26）

本项目用 **YOLOE-26**（Ultralytics 的开放词汇实例分割模型）检测黑板，**零样本可用，不用训练**。

**状态：✅ 已部署并验证通过。**

```bash
pip install ultralytics                      # 已装 8.4.171
# 权重自动下载到仓库根目录（.gitignore 的 *.pt 已排除）
```

```python
from ultralytics import YOLOE
model = YOLOE("yoloe-26s-seg.pt")
model.set_classes(["blackboard", "whiteboard", "projection screen", "person"])
results = model.predict("test_frame.jpg")
results[0].show()
```

首次调用 `set_classes()` 会**自动下载文本编码器 `mobileclip2:b`**，
并且会 `git clone` 一份 `ultralytics/CLIP` 现场构建——
**这一步同时走 GitHub 和 HuggingFace，所以代理和镜像都要设好**（§6），否则会卡住。

> 💡 **不想联网就跑通**：改用 `yoloe-26s-seg-pf.pt`。
> `-pf` = prompt-free（固定 LVIS 类别表），**不需要文本编码器**。
> 代价是不能自定义类别名，得用 `model.names` 查它自己的类别。
>
> 📖 **详细用法、模型选型、微调与遮挡增强见 `黑板与幻灯片识别方案.md` §2。**
>
> ⚠️ **许可**：Ultralytics 代码与权重是 **AGPL-3.0**。
> 挑战杯属非商用学术竞赛，可自由使用；商用需注意开源义务。

#### 封装好的模块：`steps/01_wholeboard_capture/detect_board.py`

```bash
python steps/01_wholeboard_capture/detect_board.py data/frames/ --crop data/frames/crop
```

```python
from detect_board import BoardDetector

det = BoardDetector()
best = det.best_board("frame.jpg")     # 自动挑「没被遮挡 + 面积大」的那块板
cv2.imwrite("board.png", best.crop(frame))
det.unload()                           # 8GB 显存要串行，用完即卸
```

**在真实录屏帧上的验证结果**（`data/1.mp4` 抽的 3 帧，1790×944）： （⚠️ 该素材已于 2026-10 随临时目录一起清理，见 `archive/已清理的临时数据.md`）

| 帧 | 左黑板 | 右黑板 | person | 送去 OCR |
|---|---|---|---|---|
| f5 | ⚠️ 遮挡 5.1% | ✅ 干净 (conf 0.57) | conf 0.90 | **右板** |
| f20 | ⚠️ 遮挡 5.4% | ✅ 干净 (conf 0.58) | conf 0.89 | **右板** |
| f35 | ⚠️ 遮挡 4.4% | ✅ 干净 (conf 0.60) | conf 0.87 | **右板** |

**零样本就检出了「两块黑板 + 老师」，正是项目预设的多面板场景**
（老师在两块板之间移动、遮住正在写的那块）。

#### 🔴 踩过的三个坑

**坑一：掩码分辨率与原图无关。**
`results[0].masks.data` 恒为 **(N, 352, 640)**——原图 1790×944 时它还是 352×640。
直接拿掩码像素数当面积会**低估 7.5 倍**。必须 `cv2.resize(..., INTER_NEAREST)`
放回原图尺寸。校验：放大后 黑板掩码/框面积 = 93~98%、person = 68%，符合直觉。

**坑二：遮挡绝对不能用 `person掩码 ∩ 黑板掩码` 算。**
这是最容易想当然踩进去的坑，实测：

```
person 框 与 左黑板框 重叠  = 24494 px
person 掩码 ∩ 左黑板掩码    =   676 px   ← 几乎为 0
```

**因为实例分割的掩码是按外观分的**：老师挡住的像素，在黑板掩码里
**本来就是个洞**，不会被标成黑板。两个掩码天然互斥，交集恒等于 0——
这个算法得不到任何信息（实测三帧全给出 0.0~0.2% 的假「干净」）。

**正确量法是「凸包亏空」**：黑板是凸的，真实外接范围可用掩码凸包近似，
凸包里没被标成黑板的面积就是被挡掉的：

```
遮挡比例 = (凸包面积 - 掩码面积) / 凸包面积
```

| 目标 | 掩码面积 | 凸包面积 | 凸包亏空 | 旧错误算法 |
|---|---|---|---|---|
| 左黑板 | 315,164 | 333,118 | **5.4%** ← 老师挡着 | 0.2% ❌ |
| 右黑板 | 232,902 | 232,542 | **−0.2%**（截断为 0）| 0.0% |
| person | 21,976 | 23,567 | 6.8% | — |

5.4% 与「框重叠 24494 ÷ 凸包 333118 = 7.4%」量级吻合，说明算对了。
**这个 bug 的后果是决策级的**：修之前 `best_board()` 选了面积大但被遮挡的左板，
修之后正确选了干净的右板。

**坑三：阈值只在 3 帧上标定过。**
`OCCLUSION_TOLERANCE = 0.03` 的依据是「干净板 0~0.2% / 遮挡板 4.4~5.4%」，
**样本量是 3**。换教室、换机位、换老师站位后必须重新验证——
别把这个数字当成普适常量（参见 §7.6 的方法论提醒）。

#### 🔴 重要发现：零样本**不是哪儿都能用**——`data/3.mp4` 完全检不出 （⚠️ 该素材已于 2026-10 随临时目录一起清理，见 `archive/已清理的临时数据.md`）

三个视频各采样 3~6 帧实测：

| 视频 | 分辨率 | 检测结果 |
|---|---|---|
| `1.mp4` | 1790×944 | ✅ 2 黑板 + person，conf **0.57~0.69** |
| `2.mp4` | 1792×956 | ⚠️ 3 黑板 + person，conf **0.34~0.54**（偏低但可用） |
| **`3.mp4`** | **1280×704** | ❌ **全程 6 帧采样，0 块黑板**；只有零星误检的 person |
| `4.mp4` | 854×480 | ⚠️ 452/484 帧检出黑板，conf **0.25~0.56**（中位 0.38，偏低） |

`4.mp4` 的补充观察（全片 484 帧 @1fps 跑完）：

- **镜头怼着黑板拍**：黑板框占全图 **96%**（854×480 的图，框是 836×473），
  所以每帧只有一块板，没有「多面板选择」的余地
- **遮挡中位 14.8%、最大 20.4%**，441/452 帧的凸包亏空都超过 3% 阈值
  → ⚠️ **§3.5 那个 `OCCLUSION_TOLERANCE = 0.03` 不能跨机位直接用**：
  它在视频 1/2 上能把「干净板 0~0.2%」和「被挡板 4.4~5.4%」分开，
  但视频 4 是近景大个老师，**几乎每帧都会被判成"被遮挡"**。
  这也再次印证「阈值只在 3 帧上标定过」的警告。
- 32 帧没检出黑板（f0053、f0069、f0366~f0371 等），**原因未查**
- 导出物：`data/images/4/` 下 452 张 `fNNNN_board.png`（按帧号命名，f0001 = 第 1 秒） （⚠️ 该素材已于 2026-10 随临时目录一起清理，见 `archive/已清理的临时数据.md`）
  \+ `boards.json`（每帧的框/掩码面积/遮挡率）

**排查过的原因（都不是）：**

| 假设 | 实验 | 结论 |
|---|---|---|
| 类别名不够 | 扩到 9 类（blackboard/chalkboard/green chalkboard/screen/…），阈值降到 0.15 | 仍然检不出 |
| 推理分辨率太低 | `imgsz` 从 640 提到 1280 | **仍检不出**；且视频 1 反而多出 5 个低置信度重复框 |
| 画质问题 | 暗像素占比 12~46%、均值 102~158，与能检出的视频 1/2 无本质差别 | 不是 |

**所以 `imgsz` 保持默认 640**（调大只会让视频 1 变差）。

**待确认**：`data/3.mp4` 的画面内容是什么？
（我看不了图，需要你描述。）可能的方向：
- 镜头拉近到只剩板书，画面被黑板填满 → 没有「黑板」这个**物体边界**，检测器无从下手
- 内容是幻灯片/屏幕而非黑板 → 得用 `projection screen` 或干脆走截图路径
- 换了教室/黑板颜色与预训练分布差异大

> 📌 **这正是「零样本不是银弹」的实证**：`黑板与幻灯片识别方案.md` §2 写的
> 「先用 YOLOE 零样本跑通 → 确认流程可行 → 再少量标注微调」，
> 现在第一步就给出了明确信号——**视频 3 这类场景必须靠微调或换策略**。

---

### 3.6 🔴 文字识别路线定为「transformers 版 PaddleOCR-VL」，废弃 PaddlePaddle

**结论：本项目不装 PaddlePaddle，不装 PaddleX，不建 `.venv_paddle`。**
文字识别统一走 §7.2 的 `steps/03_ocr/ocr_paddle.py`（PaddleOCR-VL-1.6 + **transformers 原生实现**）。

### 为什么会有两条路线

| | transformers 路线（**采用**） | PaddlePaddle 路线（**废弃**） |
|---|---|---|
| 模型 | PaddleOCR-VL-1.6（0.906 B VLM） | PP-OCRv5 + DBNet（PaddleX） |
| 依赖 | `transformers` 5.x（已有） | `paddlepaddle-gpu` + `paddlex` + `paddleocr` |
| Python | 3.14 直接可用 | **必须 ≤3.13**（官方轮子最高 cp313） |
| 环境 | `~/venvs/scinote`（唯一） | 另建 `.venv_paddle` 子环境 |
| 装得上吗 | ✅ 已跑通 | ❌ Python 3.14 装不上 |

队友最初按 PaddlePaddle 路线写了一批脚本（原在 `yolo26/version1/`，现连同 `m3_lines.py` 一起存档在 `yolo26/reference/`），
**为统一到一条路线，已删除**。保留的是不依赖 paddle 的纯图像处理脚本：
`yolo26/lines_tune.py`、`yolo26/draw_boxes.py`、`yolo26/version0/`（只依赖 cv2/numpy/json）。

### 当时尝试装 PaddlePaddle 的记录（供以后参考）

```bash
uv python install 3.13                     # ✅ 成功，装到 ~/.local/share/uv/python/
uv venv ~/venvs/paddle --python 3.13       # ✅ 成功
uv pip install "paddlepaddle-gpu==3.2.1" \
    --index-url https://www.paddlepaddle.org.cn/packages/stable/cu126/ \
    --extra-index-url https://pypi.org/simple \
    --index-strategy unsafe-best-match     # ← 卡在下载，最终放弃
```

⚠️ **`--index-strategy unsafe-best-match` 是必须的**：PyPI 上有个同名的
`paddlepaddle-gpu` 占位包，uv 的依赖混淆防护会让它只认第一个索引里的版本，
不加这个参数会得到一句没有信息量的
`there is no version of paddlepaddle-gpu==3.2.1`。

⚠️ **`uv python install` 会从 GitHub 下载**，必须挂代理（§6），本次耗时 **5 分 21 秒**。

### 顺带记住：`m3_lines.py` 已经被删了

它原本是队友流程里的「行切分」阶段，依赖 `.venv_paddle` 調 DBNet。
**如果之后要做行切分，改用 `steps/03_ocr/ocr_paddle.py` 走 transformers 路线，不要再建 paddle 环境。**

---

### 3.7 DBNet 行检测的独立环境（`paddle_det`）

> ⚠️ **与 §3.6 废弃的「用 PaddlePaddle 做识别」是两回事。**
> 识别走 transformers 版 PaddleOCR-VL（§7.2）；但**行检测的 DBNet** 仍由
> paddleocr 提供，而 `paddleocr` 和主环境里的 torch 版本打架，
> 所以**必须单独一个 venv**。

**✅ 本机已装好**：`~/venvs/paddle_det`（5.4 GB，paddle 3.3.0 + paddleocr 3.7.0）。
实测 `dbnet_detect.py` 在 `yolo26/materials/crops/blackboard/blackboard_01.png` 上
正常输出 17 个行框（置信度 0.65~0.91）。复现命令：

```bash
# 用 3.11 建（paddle 没有 cp314 轮子，主环境 Python 3.14 装不上）
$HOME/miniconda3/envs/20260930/bin/python -m venv ~/venvs/paddle_det
~/venvs/paddle_det/bin/python -m pip install -q -U pip

# ⚠️ --proxy "" 是关键，见 §6.4：国内 CDN 走代理只有 ~10 kB/s，直连 23.5 MB/s
~/venvs/paddle_det/bin/python -m pip install --proxy "" \
    --index-url https://www.paddlepaddle.org.cn/packages/stable/cu130/ \
    "paddlepaddle-gpu==3.3.0"          # 1364 MB，实测 58 秒下完
~/venvs/paddle_det/bin/python -m pip install paddleocr
```

`download_models.sh` 里的 `dl_dbnet` 就是上面这套，`--only dbnet` 可单独触发。

`steps/01_wholeboard_capture/pyenv.py`（板级换代前旧按行切管线的 DBNet 解释器
定位，已随旧管线退役）按「`~/venvs/paddle_det/bin/python` → 本机 conda
`20260930`」解析解释器（`--paddle-python` 可覆盖）。**`enable_mkldnn=False` 是必须的**，
代码里已经设好，不要改。

---

### 3.8 解释器解析顺序（⚠️ **别写死哪一个是默认**）

`run.sh` / `run_incremental.py`（板级换代前曾与 `pyenv.py` 共用；旧文件已随按行切
管线退役，解析顺序现在写在各自头部注释里）用同一套解析顺序：

```
显式 $PY  →  $CONDA_ROOT/envs/$CONDA_ENV/bin/python（默认 ~/miniconda3/envs/20260930）
          →  ~/venvs/scinote/bin/python  →  python3
```

> ⚠️ **本节原先断言「本机没有 `~/venvs/scinote`、主链路的默认解释器是 conda `20260930`」——
> 那是在另一台机器上写的，在本机恰好相反：**
>
> | 路径 | 本机实测 |
> |---|---|
> | `~/miniconda3/envs/20260930/bin/python` | ❌ **不存在** |
> | `~/venvs/scinote/bin/python` | ✅ **存在，实际生效的就是它** |
>
> **所以不要照抄文档里的解释器路径。** 唯一的判定方法是：
> **看 `./run.sh` 启动时打印的 `环境: PY=…`**。
> **下面的包版本表也是当时那台机器的记录，仅供量级参照。**

换环境：`CONDA_ENV=别的名字 ./run.sh …`，或直接 `PY=/path/to/python ./run.sh …`。

该环境里需要装好（当时记录，版本仅供参照）：

| 包 | 版本 | 哪一步用 |
|---|---|---|
| torch / torchvision | 2.11.0+cu128 / 0.26.0+cu128 | 全部（YOLOE、OCR） |
| numpy / opencv | 2.4.6 / 5.0.0 | 全部 |
| ultralytics | 8.4.171 | ① YOLOE 检测 |
| transformers | 5.18.0 | ③ PaddleOCR-VL |
| faster-whisper / av | 1.2.1 / **16.1.0** | ② ASR（`av` 必须锁 16.1.0，见 §7.1 坑 1） |
| pillow | 12.3.0 | 图像读写 |

> ⚠️ **`paddleocr` 不在这个环境里**，DBNet 行检测走独立解释器（§3.7）：
> `pyenv.pick_paddle_python()` 先找 `~/venvs/paddle_det/bin/python`，找不到才退回本环境。
> 两个原因不能合并：① paddle 与 torch 版本打架；② **paddle 没有 cp314 轮子**，
> 而本机主环境是 Python 3.11（conda），独立环境用的是同一个 3.11，所以能装。
> 缺 paddle 时 `dbnet_detect.py` 子进程会非零退出、`_detect_one()` 直接 raise ——
> **是响亮失败，不会静默退回 morph**。

### 3.9 需要联网下载的资源清单（含档 2 的本地 LLM）

由 `steps/` 各模块实际用到的模型/二进制反推得出。完整表格、每项的说明与手动命令见
**`steps/00_env/MODELS.md`**。一键查缺 / 补齐：

```bash
./steps/00_env/download_models.sh --check   # 只看缺什么（不下载）
./steps/00_env/download_models.sh           # 补齐（全下完约 10 GB）
```

`run.sh` 每次启动都会自动跑一次 `--check`，缺什么直接在开头列出来。

## 4. ⚠️ 磁盘性能：venv 一定不要放 `/mnt/d`

**这是 WSL 特有、影响非常明显的一个坑。**

```
/          → /dev/sdd    ext4      Linux 原生文件系统，快
/mnt/d     → D:\         drvfs     走 9p 协议跨 VM 访问 Windows，慢
```

| 操作 | Linux 文件系统 | `/mnt/d`（drvfs） |
|---|---|---|
| 大量小文件读写（**venv、pip 安装**） | 快 | **慢 5–20 倍** |
| `import torch` | 正常 | **明显卡顿** |
| 顺序读大文件（模型权重） | 快 | 尚可 |
| 遍历数据集（几千张小图） | 快 | **很慢** |

**所以这样分配**：

| 内容 | 放哪 | 理由 |
|---|---|---|
| **venv** | `~/venvs/scinote` | ⭐ **必须**放 Linux 侧 |
| 代码 | `/mnt/d/CS230/my-project` | 小文件无所谓；Windows 侧可见，方便编辑器 |
| **模型权重** | `~/.cache/huggingface` | 大文件 + 频繁加载 |
| **数据集**（抽出的帧） | `~/scinote_data` | ⭐ 大量小图，**不要放 /mnt/d** |
| 产出（tex / pdf） | `/mnt/d/CS230/my-project/output` | 要给你在 Windows 里看 |

**数据集用软链接挂过去**：

```bash
mkdir -p ~/scinote_data
ln -s ~/scinote_data /mnt/d/CS230/my-project/data
```

> 💡 **如果懒得分开**：全部放 `/mnt/d` 也能跑，**只是慢**。
> 但**抽帧阶段**（读视频、写几千张图）建议一定放 Linux 侧，否则会慢到你怀疑代码有 bug。

---

## 5. 安装 ffmpeg

视频抽帧、音频提取都要它：

```bash
sudo apt update
sudo apt install -y ffmpeg
```

验证：

```bash
ffmpeg -version | head -1
```

**手动测试一条**：

```bash
ffmpeg -i 你的视频.mp4 -vn -ac 1 -ar 16000 test.wav
```

能生成 `test.wav` 就说明音频提取这条路通了。

> Jupyter 里如果要用 ffmpeg，注意 **Jupyter 内核继承的是启动时的 PATH**，
> 装完 ffmpeg 后要**重启内核**。

---

## 6. 网络：代理、镜像与下载源

### 6.1 WSL 连 Windows 侧 Clash（NAT 模式）

**核心结论：不能用 `127.0.0.1`，要用「默认网关」。**

WSL2 默认是 **NAT 模式**，`127.0.0.1` 指的是 **WSL 自己**，不是 Windows。
Clash 跑在 Windows 上，所以从 WSL 访问它必须用 **Windows 宿主 IP**。

| 候选地址 | 是什么 | 有 Clash 吗 |
|---|---|---|
| `127.0.0.1` | WSL 自己 | ❌ |
| `/etc/resolv.conf` 的 nameserver（`10.255.255.254`） | WSL 的虚拟 DNS | ❌ |
| **`ip route` 的 default via（`172.31.240.1`）** | **Windows 宿主** | ✅ |

⚠️ **最容易踩的坑**：很多教程（和本仓库早期的 `~/.bashrc`）用
`grep nameserver /etc/resolv.conf` 取宿主 IP——**那是错的**，
`10.255.255.254` 上根本没有 Clash，代理会静默失效。

**另一个坑**：网关地址**每次重启 WSL 都可能变**，所以必须动态取，不能写死。

`~/.bashrc` 里已经配好了（`proxy_on` / `proxy_off` / `proxy_status`）：

```bash
# 取 Windows 宿主 IP（默认网关）
_win_host() {
  ip route show default 2>/dev/null | awk '/^default/{print $3; exit}'
}

# 打开代理
proxy_on          # → 代理已开启 → http://172.31.240.1:7890

# 查状态（顺带测连通性）
proxy_status      # → 连通性: HTTP 200 (0.46s)

# 关掉
proxy_off
```

**自动开启**：`~/.bashrc` 末尾会探测一次——Clash 在监听就自动打开，
探测不到就保持关闭。这样 **Clash 没开的时候不会把所有网络请求拖死**。

前提是 Clash 开了 **Allow LAN**（允许局域网连接），否则 WSL 连不上。

> 📌 验证：`curl -I https://www.google.com` 返回 200 就通了。
> 实测经此代理：google / github / huggingface **全部 200**。

#### ⚠️ 坑：`all_proxy` 千万别写 `socks5://`

这是**真的会让人抓狂**的一个坑。如果按很多教程那样写成：

```bash
export all_proxy="socks5://$host:7890"     # ❌ 两个错
```

**错在哪：**

1. **7890 是 Clash 的 HTTP 端口，不是 SOCKS 端口**（Clash 的 SOCKS 默认在 7891）
2. 就算端口对了，**httpx 一见 `socks5://` 就要求装 `socksio` 包**，否则直接：

```
ImportError: Using SOCKS proxy, but the 'socksio' package is not installed.
Make sure to install httpx using `pip install httpx[socks]`.
```

**最坑的地方是它炸得莫名其妙**：`socksio` 根本没被装上，而 `huggingface_hub`
就是用 httpx 的——于是**任何**碰 HF 的 Python 程序一启动就崩，报的还是一条
和业务毫无关系的 ImportError，看起来像环境装坏了。

**正确写法**（7890 本来就是 HTTP 代理，那就统一用 HTTP）：

```bash
export all_proxy="http://$host:$CLASH_PORT"    # ✅
```

> ✅ `~/.bashrc` 里已按正确写法配好。
>
> 💡 想彻底避开这类问题，见 §7.4：两个模块现在**只在本地缓存找不到时才联网**，
> 模型在本地时完全不碰 HF。

#### ⚠️ `git.exe` 不认 WSL 的代理环境变量

**现象**：`http_proxy` 都设好了、`curl https://github.com` 也返回 200，
但推送报

```
fatal: unable to access 'https://github.com/…': Failed to connect to server
```

**原因**：项目用的是 **Windows 侧的 `git.exe`**（WSL 里的 git 没有配身份），
它是独立进程，**不继承 WSL 的环境变量**，所以 `http_proxy` 对它无效。
而 GitHub 直连是连不上的（实测直连返回 `000`，走代理返回 `200`）。

**解决**：用 `-c` 显式把代理告诉它。`~/.bashrc` 里已封装成 `gpush`：

```bash
gpush                 # 等价于 git push，自动带上检测到的代理
gpush origin HEAD
```

它每次现算 Windows 主机 IP（默认网关），所以 WSL 重启后 IP 变了也不用改配置。

> 手动等价写法：
> ```bash
> HOST=$(ip route show default | awk '/^default/{print $3; exit}')
> git.exe -C D:/CS230/my-project \
>   -c http.proxy="http://$HOST:7890" -c https.proxy="http://$HOST:7890" \
>   push origin main
> ```

#### ⚠️ 下载源选择：HuggingFace 慢就换 ModelScope

代理通了不等于快。实测同一时刻的下载速率差 **12 倍**：

| 源 | 速率 | 说明 |
|---|---|---|
| `huggingface.co`（走代理） | ~1.4 MB/s，**且会中途卡死到 0** | 不稳定 |
| `hf-mirror.com` | ~0.7 MB/s | 比直连还慢 |
| **`modelscope.cn`（国内直连）** | **~9.5 MB/s** | ⭐ **首选**，而且不用挂代理 |

ModelScope 上有大量主流模型的镜像，例如
`deepdml/faster-whisper-large-v3-turbo-ct2` 就有（⚠️ turbo **不在 Systran 名下**）。下载方式：

```bash
# 看文件清单
curl -s "https://modelscope.cn/api/v1/models/$REPO/repo/files?Revision=master"

# 下单个文件
curl -L -o model.bin \
  "https://modelscope.cn/models/$REPO/resolve/master/model.bin"
```

> 💡 想让 `WhisperModel("large-v3-turbo")` 这类按模型名加载的代码直接用上，
> 就把文件按 **HuggingFace 缓存布局**落盘：
> `blobs/<sha256>` 存实体，`snapshots/main/<文件名>` 做软链，
> `refs/main` 写 `main`。这样不碰业务代码。

### 6.2 HuggingFace 镜像

本机直连 `huggingface.co` 不通，**必须先设镜像**：

```bash
echo 'export HF_ENDPOINT=https://hf-mirror.com' >> ~/.bashrc
source ~/.bashrc

echo $HF_ENDPOINT        # 应输出 https://hf-mirror.com
```

**在 Python 里也设一次**（防止某些库绕过 shell 环境变量）：

```python
import os
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
```

pip 也建议换源（快很多）：

```bash
pip config set global.index-url https://pypi.tuna.tsinghua.edu.cn/simple
```

### 6.3 ⚠️ 代理：`no_proxy` 里的 `[::1]` 会让 httpx 崩掉

如果 Windows 侧开着代理软件（Clash / Steam++ 之类），WSL 会继承它的
`no_proxy` bypass 列表。列表里常见**已经带方括号**的 IPv6 写法 `[::1]`，
而 httpx 会把它拼成 `all://*[::1]`，解析时直接抛：

```
httpx.InvalidURL: Invalid port: ':1]'
```

**恶心之处：只有真的发 HTTP 请求时才会炸**——httpx 的 client 是懒创建的。
模型已缓存时一切正常，等哪天缓存失效去访问 Hub，才突然冒出一个看起来
和 OCR 毫无关系的 URL 解析错误。

查：

```bash
env | grep -i no_proxy
```

修（裸写 `::1` 才是对的，方括号由 httpx 自己加）：

```bash
export no_proxy=$(echo "$no_proxy" | sed 's/\[\([^]]*\)\]/\1/g')
export NO_PROXY="$no_proxy"
```

> ✅ `steps/03_ocr/ocr_paddle.py` 导入时会自动做这件事（`_sanitize_no_proxy()`），
> 所以直接用那个模块不受影响。想永久生效就把上面两行加进 `~/.bashrc`。

---

### 6.4 ⚠️ 国内 CDN 不要走代理（paddle 下载慢 2000 倍的真凶）

**症状**：`pip install paddlepaddle-gpu` 停在 ~10 kB/s、ETA 40 小时，还反复
`SSL: UNEXPECTED_EOF_WHILE_READING` 断流；用 `curl` 直接取更是返回
`HTTP 200` + **0 字节**（`content-type: text/html`、`server: BAIDU_WAF`、
`x-protected-by: OpenRASP 2.0`）—— WAF 把请求挡成了一个空 HTML 页，看起来像文件不存在。

**真凶不是源，是代理**。本机 `https_proxy=http://127.0.0.1:7890`（Clash），
而 `paddlepaddle.org.cn` 是**国内 CDN**：出国再回国，慢且不稳。

实测对照（同一个 wheel）：

| 走法 | 结果 |
|---|---|
| 走代理 | 10 kB/s，反复断流；`curl` 得 `HTTP 000` 或 200+0 字节 |
| `--proxy ""` 直连 | **23.5 MB/s**，1364 MB 用 **58 秒** |

**修法**：只对国内源绕过代理。

```bash
# pip
pip install --proxy "" --index-url https://www.paddlepaddle.org.cn/... <pkg>

# curl
curl --noproxy '*' -L -o out.whl <url>
```

> 📌 **规律**：`pypi.org`、`github.com`、HuggingFace 走代理；`paddlepaddle.org.cn`、
> `modelscope.cn`、清华/阿里镜像**直连**。慢到离谱时，先怀疑"该不该走代理"，
> 而不是急着断定"下不动"。
>
> 我就是先下了"wheel 太大 + 源太慢 → 不实用"的结论，**那是错的** —— 绕开代理后
> 一分钟就下完了。

---

## 7. 模型与显存分配（8GB 怎么用）

**核心原则：串行加载，用完即卸。**

| 模型 | 体积 | 显存占用 | 用途 |
|---|---|---|---|
| `yoloe-26s-seg` | ~30 MB | < 1 GB | 检测黑板/幻灯片 |
| `faster-whisper large-v3-turbo` | ~1.6 GB | **2260 MiB** | 语音转写 |
| `PaddleOCR-VL-1.6`（GGUF） | **1.82 GB** | ~2 GB | 幻灯片 OCR |
| `Uni-MuMER`（fp16） | ~4.4 GB | ~4.5 GB | 手写公式 OCR |

**卸载范例**：

```python
import gc, torch

def 卸载模型(model):
    del model
    gc.collect()
    torch.cuda.empty_cache()

ocr = 加载OCR()
结果 = ocr(图)
卸载模型(ocr)          # ← 一定要卸，否则下一步 OOM
```

**串行执行**：抽帧 → 转文字 → 删模型 → 识别公式 → 删模型 → 生成笔记。

**监控显存**（另开一个终端）：

```bash
watch -n 1 nvidia-smi
```

### 7.1 语音转文字：faster-whisper large-v3-turbo

**用 faster-whisper，不要用 openai-whisper。** 同一份权重，底层换成
CTranslate2 后快约 4 倍、显存也更省。而且它**自带 VAD**
（`silero_vad_v6.onnx` 随包附带，1.2 MB），离线可用，不用另外下模型。

#### ⚠️ 不需要装 ffmpeg

解码走 **PyAV**，PyAV 自带 ffmpeg 库，所以 `apt install ffmpeg` 可以省掉。
（但如果你有别的地方要调 ffmpeg CLI 抽帧，那还是得装，见 §5。）

#### ⚠️ 坑 1：av 必须固定到 16.1.0

`faster-whisper 1.2.1` 调用 `av.open(..., metadata_errors="ignore")`，
但 **`av>=19` 把这个参数删了**，直接报：

```
TypeError: open() got an unexpected keyword argument 'metadata_errors'
```

`faster-whisper 1.2.1` 已是最新版，所以只能从 av 这侧解决：

```bash
pip install "av==16.1.0"     # 关键：这个版本有 cp314 轮子
```

> 为什么非得是 16.1.0：本机是 **Python 3.14**，太老的 av 没有 cp314 轮子，
> 装的时候会尝试从源码编译（需要 ffmpeg 开发头文件，八成失败）。
> 实测 **16.1.0 有 cp314 轮子**，且 `metadata_errors` 还在。
> `steps/02_asr/asr_whisper.py` 里另有 `_patch_av_open()` 兜底，万一装了新版 av 也不会崩。

#### 模型选择

| 模型 | 参数量 | 体积 | 说明 |
|---|---|---|---|
| **`large-v3-turbo`** | 809 M | ~1.6 GB | **默认**（2026-10-10 起）。快 2.7–3.5×、显存 2260 MiB，召回与 large-v3 持平或更好 |
| `large-v3` | 1.55 B | ~3.1 GB | ~~默认~~ 已退役。曾是最准，但实测没有质量优势，已从本机删除 |
| `medium` | 769 M | ~1.5 GB | 显存/时间都很紧时的退路 |

> 📌 **为什么换 turbo**：`data/4` + `data/test` 两组实测，turbo 真值召回
> **持平**（78.69% vs 78.69%）、术语召回**略好**（85.7% → 86.4%），
> 难词上还常常更强（`转置` 0/8 → 4/8）。完整数据见 `steps/02_asr/README.md`。
> ⚠️ turbo **没有 Systran 官方版**，短名映射到 `deepdml/faster-whisper-large-v3-turbo-ct2`。

8 GB 显存跑 `large-v3-turbo`（float16）**绰绰有余**（实测峰值 2260 MiB，
而 large-v3 要 5236 MiB —— 这对 8 GB 卡上的**串行编排**是实打实的余量）。
注意 `compute_type` 别写错：**CUDA 用 `float16`，CPU 才用 `int8`**。

#### ⚠️ 坑 2：`vad_filter` 和 `condition_on_previous_text`

Whisper 在长音频上有两个已知毛病，对应两个开关：

| 参数 | 建议值 | 原因 |
|---|---|---|
| `vad_filter` | **True** | 讲座静音很长，不开 VAD 会在静音段**幻觉出文本** |
| `condition_on_previous_text` | **False** | 设 True 上下文更连贯，但长音频上**明显更容易复读** |

**`vad_filter=True` 是实测出来的，不是经验之谈。** 造一个「说话 + 60 秒静音
+ 说话」的 81 秒音频（模拟老师长时间停顿）来对比：

| 设置 | 结果 |
|---|---|
| `vad_filter=False` | ❌ 静音段幻觉出 **`Thank you for watching.`**（重复两次） |
| `vad_filter=True` | ✅ 两段语音都正确，**零幻觉** |

`Thank you for watching` 是 Whisper 最经典的幻觉产物（训练数据里大量视频结尾）。
**真实讲座录音里静音很多，不开 VAD 一定会遇到。**

#### ⚠️ 坑 3：CTranslate2 要 CUDA **12** 的库，而 torch 装的是 CUDA 13

装完 `faster-whisper` 直接跑，会报：

```
RuntimeError: Library libcublas.so.12 is not found or cannot be loaded
```

**原因**：`ctranslate2 4.8.2`（当前最新）是**按 CUDA 12 编译**的，
运行时 `dlopen` 找 `libcublas.so.12`；而本机 torch 是 **cu130**，
只提供 `libcublas.so.13`：

```
site-packages/nvidia/cu13/lib/libcublas.so.13     ← 只有这个
site-packages/nvidia/cublas/lib/libcublas.so.12   ← 它要的是这个（缺）
```

**解法**：补装 CUDA 12 版的 cuBLAS / cuDNN。驱动 592.25 向下兼容 CUDA 12，
所以两套 .so 可以共存：

```bash
pip install nvidia-cublas-cu12 nvidia-cudnn-cu12
```

**但光装还不够**——CT2 **不会**自动去 pip 的 `nvidia/*/lib` 目录找。还要让它
能被找到，两种办法：

```bash
# 办法 A：设 LD_LIBRARY_PATH（必须在启动 python 之前设好）
export LD_LIBRARY_PATH="$VIRTUAL_ENV/lib/python3.14/site-packages/nvidia/cublas/lib:\
$VIRTUAL_ENV/lib/python3.14/site-packages/nvidia/cudnn/lib:$LD_LIBRARY_PATH"
```

```python
# 办法 B（模块已内置，推荐）：用 ctypes 预加载
import ctypes
ctypes.CDLL(".../nvidia/cublas/lib/libcublas.so.12", mode=ctypes.RTLD_GLOBAL)
```

> ⚠️ **从 Python 里改 `os.environ["LD_LIBRARY_PATH"]` 是没用的**——
> 动态链接器在进程启动时就把搜索路径定死了，改环境变量不影响后续 `dlopen`。
> 必须用 `ctypes.CDLL(..., RTLD_GLOBAL)` 预加载：
> 库一旦加载，CT2 内部按 soname `dlopen("libcublas.so.12")` 就能命中。
>
> ✅ `steps/02_asr/asr_whisper.py` 的 `_preload_cuda12_libs()` 已按依赖顺序
> 预加载 cuBLAS + cuDNN 全部 12 个库，**用户不需要设任何环境变量**。

#### ⚠️ 坑 4：VAD 挡不住的第二种幻觉——靠 `no_speech_prob` 过滤

VAD 能挡住静音里的幻觉，但**挡不住音频末尾的那种**。实测 10.4 秒音频会多出：

```
[10.42 → 40.40] Thank you.        ← 音频总共才 10.4 秒！
```

这段起点在音频长度之内，所以 VAD 认为它是有效语音，放它过去。
只能靠 Whisper 自己的质量指标识别。实测对比：

| | `avg_logprob` | `compression_ratio` | **`no_speech_prob`** | `end` |
|---|---|---|---|---|
| 真实语音 | −0.045 | 1.44 | **0.001** | 10.42 |
| 幻觉段 | −0.285 | 0.56 | **0.903** | 40.40 |

> ⚠️ 注意 `avg_logprob` 差得**不够多**（−0.285 没低到 OpenAI 那个 −1.0 阈值
> 以下），**单靠它是抓不住的**。真正干脆的信号是另外两个：

1. **`no_speech_prob = 0.903`** —— 模型自己说"这里没人说话"。真实语音只有
   0.001，差三个数量级。阈值 0.6 就是 OpenAI whisper 的 `no_speech_threshold` 默认值。
2. **`end = 40.40` 远超音频总长 10.435** —— 一段语音不可能延伸到音频结束
   之后 30 秒，物理上说不通。

模块里两者取「或」判为幻觉并丢弃，**并打印告警**（不静默丢内容）：

```
⚠️ 丢弃 1 个幻觉段：[10.4] 'Thank you.' (ns=0.90 end=40.4)
```

不滤的话，每份转写都会多一句莫名其妙的"谢谢观看"，污染后面的笔记生成。
实测在 81 秒音频上**真实段一个都没被误删**（`no_speech_prob` 仅 0.009）。

#### ⚠️ 为什么必须拿时间戳

**这不是可选项。** 项目要把语音文本和幻灯片/板书帧对齐，
没有时间戳就做不了对齐。所以 `faster-whisper` 返回的
`segments`（带 `start`/`end`）是核心产出，**不要只取拼接后的字符串**。

#### 用法

```python
import sys; sys.path.insert(0, "src")
from asr_whisper import WhisperASR

with WhisperASR(model_size="large-v3-turbo") as asr:
    t = asr.transcribe("lecture.mp4", language="zh")   # 视频可直接传，自动取音轨
    print(t.text)
    for s in t.segments:
        print(f"[{s.start:8.2f} → {s.end:8.2f}] {s.text}")
# 退出 with 自动 unload()，8GB 显存要串行
```

命令行：

```bash
python steps/02_asr/asr_whisper.py 讲座.mp4                          # 中文，打印分段
python steps/02_asr/asr_whisper.py 讲座.mp4 --srt 字幕.srt           # 顺带导出字幕
python steps/02_asr/asr_whisper.py 讲座.mp4 --model large-v3-turbo   # 换轻量模型
python steps/02_asr/asr_whisper.py 讲座.mp4 --prompt '涉及：雅可比矩阵、特征值分解'
```

> 💡 `--prompt` / `--hotwords` 可以喂专业术语的写法，显著减少数学词汇的错别字。
> 做课程时按课程术语表写一份，收益很大。

### 7.2 幻灯片 OCR：PaddleOCR-VL-1.6

0.906B 参数，bf16 权重约 **1.92 GB**，Apache-2.0。官方宣称 OmniDocBench v1.6 **96.33%**。

**结论先给：不要装 PaddlePaddle，也不要开 `trust_remote_code`。**

#### ⚠️ 坑 1：不需要 PaddlePaddle

`modeling_paddleocr_vl.py` 里 **torch 引用 226 次、paddle 引用 0 次**——模型本体就是纯 PyTorch。
而 PaddlePaddle 官方轮子最高只到 **cp313**，本机是 Python 3.14，**根本装不上**
（PyPI 上的 `paddlepaddle-gpu` 还停在 2.6.2）。走 transformers 反而更干净。

#### ⚠️ 坑 2：千万别开 `trust_remote_code=True`（**这个坑耗了一整个下午**）

模型仓库里自带一份 `modeling_paddleocr_vl.py`（remote code），但**那是 1.5 时代的遗留版本，
和 transformers 5.x 的接口已经对不上**。用它加载出来：

| | remote code（错） | 原生实现（对） |
|---|---|---|
| 参数量 | 0.959 B | **0.906 B** |
| 示例图输出 | 藏文乱码 `ཀུ་ཀུ་ཀུ་…` / 无限重复 | **逐字正确** |

它**能跑、不报错**，只是输出全是垃圾——这是最难查的一类 bug。根因是它把 3 维的 mrope
`position_ids` 直接传给了 `create_causal_mask`（5.x 期望 2 维），注意力掩码在部分路径上
退化成 `None`；而且它用的是 5.x 已废弃的 `check_model_inputs` 装饰器。

**transformers 5.x 已经原生内置了 `models/paddleocr_vl/`**（建模/处理/图像处理/配置齐全），
官方 README 的示例也是不带 `trust_remote_code` 的写法。默认走原生就对了。

#### ⚠️ 坑 3：`TORCH_DISABLE_NATIVE_JIT=1` 必须设

torch 2.14 会给 `aten::bmm` 注册一个 Triton 实现的 override（条件：外积形状
`a.shape[2]==1 and b.shape[1]==1`）。一旦触发就要 JIT 编译
`triton/backends/nvidia/driver.c`，而它 `#include <Python.h>` —— 本机没装
`python3.14-dev`，于是报 `fatal error: Python.h: No such file or directory`。

关掉 native JIT 就走正常 cuBLAS 路径，**数值同样正确**（读注册代码确认过：它只是把
外积形状的 bmm 换成等价实现）。

> 这个变量**必须在 `import torch` 之前设好**。`steps/03_ocr/ocr_paddle.py` 已经在模块顶部
> 用 `os.environ.setdefault` 处理了，所以直接用那个模块就不用手动设。
> 想彻底解决可以 `sudo apt install python3.14-dev`。

#### 用法

```python
import sys; sys.path.insert(0, "src")
from ocr_paddle import PaddleOCRVL

with PaddleOCRVL() as ocr:
    print(ocr.recognize("frame.jpg", task="ocr"))       # 普通文字
    print(ocr.recognize("frame.jpg", task="formula"))   # 手写公式
    print(ocr.recognize("frame.jpg", task="spotting"))  # 文字+坐标
# 退出 with 自动 unload()，8GB 显存要串行
```

命令行自测：

```bash
# 单张
python steps/03_ocr/ocr_paddle.py 板书.jpg

# 指定任务
python steps/03_ocr/ocr_paddle.py 板书.jpg --task formula

# 多张 + 结果存盘（UTF-8，可直接用编辑器打开）
python steps/03_ocr/ocr_paddle.py data/frames/*.png --out 识别结果.txt
```

> ⚠️ 模型加载约 20–40 秒（1.9 GB 权重），**单张图别反复重启进程**；
> 多张图一次传进去会复用同一个模型实例，快得多。

**六种任务**（措辞不能改，模型按这些前缀训练）：

| task | 提示词 | max_pixels |
|---|---|---|
| `ocr` | `OCR:` | 1280·28·28 |
| `formula` | `Formula Recognition:` | 1280·28·28 |
| `table` | `Table Recognition:` | 1280·28·28 |
| `chart` | `Chart Recognition:` | 1280·28·28 |
| `seal` | `Seal Recognition:` | 1280·28·28 |
| `spotting` | `Spotting:` | 2048·28·28（两边 <1500 时先放大 2×） |

**实测结果**（2026-10-02，RTX 5060 Laptop 8GB）：

| 输入 | 输出 |
|---|---|
| 900×260 合成图 | `Hello OCR 2026` + `Sum = 42 items` ✅ 逐字正确，16 token 就输出 EOS |
| 1524×1368 报纸版面 | 整篇中文报道（**1621 token**），标点/引号/括号全对 ✅ |
| `spotting` 任务 | 文字 + `<\|LOC_x\|>` 坐标 token ✅ |

#### ⚠️ 坑 4：`max_new_tokens` 给小了会在半句话上硬截断

**实测整版报纸需要 1621 个 token。** 默认给 512 的话，生成会在
"…我们姐妹俩始终相互" 这种半句话上**戛然而止**——而且**不报任何错**，
看起来特别像"模型能力不行"或"识别到一半崩了"。

| `max_new_tokens` | 实际生成 | 末 token | 结果 |
|---|---|---|---|
| 512 | 512（正好等于上限） | 10341 | ❌ 撞上限，被截断 |
| **2048** | **1621** | **2 = EOS** | ✅ 自然结束 |

所以本模块默认给 **2048**：小图会提前输出 EOS 结束，**设大不吃亏**。

判断是否被截断的方法很简单——**看最后一个 token 是不是 EOS**：

```python
gen = out[0][n_in:]
truncated = len(gen) >= max_new_tokens and gen[-1].item() != tokenizer.eos_token_id
```

模块已内置这个判断，被截断时会打印明确告警，不会静默丢内容。

#### ⚠️ 坑 5：官方 README 的 `outputs[0][n_in:-1]` 有 bug

官方示例写的是：

```python
result = processor.decode(outputs[0][inputs["input_ids"].shape[-1]:-1])
```

那个 `:-1` 是**无条件**砍掉最后一个 token，隐含假设"最后一个必定是 EOS"。
**一旦被 `max_new_tokens` 截断，最后一个就是正文，会被白白吃掉一个字。**
（上面的例子里，`鼓励` 的 `励` 就是这么丢的。）

正确写法是**只在它真的是 EOS 时才切**：

```python
gen = outputs[0][n_in:]
if gen.numel() and gen[-1].item() == tokenizer.eos_token_id:
    gen = gen[:-1]
text = processor.decode(gen)
```

模块已按正确写法实现。

> 📌 **官方限制**：transformers 路径只支持**元素级识别**，不支持整页文档解析
>（官方文档原话）。对本项目恰好合适——我们是先裁出板书/幻灯片区域再逐区域识别。
> 真要整页解析得走 PaddleOCR pipeline 或 vLLM 服务，那才需要 PaddlePaddle。

### 7.3 手写公式：Uni-MuMER（**路线 B 才需要**）

2.2B 参数，fp16 约 **4.4 GB**，8GB 勉强够。
目前**手写数学识别最强开源模型**（CROHME 2014 准确率 83.98），Apache-2.0。

### 7.4 ⚠️ 模型在本地时，不要再去联网（`_local_snapshot`）

**这一条同时救了 OCR 和 ASR 两个模块，值得单独说。**

模型已经在本地缓存里了，但两个库默认**每次加载仍会联网查一次版本号**。
平时只是慢；一旦代理配置有任何问题，就变成**直接崩**，而且报的错和业务毫无关系。

#### transformers 更过分：它无视 `local_files_only`

`transformers 5.5.0` 的 tokenizer 初始化里：

```
tokenization_utils_tokenizers.py:1287   is_base_mistral()
  → huggingface_hub.hf_api.model_info()     ← 联网查模型标签
  → httpx.Client()                          ← 就在这里炸
```

`_patch_mistral_regex` 判断"这个 tokenizer 是不是 Mistral 的"，于是去查 Hub 标签。
**它不检查 `local_files_only`**。所以就算你规规矩矩传了
`from_pretrained(..., local_files_only=True)`，照样联网。

解药在那段代码的第 1293 行：

```python
if is_offline_mode():
    is_local = True

if pretrained_model_name_or_path is not None and (
    is_local or (not is_local and is_base_mistral(...))    # ← 短路，不查了
):
```

`is_local=True` 时短路。而 `is_local` 在**传入的是本地目录**时就为真。

#### 遇到的死路（记录下来免得再踩）

| 尝试 | 结果 |
|---|---|
| `from_pretrained(..., local_files_only=True)` | ❌ 没用，transformers 不检查这个 |
| 运行时设 `os.environ["HF_HUB_OFFLINE"]="1"` | ❌ 没用，`huggingface_hub/constants.py:194` 在 **import 时**就读死了 |
| 在模块顶部设 `HF_HUB_OFFLINE=1` | ⚠️ 能行，但会让"第一次下载"也失败，而且调用方先 import 了就失效 |

#### ✅ 最终方案：自己算出快照目录，传**本地路径**

```python
snapshots = HF_HUB_CACHE / f"models--{repo_id.replace('/', '--')}" / "snapshots"
# 挑一个含关键文件的、最近修改的
source = str(max(complete, key=lambda p: p.stat().st_mtime))
model = AutoModelForImageTextToText.from_pretrained(source, ...)
```

这样 transformers 判定 `is_local=True` → 短路 → **完全不联网**；
本地没有时才退回仓库名去下载。

> 实测：在 `all_proxy=socks5://`（那个必崩的坏配置）下，
> 两个模块现在都能正常加载并识别；改之前 OCR 直接在 httpx 处 ImportError。

### 7.5 ⚠️ 响度归一：录音音量低 4 dB，专业术语全错

**这是影响识别准确率最大的一个因素，而且是踩坑踩出来的。**

同一门课录了两段，命令完全相同，结果差这么多：

| 录音 | mean 音量 | 「集合」 | 「无理数」 | 「无理数集」 |
|---|---|---|---|---|
| 第一段 | −20.6 dB | ✅ | ✅ | ✅ |
| 第二段 | **−24.5 dB** | ❌ 气壳 | ❌ 五里数 | ❌ 五里数级 |

**只差 4 dB，"无理数"就变成了"五里数"。** 录屏/手机录音的音量经常
就是这个水平——所以这一步不能省。

#### 对照实验（同一命令，只换音频预处理）

| 预处理 | 结果 |
|---|---|
| 原始 | 气壳 / 五里数 / 五里数级 ❌ |
| 固定增益 +4 dB | **集合 / 无理数 / 无理数集 ✅** |
| 固定增益 +8 dB | 记忆核档 ❌（削波） |
| 固定增益 +12 dB | 有几何当叫 ❌（削波） |
| RMS 归一 | 机盒 / 无理数 ⚠️ |
| 降噪（`afftdn`）+ 归一 | 机盒 / 无理数级 + 重复段 ❌ |

**两条结论：**

1. **小幅提增益收益极大**，但**增益过大会削波，反而更差** → 必须"按实际
   响度自适应 + 严格防削波"，不能无脑放大
2. **降噪有害，不要加**（至少 `afftdn` 这种是）

#### 实现（`_normalize_loudness`，默认开启）

只在 **VAD 判定为语音的区间**上估 RMS，再算增益——这和 ffmpeg `loudnorm`
的门控是同一个思路：拿静音一起算会把语音段推得过大。

```
目标响度 -20 dBFS ｜ 增益上限 +12 dB ｜ 峰值留 1 dB 余量防削波
```

关闭用 `--no-normalize`（或 `transcribe(..., normalize=False)`）。
增益 > 6 dB 时会打印提示——那说明原始录音音量偏低，下次录响一点会更准。

#### 🕳️ 里面藏着的一个 dtype 坑（查了很久）

```python
gain = 10 ** ((target - 20 * np.log10(rms)) / 20)   # ❌ np.log10 返回 np.float64 标量
```

`np.log10()` 返回的是 **np.float64 标量**（不是 Python float）。而在
NumPy 2.x 的 NEP 50 规则下，`float32数组 * np.float64标量` 会**提升成 float64**。

后果是 faster-whisper 的 VAD 报：

```
Unexpected input data type. Actual: (tensor(double)), expected: (tensor(float))
```

**最阴的是它只在特定条件下复现**：如果增益为正、且触发了防削波分支
（`ceiling / peak` 是两个 Python float，结果是普通 float），dtype 就侥幸
是对的。所以两个测试文件里**一个崩一个不崩**。

修法：`float(...)` 包一层，并在出口 `.astype(np.float32)` 兜底。

#### 📌 顺带纠正一个我自己的错误结论

之前我说过"**关掉 VAD 会在静音里幻觉**，所以 VAD 默认开启"。这个结论来自
一段**人造**音频（说话 + 60 秒纯静音 + 说话），在那种干净场景下成立。

但换到真实录屏上，我先一度以为"VAD 把真实语音丢了"，**这是错的**——
用 `get_speech_timestamps` 单独测过之后：那段 40 秒录音 **VAD 只判出 52%
是语音**（5 段互不相连）。

**VAD 判得没错，是我一开始归因错了。**

### 7.6 🔴 两个会让转写悄悄丢内容的坑（都造成过真实的错误结论）

这一节记录两个我踩得很深的坑。它们的共同点是：**输出看起来完全正常，
但内容少了**——不看时间戳根本发现不了。

#### 坑 A：幻觉过滤器把真实讲课内容删了（我写的功能，有害）

我原本用两条判据过滤幻觉：

```python
s.end > duration + 1.0          # 时间戳物理上不可能
s.no_speech_prob > 0.6          # 抄 OpenAI 的 no_speech_threshold
```

第二条的依据是「真实语音 ns=0.001 / 幻觉段 ns=0.903，差三个数量级」——
但**那个依据来自一段人造音频**（说话 + 60 秒纯静音 + 说话）。

**根因：`no_speech_prob` 是「每 30 秒窗口」一个值，不是每段的。**
同一窗口切成多段时，这些段拿到**完全相同**的 `no_speech_prob`。
于是「某个窗口偏安静」会变成「该窗口下所有段被一起删掉」。

实测 `data/2.mp4` 最后一个窗口 `ns=0.69`：

```
⚠️ 丢弃 5 个幻觉段：[29.5] '我们知道' (ns=0.69); [34.4] '我以后集合' (ns=0.69); …
```

**「我们知道 / 集合 / 无理数 / 无理数集」全被删了——全是老师真实讲的内容。**

| 设置 | 段数 | 尾段 | "集合" |
|---|---|---|---|
| 过滤开 | 9 | 29.5s | ❌ 被删 |
| 过滤关 | **14** | **40.5s** | ✅ |

**修法**：`_is_hallucination()` 只保留**时间戳物理上不可能**这一条。
它与模型置信度无关，不会误伤真实内容。

> **原则**：对讲座转写，**漏掉真实内容的代价远大于留下一个幻觉**——
> 幻觉在喂给 LLM 时还能靠上下文剔除，删掉的内容永远找不回来。

#### 坑 B：开 VAD 会在长音频上丢内容（faster-whisper 的结构性问题）

faster-whisper 开 VAD 时，会把语音块用 `collect_chunks()` **首尾相接地
拼接**成一个短音频再解码，最后再把时间戳映射回原时间轴。

**拼接本身就会让解码崩掉。** 二分实验（`data/2.mp4`，5 个语音块）：

| 输入 | 结果 |
|---|---|
| 前 1 块（7.95s） | ✅ 完整 |
| 前 2 块（9.58s） | ✅ 完整 |
| 前 3 块（10.83s） | ✅ 完整 |
| 前 4 块（12.88s） | ✅ 完整 |
| **前 5 块（21.23s）** | ❌ **整段塌掉，只剩最后一块** |

已排除：静音间隔（试过 300/700ms，无效）、幻觉过滤（开关结果相同）、
音量（归一化后依然复现）。**45 分钟的讲座会有几百个语音块，风险只会更大。**

**所以 `vad_filter` 默认改回 `False`**，需要时用 `--vad` 开启。
静音幻觉交给 faster-whisper 自己的 `no_speech_threshold` 处理——
那本来就是标准 Whisper 的行为，不需要 VAD 插手。

#### 这轮三种配置的完整对比

| 配置 | 0–8秒「人与AI」 | 集合 | 无理数 | 覆盖面 |
|---|---|---|---|---|
| VAD开 + 归一 | ❌ **丢** | ✅ | ✅ | 0–29s 塌成一句 |
| VAD关 + 归一 | ✅ | ⚠️ 我以后集合 | ❌ 独立书 | 全 |
| **VAD关 + 归一 + 热词** | ✅ | ✅ | ✅ | **全** |

**结论：`--hotwords` 才是专业术语最可靠的解法**，比调 VAD 有效。
一次把本课程的术语表传进去，例如：

```bash
python steps/02_asr/asr_whisper.py 讲座.mp4 --language zh \
    --hotwords '无理数,有理数,实数,集合,无理数集,确界,戴德金分割'
```

#### ⚠️ 方法论教训（比上面两个 bug 更重要）

我在一个 **40 秒**的片段上反复调参，中途得出了**互相矛盾**的结论，
还两次把自己的先验（"数学课不会出现『人与AI』"）当成证据。三条做法要改：

1. **先验证测量本身可靠**：我后来跑了 3 次相同配置，确认输出指纹完全一致
   （确定性没问题），才敢相信后面的结论——这一步应该一开始就做
2. **别用 `grep` 过滤警告**：我把"丢弃 N 个幻觉段"这行 grep 掉了，
   等于自己蒙住眼睛查了半天。**丢内容的警告永远不要过滤**
3. **人工音频上得到的结论不能直接推广到真实录音**：上面两个坑的依据
   都来自人造音频

**最根本的：需要一个带人工校对文本的中文讲座基准。** 没有它，
上面这些改动哪个更好，我只能靠肉眼比。

### 7.7 🔴 行切分预处理 `lines_tune.py`：默认会把图缩小 3.7 倍

队友的 `yolo26/lines_tune.py` 做的事**方向完全正确**，而且正好补上了
§7.2 缺的一环——板书是「深色板面 + 亮色粉笔」，而 OCR 期望「浅底深字」：

1. **估板面背景做除法归一化** → 压掉光照不均、板面纹理
2. **反色成白底黑字**
3. 局部对比度 + 去噪 + 锐化 + 收紧边距 + **统一字高**

实测（拿 YOLOE 裁出的真实黑板 `data/frames/crop/f5_board.png` 喂进去）：

```
输入 729x333 → 收紧 753x357 → 输出 202x96 (x0.269)   对比度 50.6 → 85.0
```

**对比度从 50.6 提到 85.0，这是明确的收益。** 但注意那个 **`x0.269`**——
**降采样了 3.7 倍。**

#### ⚠️ 这条很关键：它解释了那批 96 px 行图的来历

`lines_tune.py` 的 `--target-height` 默认 **96**，而 `data/images/*/line_*.png` （⚠️ 该素材已于 2026-10 随临时目录一起清理，见 `archive/已清理的临时数据.md`）
**全部是 96 px 高**。所以：

- 那批行图**就是 `lines_tune.py` 产出的**（锐化过的观感也对上了，默认 `sharpen=0.6`）
- 96 px 不是录像分辨率的上限，**是这一步主动压出来的**

```python
# lines_tune.py 第 288~291 行
if args.target_height > 0 and h0 > 0:
    s = args.target_height / float(h0)     # 高过 96 就往下缩
    s = min(s, args.max_upscale)           # max_upscale 只封顶「放大」
    s = max(s, 1.0) if args.only_upscale else s   # 默认 only_upscale=False
```

**`--max-upscale` 只管放大，不管缩小**——没有任何参数能阻止它降采样。

#### 📌 这和我之前的结论不矛盾，但是另一回事

我在 §7.2 测过「把 96 px 图放大 2x/3x，CER 没有稳定改善」，据此说过
「分辨率不是瓶颈」。**那个结论只说明「事后放大补不回已经丢掉的信息」。**

**「一开始就不降采样」是另一个假设，我还没测过。** 两者不能互相否定——
信息一旦被 INTER_AREA 抹掉，插值放大是造不回来的。

#### 下一步该做的实验（便宜、高价值）

```bash
# 对比 --target-height 0 / 96 / 192，看 OCR 的 CER 变化
python yolo26/lines_tune.py --indir <原始行图> --outdir out_h0   --target-height 0
python yolo26/lines_tune.py --indir <原始行图> --outdir out_h96  --target-height 96
python yolo26/lines_tune.py --indir <原始行图> --outdir out_h192 --target-height 192
```

**前提：需要「未经 lines_tune 处理的原始行图」。** `data/images/*/line_*.png` （⚠️ 该素材已于 2026-10 随临时目录一起清理，见 `archive/已清理的临时数据.md`）
已经是处理过的产物，测不了这个——得从差分法那一步重新导出。

> ⚠️ 同样地，`lines_tune.py` 里还有 `sharpen=0.6`、`clahe`、`denoise` 等参数，
> 目前**全部是默认值、没有在任何带真值的数据上标定过**。
> 在拿到基准之前，不要相信任何一个参数的默认值是"最优"的。

### 7.8 🎯 `--hotwords` 是中文讲座术语纠错最有效的手段（25% → 98%）

> ## 🔴 2026-10-10 重大修订：**本节结论有一半是错的**
>
> 后来实测发现 **faster-whisper 对热词有 223 token 的硬上限，超出静默丢弃**
> （源码 `transcribe.py` 的 `_get_prompt()`，`max_length // 2 - 1`）。
> 而 `hotwords-default.txt` 长到 **636 行 / 3508 token** ——
> **只有前 52 行生效，93.6% 是白写的。**
>
> 于是本节下面那张表的解读要**分成两半**：
>
> | 术语 | 在热词表里的行号 | 是否真的生效 |
> |---|---|---|
> | `映射` / `定义域` / `值域` | 30–41 | ✅ **生效，结论成立** |
> | `原像` | 57–60 | ❌ **被丢弃，那 2/2 是模型自己听对的** |
>
> **判据**：往表尾追加 5 个词重跑，输出**逐字节相同**（md5 一致）——
> 追加的部分压根没进模型。而用**短表**（6 个词各重复 3 次）重跑，
> `方阵 8→11`、`转置 0→8`、`点积 0→1`、`行向量 0→2`，**召回率四组全部上升**。
>
> **所以「热词有效」和「热词没用」同时为真** —— 区别只在**它有没有被喂进去**。
> 完整因果链与修法见 `steps/02_asr/README.md` 的「重大发现」一节；
> `asr_whisper.py` 已加 `_check_hotwords_budget()`，超限会打印告警。
>
> ⚠️ 另外：**热词不是万灵药**。`秩` 即使在有效窗口内、重复 3 次，
> 两个模型照样写 `质`（老师先念英文 "rank" 再念中文）。这类只能靠 OCR×ASR 互证。

**这是本项目第一个有真值支撑的量化结论**——之前的调参都只有一两句话的样本。

**数据**：`data/4/4.mp4`（484 秒高等数学，宋浩 2.0 版第一讲），
人工校对文本由队友提供。用**术语召回率**衡量
（不是 CER——参考文本是整理过的，不是逐字转写，见下面「局限」）。

| 术语 | 真值次数 | 默认 | **加 `--hotwords`** |
|---|---|---|---|
| 映射 | 13 | 6% | **100%** |
| 定义域 | 5 | 67% | **100%** |
| 值域 | 6 | 30% | **100%** |
| 原像 | 2 | 0% | **100%** |
| 像 | 4 | 17% | **80%** |
| 对应法则 | 2 | 100% | 100% |
| 专升本 | 1 | 0% | **100%** |
| 线性代数 | 1 | 0% | **100%** |
| **合计** | **44** | **~25%** | **~98%** |

#### 错法的共同点：全是同音字

| 正确 | 被听成 | 差别 |
|---|---|---|
| 映射 yìngshè | **影射** yǐngshè | 只差声调 |
| 定义域 dìngyìyù | **定义语** dìngyìyǔ | 只差声调 |
| 值域 zhíyù | **直语** zhíyǔ / **直域** | 只差声调 |
| 原像 yuánxiàng | **原相** yuánxiàng | **完全同音** |
| 像 xiàng | **相** / **向** | **完全同音** |
| 专升本 | **专业本** | 近音 |

**模型听得没错，是选错了字。** 这类错误最该用热词修——它不需要更多声学信息，
只需要知道"这门课里该写哪个字"。

#### 🔑 关键技巧：最要紧的词要重复写三遍

我第一次把 `映射` 放在热词列表**第一位**，结果它**一个都没修对**（1/16）。
其他词全修到 100%，只有它纹丝不动。改成重复三遍：

| `--hotwords` 写法 | 映射 | 影射 |
|---|---|---|
| `映射` | 1 | 15 ❌ |
| **`映射,映射,映射`** | **16** | **0** ✅ |
| `一一映射,映射的定义,从X到Y的映射` | 16 | 0 ✅ |
| `映射,满射,单射,双射,逆映射,复合映射` | 16 | 0 ✅ |

**只改重复次数，就从几乎全错变成全对。**
推测 Whisper 的 hotword 加权按出现次数累积，出现一次压不过声学先验。

**推荐写法：最关键的 2~3 个术语各写三遍，其余写一遍。**

```bash
python steps/02_asr/asr_whisper.py 讲座.mp4 --language zh \
    --hotwords '映射,映射,映射,定义域,定义域,值域,值域,原像,像,对应法则,集合,子集'
```

#### ⚠️ 局限（必须说清楚）

1. **参考文本是整理过的，不是逐字转写。** 它比 ASR 输出短得多
   （948 字 vs 1593 字，长度比 1.68），因为队友把口语的"对吧""好吧""是不是"
   和重复都合并了。**所以不能拿它算 CER**，只能算术语召回。
2. **只有一讲课、8 分钟，术语表也是照着这一讲写的**——存在过拟合风险，
   换一门课必须重做术语表并重新验证。
3. **热词会让分段变粗**：默认 215 段 → 热词 113 段。时间戳颗粒度下降，
   如果后面要按句对齐板书，得注意。
4. **`--hotwords` 只管术语，不管口语内容。** 非术语部分的识别质量没有提升。

#### 📌 方法论：这是唯一一个「先有基准再动手」的结论

前面所有 ASR 调参（响度归一、VAD、幻觉过滤）都只有一两句话的样本，
我因此得出过互相矛盾的结论（见 §7.6）。**这次的 25% → 98% 可信，
因为它有 44 个术语样本和独立的人工校对文本。**

**后面每个模块都该走这条路**：先有带真值的小基准，再改代码。

---

## 8. 本地 LLM（档 2 用）

> 只有**档 2（§15 步骤 7）**需要它。装完可以先放着，跑档 2 前再起服务。
> 起服务 / 停服务的完整说明见 §8.2，踩过的坑见 §18 坑 1。

### 8.1 装 llama.cpp 与模型

```bash
mkdir -p ~/llm && cd ~/llm

# ① llama.cpp —— 选 cuda-13.4 版
#    关键：12.8 版要 libcudart.so.12 / libcublas.so.12，系统里没有（只有 .13），
#    官方会让你再下 594MB 的 cudart 包；13.4 版的依赖系统 /usr/local/cuda/lib64
#    里全都有，一个都不用下。
curl -L -o llama13.tar.gz \
  https://github.com/ggml-org/llama.cpp/releases/download/b11382/llama-b11382-bin-ubuntu-cuda-13.4-x64.tar.gz
mkdir -p bin13 && tar -xzf llama13.tar.gz -C bin13
./bin13/llama-b11382/llama-server --list-devices   # 应该能看到 RTX 5060

# ② 模型 —— 走 ModelScope，不要走 HF
#    hf-mirror.com 现在 308 跳回 huggingface.co，实测 277 KB/s 还 HTTP/2 断流；
#    hf.co 走代理只有 2.4 KB/s。ModelScope 直连实测 6.15 MB/s，快 22 倍。
curl -L -o models/Qwen3-8B-Q4_K_M.gguf \
  https://modelscope.cn/models/Qwen/Qwen3-8B-GGUF/resolve/master/Qwen3-8B-Q4_K_M.gguf
```

### 8.2 启动 LLM 服务

```bash
cd ~/llm
nohup ./bin13/llama-b11382/llama-server \
  -m models/Qwen3-8B-Q4_K_M.gguf \
  --host 127.0.0.1 --port 8080 \
  -ngl 99 -c 8192 -ctk q8_0 -ctv q8_0 -t 8 --jinja -a qwen3-8b \
  > logs/server.log 2>&1 &

curl -s http://127.0.0.1:8080/health     # {"status":"ok"}
```

实测：显存 **5292 / 8151 MiB**，**生成 ~58 t/s**（纯 CPU 只有 6.9 t/s）。
`-ngl 99` 是全部层上 GPU。

**用完记得停**，不然抽帧/OCR 会显存不够：

```bash
# ⚠️ 手动停的时候，`pkill -x llama-server` 是**能**用的（-x 只按进程名匹配，
#    不会匹配到自己的 shell）；但它会把你**所有**同名服务一起杀掉。
#    如果机器上还有别的 llama-server（比如你在另一个端口上开的实验），
#    就别用 pkill —— 先 pgrep 看清楚，再按 PID 单独 kill：
pgrep -ax llama-server          # 先看清楚有哪几个、别误伤
kill <PID>                      # 只杀你要停的那个
nvidia-smi --query-gpu=memory.used --format=csv,noheader   # 应为 0 MiB
```

> **脚本里绝不要用 `pkill` 做收尾。** 脚本"只关自己拉起的那个"这个需求，
> `pkill` 语义上就做不到（它按名字杀，不认"谁拉起的"）。必须记下自己的 PID
> 再按 PID 关。这条是真金白银踩出来的，见 §18 坑 1b。

---

## 9. TeX 引擎（tectonic，单文件，不用装 TeXLive）

```bash
curl -L -o /tmp/tectonic.tar.gz \
  https://github.com/tectonic-typesetting/tectonic/releases/download/tectonic%400.15.0/tectonic-0.15.0-x86_64-unknown-linux-musl.tar.gz
mkdir -p ~/bin
tar -xzf /tmp/tectonic.tar.gz -C ~/bin tectonic
~/bin/tectonic --version
```

tectonic 会**按需联网**下载宏包并缓存，首次编译慢，之后很快。中文靠它自带的
Fandol 字体（会有 2 条 "no bold weight" 警告，**无害**）。

---

## 10. 环境自检

```bash
source ~/venvs/scinote/bin/activate
cd <仓库根> && ~/miniconda3/envs/20260930/bin/python steps/00_env/test_env.py
```

它会一次性检查：Python 版本、**torch + CUDA + 真实 GPU 矩阵乘法**、依赖包、
HF 镜像、磁盘、ffmpeg。

**自检不过就不要往下走**——带着坏环境做，后面每个报错都会让你怀疑是算法问题。

---

## 11. 目录结构

```
<仓库根>/                          # 例如 /home/tichec/ai/Lecture2Tex
├── run.sh                      # 一键跑完 1–6 步（唯一入口）
├── offline_check.sh            # 断网自检
├── 方案-挑战杯版.md            # 主文档
├── 运行手册.md                 # 怎么跑（命令手册）
├── experience.md               # 本文档（环境 + 参数依据 + 坑 + 评测）
├── 黑板与幻灯片识别方案.md     # 感知层
├── 结构化输入与笔记生成.md     # 后端（LLM 编排）
├── README.md
├── steps/                      # 代码：一个流程一个文件夹
│   ├── 00_env/test_env.py          # 环境自检
│   ├── 01_wholeboard_capture/            # ① 抽板书行（board_lines_batch / board_timeline / detect_board / weights）
│   ├── 02_asr/                    # ② 语音转写（asr_whisper + hotwords-default.txt）
│   ├── 03_ocr/                    # ③ 板书行 OCR（ocr_lines / ocr_paddle）
│   ├── 05_refine/                 # ④ 精筛（refine_lines）
│   ├── 07_tier1_tex/              # ⑤ 档1 素材稿（build_tex）
│   └── 08_tier2_llm/              # ⑥ 档2 LLM 笔记（polish_tex + prompts/）
├── yoloe-26s-seg.pt            # YOLOE 权重（放仓库根；也认 yolo26/ 下的那份）
├── data/N/                     # 每个视频一个工作目录（见 §17.2）
├── eval/                       # 评测脚本与结果
├── archive/                    # 已归档的早期方案
└── yolo26/                     # 队友原始实现存档（勿改）+ 本机 YOLOE 权重
```

```
~/venvs/scinote/                # 虚拟环境（Linux 侧）
~/scinote_data/                 # 数据集（Linux 侧，大量小图）
~/.cache/huggingface/           # 模型权重（Linux 侧）
```

> **不要一开始就把所有文件建空壳，用到哪个建哪个。**

---

## 12. 常见错误速查

| 报错 | 原因 | 解决 |
|---|---|---|
| `Failed to initialize NVML` | ⚠️ **大概率是在沙箱/容器里跑的** | **在裸 WSL 终端里跑**；确认 `/dev/dxg` 存在（§1.4） |
| `no kernel image is available` | torch 没编 sm_120 | 重装 **cu130** 版（§3.2） |
| `CUDA out of memory` | 多个模型同时加载 | 串行 + `卸载模型()`（§7） |
| `huggingface.co` 连不上 | 没设镜像 | 设 `HF_ENDPOINT`（§6） |
| **`httpx.InvalidURL: Invalid port: ':1]'`** | **`no_proxy` 里有带方括号的 `[::1]`**（Windows 代理软件导出），httpx 拼成 `all://*[::1]` | 去掉方括号（§6）；`steps/03_ocr/ocr_paddle.py` 已自动处理 |
| **`ensurepip is not available`** | **系统缺 `python3.14-venv`** | 用 §3.1 方式 A 或 B |
| `externally-managed-environment`（PEP 668） | 直接往系统 Python 装包 | **不要加 `--break-system-packages`**，用 venv（§3.1） |
| `ffmpeg: command not found` | 没装 | `sudo apt install ffmpeg`（§5） |
| `import torch` 很慢 | venv 在 `/mnt/d` | 迁到 `~/venvs`（§4） |
| pip 安装卡在下载 | 网络 | 用国内源 `-i https://pypi.tuna.tsinghua.edu.cn/simple` |
| 装完 transformers 后 GPU 不可用 | 被顺带装了 CPU 版 torch | 重装 cu130 版（§3.2） |
| **OCR 输出乱码 / 藏文 / 无限重复** | ⚠️ **开了 `trust_remote_code=True`**，加载到 1.5 时代的 remote code（能跑不报错，只是全是垃圾） | **别开！用 transformers 5.x 原生实现（§7.2）** |
| **OCR 结果在半句话上突然中断**（不报错） | `max_new_tokens` 太小被截断；整版报纸实测要 1621 token | 调大，模块默认已改 **2048**（§7.2 坑 4） |
| **结果末尾少了一个字** | 官方 README 的 `[:-1]` 无条件砍最后 token，截断时砍掉的是正文 | 只在末 token 是 EOS 时才切（§7.2 坑 5） |
| `fatal error: Python.h: No such file or directory` | torch native JIT 要编译 Triton 的 CUDA 辅助库 | 设 `TORCH_DISABLE_NATIVE_JIT=1`（§7.2） |
| `'PaddleOCRVLImageProcessor' object has no attribute 'min_pixels'` | 原生 image processor 把上下界收在 `size` 字典里 | 读 `size["shortest_edge"]`（§7.2） |
| `transformers` 装到 5.9+ 后 OCR 报错 | `create_causal_mask` 删了 `cache_position` 参数 | 锁 `transformers>=5.0,<6`（§3.3） |
| PaddlePaddle 装不上 | 官方轮子最高 cp313，本机 Python 3.14 | **本项目不需要 PaddlePaddle**（§7.2） |
| **`TypeError: open() got an unexpected keyword argument 'metadata_errors'`** | `av>=19` 删了这个参数，faster-whisper 1.2.1 还在传 | 锁 `av==16.1.0`（§7.1 坑 1） |
| **`RuntimeError: Library libcublas.so.12 is not found`** | CT2 按 CUDA 12 编译，torch 只带 cu13 的 `.so.13` | 装 `nvidia-cublas-cu12` + `nvidia-cudnn-cu12`，并用 `ctypes` 预加载（§7.1 坑 3） |
| **转写里混进 `Thank you for watching.`** | Whisper 在静音段**幻觉**（其经典毛病） | 开 `vad_filter=True`（§7.1 坑 2） |
| **转写末尾多一句无中生有的话** | 超出音频长度的幻觉段 | `no_speech_prob>0.6` 或 `end` 超音频长度即丢弃，模块已内置（§7.1 坑 4） |
| 显存显示被占但没进程 | Windows 侧程序在用 | 关掉 Windows 侧占显存的程序 |
| **`ImportError: Using SOCKS proxy, but the 'socksio' package is not installed`** | `all_proxy` 被写成了 `socks5://`（7890 是 HTTP 端口），httpx 要 `socksio` | 改成 `all_proxy="http://$host:$PORT"`（§6.1） |
| **模型在本地却加载失败 / 每次跑都联网** | transformers 无视 `local_files_only` 去查 Hub；huggingface_hub 每次查版本号 | 模块改用本地快照路径，见 `_local_snapshot`（§7.4） |
| `HF_HUB_OFFLINE=1` 设了没用 | 该常量在 `import huggingface_hub` 时就固化了 | 别用这个思路，见 §7.4 |
| **专业术语识别错**（无理数→五里数） | 录音音量偏低，不是模型能力问题 | 已默认响度归一，见 §7.5；也可用 `--hotwords` |
| **`Actual: (tensor(double)), expected: (tensor(float))`** | `np.log10()` 返回 np.float64 标量，把数组提升成 float64 | `float()` 包一层 + 出口 `astype(np.float32)`，见 §7.5 |
| **转写结果"看起来很完整"但内容少了** | 幻觉过滤器用 `no_speech_prob` 删了整个窗口的真实内容 | 只用时间戳判据，见 §7.6 坑 A |
| **长音频转写丢段 / 时间戳错乱** | 开 VAD 时 faster-whisper 拼接语音块导致解码塌掉 | 默认关 VAD，见 §7.6 坑 B |
| 专业术语识别不准 | 见 §7.5（音量）与 §7.6（`--hotwords`） | 响度归一默认开；术语用 `--hotwords` |

---

## 13. 验收标准（**全部通过才算配好**）

```bash
# 1. GPU 直通
ls -la /dev/dxg                       # ✅ 存在

# 2. 驱动
nvidia-smi | head -10                 # ✅ 看到 RTX 5060

# 3. torch + CUDA
python -c "import torch;print(torch.__version__, torch.cuda.is_available())"
                                      # ✅ 2.14.1+cu130 True

# 4. Blackwell 内核真能算
python -c "import torch;a=torch.randn(512,512,device='cuda');print((a@a).sum().item())"
                                      # ✅ 打印出一个数（不报 kernel image 错）

# 5. ffmpeg
ffmpeg -version | head -1             # ✅ 有版本号

# 6. 镜像
echo $HF_ENDPOINT                     # ✅ https://hf-mirror.com

# 7. 磁盘
df -h / | tail -1                     # ✅ 可用 > 100 GB

# 8. 一键自检
~/miniconda3/envs/20260930/bin/python steps/00_env/test_env.py   # ✅ 全绿
```

**八条全过 → 环境完成 → 进入 W1 的可行性验证。**

---

## 14. 下一步

环境配好后，按 `方案-挑战杯版.md` §5 的 W1 走。
**第一件事是跑通"视频 → 矫正黑板 → OCR"的最小闭环**，不要一开始就搭完整流水线。

**最先做的两个验证**（都能在 1–2 天内做完，且都是高风险假设）：

1. **YOLOE 零样本能不能检出你们教室的黑板**（`黑板与幻灯片识别方案.md` §2.1）
2. **`d(t)` 曲线能不能把"书写"和"停顿"分开**（§4.3）
   —— **这是项目最核心的假设，半天就能验**

> **如果第 2 条验不出来，立刻改方案。不要等做到 W10 才发现。**

---

# 第二部分 · 运行流程（每个视频）

> 每次跑一个视频看这里；环境（第一部分）只需配一次。
>
> **命令约定**：把 `~/venvs/scinote/bin/python` 记作 `$PY`，工作目录记作 `$V`
> （如 `data/5`），源视频记作 `$VID`（如 `data/5/5.mp4`）。**所有命令都在仓库根
> 目录执行**；每一步的中间产物都落在 `$V/`，日志落在 `$V/logs/`。

---

# 第二部分 · 运行细节

> 每一步"为什么这么调、实测是多少"，以及断网可跑性。

---

## 15. 步骤细节与参数依据（以 `data/5/5.mp4` 为例）

```bash
V=data/5                 # 工作目录
VID=$V/5.mp4             # 源视频
mkdir -p $V/logs
```

### 步骤 1 — 抽板书行　⏱ 31 分钟（34.6 分钟视频 / 42 块，约 45 s 一块）

把「融合 → 差分 → 行检测」整条链跑完，输出 `line_XXXX.png` 和 `lines.json`。
**这是全流程最慢的一步。**

```bash
$PY -u steps/01_wholeboard_capture/board_lines_batch.py $VID \
  --outdir $V --chunk 50 --frames 30 \
  > $V/logs/batch.log 2>&1 &
```

参数不用调 —— `--polarity light --panels 1 --person-filter 1.0 --pad-x 16
--merge-fragments` 已经是**默认值**，它们是在 `4.mp4` 上实测调出来的：

| 参数 | 为什么 |
|---|---|
| `--polarity light` | 队友的极性自动检测在这个视频上**会反**，得手动指定"浅色粉笔" |
| `--person-filter 1.0` | 队友的跨帧人物并集遮罩盖住了**黑板 49%** 的面积，必须关掉 |
| `--panels 1` | 强制切 4 块会让 DBNet 的 8~9 号检测**凭空消失**（7 行掉到 5 行） |
| `--pad-x 16` | 队友的方法有左右边缘损失，会把字的边切掉 |
| `--merge-fragments` | 同一行被拆成几段时合并 |

> 这三个假设在别的视频上不一定同样失效。**换新视频时先用一块单独试**：
> 加 `--keep-tmp` 保留中间产物，对比不同参数下的行数。

看进度：

```bash
tail -f $V/logs/batch.log        # 每块一行：[17/42] 800~ 850s → 6 行 (52s)
```

抽完会打印一个表格（`line_XXXX.png / t_first / t_picked / 尺寸 / 清晰度`），
然后做**跨块去重**（几何 IoU ≥0.45 且 48×48 归一化灰度 NCC ≥0.72）。
`5.mp4`：**209 → 110 行**。

### 步骤 2 — ASR 转写　⏱ 25 分钟

**和步骤 1 互不依赖**，条件允许就并行跑（显存够：whisper ~3 GB + 抽行 ~2.5 GB）。

```bash
$PY -u steps/02_asr/asr_whisper.py $VID \
  --language zh --model large-v3-turbo --beam-size 5 \
  --hotwords '映射,映射,映射,定义域,定义域,定义域,值域,值域,值域,交集,根号,对应法则,原像,陪域,函数,负无穷,正无穷' \
  --json $V/asr.json --srt $V/5.srt \
  > $V/logs/asr.log 2>&1 &
```

**关于热词，三条实测结论：**

1. **`--hotwords` 是唯一被基准测出来的 ASR 收益。** 术语召回率
   **25% → 91%**（`映射` 13/16、`定义域` 7/7、`值域` 11/11、`原像` 2/2、
   `像` 6/6、`对应法则` 2/2）。
2. **最要紧的词重复写三遍**效果最好（所以上面有 `映射,映射,映射`）。
3. **不要开 `--vad`** —— 长音频上它会丢内容。
4. 不知道这节课讲什么时，**先花 1 分钟探个底**再定热词：
   ```bash
   $PY steps/02_asr/asr_whisper.py $VID --language zh --quiet 2>&1 | head -40
   ```

### 步骤 3 — OCR 板书行　⏱ 8 分钟

```bash
$PY -u steps/03_ocr/ocr_lines.py $V > $V/logs/ocr.log 2>&1 &
```

用 PaddleOCR-VL-1.6。`5.mp4`：**110 行 / 3807 字 / 500 s**。

`--out` 默认写 `$V/ocr.json`。模型加载约 20 秒（第一张图 20.3 s），之后约 1 s/张。

**这一步必须排在步骤 4 前面** —— `refine_lines.py` 的包含关系去重要用
OCR 文本算相似度。

> 这里能看到一个**可复现的 OCR 错字**：`4.mp4` 和 `5.mp4` 都把板书上的
> `2.0版` 认成 **`2.0 片反`**。两个视频一模一样的错，说明这是板书字体 +
> 模型的固有偏差，**不是随机噪声** —— 所以"拿全片 ASR 回头纠 OCR"是刚需。

### 步骤 4 — 精筛：水印 / UI / 重复　⏱ 1.5 分钟

先 `--dry-run` 看要删什么（**这一步别省**）：

```bash
$PY -u steps/05_refine/refine_lines.py $V --video $VID --dry-run 2>&1 | tee $V/logs/refine_dry.log
```

确认没问题再正式删（删掉的图片会**真的从磁盘上删掉**，审计信息留在
`lines.json` 的 `dropped` 字段里）：

```bash
$PY -u steps/05_refine/refine_lines.py $V --video $VID --prune 2>&1 | tee $V/logs/refine.log
```

三条判据：

| 判据 | 规则 | `5.mp4` 命中 |
|---|---|---|
| ① 静止叠加 | 内容存在比例 ≥ **90%** | **7 行**（B 站水印及其 OCR 碎片） |
| ② 片头叠加 | **默认关闭** | 0 行 |
| ③ 播放器 UI | `cy ≥ 0.90` **或**右上角，**且**存在比例 ≥ **50%** | **5 行**（控制栏图标） |

它们各自解决什么：

- **判据①** 抓常驻水印。实测水印 `present_frac = 100%`，真板书最高只有 19%，
  中间 **100% → 75%** 有明显断崖。
- **判据② 必须关掉**。它在 `4.mp4` 上会把**真板书标题**删掉 —— 那次教训是
  我把"片头出现的板书"当成了"片头叠加元素"，实际是**视频在 157 s 硬切**，
  定义早就写在黑板上了。
- **判据③** 是后来补的。判据① **抓不到 B 站播放器控制栏** —— 那些图标随鼠标
  自动隐藏，存在比例只有 **63~75%**，正好卡在 90% 阈值下面逃掉：

  ```
  line_0014  74%  ndouf+
  line_0015  75%  ☐ ☐ ☐ ☐ ☐ ☐ ☐ ☐ ☐ ☐ ☐ ☐ ☐ ☐ ☐
  line_0018  63%  ☒ 🔍 🔍 ⚡ ⚡ ⚫ ☕
  line_0019  64%  、◇ ☑
  line_0020  64%  . | ⊕ ⊮
  ```

  它们的共性是**位置固定**（底部条带或右上角），而 95 个真板书行的 `cy`
  **全都在 `[0.17, 0.64]`**。所以用「**位置 + 持续性**」双条件：
  光看位置不够（板书可能占满整帧），光看比例也不够（控制栏只有 63%）。
  两个一起非常干净。**换新视频时用 `--ui-band 0` 关掉做 A/B。**

`5.mp4`：**110 → 62 行**。

### 步骤 5 — 算出硬切点并缓存　⏱ 15 分钟（只算一次）

档 1 和档 2 都需要切点。**默认每次都会重扫全部帧**，`5.mp4` 是 62195 帧，
约 15 分钟。所以**算一次存下来，之后用 `--cuts` 复用**：

```bash
$PY -u steps/06_json_to_tex/build_tex.py $V --out $V/notes.tex 2>&1 | tee $V/logs/build1.log
```

`build_tex.py` **自己会把切点写进 `$V/cuts.json`**（它是算出切点的地方，是唯一真源），
日志里能看到这么两行：

```
硬切检测：中位 0.65 MAD 0.62 阈值 4.40 -> 32 处
  156s, 365s, 371s, 451s, 475s, 581s, ...
切点已缓存 -> data/5/cuts.json（32 处）
```

之后所有命令都加：

```bash
CUTS=$($PY -c "import json;print(','.join(map(str,json.load(open('$V/cuts.json')))))")
```

> ⚠️ **不要再从 `build1.log` 里正则抠切点。** 这里原来是这么写的，而且只看
> `硬切检测` 之后的 **400 个字符** —— 切点少时（`5.mp4` 32 处约 200 字符）侥幸够用，
> `6.mp4` 有 **100 处**、那一行 **18532 字符**，于是只抠出 55 个、断言直接崩：
>
> ```
> AssertionError: 切点解析出 55 个，日志说 100 个
> ```
>
> 上限这种东西不该出现在解析里。切点由 `build_tex.py` 落盘，外部只读文件。

> 看切点是否合理：把 `--cuts` 去掉、只看日志里的切点列表。`5.mp4` 的
> 中位帧差 0.65（`4.mp4` 是 0.89），视频更"静"，阈值自适应降到 4.40，
> 于是切出 **32 处**（`4.mp4` 只有 10 处）。**切点过密会把一节内容切碎**，
> 注意看档 1 的片段数。`6.mp4` 切出 **100 处**（最小间隔 3s），是三个视频里
> 最碎的 —— 讲解段落也被切得很短。

### 步骤 6 — 档 1：素材稿（确定性，不用 LLM）　⏱ 3 秒

```bash
$PY -u steps/06_json_to_tex/build_tex.py $V --out $V/notes.tex --cuts "$CUTS" \
  2>&1 | tail -30
```

产出 1032 行 TeX：每个片段列出板书原文 + 对应时间区间的 ASR `quote`。
**这一档只是"素材稿"，给人核对用的，不是成品笔记。**

档 1 不自带编译，要手动编：

```bash
~/bin/tectonic -X compile $V/notes.tex --outdir $V/build
```

### 步骤 7 — 档 2：本地 LLM 生成真笔记　⏱ 90 秒

```bash
$PY -u steps/06_json_to_tex/json_to_tex.py $V --out $V/notes2.tex --cuts "$CUTS" --compile \
  > $V/logs/build2.log 2>&1
```

18 个片段，**约 90 秒**，产出 6063 字，编译 **0 错误**。
中间产物（每个片段的 prompt 和裸输出）落在 `$V/llm_raw/`，
**调试 prompt 时看这里最有用**：

```bash
ls $V/llm_raw/
tail -30 $V/logs/build2.log      # 每段的覆盖率
```

#### ⚠️ 怎么读 `公式 a/b` 和 `中文2-gram` 这两个数

**它们只拿模型输出跟「板书」比，不跟讲解 ASR 比**（见 `polish_tex.py` 的
`coverage()`，数据源是 `seg["lines"]`）。而 prompt 是让模型按
「板书 + 讲解」写的 —— 所以这两个数是**下界，不是质量分**，
低分**不等于**模型在编。要判"编没编"，必须回去看该时段的 ASR。

实测 `data/6` 就是这个陷阱：53 个片段里 5 个 `中文2-gram 0%`、公式总命中
只有 **38%**，看着很差。但抽查最差的那段（t=424--529s，公式 5/21、
中文2-gram 0%）会发现**输出是忠实的**：

| 该段讲解 ASR 原文 | 档 2 输出 |
|---|---|
| 让h去0的时候…有某一个极限…那么你就可以说在P点处这个顺时速率 | 当 $h \to 0$ 时，若极限存在，则称该极限为函数在该点的导数 |
| 它的表达式就是 y-f x-a | 切线方程为 $$y - f(a) = m(x - a)$$ |

低分的原因是**板书那边本身没内容可对**：`data/6` 这一段 8 行板书里
只有 `It no`、`(宋词)` 这种碎片（板书 OCR 质量远差于 `data/4`/`data/5`），
中文 2-gram 只有一个 `宋词` 而模型没提它 —— 于是 0%。
公式 `5/21` 同理：21 个公式 token 是分布在一堆粘连的 OCR 碎片里的。

**真正该警惕的是相反的情况**：分数很高但内容与讲解无关（模型在抄板书原文
而不理解）。所以这两个数只适合**看趋势、做 A/B**，不要当验收指标。

---

## 16. 断网能跑吗

**结论：装好之后可以，只有一个例外——tectonic 的字体缓存要先联网预热一次。**

### 16.1 实测结果

不是推断，是用 `unshare -rn` 造了一个**真的没有外网**的 netns
（先 `ip link set lo up` 起 loopback），逐步实跑出来的：

| 步骤 | 断网 | 实跑证据 |
|---|---|---|
| 抽板书行（YOLOE + DBNet） | ✅ | netns 跑 60s 短片，正常出 6 行 |
| ASR（whisper large-v3-turbo） | ✅ | netns 跑 60s 短片，正常转写并输出 |
| OCR（PaddleOCR-VL） | ✅ | netns 跑 3 张，`《高等数学》` 等结果正确 |
| 精筛 refine_lines | ✅ | netns 跑全量，`62 -> 62 行` |
| 档1 build_tex | ✅ | netns 跑全量，1032 行 |
| **tectonic 编译** | ⚠️ **首次会失败** | 见 5.3 |
| 档2（本地 LLM） | ✅ | netns 内自起 llama-server，18 段生成成功 |

### 16.2 为什么大部分步骤天然离线

因为**模型全部走本地目录，不走仓库名**。这不是巧合，是当初踩坑之后改的：

```python
# steps/02_asr/asr_whisper.py:149 和 steps/03_ocr/ocr_paddle.py:229
def _local_snapshot(model_id, required):
    """找本地 HuggingFace 缓存里的模型快照目录，有就返回路径，否则 None。"""
```

**为什么必须自己算出这个路径：**

1. 传**仓库名**（如 `"large-v3-turbo"`）给 faster-whisper，它会走
   `huggingface_hub.snapshot_download` —— **即使模型早就在本地，也要联网查一次
   最新版本号**。传**本地目录**则完全不碰网络。
2. 对 transformers 5.5.0 更要命：tokenizer 初始化里
   `tokenization_utils_tokenizers._patch_mistral_regex → is_base_mistral`
   会**无视 `local_files_only=True`**，直接调 `huggingface_hub.model_info()`。
   只有当它判定「这是个本地目录」（`is_local=True`）时才短路跳过。

   实测把 `all_proxy` 配成 `socks5://` 时，httpx 在**创建 client 阶段**就
   `ImportError` —— 模型明明躺在本地却加载不了。
   所以 `ocr_paddle.py:334` 是这么写的：

   ```python
   local = _local_snapshot(self.model_id)
   source = local or self.model_id        # 本地有就走目录，彻底不联网
   if not local:
       print(f"[PaddleOCR-VL] 本地没有 {self.model_id}，开始联网下载…")
   ```

`polish_tex.py` 用的 `urllib.request.urlopen` 只打 `127.0.0.1:8080` ——
**loopback 不算外网**，断网照样通。

### 16.3 唯一的例外：tectonic 首次会失败

实测报错：

```
caused by: tcp connect error: Network unreachable (os error 101)
warning: Tectonic unable to generate PK font "cmmi6.pfb" (dpi 600) on-the-fly
warning: Could not locate a virtual/physical font for TFM "cmmi6".
error: Cannot proceed without .vf or "physical" font for PDF output...
```

**原因**：tectonic 是**按需联网下载**宏包和字体的。它缓存里当时有
69 MB 的宏包，但**缺 `cmmi6.pfb`**（Computer Modern 数学斜体字体的 Type1 文件，
`\mathbb` 之类的数学排版要按需生成 600 dpi 的位图字体）。
档2 的文档能过是因为它用到的字体已经在缓存里了，**档1 的文档过不了**。

**修法：联网状态下把要用的文档各编译一次，把字体拉进缓存。**

```bash
# 预热（联网状态下做一次）
~/bin/tectonic -X compile data/5/notes.tex  --outdir /tmp/warm   # 会下 cmmi6.pfb
~/bin/tectonic -X compile data/5/notes2.tex --outdir /tmp/warm
```

实测预热后再断网编译：

```
$ unshare -rn ~/bin/tectonic -X compile data/5/notes.tex --outdir /tmp/t4
退出码 0  -> /tmp/t4/notes.pdf (215.3 KB)     ✅
```

> 更稳的做法：预热时**刻意用一份"什么宏包都碰一遍"的文档**
> （`ctexart` + `amsmath,amssymb,amsthm` + `\mathbb`/`\xrightarrow`/
> `\begin{{enumerate}}` + Fandol 中文字体），这样换讲义时不用重新预热。

### 16.4 一键自检

```bash
./offline_check.sh data/5
```

它做两件事：① 静态查所有模型/字体/二进制在不在本地；
② 用 `unshare -rn` 造无外网 netns，**实跑**编译 + 精筛 + OCR。

实测输出：

```
════ ① 静态检查：本地资源是否齐全 ════
  ✅ unshare -rn 可用（能做断网实测）
  ✅ HF 缓存 deepdml/faster-whisper-large-v3-turbo-ct2（1621 MB）
  ✅ HF 缓存 PaddlePaddle/PaddleOCR-VL-1.6（1842 MB）
  ✅ YOLOE 权重 ./yoloe-26s-seg.pt
  ✅ DBNet 环境 ~/venvs/paddle_det
  ✅ LLM 模型 4.7G
  ✅ llama-server
  ✅ tectonic 缓存 69M
  ✅ ffmpeg

════ ② 实测：造无外网 netns 跑一遍 ════
  ✅ netns 外网确认不通
  ✅ 断网编译 data/5/notes.tex
  ✅ 断网跑 refine_lines
  ✅ 断网跑 OCR（模型从本地缓存加载）
可以断网跑。
```

> ⚠️ **自检需要一个测试短片 `/tmp/offtest/clip.mp4`，而 `/tmp` 会被系统清空。**
> 短片不在时，视觉类模块（`board_timeline` / `detect_board` / `compose_board` /
> `segment_board` / `extract_frames`）**会被静默跳过**，自检照样退出 0，最后只多一句
> 「N 项因缺素材跳过」—— 很容易被当成全绿。看到那行就去重建：
>
> ```bash
> mkdir -p /tmp/offtest
> ffmpeg -y -logerror -ss 300 -t 60 -i data/5/5.mp4 \
>   -vf scale=640:-2 -c:v libx264 -preset veryfast -crf 28 -c:a aac /tmp/offtest/clip.mp4
> ```
>
> 约 1.6 MB / 60 s。用 `CLIP=/别的路径` 可以换素材。

### 16.5 哪些步骤**必须**联网（只做一次）

只有**第一部分「环境搭建」**里那批下载：

| 要下的东西 | 大小 | 源 |
|---|---|---|
| Python 依赖（torch / faster-whisper / ultralytics / paddle…） | ~6 GB | PyPI / pytorch.org / 百度 paddle 源 |
| `deepdml/faster-whisper-large-v3-turbo-ct2` | 1.6 GB | HF（可换 ModelScope） |
| `PaddlePaddle/PaddleOCR-VL-1.6` | 1.8 GB | HF（可换 ModelScope） |
| `yoloe-26s-seg.pt` | 30 MB | 仓库里已带 |
| llama.cpp CUDA 13.4 构建 | 152 MB | GitHub Releases |
| `Qwen3-8B-Q4_K_M.gguf` | 4.7 GB | **ModelScope**（HF 通道实测不可用） |
| tectonic 字体预热 | ~few MB | tectonic CDN |

**全部下完约 16 GB。做完这些，之后整条链路可以永久断网跑。**

> 离线搬运的笨办法：把 `~/.cache/huggingface`、`~/.cache/Tectonic`、
> `~/llm`、`~/venvs`、以及仓库根目录的 `yoloe-26s-seg.pt` 整个拷到目标机器，
> 再跑一次 `./offline_check.sh` 确认。

---

# 第三部分 · 排查

> 产物在哪、踩过哪些坑、换新视频要检查什么。

---

## 17. 代码与产物布局

### 17.1 代码（每个流程一个文件夹）

```
Lecture2Tex/
├── run.sh                        一键跑完 1–6 步（唯一入口）
├── offline_check.sh              断网自检
├── steps/
│   ├── 00_env/test_env.py
│   ├── 01_wholeboard_capture/           board_lines_batch.py / board_timeline.py / detect_board.py / weights.py
│   ├── 02_asr/                   asr_whisper.py + hotwords-default.txt
│   ├── 03_ocr/                   ocr_lines.py / ocr_paddle.py
│   ├── 05_refine/                refine_lines.py
│   ├── 07_tier1_tex/             build_tex.py
│   └── 08_tier2_llm/             polish_tex.py + prompts/
├── eval/                         评测（repeat_tier2.py / asr_terms.py）
├── archive/                      已归档的早期方案
├── yolo26/                       队友原始实现存档（勿改）+ 本机的 YOLOE 权重
└── yoloe-26s-seg.pt              共享权重（可选位置；也认 yolo26/ 下的那份）
```

**约定**：

- 入口只有两个：`run.sh`（跑流程）、`offline_check.sh`（断网自检）；
- **程序内部路径全部按 `__file__` 解析到仓库根或本文件夹，和 CWD 无关**，
  在哪个目录下调用都能跑；
- **YOLOE 权重自动定位**：`steps/01_wholeboard_capture/weights.py` 依次找
  仓库根 `yoloe-26s-seg.pt` → `yolo26/` 下的同名文件。
  **⚠️ 本机实测只有仓库根那一份**（`yolo26/` 下没有），所以别照抄 `yolo26/` 这个回退路径。
  ⚠️ 给 ultralytics 一个**不存在**的路径它会自行联网下载，`weights.py` 就是为堵这个而存在；
- 共享资源：`yolo26/reference/`（队友的 DBNet 实现，**勿改**）；
- **中间产物全部落在工作目录 `data/N/`**，不写进 `steps/`。

### 17.2 一个视频跑完后的 `data/N/`

> **2026-10-17 更新**：板级换代后的现行布局以 `data/1/` 为准（`boards/` +
> `boards.json` + `board_ocr/` + `ocr.json` + `pictures/` + `pictures.json` +
> `notes.pdf` + `notes_polished.pdf`，成品 PDF 放顶层）；`build/`、`build2/`、
> `llm_raw/`、`logs/`、`*.crops`、`*.regions.png` 是可再生的中间产物，清理时不
> 保留。下面这棵树是**行级时代（已退役）**的布局，供历史数据（data/4~6）对照。

跑完一个视频后，`data/N/` 应该是这个样子：

```
data/5/
├── 5.mp4                 源视频
├── 5.srt                 字幕（ASR 顺带产出）
├── asr.json              ASR 结构化结果        ← 档1/档2 都要
├── lines.json            行表，含 bbox_native / t_first / present_frac
├── ocr.json              每行的 OCR 文本       ← 档1/档2 都要
├── cuts.json             缓存的硬切点（可选，但强烈建议留）
├── lines/                ⭐ 行图全在这里
│   ├── line_0004.png
│   ├── line_0009.png
│   └── …
├── notes.tex             档1 素材稿
├── notes2.tex            档2 成品
├── build/notes.pdf       档1 编译产物
├── build2/notes2.pdf     档2 编译产物
├── llm_raw/              档2 每个片段的 prompt 和裸输出（调 prompt 用）
└── logs/                 各步骤日志（batch / asr / ocr / refine / build1 / build2 / tex1）
```

**关键约定：行图一律在 `lines/` 子目录，`lines.json` 的 `image` 字段带
`lines/` 前缀**（`"image": "lines/line_0004.png"`）。

下游三个脚本都按 `lines_dir / r["image"]` 取图，所以只要遵守这条就通用：

| 脚本 | 怎么用 image |
|---|---|
| `refine_lines.py` | `lines_dir / r["image"]`，`--prune` 时也按这个路径删 |
| `ocr_lines.py` | 同上 |
| `build_tex.py` / `polish_tex.py` | **不读图片**，只用 `lines.json` 的 `bbox_native` |

### ⚠️ 这个布局以前是不统一的

`board_lines_batch.py` 原来有个自相矛盾的 bug：

```python
lines_dir = outdir / "lines"
lines_dir.mkdir(exist_ok=True)                  # 建了 lines/
cv2.imwrite(str(outdir / name), k["img"])       # 图却写到 outdir 顶层
"image": name,                                  # 而且只存裸文件名
```

而它内部调用的 `board_timeline.py`（队友链路的移植）本来就是对的 ——
写 `<outdir>/lines/<name>.png`，`crop` 字段是 `lines/xxx.png`。
**是外层批处理脚本没跟内层对齐**，结果 `data/4` 和 `data/5` 两个数据集
布局不一样（`data/4` 是手工搬过去的）。已修，现在两边一致。

`board_lines_batch.py` 落盘时会同时清理 `lines/` 和 `outdir` 顶层的
`line_*.png`，所以从旧布局重跑一次就会自动迁过来。

---

## 18. 踩过的坑（都不显眼，但会浪费很多时间）

1. **`pkill -f "llama-server"` / `pgrep -f` 会把自己杀掉。**
   命令行字符串里也含这个模式，所以匹配到了自己 → shell 收到 SIGTERM。
   用括号技巧：`pgrep -f "bin13/llam[a]"`。

   ⚠️ **但括号技巧只防"模式字面量自己"匹配自己，防不住同一个词出现在你
   命令行的别处。** 我又踩了一次，这次是这么写的：

   ```bash
   pkill -f "llama-serve[r]" && echo "已停 llama-server"   # ❌ 自杀了
   ```

   模式 `llama-serve[r]` 匹配字符串 `llama-server`，而我自己的命令行里
   因为那句 `echo` 正好含有裸露的 `llama-server` —— 于是 pkill 把执行它的
   shell 自己 SIGTERM 了。表现是后台任务「无输出、exit code 无」，
   看起来像任务被谁杀了，其实是自己干的。

   稳妥的写法：**不要在同一条命令里同时出现模式和它要匹配的裸词**，
   或者干脆按 PID 精确杀：

   ```bash
   PIDS=$(pgrep -f "bin13/llam[a]"); [ -n "$PIDS" ] && kill $PIDS
   ```

   排查这类"莫名 SIGTERM"的通用手段：看 `/proc/<pid>/cmdline` 里有没有
   你自己写下的字符串。

   ⚠️⚠️ **括号技巧第三次坑到我，所以别再用它了。** 真正的解法是
   `pkill -x` / `pgrep -x`：**只按进程名精确匹配，完全不看命令行**，
   于是永远不会命中你自己的 shell：

   ```bash
   pkill -x llama-server          # ✅ 安全，推荐
   pgrep -x llama-server          # ✅ 安全
   ```

   对照实验（都是我自己踩的）：

   | 写法 | 结果 |
   |---|---|
   | `pkill -f "llama-server"` | ❌ 自杀（模式命中自己） |
   | `pkill -f "llama-serve[r]"` | ❌ 自杀（同条命令里别处有裸词） |
   | `pgrep -f "bin13/llam[a]"` 然后再 `kill` | ❌ 自杀（同条命令里的 nohup 路径含 `bin13/llama`） |
   | `pkill -x llama-server` | ✅ 只看进程名 |

   规律：**`-f`（匹配完整命令行）本质上就不可靠**，因为你自己的命令行
   总是包含你正在搜的那个词。`-x` 绕开了整个问题。

   **1b. 但 `-x` 只解决"别杀自己"，解决不了"别杀别人" —— 而脚本要的恰恰是后者。**

   写 `run.sh` 的收尾时我的需求是「跑完关掉**自己拉起的** llama-server」。
   我用了 `pkill -x llama-server`，理由写得很自信：「`-x` 只看进程名，安全」。
   它确实没杀自己 —— 它把机器上**所有**同名进程都杀了，包括用户自己
   在 8099 端口开的两个调试服务。**实测误伤，不可恢复。**

   `pkill` 的语义就是"按名字杀"，它**不认"谁拉起的"**。这个需求用 `pkill`
   根本表达不出来。唯一正确的办法是**记下自己的 PID**：

   ```bash
   # 起的时候：exec 让子 shell 被服务取代，于是 $! 就是服务自己的 PID
   ( cd ~/llm && exec nohup ./bin13/llama-b11382/llama-server ... > logs/server.log 2>&1 ) &
   LLM_PID=$!
   # 收尾时：只按这个 PID 关
   kill "$LLM_PID"
   ```

   怎么验证「只关自己的」真的成立？**造一个假的同名进程当诱饵**
   （`python3 -c "open('/proc/self/comm','w').write('llama-server'); import time; time.sleep(600)"`，
   0 显存），然后看 A/B：

   | 写法 | 诱饵（别人的服务） | 我方服务 |
   |---|---|---|
   | `pkill -x llama-server` | **被杀 ❌ 误伤** | 被杀 ✅ |
   | `kill $LLM_PID` | **存活 ✅** | 已关 ✅ |

   （顺带：`cp /bin/sleep /tmp/llama-server` 当诱饵**不行** —— coreutils 是多合一
   二进制，按 argv[0] 分派，`llama-server` 不是它的子命令，进程当场就退了，
   测试会静默变成"两个都死了"的假象。要用 `prctl`/`/proc/self/comm` 才改得动进程名。）

   **1c. 关的时候还必须「等」，并且不能用 `/proc` 判活。**

   ```bash
   kill "$PID"; [ -d "/proc/$PID" ] && echo "还活着"     # ❌ 判断是错的
   ```

   `/proc/<pid>` 存在 **≠** 活着：正在退出的进程、以及**僵尸进程**都有 `/proc` 条目。
   我因此得到过一个荒谬结论——「`kill -9` 都杀不掉它」。真相是它**早就死了**，
   只是没人 `wait()` 回收，僵尸对 `SIGKILL` 本来就不响应。要读状态：

   ```bash
   [ "$(awk '{print $3}' "/proc/$PID/stat" 2>/dev/null)" != "Z" ]
   ```

   而且只发 `SIGTERM` 不等就走，会在下一步抢显存时踩空。正确收尾：
   `SIGTERM` → 轮询等它真的走 → 兜底 `SIGKILL`。

   **1d. `offline_check.sh` 里那个兜底 trap 是彻底无效的，白留了一个 5292 MiB 的进程。**

   ```bash
   trap 'rm -rf "$TMP"; pkill -f "llama-serve[r].*$TMP" 2>/dev/null' EXIT
   ```

   看着挺严谨，其实 `$TMP` **根本不在服务的命令行里** —— 命令行只有
   `-m ... --host ... --port 8099 ...`，`$TMP` 只出现在日志重定向 `> $TMP/llm.log` 里，
   而重定向不是 `cmdline` 的一部分。所以这个模式永远匹配不到任何进程：
   **一个永远不生效的兜底比没有兜底更危险**，因为它让人以为已经兜住了。

   实测：自检 12/12 全绿退出，netns 里却留着一个占 **5292 / 8151 MiB** 的
   llama-server 在后台。它会安静地把下一次第①步（需要 7110 MiB）饿死。

   netns 里起的服务怎么从外面认出来？**看网络命名空间**（这个判据不依赖
   任何命名约定，是内核事实）：

   ```bash
   HOST_NETNS=$(readlink /proc/self/ns/net)
   for p in $(pgrep -x llama-server); do
     [ "$(readlink /proc/$p/ns/net)" = "$HOST_NETNS" ] && continue   # 宿主机上的，别动
     kill "$p"                                                       # 只可能是本次自检起的
   done
   ```

2. **`b=$(pgrep -fc "pat" || echo 0)` 这个写法是坏的 —— 我因此空转了 90 分钟。**

   `pgrep -c` 找到 0 个时**自己会打印 `"0"`**，同时返回退出码 1；
   于是 `|| echo 0` 又追加一个，`b` 变成 `"0\n0"`（两行）。

   ```bash
   b=$(pgrep -fc "x[y]" || echo 0)
   printf '%q' "$b"        # -> $'0\n0'
   [ "$b" = "0" ]          # ❌ 永远不成立
   ${b:+运行中}             # ❌ 非空就展开，所以永远显示"运行中"
   ```

   后果：我那个"等抽行和 ASR 都结束"的脚本，明明两个任务 31 分钟就跑完了，
   它却一路报"运行中"空转到 90 分钟上限。**监控脚本自己的 bug 会伪装成
   "任务很慢"**，很难发现。

   正确的写法是用**退出码**，不要用 `-c` 的输出：

   ```bash
   until pgrep -f "board_lines_batc[h]" >/dev/null 2>&1; do sleep 15; done
   # 或者
   b=$(pgrep -fc "pat" 2>/dev/null); b=${b:-0}
   ```
   （注意 `pgrep -f` 的模式**也会匹配到自己的 shell**，命令行里含这个字符串
   就会自杀 —— 用 `pat[h]` 括号技巧避开，见第 1 条。）

3. **`nohup ... &` 的外层包装脚本结束 ≠ 任务结束。**
   我用 `job_output` 看到 `[status: completed]` 就以为 OCR 跑完了，
   其实那只是 `sleep 45` 那段结束，nohup 的进程还在跑。
   **一定要用 `pgrep` 确认**：
   ```bash
   while pgrep -f "ocr_line[s]" >/dev/null; do sleep 15; done
   ```

4. **不要用 `grep` 提取多行写的 `add_argument`** —— flag 在下一行，
   会漏掉 `--language` / `--hotwords` 这些。用 AST 解析：
   ```bash
   $PY -c "import ast,sys; [print(n.args[0].value) for n in ast.walk(ast.parse(open('steps/02_asr/asr_whisper.py').read())) if isinstance(n,ast.Call) and getattr(n.func,'attr','')=='add_argument']"
   ```

5. **显存是串行的瓶颈。** 8 GB 上 llama-server 就占 5292 MiB，
   跑抽帧/OCR 前**必须先停掉它**，跑档 2 前再起回来。

6. **`refine_lines.py --prune` 会真删图片。** 永远先 `--dry-run`。
   删掉的行在 `lines.json` 的 `dropped` 字段里有完整审计
   （`drop_reason` 是 `static_overlay` / `player_ui` / `duplicate_of_N`）。

7. **改 `polish_tex.py` 的 prompt 时，LaTeX 花括号必须写成 `{{ }}`。**
   `PROMPT` 是 `.format()` 模板，单花括号会报 `KeyError`。
   另外要写成 raw string（`r"""..."""`），否则 `\s` 之类会有 `SyntaxWarning`。

8. **prompt 的调整大多是 n=1 结论。** 目前每个变体只跑过一次，
   像"元描述出现节数 6 / 8 / 7"这种差异**在采样噪声范围内**，
   不能当成规则有效性的证据。要下结论得跑 5~10 次取均值。

   **这不是理论担忧，是量出来的**：写这个脚本时我又跑了一遍档2，
   输入完全没变（同一份 `ocr.json` + `asr.json` + 同一份 prompt，
   `--temperature 0.2`），片段的覆盖率却大幅跳动：

   | 片段 | 第一次 | 第二次 |
   |---|---|---|
   | 1 | 公式 2/5，中文 **71%** | 公式 2/5，中文 **0%** |
   | 11 | 公式 **6/6** | 公式 **3/6**（漏 `\forall, \mathbb, \ln`） |
   | 14 | 公式 6/10 | 公式 7/10 |

   两次都是 `notes.tex` 1032 行、`notes2.tex` 编译 0 错误，
   **看"能不能跑通"完全一样，看覆盖率就像两个系统。**
   所以：**覆盖率只能当粗筛（掉到 20% 以下才该怀疑漏了一大块），
   内容完整性必须人看。** 想让指标可信，就得把 `--temperature` 降到 0
   并重复多次取均值 —— 这是下一步该补的实验。

---

## 19. 换新视频时的检查清单

- [ ] 先看**极性**对不对：`--keep-tmp` 跑一块，看中间产物的内容掩码是不是反的
- [ ] 看**人物遮罩**盖住黑板多少：盖太多就 `--person-filter 1.0`
- [ ] 看**面板切分**有没有吃掉检测框：试试 `--panels 1`
- [ ] 看**水印位置**：用水印的 `present_frac` 和 bbox 确认判据① / 判据③ 都命中
- [ ] 看**切点密度**：太密会把一节内容切碎，`--sigma` 调大可以降低敏感度
- [ ] 先跑前 3 分钟探热词，再跑全片 ASR
- [ ] `refine_lines.py` 永远先 `--dry-run`

---

# 第四部分 · 评测与迭代

> 改了 prompt / 参数之后，**先量化再下结论**。

---

# 第四部分 · 评测与迭代

> 改了 prompt / 参数之后，**先量化再下结论**。

---

## 20. 改 prompt 之后怎么判断「真的有效」

### 20.1 先看一个反直觉的实测结论

**温度 0 下，输出不是「只由 prompt 决定」的。** 同一个 prompt、同一个温度，
实测拿到过三个不同结果：

| 调用前发生了什么 | seg1 的输出 |
|---|---|
| 干净服务，直接问 | 594 字节 `15dd5ba4a5` |
| 中间问过 seg2，再问 seg1 | **543 字节** `3e05d03919` |
| 中间问过 seg3，再问 seg1 | **549 字节** `443ac34469` |
| 之后连着再问两次 | 543 / 543（又稳定了） |

**9% 的文字差异，仅仅因为「前面问过什么」不同。** 原因是 llama.cpp 会复用
公共前缀的 KV 缓存，缓存状态不同则数值不同。

（我一开始猜是「服务冷启动 warmup」，**猜错了**——三组重启对照实验全部给出
594 字节。是后来改变「前面的请求」才复现出来的。）

由此两条实操结论：

1. **「跑 N 次取平均」是错的做法。** 温度 0 不是随机采样，多跑几次只会重复
   同一个历史状态下的同一个结果，取平均没有统计意义。
2. **必须让每次运行的「调用历史」完全一致**，否则你量到的是历史差异，
   不是 prompt 差异。

### 20.2 用 `eval/repeat_tier2.py`

```bash
# 先起模型（见 §8.2），然后：
python eval/repeat_tier2.py data/5 --runs 3 --context-noise 3
```

它做三件事：

1. **冻结档1**：片段只切一次（走 `polish_tex.load_segments`），
   之后所有运行看到的是**逐字节相同**的输入。只测「档1 → 档2」这一步。
2. **钉死历史**：每次 run 之前先发一个固定的丢弃请求（`--warmup`，默认 1）。
   于是同一变体的多次运行可比 —— 实测这样做的**同序自相似度是 1.000**
   （逐段输出逐字节相同）。
3. **量真实噪声地板**（`--context-noise K`）：每段跟在 K 个不同前缀之后各问
   一次。实测结果：

   | | 值 |
   |---|---|
   | 同序自相似度 | **1.000** |
   | 历史效应自相似度 | **0.936** |
   | 历史效应字数跨度（中位） | **1%** |

   对照 8.1 的 594/543/549：**「全新状态」那条吸引子被 `--warmup` 排除掉了**，
   剩下 1% 才是真实噪声地板。

**默认温度 0**。`--warmup 0` 可以自己观察历史效应。

### 20.3 A/B 对比

```bash
cp steps/06_json_to_tex/prompts/notes.zh.txt steps/06_json_to_tex/prompts/exp-a.txt
$EDITOR steps/06_json_to_tex/prompts/exp-a.txt
python eval/repeat_tier2.py data/5 --runs 3 --context-noise 3 \
    --ab steps/06_json_to_tex/prompts/notes.zh.txt steps/06_json_to_tex/prompts/exp-a.txt
```

报告里给的是：

| 列 | 含义 |
|---|---|
| Δ(B−A) | 两组的均值差 |
| **t = Δ / 标准误** | 差值是抖动的几倍。**\|t\| > 2 才值得看一眼** |
| 结论 | 只有 \|t\|>2 **且 ≥70% 的片段同向**才算「可能真实」 |

⚠️ 光看 \|t\| 不够。幅度大但**方向乱**（有的片段涨、有的跌）多半是噪声，
报告会标成「幅度大但方向乱」。

⚠️ 因为同序自相似度就是 1.000，A/B 时**每个变体其实跑 1 次就够了**；
`--runs` 调大只是用来确认「历史确实被钉住了」。

### 20.4 别把覆盖率当 KPI

`coverage()` 是拿板书 OCR 的中文 2-gram 和公式命令去比输出的。
但 prompt 里明确要求「不要逐行照抄板书」（B3b）、「手绘示意图的 OCR 残渣要跳过」（D0）
—— **照着 prompt 做的好输出天然低分**。

它现在会把 `\to`/`\rightarrow`、`\subset`/`\subseteq`、`\le`/`\leq`
这类等价写法算作命中（修过一轮假阴假阳），但仍然是「照抄保真度」而不是「笔记质量」。
**看趋势可以，当目标函数不行。**

### 20.5 建议的迭代节奏

1. 一次只改**一条**规则
2. `--show-prompt` 先看渲染结果对不对（秒出，不调模型）
3. `--runs 2 --context-noise 3` 跑一遍
4. 只有报告说「可能真实」才继续
5. 定下来之后跑一次 `polish_tex --compile` 确认整篇能编译
   （`check_tex` 只查 `$` 成对 / `{}` 配平 / 环境配对，
   查不出正文里的裸 `_` `^`）
6. 报告和原始输出都在 `data/N/eval_repeat/`，出问题可以逐段对

---

## 21. 改动后先量化，再下结论

| 改了什么 | 先跑 |
|---|---|
| prompt / 档2 | `python eval/repeat_tier2.py` —— 量出「同一 prompt 跑 N 次」的抖动幅度，只有超过它才算真实效果（§20） |
| ASR 参数 | `python eval/asr_terms.py` —— 术语召回率；`--hotwords` 的收益就是它量出来的 |
| 抽取参数 | 加 `--keep-tmp` 保留中间产物，对比不同参数下的**行数** |

> ⚠️ 档2 日志里的 `公式 a/b` / `中文2-gram` 只拿输出跟**板书**比，不跟讲解比，
> 是**下界不是质量分**，低分不等于模型在编。判"编没编"要回去看该时段 ASR。

---

## 22. 已知边界

- 全程**不训练模型**：YOLOE-26 零样本 + 现成 ASR/OCR + 本地 LLM。
- **不做符号计算验证**：推导顺序天然在时间轴里，靠时间戳接地，不靠 SymPy。
- 首次编译 / 首次下载模型需要联网；之后 `offline_check.sh` 可验证断网可跑
  （唯一例外是 tectonic 的宏包缓存要先联网预热一次，见 §16.3）。
- ⚠️ **产出的 PDF 中文不可搜索 / 不可复制**（已确认，修法未找到）。读者能看到
  中文，但搜索、复制、无障碍朗读拿到的全是乱码 —— 一份学习讲义不能搜索是实际
  问题。根因与已试过的修法见下面 §22.1，换 TeX 引擎前不要在这上面重复花时间。

### 22.1 PDF 中文不可搜索（已确认的缺陷）

**现象**：`data/5/build/notes.pdf` 用文本提取器读，中文全是乱码，数字和英文正常：

```
第2页提取到的汉字数: 0
样本: '75–80s္ᄸહඪ଻,୭৯'      ← 本该是中文
```

`data/6/build2/notes2.pdf` 一样。**不是某一版的问题，是这条链路产出的每份 PDF。**

**根因（结构性证据，不是提取器的锅）**：ctex 默认的 Fandol 中文字体是以
`/Identity-H` 嵌入的 Type0 字体，**字体字典里根本没有 `/ToUnicode` 键**：

```
/F1  /IHAIZV+FandolSong-Regular-Identity-H  Subtype=/Type0  ToUnicode=❌ 无
     ── 该字体字典的全部键 ──
     /BaseFont /DescendantFonts /Encoding /Subtype /Type
```

同文档里 `LMRoman*` / `CM*`（拉丁、数学）**都有** ToUnicode，所以只有中文坏。

**已试过、都无效的修法**（别重复）：

| 试法 | 结果 |
|---|---|
| 换成 bundle 里的 `HaranoAjiMincho-Regular.otf` | 同样无 ToUnicode，提取仍是 0 汉字 |
| `\XeTeXgenerateactualtext=1` | 无效（pymupdf 只提出 5 个乱码字） |

**为什么没继续修**：tectonic 只用 XeTeX，而 XeTeX 对这些 OTF CJK 字体不生成
ToUnicode；系统里 `fc-list :lang=zh` **一个中文字体都没有**，bundle 里也只有
Fandol 与 HaranoAji 两家（都是 OTF）。可行的路子只有 —— 换 LuaLaTeX（会生成
ToUnicode），或写后处理把 ToUnicode CMap 注入 PDF（要解开 Identity-H 的
GID→Unicode 反查）。两条都是独立工程量，**不在当前迭代范围内**。

**已做的缓解**：PDF 页脚的出处行**刻意用纯 ASCII**（`commit xxx | offline build | 时间`），
所以至少「这份 PDF 是哪版代码产的」还能被 grep 到 —— 见
`steps/06_json_to_tex/build_tex.py::provenance_line()`。

---

# 附录

> 下面是 `run.sh` 六步的等价手工展开，用来核对每一步到底调了什么。
> **日常直接用 `run.sh` 就行**（见 `运行手册.md` §2–§3）。

---

## 附录 A · `run.sh` 等价展开

**平时直接用仓库根的 `run.sh` 就行**（它已按新的 `steps/` 布局写好，并支持
`SKIP=2,4` 跳步、切点缓存、`START_LLM=1` 自动拉模型）：

```bash
./run.sh data/5 5.mp4
HOTWORDS='极限,极限,极限,导数' ./run.sh data/6 6.mp4   # 覆盖默认热词
```

默认热词在 `steps/02_asr/hotwords-default.txt`（**每行一个词**，最要紧的词
重复三行）。改热词只改那个文件，不用碰脚本。

下面是把上面六步串起来的等价展开，用来看清每一步到底调了什么：

```bash
#!/usr/bin/env bash
# 用法: ./run.sh data/5 5.mp4
set -euo pipefail
cd /home/tichec/ai/Lecture2Tex
V=$1; NAME=$2; VID=$V/$NAME; PY=~/venvs/scinote/bin/python
HOT=${HOTWORDS:-$(paste -sd, steps/02_asr/hotwords-default.txt)}
mkdir -p $V/logs

echo "═══ 1/6 抽板书行 ═══"
$PY -u steps/01_wholeboard_capture/board_lines_batch.py $VID --outdir $V --chunk 50 --frames 30 \
    > $V/logs/batch.log 2>&1

echo "═══ 2/6 ASR ═══"
$PY -u steps/02_asr/asr_whisper.py $VID --language zh --model large-v3-turbo --beam-size 5 \
    --hotwords "$HOT" --json $V/asr.json --srt $V/$NAME.srt \
    > $V/logs/asr.log 2>&1

echo "═══ 3/6 OCR ═══"
$PY -u steps/03_ocr/ocr_lines.py $V > $V/logs/ocr.log 2>&1

echo "═══ 4/6 精筛 ═══"
$PY -u steps/05_refine/refine_lines.py $V --video $VID --dry-run > $V/logs/refine_dry.log 2>&1
grep -E "判据|合计剔除|最终保留" $V/logs/refine_dry.log
$PY -u steps/05_refine/refine_lines.py $V --video $VID --prune > $V/logs/refine.log 2>&1

echo "═══ 5/6 档1 ═══"
# 有切点缓存就别重扫全片帧（这是本步唯一的慢环节）；
# 没有的话 build_tex.py 会自己算，并把结果写进 $V/cuts.json
if [ ! -f $V/cuts.json ]; then
  $PY -u steps/06_json_to_tex/build_tex.py $V --out $V/notes.tex > $V/logs/build1.log 2>&1
  tail -4 $V/logs/build1.log
fi
CUTS=$($PY -c "import json;print(','.join(map(str,json.load(open('$V/cuts.json')))))")
$PY -u steps/06_json_to_tex/build_tex.py $V --out $V/notes.tex --cuts "$CUTS" > $V/logs/build1.log 2>&1
tail -3 $V/logs/build1.log
# ⚠️ tectonic **不会自己建输出目录**，少了 mkdir 就会
#    「error: output directory ... does not exist」而静默不出 PDF
mkdir -p $V/build
$TECTONIC -X compile $V/notes.tex --outdir $V/build > $V/logs/tex1.log 2>&1 \
  && echo "✅ $V/build/notes.pdf" \
  || { echo "❌ tectonic 失败，看 $V/logs/tex1.log"; tail -5 $V/logs/tex1.log; }

echo "═══ 6/6 档2 ═══"
mkdir -p $V/build2
$PY -u steps/06_json_to_tex/json_to_tex.py $V --out $V/notes2.tex --cuts "$CUTS" --compile \
    > $V/logs/build2.log 2>&1
tail -6 $V/logs/build2.log
echo "✅ 成品: $V/build2/notes2.pdf"
```

---

# 第三部分 · 目录、排错与离线

> 出问题时看这里：产物在哪、踩过哪些坑、能不能断网跑。

---
