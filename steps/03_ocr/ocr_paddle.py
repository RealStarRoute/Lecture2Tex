"""PaddleOCR-VL-1.6 识别模块。

设计说明
--------
**必须使用 transformers 5.x 的内置实现，绝对不要加 `trust_remote_code=True`。**

这是踩了大坑换来的结论。模型仓库里自带一份 `modeling_paddleocr_vl.py`
（remote code），但那份是 PaddleOCR-VL-1.5 时代的遗留版本，和 transformers 5.x
的接口已经对不上了。用它加载出来的模型参数量是 0.959 B，**能跑但输出全是乱码**
（示例图读出藏文、无限重复"我读完了《中国》…"）。原因是它把 3 维的 mrope
`position_ids` 直接传给了 `create_causal_mask`，而 5.x 期望 2 维，注意力掩码
在部分路径上退化成 `None`。

transformers 5.x 已经**原生内置** `models/paddleocr_vl/`（建模/处理/图像处理/
配置四件套齐全），官方 README 的示例也是不带 `trust_remote_code` 的写法。
用原生实现加载，参数量 0.906 B，识别结果逐字正确：

    simple_text.png → 'Hello OCR 2026\\nSum = 42 items'

另一件重要的事：**不需要安装 PaddlePaddle**。模型本体就是纯 PyTorch，
而 PaddlePaddle 官方轮子最高只到 cp313，本机 Python 3.14 根本装不上。

官方说明：transformers 路径只支持**元素级识别**（element-level），
不支持整页文档解析。对本项目来说这恰好合适——我们是先裁出板书/幻灯片
区域，再逐区域识别，本来就是元素级的。

用法
----
    from ocr_paddle import PaddleOCRVL

    ocr = PaddleOCRVL()
    text = ocr.recognize(frame, task="formula")     # 手写公式
    text = ocr.recognize(frame, task="ocr")         # 普通文字
    ocr.unload()                                    # 8GB 显存要串行，用完即卸

命令行自测：

    python steps/03_ocr/ocr_paddle.py 图片路径 --task formula
"""

from __future__ import annotations

import argparse
import gc
import os
import sys
from pathlib import Path
from typing import Any, Iterable

# ---------------------------------------------------------------------------
# 这两个环境变量必须在 import torch / transformers 之前设好，否则不生效。
# ---------------------------------------------------------------------------
# 1) torch 2.14 会给 aten::bmm 注册一个 Triton 实现的 override（针对外积形状），
#    触发后要 JIT 编译 triton/backends/nvidia/driver.c，而它需要 Python.h
#    （python3.14-dev 包）。本机没装头文件 → 生成崩在 subprocess。
#    关掉 native JIT 就会走正常的 cuBLAS 路径，数值同样正确。
os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")

# 2) HuggingFace 直连不通，走国内镜像。模型已缓存时此项无副作用。
os.environ.setdefault("HF_ENDPOINT", "https://hf-mirror.com")
# Xet 后端在国内镜像下会 401，禁用后走普通 HTTP 下载。
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")


def _sanitize_no_proxy() -> None:
    """修掉 no_proxy 里会让 httpx 崩掉的条目。

    问题
    ----
    Windows 侧代理软件（Steam++/Clash 等）导出的 bypass 列表里常有
    `[::1]` 这种**已经带方括号**的 IPv6。httpx 在
    `_utils.get_environment_proxies` 里对 no_proxy 逐条拼接::

        elif is_ipv6_hostname(hostname):      # 裸写 ::1 走这里 → all://[::1] ✅
            mounts[f"all://[{hostname}]"] = None
        else:                                  # [::1] 走这里 → all://*[::1] ❌
            mounts[f"all://*{hostname}"] = None

    `is_ipv6_hostname("[::1]")` 是 False，于是落到 else 拼出 `all://*[::1]`，
    httpx 把它当 host:port 解析 → `InvalidURL: Invalid port: ':1]'`。

    恶心之处在于：**只有真的发 HTTP 请求时才会炸**（httpx 的 client 是懒创建的）。
    模型已缓存时一切正常，等哪天缓存失效去访问 Hub，才突然报一个看起来
    和 OCR 毫无关系的 URL 解析错误。

    修法
    ----
    把 `[xxx]` 拆成裸写 `xxx`，再去重。列表里本来就有的裸 `::1` 会正常
    命中 IPv6 分支。只动 no_proxy，不改代理本身的配置。
    """
    for name in ("no_proxy", "NO_PROXY"):
        raw = os.environ.get(name)
        if not raw:
            continue
        fixed: list[str] = []
        for entry in (item.strip() for item in raw.split(",")):
            if not entry:
                continue
            if entry.startswith("[") and entry.endswith("]"):
                entry = entry[1:-1]
            if entry not in fixed:
                fixed.append(entry)
        cleaned = ",".join(fixed)
        if cleaned != raw:
            os.environ[name] = cleaned


_sanitize_no_proxy()

MODEL_ID = "PaddlePaddle/PaddleOCR-VL-1.6"

# 原生实现从 transformers 5.0 开始提供，之前的版本只能走那份有 bug 的 remote code。
MIN_TRANSFORMERS_MAJOR = 5

# 官方定义的六种任务提示词，不要改动措辞——模型是按这些前缀训练的。
TASKS: dict[str, str] = {
    "ocr": "OCR:",
    "formula": "Formula Recognition:",
    "table": "Table Recognition:",
    "chart": "Chart Recognition:",
    "spotting": "Spotting:",
    "seal": "Seal Recognition:",
}

# 官方给的像素预算：普通任务 1280*28*28，spotting 需要更高分辨率
_MAX_PIXELS_DEFAULT = 1280 * 28 * 28
# Spotting only needs enough resolution to place region boxes.  The previous
# 2048 budget made every wide board pay for a much larger vision token grid;
# 1280 is the model's normal OCR budget and is materially faster while still
# retaining the full-board geometry.
_MAX_PIXELS_SPOTTING = 1280 * 28 * 28

# 下界兜底值，等于 preprocessor_config.json 里的 min_pixels，也是 28*28*144
_MIN_PIXELS_DEFAULT = 112896

# spotting 任务在两边都太小时的放大阈值
_SPOTTING_UPSCALE_THRESHOLD = 1500


def _min_pixels_of(image_processor: Any) -> int:
    """取预处理器的短边下界。

    注意别写成 `image_processor.min_pixels`——原生的
    `PaddleOCRVLImageProcessor` 没有这个属性，它把上下界都收在
    `self.size` 这个 SizeDict 里（键名沿用 torchvision 风格的
    `shortest_edge` / `longest_edge`）。
    """
    size = getattr(image_processor, "size", None)
    if size is not None:
        try:
            value = size["shortest_edge"]           # SizeDict 是 dict 子类
        except (TypeError, KeyError, IndexError):
            value = getattr(size, "shortest_edge", None)
        if value:
            return int(value)
    return _MIN_PIXELS_DEFAULT


def _to_pil(image: Any):
    """把各种输入统一成 RGB 的 PIL.Image。

    支持：路径 / PIL.Image / numpy 数组。
    numpy 数组默认按 OpenCV 的 BGR 处理（因为上游抽帧是 cv2）。
    """
    from PIL import Image

    if isinstance(image, (str, Path)):
        return Image.open(image).convert("RGB")

    if isinstance(image, Image.Image):
        return image.convert("RGB")

    # numpy 数组（H, W, C）或（H, W）
    try:
        import numpy as np

        if isinstance(image, np.ndarray):
            arr = image
            if arr.ndim == 2:                      # 灰度
                return Image.fromarray(arr).convert("RGB")
            if arr.shape[2] == 4:                  # BGRA
                return Image.fromarray(arr[:, :, :3][:, :, ::-1]).convert("RGB")
            if arr.shape[2] == 3:                  # 默认按 BGR 处理
                return Image.fromarray(arr[:, :, ::-1]).convert("RGB")
    except ImportError:  # pragma: no cover
        pass

    raise TypeError(f"不支持的图像类型: {type(image)}")


def _check_transformers_version() -> str:
    """原生实现要求 transformers>=5。版本不对就直接报错，别退化成乱码。"""
    import transformers

    version = transformers.__version__
    major = int(version.split(".")[0])
    if major < MIN_TRANSFORMERS_MAJOR:
        raise RuntimeError(
            f"需要 transformers>={MIN_TRANSFORMERS_MAJOR}.0.0（内置 paddleocr_vl），"
            f"当前是 {version}。\n"
            f"旧版本只能加载模型仓库里的 remote code，而那份代码在 5.x 接口下"
            f"会产生乱码输出，不要用。\n"
            f"升级：pip install -U 'transformers>=5.0.0'"
        )
    return version


def _disable_native_jit() -> None:
    """确保 torch 的 native Triton op override 处于关闭状态。

    模块顶部已经 `os.environ.setdefault("TORCH_DISABLE_NATIVE_JIT", "1")`，
    但那个变量**只在 op 注册时被读取一次**（见
    `torch/_native/common_utils.check_native_jit_disabled`）。如果调用方
    在 import 本模块之前就 `import torch` 了，注册已经发生，再设环境变量
    也来不及——于是推理时触发 Triton，编译 driver.c 缺 Python.h 而崩，
    报一个和 OCR 毫无关系的 gcc 错误。

    所以这里再走运行期的 `deregister_op_overrides()` 兜一次，
    不管 import 顺序如何都安全。整个过程是幂等的。
    """
    import torch

    try:
        from torch._native.triton_utils import deregister_op_overrides
    except ImportError:
        return  # 老版本 torch 没有这套机制，本来也不会触发
    try:
        deregister_op_overrides()
    except Exception:  # noqa: BLE001 - 补救失败不该阻断推理
        pass


def _local_snapshot(model_id: str, required: str = "config.json") -> str | None:
    """找本地 HuggingFace 缓存里的模型快照目录，有就返回路径，否则 None。

    **这不是优化，是必需的。**

    transformers 5.5.0 的 tokenizer 初始化里，
    `tokenization_utils_tokenizers._patch_mistral_regex` 会调用
    `is_base_mistral()`，而它**无视 `local_files_only=True`**，直接调
    `huggingface_hub.model_info()` 去联网查模型标签：

        tokenization_utils_tokenizers.py:1287   is_base_mistral
          → huggingface_hub.hf_api.model_info
          → httpx.Client()  ← 就在这一步炸

    只要 `all_proxy` 配得不合适（例如误写成 `socks5://`），httpx 创建 client
    时就 `ImportError: Using SOCKS proxy, but the 'socksio' package is not
    installed`——模型明明在本地，却因为一次**根本不需要的网络调用**加载不了。

    唯一能绕过它的办法是让它走 `is_local=True` 那条分支，也就是
    **传本地目录路径而不是仓库名**。所以这里自己把快照目录找出来。
    """
    # ⚠️ 缓存根目录要多找几个地方。只认 HF_HUB_CACHE 的话，模型明明在
    #    HF_HOME 或别处也会"找不到"，于是退回仓库名 -> 发起网络请求 ->
    #    断网机器上卡到超时（而不是干脆利落地报"本地没有"）。
    cands: list[Path] = []
    try:
        from huggingface_hub import constants

        cands.append(Path(constants.HF_HUB_CACHE))
    except Exception:  # pragma: no cover
        pass
    if os.environ.get("HF_HUB_CACHE"):
        cands.append(Path(os.environ["HF_HUB_CACHE"]))
    if os.environ.get("HF_HOME"):
        cands.append(Path(os.environ["HF_HOME"]) / "hub")
    cands.append(Path.home() / ".cache" / "huggingface" / "hub")
    # WSL 迁移后的共享模型目录只作只读回退，不改变下载位置。
    if sys.platform == "linux" and Path("/mnt/d/Models/AI/huggingface/hub").is_dir():
        cands.append(Path("/mnt/d/Models/AI/huggingface/hub"))

    sub = "models--" + model_id.replace("/", "--")
    snapshots = None
    for hub in cands:
        d = hub / sub / "snapshots"
        if d.is_dir():
            snapshots = d
            break
    if snapshots is None:
        return None
    if not snapshots.is_dir():
        return None

    # ⚠️ 不能只看 required（默认 config.json）。HF 下载是**先落 config.json** 的，
    #    所以下载中断会留下一个"有 config、没权重"的新快照；按 mtime 取最新
    #    正好挑中它，from_pretrained 在本地找不到权重而失败 ——
    #    而旁边可能就躺着一个完整的旧快照。所以权重文件必须一起验。
    def _ok(q):
        if not (q.is_dir() and (q / required).exists()):
            return False
        return any((q / w).exists() for w in (
            "model.safetensors", "model.safetensors.index.json",
            "pytorch_model.bin", "model_state.pdparams"))

    complete = [q for q in snapshots.iterdir() if _ok(q)]
    if not complete:
        return None
    return str(max(complete, key=lambda p: p.stat().st_mtime))


class PaddleOCRVL:
    """PaddleOCR-VL-1.6 的轻量封装。

    参数
    ----
    model_id : 模型仓库名，默认官方 1.6 版
    device   : "cuda" / "cpu"，默认自动选择
    dtype    : 默认 bfloat16（模型权重就是 bf16，RTX 5060 原生支持）
    max_new_tokens : 单次生成上限。**默认 2048**——单张小图几十个 token 就
                     输出 EOS 提前结束，设大不吃亏；但一整版报纸实测要 1621
                     个 token，给 512 会在半句话上被硬截断。
                     被截断时会有明确告警，不会静默丢内容。
    """

    def __init__(
        self,
        model_id: str = MODEL_ID,
        device: str | None = None,
        dtype: str = "bfloat16",
        max_new_tokens: int = 2048,
        attn_implementation: str = "sdpa",
    ) -> None:
        self.model_id = model_id
        self.dtype_name = dtype
        self.max_new_tokens = max_new_tokens
        # 默认 sdpa。不要用 flex_attention：它会拉起 Triton，而 Triton 需要
        # 编译一个依赖 Python.h 的 CUDA 辅助库（要 python3.x-dev 包），
        # 在缺头文件的环境里会直接崩。sdpa 是 torch 原生，无此依赖。
        self.attn_implementation = attn_implementation

        self._model = None
        self._processor = None

        if device is None:
            import torch

            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device

        print(f"[PaddleOCR-VL] 设备={self.device} dtype={dtype} 模型={model_id}")

    # ---------------------------------------------------------------- 加载
    def load(self) -> "PaddleOCRVL":
        """加载模型与处理器（幂等，重复调用不会重复加载）。"""
        if self._model is not None:
            return self

        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        version = _check_transformers_version()
        _disable_native_jit()

        # dtype 参数名在 transformers 5.x 从 torch_dtype 改成了 dtype。
        # 传错名字会被当成 config 的额外字段转发给 __init__ 而报 TypeError。
        # 原生实现只在 5.x 有，所以这里就是 dtype。
        #
        # 本地有缓存就直接把【目录路径】喂进去，这样 transformers 会走
        # is_local 分支，不联网（详见 _local_snapshot 的说明）。
        # 只有本地没有（第一次用）才退回仓库名，让它去下载。
        local = _local_snapshot(self.model_id)
        source = local or self.model_id
        if not local:
            print(f"[PaddleOCR-VL] 本地没有 {self.model_id}，开始联网下载…")

        model_kwargs = {
            "dtype": getattr(torch, self.dtype_name),
            "attn_implementation": self.attn_implementation,
        }
        model = AutoModelForImageTextToText.from_pretrained(source, **model_kwargs)
        processor = AutoProcessor.from_pretrained(source)

        self._model = model.to(self.device).eval()
        self._processor = processor

        n_param = sum(p.numel() for p in self._model.parameters())
        print(
            f"[PaddleOCR-VL] 加载完成 transformers {version}，"
            f"参数量 {n_param / 1e9:.3f} B（原生实现应为 0.906 B）"
        )
        return self

    def unload(self) -> None:
        """释放模型与显存。

        8GB 显存要串行跑多个模型，这一步是必须的——不卸载，
        下一个模型加载时就会 OOM。
        """
        self._model = None
        self._processor = None
        gc.collect()
        try:
            import torch

            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        except ImportError:  # pragma: no cover
            pass
        print("[PaddleOCR-VL] 已卸载")

    # 上下文管理器：with PaddleOCRVL() as ocr: ...
    def __enter__(self) -> "PaddleOCRVL":
        return self.load()

    def __exit__(self, *exc: object) -> None:
        self.unload()

    # ---------------------------------------------------------------- 推理
    def recognize(
        self,
        image: Any,
        task: str = "ocr",
        max_new_tokens: int | None = None,
    ) -> str:
        """识别单张图，返回模型输出的文本。

        image : 路径 / PIL.Image / numpy 数组（BGR 或灰度）
        task  : ocr | formula | table | chart | spotting | seal
        """
        return self.recognize_batch(
            [image], task=task, max_new_tokens=max_new_tokens
        )[0]

    def recognize_batch(
        self,
        images: Iterable[Any],
        task: str = "ocr",
        verbose: bool = False,
        max_new_tokens: int | None = None,
    ) -> list[str]:
        r"""逐张识别（串行）。

        为什么不做 batch —— 已实测，别只凭直觉改
        ----------------------------------------
        40 张真实行图（面积跨 164 倍，2332~381672 px²，取自 `data/5/lines/`）：

        | 方式 | 总耗时中位 | 秒/张 | 加速比 | 文本与串行一致 |
        |---|---|---|---|---|
        | 串行 | 71.98 s | 1.799 | 1.00x | 40/40 |
        | batch=4 | 45.99 s | 1.150 | **1.57x** | 38/40 |
        | batch=8 | 48.20 s | 1.205 | 1.49x | 38/40 |
        | batch=16 | 49.28 s | 1.232 | 1.46x | 38/40 |

        旧注释说「**因图像尺寸不同**而收益有限」—— **这个理由是错的**。
        处理器用 `group_images_by_shape` + patch 拼接，**原生支持变尺寸**，
        实测 `image_grid_thw` 每张形状各异也照跑，无需手工 padding/缩放；
        批次内 padding 也是中性的（单张 + 左填充与串行逐字一致）。

        真正的代价是**文本会变**：38/40 一致，且每次都固定是同样的 2 张变
        （`line_0056` 多一个 `0`；`line_0115` 多插一个 `\bigcirc_{y}`），
        完全确定性。原因是 batch>1 时 bf16 GEMM 的数值差异翻转了平局 token，
        **与尺寸无关**。（顺带：必须左填充；右填充会输出 `<|LOC_0|>...` 乱码。）

        结论：1.57x 且 batch>=4 就饱和，**却要拿 5% 的输出文本变动（含内容错误）
        去换** —— 不划算，所以维持串行。若哪天确实要开，务必左填充，并接受
        下游 `lines.json`/`ocr.json` 跟着变（会触发第④⑤⑥步重跑）。
        """
        if task not in TASKS:
            raise ValueError(f"未知任务 {task!r}，可选：{list(TASKS)}")

        self.load()
        import torch

        prompt = TASKS[task]
        generation_limit = int(max_new_tokens or self.max_new_tokens)
        if generation_limit <= 0:
            raise ValueError("max_new_tokens must be positive")
        max_pixels = (
            _MAX_PIXELS_SPOTTING if task == "spotting" else _MAX_PIXELS_DEFAULT
        )
        images = list(images)
        results: list[str] = []

        for idx, raw in enumerate(images):
            pil = _to_pil(raw)

            # spotting 需要更高分辨率，官方建议两边都不足阈值时先放大
            if task == "spotting":
                w, h = pil.size
                aspect = max(w, h) / max(1, min(w, h))
                # Video boards are usually very wide and short. Doubling
                # both axes turns a ~1 MP input into a multi-megapixel
                # tensor without adding useful horizontal detail, making
                # spotting several times slower. Keep the native resolution
                # for wide boards; small near-square crops still get the
                # documented upscale.
                if (
                    max(w, h) < _SPOTTING_UPSCALE_THRESHOLD
                    and aspect < 2.5
                ):
                    from PIL import Image

                    try:
                        filt = Image.Resampling.LANCZOS
                    except AttributeError:  # 老版本 Pillow
                        filt = Image.LANCZOS
                    pil = pil.resize((w * 2, h * 2), filt)

            messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "image", "image": pil},
                        {"type": "text", "text": prompt},
                    ],
                }
            ]

            inputs = self._processor.apply_chat_template(
                messages,
                add_generation_prompt=True,
                tokenize=True,
                return_dict=True,
                return_tensors="pt",
                # 5.x 的正确嵌套是 processor_kwargs → images_kwargs。
                # 直接写 images_kwargs= 也能生效，但它会落进 **kwargs，
                # transformers 会打一条 "have to be in processor_kwargs dict" 警告。
                processor_kwargs={
                    "images_kwargs": {
                        "size": {
                            "shortest_edge": _min_pixels_of(
                                self._processor.image_processor
                            ),
                            "longest_edge": max_pixels,
                        }
                    }
                },
            ).to(self._model.device)

            with torch.inference_mode():
                outputs = self._model.generate(
                    **inputs, max_new_tokens=generation_limit
                )

            # 切掉输入部分，得到新生成的那段。
            #
            # ⚠️ 不要照抄官方 README 的 `outputs[0][n_in:-1]`——那是**无条件**
            # 砍掉最后一个 token，前提是"最后一个必定是 EOS"。一旦生成撞上
            # max_new_tokens 被截断，最后一个就是**正文**，会被白白吃掉一个字。
            # 正确做法是只在它真的是 EOS 时才切。
            gen = outputs[0][inputs["input_ids"].shape[-1] :]
            eos_id = getattr(
                self._processor.tokenizer, "eos_token_id", None
            )
            truncated = (
                gen.numel() >= generation_limit
                and (eos_id is None or gen[-1].item() != eos_id)
            )
            if eos_id is not None and gen.numel() and gen[-1].item() == eos_id:
                gen = gen[:-1]

            text = self._processor.decode(gen)
            results.append(text)

            if verbose:
                print(f"  [{idx + 1}/{len(images)}] {task} → {text[:80]}")

            if truncated:
                print(
                    f"  ⚠️ 第 {idx + 1} 张的识别结果**被截断**了（正好用满 "
                    f"{generation_limit} 个 token 且没输出结束符）。\n"
                    f"     内容可能不完整，请调大 max_new_tokens 重跑，"
                    f"例如 PaddleOCRVL(max_new_tokens=4096)。"
                )

        return results


# ------------------------------------------------------------------ CLI
def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="PaddleOCR-VL-1.6 命令行识别",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog=(
            "示例：\n"
            "  python steps/03_ocr/ocr_paddle.py 板书.jpg\n"
            "  python steps/03_ocr/ocr_paddle.py 板书.jpg --task formula\n"
            "  python steps/03_ocr/ocr_paddle.py data/frames/*.png --out 识别结果.txt\n"
        ),
    )
    ap.add_argument("images", nargs="+", help="图片路径，可以给多个")
    ap.add_argument(
        "--task", default="ocr", choices=list(TASKS), help="识别任务类型"
    )
    ap.add_argument(
        "--max-new-tokens",
        type=int,
        default=2048,
        help="单张图的生成上限，默认 2048；整版内容可调到 4096",
    )
    ap.add_argument("--out", help="把识别结果写入这个文本文件（UTF-8）")
    args = ap.parse_args(argv)

    paths = [Path(p) for p in args.images]
    missing = [p for p in paths if not p.exists()]
    if missing:
        for p in missing:
            print(f"❌ 图片不存在: {p}")
        return 1

    with PaddleOCRVL(max_new_tokens=args.max_new_tokens) as ocr:
        results = ocr.recognize_batch([str(p) for p in paths], task=args.task)

    for path, text in zip(paths, results):
        print("\n" + "=" * 60)
        print(f"文件: {path}    任务: {args.task}")
        print("-" * 60)
        print(text)
    print("=" * 60)

    if args.out:
        out = Path(args.out)
        if out.parent != Path(""):
            out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w", encoding="utf-8") as fh:
            for path, text in zip(paths, results):
                fh.write(f"===== {path.name} =====\n{text}\n\n")
        print(f"\n💾 已写入 {out.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
