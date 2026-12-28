"""Qwen3-ASR 1.7B 的 CUDA Graph 贪心解码。只用于已验证的 Windows 学生运行库。

音频编码、带上下文的 prefill 和独立对齐器都保留原实现。只把逐 token 的
解码提交到 CUDA 图，避免 28 层反复从 Python 发起小算子和同步读取位置。
"""
from contextlib import contextmanager
from importlib.metadata import version, PackageNotFoundError
from types import SimpleNamespace

import torch


def capacity(batch, prompt, limit):
    # 固定缓存按一组 64 个位置分配。28 层、8 个 KV 头、128 维、bf16。
    # 给音频塔、prefill 和桌面留下显存，长批直接交回原生 generate。
    cap = ((prompt + limit + 63) // 64) * 64
    if not 1 <= batch <= 16 or prompt <= 0 or limit < 1 or batch * cap > 14336:
        return 0
    return cap


class _Decoder:
    """同一批大小只保留一张图。图依赖的张量地址必须在复用时保持不变。"""

    def __init__(self, thinker, batch, cap):
        self.model = thinker
        self.cap = cap
        self.batch = batch
        self.buffers = []
        self.graph = None
        self.prefill = True

    def get_mask_sizes(self, cache_position, layer_idx):
        # 仅 prefill 交给 transformers 建因果 mask；之后直接传 4 维布尔 mask。
        return cache_position.shape[0], 0

    def update(self, key, value, layer_idx, cache_kwargs):
        if self.prefill:
            if len(self.buffers) == layer_idx:
                shape = (key.size(0), key.size(1), self.cap, key.size(-1))
                self.buffers.append((key.new_zeros(shape), value.new_zeros(shape)))
            k, v = self.buffers[layer_idx]
            k[:, :, :key.size(2)].copy_(key)
            v[:, :, :value.size(2)].copy_(value)
            return key, value
        k, v = self.buffers[layer_idx]
        k.index_copy_(2, self.pos, key)
        v.index_copy_(2, self.pos, value)
        return k, v

    def _step(self):
        self.mask.index_fill_(3, self.pos, True)
        position = (self.delta + self.pos).unsqueeze(0).expand(3, -1, -1)
        res = self.model.model(input_ids=self.token, attention_mask=self.mask,
                               position_ids=position, past_key_values=self,
                               cache_position=self.pos, use_cache=True)
        self.token.copy_(self.model.lm_head(res[0]).argmax(-1))
        self.pos.add_(1)

    def _capture(self, first, n):
        dev = first.device
        self.mask = torch.zeros((self.batch, 1, 1, self.cap), device=dev, dtype=torch.bool)
        self.pos = torch.tensor([n], device=dev)
        self.token = first.clone()
        self.delta = self.model.rope_deltas.clone()
        stream = torch.cuda.Stream(device=dev)
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            # 预热只写生成区第一个位置，不得超出短批缓存。
            for _ in range(2):
                self.pos.fill_(n)
                self._step()
            self.pos.fill_(n)
        torch.cuda.current_stream().wait_stream(stream)
        self.graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(self.graph, stream=stream):
            self._step()

    def __call__(self, input_ids, attention_mask, max_new_tokens, **kwargs):
        self.prefill = True
        n = input_ids.size(1)
        for k, v in self.buffers:
            k[:, :, n:].zero_()
            v[:, :, n:].zero_()
        out = self.model(input_ids=input_ids, attention_mask=attention_mask,
                         cache_position=torch.arange(n, device=input_ids.device),
                         past_key_values=self, use_cache=True, **kwargs)
        first = out.logits[:, -1:].argmax(-1)
        self.prefill = False
        if self.graph is None:
            self._capture(first, n)
        self.delta.copy_(self.model.rope_deltas)
        self.token.copy_(first)
        self.mask.zero_()
        self.mask[:, 0, 0, :n].copy_(attention_mask)
        self.pos.fill_(n)
        seq = [first]
        done = (first == 151645) | (first == 151643)
        for i in range(1, max_new_tokens):
            self.graph.replay()
            # Qwen3-ASR 默认的两个结束符。结束后的填充由 batch_decode 跳过。
            nxt = torch.where(done, 151645, self.token)
            seq.append(nxt)
            done |= (nxt == 151645) | (nxt == 151643)
            if i % 5 == 0 and done.all().item():
                break
        return SimpleNamespace(sequences=torch.cat([input_ids, *seq], 1))


class _Greedy:
    def __init__(self, model):
        self.original = model.generate
        self.thinker = model.thinker
        self.decoder = None
        self.disabled = False

    def __call__(self, *args, **kw):
        expected = {"input_ids", "attention_mask", "input_features", "feature_attention_mask",
                    "max_new_tokens"}
        if (self.disabled or args or kw.keys() != expected or not torch.is_inference_mode_enabled()
                or not kw["input_ids"].is_cuda or kw["input_ids"].ndim != 2):
            return self.original(*args, **kw)
        batch, length = kw["input_ids"].shape
        cap = capacity(batch, length, kw["max_new_tokens"])
        if not cap:
            self.decoder = None
            return self.original(**kw)
        try:
            with torch.cuda.device(kw["input_ids"].device):
                if self.decoder is None or batch != self.decoder.batch or cap > self.decoder.cap:
                    self.decoder = None
                    self.decoder = _Decoder(self.thinker, batch, cap)
                return self.decoder(**kw)
        except (RuntimeError, AttributeError, TypeError, ValueError, NotImplementedError) as exc:
            self.decoder = None
            self.disabled = True
            print(f"[Qwen3-ASR] CUDA 图不可用（{type(exc).__name__}），本批起恢复常规解码", flush=True)
        # 离开 except 释放持有张量的异常栈；普通路径仍可按显存缩批。
        torch.cuda.empty_cache()
        return self.original(**kw)


def _compatible(model):
    try:
        if (version("qwen-asr") != "0.0.6" or version("transformers") != "4.57.6"
                or torch.__version__ != "2.8.0+cu128"):
            return False
        thinker = model.thinker
        cfg = thinker.model.config
        gen = thinker.generation_config
        return (not thinker.training and not gen.do_sample and gen.num_beams == 1
                and gen.repetition_penalty == 1 and not gen.no_repeat_ngram_size
                and thinker.dtype == torch.bfloat16 and cfg._attn_implementation == "sdpa"
                and (cfg.num_hidden_layers, cfg.num_key_value_heads, cfg.head_dim) == (28, 8, 128)
                and torch.cuda.get_device_capability(thinker.device)[0] >= 8)
    except (PackageNotFoundError, AttributeError, TypeError, RuntimeError):
        return False


@contextmanager
def accelerated(asr):
    model = getattr(asr, "model", None)
    if not _compatible(model):
        yield
        return
    print("[Qwen3-ASR] 使用 CUDA 图加速逐字解码", flush=True)
    # 只替换本次 ASR 实例，退出时释放图，避免占用对齐器的显存。
    saved = vars(model).get("generate")
    model.generate = _Greedy(model)
    try:
        yield
    finally:
        if saved is None:
            del model.generate
        else:
            model.generate = saved
