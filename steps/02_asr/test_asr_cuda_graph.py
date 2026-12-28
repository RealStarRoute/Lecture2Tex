"""仅用 CPU 检查解码缓存、结束符和回退。可选的真实 GPU 测试由独立验收运行。"""
from pathlib import Path
from types import SimpleNamespace
import sys
import unittest
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parent))
try:
    import torch
except ImportError:
    torch = None
else:
    import asr_cuda_graph as cg


@unittest.skipIf(torch is None, "学生运行库缺少 torch")
class GraphTest(unittest.TestCase):
    def test_capacity(self):
        self.assertEqual(cg.capacity(12, 600, 384), 1024)
        self.assertEqual(cg.capacity(16, 600, 384), 0)
        self.assertEqual(cg.capacity(0, 320, 270), 0)
        self.assertEqual(cg.capacity(4, 320, 0), 0)

    def test_cache_update_writes_only_current_position(self):
        d = cg._Decoder(None, 2, 64)
        k = torch.randn(2, 4, 5, 8)
        v = torch.randn_like(k)
        self.assertIs(d.update(k, v, 0, {})[0], k)
        d.prefill = False
        d.pos = torch.tensor([5])
        new_k, new_v = k[:, :, :1], v[:, :, :1]
        a, b = d.update(new_k, new_v, 0, {})
        self.assertTrue(torch.equal(a[:, :, :6], torch.cat([k, new_k], 2)))
        self.assertTrue(torch.equal(b[:, :, :6], torch.cat([v, new_v], 2)))
        self.assertFalse(a[:, :, 6:].any())

    def test_mixed_eos_and_reuse(self):
        # 用 CPU 替身模拟录制和 GPU 重放的输入、输出，验证短批不会继承上一批的 mask。
        thinker = Mock()
        thinker.rope_deltas = torch.tensor([[0], [-1]])
        thinker.return_value.logits = torch.tensor([[[1., 0.]], [[0., 1.]]])
        d = cg._Decoder(thinker, 2, 64)
        d.mask = torch.ones(2, 1, 1, 64, dtype=torch.bool)
        d.token = torch.zeros(2, 1, dtype=torch.long)
        d.delta = torch.zeros_like(d.token)
        d.pos = torch.tensor([0])
        for n in (8, 4):
            def replay():
                d.token.copy_(next(stream))
            stream = iter(torch.tensor([[[151643], [5]], [[9], [151645]], [[6], [3]]]))
            d.graph = SimpleNamespace(replay=replay)
            x = torch.ones(2, n, dtype=torch.long)
            mask = x.clone()
            mask[1, 0] = 0
            y = d(x, mask, 4)
            self.assertEqual(y.sequences[:, n:].tolist(), [[0,151643,151645,151645],[1,5,151645,151645]])
            self.assertFalse(d.mask[:, :, :, n:].any())
            self.assertTrue(torch.equal(d.mask[:, 0, 0, :n], mask.bool()))

    def test_graph_failure_falls_back_for_this_and_remaining_batches(self):
        model = SimpleNamespace(thinker=object(), generate=Mock(return_value="native"))
        kw = dict(input_ids=SimpleNamespace(is_cuda=True, ndim=2, shape=(2, 128)),
                  attention_mask=None, input_features=None, feature_attention_mask=None, max_new_tokens=64)
        original = model.generate
        from contextlib import nullcontext
        with patch.object(cg, "_compatible", return_value=True), torch.inference_mode(), \
             patch.object(torch.cuda, "device", return_value=nullcontext()), \
             patch.object(torch.cuda, "empty_cache"), \
             patch.object(cg, "_Decoder", side_effect=RuntimeError("capture unsupported")) as constructor:
            kw["input_ids"].device = 0
            with cg.accelerated(SimpleNamespace(model=model)):
                for _ in range(2):
                    self.assertEqual(model.generate(**kw), "native")
            self.assertIs(model.generate, original)
            self.assertEqual(original.call_count, 2)
            constructor.assert_called_once()

    def test_ordinary_api_unmodified_after_failure(self):
        class Model:
            thinker = object()

            def generate(self):
                return "ok"

        model = Model()
        with patch.object(cg, "_compatible", return_value=True), self.assertRaises(ValueError):
            with cg.accelerated(SimpleNamespace(model=model)):
                self.assertEqual(model.generate(), "ok")
                raise ValueError()
        self.assertNotIn("generate", vars(model))
