"""用同一输入检查 Metal 的设备选择和故障切换，不要求开发机具备 GPU。"""
import os
import sys
import unittest
from unittest.mock import Mock, patch

from detect_board import BoardDetector


class MetalTests(unittest.TestCase):
    def detector(self, arch, available=True):
        torch = Mock()
        torch.backends.mps.is_available.return_value = available
        backend = Mock()
        backend.YOLOE.side_effect = lambda *args: Mock()
        with patch.dict(os.environ, JIXUE_MAC_MPS="auto", L2T_CPU_ONLY="1"), \
                patch("platform.system", return_value="Darwin"), \
                patch("platform.machine", return_value=arch), \
                patch.dict(sys.modules, torch=torch, ultralytics=backend):
            return BoardDetector("test.pt"), backend

    def test_fp32_and_cpu_readback(self):
        d, _ = self.detector("arm64")
        r = Mock()
        d.model.predictor.device.type = "mps"
        d.model.predict.return_value = [r]
        self.assertEqual(d._predict("batch"), [r.cpu.return_value])
        d.model.predict.assert_called_once_with("batch", device="mps", half=False)

    def test_fallback_replays_full_batch(self):
        d, backend = self.detector("arm64")
        d.model.predict.side_effect = RuntimeError("unsupported")
        batch = [object(), object()]
        with patch.dict(sys.modules, ultralytics=backend):
            d._predict(batch, batch=2)
        d.model.predict.assert_called_once_with(batch, device="cpu", batch=2)
        self.assertFalse(d._mps)

    def test_intel_and_missing_gpu(self):
        for arch, available in [("x86_64", True), ("arm64", False)]:
            d, _ = self.detector(arch, available)
            self.assertFalse(d._mps)
