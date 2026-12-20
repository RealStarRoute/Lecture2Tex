"""无 CUDA 时的可选 FP32 粗扫后端。只替换人像检测的前向计算。"""
from __future__ import annotations

import copy
import os
import threading
import warnings
from concurrent.futures import ThreadPoolExecutor

import cv2
import numpy as np


class CpuScan:
    def __init__(self, det, shape, workers):
        import torch
        os.environ.setdefault("OPENVINO_TELEMETRY_OPTOUT", "1")
        import openvino as ov

        class Forward(torch.nn.Module):
            def __init__(self, model):
                super().__init__()
                self.model = model

            def forward(self, x):
                return self.model(x)[0]

        pred = det.model.predictor
        if pred is None or pred.device.type != "cpu":
            raise ValueError("需要已校准的 CPU 检测器")
        self.pred = pred
        self.person = det.classes.index("person")
        self.local = threading.local()
        self.threads = torch.get_num_threads()
        # 避免为每个解码线程复制完整网络。按逻辑核的一半配置单线程请求，
        # 余下资源用于解码和图像处理。两路合计最多约两轮在途帧。
        self.size = max(1, min(16, (os.cpu_count() or 2) // 2))
        self.depth = max(2, (2 * self.size + workers - 1) // workers)
        with torch.inference_mode():
            sample = pred.preprocess([np.zeros(shape, np.uint8)]).contiguous()
            module = Forward(pred.model.backend.model).eval()
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", torch.jit.TracerWarning)
                traced = torch.jit.trace(module, sample, check_trace=False, strict=False)
                network = ov.convert_model(traced, example_input=sample)
            network.reshape(list(sample.shape))
            self.model = ov.Core().compile_model(network, "CPU", {
                "INFERENCE_PRECISION_HINT": "f32",
                "INFERENCE_NUM_THREADS": self.size,
                "NUM_STREAMS": self.size,
            })
        self.pool = ThreadPoolExecutor(max_workers=self.size, initializer=torch.set_num_threads, initargs=(1,))

    def _infer(self, image):
        import torch
        if not hasattr(self.local, "request"):
            self.local.request = self.model.create_infer_request()
            self.local.pred = copy.copy(self.pred)
        pred = self.local.pred
        with torch.inference_mode():
            # 保留原输入缩放、补边、类别、置信度、NMS 和掩码生成。
            pred.batch = (["frame"], None, None)
            x = pred.preprocess([image])
            outputs = self.local.request.infer(x.numpy(), share_inputs=True)
            y = [torch.from_numpy(a) for a in outputs.values()]
            result, = pred.postprocess(y, x, [image])
            h, w = image.shape[:2]
            if result.masks is None:
                return np.zeros((h, w), bool)
            idx = result.boxes.cls.numpy() == self.person
            if not idx.any():
                return np.zeros((h, w), bool)
            mask = (result.masks.data.numpy()[idx] > 0.5).any(axis=0)
            return cv2.resize(mask.view(np.uint8), (w, h), interpolation=cv2.INTER_NEAREST) > 0

    def submit(self, image):
        return self.pool.submit(self._infer, image)

    def close(self):
        import torch
        self.pool.shutdown(wait=True)
        torch.set_num_threads(self.threads)
