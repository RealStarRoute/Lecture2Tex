> 📌 **状态说明**：本文是**参考存档**，**不作为当前施工依据**。
> 当前权威任务清单是 `方案-挑战杯版.md` §5（12 项路线图）。
> 与第 1 项「融帧截图算法重构（板书书写完成检测、自动追踪黑板）」相关，仅供思路参考。


[YOLO 系列介绍 - PyImageSearch](https://pyimagesearch.com/2022/04/04/introduction-to-the-yolo-family/)

### 📘 LearnOpenCV 教程

**YOLOE Tutorial: Real-Time Open-Vocabulary Object Detection**
🔗 https://learnopencv.com/yoloe-tutorial-real-time-open-vocabulary-detection/

这篇教程完整覆盖了 YOLOE-26 的架构原理、基准测试，以及在图像和视频上运行检测与分割的动手实现。文中演示了文本提示、视觉提示和无提示三种模式，并展示了如何在不修改代码的情况下，在 YOLOE-26、YOLOE-11 和 YOLOE-v8 骨干网络之间灵活切换。

### 📗 PyImageSearch 教程（共两篇，属于同一系列）

**第 1 篇：YOLO26 Open-Vocabulary Object Detection with YOLOE-26**
🔗 https://pyimagesearch.com/2026/08/24/yolo26-open-vocabulary-object-detection-with-yoloe-26/

这是该系列的第一课，重点建立概念模型：解释开放词汇检测的含义、YOLOE 为 YOLO 家族引入了什么，以及 YOLOE-26 如何将这些思想扩展到 YOLO26 世代。同时演示了文本提示、视觉提示和无提示推理的基本用法。

**第 2 篇：Train YOLO26 on a Custom Dataset with YOLOE-26 Auto-Labeling**
🔗 https://pyimagesearch.com/2026/08/31/train-yolo26-on-a-custom-dataset-with-yoloe-26-auto-labeling/

这是系列的第二课，聚焦实战工作流：如何利用 YOLOE-26 的**视觉提示**来自动标注自定义数据集，然后清洗伪标签、导出标准 YOLO 格式，并微调一个更小的封闭集 YOLO26 检测器用于最终部署。

### 3.5 黑板检测模型（YOLOE-26）

本项目用 **YOLOE-26**（Ultralytics 的开放词汇实例分割模型）检测黑板，**零样本可用，不用训练**。

```python
from ultralytics import YOLOE
model = YOLOE("yoloe-26s-seg.pt")
model.set_classes(["blackboard", "whiteboard", "projection screen", "person"])
results = model.predict("test_frame.jpg")
results[0].show()
```

首次调用 `set_classes()` 会**自动下载文本编码器 `mobileclip2:b`**——
这一步走 HuggingFace，**所以务必先设好镜像**（§6），否则会卡住。

> 📖 **详细用法、模型选型、微调与遮挡增强见 `黑板与幻灯片识别方案.md` §2。**
>
> ⚠️ **许可**：Ultralytics 代码与权重是 **AGPL-3.0**。
> 挑战杯属非商用学术竞赛，可自由使用；商用需注意开源义务。