# 运行环境与依赖

[流水线](../README.md) · [Windows 学生版](../../client/windows/README.md) · [Mac 学生版](../../client/macos/README.md)

学生版通过客户端准备组件。本目录主要面向自行搭建环境、复现历史实验和维护构建机的开发者。请先选择要测试的路径，再安装相关依赖。

| 工作 | 需要准备 | 如何判断可用 |
| --- | --- | --- |
| 读取录像 | FFmpeg、FFprobe 与可解码的媒体 | 能读出时长、视频流和音轨 |
| 采集板书与插图 | Python 图像处理依赖、检测模型、设备后端 | 短样本能写出板面图片和清单 |
| Windows 本地转写 | 可用的 CUDA 环境、Qwen3-ASR 及对齐模型 | 能输出有时间范围的中文分段 |
| 云端转写 | 音频工具、可达的转写服务 | 任务完成并返回分段，不能只验证请求已提交 |
| 识别、写稿和审校 | 配置好的模型接口，视觉请求需要图像输入能力 | 每个环节分别有成功响应和用量记录 |
| 本地排版 | Tectonic、中文字体、宏包缓存 | 含中文、数学式和插图的样稿能编译 |

## 检查开发机

在仓库根目录确认实际可执行文件。桌面运行时可能使用打包解释器，因此终端检查只能说明当前命令行环境。

```sh
python -c "import sys; print(sys.executable, sys.version)"
ffmpeg -version
ffprobe -version
tectonic --version
```

Windows 源码安装入口见[平台说明](../../client/windows/README.md)。macOS 轻量版有自己的组件清单和解释器。Linux 或兼容环境可查看 [模型准备说明](MODELS.md)，核对脚本使用的路径、缓存和下载源后再执行下列检查。

```sh
python steps/00_env/test_env.py
bash steps/00_env/download_models.sh --check
```

[download_models.sh](download_models.sh) 去掉 `--check` 会尝试下载资源。[ms_to_hf_cache.sh](ms_to_hf_cache.sh) 用于已有缓存的转换，运行前请明确源目录和目标目录。历史环境检查可能包含当前路径用不到的模型，不能用于判定学生版是否可启动。

## 配置原则

用 [config_center.py](../config_center.py) 和调用模块核对配置来源。自建接口先参考 [OCR 配置示例](../03_ocr/api_config.example.json)，只把真实配置放在受控的本机环境。不同进程可能使用不同解释器或接口，遇到导入失败和鉴权失败时分别核对。不要在日志里打印整个环境变量表。
