# 记学桌面客户端

Mac 版支持 Apple 芯片与 Intel，使用说明、构建及实机验收见 [macOS 客户端](macos/README.md)。

## Windows 客户端

安装 64 位 Python 3.12（也可使用 3.13）及 Microsoft Edge WebView2 Runtime。在可写目录中用普通用户运行 `setup_client.bat`，检查通过后打开 `Lecture2TeX.bat`。更新已有安装时请先退出客户端。

- 在完整仓库中，默认安装 Windows 原生讲义环境，需可运行 CUDA 12.8 的 NVIDIA 显卡和驱动。首次安装会联网下载数 GB 的依赖和模型。脚本优先复用已有的 `D:\venvs\scinote` 和 `D:\venvs\asr`，缺失时在当前用户的 `venvs` 下创建对应环境。主流水线和语音转写分别安装匹配的 PyTorch 组件。自定义时请在安装和启动时都设置 `L2T_PYTHON` 与 `ASR_PY`，指向各自虚拟环境的 `Scripts\python.exe`。
- 安装器检查并补充 CLIP、视觉权重、Qwen3-ASR、强制对齐模型、FFmpeg、FFprobe 和 Tectonic，并试编译中文 PDF。默认复用现有的 `D:\venvs\cache\huggingface`，也可用 `HF_HOME` 指定。若发现 Windows 无法读取的 WSL 模型链接，会尝试用本地模型文件的硬链接替换。下载中断可重新执行安装。
- `setup_client.bat --check` 只检查已有环境。安装器不配置 API 密钥，也不消耗模型 API 额度。首次生成前请在客户端确认服务地址和模型设置。
- 便携包或 `setup_client.bat --client-only` 只在 `%LOCALAPPDATA%\Lecture2TeX\venv` 安装桌面依赖，适合阅读已有讲义或使用已有 WSL 环境。

工作台、学习功能和本地任务服务都由桌面启动器统一启动。

工作台的「本地讲义」默认读取项目的讲义库。使用 `Lecture2TeX.bat --vault 目录` 可以从命令行指定讲义库。续播位置写入当前库的 `.lecture2tex` 目录。

仓库内的任务视频、讲次目录和本地关联使用以仓库根目录为基准的相对路径，例如 `data/世界电影史/1/1.ts`。旧版绝对路径仍可读取，仓库外的文件保留其实际位置。

教学网生成讲义时可选北大红、荧光黄或湖水蓝。三种配色使用同一份高密度讲义，保留题干、子问、知识点和推导。旧版的完整版偏好自动沿用原配色，已有文件保留。速查卡仍然单独生成。

「仅语音讲义 PDF」与「讲义 PDF」共用主流水线。仅语音模式按 0 块板处理，直接使用语音生成讲义 PDF、TeX、转写和字幕。填入课程名称或使用已有课程视频时，成稿会出现在对应讲次；同一讲的完整讲义和仅语音讲义可以分别打开。考点提取需要 Poppler 的 pdftotext 和 pdftoppm。Windows 提取工具缺失中文字符映射时，会尝试使用 WSL 中的 Poppler。已生成的讲义和视频可以离线阅读。

便携包提供阅读和考点导入。两种讲义模式都需要完整仓库。Windows 客户端优先使用原生流水线。要使用已配置好的 WSL 环境，可设置 `L2T_RUNTIME=wsl`。高密度讲义优先使用现有流水线 API 配置，其次使用客户端设置中保存的 API 地址、模型和密钥。板书识别需要所选模型支持图片输入。使用 WSL 时默认选择系统默认发行版，可用 `LECTURE_PIPELINE_WSL_DISTRO` 指定。维护者可运行 python client/build_package.py 输出路径 生成 ZIP；课程数据、配置和密钥不会打包。更新时解压新版本并继续使用原讲义库目录。

服务器部署和旧版运行数据迁移见 [服务说明](SERVICE.md)。
