# Windows 学生版

[下载记学](http://59.110.126.113/#download) · [使用指南](../README.md) · [源码环境](../../steps/00_env/README.md)

## 安装和更新

使用 64 位 Windows，在可写位置运行 `记学.exe`。桌面窗口依赖 Microsoft Edge WebView2 Runtime。学生版自带基础运行环境，可以先登录和阅读讲义，无需单独安装 Python、CUDA 工具包或 WSL。

启动器会选择有空间且可写的目录，记录安装位置。课程资料和导出副本保存在独立目录，移动 EXE 不会自动搬走视频和讲义。需要改位置时请从客户端设置选择新目录，并先备份已有文件。

每次启动会检查热更新。发现新版后下载、校验和应用程序包，随后自动重启。新窗口加载且本机服务正常后才确认更新。未完成启动确认时，引导程序可以恢复之前的版本。断网时可以继续用已安装的版本，在线功能需要恢复网络。

## 首次生成会安装什么

| 需求 | 组件与处理方式 |
| --- | --- |
| 下载或解析视频 | 按需准备 FFmpeg、FFprobe 等媒体工具 |
| 板书和幻灯片 | 视觉模型、推理运行库。CPU 路径可使用额外的 OpenVINO 加速组件 |
| 符合 GPU 条件 | CUDA 运行库和本地 Qwen3-ASR 模型 |
| 没有合适的 NVIDIA 环境 | CPU 处理画面，提取音轨交给 Filetrans |
| 排版与重新编译 | Tectonic 和中文排版资源 |

当前 [设备检测](../app/ondemand.py) 检查驱动主版本、计算能力和显存预算。选择本地语音路径要求驱动主版本至少 570、计算能力至少 8.0、估算显存预算至少 5500 MiB。其他进程占用显存时，检测结果可能变化。下载量以组件清单和本机缺少的项目为准，另需预留解压、录像和中间文件空间。

## 常见故障

- **没有检测到 GPU**。先看任务是否已选择 CPU 和云端语音。只为阅读已有 PDF 无需安装显卡驱动。
- **拒绝访问某个 EXE**。退出占用该文件的任务和旧客户端，检查当前用户对运行目录的权限以及系统安全提示。不要通过关闭防护或长期以管理员身份运行来处理。
- **更新后找不到课程**。确认设置中的课程目录是否仍指向原库。不要把运行目录选作课程库。
- **任务中断**。保留原讲次目录和组件缓存，从原任务继续，优先检查 [按阶段定位日志](../../steps/README.md)。

## 开发和打包

从仓库开发时，在 Windows PowerShell 中使用以下入口。源码安装器和学生 EXE 有不同的依赖要求。完整开发环境应先核对显卡、Python 和磁盘条件。

```powershell
.\client\setup_client.bat --check
.\client\setup_client.bat
.\client\Lecture2TeX.bat
```

`--client-only` 仅安装桌面依赖。用 `.\client\Lecture2TeX.bat --vault D:\JixueLab\courses` 可以让开发客户端指向独立资料库。开发者配置的 WSL 兼容路径与学生版原生启动路径分开。

| 文件 | 用途 |
| --- | --- |
| [Online.cs](Online.cs) · [online_start.py](online_start.py) | 单文件引导、目录选择、配置运行环境 |
| [update_boot.py](update_boot.py) · [updater.py](../app/updater.py) | 应用热更新、重启和恢复 |
| [build.py](build.py) · [build_online.py](build_online.py) | 准备离线运行资源，组装轻量版 |
| [build_cpu.py](build_cpu.py) · [build_board_cpu.py](build_board_cpu.py) | 准备无 CUDA 机器使用的组件 |
| [ci_package.py](ci_package.py) · [build_update.py](build_update.py) | 生成 CI 制品与更新包 |
| [verify.py](verify.py) | 检查打包环境、媒体工具、中文排版和模型依赖 |

构建机已备好运行环境和模型时，可在仓库根目录使用两个全新的输出目录。

```powershell
python client/windows/build.py D:\JixueBuild\offline
python client/windows/build_online.py D:\JixueBuild\offline D:\JixueBuild\online
```

日常代码更新按[学生版发布流程](../../deploy/student_release.md)使用 CI 制品。不要从个人运行目录收集文件。新依赖须先验证资源地址、长度和哈希，再发布引用它们的版本。验收应覆盖旧版升级、首次安装、无显卡、已有课程库和离线启动。
