# Lecture2TeX Windows 客户端

解压到可写的 Windows 目录，用普通用户运行 setup_client.bat，然后打开 Lecture2TeX.bat。先安装 Python 3.12 或 3.13，以及系统的 Microsoft Edge WebView2 Runtime。安装脚本把 Python 依赖放到当前用户的 LOCALAPPDATA。需要在 Windows 本机生成完整讲义的附加总结时，可运行 setup_client.bat --audio 安装转写依赖。

工作台、学习功能和本地任务服务都由桌面启动器统一启动。

工作台的「本地讲义」支持打开已有讲义库，也可关联本机 PDF 和配套视频。关联只记录路径，移除关联时保留原文件。通过「切换讲义库」可另开窗口，也可以用 Lecture2TeX.bat --vault 目录 从命令行指定。续播位置、书签和笔记写入当前库的 .lecture2tex 目录。

仓库内的任务视频、讲次目录和本地关联使用以仓库根目录为基准的相对路径，例如 `data/世界电影史/1/1.ts`。旧版绝对路径仍可读取，仓库外的文件保留其实际位置。

「仅语音讲义 PDF」与「完整讲义 PDF」共用主流水线。仅语音模式按 0 块板处理，直接使用语音生成讲义 PDF、TeX、转写和字幕。填入课程名称或使用已有课程视频时，成稿会出现在对应讲次；同一讲的完整讲义和仅语音讲义可以分别打开。考点提取需要 Poppler 的 pdftotext 和 pdftoppm。Windows 提取工具缺失中文字符映射时，会尝试使用 WSL 中的 Poppler。已生成的讲义和视频可以离线阅读。

便携包提供阅读和考点导入。两种讲义模式都需要完整仓库。Windows 客户端通过 WSL 运行讲义流水线，依赖和本地模型须在对应的 WSL 环境中就绪。完整讲义优先使用现有流水线 API 配置，其次使用客户端设置中保存的 API 地址、模型和密钥。板书识别需要所选模型支持图片输入。从 Windows 盘上的仓库启动时，默认使用系统默认的 WSL 发行版，可用 `LECTURE_PIPELINE_WSL_DISTRO` 指定。维护者可运行 python client/build_package.py 输出路径 生成 ZIP；课程数据、配置和密钥不会打包。更新时解压新版本并继续使用原讲义库目录。

服务器部署和旧版运行数据迁移见 [服务说明](SERVICE.md)。
