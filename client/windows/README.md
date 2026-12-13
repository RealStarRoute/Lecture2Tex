# 记学 Windows x64 离线安装包

在已经验收的 Windows 机器上，使用含 Python 3.11 的共享环境构建。构建机还需 Git、.NET Framework 4.8、完成过中文讲义编译的 Tectonic 缓存以及项目视觉模型。默认输入是 D 盘的共享环境和 Hugging Face 缓存，可用 --venv 和 --hf 指定。

```powershell
python client/windows/build.py D:\CS230\Jixue-release
```

只修改客户端或安装器时，在可信构建目录复用同一批已验证的 runtime.zip 和 models.zip，追加 --app-only。构建器会重新计算所有包的 SHA-256 并嵌入安装器。发布前在一个新目录测试。

```powershell
Set-Location D:\CS230\Jixue-release
& '.\记学安装.exe' --install 'D:\Jixue Test' | Out-Null
& '.\记学安装.exe' --verify 'D:\Jixue Test' | Out-Null
```

--install 不启动界面、不写桌面快捷方式，进度写到目标路径旁的 .log 文件。--verify 复查已有安装的运行环境。两种命令成功返回 0。失败时看目标目录或临时目录中的 install.log。安装器不覆盖已有目录。不要把自检失败的临时目录分发给用户。

## 学生端

把记学安装.exe、app.zip、runtime.zip、models.zip 放在同一文件夹，双击记学安装.exe。安装路径请使用英文字符，允许空格。安装盘和存放包的磁盘均应支持大文件。默认优先使用可用空间最大的固定磁盘。安装后从桌面或安装目录的记学.exe 启动。安装无需联网，登录教学网、云端同步和调用团队模型仍需要网络。课程保存在安装目录下的 data 中，迁移或卸载前先备份。

本版面向具有 NVIDIA CUDA 显卡的 Windows x64 用户。建议 8 GB 及以上显存，低显存设备会降低 ASR 批量。需要适配 CUDA 12.8 的驱动、WebView2 和 .NET Framework 4.8。未配置 CPU 或云端 ASR 替代方案。安装校验不能替代在目标硬件上跑完整课程。

分发可执行文件时应通过可信渠道提供安装器哈希。压缩包校验不能验证安装器本身。正式对外发布前需检查所附模型、CUDA、FFmpeg、Python 包等第三方组件的再分发条款。


## 单文件学生版

需要先有上面验证过的离线包。运行以下命令，产物中只把记学.exe 发给同学。

```powershell
python client/windows/build_online.py D:\CS230\Jixue-release D:\CS230\Jixue-online
```

构建器取离线包的文件清单和 Python 运行库，生成内嵌的基础桌面环境、程序和 SHA-256 清单。若只改程序，可加 --app-only，沿用已校验的 desktop.zip 和 assets.json。修改依赖版本时应为新版本分配新的服务路径，避免覆盖旧版本的依赖。

HTTPS 入口按 /jixue-assets/v1/ 下的四个准确文件名提供 GET 和 Range 分片下载。runtime.zip 与 models.zip 来自离线包目录，media.zip 与 tex.zip 来自单文件构建目录。上传后核对 assets.json 中的长度与 SHA-256 再发布。入口不需要用户密钥，也不提供目录列表。不要把课程、配置或设备凭证放进此目录。

双击记学.exe，首次展开基础客户端到可用空间较多的本地 NTFS 盘，路径记录在 %LOCALAPPDATA%\Jixue\install-v1.txt。以后仍从同一 EXE 启动。基础阅读无需 CUDA。视频封装和 PDF 排版按需获取独立工具。首次生成或本地转写会检测显卡、显存与驱动，使用同一套 CUDA 12.8 运行库和语音、视觉模型，按显存选择转写批量。没有受支持显卡时跳过大包下载，保留阅读。建议预留至少 26 GB，另需课程视频和产物空间。下载使用入口证书验证和分片续传，重新提交任务可复用下载进度。首次自检日志位于安装目录的 .packages\verify.log。

### 学生版存储位置

默认选择可写、空闲空间较大的 NTFS 磁盘。以 D 盘为例，程序目录为 `D:\Jixue\runtime`，视频和云端讲义在 `D:\记学\课程资料`，手动导出的 PDF 在 `D:\记学\导出讲义`。多账户占用时使用数字后缀。

升级前退出旧客户端。首次启动会在原盘迁移安装目录和原有 data，不合并冲突目录。课程和导出目录可从教学网右上角设置中打开、更改或恢复默认。更改后重启生效，原有文件不会自动移动。请使用专用文件夹。
