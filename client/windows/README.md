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

### 无显卡整板采集加速

Windows x64 的 CPU 生成路径按需加载独立组件。学生端只从现有 HTTPS 入口获取组件，使用清单中的长度和 SHA-256 校验。未安装组件、设备不支持或模型转换失败时沿用 PyTorch。只在粗扫阶段使用 OpenVINO CPU FP32，校准和精修仍用原模型。排查兼容性时可设置环境变量 `BOARDSCAN_OPENVINO=0`。

发布前在 Windows 准备与 `build_board_cpu.py` 固定摘要匹配的两个 wheel。组件与讲义和模型分开存放，构建只需执行一次。

```powershell
python -m pip download --only-binary=:all: --no-deps --platform win_amd64 --python-version 3.11 --dest $wheels openvino==2025.4.0 openvino-telemetry==2026.5.1
python client/windows/build_board_cpu.py $wheels $out
```

将生成的 `board_cpu_2025_4.zip` 在入口机配置为 `/jixue-assets/v1/board_cpu_2025_4.zip`，与 cpu.zip 一样支持 HTTPS Range 下载。校验构建输出与 `client/windows/release_assets.json` 一致，再发布学生版。未部署该文件时，新版仍可走原有 CPU 路径。升级组件请使用新名称，保留旧版可用的文件。

## 学生版热更新发布

单文件旧版没有检查更新的入口。首次升级时，退出旧程序，再打开带更新引导器的新版记学.exe。不要混用两个启动器，旧启动器可能重新展开旧文件。新版沿用原安装记录和课程目录。之后再次打开新版，客户端会通过内置证书访问校内入口，查询版本并下载更新。没有发布或连接不上时仍可使用已装版本。

### 角色与网络

- 发布者向 Hub 管理端上传版本包。讲义自动上传开关与软件更新互相独立。
- 学生访问校内 HTTPS 入口。入口机运行反向代理，通过隧道连接网关服务，网关再向 Hub 读取清单与包。不能给学生分发管理员凭据，也不能把只读入口当作上传地址。
- 打包电脑上传后可以关机。要随时下载，入口、隧道、网关和 Hub 均需在线。发布执行器仅在执行发布时需要在线。

### 从已提交版本生成更新包

在仓库根目录执行。示例使用本项目 WSL 环境，脚本要求 Python 3.11、Git、requests 和 PyMuPDF。正式包使用 `release_assets.json` 的七项资源清单。`assets-v1.json` 保留旧版四项配置，用于兼容历史版本。更换组件时须验证相应下载资源并单独设计兼容升级。

```bash
source ~/ChallengeCup/env.sh
cd ~/ChallengeCup/Lecture2Tex
version=$(TZ=Asia/Shanghai date +%Y.%m.%d.%H%M).$(date +%s)
out="$HOME/ChallengeCup/_scratch/releases/$version"
"$PY" client/windows/build_update.py --ref HEAD --version "$version" \
  --assets client/windows/release_assets.json --out "$out/client.zip"
"$PY" client/windows/check_update.py "$out/client.zip"
```

构建从指定 Git 提交读取文件，不打入工作区未提交改动。本地验收在随机回环端口启动临时 Hub 和网关，测试上传、下载、逐文件安装、导入、模拟启动确认和回滚。测试不启动 Windows 窗口，也不访问生产服务器。

### 需要首次升级的用户

只有引导器或基础运行环境改变时才重新分发 EXE。Linux 可用 Mono 的 mcs 和 mono，传入已验收的 desktop.zip 与上一步的 client.zip。脚本核对固定桌面资源的 SHA-256，并在临时目录运行 EXE 的 --prepare 验证解包。可通过 monodis --mresources 在空目录取出可信旧版单文件 EXE 中名为 desktop 的原始 ZIP。不要从用户运行目录打包。

```bash
bash client/windows/build_launcher.sh "$desktop_zip" "$out/client.zip" "$out/记学.exe"
```

### 正式发布

须确认目标为正确的生产 Hub。先在发布进程中设置 LECTURE_HUB_URL 和 HUB_ADMIN_TOKEN，使用可信 HTTPS 或已认证隧道的本机回环地址。不要把管理令牌写入仓库、工单、命令行参数或学生端。发布者所在网络须可访问校内入口才能执行双端验证。

```bash
gateway=$("$PY" -c 'from client.app.config import STUDENT_GATEWAY; print(STUDENT_GATEWAY)')
"$PY" client/windows/publish_update.py --zip "$out/client.zip" --public-base "$gateway"
```

CLI 从包内读取版本，拒绝平级或旧版。Hub 接受上传时即改变当前分发版本。如果后续回读失败，请先检查 Hub 和校内入口的清单及 SHA-256，不能假定上传失败。客户端启动失败会恢复上一版并跳过此次失败的版本号。服务端需要恢复旧代码时，从已验证的旧提交打一个更高版本重新发布。

### GitHub Actions

主分支推送通过 CI 后，工作流构建 `student-提交哈希` 制品并在临时 Hub 验收。校园网发布机每五分钟轮询，详见[学生版发布说明](../../deploy/student_release.md)。普通 PR 不发布。

另可选配自托管执行器，默认关闭。它使用同一份已验收的 client.zip，制品名为 `jixue-client`。

1. 在受控环境中准备专用 Linux 执行器，设置标签 jixue-release，安装 Python 3.11 和 requests，配置到管理端和学生入口的网络。限制该执行器只能运行可信的发布工作流。
2. 创建 jixue-production 环境，仅允许受保护的 main 分支发布。用环境 Secrets 设置 LECTURE_HUB_URL 与 HUB_ADMIN_TOKEN，按团队需要启用人工审批。
3. 在 Actions 的 CI 工作流手动选择 main，勾选 publish 可进行单次正式发布。工作流核对版本、产物哈希、当前 main 以及学生入口，再上传并从两端回读。
4. 仅在自托管执行器已经就绪、计划由它接管发布时才设置 `JIXUE_AUTO_PUBLISH=true`。若执行器离线，待执行的任务会阻止整次 CI 完成。删除此变量只会关闭自托管自动发布，校园网轮询任务独立运行。
