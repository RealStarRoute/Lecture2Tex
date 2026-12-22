# 记学 Mac 版 0.1.0 内测说明

当前 0.2.0 轻量版的热更新与部署见 [ONLINE.md](ONLINE.md)。以下是 0.1.0 底包和开发工具说明。

## 通用轻量版

向学生发送一个 `记学.zip` 即可，内含同时支持 Apple 芯片和 Intel 的 `记学.app`。需要 macOS 14 或更高版本。请在 Mac 上解压，退出已打开的旧版，再将应用拖到「应用程序」中双击打开。此包仅有临时签名，尚未做 Developer ID 签名及 Apple 公证，首次启动可能被系统拦截。已完成 WSL 端安装器验证，下面完整版的 macOS 验收记录只适用于当时的两个完整版。

打开工作台和阅读本地讲义无需下载制稿组件。请在首次处理视频时保持校园网和互联网可用，预留至少 4 GB 空间，另需留出视频及中间文件空间。任务会显示下载进度，准备好后继续处理当前视频。仅语音模式跳过视觉模型，以后首次选择完整模式会补装。教学网视频封装和 PDF 重新排版会按需获取对应工具。

| 首次生成时的下载量 | Apple 芯片 | Intel |
| --- | ---: | ---: |
| 仅语音讲义 | 约 166 MB | 约 205 MB |
| 完整讲义 | 约 695 MB | 约 832 MB |

组件存放在 `~/Library/Application Support/记学/组件` 下，按芯片和版本隔离。再次提交可继续下载，来源不支持分片时会从头重取该文件。下载校验通过后分组安装，应用目录保持只读。下载来源包括校内学生入口、GitHub 和 PyPI。校内脚本只取与本次发布一致的文件，若指定版本已下线，会改用内置的同版压缩备份。校内模型只取六项视觉权重，排版资源按文件摘要复用同版本宏包，不安装 Windows 程序。

### 维护者构建通用运行环境

先按下文准备两种架构的 Python、桌面依赖缓存和编译工具。`build_universal.prepare` 用 uv 离线安装，生成双架构启动器及解释器。输出仍需组装为应用、签名并在 macOS 上验收。

```bash
source ~/ChallengeCup/env.sh
cd ~/ChallengeCup/Lecture2Tex
base="$HOME/ChallengeCup/_scratch/jixue-mac"
export PATH="$base/builder/ziglang:$HOME/ChallengeCup/venv/bin:$PATH"
export UV_DEFAULT_INDEX=https://pypi.org/simple
out=$(mktemp -d "$base/universal.XXXXXXXX")
"$PY" -c 'from client.macos.build_universal import prepare; from pathlib import Path; import sys; prepare(*map(Path, sys.argv[1:]))' "$out" "$base/downloads"
```

调整制稿依赖后执行 `"$PY" client/macos/lock_wheels.py` 生成并审阅双架构版本清单。轻量版的 `--self-test` 只检查桌面环境和内置备份，不会触发首次安装。日常 main 推送沿用独立热更新流程，无需重新分发运行环境。

## 分架构完整版

面向 macOS 14 及以上。此版从 WSL 交叉构建。Apple 芯片和 Intel 两个安装包均已在 [GitHub Actions 的 macOS 15.8.3 环境](https://github.com/RealStarRoute/Lecture2Tex/actions/runs/50609159714) 通过启动、工作台、仅语音和完整讲义测试。上述测试使用合成视频和模拟的云端响应。另一次[真实校内服务联测](https://github.com/RealStarRoute/Lecture2Tex/actions/runs/50611181505)中，两个版本均取回了写稿结果，随后因内容评审接口返回 HTTP 429 而停止，未生成 PDF。Finder 首次启动还需单独验收。安装包内含 Python、系统窗口所需的 PyObjC 和 pywebview、FFmpeg、FFprobe、Tectonic、中文排版资源及六个视觉模型文件。

### 选择安装包

打开苹果菜单中的“关于本机”。根据芯片或处理器名称，只安装对应的一份。

| 本机信息 | 压缩包 | 解压后约占用 |
| --- | --- | --- |
| Apple M 系列 | `Jixue-macOS-arm64.zip` | 1.43 GB |
| Intel | `Jixue-macOS-x86_64.zip` | 1.92 GB |

1. 在 Mac 上解压 ZIP，将 `记学.app` 拖入“应用程序”。两个版本使用同一个应用名称。
2. 本轮只做了 ad hoc 临时签名，没有 Developer ID 签名或 Apple 公证。系统可能拦截启动。先确认来源和 SHA-256，遇到安全提示请参考 [Apple 关于未知开发者 App 的说明](https://support.apple.com/zh-cn/guide/mac-help/mh40616/mac)。请勿关闭系统安全保护。
3. 启动后默认进入“视频加工”。拖入一段有权处理的课程视频，填写课程名，选择“完整讲义 PDF”或“仅语音讲义 PDF”，点击生成。生成前请确认能访问校内记学服务，生成期间保持客户端打开。
4. “学习”菜单可进入北大教学网、课程讲义和联动阅读器，也可以打开文件夹或临时切换讲义库。

## 哪些内容会离开 Mac

完整模式在本机用 CPU 采集板书、提取插图，音频交给在线转写服务，板书截图、插图、转写与讲义文本按步骤交给团队服务识别、写稿和校验。仅语音模式跳过板书和插图。两种模式都在本机编译 PDF，需要联网才能生成新讲义。视频原文件不会随写稿请求上传。

已匹配教学网课堂实录的成稿沿用学生版自动同步功能。仅处理允许发送给上述服务及共享的资料。已下载的讲义和兼容视频可以在本机阅读。Mac 版保留 WebKit 会话，不提供记住教学网密码的选项。

## 文件与诊断

| 内容 | 默认位置 |
| --- | --- |
| 课程视频、讲义、阅读进度 | `~/记学/课程资料` |
| 导出 PDF | `~/记学/导出讲义` |
| 设置、队列、网关状态、排版缓存与服务日志 | `~/Library/Application Support/记学` |
| 窗口启动日志 | `~/Library/Logs/记学/startup.log` |

在教学网设置中可以更改资料和导出目录。重启后生效，旧文件保留原位。更换应用包前先退出记学，保留上述用户目录。

## Mac 实机验收

在终端运行以下命令。第一行检查应用签名结构，第二行加载 WKWebView 并用合成数据在 CPU 上运行视觉模型和视频制稿自检。自检模拟在线服务，不使用真实课程或在线额度。

```bash
codesign --verify --deep --strict --verbose=2 "/Applications/记学.app"
"/Applications/记学.app/Contents/MacOS/Jixue" --self-test
```

自检后仍需在两种 Mac 上分别确认 Finder 启动、教学网登录与云讲义拉取、校内网络下短视频完整和仅语音生成、PDF 导出、时间戳联动及重启后进度恢复。若自检失败，保留终端输出与启动日志，分享前去掉个人路径、会话和课程信息。

## 维护者构建

在项目现有 WSL Ubuntu x86_64 工作副本运行。构建使用 Python 3.11、PyMuPDF、Git、uv、Zig 0.13.0 和已就位的视觉权重。运行库版本见 [requirements.txt](requirements.txt)，二进制来源和摘要见 [sources.json](sources.json)。桌面使用 [pywebview 的 Cocoa 后端](https://pywebview.flowrl.com/guide/installation.html)。两种架构都走纯 Python 编排器和 CPU 视觉模型。保持 pywebview 版本与 `desktop.install_script` 里的 WKWebView 访问方式一致。

```bash
source ~/ChallengeCup/env.sh
cd ~/ChallengeCup/Lecture2Tex
export PATH="$HOME/ChallengeCup/venv/bin:$PATH"
base="$HOME/ChallengeCup/_scratch/jixue-mac"
mkdir -p "$base/warm" "$base/release"
uv pip install --target "$base/builder" --only-binary :all: ziglang==0.13.0
export PATH="$base/builder/ziglang:$PATH"
export TECTONIC_CACHE_DIR="$base/extra-tex"
mkdir -p "$TECTONIC_CACHE_DIR"
cp -an "$HOME/.cache/Tectonic/." "$TECTONIC_CACHE_DIR/"
for src in steps/07_tex_to_pdf/warm_cache.tex client/macos/extra.tex; do
    "$HOME/bin/tectonic" --outdir "$base/warm" "$src" || exit 1
    "$HOME/bin/tectonic" --only-cached --outdir "$base/warm" "$src" || exit 1
done
for arch in arm64 x86_64; do
    "$PY" client/macos/build.py --arch "$arch" --out "$base/release" \
        --cache "$base/downloads" --tex-cache "$TECTONIC_CACHE_DIR" || exit 1
    "$PY" client/macos/verify.py --arch "$arch" "$base/release/Jixue-macOS-$arch.zip" || exit 1
done
(cd "$base/release" && sha256sum Jixue-macOS-*.zip > SHA256SUMS.txt)
```

构建从当前工作树按清单读取代码，包含这些文件的未提交修改。不会推送 Git、部署网关或发布更新。构建缓存使用 Tectonic 0.15.0 默认 v33 宏包集，预热可联网下载缺失的排版资源。启动时只把宏包与索引复制到用户可写目录，由本机生成格式文件。修改版本时检查 `Info.plist` 版本号、模型摘要和运行库，重新执行两种架构验收。正式分发前需完成 [Developer ID 签名与公证](https://developer.apple.com/documentation/security/notarizing-macos-software-before-distribution) 及第三方组件、模型的分发条款核对。

## GitHub Actions 双架构验收

[macOS 验收工作流](../../.github/workflows/macos-acceptance.yml) 在 macOS 15 的 Apple 芯片和 Intel 执行器上分别测试交付 ZIP。只上传经过分发检查的安装包到本项目私有仓库的未发布草稿。不要上传课程数据、登录凭据或个人配置。

1. 记录草稿内两份 ZIP 的 GitHub 资源 ID，用本地 SHA-256 核对每份资源的摘要。
2. 准备以下 JSON。将示例数字和字符串换成真实资源 ID 和 64 位十六进制摘要。
3. 工作流已进入默认分支时，可手动运行并将 JSON 传给 `assets`。单独测试分支时，将 JSON 保存为 `client/macos/ci_assets.json`，随工作流和两个 `ci_*.py` 脚本一起推送到以 `ci/macos-acceptance-` 开头的新分支。无需合并或更改主分支。
4. 结束后核对运行记录与两份样例 PDF，删除临时草稿。再次运行时需要提供仍可访问的资源。样例 PDF 在 Actions 保留 3 天。

```json
{
  "arm64": {"id": 1, "sha256": "Apple 芯片版摘要"},
  "x86_64": {"id": 2, "sha256": "Intel 版摘要"}
}
```

下载步骤使用本次作业的短期 GitHub 令牌。读取未发布草稿需要仓库写权限。令牌仅传给下载命令，客户端不接收 GitHub 凭据。只有在信任安装包、分支及测试代码时运行。

- 签名检查使用 `codesign --verify --deep --strict`，在运行前后各执行一次。
- `ci_launch.py` 从解压目录运行原始启动器，确认本地服务、任务进程和在屏窗口。第二次用包内 Python 检查 WKWebView 里的实际工作台、生成按钮及桌面方法调用。
- 原包 `--self-test` 执行六个视觉权重的 CPU 推理和仅语音模式。完整模式由 `ci_generation.py` 合成 12 秒课件视频，调用客户端的 `pipeline.run_notes`，核对课件页、两轮 OCR、公式、字幕时间、评审、PDF 路径及中文正文。
- 测试在 HTTP 层提供固定响应，覆盖客户端对网关请求和返回值的处理。它不检验真实模型的识别与写作质量、校园网连通性、教学网登录或带下载隔离属性的 Finder 首次启动。

## 本地回归

```bash
source ~/ChallengeCup/env.sh
cd ~/ChallengeCup/Lecture2Tex
"$PY" -m unittest discover -s client/tests -p 'test_macos*.py'
"$PY" client/macos/smoke_vision.py
"$PY" client/macos/smoke_pipeline.py
```

Node.js 可用时额外检查工作台两种模式的交互。WSL 单元测试在临时主目录启动真实 Server 和 Worker，模拟 Cocoa 窗口。视觉自检验证 YOLOE、MobileCLIP 和四个插图模型的 CPU 前向计算。制稿自检使用 FFmpeg 合成短视频、固定的转写与写稿评审响应以及本地 Tectonic，检查字幕、内容校验、中文正文和 PDF 页数。
