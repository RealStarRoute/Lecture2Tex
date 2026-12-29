# 学生版发布

仅 main 的 push 在 CI 单测全部通过后生成 student-提交哈希 制品，保留 30 天。版本号取 GitHub 首次运行的北京时间和运行 ID。静态依赖见 client/windows/release_files.txt 和 release_assets.json。更新运行库时同步校验清单。

校园网内的 Windows 发布机每 5 分钟检查一次当前 main。使用 Git Credential Manager 的登录状态读取 Actions，校验制品并用本地固定桌面运行库编译 EXE。只向 Hub 发布 client.zip。发布后通过学生 HTTPS 入口回下载验证，再替换本机分发 EXE。运行库、启动器和学生数据不随热更新替换。启动器变更需要另行分发 EXE。

发布机须登录、联网，已配置可信 SSH 主机和非交互 sudo，具备 Python 3.10+、requests 和 .NET Framework x64 编译器。安装时在 PowerShell 执行

```powershell
./deploy/install_student_publisher.ps1 -HubSsh $sshAlias -Gateway $httpsOrigin -DesktopZip $runtimePath -OutputExe $exePath
```

计划任务 Jixue-Publish-Main 使用当前用户权限。%LOCALAPPDATA%\JixuePublisher 内的 release.log 记录阶段，published.json 记录已验证的版本和摘要。发布器独立安装，修改其代码须审查后重新安装。管理员令牌由 Hub 本机读取。仅允许可信人员合并到 main，并保护工作流文件。

离线期间跳过被后续提交取代的版本。失败保留旧版并在之后轮询重试。若上传已成功而回读失败，云端可能已经生效，下次核对同版本摘要后继续。制品过期后重新运行打包任务。需要暂停发布时禁用计划任务，修复后启用。回退代码使用 git revert 并推送新提交，禁止降级覆盖。

## Mac 自动签发

同一次 main 推送通过 CI 后，Windows 继续读取原有 student-提交哈希，Mac 读取单独的 student-mac-提交哈希。发布机核对提交、运行编号、制品摘要与固定的 20008 底包，在本机合成更新、签名、验签。GitHub 不保管私钥。两端各自轮询、回读和重试。Mac 资源发生变化才会递增版本。

### 首次接入

1. 原发布者和持有人核对 client/macos/teammate_pub.pem 公钥指纹。用 OpenSSL 导出 DER 后计算 SHA-256，应为 de138dd724dca6f3796c5ebf550f84718366998166f7f17e8448bc30fcd5dbd1。
2. 入口机保留按摘要命名的 20008 包。SSH 用户需可直接读写 Mac 目录，远端有 Python 3。学生 HTTPS 入口 /jixue-assets/v1/mac/ 需能读取摘要文件、latest.json 和 team.json。两份 JSON 禁止长期缓存。部署目录取入口机真实路径。给新发布人单独配置目录权限，无需转交旧私钥。
3. 原发布机安装下方任务，首次使用原密钥。也可由原发布者离线签发已审核的 20010，先上传按 SHA-256 命名的包并回读，再写入 team.json，最后原子替换 latest.json。清单需签入 team_key、base、commit 和 run。核对两份文件相同并通过原公钥验签。
4. 原发布机可继续自动签发。也可以停用其任务，改在有新密钥和入口机权限的发布机上安装。常驻一台即可。可信成员推送 main 会触发两端构建，请限制 main 和工作流写入权限。

旧版 0.2.0 每次都由只读应用包用原公钥验证 latest.json。保持这份清单为原签名的 20010。首次重启先独立确认 20010，之后重启由它使用原公钥或已授权的新公钥验证 team.json。两级独立记录试用、成功和失败状态。旧版若在试用 20010 时异常退出会拒绝同版本重试，需要原发布者提供更高版本的恢复入口或重新分发已验证的应用。撤销授权同样需要原密钥签发更高版本的入口，团队更新不能更换信任来源。不要删除 20008、20010 或仍在使用的更新文件。

### 发布机安装

从审核过的提交运行一次。要求 Python 3.10+、requests、OpenSSL、Git 已登录且能读取本仓库 Actions、已确认 SSH 主机密钥。私钥留在仓库外，访问权限限发布账号，定时签名需可非交互使用。安装器会先只读检查密钥、GitHub、校内 HTTPS 和 SSH 目录。修改发布器代码后须复核并重装。

Windows 用 PowerShell 运行

~~~powershell
./deploy/install_mac_publisher.ps1 -MacKey $keyPath -MacSsh $sshAlias -MacDir $macDirectory
~~~

任务名为 Jixue-Publish-Mac-Main，使用当前登录账号，工作目录为 %LOCALAPPDATA%\JixueMacPublisher。与 Windows 热更新任务分开。

WSL 或 Linux 启动用户级 systemd 后运行

~~~bash
bash deploy/install_mac_publisher.sh "$ssh_alias" "$mac_directory" --key "$key_path"
~~~

本项目 WSL 先执行 source ~/ChallengeCup/env.sh。省略 --key 使用本机新密钥。定时器为 jixue-mac-publisher.timer，工作目录为 ~/.local/share/jixue-mac-publisher。发布机、WSL 和网络需保持可用。

每五分钟检查一次。release.log 记录阶段，published.json 只记录回读通过的版本。签名前和切换前会复核当前 main，目录加锁后核对旧清单。若中断在 team.json 初始化与 latest.json 切换之间，先核对原签名和已上传的 20010，使用相同的签发清单完成切换。正常更新失败后自动重试，回退代码用 git revert 推送更高版本。需要暂停时停用相应定时任务。

只读预览可在仓库根目录执行下列命令，输出目录必须尚不存在。它只读取当前 main 的成功制品和校内已签名资源，不使用私钥或 SSH。

~~~bash
python -m deploy.mac_publisher --preview /path/to/new-preview
~~~

## 官网版本同步

在能同时登录校园网入口和公网官网的 Windows 发布机上，使用现有 SSH 别名安装独立任务。

```powershell
./deploy/install_site_sync.ps1 -GatewaySsh $gatewayAlias -WebsiteSsh $websiteAlias
```

安装时立即同步一次。计划任务 Jixue-Site-Sync 在该用户登录期间每 5 分钟检查一次，关机或断网期间保留上次发布记录。恢复后自动重试。任务不依赖 CI，也不发布客户端。发布器、手工上传和回滚后的新版本共用同一检查流程。

- 入口机使用 Python 3 读取实际 EXE 中的 app_version.txt，读取 Mac 通用 ZIP 中的 Info.plist。Mac 安装包按 Jixue-macOS-主.次.补丁.zip 命名，选择版本号最高的正式包。请先在目录外上传完整文件，再原子移入。同步任务维护 Jixue-macOS-latest.zip 相对链接，供网页数据尚未加载时下载。
- Windows 更新取自入口机本地网关，Mac 更新检查 latest.json 与同一授权、同一基础包的 team.json。核对两份更新包的大小和 SHA-256 后，在两端的 /srv/jixue-site/ 原子写入 releases.json。首页只访问同源 /site/releases.json。表中时间是发布信息最后变更时间。不同平台、安装包与热更新的版本可以不同。
- 两台主机均需已有受信任的 SSH 主机记录、非交互登录、Python 3 和站点目录写权限。入口机还需能读取发布文件。同步不需要将 Hub 管理令牌或签名密钥交给网站。网页显示的摘要供文件比对，客户端保留原有更新校验流程。
- 日志位于 %LOCALAPPDATA%\JixueSiteSync\sync.log。可运行安装目录中的 python site_sync.py --check 只读查看，也可用 Start-ScheduledTask -TaskName Jixue-Site-Sync 立即同步。修改同步脚本后重新安装。页面改版仍需单独部署 site/index.html。
