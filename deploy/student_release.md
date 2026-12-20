# 学生版发布

仅 main 的 push 在 CI 单测全部通过后生成 student-提交哈希 制品，保留 30 天。版本号取 GitHub 首次运行的北京时间和运行 ID。静态依赖见 client/windows/release_files.txt 和 release_assets.json。更新运行库时同步校验清单。

校园网内的 Windows 发布机每 5 分钟检查一次当前 main。使用 Git Credential Manager 的登录状态读取 Actions，校验制品并用本地固定桌面运行库编译 EXE。只向 Hub 发布 client.zip。发布后通过学生 HTTPS 入口回下载验证，再替换本机分发 EXE。运行库、启动器和学生数据不随热更新替换。启动器变更需要另行分发 EXE。

发布机须登录、联网，已配置可信 SSH 主机和非交互 sudo，具备 Python 3.10+、requests 和 .NET Framework x64 编译器。安装时在 PowerShell 执行

```powershell
./deploy/install_student_publisher.ps1 -HubSsh $sshAlias -Gateway $httpsOrigin -DesktopZip $runtimePath -OutputExe $exePath
```

计划任务 Jixue-Publish-Main 使用当前用户权限。%LOCALAPPDATA%\JixuePublisher 内的 release.log 记录阶段，published.json 记录已验证的版本和摘要。发布器独立安装，修改其代码须审查后重新安装。管理员令牌由 Hub 本机读取。仅允许可信人员合并到 main，并保护工作流文件。

离线期间跳过被后续提交取代的版本。失败保留旧版并在之后轮询重试。若上传已成功而回读失败，云端可能已经生效，下次核对同版本摘要后继续。制品过期后重新运行打包任务。需要暂停发布时禁用计划任务，修复后启用。回退代码使用 git revert 并推送新提交，禁止降级覆盖。
