param(
    [Parameter(Mandatory)][string]$GatewaySsh,
    [Parameter(Mandatory)][string]$WebsiteSsh
)
$ErrorActionPreference = "Stop"
$dir = Join-Path $env:LOCALAPPDATA 'JixueSiteSync'
$python = (Get-Command python.exe).Source
$pythonw = Join-Path (Split-Path $python) "pythonw.exe"
if (!(Test-Path -LiteralPath $pythonw)) { throw 'pythonw.exe missing' }
New-Item -ItemType Directory -Force -Path $dir | Out-Null
foreach ($file in 'site_collect.py','site_sync.py') {
    Copy-Item -LiteralPath (Join-Path $PSScriptRoot $file) -Destination $dir -Force
}
@{ssh=(Get-Command ssh.exe).Source;gateway=$GatewaySsh;website=$WebsiteSsh} |
    ConvertTo-Json | Set-Content -LiteralPath "$dir\settings.json" -Encoding UTF8
& $python -E -B "$dir\site_sync.py"
if ($LASTEXITCODE) { throw 'Initial sync failed. See sync.log' }
$action = New-ScheduledTaskAction -Execute $pythonw -Argument '-E -B site_sync.py' -WorkingDirectory $dir
$trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(2) -RepetitionInterval (New-TimeSpan -Minutes 5)
$user = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 4)
Register-ScheduledTask -TaskName 'Jixue-Site-Sync' -Action $action -Trigger $trigger -Settings $settings -Principal $user -Force
