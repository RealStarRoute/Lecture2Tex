param(
    [Parameter(Mandatory)][string]$HubSsh,
    [Parameter(Mandatory)][string]$Gateway,
    [Parameter(Mandatory)][string]$DesktopZip,
    [Parameter(Mandatory)][string]$OutputExe
)
$ErrorActionPreference = 'Stop'
$dir = Join-Path $env:LOCALAPPDATA 'JixuePublisher'
$python = (Get-Command python.exe).Source
$pythonw = Join-Path (Split-Path $python) 'pythonw.exe'
& $python -c "import requests,sys; assert sys.version_info >= (3,10)"
if ($LASTEXITCODE -or !(Test-Path $pythonw)) { throw 'Install Python 3.10+ and requests' }
if ($Gateway -notmatch '^https://[\w.-]+(:\d+)?$' -or $HubSsh -notmatch '^[a-zA-Z0-9][\w.@-]*$') { throw 'Invalid endpoint' }
if ((Get-FileHash $DesktopZip).Hash -ne '5c656a3c212db76d2c0dd7c9afde45dab476549f2eb1219b0b457ff6e06a84ae') { throw 'Unexpected desktop runtime' }
New-Item -ItemType Directory -Force -Path $dir | Out-Null
Copy-Item $DesktopZip "$dir\desktop.zip" -Force
Copy-Item "$PSScriptRoot\student_publisher.py" $dir -Force
Copy-Item "$PSScriptRoot\..\client\app\l2t-edge.pem" "$dir\edge.pem" -Force
@{
    host = $HubSsh
    gateway = $Gateway
    output = [IO.Path]::GetFullPath($OutputExe)
    git = (Get-Command git.exe).Source
    ssh = (Get-Command ssh.exe).Source
} | ConvertTo-Json | Set-Content "$dir\settings.json" -Encoding UTF8
$action = New-ScheduledTaskAction -Execute $pythonw -Argument 'student_publisher.py' -WorkingDirectory $dir
$trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes 5)
$user = New-ScheduledTaskPrincipal -UserId (whoami) -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 10)
Register-ScheduledTask -TaskName 'Jixue-Publish-Main' -Action $action -Trigger $trigger -Settings $settings -Principal $user -Force
