param(
    [Parameter(Mandatory)][string]$MacKey,
    [Parameter(Mandatory)][string]$MacSsh,
    [Parameter(Mandatory)][string]$MacDir,
    [string]$OpenSSL = 'openssl.exe',
    [string]$Gateway
)
$ErrorActionPreference = 'Stop'
$localRoot = (Get-Item -LiteralPath $env:LOCALAPPDATA).FullName
$dir = Join-Path $localRoot 'JixueMacPublisher'
$repo = (Get-Item -LiteralPath (Join-Path $PSScriptRoot '..')).FullName
$existing = Join-Path $localRoot 'JixuePublisher\settings.json'
if (!$Gateway -and (Test-Path -LiteralPath $existing -PathType Leaf)) {
    $Gateway = (Get-Content -LiteralPath $existing -Encoding UTF8 -Raw | ConvertFrom-Json).gateway
}
if (!$Gateway) { $Gateway = 'https://10.129.246.27' }
$Gateway = $Gateway.TrimEnd('/')
$MacDir = $MacDir.TrimEnd('/')
if ($Gateway -notmatch '\Ahttps://[a-zA-Z0-9.-]+(:[0-9]+)?\z' -or
    $MacSsh -notmatch '\A[a-zA-Z0-9][a-zA-Z0-9_.@-]*\z') { throw 'Invalid endpoint' }
if (!$MacDir.StartsWith('/') -or $MacDir -match '//|[\x00-\x1f\\]|(?:^|/)\.{1,2}(?:/|$)') {
    throw 'MacDir must be an absolute Linux directory for the Mac update channel'
}

$python = (Get-Command python.exe -CommandType Application).Source
$pythonw = Join-Path (Split-Path -Parent $python) 'pythonw.exe'
$git = (Get-Command git.exe -CommandType Application).Source
$ssh = (Get-Command ssh.exe -CommandType Application).Source
$opensslPath = Get-Command -Name $OpenSSL -CommandType Application -ErrorAction SilentlyContinue |
    Select-Object -First 1 -ExpandProperty Source
if (!$opensslPath -and $OpenSSL -eq 'openssl.exe') {
    $gitRoot = Split-Path -Parent (Split-Path -Parent $git)
    $opensslPath = Join-Path $gitRoot 'usr\bin\openssl.exe'
}
if (!$opensslPath -or !(Test-Path -LiteralPath $opensslPath -PathType Leaf)) {
    throw 'OpenSSL not found. Specify -OpenSSL with the full path to openssl.exe'
}
if (!(Test-Path -LiteralPath $pythonw -PathType Leaf)) { throw 'Install Python with pythonw.exe' }
$key = (Get-Item -LiteralPath $MacKey -Force).FullName
# Check both the supplied location and the real target of any Windows junction.
$checkKey = @"
import sys
from pathlib import Path
key, repo = map(Path, sys.argv[1:])
if sys.version_info < (3, 10) or not key.is_file():
    sys.exit(1)
if key.is_relative_to(repo) or key.resolve(strict=True).is_relative_to(repo.resolve(strict=True)):
    sys.exit(1)
"@
& $python -I -B -c $checkKey $key $repo
if ($LASTEXITCODE) { throw 'Require Python 3.10+ and a signing key file outside the project' }

# Preflight a temporary installation so a failed check leaves an existing task intact.
$stage = Join-Path $localRoot ('JixueMacPublisher-check-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $stage | Out-Null
try {
    $files = @('mac_publisher.py', 'mac_store.py', 'mac_package.py', 'student_publisher.py')
    foreach ($name in $files) {
        Copy-Item -LiteralPath (Join-Path $PSScriptRoot $name) -Destination $stage
    }
    Copy-Item -LiteralPath "$repo\client\macos\mac_update.py" -Destination $stage
    Copy-Item -LiteralPath "$repo\client\macos\update.pem" -Destination $stage
    Copy-Item -LiteralPath "$repo\client\macos\teammate_pub.pem" -Destination $stage
    Copy-Item -LiteralPath "$repo\client\app\l2t-edge.pem" -Destination "$stage\edge.pem"
    @{
        git = $git
        ssh = $ssh
        host = $MacSsh
        gateway = $Gateway
        directory = $MacDir
        openssl = $opensslPath
        key = $key
    } | ConvertTo-Json | Set-Content -LiteralPath "$stage\settings.json" -Encoding UTF8

    Push-Location -LiteralPath $stage
    try {
        & $python -E -B mac_publisher.py --check
        if ($LASTEXITCODE) { throw 'Mac publisher preflight failed. Task unchanged.' }
    } finally {
        Pop-Location
    }
    New-Item -ItemType Directory -Force -Path $dir | Out-Null
    foreach ($name in ($files + @('mac_update.py', 'update.pem', 'teammate_pub.pem', 'edge.pem', 'settings.json'))) {
        Copy-Item -LiteralPath (Join-Path $stage $name) -Destination $dir -Force
    }
} finally {
    $tmp = Get-Item -LiteralPath $stage
    if ($tmp.FullName -eq $stage -and $tmp.Parent.FullName -eq $localRoot -and
        !($tmp.Attributes -band [IO.FileAttributes]::ReparsePoint)) {
        Remove-Item -LiteralPath $tmp.FullName -Force -Recurse
    }
}

$action = New-ScheduledTaskAction -Execute $pythonw -Argument '-E -B mac_publisher.py' -WorkingDirectory $dir
$trigger = New-ScheduledTaskTrigger -Once -At (Get-Date).AddMinutes(1) -RepetitionInterval (New-TimeSpan -Minutes 5)
$user = New-ScheduledTaskPrincipal -UserId ([Security.Principal.WindowsIdentity]::GetCurrent().Name) -LogonType Interactive -RunLevel Limited
$settings = New-ScheduledTaskSettingsSet -AllowStartIfOnBatteries -DontStopIfGoingOnBatteries -StartWhenAvailable -MultipleInstances IgnoreNew -ExecutionTimeLimit (New-TimeSpan -Minutes 10)
Register-ScheduledTask -TaskName 'Jixue-Publish-Mac-Main' -Action $action -Trigger $trigger -Settings $settings -Principal $user -Force
