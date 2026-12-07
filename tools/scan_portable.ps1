# SPDX-License-Identifier: GPL-3.0-only
param([Parameter(Mandatory)][string]$Directory, [switch]$OfflineOnly)
$ErrorActionPreference = 'Stop'
if ($OfflineOnly -and (Get-NetAdapter -IncludeHidden | Where-Object { $_.Status -eq 'Up' -and $_.ifType -ne 24 })) {
    throw '本地离线复核需要隔离网络。请在没有活动网卡的扫描环境中运行。'
}
$status = Get-MpComputerStatus
if (-not $status.AntivirusEnabled -or -not $status.AMServiceEnabled -or
    -not $status.AntivirusSignatureVersion -or $status.DefenderSignaturesOutOfDate -ne $false) {
    throw 'Defender 引擎或病毒库尚未就绪，停止复核。'
}
$scanner = Join-Path $env:ProgramFiles 'Windows Defender/MpCmdRun.exe'
$hashes = [ordered]@{}
foreach ($name in 'tt_toolbox-exe.zip', 'tt_toolbox.zip', 'tt_toolbox.7z', 'tt_toolbox.exe') {
    if ($name -eq 'tt_toolbox.exe') { & "$PSScriptRoot/expand_launcher.ps1" -Directory $Directory }
    $path = (Get-Item -LiteralPath (Join-Path $Directory $name)).FullName
    $hashes[$name] = (Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash
    # In a custom scan this reports detections without modifying the reviewed file.
    & $scanner -Scan -ScanType 3 -File $path -DisableRemediation | Out-Host
    if ($LASTEXITCODE -ne 0) { throw "Defender 检出威胁或未完成扫描：$name，退出码 $LASTEXITCODE。" }
}
& "$PSScriptRoot/check_reviewed_assets.ps1" -Directory $Directory -ExeHash $hashes['tt_toolbox.exe'] -ExeZipHash $hashes['tt_toolbox-exe.zip'] -ZipHash $hashes['tt_toolbox.zip'] -CompactHash $hashes['tt_toolbox.7z']
[pscustomobject]@{
    scanner = 'Microsoft Defender Antivirus'
    signatures = $status.AntivirusSignatureVersion
    scanned_at = (Get-Date).ToUniversalTime().ToString('o')
    sha256 = $hashes
} | ConvertTo-Json
