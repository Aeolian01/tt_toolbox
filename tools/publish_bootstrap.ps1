# SPDX-License-Identifier: GPL-3.0-only
param([switch]$TestChannel, [string]$BuildScript = "$PSScriptRoot/build_sfx.py")

$ErrorActionPreference = 'Stop'
$directory = Join-Path $env:RUNNER_TEMP 'bootstrap-v2'
New-Item -ItemType Directory -Path $directory -Force | Out-Null
$tag = if ($TestChannel) { 'test-launcher-v3' } else { 'launcher-v2' }
$file = if ($TestChannel) { 'tt_toolbox_test.exe' } else { 'tt_toolbox.exe' }
$exe = Join-Path $directory $file
$base = if ($TestChannel) { "https://gitcode.com/$env:GITCODE_REPO" } else { "https://github.com/$env:GITHUB_REPOSITORY" }
$response = Invoke-WebRequest "$base/releases/download/$tag/$file" -OutFile $exe -PassThru -SkipHttpErrorCheck -UserAgent 'TataToolbox-Windows' -TimeoutSec 30
$status = $response.StatusCode
if ($status -ne 200) {
    if ($status -ne 404) { throw "启动器发布前检查失败，HTTP $status。" }
    $flags = @()
    if ($TestChannel) { $flags += '--test-channel' }
    python $BuildScript --output $exe @flags
    if ($LASTEXITCODE -ne 0) { throw '生成启动器失败。' }
    Update-MpSignature -UpdateSource MMPC -ErrorAction Stop
    $defender = Get-MpComputerStatus
    if (-not $defender.AntivirusEnabled -or -not $defender.AMServiceEnabled -or
        -not $defender.AntivirusSignatureVersion -or $defender.DefenderSignaturesOutOfDate -ne $false) {
        throw 'Defender 引擎或病毒库尚未就绪。'
    }
    & "$env:ProgramFiles/Windows Defender/MpCmdRun.exe" -Scan -ScanType 3 -File $exe -DisableRemediation
    if ($LASTEXITCODE -ne 0) { throw '启动器未通过 Defender 扫描。' }
    if (-not $TestChannel) {
        gh release create $tag $exe --repo $env:GITHUB_REPOSITORY --latest=false --title '塔塔冒险队工具箱 · 固定启动器' --notes '下载 tt_toolbox.exe 后运行。'
        if ($LASTEXITCODE -ne 0) { throw '发布 GitHub 启动器失败。' }
    }
}
$header = [IO.File]::ReadAllBytes($exe)
if ($header.Length -lt 2 -or $header[0] -ne 77 -or $header[1] -ne 90) { throw '启动器下载内容无效。' }
python "$PSScriptRoot/publish_gitcode.py" --directory $directory --version $tag --bootstrap
if ($LASTEXITCODE -ne 0) { throw '同步 GitCode 启动器失败。' }
