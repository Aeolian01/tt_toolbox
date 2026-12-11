# SPDX-License-Identifier: GPL-3.0-only
param(
    [Parameter(Mandatory)][string]$Manifest,
    [Parameter(Mandatory)][string]$TestRepo
)

$ErrorActionPreference = 'Stop'
$runtime = (Get-Content -LiteralPath $Manifest -Raw | ConvertFrom-Json).components.runtime
$tag = "runtime-$($runtime.sha256)"
if ((python "$PSScriptRoot/runtime_bundle.py" tag) -cne $tag -or $LASTEXITCODE -ne 0) {
    throw '运行库与验收版本锁定的基线不符。'
}

$github = "https://github.com/$env:GITHUB_REPOSITORY/releases/download/$tag/tt-runtime.json"
$gitcode = "https://gitcode.com/$env:GITCODE_REPO/releases/download/$tag/tt-runtime.json"
$githubStatus = (Invoke-WebRequest $github -SkipHttpErrorCheck -UserAgent 'TataToolbox-Windows' -TimeoutSec 30).StatusCode
$gitcodeStatus = (Invoke-WebRequest $gitcode -SkipHttpErrorCheck -UserAgent 'TataToolbox-Windows' -TimeoutSec 30).StatusCode
if ($githubStatus -notin @(200, 404) -or $gitcodeStatus -notin @(200, 404)) {
    throw "无法确认运行库发布状态（GitHub $githubStatus、GitCode $gitcodeStatus）。"
}

$expected = $runtime | ConvertTo-Json -Compress -Depth 8
function Confirm-Descriptor($Path) {
    $actual = (Get-Content -LiteralPath "$Path/manifest.json" -Raw | ConvertFrom-Json).runtime
    if (($actual | ConvertTo-Json -Compress -Depth 8) -cne $expected) {
        throw '独立运行库与已验收清单不符。'
    }
}

if ($githubStatus -eq 404 -or $gitcodeStatus -eq 404) {
    $staged = "$env:RUNNER_TEMP/runtime-staged"
    python "$PSScriptRoot/runtime_bundle.py" fetch --repo $TestRepo --directory $staged --parts
    if ($LASTEXITCODE -ne 0) { throw '无法取回复核过的测试运行库。' }
    Confirm-Descriptor $staged
    if ($githubStatus -eq 404) {
        $files = @(Get-ChildItem -LiteralPath $staged -Filter '*.part' -File | ForEach-Object FullName)
        gh release create $tag "$staged/tt-runtime.json" @files --repo $env:GITHUB_REPOSITORY --target (git rev-parse HEAD) --latest=false --prerelease --title '塔塔冒险队工具箱 · 公共运行库' --notes '供启动器按需下载。'
        if ($LASTEXITCODE -ne 0) { throw 'GitHub 运行库发布失败。' }
    }
    if ($gitcodeStatus -eq 404) {
        python "$PSScriptRoot/publish_gitcode.py" --directory $staged --version $tag --runtime
        if ($LASTEXITCODE -ne 0) { throw 'GitCode 运行库发布失败。' }
    }
}

$verified = "$env:RUNNER_TEMP/runtime-official"
python "$PSScriptRoot/runtime_bundle.py" fetch --provider github --repo $env:GITHUB_REPOSITORY --directory $verified
if ($LASTEXITCODE -ne 0) { throw 'GitHub 运行库不可用。' }
Confirm-Descriptor $verified
python "$PSScriptRoot/runtime_bundle.py" fetch --repo $env:GITCODE_REPO --directory $verified
if ($LASTEXITCODE -ne 0) { throw 'GitCode 运行库不可用。' }
Confirm-Descriptor $verified
