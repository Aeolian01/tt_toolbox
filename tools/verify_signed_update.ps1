# SPDX-License-Identifier: GPL-3.0-only
param(
    [Parameter(Mandatory)][string]$Directory,
    [Parameter(Mandatory)][string]$Version,
    [ValidateSet('tt-update.json', 'tt-update-v2.json', 'tt-runtime.json')]
    [string]$FileName = 'tt-update.json',
    [switch]$ManifestOnly
)

$ErrorActionPreference = 'Stop'
$envelope = Get-Content -LiteralPath (Join-Path $Directory $FileName) -Raw | ConvertFrom-Json
$payload = [Convert]::FromBase64String($envelope.payload)
$signature = [Convert]::FromBase64String($envelope.signature)
$public = [System.Security.Cryptography.RSA]::Create()
try {
    $public.FromXmlString($env:UPDATE_PUBLIC_KEY)
    if (-not $public.VerifyData($payload, $signature, [Security.Cryptography.HashAlgorithmName]::SHA256,
        [Security.Cryptography.RSASignaturePadding]::Pkcs1)) {
        throw '候选更新清单签名不匹配。'
    }
} finally {
    $public.Dispose()
}
if (([Text.Encoding]::UTF8.GetString($payload) | ConvertFrom-Json).version -cne $Version) {
    throw '指定版本号与候选更新清单不匹配。'
}
[IO.File]::WriteAllBytes((Join-Path $Directory 'manifest.json'), $payload)
if (-not $ManifestOnly) {
    python "$PSScriptRoot/verify_update.py" --directory $Directory
    if ($LASTEXITCODE -ne 0) { throw '候选更新分片校验失败。' }
}
