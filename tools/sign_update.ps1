# SPDX-License-Identifier: GPL-3.0-only
param(
    [Parameter(Mandatory)][string]$Directory,
    [ValidateSet('tt-update.json', 'tt-update-v2.json', 'tt-runtime.json')]
    [string]$FileName = 'tt-update.json'
)

$ErrorActionPreference = 'Stop'
if (-not $env:UPDATE_PUBLIC_KEY -or -not $env:UPDATE_PRIVATE_KEY) {
    throw '需要配置 UPDATE_PUBLIC_KEY 和 UPDATE_PRIVATE_KEY。'
}
$public = [System.Security.Cryptography.RSA]::Create()
$private = [System.Security.Cryptography.RSA]::Create()
try {
    $public.FromXmlString($env:UPDATE_PUBLIC_KEY)
    $private.FromXmlString($env:UPDATE_PRIVATE_KEY)
    if ($public.ToXmlString($false) -cne $private.ToXmlString($false)) {
        throw '更新签名公私钥不匹配。'
    }
    $bytes = [IO.File]::ReadAllBytes((Join-Path $Directory 'manifest.json'))
    $signature = $private.SignData($bytes, [Security.Cryptography.HashAlgorithmName]::SHA256,
        [Security.Cryptography.RSASignaturePadding]::Pkcs1)
    [ordered]@{
        payload = [Convert]::ToBase64String($bytes)
        signature = [Convert]::ToBase64String($signature)
    } | ConvertTo-Json -Compress | Set-Content -LiteralPath (Join-Path $Directory $FileName) -Encoding utf8NoBOM
} finally {
    $public.Dispose()
    $private.Dispose()
}
