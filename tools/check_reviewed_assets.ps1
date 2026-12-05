# SPDX-License-Identifier: GPL-3.0-only
param(
    [Parameter(Mandatory)][string]$Directory,
    [Parameter(Mandatory)][ValidatePattern('^[a-fA-F0-9]{64}$')][string]$ExeHash,
    [Parameter(Mandatory)][ValidatePattern('^[a-fA-F0-9]{64}$')][string]$ExeZipHash,
    [Parameter(Mandatory)][ValidatePattern('^[a-fA-F0-9]{64}$')][string]$ZipHash
)
$ErrorActionPreference = 'Stop'
$expected = @{ 'tt_toolbox.exe' = $ExeHash; 'tt_toolbox-exe.zip' = $ExeZipHash; 'tt_toolbox.zip' = $ZipHash }
foreach ($name in $expected.Keys) {
    $actual = (Get-FileHash -LiteralPath (Join-Path $Directory $name) -Algorithm SHA256).Hash
    if ($actual -ne $expected[$name]) { throw "$name 与已复核文件的 SHA-256 不符。" }
}
