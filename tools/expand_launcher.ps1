# SPDX-License-Identifier: GPL-3.0-only
param(
    [Parameter(Mandatory)][string]$Directory,
    [string]$ExeZipName = 'tt_toolbox-exe.zip'
)
$ErrorActionPreference = 'Stop'
Add-Type -AssemblyName System.IO.Compression.FileSystem
$archive = [IO.Compression.ZipFile]::OpenRead((Get-Item -LiteralPath (Join-Path $Directory $ExeZipName)).FullName)
try {
    if ($archive.Entries.Count -ne 1 -or $archive.Entries[0].FullName -cne 'tt_toolbox.exe' -or $archive.Entries[0].Length -eq 0) {
        throw 'Expected a ZIP containing only tt_toolbox.exe at its root.'
    }
    $entry = $archive.Entries[0]
    $dest = Join-Path (Get-Item -LiteralPath $Directory).FullName 'tt_toolbox.exe'
    if (Test-Path -LiteralPath $dest) {
        $stream = $entry.Open()
        try { $expected = (Get-FileHash -InputStream $stream -Algorithm SHA256).Hash }
        finally { $stream.Dispose() }
        if ((Get-FileHash -LiteralPath $dest -Algorithm SHA256).Hash -ne $expected) {
            throw 'The existing tt_toolbox.exe differs from the archive.'
        }
    } else {
        $temp = Join-Path (Split-Path -LiteralPath $dest) ([guid]::NewGuid().ToString('N') + '.tmp')
        try {
            [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $temp)
            [IO.File]::Move($temp, $dest)
        } finally {
            if (Test-Path -LiteralPath $temp) { Remove-Item -LiteralPath $temp }
        }
    }
} finally { $archive.Dispose() }
