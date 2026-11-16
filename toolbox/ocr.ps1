# SPDX-License-Identifier: GPL-3.0-only
$ErrorActionPreference = 'Stop'
$ProgressPreference = 'SilentlyContinue'
[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)
Add-Type -AssemblyName System.Runtime.WindowsRuntime
[Windows.Graphics.Imaging.BitmapDecoder, Windows.Graphics.Imaging, ContentType=WindowsRuntime] | Out-Null
[Windows.Graphics.Imaging.SoftwareBitmap, Windows.Graphics.Imaging, ContentType=WindowsRuntime] | Out-Null
[Windows.Globalization.Language, Windows.Globalization, ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrEngine, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null
[Windows.Media.Ocr.OcrResult, Windows.Foundation, ContentType=WindowsRuntime] | Out-Null

$asTask = [System.WindowsRuntimeSystemExtensions].GetMethods() | Where-Object {
    $_.Name -eq 'AsTask' -and $_.IsGenericMethodDefinition -and
    $_.GetParameters().Count -eq 1 -and $_.GetParameters()[0].ParameterType.Name -eq 'IAsyncOperation`1'
} | Select-Object -First 1

function Wait-WinRT($operation, [type] $type) {
    $task = $asTask.MakeGenericMethod($type).Invoke($null, @($operation))
    $task.GetAwaiter().GetResult()
}

function Read-Crop($engine, [string] $png, [bool] $withBounds) {
    $source = [IO.MemoryStream]::new([Convert]::FromBase64String($png))
    $stream = $null
    $bitmap = $null
    try {
        $stream = [System.IO.WindowsRuntimeStreamExtensions]::AsRandomAccessStream($source)
        $decoder = Wait-WinRT ([Windows.Graphics.Imaging.BitmapDecoder]::CreateAsync($stream)) ([Windows.Graphics.Imaging.BitmapDecoder])
        $bitmap = Wait-WinRT ($decoder.GetSoftwareBitmapAsync()) ([Windows.Graphics.Imaging.SoftwareBitmap])
        $result = Wait-WinRT ($engine.RecognizeAsync($bitmap)) ([Windows.Media.Ocr.OcrResult])
        if (!$withBounds) { return $result.Text }
        $lines = foreach ($line in $result.Lines) {
            $rects = @($line.Words | ForEach-Object { $_.BoundingRect })
            if (!$rects.Count) { continue }
            $left = ($rects.X | Measure-Object -Minimum).Minimum
            $top = ($rects.Y | Measure-Object -Minimum).Minimum
            $right = ($rects | ForEach-Object { $_.X + $_.Width } | Measure-Object -Maximum).Maximum
            $bottom = ($rects | ForEach-Object { $_.Y + $_.Height } | Measure-Object -Maximum).Maximum
            @{text = $line.Text; box = @($left, $top, $right, $bottom)}
        }
        return ,@($lines)
    } finally {
        if ($bitmap) { $bitmap.Dispose() }
        if ($stream) { $stream.Dispose() }
        $source.Dispose()
    }
}

$engines = @{}
foreach ($tag in 'en-US', 'zh-Hans-CN') {
    $engines[$tag] = [Windows.Media.Ocr.OcrEngine]::TryCreateFromLanguage([Windows.Globalization.Language]::new($tag))
}
if (!$engines['en-US'] -or !$engines['zh-Hans-CN']) {
    throw 'Missing Windows OCR language support.'
}
[Console]::WriteLine('ready')
while ($line = [Console]::ReadLine()) {
    $request = ConvertFrom-Json -InputObject $line
    $results = @(foreach ($crop in $request.crops) {
        Read-Crop $engines[$crop.lang] $crop.png ($request.with_bounds -eq $true)
    })
    [Console]::WriteLine((ConvertTo-Json -InputObject $results -Depth 5 -Compress))
}
