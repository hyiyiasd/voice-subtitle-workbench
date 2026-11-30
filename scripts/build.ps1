. (Join-Path $PSScriptRoot "env.ps1")
$ErrorActionPreference = "Stop"
$portableRoot = Join-Path $ProjectRoot "dist\voice-subtitle-translator"
$portableData = Join-Path $portableRoot "data"
$preservedData = Join-Path $ProjectRoot ".local\portable-data-preserved"
$runningPortable = Get-CimInstance Win32_Process | Where-Object {
    $_.ExecutablePath -like "$portableRoot\*"
}
if ($runningPortable) {
    throw "便携程序仍在运行，请关闭后再构建：$($runningPortable.ProcessId -join ', ')"
}

# PyInstaller --noconfirm replaces the whole dist directory. Preserve user-owned
# models, settings, subtitles, caches and dubbing drafts outside dist first.
# Rename the directory on the same drive: do not let PyInstaller recurse into
# user data (including read-only runtime Git packs), and do not recopy weights.
if (Test-Path -LiteralPath $preservedData) {
    if (Test-Path -LiteralPath $portableData) {
        throw "已有安全暂存和现存 data；拒绝合并或覆盖，请先检查：$preservedData"
    }
    Write-Output "继续使用已有便携数据暂存：$preservedData"
}
elseif (Test-Path -LiteralPath $portableData) {
    $resolvedSource = (Resolve-Path -LiteralPath $portableData).Path
    $resolvedTarget = [IO.Path]::GetFullPath($preservedData)
    $expectedSource = [IO.Path]::GetFullPath((Join-Path $ProjectRoot "dist\voice-subtitle-translator\data"))
    $expectedTarget = [IO.Path]::GetFullPath((Join-Path $ProjectRoot ".local\portable-data-preserved"))
    if ($resolvedSource -ne $expectedSource -or $resolvedTarget -ne $expectedTarget) {
        throw "意外的数据暂存路径：$resolvedSource -> $resolvedTarget"
    }
    Move-Item -LiteralPath $resolvedSource -Destination $resolvedTarget
    Write-Output "已暂存便携数据：$preservedData"
}

uv sync --extra dev --no-editable
if ($LASTEXITCODE -ne 0) { throw "uv sync 失败，退出码：$LASTEXITCODE" }
uv run --no-sync python -m PyInstaller --noconfirm voice-subtitle-translator.spec
if ($LASTEXITCODE -ne 0) { throw "PyInstaller 失败，退出码：$LASTEXITCODE" }
$subtitleSource = [string][char]0x539F + [char]0x6587
$subtitleTranslation = [string][char]0x8BD1 + [char]0x6587
$subtitleBilingual = [string][char]0x53CC + [char]0x8BED
$subtitleChinese = [string][char]0x4E2D + [char]0x6587
foreach ($directory in @(
    "config", "models", "models\translation\gguf",
    "runtime\llama.cpp", "runtime\index-tts", "runtime\qwen3-asr", "models\tts\IndexTTS-2.5",
    "models\separation", "voices", "cache", "logs", "temp", "state",
    "dubbing-drafts", "cache\dubbing",
    "subtitles\$subtitleSource", "subtitles\$subtitleChinese",
    "subtitles\$subtitleTranslation", "subtitles\$subtitleBilingual"
)) {
    New-Item -ItemType Directory -Force -Path (Join-Path $portableRoot "data\$directory") | Out-Null
}
Copy-Item -LiteralPath (Join-Path $ProjectRoot "LICENSE") -Destination $portableRoot -Force
Copy-Item -LiteralPath (Join-Path $ProjectRoot "README.md") -Destination $portableRoot -Force
Copy-Item -LiteralPath (Join-Path $ProjectRoot "THIRD_PARTY_NOTICES.md") -Destination $portableRoot -Force
Copy-Item -LiteralPath (Join-Path $ProjectRoot "vendor\manifest.json") -Destination (Join-Path $portableRoot "VENDOR_MANIFEST.json") -Force
New-Item -ItemType Directory -Force -Path (Join-Path $ProjectRoot "artifacts") | Out-Null
$version = (uv run --no-sync python -c "from voice_subtitle_translator import __version__; print(__version__)")
if ($LASTEXITCODE -ne 0) { throw "读取版本号失败，退出码：$LASTEXITCODE" }
$zip = Join-Path $ProjectRoot "artifacts\voice-subtitle-translator-$version-windows-x64.zip"
$archiveCreated = $false
for ($attempt = 1; $attempt -le 5; $attempt++) {
    try {
        Compress-Archive -Path (Join-Path $ProjectRoot "dist\voice-subtitle-translator\*") -DestinationPath $zip -Force
        $archiveCreated = $true
        break
    }
    catch {
        if ($attempt -eq 5) { throw }
        Write-Warning "ZIP is temporarily locked; retrying in 2 seconds ($attempt/5)."
        Start-Sleep -Seconds 2
    }
}
if (-not $archiveCreated) { throw "Failed to create the portable ZIP." }
$hash = (Get-FileHash -Algorithm SHA256 -LiteralPath $zip).Hash.ToLowerInvariant()
Set-Content -LiteralPath "$zip.sha256" -Value "$hash  $(Split-Path -Leaf $zip)" -Encoding ascii

# Restore only after the clean release ZIP has been created, so local model
# weights and private user data never enter the distributable artifact.
if (Test-Path -LiteralPath $preservedData) {
    $resolvedPreserved = (Resolve-Path -LiteralPath $preservedData).Path
    $resolvedLocal = (Resolve-Path -LiteralPath (Join-Path $ProjectRoot ".local")).Path
    $resolvedPortableData = [IO.Path]::GetFullPath($portableData)
    $expectedPreserved = [IO.Path]::GetFullPath((Join-Path $resolvedLocal "portable-data-preserved"))
    $expectedPortable = [IO.Path]::GetFullPath((Join-Path $ProjectRoot "dist\voice-subtitle-translator\data"))
    if ($resolvedPreserved -ne $expectedPreserved -or $resolvedPortableData -ne $expectedPortable) {
        throw "拒绝恢复到意外目录：$resolvedPreserved -> $resolvedPortableData"
    }
    # The ZIP contains only this empty skeleton. Move it aside recoverably,
    # then rename the preserved data back atomically on the same drive.
    # This also avoids recopying tens of GB of models and Python runtimes.
    if (@(Get-ChildItem -LiteralPath $portableData -File -Recurse -Force).Count -ne 0) {
        throw "发布目录出现非空 data，拒绝覆盖；安全副本保留在：$preservedData"
    }
    $emptyData = [IO.Path]::GetFullPath((Join-Path $resolvedLocal ("release-data-skeleton-" + [Guid]::NewGuid().ToString("N"))))
    if (-not $emptyData.StartsWith($resolvedLocal + '\', [System.StringComparison]::OrdinalIgnoreCase)) {
        throw "意外的空目录保留路径：$emptyData"
    }
    Move-Item -LiteralPath $resolvedPortableData -Destination $emptyData
    Move-Item -LiteralPath $resolvedPreserved -Destination $resolvedPortableData
    Write-Output "已恢复便携数据（模型不会进入发布 ZIP）：$portableData"
}

Write-Output $zip
Write-Output $hash
