param(
    [Parameter(Mandatory = $true)][string]$RuntimeDirectory,
    [Parameter(Mandatory = $true)][string]$ModelDirectory,
    [Parameter(Mandatory = $true)][string]$SeparationCache,
    [string]$UvExecutable = 'uv',
    [string]$PythonExecutable = '3.11'
)
$ErrorActionPreference = 'Stop'
$runtimeTarget = [System.IO.Path]::GetFullPath($RuntimeDirectory)
if ($runtimeTarget -match '[^\x00-\x7F]') {
    throw 'IndexTTS text normalization requires an ASCII runtime path on Windows.'
}
$revision = 'd9e41aac89fd00b3d71497fddb287b7f24613712'
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
$env:UV_PYTHON_INSTALL_DIR = Join-Path $runtimeTarget 'managed-python'
if (-not (Test-Path -LiteralPath (Join-Path $runtimeTarget 'indextts\infer_v2_5.py'))) {
    if (Test-Path -LiteralPath $runtimeTarget) {
        if (Get-ChildItem -LiteralPath $runtimeTarget -Force) {
            throw "Refusing to overwrite a nonempty runtime directory: $runtimeTarget"
        }
    }
    & git clone https://github.com/index-tts/index-tts.git $runtimeTarget
    if ($LASTEXITCODE -ne 0) { throw 'IndexTTS clone failed.' }
    & git -C $runtimeTarget checkout --detach $revision
    if ($LASTEXITCODE -ne 0) { throw 'IndexTTS revision checkout failed.' }
}
$actualRevision = (& git -C $runtimeTarget rev-parse HEAD).Trim()
if ($actualRevision -ne $revision) { throw "Unexpected source revision: $actualRevision" }
& $UvExecutable sync --project $runtimeTarget --python $PythonExecutable --no-dev --no-editable
if ($LASTEXITCODE -ne 0) { throw 'IndexTTS dependency installation failed.' }
$runtimePython = Join-Path $runtimeTarget '.venv\Scripts\python.exe'
# OpenCV 4.9 is built against NumPy 1.x; use the compatible wheel on Windows.
& $UvExecutable pip install --python $runtimePython 'demucs==4.0.1' 'numpy==1.26.4'
if ($LASTEXITCODE -ne 0) { throw 'Demucs dependencies failed.' }
& $runtimePython -X utf8 -u (Join-Path $PSScriptRoot 'download_index_tts.py') --model-dir $ModelDirectory
if ($LASTEXITCODE -ne 0) { throw 'Model download failed; rerun to resume.' }
& $runtimePython -X utf8 -u (Join-Path $PSScriptRoot 'check_index_tts_runtime.py') --runtime-root $runtimeTarget --model-dir $ModelDirectory --separation-cache $SeparationCache
if ($LASTEXITCODE -ne 0) { throw 'Runtime validation failed.' }
Write-Output "IndexTTS-2.5 ready: $runtimeTarget"
