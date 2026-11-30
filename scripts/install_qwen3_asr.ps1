param(
    [Parameter(Mandatory = $true)][string]$RuntimeDirectory,
    [string]$UvExecutable = 'uv'
)
$ErrorActionPreference = 'Stop'
$runtimeTarget = [IO.Path]::GetFullPath($RuntimeDirectory)
New-Item -ItemType Directory -Force -Path $runtimeTarget | Out-Null
$env:PYTHONUTF8 = '1'
$env:PYTHONIOENCODING = 'utf-8'
# Keep Python, torch and Transformers in this runtime, not the GUI/IndexTTS env.
$env:UV_PYTHON_INSTALL_DIR = Join-Path $runtimeTarget 'python'
& $UvExecutable python install --no-bin --no-registry '3.11.15'
if ($LASTEXITCODE -ne 0) { throw 'Qwen3-ASR Python installation failed.' }
$basePython = (& $UvExecutable python find --managed-python '3.11.15').Trim()
if ($LASTEXITCODE -ne 0) { throw 'Cannot locate Qwen3-ASR Python.' }
$venv = Join-Path $runtimeTarget '.venv'
& $UvExecutable venv --allow-existing --relocatable --python $basePython $venv
if ($LASTEXITCODE -ne 0) { throw 'Qwen3-ASR isolated environment failed.' }
$runtimePython = Join-Path $venv 'Scripts\python.exe'
& $UvExecutable pip install --python $runtimePython --index-url https://download.pytorch.org/whl/cu128 'torch==2.8.0'
if ($LASTEXITCODE -ne 0) { throw 'Qwen3-ASR CUDA torch installation failed.' }
& $UvExecutable pip install --python $runtimePython 'transformers==5.15.0' 'numpy==1.26.4' 'soundfile==0.13.1'
if ($LASTEXITCODE -ne 0) { throw 'Qwen3-ASR Transformers installation failed.' }
& $runtimePython -X utf8 (Join-Path $PSScriptRoot 'qwen3_asr_worker.py') --check-runtime --runtime-root $runtimeTarget
if ($LASTEXITCODE -ne 0) { throw 'Qwen3-ASR runtime CUDA validation failed.' }
Write-Output "Qwen3-ASR ready: $runtimeTarget (model files untouched)"
