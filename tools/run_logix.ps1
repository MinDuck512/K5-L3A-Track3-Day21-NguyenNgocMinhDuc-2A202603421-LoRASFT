param(
    [ValidateSet('audit', 'train', 'compare', 'export', 'all')]
    [string]$Stage = 'all',
    [int]$TrainBatch = 1,
    [int]$EvalBatch = 4,
    [int]$ExportLimit = 30
)

$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
Set-Location -LiteralPath $repoRoot
$pythonExe = Join-Path $repoRoot '.venv\Scripts\python.exe'
if (-not (Test-Path -LiteralPath $pythonExe)) {
    throw 'Create .venv and install requirements.txt first.'
}

$env:PYTHONUTF8 = '1'
$env:PYTHONUNBUFFERED = '1'
$env:HF_HOME = Join-Path $repoRoot '.cache\huggingface'
$env:PIP_CACHE_DIR = Join-Path $repoRoot '.cache\pip'
$env:HF_HUB_DISABLE_PROGRESS_BARS = '1'
$env:TOKENIZERS_PARALLELISM = 'false'
$env:USE_HUB_KERNELS = 'NO'
$env:N21_GPU_LAYERS = '99'
$env:N21_CONTEXT = '16384'
$env:LLAMA_CPP_DIR = Join-Path $repoRoot '.llama.cpp'
New-Item -ItemType Directory -Force -Path 'results\logs' | Out-Null

function Invoke-LabStep {
    param([string]$LogName, [string[]]$PythonArgs)
    $command = '.venv/Scripts/python.exe ' + ($PythonArgs -join ' ')
    Add-Content -LiteralPath 'results\commands.txt' -Value $command -Encoding utf8
    Write-Output $command
    & $pythonExe @PythonArgs 2>&1 | Tee-Object -FilePath (Join-Path 'results\logs' $LogName)
    if ($LASTEXITCODE -ne 0) {
        throw "Step failed (exit $LASTEXITCODE): $command"
    }
}

if ($IsWindows -or $env:OS -eq 'Windows_NT') {
    Invoke-LabStep 'windows_runtime.log' @('tools/prepare_windows_runtime.py')
}

if ($Stage -in @('audit', 'all')) {
    Invoke-LabStep 'mask_everything.log' @('steps/1_mask_audit.py', '--mode', 'everything')
    Copy-Item -LiteralPath 'results\mask_audit.json' -Destination 'results\mask_everything.json'
    Invoke-LabStep 'mask_audit.log' @('steps/1_mask_audit.py')
    $pytestRoot = Join-Path $repoRoot '.cache\pytest'
    New-Item -ItemType Directory -Force -Path $pytestRoot | Out-Null
    $pytestRun = Join-Path $pytestRoot ([guid]::NewGuid().ToString('N'))
    Invoke-LabStep 'tests.log' @('-m', 'pytest', '-q', 'tests', '-p', 'no:cacheprovider', '--basetemp', $pytestRun)
}

if ($Stage -in @('train', 'all')) {
    Invoke-LabStep 'environment.log' @('tools/record_environment.py')
    & $pythonExe -c 'import torch; assert torch.cuda.is_available(), "CUDA unavailable: training stopped"; print(torch.cuda.get_device_name(0))'
    if ($LASTEXITCODE -ne 0) { throw 'CUDA check failed.' }
    Invoke-LabStep 'train_smoke.log' @('steps/2_train.py', '--smoke', '--batch', "$TrainBatch")
    Copy-Item -LiteralPath 'adapters\n21-lora-smoke\train_meta.json' -Destination 'results\train_smoke.json'
    Invoke-LabStep 'train_smoke_validation.log' @('tools/check_training.py', '--adapter', 'adapters/n21-lora-smoke', '--meta', 'results/train_smoke.json', '--out', 'results/train_smoke_validation.json')
    Invoke-LabStep 'train.log' @('steps/2_train.py', '--batch', "$TrainBatch")
    Copy-Item -LiteralPath 'adapters\n21-lora\train_meta.json' -Destination 'results\train.json'
    Invoke-LabStep 'train_validation.log' @('tools/check_training.py', '--adapter', 'adapters/n21-lora', '--meta', 'results/train.json', '--out', 'results/train_validation.json')
}

if ($Stage -in @('compare', 'all')) {
    Invoke-LabStep 'compare.log' @('steps/3_compare.py', '--adapter', 'adapters/n21-lora', '--batch', "$EvalBatch")
    Invoke-LabStep 'compare_validation.log' @('tools/check_comparison.py')
}

if ($Stage -in @('export', 'all')) {
    $serverBins = @(Get-ChildItem -LiteralPath '.llama-bin' -Recurse -Filter 'llama-server.exe')
    $quantizeBins = @(Get-ChildItem -LiteralPath '.llama-bin' -Recurse -Filter 'llama-quantize.exe')
    if (-not $serverBins.Count -or -not $quantizeBins.Count) {
        throw 'Install llama.cpp b12977 Windows binaries in .llama-bin first.'
    }
    $binaryDirs = @($serverBins[0].DirectoryName, $quantizeBins[0].DirectoryName) | Select-Object -Unique
    $env:PATH = ($binaryDirs -join [IO.Path]::PathSeparator) + [IO.Path]::PathSeparator + $env:PATH
    Invoke-LabStep 'export.log' @('steps/4_export.py', '--adapter', 'adapters/n21-lora', '--limit', "$ExportLimit")
}
