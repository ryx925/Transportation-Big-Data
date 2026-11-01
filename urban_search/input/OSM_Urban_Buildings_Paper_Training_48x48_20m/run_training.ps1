param([switch]$Smoke, [int]$Steps = 0, [string]$Python = '')
$ErrorActionPreference = 'Stop'
if (-not $Python) {
    $taskRoot = Split-Path (Split-Path $PSScriptRoot -Parent) -Parent
    $localRuntime = Join-Path $taskRoot 'work/train_runtime/Scripts/python.exe'
    if (Test-Path -LiteralPath $localRuntime) { $Python = $localRuntime } else { $Python = 'python' }
}
$trainingArgs = @('train.py')
if ($Smoke) { $trainingArgs += '--smoke' }
if ($Steps -gt 0) { $trainingArgs += @('--steps', "$Steps") }
Push-Location $PSScriptRoot
try {
    & $Python @trainingArgs
    if ($LASTEXITCODE -ne 0) { throw "Training exited with code $LASTEXITCODE" }
} finally { Pop-Location }
