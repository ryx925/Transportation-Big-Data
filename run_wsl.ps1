param(
    [int]$Episodes = 500,
    [int]$Size = 20,
    [int]$Agents = 3,
    [int]$TrainEvery = 1,
    [string]$Output = 'outputs/wsl_cuda_every_step',
    [string[]]$Variants = @('improved'),
    [string]$Distribution = 'Ubuntu-24.04',
    [string]$LinuxPython = '/home/gollie/.venvs/qwen3-trip-chain/bin/python'
)
Set-Location -LiteralPath $PSScriptRoot
& wsl -d $Distribution -- $LinuxPython -u -m coverage_repro.run --device cuda --threads 1 --episodes $Episodes --size $Size --agents $Agents --train-every $TrainEvery --output $Output --variants @Variants
exit $LASTEXITCODE
