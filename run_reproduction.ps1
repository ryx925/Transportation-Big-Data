param(
    [int]$Episodes = 500,
    [int]$Size = 20,
    [int]$Agents = 3,
    [int]$TrainEvery = 1,
    [string]$Output = 'outputs/paper_20x20',
    [string[]]$Variants = @('improved'),
    [string]$Python = 'C:\Users\24171\anaconda3\envs\myenv\python.exe'
)
Set-Location -LiteralPath $PSScriptRoot
& $Python -X utf8 -m coverage_repro.run --episodes $Episodes --size $Size --agents $Agents --train-every $TrainEvery --output $Output --variants @Variants
exit $LASTEXITCODE
