$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath 'D:\Transportation Big Data'
$log = 'D:\Transportation Big Data\highway_search\jobs\paper_land_resume001.log'
$stderrLog = 'D:\Transportation Big Data\highway_search\jobs\paper_land_resume001.stderr.log'
$arguments = '-d Ubuntu-24.04 -- /home/gollie/.venvs/qwen3-trip-chain/bin/python -u "/mnt/d/Transportation Big Data/highway_search/experiment/resume.py"'
$trainingProcess = Start-Process -FilePath 'C:\Windows\System32\wsl.exe' -ArgumentList $arguments -WindowStyle Hidden -Wait -PassThru -RedirectStandardOutput $log -RedirectStandardError $stderrLog
$code = $trainingProcess.ExitCode
@{ exit_code=$code; finished=(Get-Date).ToString('o') } | ConvertTo-Json | Set-Content -LiteralPath 'D:\Transportation Big Data\highway_search\jobs\paper_land_resume001_exit.json'
exit $code
