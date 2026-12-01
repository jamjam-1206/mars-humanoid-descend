# Resume the S1 course training from the newest checkpoint as a DETACHED process (no 2 h tool limit).
# Usage: .\resume_s1_detached.ps1 [iterations] [num_envs] [-Soil S1|S2] [-Site jezero|gusev] [-YawJitter 15] [-StraightProb 0.25 -CurveProb 0.25] [-Init <ckpt>] [-Anchor <walker.pt>] [-Extra "<26/27 flags>"]
#        -> log: C:\CAPSTONE\terrain\output\slope_course\detached_<stamp>.log
# Physics = team judge flags ($teamPhys in site_preset.ps1).
# NOTE: ASCII-only file (PowerShell 5.1 + BOM-less UTF-8 trap).
param(
  [int]$Iterations = 150,
  [int]$NumEnvs = 64,
  [int]$Warmup = 0,
  [string]$Dwell = "2:3-5;4:60",
  [double]$DwellPenalty = 2.0,
  [string]$SpeedMin = "0.2",
  [string]$SpeedMax = "0.3",
  [int]$EpisodeSeconds = 80,
  [string]$SoilDr = "",
  [string]$Soil = "S1",
  [string]$Site = "jezero",
  [double]$YawJitter = 0,
  [double]$StraightProb = 0,
  [double]$CurveProb = 0,
  [string]$Init = "",
  [string]$Anchor = "terrain\output\mars_h1_walk_ft\1001_1741\model_249.pt",
  [string]$Extra = ""
)
. "$PSScriptRoot\site_preset.ps1"
if (-not $PSBoundParameters.ContainsKey("Dwell")) { $Dwell = $siteDwell }
if (-not $PSBoundParameters.ContainsKey("EpisodeSeconds")) { $EpisodeSeconds = $siteSeconds }
$dwellArgs = @()
if ($Dwell -ne "") { $dwellArgs = @("--waypoint-dwell", $Dwell, "--waypoint-dwell-drift-penalty", "$DwellPenalty") }
if ($SoilDr -ne "") { $dwellArgs += @("--soil-yield-dr") + ($SoilDr -split " ") }
$dwellArgs += $soilArgs
if ($Extra -ne "") { $dwellArgs += ($Extra -split " ") }
$dwellArgs += @("--walk-yaw-jitter-deg", "$YawJitter", "--waypoint-straight-prob", "$StraightProb", "--waypoint-curve-prob", "$CurveProb") + $siteArgs
$root = "C:\CAPSTONE\terrain\output\slope_course"
if ($Init -ne "") {
  $ckpt = Get-Item $Init
} else {
  $run = Get-ChildItem $root -Directory | Where-Object { $_.Name -match '^\d{4}_\d{4}$' } | Sort-Object Name | Select-Object -Last 1
  $ckpt = Get-ChildItem $run.FullName -Filter "model_*.pt" | Sort-Object { [int]($_.BaseName -replace "model_", "") } | Select-Object -Last 1
}
if (-not $ckpt) { Write-Error "no checkpoint found"; exit 1 }
$stamp = Get-Date -Format "MMdd_HHmm"
$log = Join-Path $root "detached_$stamp.log"
Write-Output "resuming from $($ckpt.FullName) -> log $log"
$py = "C:\IsaacLab\_isaac_sim\kit\python\python.exe"
$argList = @(
  "terrain\scripts\27_train_escape_vec.py", "--num-envs", "$NumEnvs", "--iterations", "$Iterations", "--critic-warmup-iterations", "$Warmup", "--learning-rate", "1e-4",
  "--task", "walk", "--walk-command-mode", "waypoint", "--waypoint-zigzag-m", "1.5", "--waypoint-jitter-m", "0.5", "0.3", "--waypoint-rotate-deg", "30", "--waypoint-speed-range", "$SpeedMin", "$SpeedMax", "--waypoint-cross-track-penalty", "0.5", "--waypoint-creep", "0.2", "--waypoint-creep-goal",
  "--walk-reward-mode", "multiplicative", "--walk-onfeet", "feet", "--walk-track-width", "0.15", "--walk-air-penalty", "0", "--walk-foot-balance-penalty", "0.5", "--composure-weight", "0.3",
  "--episode-seconds", "$EpisodeSeconds",
  "--init-checkpoint", $ckpt.FullName,
  "--anchor-checkpoint", $Anchor, "--anchor-weight", "0.1",
  "--log-dir", "terrain\output\slope_course"
) + $teamPhys + $dwellArgs
Start-Process -FilePath $py -ArgumentList $argList -WorkingDirectory "C:\CAPSTONE" -WindowStyle Hidden -RedirectStandardOutput $log -RedirectStandardError "$log.err"
Write-Output "started (detached). Watch: Get-Content $log -Tail 20 -Wait"
