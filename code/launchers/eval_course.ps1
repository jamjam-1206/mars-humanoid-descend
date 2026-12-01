# Course evaluation (55) with the same course settings as training. Writes a log per run and prints the summary.
# Usage: .\eval_course.ps1 <checkpoint.pt> <name> [dwell] [episodes=20] [-EpisodeSeconds N] [-Soil S1|S2] [-SoilDr "0.5 2"] [-Site jezero|gusev] [-YawJitter 15] [-PerShape]
#   -PerShape: <episodes> per course family (straight, S, V, W), all 4x<episodes> side by side in one
#   vectorized run (env e gets family e % 4) -> eval_<name>.log with a per-family tally.
#   Dwell and episode length default to the site preset (site_preset.ps1).     ASCII-only file.
# Physics = team judge flags ($teamPhys in site_preset.ps1). Run it ALONE (not alongside a recording).
param(
  [Parameter(Mandatory=$true)][string]$Checkpoint,
  [Parameter(Mandatory=$true)][string]$Name,
  [string]$Dwell = "2:3-5;4:60",
  [int]$Episodes = 20,
  [int]$EpisodeSeconds = 80,
  [string]$SoilDr = "",
  [string]$Soil = "S1",
  [string]$Extra = "",
  [string]$Site = "jezero",
  [double]$YawJitter = 0,
  [switch]$PerShape
)
. "$PSScriptRoot\site_preset.ps1"
if (-not $PSBoundParameters.ContainsKey("Dwell")) { $Dwell = $siteDwell }
if (-not $PSBoundParameters.ContainsKey("EpisodeSeconds")) { $EpisodeSeconds = $siteSeconds }
Set-Location C:\CAPSTONE
$env:PYTHONIOENCODING = "utf-8"
$dwellArgs = @("--walk-yaw-jitter-deg", "$YawJitter")
if ($Dwell -ne "") { $dwellArgs += @("--waypoint-dwell", $Dwell) }
if ($SoilDr -ne "") { $dwellArgs += @("--soil-yield-dr") + ($SoilDr -split " ") }
$dwellArgs += $soilArgs
if ($Extra -ne "") { $dwellArgs += ($Extra -split " ") }
if ($PerShape) { $dwellArgs += @("--waypoint-shape", "straight,S,V,W"); $Episodes = 4 * $Episodes }
$log = "C:\CAPSTONE\terrain\output\slope_course\eval_$Name.log"
& C:\IsaacLab\_isaac_sim\kit\python\python.exe terrain\scripts\55_eval_course.py --checkpoint $Checkpoint --episodes $Episodes --episode-seconds $EpisodeSeconds --report-every 500 --walk-command-mode waypoint --waypoint-zigzag-m 1.5 --waypoint-jitter-m 0.5 0.3 --waypoint-rotate-deg 30 --waypoint-speed-range 0.2 0.3 --waypoint-creep 0.2 --waypoint-creep-goal --walk-onfeet feet @teamPhys @siteArgs @dwellArgs *> $log
Write-Output "== $log"
Get-Content $log | Where-Object { $_ -match "^\s*ep |==|[0-9]+/[0-9]+|m/s|cross-track|m, |m  \(" } | Out-String -Width 400
