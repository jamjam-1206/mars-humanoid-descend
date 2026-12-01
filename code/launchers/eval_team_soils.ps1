# One-off: evaluate a checkpoint under several team soil conditions in sequence (S1 = calibrated sand, S15 = midpoint,
# S2 = typical soil; see $teamSoil in site_preset.ps1). Waits until the checkpoint exists and no train/eval/record
# process is running, so it can be started detached right after a training launch.
# Usage: eval_team_soils.ps1 <ckpt> <name> [-Soils S1,S15,S2]   -> eval_<name>_<soil>_<shape>.log, teamsoil_<name>.log
# ASCII-only file.
param(
  [Parameter(Mandatory=$true)][string]$Checkpoint,
  [Parameter(Mandatory=$true)][string]$Name,
  [string[]]$Soils = @("S1", "S15", "S2")
)
$Soils = @($Soils -split ",")
$root = "C:\CAPSTONE\terrain\output\slope_course"
$log = "$root\teamsoil_$Name.log"
function Say($msg) { "$(Get-Date -Format 'MM-dd HH:mm') $msg" | Out-File -Append -Encoding utf8 $log }
function Busy { @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match '27_train_escape_vec|55_eval_course|59_live_demo' }).Count -gt 0 }
Say "start: $Checkpoint, soils $($Soils -join ',')"
while (-not (Test-Path $Checkpoint) -or (Busy)) { Start-Sleep 120 }
foreach ($s in $Soils) {
  Say "$s start"
  & C:\IsaacLab\dev\eval_course.ps1 -Checkpoint $Checkpoint -Name "${Name}_$s" -Episodes 10 -Soil $s -Site gusev -YawJitter 15 -PerShape -Extra "--waypoint-end-on-hold 10" | Out-Null
  while (Busy) { Start-Sleep 60 }
}
Say "end"
