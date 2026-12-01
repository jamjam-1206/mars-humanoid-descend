# One-off chain (2026-10-18, user's choice "1 then 3"): record the 5e policy (tiled, S1) -> train 5i from 5e with the
# two-soil curriculum (S1, 25 % of envs S2 per reset) -> S1 eval (pipeline.ps1) -> S2 eval (eval_team_soils.ps1).
# Log: slope_course\chain_s5i.log ("end" = all done, "STOP" = aborted). Start detached. ASCII-only file.
$root = "C:\CAPSTONE\terrain\output\slope_course"
$log = "$root\chain_s5i.log"
function Say($msg) { "$(Get-Date -Format 'MM-dd HH:mm') $msg" | Out-File -Append -Encoding utf8 $log }
function Busy { @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match '27_train_escape_vec|55_eval_course|59_live_demo' }).Count -gt 0 }
$ck5e = "$root\1016_1016\model_149.pt"
Set-Location C:\IsaacLab\dev
while (Busy) { Start-Sleep 60 }
Say "1/4 record start (5e, S1, 4 ep tiled)"
$rec = & C:\IsaacLab\dev\record_demo.ps1 -Checkpoint $ck5e -Name s5e_S1 -Episodes 4 -Soil S1 -Site gusev -Extra "--shape-cycle straight,S,V,W --walk-yaw-jitter-deg 15 --waypoint-end-on-hold 10" 2>&1
$video = ($rec | Where-Object { "$_" -match '^VIDEO: ' } | Select-Object -Last 1) -replace '^VIDEO: ', ''
Say "record done: $video (exists: $(Test-Path $video))"
while (Busy) { Start-Sleep 60 }
Say "2/4 train start (5i: 5e model_149, 150 iter, soil S1 + 25% S2 per reset)"
& C:\IsaacLab\dev\resume_s1_detached.ps1 -Iterations 150 -NumEnvs 32 -Warmup 25 -Site gusev -YawJitter 15 -StraightProb 0.25 -CurveProb 0.25 -DwellPenalty 5 -Init $ck5e -Anchor "terrain\team_setup\checkpoints\walk_sandft2_b1.pt" -Extra "--walk-fall-penalty 10 --walk-overspeed-penalty 2.0 --waypoint-goal-miss-penalty 2.0 --symmetry both --soil-mix-dr 2 2 1000 --soil-mix-prob 0.25" | ForEach-Object { Say "  $_" }
Start-Sleep 180
if (-not (Busy)) { Say "STOP: training process not found 3 min after launch"; exit 1 }
Say "3/4 pipeline start (waits for training, then S1 eval of the newest model)"
& C:\IsaacLab\dev\pipeline.ps1 -Name s5i_S1 -Site gusev -Extra "--waypoint-end-on-hold 10" | Out-Null
if (-not (Select-String -Path "$root\pipeline_s5i_S1.log" -Pattern 'eval done' -Quiet)) { Say "STOP: pipeline did not reach 'eval done' (see pipeline_s5i_S1.log)"; exit 1 }
$run = Get-ChildItem $root -Directory | Where-Object { $_.Name -match '^\d{4}_\d{4}$' } | Sort-Object Name | Select-Object -Last 1
$ckpt = (Get-ChildItem $run.FullName -Filter "model_*.pt" | Sort-Object { [int]($_.BaseName -replace "model_", "") } | Select-Object -Last 1).FullName
Say "4/4 S2 eval start ($ckpt)"
& C:\IsaacLab\dev\eval_team_soils.ps1 -Checkpoint $ckpt -Name s5i -Soils S2 | Out-Null
Say "end"
