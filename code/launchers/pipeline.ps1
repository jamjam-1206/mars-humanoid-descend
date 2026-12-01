# One-shot unattended eval -> record after a training run. Runs on its own (start it detached), independent of any Claude session.
# Usage (detached):
#   Start-Process powershell -WindowStyle Hidden -ArgumentList @('-NoProfile','-ExecutionPolicy','Bypass','-File','C:\IsaacLab\dev\pipeline.ps1','-Name','s4_model299','-Site','gusev')
# 1. waits while any training (27), evaluation (55) or live/record (59) process is running
# 2. checkpoint: -Checkpoint, else the newest slope_course run's highest model_N
# 3. eval per course family (eval_course.ps1 -PerShape, -Episodes each, -SoilDr, -YawJitter) unless all 4 logs are complete
# 4. only with -Record: record_demo.ps1, one episode per course family (straight, S, V, W), same soil DR / start
#    yaw as eval, output = the 2x2 tiled <name>_tile.mp4 (add -Sequential there for the sequential MP4)
# Then it exits. It never starts training; results are reported in the Claude chat (eval log + this log).
# -AutoResume N: if training exits without '[train] done', relaunch its own command line from the dead run's newest
#   model_N for the remaining iterations (up to N times), then go on to eval. Default = wait -> eval -> end (no
#   recording); -Record adds the recording step.
# -SkipEval: record only (e.g. after a curriculum stage). -Extra: 26 env flags for eval and record (e.g. "--terrain-slope-scale 0.77").
# ASCII-only file.
param(
  [Parameter(Mandatory=$true)][string]$Name,
  [string]$Site = "jezero",
  [string]$Checkpoint = "",
  [int]$Episodes = 10,
  [double]$YawJitter = 15,
  [string]$SoilDr = "",
  [string]$Soil = "S1",
  [int]$RecordEpisodes = 4,
  [switch]$SkipEval,
  [switch]$Record,
  [int]$AutoResume = 0,
  [string]$Extra = ""
)
$root = "C:\CAPSTONE\terrain\output\slope_course"
$plog = Join-Path $root "pipeline_$Name.log"
function Say($msg) { "$(Get-Date -Format 'MM-dd HH:mm') $msg" | Out-File -Append -Encoding utf8 $plog }
function Busy { @(Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match '27_train_escape_vec|55_eval_course|59_live_demo' }).Count -gt 0 }

Say "start (site $Site, auto-resume up to $AutoResume)"
$train = $null; $restarts = 0
while ($true) {
  while (Busy) {
    $p = Get-CimInstance Win32_Process -Filter "Name='python.exe'" | Where-Object { $_.CommandLine -match '27_train_escape_vec' } | Select-Object -First 1
    if ($p) { $train = $p }
    Start-Sleep 60
  }
  Say "no train/eval/record process running"
  if ($Checkpoint -ne "") { break }
  # A training process can vanish without a traceback (2026-10-08: died at iter 20 and the
  # chain evaluated model_0). Only go on if the newest training log says it finished.
  $tlog = Get-ChildItem $root -Filter "detached_*.log" | Sort-Object LastWriteTime | Select-Object -Last 1
  if (Select-String -Path $tlog.FullName -Pattern '\[train\] done' -Quiet) { break }
  if ($restarts -ge $AutoResume -or -not $train) {
    Say "STOP: $($tlog.Name) has no '[train] done' -- training did not finish ($restarts restarts); no eval/record"
    exit 1
  }
  # Resume the dead run: same command line, newest checkpoint of the dead run, remaining iterations.
  $cmd = $train.CommandLine
  $iters = [int]([regex]::Match($cmd, '--iterations (\d+)').Groups[1].Value)
  $ckpt = [regex]::Match($cmd, '--init-checkpoint (\S+)').Groups[1].Value; $n = 0
  $run = Get-ChildItem $root -Directory | Where-Object { $_.Name -match '^\d{4}_\d{4}$' -and $_.CreationTime -ge $train.CreationDate.AddMinutes(-1) } | Sort-Object Name | Select-Object -Last 1
  $m = if ($run) { Get-ChildItem $run.FullName -Filter "model_*.pt" | Sort-Object { [int]($_.BaseName -replace "model_", "") } | Select-Object -Last 1 }
  if ($m) { $ckpt = $m.FullName; $n = [int]($m.BaseName -replace "model_", "") }
  $left = $iters - $n
  if ($left -lt 5) { Say "training died after model_$n of $iters -- treating $ckpt as final"; $Checkpoint = $ckpt; break }
  $restarts++
  $m2 = [regex]::Match($cmd, '^\s*"?([^"]+?python\.exe)"?\s+(.*)$')
  $newArgs = $m2.Groups[2].Value -replace '--iterations \d+', "--iterations $left" -replace '--init-checkpoint \S+', "--init-checkpoint $ckpt" -replace '--critic-warmup-iterations \d+', '--critic-warmup-iterations 0'
  $log = Join-Path $root "detached_$(Get-Date -Format 'MMdd_HHmm').log"
  Say "RESUME $restarts/${AutoResume}: $($tlog.Name) died without '[train] done'; restarting from $ckpt for $left iterations -> $(Split-Path $log -Leaf)"
  Start-Process -FilePath $m2.Groups[1].Value -ArgumentList $newArgs -WorkingDirectory "C:\CAPSTONE" -WindowStyle Hidden -RedirectStandardOutput $log -RedirectStandardError "$log.err"
  $train = $null
  Start-Sleep 120
}

if ($Checkpoint -eq "") {
  $run = Get-ChildItem $root -Directory | Where-Object { $_.Name -match '^\d{4}_\d{4}$' } | Sort-Object Name | Select-Object -Last 1
  $Checkpoint = (Get-ChildItem $run.FullName -Filter "model_*.pt" | Sort-Object { [int]($_.BaseName -replace "model_", "") } | Select-Object -Last 1).FullName
}
Say "checkpoint $Checkpoint"

# Eval: $Episodes per course family (straight, S, V, W), all side by side in one vectorized run.
# A finished log carries the tally lines "   n/<4*Episodes>".
$elog = Join-Path $root "eval_$Name.log"
$done = (Test-Path $elog) -and (Select-String -Path $elog -Pattern "\s\d+/$(4 * $Episodes)\s*$" -Quiet)
if ($SkipEval) { Say "eval skipped (-SkipEval)" } elseif ($done) { Say "eval log already complete, skipping eval" } else {
  Say "eval start (per shape x $Episodes ep in one vectorized run, soil $Soil, DR '$SoilDr', start yaw +-$YawJitter)"
  & C:\IsaacLab\dev\eval_course.ps1 -Checkpoint $Checkpoint -Name $Name -Episodes $Episodes -SoilDr $SoilDr -Soil $Soil -Site $Site -YawJitter $YawJitter -PerShape -Extra $Extra | Out-Null
  Say "eval done"
}

if (-not $Record) { Say "record skipped (default; pass -Record to record)"; Say "end (one pass; nothing else is started)"; exit 0 }
Say "record start ($RecordEpisodes ep, tiled output)"
$recExtra = ("--shape-cycle straight,S,V,W --walk-yaw-jitter-deg $YawJitter " + $Extra).Trim()
$rec = & C:\IsaacLab\dev\record_demo.ps1 -Checkpoint $Checkpoint -Name $Name -Episodes $RecordEpisodes -SoilDr $SoilDr -Soil $Soil -Site $Site -Extra $recExtra 2>&1
$rec | Out-File -Encoding utf8 (Join-Path $root "record_$Name.log")
$video = ($rec | Where-Object { "$_" -match '^VIDEO: ' } | Select-Object -Last 1) -replace '^VIDEO: ', ''
Say "record done: $video (exists: $(Test-Path $video))"

Say "end (one pass; nothing else is started)"
