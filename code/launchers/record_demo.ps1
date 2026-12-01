# Record the live Newton-MPM demo to an MP4 on the Desktop (headless: no window; camera follows the robot).
# Since 2026-10-13 the output is the tiled <name>_tile.mp4 (2x2 for the four course families, one label per tile,
# all from t = 0). -Sequential additionally writes the full-resolution sequential <name>.mp4.
# Usage: .\record_demo.ps1 <checkpoint.pt> <name> [dwell] [episodes=4] [-Sequential] [-Soil S1|S2] [-SoilDr "0.5 2"] [-Site jezero|gusev] [-Extra "<59/26 flags>"]     ASCII-only file.
# Dwell and episode length default to the site preset (site_preset.ps1).
# Recording runs headless (no Kit window): --headless --enable_cameras is prepended to -Extra (offscreen viewport capture verified 2026-10-11).
param(
  [Parameter(Mandatory=$true)][string]$Checkpoint,
  [Parameter(Mandatory=$true)][string]$Name,
  [string]$Dwell = "",
  [int]$Episodes = 4,
  [string]$SoilDr = "",
  [string]$Soil = "S1",
  [string]$Site = "jezero",
  [string]$Extra = "",
  [switch]$Sequential
)
$folder = Join-Path ([Environment]::GetFolderPath("Desktop")) "mars_recording"
New-Item -ItemType Directory -Force -Path $folder | Out-Null
$stamp = Get-Date -Format "MMdd_HHmm"
$out = Join-Path $folder ("mars_" + $Name + "_" + $stamp + ".mp4")
# No waypoint jitter in recordings: +-0.5 m lateral jitter is as large as the W zigzag and
# blurs the course families into each other on video (eval and training keep it).
$live = @{ Checkpoint = $Checkpoint; Episodes = $Episodes; Follow = $true; Record = $out; SoilDr = $SoilDr; Soil = $Soil; Site = $Site; Extra = ("--headless --enable_cameras --waypoint-jitter-m 0 0 " + $(if ($Sequential) { "--record-sequential " } else { "" }) + $Extra).Trim() }
if ($PSBoundParameters.ContainsKey("Dwell")) { $live.Dwell = $Dwell }
& C:\IsaacLab\dev\live_demo.ps1 @live
$tile = $out -replace "\.mp4$", "_tile.mp4"
Write-Output "VIDEO: $(if ($Episodes -ge 2) { $tile } else { $out })"
if ($Sequential -and $Episodes -ge 2) { Write-Output "VIDEO_SEQ: $out" }
