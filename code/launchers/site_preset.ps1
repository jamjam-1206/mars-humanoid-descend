# Site presets shared by eval_course / resume_s1_detached / live_demo (dot-source after setting $Site).
# Sets $siteArgs (snapshot, terrain, start, downhill heading, base course, env pitch), $siteDwell, $siteSeconds.
# ASCII-only file.
$crop = "C:\CAPSTONE\terrain\mars_terrain\mars_real_terrain_env\usd\crop30m"
# Team physics (terrain\team_setup\common.ps1 $JUDGE, 2026-10-11): one MPM step per frame with forward collider
# velocity, project stabilisers off (damping 1.0, speed cap 1e5), URDF motor limits with saturation 1.5, every
# link touches the sand, height scan from the sand surface, sand window on the pelvis. Soil condition S1 = the
# calibrated team sand (no flag); S2 = "--soil-yield-scale 2 --soil-young-scale 2 --soil-cohesion-pa 1000" (pass via -Extra).
# Soil standard since 2026-10-16: S1 = the calibrated team sand (no flag, default), S2 = typical soil. Pick with -Soil.
$teamSoil = @{ S1 = @(); S15 = @("--soil-yield-scale", "1.5", "--soil-young-scale", "1.5", "--soil-cohesion-pa", "500"); S2 = @("--soil-yield-scale", "2", "--soil-young-scale", "2", "--soil-cohesion-pa", "1000") }
if (-not (Get-Variable Soil -ErrorAction SilentlyContinue)) { $Soil = "S1" }
if (-not $teamSoil.ContainsKey($Soil)) { throw "unknown -Soil $Soil (S1, S15 or S2)" }
$soilArgs = $teamSoil[$Soil]
$teamPhys = @("--mpm-substeps", "1", "--mpm-collider-velocity", "forward", "--particle-damping", "1.0", "--particle-speed-cap", "1e5", "--effort-limits", "urdf", "--velocity-limits", "urdf", "--motor-saturation-ratio", "1.5", "--soil-contact-links", "all", "--scan-source", "surface", "--window-center", "root")
if ($Site -eq "gusev") {
  # gusev_highland: start (-1.7,-6.7), downhill yaw 38.1 deg, 13.5 m / 7 points, slope 20.7-28.5 deg (mean 24.7).
  # Pitch 32: the walk guard is pitch/2 - 0.5 per axis, and a rotated 13.5 m course reaches ~15 m.
  # Bed = team release bed (terrain\release\walk\flat_snap_irregular_s11.pkl, 12.5 mm, 250,946 particles) relocated
  # with 60 to this site (2026-10-12). The 25 mm bed used up to stage 3 is gusev_highland_slope25_start.pkl.
  # Mid dwell on the 3rd, 4th or 5th point (index 2/3/4), one drawn uniformly per episode (--waypoint-dwell-pick).
  $siteArgs = @("--snapshot-path", "terrain\output\escape_env\gusev_highland_slope25_start_fine.pkl", "--terrain-usd", "$crop\gusev_spirit_rough_columbia_hills_highland_1024px_stride2_crop30m_r930c800_env.usd", "--site-xy", "-1.7", "-6.7", "--walk-yaw-deg", "38.1", "--waypoints=0,0;1.770,1.389;3.540,2.778;5.310,4.167;7.080,5.556;8.850,6.946;10.620,8.335", "--env-pitch", "32", "--waypoint-dwell-pick", "2,3,4")
  # 2026-10-13 (stage 5): mid dwell 3-10 s and 150 s episodes, shared by training, eval and recording.
  $siteDwell = "2:3-10;3:3-10;4:3-10;6:60"
  $siteSeconds = 150
} else {
  $siteArgs = @("--snapshot-path", "terrain\output\escape_env\jezero_slope16_start.pkl", "--terrain-usd", "$crop\jezero_neretva_neretva_center_1024px_stride2_crop30m_r120c820_env.usd", "--site-xy", "-10.0", "-3.1", "--walk-yaw-deg", "-88", "--waypoints=0,0;0.1,-2.25;0.2,-4.5;0.3,-6.75;0.4,-9.0", "--env-pitch", "22")
  $siteDwell = "2:3-5;4:60"
  $siteSeconds = 80
}
