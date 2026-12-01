# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""LIVE demo: run the policy in the Newton-MPM course env inside Isaac Sim and watch it.

Not a recording. The vectorised env (26, one robot) steps the Newton rigid +
implicit-MPM physics in this very process while Isaac Sim renders: Newton's
USD viewer is pointed at the stage Kit has open (``Sdf.Layer.Find`` hands it
the live layer), every step is written at time code 0 and overwritten by the
next, so the viewport always shows the current physics state. The team's
Mars env USD (terrain material + rocks) is composited under the robot with the
site offset, the recorder's flat DTM patch is hidden, lights are set for RTX,
and a camera follows the robot down the course.

With ``--record`` and several episodes the accepted episodes are tiled into
``<name>_tile.mp4`` (grid, one label per tile, all from t = 0), so the course
families recorded through ``--shape-cycle`` sit on one screen. The sequential
full-resolution MP4 is only written with ``--record-sequential``.

Launch through Isaac Lab's python (Kit GUI):
    C:\\IsaacLab\\isaaclab.bat -p terrain/scripts/59_live_demo.py --checkpoint <model.pt> \\
        --snapshot-path <snap.pkl> --episodes 3 --episode-seconds 45 \\
        --walk-command-mode waypoint "--waypoints=..." ...   (same course args as 27/55)
"""

from __future__ import annotations

import argparse
import importlib.util
import math
import sys
import tempfile
from pathlib import Path
from types import ModuleType

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--checkpoint", type=Path, required=True)
parser.add_argument("--snapshot-path", type=Path, required=True)
parser.add_argument("--episodes", type=int, default=3)
parser.add_argument("--episode-seconds", type=float, default=45.0)
parser.add_argument("--no-follow", action="store_true", help="static camera instead of following the robot")
parser.add_argument("--sun", type=float, default=3000.0)
parser.add_argument("--dome", type=float, default=1500.0)
parser.add_argument("--textures", type=Path, default=Path(r"C:\CAPSTONE\terrain\output\slope_course\textures"))
parser.add_argument("--debug-dump", type=int, default=0, help="after N steps, export the live stage to slope_course/live_dump.usd and print a prim summary")
parser.add_argument("--record", type=Path, default=None, help="capture the viewport every --record-every steps and encode this MP4 when done")
parser.add_argument("--record-every", type=int, default=2, help="sim steps per captured frame (2 -> 25 fps at the 50 Hz control rate)")
parser.add_argument("--record-sequential", action="store_true", help="also encode the episodes one after another into --record itself (default: only the tiled <stem>_tile.mp4 when there are 2+ episodes)")
parser.add_argument("--shape-cycle", default="", help="comma list of course families, one per episode in turn (e.g. straight,S,V,W); empty keeps --waypoint-shape")
AppLauncher.add_app_launcher_args(parser)
cli, passthrough = parser.parse_known_args()
cli.headless = bool(getattr(cli, "headless", False))  # --headless: no Kit window (offscreen capture)
if not getattr(cli, "visualizer", None):
    cli.visualizer = ["kit"]

app_launcher = AppLauncher(cli)
simulation_app = app_launcher.app

import numpy as np  # noqa: E402
import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402
import torch  # noqa: E402
from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux  # noqa: E402

SCRIPTS = Path(__file__).resolve().parent


def load_by_path(name: str, filename: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / filename)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def main() -> None:
    VEC = load_by_path("escape_env_vec", "26_escape_env_vec.py")
    RECORD = load_by_path("record_successes", "28_record_successes.py")
    from newton.viewer import ViewerUSD

    env_args = VEC.build_args(
        ["--num-envs", "1", "--episode-seconds", str(cli.episode_seconds), "--task", "walk"] + passthrough
    )
    env_args.snapshot_path = cli.snapshot_path
    env = VEC.EscapeEnvVec(env_args)
    policy, hidden = RECORD.load_policy(cli.checkpoint, str(env.device))
    print(f"[live] checkpoint: {cli.checkpoint} (hidden {hidden})")

    # Kit draws what a stage contains when it is OPENED, and it tracks edits to
    # prims that already exist; prims created afterwards through pxr were
    # listed in the Stage panel but never rendered (measured, with and without
    # the Fabric scene delegate). So the whole scene -- robot prototypes and
    # instances at their start pose, particles, the Mars USD, lights, camera --
    # is authored to a file FIRST, Kit opens that file, and from then on every
    # step only rewrites attributes of existing prims (poses, particle
    # positions, camera), which is the same path Isaac Lab's USD output uses.
    stage_path = (Path(tempfile.gettempdir()) / "mars_live_demo.usd").resolve()
    if stage_path.exists():
        stage_path.unlink()
    viewer = ViewerUSD(stage_path.as_posix(), fps=int(round(1.0 / VEC.CONTROL_DT)), num_frames=None)
    viewer.show_particles = True  # ViewerUSD hides the MPM particles unless asked (07 does the same)
    viewer.set_model(env.model)
    stage = viewer.stage
    print("[live] model populated (offline stage)", flush=True)

    # --- composite the team's Mars USD under the robot, hide the flat DTM patch
    terrain = Path(env_args.terrain_usd).expanduser().resolve()
    site = np.asarray(env.site_xy, dtype=float)
    tx = UsdGeom.Xform.Define(stage, "/root/MarsTerrain")
    tx.ClearXformOpOrder()
    # --terrain-slope-scale squashes the physics relief about the site height;
    # squash the shown terrain the same way (z' = z0 + k (z - z0)).
    k = float(getattr(env_args, "terrain_slope_scale", 1.0))
    tx.AddTranslateOp().Set(Gf.Vec3d(-site[0], -site[1], (1.0 - k) * env.slope_z0))
    if k != 1.0:
        tx.AddScaleOp().Set(Gf.Vec3f(1.0, 1.0, k))
    tx.GetPrim().GetReferences().AddReference(terrain.as_posix(), "/World")
    # The recorder's flat DTM patch and ground box are the model's static
    # shapes (not attached to a body). They are drawn as instances under
    # /root/model/shapes/shape_<i>, and log_state re-samples their visibility
    # every frame, so they have to be re-hidden after every log_state.
    static_shape_ids = [int(i) for i in np.flatnonzero(env.model.shape_body.numpy() < 0)]
    static_groups = [f"/root/model/shapes/shape_{i}" for i in static_shape_ids]
    print(f"[live] hiding recorder terrain shapes {static_shape_ids} (team USD shown instead)", flush=True)

    def hide_static_shapes() -> None:
        for path in static_groups:
            prim = stage.GetPrimAtPath(path)
            if prim:
                UsdGeom.Imageable(prim).GetVisibilityAttr().Set(UsdGeom.Tokens.invisible, 0)

    # --- lights (Isaac Sim RTX scale) and a starfield dome if the texture exists
    sun = UsdLux.DistantLight.Define(stage, "/root/Sky/Sun")
    sun.CreateIntensityAttr().Set(cli.sun)
    sun.CreateAngleAttr().Set(0.53)
    sun.CreateColorAttr().Set(Gf.Vec3f(1.0, 0.86, 0.72))
    UsdGeom.Xformable(sun.GetPrim()).AddRotateXYZOp().Set(Gf.Vec3f(-35.0, 0.0, 35.0))
    dome = UsdLux.DomeLight.Define(stage, "/root/Sky/Starfield")
    dome.CreateIntensityAttr().Set(cli.dome)
    star = cli.textures / "starfield.png"
    if star.is_file():
        dome.CreateTextureFileAttr().Set(Sdf.AssetPath(star.as_posix()))
        try:
            dome.CreateTextureFormatAttr().Set(UsdLux.Tokens.latlong)
        except Exception:
            pass

    # --- camera: behind-left of the robot, looking down the course
    cam = UsdGeom.Camera.Define(stage, "/root/DemoCamera")
    cam.CreateFocalLengthAttr().Set(24.0)
    cam.CreateClippingRangeAttr().Set(Gf.Vec2f(0.05, 2000.0))
    cam.ClearXformOpOrder()
    cam_op = cam.AddTransformOp()
    wps = env._wp_env[0] if env._wp_env is not None else None
    if wps is not None:
        g = wps[-1].tolist()
        n = math.hypot(g[0], g[1]) or 1.0
        down = (g[0] / n, g[1] / n)
    else:
        down = (0.0, -1.0)
    left = (-down[1], down[0])

    def place_camera() -> None:
        torso = env.body_q_t[env.torso_ids_t, :3][0].tolist()
        torso = (torso[0] - float(env.offsets_t[0, 0]), torso[1] - float(env.offsets_t[0, 1]), torso[2])
        eye = Gf.Vec3d(torso[0] - down[0] * 4.0 + left[0] * 4.5, torso[1] - down[1] * 4.0 + left[1] * 4.5, torso[2] + 2.5)
        target = Gf.Vec3d(torso[0] + down[0] * 2.0, torso[1] + down[1] * 2.0, torso[2] - 0.6)
        cam_op.Set(Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1)).GetInverse())

    # --- course markers: waypoint spheres (green / yellow = dwell / red = goal)
    # and a dotted path. Created now so Kit renders them; only their positions
    # are rewritten per episode (the course is re-drawn with jitter on reset).
    N_PATH = 60
    course_root = UsdGeom.Scope.Define(stage, "/root/Course")
    n_wp = int(env._wp_env.shape[1]) if env._wp_env is not None else 0

    def _marker(path: str, radius: float, color: tuple[float, float, float]):
        sph = UsdGeom.Sphere.Define(stage, path)
        sph.CreateRadiusAttr(radius)
        UsdGeom.PrimvarsAPI(sph).CreatePrimvar("displayColor", Sdf.ValueTypeNames.Color3fArray).Set([Gf.Vec3f(*color)])
        return UsdGeom.Xformable(sph).AddTranslateOp()

    wp_ops = []
    for i in range(n_wp):
        col = (1.0, 0.2, 0.2) if i == n_wp - 1 else ((1.0, 0.85, 0.1) if i in env._wp_dwell else (0.2, 0.9, 0.3))
        wp_ops.append(_marker(f"/root/Course/wp_{i}", 0.15, col))

    def color_dwell_markers() -> None:
        # --waypoint-dwell-pick changes which waypoint dwells every episode:
        # yellow only where this episode's dwell seconds are > 0.
        for i in range(n_wp - 1):
            on = i in env._dwell_sec_env and float(env._dwell_sec_env[i][0]) > 0.0
            prim = stage.GetPrimAtPath(f"/root/Course/wp_{i}")
            UsdGeom.PrimvarsAPI(prim).GetPrimvar("displayColor").Set(
                [Gf.Vec3f(1.0, 0.85, 0.1) if on else Gf.Vec3f(0.2, 0.9, 0.3)]
            )
    path_ops = [_marker(f"/root/Course/path_{j}", 0.035, (0.2, 0.9, 0.9)) for j in range(N_PATH if n_wp > 1 else 0)]

    def update_course_markers() -> None:
        if n_wp == 0:
            return
        color_dwell_markers()
        wps = env._wp_env[0]  # site-local xy
        off = env.offsets_t[0]
        z_wp = env._sample_patch(wps[:, 0], wps[:, 1]) + 0.35
        for i, op in enumerate(wp_ops):
            op.Set(Gf.Vec3d(float(wps[i, 0] + off[0]), float(wps[i, 1] + off[1]), float(z_wp[i])))
        if path_ops:
            seg_len = torch.linalg.norm(wps[1:] - wps[:-1], dim=1)
            total = float(seg_len.sum()) or 1.0
            pts = []
            for j in range(len(path_ops)):
                s = total * (j + 0.5) / len(path_ops)
                k = 0
                while k < len(seg_len) - 1 and s > float(seg_len[k]):
                    s -= float(seg_len[k])
                    k += 1
                t = s / max(float(seg_len[k]), 1e-6)
                pts.append(wps[k] + (wps[k + 1] - wps[k]) * t)
            pts = torch.stack(pts)
            z = env._sample_patch(pts[:, 0], pts[:, 1]) + 0.3
            for j, op in enumerate(path_ops):
                op.Set(Gf.Vec3d(float(pts[j, 0] + off[0]), float(pts[j, 1] + off[1]), float(z[j])))

    # First frame into the file (instances at the start pose, particles), hide
    # the recorder's terrain, place the camera, save, then let Kit open it.
    shapes = [x for x in cli.shape_cycle.split(",") if x]

    def set_shape(episode: int) -> None:
        # 26 reads the family at reset time, so set it before each reset.
        if shapes:
            env.args.waypoint_shape = shapes[episode % len(shapes)]

    set_shape(0)
    obs0 = env.reset_all()
    update_course_markers()
    viewer.begin_frame(0.0)
    viewer.log_state(env.state_0)
    viewer.end_frame()
    hide_static_shapes()
    place_camera()
    stage.GetRootLayer().Save()
    context = omni.usd.get_context()
    opened = context.open_stage(stage_path.as_posix())
    for _ in range(10):
        simulation_app.update()
    kit_stage = context.get_stage()
    print(f"[live] Kit opened {stage_path}: ok={opened} live={kit_stage is not None}", flush=True)
    if kit_stage is None:
        raise RuntimeError("Kit did not open the live stage")
    shared = kit_stage.GetRootLayer() == stage.GetRootLayer()
    print(f"[live] Kit stage shares the viewer layer: {shared}", flush=True)
    # Keep authoring through the viewer's own stage object: it caches prim
    # handles from that stage, and the layer is shared with Kit, so every
    # attribute edit reaches the viewport as a change to an existing prim.
    try:
        from omni.kit.viewport.utility import get_active_viewport

        get_active_viewport().camera_path = "/root/DemoCamera"
    except Exception as exc:
        print(f"[live] could not set camera: {exc}")
    omni.timeline.get_timeline_interface().set_current_time(0.0)

    # --- optional recording: viewport captures -> PNG sequence -> MP4 (bundled ffmpeg)
    frames_dir = None
    capture = None
    n_frames = 0
    ep_ranges: list[tuple[int, int, str]] = []  # (first frame, frame count, shape) per accepted episode
    if cli.record is not None:
        import shutil

        from omni.kit.viewport.utility import capture_viewport_to_file, get_active_viewport

        frames_dir = Path(tempfile.gettempdir()) / "mars_live_frames"
        shutil.rmtree(frames_dir, ignore_errors=True)
        frames_dir.mkdir(parents=True, exist_ok=True)
        rec_vp = get_active_viewport()

        def capture(step_idx: int) -> None:
            nonlocal n_frames
            capture_viewport_to_file(rec_vp, (frames_dir / f"frame_{n_frames:05d}.png").as_posix())
            n_frames += 1

        # Let RTX finish its first frames: the very first capture came out black.
        for _ in range(60):
            simulation_app.update()
        print(f"[live] recording every {cli.record_every} steps -> {cli.record}", flush=True)

    # An episode that ends within MIN_EPISODE_S shows nothing on video, so it is
    # retried with the same shape (a 4-episode recording once came out with 3).
    MIN_EPISODE_S, MAX_RETRIES = 1.0, 3
    summary = []
    episode, retries = 0, 0
    while episode < cli.episodes:
        first = episode == 0 and retries == 0
        if not first:
            set_shape(episode)
        obs = obs0 if first else env.reset_all()
        if not first:
            update_course_markers()
        why = "timeout"
        ep_start = n_frames
        course = env._wp_env[0].tolist() if env._wp_env is not None else "-"
        dwell_now = [i for i in env._dwell_sec_env if float(env._dwell_sec_env[i][0]) > 0]
        print(f"[live] episode {episode}: shape {getattr(env.args, 'waypoint_shape', 'mix')} dwell@{[i for i in env._dwell_sec_env if float(env._dwell_sec_env[i][0]) > 0]} cruise {float(env._wp_cruise[0]):.2f} m/s course {course}")
        for step in range(env.max_episode_steps):
            if not simulation_app.is_running():
                return
            obs, _r, done, info = env.step(policy(obs))
            viewer.begin_frame(0.0)
            viewer.log_state(env.state_0)
            viewer.end_frame()
            hide_static_shapes()
            if not cli.no_follow:
                place_camera()  # --no-follow: placed once before Kit opened the stage, then yours to orbit
            simulation_app.update()
            if capture is not None and step % cli.record_every == 0:
                capture(step)
            if cli.debug_dump and episode == 0 and step == cli.debug_dump:
                dump = Path(r"C:\CAPSTONE\terrain\output\slope_course\live_dump.usd")
                stage.GetRootLayer().Export(dump.as_posix())
                kinds: dict[str, int] = {}
                for p in stage.Traverse():
                    kinds[p.GetTypeName()] = kinds.get(p.GetTypeName(), 0) + 1
                pel = stage.GetPrimAtPath("/root/geometry/mesh_2")
                xf = UsdGeom.Xformable(pel).ComputeLocalToWorldTransform(Usd.TimeCode(0)) if pel else None
                print(f"[live][debug] dumped {dump}; prim types {kinds}; mesh_2 world pos "
                      f"{tuple(round(v, 2) for v in xf.ExtractTranslation()) if xf else None}; "
                      f"cam {cam_op.Get()}", flush=True)
            if step % 50 == 0:
                idx = int(env._wp_idx[0]) if env._wp_idx is not None else -1
                v = float(torch.linalg.norm(env.joint_qd_t.view(1, -1)[0, 0:2]))
                print(
                    f"    {step * VEC.CONTROL_DT:5.1f} s  wp {idx}  cmd {float(env.command[0, 0]):.2f}  v {v:.2f} m/s  "
                    f"dwell={'Y' if bool(env._dwelling[0]) else '-'} drift {float(env._dwell_drift[0]):.2f}  goal={'Y' if bool(env._wp_done[0]) else '-'}",
                    flush=True,
                )
            if bool(done[0]):
                why = "fallen" if bool(info["fallen"][0]) else ("off_patch" if bool(info["swept"][0]) else ("held" if bool(info.get("held", [False])[0]) else "timeout"))
                print(f"[live] episode {episode} ended: {why} at {step * VEC.CONTROL_DT:.1f} s")
                break
        length = (step + 1) * VEC.CONTROL_DT
        shape_now = getattr(env.args, "waypoint_shape", "mix")
        if length < MIN_EPISODE_S and retries < MAX_RETRIES:
            retries += 1
            print(f"[live] episode {episode} too short ({length:.2f} s, {why}) -- retry {retries} with shape {shape_now}", flush=True)
            continue
        summary.append(f"episode {episode}: shape {shape_now} dwell@{dwell_now}  {length:.1f} s  {why}")
        ep_ranges.append((ep_start, n_frames - ep_start, shape_now))
        episode, retries = episode + 1, 0
    print(f"[live] recorded {len(summary)}/{cli.episodes} episodes:", flush=True)
    for line in summary:
        print(f"[live]   {line}", flush=True)
    if cli.record is not None:
        for _ in range(30):  # let pending captures flush to disk
            simulation_app.update()
        import subprocess

        import imageio_ffmpeg

        fps = max(1, int(round(1.0 / VEC.CONTROL_DT / cli.record_every)))
        out = cli.record.expanduser().resolve()
        out.parent.mkdir(parents=True, exist_ok=True)
        ff = imageio_ffmpeg.get_ffmpeg_exe()
        if cli.record_sequential or len(ep_ranges) < 2:
            cmd = [
                ff, "-y", "-framerate", str(fps),
                "-i", (frames_dir / "frame_%05d.png").as_posix(),
                "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", "-vf", "scale=trunc(iw/2)*2:trunc(ih/2)*2",
                out.as_posix(),
            ]
            res = subprocess.run(cmd, capture_output=True, text=True, encoding="utf-8", errors="replace")
            print(f"[live] ffmpeg exit {res.returncode}; {n_frames} frames @ {fps} fps -> {out}", flush=True)
            if res.returncode != 0:
                print(res.stderr[-2000:], flush=True)
        if len(ep_ranges) >= 2:
            # One screen, all course families: the accepted episodes tiled on a
            # grid (left to right, top to bottom), labelled, all starting at
            # t = 0. A shorter tile holds its last frame until the longest ends.
            n = len(ep_ranges)
            cols = int(math.ceil(math.sqrt(n)))
            rows = int(math.ceil(n / cols))
            tw, th = (1280 // cols) & ~1, (720 // rows) & ~1
            args, chains, names, layout = [], [], [], []
            for e, (start, count, shape) in enumerate(ep_ranges):
                args += ["-framerate", str(fps), "-start_number", str(start), "-i", (frames_dir / "frame_%05d.png").as_posix()]
                chains.append(
                    f"[{e}:v]trim=end_frame={count},setpts=PTS-STARTPTS,scale={tw}:{th},"
                    f"drawtext=text='{shape}':fontsize={max(16, th // 12)}:fontcolor=white:box=1:boxcolor=black@0.5:x=10:y=10[t{e}]"
                )
                names.append(f"[t{e}]")
                layout.append(f"{(e % cols) * tw}_{(e // cols) * th}")
            chains.append("".join(names) + f"xstack=inputs={n}:layout={'|'.join(layout)}:fill=black[v]")
            tile = out.with_name(out.stem + "_tile.mp4")
            res = subprocess.run(
                [ff, "-y"] + args + ["-filter_complex", ";".join(chains), "-map", "[v]", "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "20", tile.as_posix()],
                capture_output=True, text=True, encoding="utf-8", errors="replace",
            )
            print(f"[live] ffmpeg tile exit {res.returncode}; {n} episodes -> {tile}", flush=True)
            if res.returncode != 0:
                print(res.stderr[-2000:], flush=True)
        return
    print("[live] all episodes done; close the window to exit")
    while simulation_app.is_running():
        simulation_app.update()


if __name__ == "__main__":
    try:
        main()
    except Exception:  # Kit swallows the traceback on shutdown; keep a copy
        import traceback

        tb = traceback.format_exc()
        print(tb, flush=True)
        log = Path(r"C:\CAPSTONE\terrain\output\slope_course\live_demo_error.log")
        log.parent.mkdir(parents=True, exist_ok=True)
        log.write_text(tb, encoding="utf-8")
        print(f"[live] traceback written to {log}", flush=True)
    finally:
        simulation_app.close()
