# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Record only the successful escape episodes to USD, one file per episode.

Runs the vectorised escape environment (26_escape_env_vec.py) with a single
environment -- the same environment the policy is trained and scored in -- and
records each episode to its own USD file, keeping the file only when the
episode ends in a sustained escape.

Success cannot be known in advance: the MPM solve is not bit-reproducible, so
the same policy from the same snapshot sometimes escapes and sometimes falls.
Recording per episode and discarding failures is therefore the only way to
collect clean success footage.

Play the results back with 25_open_usd.py (press play in Isaac Sim).

Usage
-----
    python terrain/scripts/28_record_successes.py \\
        --checkpoint terrain/output/escape_training/<run>/model_799.pt \\
        --wanted 3
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import newton.viewer
import numpy as np
import torch
import warp as wp


def load_by_path(name: str, filename: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).with_name(filename)
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


VEC = load_by_path("escape_env_vec", "26_escape_env_vec.py")
PLAY = load_by_path("play_escape", "24_play_escape.py")


def load_policy(checkpoint: Path, device: str, action_std: float = 0.0):
    """Actor from an RSL-RL checkpoint: the mean action, or samples around it.

    Built with rsl_rl's own ``MLPModel`` -- the class the runner trained --
    and loaded strictly, so a checkpoint whose layout does not match fails
    here instead of being read wrong. Layer sizes come from the checkpoint.

    Args:
        checkpoint: The rsl_rl checkpoint (``model_N.pt``).
        device: Torch device of the environment.
        action_std: 0 returns the deterministic policy. Above 0, the actor's
            Gaussian is set to this standard deviation on every joint and the
            policy samples from it through rsl_rl's own ``stochastic_output``
            path -- the noise the runner trains under, for telling "the noise
            topples it" apart from "the policy topples it".

    Returns:
        The policy (observation [N, D] -> action [N, A]) and the layer widths.
    """
    from rsl_rl.models import MLPModel
    from tensordict import TensorDict

    saved = torch.load(str(checkpoint), map_location=device, weights_only=False)
    state = saved["actor_state_dict"]
    layers = sorted(
        {
            int(key.split(".")[1])
            for key in state
            if key.startswith("mlp.") and key.endswith(".weight")
        }
    )
    shapes = [tuple(state[f"mlp.{i}.weight"].shape) for i in layers]
    obs_dim = shapes[0][1]
    example = TensorDict(
        {"policy": torch.zeros(1, obs_dim, device=device)}, batch_size=[1], device=device
    )
    actor = MLPModel(
        example,
        {"actor": ["policy"]},
        "actor",
        shapes[-1][0],
        hidden_dims=[rows for rows, _ in shapes[:-1]],
        activation="elu",
        obs_normalization=False,
        # A fresh dict per call: MLPModel pops class_name out of it.
        distribution_cfg={
            "class_name": "rsl_rl.modules.distribution.GaussianDistribution",
            "init_std": 1.0,
            "std_type": "scalar",
        },
    ).to(device)
    actor.load_state_dict(state, strict=True)
    actor.eval()
    stochastic = float(action_std) > 0.0
    if stochastic:
        actor.distribution.std_param.data.fill_(float(action_std))

    @torch.no_grad()
    def policy(obs: torch.Tensor) -> torch.Tensor:
        return actor(
            TensorDict({"policy": obs}, batch_size=[obs.shape[0]], device=obs.device),
            stochastic_output=stochastic,
        )

    return policy, [rows for rows, _ in shapes]


def live_surface_index(q: torch.Tensor, cell: float, wall: float, depth: float = 0.0) -> torch.Tensor:
    """Material points to draw so the bed reads as solid sand, chosen from this frame.

    The snapshot's surface mask is fixed at build time and is a height
    threshold tuned for a uniform 0.30 m bed: on the irregular 0.25 +- 0.12 m
    bed it keeps only the columns thicker than ~0.27 m (29 % of them), and it
    stops being the surface once the robot digs. Instead take, every frame,
    the highest point in each ``cell``-sized column, plus every point within
    ``wall`` of the window's edge so the bed has sides down to the rock and
    does not read as a sheet hanging in the air.

    Args:
        q: Particle positions [m], shape [N, 3].
        cell: Column size [m], the material point spacing.
        wall: Width of the drawn side walls [m].
        depth: Thickness of the drawn top shell below each column's highest point [m]; 0 keeps
            the highest point only.

    Returns:
        Indices into ``q``.
    """
    ij = torch.floor(q[:, :2] / cell).long()
    key = ij[:, 0] * 1_000_003 + ij[:, 1]
    _, column = torch.unique(key, return_inverse=True)
    top = torch.full((int(column.max()) + 1,), -1.0e9, device=q.device, dtype=q.dtype)
    top = top.scatter_reduce(0, column, q[:, 2], reduce="amax")
    is_top = q[:, 2] >= top[column] - depth
    # Robust window bounds: a few hundred grains thrown into the air must not
    # stretch the box the walls are drawn on.
    lo = torch.quantile(q[:, :2].float(), 0.001, dim=0)
    hi = torch.quantile(q[:, :2].float(), 0.999, dim=0)
    is_wall = ((q[:, :2] < lo + wall) | (q[:, :2] > hi - wall)).any(dim=1)
    return torch.nonzero(is_top | is_wall, as_tuple=False).flatten()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=None)
    parser.add_argument(
        "--wanted", type=int, default=3, help="How many successes to collect."
    )
    parser.add_argument(
        "--max-episodes", type=int, default=30, help="Attempt budget."
    )
    parser.add_argument("--episode-seconds", type=float, default=10.0)
    parser.add_argument("--hold-seconds", type=float, default=1.5)
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("terrain/output/escape_env/successes"),
    )
    parser.add_argument("--usd-fps", type=int, default=15)
    parser.add_argument(
        "--events",
        type=str,
        default="",
        help=(
            "Scripted controller timeline for demo recordings, JSON list. Types: "
            "{'t','type':'zero_cmd'} (STAND: zero command from t), "
            "{'t','type':'walk'} (back to the live command), "
            "{'t','type':'hold_pose'} (action 0 = default-pose PD hold from t), "
            "{'t','type':'policy','path':...} (switch to another checkpoint from t), "
            "{'t','type':'push','dv':[x,y]} (root velocity kick at t). "
            "A coloured marker above the torso shows the phase: green walk, yellow STAND, "
            "red other policy, blue hold, white flash on a push."
        ),
    )
    parser.add_argument(
        "--handoff-walker",
        type=Path,
        default=None,
        help=(
            "Recover task: once the robot stands (the success latch), hand it to this "
            "walker at zero command, as the supervisor's STAND does, instead of letting "
            "the recovery policy keep driving."
        ),
    )
    parser.add_argument(
        "--handoff-walk-after",
        type=float,
        default=None,
        help=(
            "With --handoff-walker: after this many seconds of STAND, give the walker a forward "
            "command of --handoff-walk-speed, so one clip shows fall, get-up, stand and walk. "
            "There is no heading hold in this mode. Default: stay in STAND."
        ),
    )
    parser.add_argument(
        "--handoff-walk-speed",
        type=float,
        default=0.3,
        help="Forward command [m/s] of the walker after --handoff-walk-after.",
    )
    parser.add_argument(
        "--no-fall-end",
        action="store_true",
        help="Demo: do not end the episode on a fall/tilt (records the fall itself).",
    )
    parser.add_argument(
        "--draw-surface-only",
        action="store_true",
        help=(
            "Draw only the top layer of material. Smaller files, but a "
            "288 mm bed then looks like one sheet of beads. Off by "
            "default so the recording shows the bed that is simulated."
        ),
    )
    parser.add_argument(
        "--draw-live-surface",
        action="store_true",
        help=(
            "Draw, every frame, the highest material point of each column plus full-depth "
            "side walls at the window edge, at 0.72 x spacing so the spheres close the gaps. "
            "Reads as solid sand at ~40k points a frame (vs 512k for the whole 2.0 m bed); "
            "the fixed --draw-surface-only mask leaves 71 %% of the irregular bed undrawn."
        ),
    )
    parser.add_argument(
        "--soil-spacing",
        type=float,
        default=0.0125,
        help=(
            "Material point spacing [m], used to size the drawn grains at "
            "half of it. Must match the spacing the snapshot was built "
            "with or the bed will look either gappy or fused."
        ),
    )
    parser.add_argument(
        "--surface-grains-per-point",
        type=int,
        default=0,
        help=(
            "Draw each SURFACE material point as this many small grains instead "
            "of one bead. Visual only: a material point stands for a 12.5 mm cube "
            "of continuum, not a grain, so the beads it is normally drawn as read "
            "as gravel. The grains sit at fixed offsets inside that cube and move "
            "with their point, so recycled (teleported) points carry them along. "
            "0 keeps the one-bead drawing."
        ),
    )
    parser.add_argument(
        "--surface-grain-radius",
        type=float,
        default=None,
        help=(
            "Radius of those visual grains [m]. Default 0.55 x spacing / N^(1/3), "
            "which lets N grains just about tile the point's cube so the surface "
            "stays continuous while the texture gets finer."
        ),
    )
    parser.add_argument(
        "--fine-all-faces",
        action="store_true",
        help=(
            "With --surface-grains-per-point: also draw the four vertical faces of "
            "the bed as fine grains (not only the top), so the slab looks like solid "
            "sand from every side. Visual only."
        ),
    )
    parser.add_argument(
        "--skip-bulk",
        action="store_true",
        help=(
            "With --fine-all-faces: do not draw the interior beads (they are fully "
            "occluded by the fine top+side shell). Roughly a third smaller file, no "
            "visible change."
        ),
    )
    parser.add_argument(
        "--live-shell-layers",
        type=float,
        default=2.0,
        help=(
            "With --fine-all-faces and --draw-live-surface: how many point spacings below each "
            "column's highest point are drawn as fine grains. The shell is taken from the current "
            "frame, so an irregular bed and the pits the robot digs stay covered. Visual only."
        ),
    )
    parser.add_argument("--snapshot-path", type=Path, default=VEC.DEFAULT_SNAPSHOT)
    parser.add_argument(
        "--keep-all",
        action="store_true",
        help=(
            "Keep every attempt instead of only escapes. For looking at a "
            "setup -- the slope task has no 'escape', so without this every "
            "recording of it would be discarded as a failure."
        ),
    )
    cli, passthrough = parser.parse_known_args()

    checkpoint = (
        cli.checkpoint
        if cli.checkpoint is not None
        else PLAY.latest_checkpoint(Path("terrain/output/escape_training"))
    )
    cli.output_dir.mkdir(parents=True, exist_ok=True)

    env_args = VEC.build_args(
        [
            "--num-envs",
            "1",
            "--episode-seconds",
            str(cli.episode_seconds),
            "--hold-seconds",
            str(cli.hold_seconds),
        ]
        + passthrough
    )
    env_args.snapshot_path = cli.snapshot_path
    env = VEC.EscapeEnvVec(env_args)

    policy, hidden = load_policy(checkpoint, str(env.device))
    print(f"[record] checkpoint: {checkpoint}  (hidden {hidden})")

    import json as _json
    events = sorted(_json.loads(cli.events), key=lambda e: e["t"]) if cli.events else []
    extra_policies = {}
    for e in events:
        if e["type"] == "policy" and e["path"] not in extra_policies:
            extra_policies[e["path"]] = load_policy(Path(e["path"]), str(env.device))[0]
            print(f"[record] event policy: {e['path']}")
    handoff = None
    if cli.handoff_walker is not None:
        handoff = load_policy(cli.handoff_walker, str(env.device))[0]
        print(f"[record] STAND handoff after the stand latch: {cli.handoff_walker}")
    if cli.no_fall_end:
        env.down_limit_steps = 0
    PHASE_COLORS = {
        "walk": (0.15, 0.9, 0.25), "stand": (1.0, 0.85, 0.1), "policy": (0.95, 0.2, 0.2),
        "hold": (0.2, 0.5, 1.0), "push": (1.0, 1.0, 1.0),
        "handoff": (1.0, 0.85, 0.1), "handoff_walk": (0.15, 0.9, 0.25),
    }

    if cli.draw_surface_only:
        surface_index = torch.tensor(
            np.flatnonzero(env.surface_mask_np), device=env.device, dtype=torch.long
        )
    else:
        # Every material point, so the bed is seen as the solve has it. Drawing
        # only the top layer makes a 288 mm bed read as a single sheet of
        # spheres hanging over the ground, which is not what is being
        # simulated. It costs file size -- roughly seven times -- and that is
        # the right trade when the recording exists to be looked at.
        surface_index = torch.arange(
            env.model.particle_count, device=env.device, dtype=torch.long
        )
    # Material points stand in for a cluster of grains. Drawn at half the
    # spacing they tile into a continuous bed; drawn smaller they read as
    # scattered beads, which is why the radius follows the spacing rather
    # than being fixed.
    grain_radius = 0.5 * cli.soil_spacing
    print(f"[record] soil points per frame: {len(surface_index)}")

    # Fine surface texture: split the top layers into N grains per point. The
    # bulk below is occluded except at the slab sides, so it keeps the beads.
    grains_per_point = max(0, cli.surface_grains_per_point)
    if grains_per_point > 0:
        fine_index = torch.tensor(
            np.flatnonzero(env.surface_mask_np), device=env.device, dtype=torch.long
        )
        keep = torch.ones(env.model.particle_count, dtype=torch.bool, device=env.device)
        keep[fine_index] = False
        bulk_index = surface_index[keep[surface_index]]
        gen = torch.Generator(device=env.device).manual_seed(0)
        grain_offsets = (
            torch.rand((len(fine_index), grains_per_point, 3), generator=gen, device=env.device)
            - 0.5
        ) * cli.soil_spacing
        fine_radius = (
            cli.surface_grain_radius
            if cli.surface_grain_radius is not None
            else 0.55 * cli.soil_spacing / grains_per_point ** (1.0 / 3.0)
        )
        print(
            f"[record] surface grains: {len(fine_index)} points x {grains_per_point} = "
            f"{len(fine_index) * grains_per_point} grains of r={fine_radius * 1000:.2f} mm, "
            f"bulk beads {len(bulk_index)} (visual only)"
        )

    # All-faces fine grains: the side faces of the bed change every frame as
    # the window follows the robot, so keep offsets for every particle and
    # pick the exposed ones (top layer OR outermost columns) per frame.
    fine_all = bool(getattr(cli, "fine_all_faces", False)) and grains_per_point > 0
    if fine_all:
        gen2 = torch.Generator(device=env.device).manual_seed(1)
        grain_offsets_all = (
            torch.rand((env.model.particle_count, grains_per_point, 3), generator=gen2, device=env.device)
            - 0.5
        ) * cli.soil_spacing
        top_of_surface = torch.tensor(env.surface_mask_np, device=env.device, dtype=torch.bool)[surface_index]
        side_margin = 1.5 * cli.soil_spacing
        print(f"[record] fine-all-faces: side faces textured (margin {side_margin * 1000:.1f} mm)")

    # Course overlay: draw the planned waypoint path on the ground so the
    # recording shows how well the robot tracks it. Waypoints are in the env's
    # local frame (spawn at origin, +x = initial heading), the same frame the
    # soil and robot are logged in.
    course_path_pts = None
    course_wp_pts = None
    _course_wp = getattr(env, "_waypoints", None)
    if _course_wp is not None:
        pq0 = wp.to_torch(env.state_0.particle_q)
        surf_z = float(torch.median(pq0[surface_index][:, 2]).item())
        wpxy = _course_wp.detach().cpu().numpy()
        nodes = np.vstack([[0.0, 0.0], wpxy])
        seg = []
        for i in range(len(nodes) - 1):
            a, b = nodes[i], nodes[i + 1]
            d = float(np.hypot(*(b - a)))
            for t in np.linspace(0.0, 1.0, max(2, int(d / 0.02))):
                seg.append(a + (b - a) * t)
        seg = np.asarray(seg)
        # Follow the terrain: on a slope a single surface height floats the
        # overlay metres above the lower end of the course. Keep the soil-top
        # offset measured at the spawn and apply it to the DTM under each point.
        def _surface_at(xy: np.ndarray) -> np.ndarray:
            pts = torch.tensor(xy, device=env.device, dtype=torch.float32)
            dtm = env._sample_patch(pts[:, 0], pts[:, 1])
            dtm0 = env._sample_patch(
                torch.zeros(1, device=env.device), torch.zeros(1, device=env.device)
            )
            return (dtm - dtm0 + surf_z).cpu().numpy()

        course_path_pts = torch.tensor(
            np.column_stack([seg, _surface_at(seg) + 0.015]),
            device=env.device, dtype=torch.float32,
        )
        course_wp_pts = torch.tensor(
            np.column_stack([wpxy, _surface_at(wpxy) + 0.05]),
            device=env.device, dtype=torch.float32,
        )
        print(
            f"[record] course overlay: {len(wpxy)} waypoints + {len(seg)} path "
            f"points at surface z={surf_z:.3f}"
        )

    kept = 0
    for episode in range(cli.max_episodes):
        path = cli.output_dir / f"attempt_{episode:02d}.usd"
        viewer = newton.viewer.ViewerUSD(
            output_path=str(path), fps=cli.usd_fps, num_frames=10**9
        )
        viewer.set_model(env.model)
        # Newton's viewer now logs every model particle each frame through
        # log_state (hidden or not), which for a 2.0 m bed is 512k points a
        # frame and a 1 GB file per clip. The soil is logged below on its
        # own, at the requested density, so skip the viewer's copy.
        viewer._log_particles = lambda state: None

        obs = env.reset_all()
        sim_time = 0.0
        escaped = False
        steps = 0
        exit_m = 0.0
        escape_step = None
        n_frames = int(round(cli.episode_seconds / VEC.CONTROL_DT))
        if cli.no_fall_end:
            env.max_episode_steps = 10**9
            env._steps = torch.zeros_like(env._steps)
        ctrl = {"mode": "walk", "policy": policy, "flash": 0}
        ev_i = 0
        for _ in range(n_frames):
            viewer.begin_frame(sim_time)
            viewer.log_state(env.state_0)
            # log_state draws rigid shapes only, so the soil has to be logged
            # separately or the robot appears to walk on nothing. Only the top
            # layer is drawn: it is what is visible anyway, and logging all
            # 76,800 material points per frame bloats the file sevenfold.
            particle_q = wp.to_torch(env.state_0.particle_q)
            if grains_per_point > 0 and fine_all:
                s_ = particle_q[surface_index]
                xmin, xmax = s_[:, 0].min(), s_[:, 0].max()
                ymin, ymax = s_[:, 1].min(), s_[:, 1].max()
                side = (
                    (s_[:, 0] < xmin + side_margin) | (s_[:, 0] > xmax - side_margin)
                    | (s_[:, 1] < ymin + side_margin) | (s_[:, 1] > ymax - side_margin)
                )
                if cli.draw_live_surface:
                    # The snapshot's surface mask misses most of an irregular bed (see
                    # live_surface_index), which with --skip-bulk leaves the top open. Take the
                    # exposed shell from this frame instead: the top layers of every column
                    # plus the window's sides.
                    live_mask = torch.zeros(len(particle_q), dtype=torch.bool, device=env.device)
                    live_mask[
                        live_surface_index(
                            particle_q, cli.soil_spacing, side_margin, cli.live_shell_layers * cli.soil_spacing
                        )
                    ] = True
                    fmask = live_mask[surface_index]
                else:
                    fmask = side | top_of_surface
                fidx = surface_index[fmask]
                bidx = surface_index[~fmask]
                fine = (particle_q[fidx].unsqueeze(1) + grain_offsets_all[fidx]).reshape(-1, 3)
                viewer.log_points(
                    "/soil_surface",
                    points=wp.from_torch(fine.contiguous(), dtype=wp.vec3),
                    radii=fine_radius,
                    colors=(0.66, 0.40, 0.24),
                )
                if len(bidx) and not getattr(cli, "skip_bulk", False):
                    viewer.log_points(
                        "/soil",
                        points=wp.from_torch(particle_q[bidx].contiguous(), dtype=wp.vec3),
                        radii=grain_radius,
                        colors=(0.58, 0.32, 0.18),
                    )
            elif grains_per_point > 0:
                fine = (particle_q[fine_index].unsqueeze(1) + grain_offsets).reshape(-1, 3)
                viewer.log_points(
                    "/soil_surface",
                    points=wp.from_torch(fine.contiguous(), dtype=wp.vec3),
                    radii=fine_radius,
                    colors=(0.66, 0.40, 0.24),
                )
                if len(bulk_index):
                    viewer.log_points(
                        "/soil",
                        points=wp.from_torch(particle_q[bulk_index].contiguous(), dtype=wp.vec3),
                        radii=grain_radius,
                        colors=(0.58, 0.32, 0.18),
                    )
            elif cli.draw_live_surface:
                live = particle_q[
                    live_surface_index(particle_q, cli.soil_spacing, 1.5 * cli.soil_spacing)
                ]
                viewer.log_points(
                    "/soil",
                    points=wp.from_torch(live.contiguous(), dtype=wp.vec3),
                    radii=0.72 * cli.soil_spacing,
                    colors=(0.62, 0.35, 0.20),
                )
            else:
                surface_points = particle_q[surface_index]
                viewer.log_points(
                    "/soil",
                    points=wp.from_torch(surface_points.contiguous(), dtype=wp.vec3),
                    radii=grain_radius,
                    colors=(0.62, 0.35, 0.20),
                )
            if course_path_pts is not None:
                viewer.log_points(
                    "/course_path",
                    points=wp.from_torch(course_path_pts.contiguous(), dtype=wp.vec3),
                    radii=0.018,
                    colors=(0.10, 0.90, 0.95),
                )
                viewer.log_points(
                    "/course_waypoints",
                    points=wp.from_torch(course_wp_pts.contiguous(), dtype=wp.vec3),
                    radii=0.06,
                    colors=(1.0, 0.85, 0.10),
                )
            if events:
                torso_p = env.body_q_t[env.torso_ids_t, 0:3][0:1].clone()
                torso_p[:, 2] += 0.55
                col = PHASE_COLORS["push"] if ctrl["flash"] > 0 else PHASE_COLORS[ctrl["mode"]]
                viewer.log_points(
                    "/mode_marker",
                    points=wp.from_torch(torso_p.contiguous(), dtype=wp.vec3),
                    radii=0.07,
                    colors=col,
                )
            viewer.end_frame()
            sim_time += VEC.CONTROL_DT

            # scripted events (demo recordings)
            while ev_i < len(events) and sim_time >= events[ev_i]["t"] - 1e-9:
                e = events[ev_i]
                ev_i += 1
                if e["type"] == "zero_cmd":
                    ctrl["mode"] = "stand"
                elif e["type"] == "walk":
                    ctrl["mode"] = "walk"
                    ctrl["policy"] = policy
                elif e["type"] == "hold_pose":
                    ctrl["mode"] = "hold"
                elif e["type"] == "policy":
                    ctrl["mode"] = "policy"
                    ctrl["policy"] = extra_policies[e["path"]]
                elif e["type"] == "push":
                    jqd_v = env.joint_qd_t.view(env.num_envs, env.jqd_per_env)
                    jqd_v[0, 0] += float(e["dv"][0])
                    jqd_v[0, 1] += float(e["dv"][1])
                    ctrl["flash"] = 10
                print(f"[record] t={sim_time:.2f}s event {e['type']}", flush=True)
            ctrl["flash"] = max(0, ctrl["flash"] - 1)
            if ctrl["mode"] == "hold":
                action = torch.zeros((env.num_envs, 19), device=env.device)
            elif ctrl["mode"] == "stand":
                o = obs.clone()
                o[:, 9:12] = 0.0
                action = policy(o)
            elif ctrl["mode"] == "policy":
                action = ctrl["policy"](obs)
            elif ctrl["mode"] == "handoff":
                o = obs.clone()
                o[:, 9:12] = 0.0
                action = handoff(o)
                if cli.handoff_walk_after is not None and sim_time - ctrl["handoff_t"] >= cli.handoff_walk_after:
                    ctrl["mode"] = "handoff_walk"
                    print(f"[record] t={sim_time:.2f}s STAND -> WALK at {cli.handoff_walk_speed} m/s", flush=True)
            elif ctrl["mode"] == "handoff_walk":
                o = obs.clone()
                o[:, 9:12] = 0.0
                o[:, 9] = cli.handoff_walk_speed
                action = handoff(o)
            else:
                action = policy(obs)
            obs, _, done, info = env.step(action)
            steps += 1
            # Peak, not last: the terminating step's distance is read after
            # the env has already restored the snapshot pose.
            exit_m = max(exit_m, float(info["exit_distance"][0]))
            # Escaping no longer ends the episode -- the robot has to keep
            # walking afterwards -- so the moment it happens has to be caught
            # as it passes, not read off the final step.
            if escape_step is None and bool(info["newly_escaped"][0]):
                escape_step = steps
            # The recover task has no escape; its success is the stand latch.
            # The episode keeps running after it so the footage shows the
            # stand that follows.
            if env.task == "recover" and bool(info["recovered"][0]):
                if escape_step is None:
                    escape_step = steps
                escaped = True
                if handoff is not None and ctrl["mode"] not in ("handoff", "handoff_walk"):
                    ctrl["mode"] = "handoff"
                    ctrl["handoff_t"] = sim_time
                    print(f"[record] t={sim_time:.2f}s stood -> STAND (walker, zero command)", flush=True)
            if bool(done[0]):
                escaped = escaped or bool(info["escaped"][0])
                break

        viewer.close()

        if escaped:
            kept += 1
            keep_path = cli.output_dir / f"success_{kept:02d}.usd"
            path.replace(keep_path)
            at_s = "?" if escape_step is None else f"{escape_step * VEC.CONTROL_DT:.1f}"
            print(
                f"episode {episode}: SUCCESS  steps={steps} exit={exit_m:.2f} m "
                f"escape at {at_s} s -> {keep_path}",
                flush=True,
            )
            if kept >= cli.wanted:
                break
        elif cli.keep_all:
            kept += 1
            print(
                f"episode {episode}: kept (--keep-all)  steps={steps} -> {path}",
                flush=True,
            )
            if kept >= cli.wanted:
                break
        else:
            path.unlink(missing_ok=True)
            print(
                f"episode {episode}: failed (exit={exit_m:.2f} m), discarded",
                flush=True,
            )

    print(f"\n[record] kept {kept} success recording(s) in {cli.output_dir}")
    if kept:
        print("[record] view with:")
        print(
            f"    python terrain\\scripts\\25_open_usd.py "
            f"{cli.output_dir}\\success_01.usd"
        )


if __name__ == "__main__":
    main()
