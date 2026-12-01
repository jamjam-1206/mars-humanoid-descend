# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Watch a policy run the waypoint course in the vectorised env (one env, Newton GL viewer).

52 scores the course; this shows it. The env is the same ``26_escape_env_vec``
instance the policy was trained in (snapshot, site, jitter, dwell, speed range
all honoured), stepped with the deterministic policy and drawn with Newton's
OpenGL viewer: sand particles, the robot, and the current episode's waypoints
as markers (green = plain, yellow = dwell, red = goal). Console prints the
course state once a second so what is on screen can be read against numbers.

Usage
-----
    python terrain/scripts/53_play_course.py --checkpoint <model.pt> \\
        --snapshot-path <snap.pkl> --episodes 3 --episode-seconds 45 \\
        --walk-command-mode waypoint "--waypoints=..." ...   (same course args as 27/52)
    --headless --frames 100   renders off-screen (smoke test, no window)
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import torch
import warp as wp


def load_by_path(name: str, filename: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, Path(__file__).with_name(filename))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


VEC = load_by_path("escape_env_vec", "26_escape_env_vec.py")
RECORD = load_by_path("record_successes", "28_record_successes.py")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--snapshot-path", type=Path, required=True)
    parser.add_argument("--episodes", type=int, default=3)
    parser.add_argument("--episode-seconds", type=float, default=45.0)
    parser.add_argument("--headless", action="store_true", help="off-screen render (smoke test)")
    parser.add_argument("--frames", type=int, default=None, help="stop after this many frames (headless default 100)")
    cli, passthrough = parser.parse_known_args()

    env_args = VEC.build_args(
        ["--num-envs", "1", "--episode-seconds", str(cli.episode_seconds), "--task", "walk"] + passthrough
    )
    env_args.snapshot_path = cli.snapshot_path
    env = VEC.EscapeEnvVec(env_args)
    policy, hidden = RECORD.load_policy(cli.checkpoint, str(env.device))

    from newton.viewer import ViewerGL

    frames_cap = cli.frames if cli.frames is not None else (100 if cli.headless else None)
    viewer = ViewerGL(width=1600, height=900, headless=cli.headless, num_frames=frames_cap if cli.headless else None)
    viewer.set_model(env.model)
    if hasattr(viewer, "show_particles"):
        viewer.show_particles = True
    print(f"[play] checkpoint: {cli.checkpoint} (hidden {hidden})  episodes={cli.episodes}")

    def waypoint_markers():
        """Current env-0 course as world-space points, coloured by role."""
        if env._wp_env is None:
            return None
        wps = env._wp_env[0]  # site-local [n, 2]
        off = env.offsets_t[0]
        z = env._sample_patch(wps[:, 0], wps[:, 1]) + 0.6
        pts = torch.stack([wps[:, 0] + off[0], wps[:, 1] + off[1], z], dim=1)
        n = pts.shape[0]
        colors = torch.tensor([[0.2, 0.9, 0.3]] * n, device=env.device)
        for i in env._wp_dwell:
            if 0 <= i < n:
                colors[i] = torch.tensor([1.0, 0.85, 0.1], device=env.device)
        colors[-1] = torch.tensor([1.0, 0.2, 0.2], device=env.device)
        return (
            wp.from_torch(pts.contiguous().float(), dtype=wp.vec3),
            wp.from_torch(torch.full((n,), 0.18, device=env.device), dtype=wp.float32),
            wp.from_torch(colors.contiguous().float(), dtype=wp.vec3),
        )

    sim_time = 0.0
    frame = 0
    for episode in range(cli.episodes):
        obs = env.reset_all()
        print(f"[play] episode {episode}: cruise {float(env._wp_cruise[0]):.2f} m/s, course {env._wp_env[0].tolist() if env._wp_env is not None else '-'}")
        for step in range(env.max_episode_steps):
            if not viewer.is_running():
                break
            obs, _r, done, info = env.step(policy(obs))
            sim_time += VEC.CONTROL_DT
            frame += 1
            viewer.begin_frame(sim_time)
            viewer.log_state(env.state_0)
            markers = waypoint_markers()
            if markers is not None:
                viewer.log_points("/course/waypoints", points=markers[0], radii=markers[1], colors=markers[2], hidden=False)
            viewer.end_frame()
            if step % 50 == 0:
                idx = int(env._wp_idx[0]) if env._wp_idx is not None else -1
                v = float(torch.linalg.norm(env.joint_qd_t.view(1, -1)[0, 0:2]))
                print(
                    f"    {step * VEC.CONTROL_DT:5.1f} s  wp {idx}  cmd {float(env.command[0, 0]):.2f}  v {v:.2f} m/s  "
                    f"dwell={'Y' if bool(env._dwelling[0]) else '-'} drift {float(env._dwell_drift[0]):.2f} m  goal={'Y' if bool(env._wp_done[0]) else '-'}",
                    flush=True,
                )
            if bool(done[0]):
                why = "fallen" if bool(info["fallen"][0]) else ("off_patch" if bool(info["swept"][0]) else "timeout")
                print(f"[play] episode {episode} ended: {why} at {step * VEC.CONTROL_DT:.1f} s")
                break
            if frames_cap is not None and frame >= frames_cap:
                break
        if not viewer.is_running() or (frames_cap is not None and frame >= frames_cap):
            break
    viewer.close()
    print(f"[play] done, {frame} frames")


if __name__ == "__main__":
    main()
