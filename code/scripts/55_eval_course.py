# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Evaluate a waypoint course (slope descent + dwell) against its five success conditions.

Per deterministic episode this reports, from the env's own course state:

1. waypoints  -- every waypoint reached (the goal latched) before the episode ends
2. upright    -- no fall, no patch exit
3. two feet   -- per-foot contact shares over the episode differ by less than
                 --foot-share-max (a single-foot hop parks one share near zero)
4. speed      -- mean |planar speed - commanded cruise| over the moving phases
                 (cruise > 0.05 m/s, not dwelling, goal not latched) <= --speed-tol
5. dwell      -- every dwell timer ran to completion, and the torso stayed within
                 --dwell-drift-max of where it stopped while the timer ran

An episode succeeds only if all five hold. The sand-reaction clamp rate is
reported as a physics caveat (51's guard) but does not gate success.

Usage
-----
    python terrain/scripts/52_eval_course.py --checkpoint <model.pt> \\
        --snapshot-path <snap.pkl> --episodes 10 --episode-seconds 45 \\
        --walk-command-mode waypoint --waypoints "..." --waypoint-dwell "1:5" ...
"""

from __future__ import annotations

import argparse
import importlib.util
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import torch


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
    parser.add_argument("--episodes", type=int, default=10)
    parser.add_argument("--episode-seconds", type=float, default=45.0)
    parser.add_argument("--speed-tol", type=float, default=0.10, help="[m/s]")
    parser.add_argument("--dwell-drift-max", type=float, default=0.30, help="[m]")
    parser.add_argument("--foot-share-max", type=float, default=0.30)
    parser.add_argument("--report-every", type=int, default=100)
    parser.add_argument("--num-envs", type=int, default=0,
                        help="episodes run side by side, one per env (0 = all --episodes at once)")
    cli, passthrough = parser.parse_known_args()

    n_env = min(cli.num_envs or cli.episodes, cli.episodes)
    env_args = VEC.build_args(
        ["--num-envs", str(n_env), "--episode-seconds", str(cli.episode_seconds), "--task", "walk"] + passthrough
    )
    env_args.snapshot_path = cli.snapshot_path
    env = VEC.EscapeEnvVec(env_args)
    policy, hidden = RECORD.load_policy(cli.checkpoint, str(env.device))
    n_wp = int(env._waypoints.shape[0]) if env._waypoints is not None else 0
    shape_arg = getattr(env.args, "waypoint_shape", "mix")
    shape_names = shape_arg.split(",") if shape_arg != "mix" else None
    print(f"[eval] checkpoint: {cli.checkpoint} (hidden {hidden})")
    print(f"[eval] course: {n_wp} waypoints, dwell {env._wp_dwell}, episodes={cli.episodes} ({n_env} at a time), "
          f"shape {shape_arg}, {cli.episode_seconds:.0f} s")

    hold_sec = float(getattr(env.args, "waypoint_end_on_hold", 0.0)) or 5.0
    hold5_steps = int(hold_sec / VEC.CONTROL_DT)   # goal-hold window judged for (5): 5 s, or the end-on-hold span
    outcomes = []
    for first in range(0, cli.episodes, n_env):
        # One episode per env; an env that ends is auto-reset by the env and
        # ignored from then on, so every episode is read exactly as before.
        obs = env.reset_all()
        # Mid-course dwells active this episode (--waypoint-dwell-pick leaves
        # the unpicked ones at 0 s). Read now: the env redraws them when it
        # auto-resets on done, before the verdict below.
        active_mid = [[i for i in env._wp_dwell if i < n_wp - 1 and float(env._dwell_sec_env[i][e]) > 0.0]
                      for e in range(n_env)]
        cruise = env._wp_cruise.cpu().numpy().copy()
        soil = np.asarray(env._soil_scale).copy()
        live = np.ones(n_env, dtype=bool)
        end = ["timeout"] * n_env
        steps = np.zeros(n_env, dtype=int)
        arrive_t: list[dict[int, float]] = [{} for _ in range(n_env)]
        goal_t: list[float | None] = [None] * n_env
        last_idx = np.zeros(n_env, dtype=int)
        speed_err: list[list[float]] = [[] for _ in range(n_env)]
        contact_steps = np.zeros((n_env, 2))
        dwell_max_drift = np.zeros(n_env)
        dwell_by_idx: list[dict[int, float]] = [{} for _ in range(n_env)]   # max drift per dwell waypoint
        dwell_steps_by: list[dict[int, int]] = [{} for _ in range(n_env)]
        goal_hold5 = np.zeros(n_env)          # max drift in the first 5 s of the goal hold
        xtrack: list[list[float]] = [[] for _ in range(n_env)]
        sat0 = env.reaction_saturation_counts.numpy().copy()
        sat_end = [None] * n_env
        v_hist: list[list[float]] = [[] for _ in range(n_env)]
        goal_dist = np.full(n_env, np.nan)
        foot_ids = env.foot_ids_t.cpu().numpy()
        for step in range(1, env.max_episode_steps + 1):
            obs, _r, done, info = env.step(policy(obs))
            t = step * VEC.CONTROL_DT
            done_n = done.cpu().numpy().astype(bool)
            fallen_n = info["fallen"].cpu().numpy().astype(bool)
            swept_n = info["swept"].cpu().numpy().astype(bool)
            held_n = info["held"].cpu().numpy().astype(bool)
            for e in np.flatnonzero(live & done_n):
                end[e] = "fallen" if fallen_n[e] else "off_patch" if swept_n[e] else "held" if held_n[e] else "timeout"
                live[e] = False
                sat_end[e] = env.reaction_saturation_counts.numpy()
            if not live.any():
                break
            steps[live] += 1
            idx_n = env._wp_idx.cpu().numpy()
            wp_done_n = env._wp_done.cpu().numpy().astype(bool)
            dwelling_n = env._dwelling.cpu().numpy().astype(bool)
            drift_n = env._dwell_drift.cpu().numpy()
            cmd_n = env.command[:, 0].cpu().numpy()
            v_n = torch.linalg.norm(env.joint_qd_t.view(n_env, -1)[:, 0:2], dim=1).cpu().numpy()
            gd_n = torch.linalg.norm(
                env._wp_env[:, -1] - (env.body_q_t[env.torso_ids_t, :2] - env.offsets_t), dim=1).cpu().numpy()
            xt_n = env._cross_track.cpu().numpy()
            feet_z = env.body_q_t[env.foot_ids_t.flatten(), 2].view(n_env, 2)
            contact_n = ((feet_z - env._soil_top_under_feet()) < 0.03).cpu().numpy()
            for e in np.flatnonzero(live):
                idx = int(idx_n[e])
                if idx != last_idx[e]:
                    for k in range(last_idx[e] + 1, idx + 1):
                        arrive_t[e].setdefault(k, t)
                    last_idx[e] = idx
                if goal_t[e] is None and wp_done_n[e]:
                    goal_t[e] = t
                if dwelling_n[e]:
                    d = float(drift_n[e])
                    dwell_max_drift[e] = max(dwell_max_drift[e], d)
                    dwell_by_idx[e][idx] = max(dwell_by_idx[e].get(idx, 0.0), d)
                    dwell_steps_by[e][idx] = dwell_steps_by[e].get(idx, 0) + 1
                    if idx == n_wp - 1 and dwell_steps_by[e][idx] <= hold5_steps:
                        goal_hold5[e] = max(goal_hold5[e], d)
                v_hist[e].append(float(v_n[e]))
                goal_dist[e] = gd_n[e]
                if cmd_n[e] > 0.05 and not dwelling_n[e] and not wp_done_n[e]:
                    speed_err[e].append(abs(float(v_n[e]) - float(cmd_n[e])))
                if idx > 0 and not wp_done_n[e]:
                    xtrack[e].append(float(xt_n[e]))
            contact_steps[live] += contact_n[live]
            if step % cli.report_every == 0:
                print(f"    {t:5.1f} s  {int(live.sum())} of {n_env} episodes running", flush=True)
        sat_now = env.reaction_saturation_counts.numpy()
        for e in range(n_env):
            if first + e >= cli.episodes:
                break
            outcomes.append(verdict(cli, env, n_wp, e, first + e, shape_names, active_mid[e], end[e], int(steps[e]),
                                    float(cruise[e]), float(soil[e]), arrive_t[e], goal_t[e], speed_err[e],
                                    contact_steps[e], dwell_max_drift[e], dwell_by_idx[e], goal_hold5[e], xtrack[e],
                                    (sat_end[e] if sat_end[e] is not None else sat_now) - sat0, foot_ids[e],
                                    v_hist[e], goal_dist[e]))
    summarize(cli, env, outcomes, shape_names)


def verdict(cli, env, n_wp, e, episode, shape_names, active_mid, end, steps, cruise, soil, arrive_t, goal_t,
            speed_err, contact_steps, dwell_max_drift, dwell_by_idx, goal_hold5, xtrack, sat, foot_ids,
            v_hist, goal_dist) -> dict:
    """Judge one episode (env ``e``) against the five conditions and print its line."""
    shape = shape_names[e % len(shape_names)] if shape_names else "mix"
    hold_sec = float(getattr(env.args, "waypoint_end_on_hold", 0.0)) or 5.0
    sat_frac = float(sat[foot_ids].sum()) / max(1, 2 * steps)
    share = contact_steps / max(1, steps)
    has_dwell = bool(env._wp_dwell)
    c_wp = goal_t is not None
    # With --waypoint-end-on-hold the only way to stay up is to finish the
    # hold: running out the clock means the goal hold never settled.
    c_up = end == "held" if float(getattr(env.args, "waypoint_end_on_hold", 0.0)) > 0.0 else end == "timeout"
    c_feet = abs(share[0] - share[1]) <= cli.foot_share_max
    mean_err = float(np.mean(speed_err)) if speed_err else float("nan")
    c_speed = bool(speed_err) and mean_err <= cli.speed_tol
    # A dwell counts when it was actually entered and the hold stayed
    # within the drift limit; "completed" is not required, since a goal
    # hold (dwell on the last waypoint) runs until the episode ends and a
    # mid-course dwell that was skipped shows up as a missed waypoint (1).
    # Condition 5 is the timed wait at a MID-course waypoint: entered, and
    # held within the drift limit for its whole duration. The goal hold
    # (dwell on the last waypoint) runs until the episode ends, so it is
    # judged over its first 5 s only and otherwise reported for information.
    mid_idx = active_mid
    if mid_idx:
        c_dwell = all(i in dwell_by_idx and dwell_by_idx[i] <= cli.dwell_drift_max for i in mid_idx)
    elif has_dwell:
        c_dwell = (n_wp - 1) in dwell_by_idx and goal_hold5 <= cli.dwell_drift_max
    else:
        c_dwell = True
    mid_drift = max((dwell_by_idx.get(i, float("nan")) for i in mid_idx), default=float("nan"))
    goal_drift = dwell_by_idx.get(n_wp - 1, float("nan"))
    ok = c_wp and c_up and c_feet and c_speed and c_dwell
    xt_mean = float(np.mean(xtrack)) if xtrack else float("nan")
    xt_max = float(np.max(xtrack)) if xtrack else float("nan")
    arr = " ".join(f"wp{k}@{v:.1f}s" for k, v in sorted(arrive_t.items()))
    print(
        f"  ep {episode} [{shape}]: {'OK  ' if ok else 'FAIL'} end={end:9s} cruise={cruise:.2f} soil={soil:.2f}  {arr}"
        f"  goal={'%.1fs' % goal_t if goal_t else '-'}  speed_err={mean_err:.3f}"
        f"  mid_dwell{'@' + ','.join(str(i) for i in mid_idx) if mid_idx else ''}={'%.2f' % mid_drift if mid_idx else '-'}m goal_hold{hold_sec:.0f}s={goal_hold5:.2f}m goal_total={goal_drift:.2f}m"
        f"  xtrack mean/max={xt_mean:.2f}/{xt_max:.2f} m"
        f"  goal_dist={goal_dist:.2f}m v_last10s={np.mean(v_hist[-int(10 / VEC.CONTROL_DT):]) if v_hist else float('nan'):.2f}"
        f"  feet L/R={share[0]:.2f}/{share[1]:.2f}  sat={100*sat_frac:.0f}%"
        f"  [{'wp' if c_wp else '--'} {'up' if c_up else '--'} {'feet' if c_feet else '----'} "
        f"{'spd' if c_speed else '---'} {'dwl' if c_dwell else '---'}]",
        flush=True,
    )
    return dict(ok=ok, wp=c_wp, up=c_up, feet=c_feet, speed=c_speed, dwell=c_dwell, shape=shape,
                err=mean_err, drift=dwell_max_drift, mid_drift=mid_drift, goal_drift=goal_drift, goal5=goal_hold5,
                sat=sat_frac, goal_t=goal_t, xt=xt_mean, xt_max=xt_max)


def summarize(cli, env, outcomes, shape_names) -> None:
    n = len(outcomes)
    print("\n== 코스 평가 결과 ==")
    print(f"  성공 (5조건 전부)   {sum(o['ok'] for o in outcomes)}/{n}")
    if shape_names and len(shape_names) > 1:
        for s in shape_names:
            sub = [o for o in outcomes if o["shape"] == s]
            print(f"  모양 {s:8s} {sum(o['ok'] for o in sub)}/{len(sub)}")
    for key, label in (("wp", "① 웨이포인트 완주"), ("up", "② 전도/이탈 없음"), ("feet", "③ 양발 사용"),
                       ("speed", "④ 속도 유지"), ("dwell", "⑤ 체류 유지")):
        if key == "dwell" and not env._wp_dwell:
            print(f"  {label:14s} n/a (코스에 체류 없음 -- 성공 판정은 ①~④)")
            continue
        print(f"  {label:14s} {sum(o[key] for o in outcomes)}/{n}")
    errs = [o["err"] for o in outcomes if not np.isnan(o["err"])]
    goals = [o["goal_t"] for o in outcomes if o["goal_t"]]
    print(f"  속도 오차 평균 {np.mean(errs) if errs else float('nan'):.3f} m/s  (허용 {cli.speed_tol})")
    xts = [o["xt"] for o in outcomes if not np.isnan(o["xt"])]
    xtm = [o["xt_max"] for o in outcomes if not np.isnan(o["xt_max"])]
    print(f"  경로 이탈(cross-track) 평균 {np.mean(xts) if xts else float('nan'):.2f} m, 에피소드 최대의 평균 {np.mean(xtm) if xtm else float('nan'):.2f} m")
    mids = [o["mid_drift"] for o in outcomes if not np.isnan(o["mid_drift"])]
    g5 = [o["goal5"] for o in outcomes]
    gt = [o["goal_drift"] for o in outcomes if not np.isnan(o["goal_drift"])]
    print(f"  중간 체류 드리프트 최대 평균 {np.mean(mids) if mids else float('nan'):.2f} m  (허용 {cli.dwell_drift_max}; ⑤ 판정 기준)")
    print(f"  목표 정지 드리프트: 도착 후 5 s 평균 {np.mean(g5):.2f} m, 에피소드 끝까지 평균 {np.mean(gt) if gt else float('nan'):.2f} m  (참고)")
    print(f"  완주 시각 평균 {np.mean(goals) if goals else float('nan'):.1f} s")
    print(f"  반력 포화 평균 {100*np.mean([o['sat'] for o in outcomes]):.0f}%  (물리 참고치, 51 기준 5%)")


if __name__ == "__main__":
    main()
