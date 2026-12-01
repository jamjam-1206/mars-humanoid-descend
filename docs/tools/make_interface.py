"""configs/policy_interface.json for the slope-descent policy (built-in H1 contract + 26's observation layout)."""
import json, re, sys
from pathlib import Path

bundle = Path(sys.argv[1])
c = json.load(open(sys.argv[2], encoding="utf-8"))
order = c["joint_order"]


def pick(table, name, default=None):
    if name in table:
        return table[name]
    for pat, val in table.items():
        if re.fullmatch(pat, name):
            return val
    return default


joints = []
for i, n in enumerate(order):
    kp, kd = pick(c["gains"], n)
    lo, hi = pick(c["ranges"], n)
    joints.append({
        "policy_index": i, "name": n, "sim_name": "torso_1" if n == "torso" else n,
        "default_pos_rad": c["default_pos"][n], "kp": kp, "kd": kd,
        "effort_limit_Nm": pick(c["effort"], n), "speed_limit_rad_s": pick(c["speed"], n),
        "range_rad": [lo, hi],
        "mirror_index": c["mirror_perm"][i], "mirror_sign": c["mirror_sign"][i],
    })

doc = {
    "policy": "ko_jaemin slope_descent 5e (checkpoints/selected_slope5e_final.pt, sha256 4939103bde35f5faf4ddc30684fac94eba96b2e0b99e1be7e4c318e67efa53cb)",
    "robot": "Unitree H1 (Newton asset unitree_h1/usd_structured/h1.usda), 19 actuated joints; values = terrain/scripts/robot_contract.py built-in H1 (the tables 26/07/h1_symmetry carried)",
    "control": {
        "rate_hz": 50.0, "dt_s": 0.02, "gravity_m_s2": -3.721,
        "action_to_target": "q_target = default_pos + 0.5 * action (policy joint order), then clamp to the simulator joint limits (26_escape_env_vec.py step(): targets = default_pos_policy + 0.5*last_action; torch.clamp(targets, joint_limit_lo, joint_limit_hi))",
        "action_clip": "none before scaling; non-finite actions are replaced by 0 (torch.nan_to_num) and counted as action_nan",
        "action_filter_rate_limit_delay": "none; the target is applied at the same 20 ms step",
        "low_level": "joint PD in Newton/MuJoCo-Warp with kp/kd below, torque clamp = --effort-limits urdf (URDF ratings), joint speed clamp = --velocity-limits urdf, --motor-saturation-ratio 1.5",
        "inference": "deterministic mean action (GaussianDistribution mean); training std init 0.3, capped at 0.3",
    },
    "actor": {
        "arch": "MLP 256 -> 512 -> 256 -> 128 -> 19, ELU (rsl_rl.models.MLPModel), scalar Gaussian std",
        "checkpoint_keys": "actor_state_dict (mlp.0/2/4/6 weight,bias; distribution std), critic_state_dict, optimizer_state_dict, iter",
        "obs_normalization": "none (empirical_normalization: false)",
        "action_normalization": "none",
        "loader": "code/scripts/28_record_successes.py:load_policy(checkpoint, device, action_std=0.0) -> callable obs[N,256] -> action[N,19]; strict state-dict load; used by 55_eval_course.py and 59_live_demo.py",
        "probe": "eval/inference_probe.npz (+ .json): 12 observations and the expected mean actions, tolerance 1e-5",
        "critic": "same 256 input (no privileged observations)",
    },
    "observation": {
        "dim": 256, "dtype": "float32", "source": "code/scripts/26_escape_env_vec.py:_observation()",
        "frame": "body = root (pelvis) frame via quaternion_rotate_inverse(root_q, world vector); scan grid in the torso yaw frame",
        "slices": [
            {"range": [0, 3], "name": "root linear velocity", "unit": "m/s", "frame": "body", "scale": 1.0},
            {"range": [3, 6], "name": "root angular velocity", "unit": "rad/s", "frame": "body", "scale": 1.0},
            {"range": [6, 9], "name": "projected gravity", "unit": "unit vector", "frame": "body", "note": "world (0,0,-1) rotated into the body frame; standing upright -> (0,0,-1)"},
            {"range": [9, 12], "name": "command [vx, vy, yaw_rate]", "unit": "m/s, m/s, rad/s", "note": "generated INSIDE the env by the waypoint tracker (see command_generator); vy always 0; vx in [0, cruise], 0 while dwelling / after goal latch; yaw_rate clipped to +-0.45"},
            {"range": [12, 31], "name": "joint position - default_pos", "unit": "rad", "order": "policy joint order below", "scale": 1.0},
            {"range": [31, 50], "name": "joint velocity", "unit": "rad/s", "order": "policy joint order", "scale": 1.0},
            {"range": [50, 69], "name": "last action", "unit": "raw policy output (before 0.5 scaling)", "note": "stored at the start of step() as nan_to_num(action); reset to 0 on episode reset"},
            {"range": [69, 256], "name": "height scan 11 rows x 17 cols", "unit": "m, clipped to [-1, 1]", "index": "iy*17 + ix", "detail": "see scan"},
        ],
        "scan": {
            "grid": "x = linspace(-0.8, 0.8, 17) forward, y = linspace(-0.5, 0.5, 11) left, spacing 0.1 m, origin = root XY, rotated by the torso yaw (world z), flat index = iy*17 + ix (iy over y, ix over x)",
            "value": "clamp(torso_z - surface_z - 0.5, -1, 1), i.e. torso height above the local surface minus 0.5 m",
            "surface_z": "--scan-source surface (used for 5e): per cell the highest MPM particle inside the cell (cell = round((bx+0.8)/0.1), round((by+0.5)/0.1) in the yaw frame); cells with no particle fall back to DTM height + --scan-surface-offset (0.30 m); a per-run constant bias (mean(DTM+offset - particle top) at the first observation) is added so the particle surface matches the DTM surface on average",
            "dtm": "bilinear sample of the site DTM patch (terrain USD heightfield) at the env-local XY, border-clamped",
            "dropout": "--scan-dropout 0 (none) for training and all reported evaluations; --scan-dropout p / --scan-dropout-mode cell|block exist in 26 (per-episode fixed random mask, cells set to 0) but were NOT run",
            "noise": "none",
        },
        "command_generator": {
            "mode": "--walk-command-mode waypoint (26_escape_env_vec.py:_observation, waypoint branch)",
            "inputs": "7 waypoints in the site frame (--waypoints, randomized per episode: shape straight/S/V/W, rotation +-30 deg, jitter +-0.5 m lateral / +-0.3 m along), --site-xy, per-env cruise speed U[0.2,0.3] m/s",
            "tracking": "pure pursuit: lookahead 0.6 m, waypoint radius 0.5 m (arrive when inside OR passed along the segment), yaw_rate = 0.5 * heading_error (P, ki 0), clipped +-0.45 rad/s",
            "speed": "vx = cruise; ramps down linearly between brake radius 1.0 m and radius 0.5 m before a dwell point or the goal, floored at creep 0.2 m/s; vx = 0 while dwelling (timer running) and after the goal latch",
            "dwell": "--waypoint-dwell 2:3-10;3:3-10;4:3-10;6:60 with --waypoint-dwell-pick 2,3,4: one of waypoints 3/4/5 (0-based 2/3/4) dwells 3-10 s (drawn per episode), the goal (index 6) 60 s; the dwell anchor latches when root speed < 0.1 m/s or 1 s after arrival",
            "goal_latch": "_wp_done = reached the last waypoint (inside 0.5 m or passed its final segment) -> command 0 for the rest of the episode",
            "internal_state": "_wp_idx, _dwell_left, _dwell_anchor/_anchor_set, _hold_anchor/_hold_steps, _heading_int (always 0 with ki 0), _wp_done, _wp_cruise, per-env course _wp_env; all reset on episode reset, _heading_int also on waypoint advance",
        },
        "mirror": "h1_symmetry.py: joint permutation/sign per joint below; obs mirror = (vx, -vy, vz), (-wx, wy, -wz), (gx, -gy, gz), (cmd_x, -cmd_y, -yaw_rate), joints permuted/signed, last action likewise, scan rows flipped (iy -> 10-iy)",
    },
    "action": {
        "dim": 19, "order": "policy joint order below (same for obs joint slices and the action)",
        "sim_order": "Newton asset joint order; 26 maps through policy_to_newton (names, torso <-> torso_1)",
    },
    "joints": joints,
    "links": c["links"],
    "soil_contact_links": "--soil-contact-links all: every robot body couples to the MPM sand (not only Links.limbs)",
    "judging_constants": c["judging"],
}
(bundle / "configs/policy_interface.json").write_text(json.dumps(doc, ensure_ascii=False, indent=1), encoding="utf-8")
(bundle / "configs/h1_contract_builtin.json").write_text(json.dumps(c, ensure_ascii=False, indent=1), encoding="utf-8")
print("interface written,", len(joints), "joints")
