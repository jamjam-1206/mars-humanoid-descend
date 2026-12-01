"""inference_probe.npz for the slope-descent policy: fixed observation batches and the actor's mean action.
Loader = the same one the evaluator/recorder use (28_record_successes.load_policy, rsl_rl MLPModel, strict load).
Run from C:\\CAPSTONE with the Isaac Sim python."""
import hashlib, importlib.util, json, sys
from pathlib import Path
import numpy as np, torch

bundle = Path(sys.argv[1])
ckpt = bundle / "checkpoints/selected_slope5e_final.pt"
spec = importlib.util.spec_from_file_location("rec", r"C:\CAPSTONE\terrain\scripts\28_record_successes.py")
REC = importlib.util.module_from_spec(spec); spec.loader.exec_module(REC)
policy, hidden = REC.load_policy(ckpt, "cpu")
print("hidden layers:", hidden)

OBS, ACT = 256, 19
rng = np.random.default_rng(20261102)
names, obs = [], []
# 1) all zero
names.append("zeros"); obs.append(np.zeros(OBS, np.float32))
# 2) standing still on level ground, no command: gravity projected to -z in the body frame, scan 0 (= torso 0.5 m above surface)
o = np.zeros(OBS, np.float32); o[6:9] = [0.0, 0.0, -1.0]
names.append("stand_level_cmd0"); obs.append(o)
# 3) cruise command 0.25 m/s forward, standing
o = o.copy(); o[9:12] = [0.25, 0.0, 0.0]
names.append("stand_level_cmd0.25"); obs.append(o)
# 4) 25 deg downhill facing: gravity tilted forward in the body frame, scan slopes down ahead (+x rows higher = further ahead -> lower ground -> larger scan value)
o = o.copy(); o[6:9] = [np.sin(np.deg2rad(25)), 0.0, -np.cos(np.deg2rad(25))]
xs = -0.8 + 0.1 * np.arange(17); ys = -0.5 + 0.1 * np.arange(11)
scan = np.array([[np.tan(np.deg2rad(25)) * x for x in xs] for y in ys], np.float32).reshape(-1)  # ground drops ahead -> torso higher above it
o[69:256] = np.clip(scan, -1.0, 1.0)
names.append("downhill25_cmd0.25"); obs.append(o)
# 5-12) seeded random observations in plausible ranges
for k in range(8):
    o = np.zeros(OBS, np.float32)
    o[0:3] = rng.uniform(-0.5, 0.5, 3); o[3:6] = rng.uniform(-1.0, 1.0, 3)
    g = rng.normal(size=3); g[2] = -abs(g[2]) - 2.0; o[6:9] = g / np.linalg.norm(g)
    o[9:12] = [rng.uniform(0.0, 0.3), 0.0, rng.uniform(-0.45, 0.45)]
    o[12:31] = rng.uniform(-0.5, 0.5, 19); o[31:50] = rng.uniform(-3.0, 3.0, 19); o[50:69] = rng.uniform(-1.0, 1.0, 19)
    o[69:256] = rng.uniform(-0.3, 0.3, 187)
    names.append(f"random_{k}"); obs.append(o)
obs = np.stack(obs).astype(np.float32)
with torch.no_grad():
    act = policy(torch.from_numpy(obs)).cpu().numpy().astype(np.float32)
# batch invariance check: single-row calls give the same rows
with torch.no_grad():
    single = np.stack([policy(torch.from_numpy(obs[i:i + 1])).cpu().numpy()[0] for i in range(len(obs))])
assert np.allclose(single, act, atol=1e-6), "batch vs single mismatch"
sha = hashlib.sha256(ckpt.read_bytes()).hexdigest()
np.savez(bundle / "eval/inference_probe.npz", obs=obs, action_mean=act, names=np.array(names),
         q_target_rad=np.zeros_like(act) + 0.5 * act)  # q_target = default_pos + 0.5*action; default_pos per joint in configs/policy_interface.json
(bundle / "eval/inference_probe.json").write_text(json.dumps({
    "model_sha256": sha,
    "model_file": "checkpoints/selected_slope5e_final.pt",
    "loader": "code/scripts/28_record_successes.py:load_policy(checkpoint, device, action_std=0.0) -> rsl_rl.models.MLPModel, actor_state_dict, strict",
    "obs_dim": OBS, "action_dim": ACT, "hidden_layers": list(hidden),
    "arrays": {
        "obs": "[12, 256] float32 actor input, layout in configs/policy_interface.json (no normalization)",
        "action_mean": "[12, 19] float32 deterministic actor output (Gaussian mean), BEFORE post-processing",
        "q_target_rad": "[12, 19] 0.5*action only; add default_pos (policy joint order) and clamp to the joint limits to get the PD target",
        "names": "[12] case labels: zeros, stand_level_cmd0, stand_level_cmd0.25, downhill25_cmd0.25 (synthetic), random_0..7 (seed 20261102, uniform ranges in the generator)",
    },
    "tolerance": "max |delta| <= 1e-5 (float32 CPU; a CUDA run of the same weights is within ~1e-5)",
    "note": "synthetic observations, not recorded from the simulator; they check the loader/weights/layout, not task success",
    "generator": "docs/tools/make_probe.py (this bundle), run: python make_probe.py <bundle dir>",
    "max_abs_action": float(np.abs(act).max()),
}, indent=1), encoding="utf-8")
print("probe written; max |action| =", float(np.abs(act).max()), "rows", act.shape)
print(np.round(act[1], 3))
