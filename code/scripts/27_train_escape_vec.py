# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Train the escape policy with RSL-RL PPO on the vectorised entrapment env.

Batch version of 23_train_escape.py: wraps :class:`EscapeEnvVec`
(26_escape_env_vec.py) — N robots and N soil windows in a single MuJoCo+MPM
solve — in the installed RSL-RL ``VecEnv`` contract and runs
``OnPolicyRunner``. The PPO configuration is imported from 23 so the single-
and multi-env trainers cannot drift apart.

Auto-reset happens inside ``EscapeEnvVec.step``: observations returned for
done envs already belong to the next episode, matching RSL-RL semantics.

Usage
-----
    python terrain/scripts/27_train_escape_vec.py --num-envs 16 --iterations 400 \
        --init-checkpoint <walking-or-escape-checkpoint>
"""

from __future__ import annotations

import argparse
import copy
import importlib.util
import sys
import time
from pathlib import Path
from types import ModuleType

import torch
from tensordict import TensorDict


def load_by_path(name: str, filename: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).with_name(filename)
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


VEC = load_by_path("escape_env_vec", "26_escape_env_vec.py")
TRAIN_SINGLE = load_by_path("train_escape_single", "23_train_escape.py")


# Largest observation magnitude handed to PPO (see EscapeVecAdapter._pack).
OBS_CLIP = 100.0


class EscapeVecAdapter:
    """RSL-RL VecEnv adapter over EscapeEnvVec (N environments)."""

    def __init__(self, env: "VEC.EscapeEnvVec"):
        self._env = env
        self.num_envs = env.num_envs
        self.num_actions = VEC.ACTION_DIM
        self.max_episode_length = env.max_episode_steps
        self.device = env.device
        self.episode_length_buf = torch.zeros(
            env.num_envs, dtype=torch.long, device=self.device
        )
        self.cfg = {"task": "mars-escape-vec", "num_obs": VEC.OBS_DIM}
        self._obs: torch.Tensor | None = None

    def _pack(self, obs: torch.Tensor) -> TensorDict:
        # A diverged env can hand back finite but astronomical values for the
        # one step before it is reset. Unclamped, a single such sample put a
        # value loss of 4.5e22 and a KL of 1e16 into one PPO update
        # (recover_r2b chunk 3, iteration 23). Nothing a healthy robot
        # reports comes near the bound (joint speeds peak around 50 rad/s),
        # so this is a no-op on sane data -- the convention legged_gym and
        # Isaac Lab's wrappers use for the same reason.
        obs = torch.clamp(obs, -OBS_CLIP, OBS_CLIP)
        return TensorDict({"policy": obs}, batch_size=[self.num_envs])

    def get_observations(self) -> TensorDict:
        if self._obs is None:
            self._obs = self._env.reset_all()
        return self._pack(self._obs)

    def step(
        self, actions: torch.Tensor
    ) -> tuple[TensorDict, torch.Tensor, torch.Tensor, dict]:
        obs, reward, done, info = self._env.step(actions.to(self.device))
        self.episode_length_buf += 1
        self.episode_length_buf[done] = 0
        extras = {
            "log": {
                "exit_distance_m": float(info["exit_distance"].mean()),
                "support_sink_mm": float(1000.0 * info["support_sink"].mean()),
                "on_feet_frac": float(
                    info["on_feet"].float().mean() if "on_feet" in info else 0.0
                ),
                "progress_dist_mm": float(
                    1000.0 * info["progress_dist"].mean()
                    if "progress_dist" in info
                    else 0.0
                ),
                # Count the escape once, on the step it happens. Escaping no
                # longer ends the episode, so the latched flag stays true for
                # every step that follows and would multiply the count by the
                # length of the tail.
                "escaped_per_step": float(
                    info["newly_escaped"].float().sum()
                    if "newly_escaped" in info
                    else info["escaped"].float().sum()
                ),
                "fallen_per_step": float(info["fallen"].float().sum()),
                # Recover task: successes, and the two quantities the success
                # test is made of. Without the pair, a flat success count
                # cannot be read as "never got high enough" against "got
                # high but never upright", which point at different fixes.
                "recovered_per_step": float(
                    info.get("newly_recovered", info["fallen"] * 0).float().sum()
                ),
                "recover_height_frac": float(
                    info["recover_height_frac"].mean()
                    if "recover_height_frac" in info
                    else 0.0
                ),
                "recover_tilt_deg": float(
                    57.2958 * info["recover_tilt_rad"].mean()
                    if "recover_tilt_rad" in info
                    else 0.0
                ),
                "recover_rise": float(
                    info["recover_rise"].mean() if "recover_rise" in info else 0.0
                ),
                "recover_posture": float(
                    info["recover_posture"].mean()
                    if "recover_posture" in info
                    else 0.0
                ),
                "recover_still": float(
                    info["recover_still"].mean() if "recover_still" in info else 0.0
                ),
                "recover_speed": float(
                    info["recover_speed"].mean() if "recover_speed" in info else 0.0
                ),
                "recover_home": float(
                    info["recover_home"].mean() if "recover_home" in info else 0.0
                ),
                "recover_overspeed": float(
                    info["recover_overspeed"].mean() if "recover_overspeed" in info else 0.0
                ),
                "recover_hold": float(
                    info["recover_hold"].mean() if "recover_hold" in info else 0.0
                ),
                "recover_travel_m": float(
                    info["recover_travel_m"].mean() if "recover_travel_m" in info else 0.0
                ),
                # Upright starts that fell over, counted once each on the
                # step the chain's fall test first holds.
                "refell_per_step": float(
                    info["newly_refell"].float().sum() if "newly_refell" in info else 0.0
                ),
                # The bar the success test used this iteration, the share of
                # envs that began on the floor, and the share currently
                # passing the standing test. Without the first, a curriculum
                # run cannot show what it was scored against; without the
                # second, every rollout mean is an unlabelled mixture of
                # upright and fallen starts.
                "recover_bar_m": float(
                    info["recover_bar_m"].mean() if "recover_bar_m" in info else 0.0
                ),
                "recover_started_down": float(
                    info["started_down"].float().mean()
                    if "started_down" in info
                    else 0.0
                ),
                "recover_standing_frac": float(
                    info["standing"].float().mean() if "standing" in info else 0.0
                ),
                # Walk task: how far along the start heading, how closely
                # the command is tracked, and how far the heading turned.
                "walk_along_m": float(
                    info["walk_along_m"].mean() if "walk_along_m" in info else 0.0
                ),
                "track_lin": float(
                    info["track_lin"].mean() if "track_lin" in info else 0.0
                ),
                "heading_drift_deg": float(
                    57.2958 * info["heading_drift_rad"].abs().mean()
                    if "heading_drift_rad" in info
                    else 0.0
                ),
                # Slope task: how episodes end and how far the robot slid.
                # Without these the round-over-round question -- is it dying
                # by toppling or by being carried past the drift limit --
                # cannot be answered from the logs.
                "swept_per_step": float(
                    info.get("swept", info["fallen"] * 0).float().sum()
                ),
                # The transition, not the latched flag -- counting the
                # flag scores one descent once per step that follows it.
                "descended_per_step": float(
                    info.get("newly_descended", info["fallen"] * 0)
                    .float()
                    .sum()
                ),
                "worst_drift_m": float(
                    info.get(
                        "worst_drift_m", info["exit_distance"] * 0
                    ).mean()
                ),
                "anchored_per_step": float(info["anchored"].float().sum()),
                # Optional: older environment revisions do not report these,
                # and the trainer has to stay runnable against them for
                # bisecting a regression.
                "diverged_per_step": float(
                    info["diverged"].float().sum() if "diverged" in info else 0.0
                ),
                "action_nan_per_step": float(
                    info["action_nan"].float().sum() if "action_nan" in info else 0.0
                ),
                "soil_bad_per_step": float(
                    info["soil_bad"].float().sum() if "soil_bad" in info else 0.0
                ),
            },
            "time_outs": info["timeout"].to(self.device),
        }
        for key, value in info.items():
            if key.startswith("r_"):  # walk reward terms, one by one
                extras["log"][key] = float(value.mean())
        self._obs = obs
        return self._pack(obs), reward.float(), done, extras


def _cap_exploration(runner, ceiling: float, floor: float | None = None) -> None:
    """Cap the loaded policy's per-joint exploration standard deviation.

    The published walking checkpoint explores its ankles at 1.15 rad against
    0.07 at the hips, which is reasonable for the task it was trained on and
    is not for this one: the ankle is the joint buried in the material, and
    slamming it through half a radian every 20 ms is what drives the soil
    solve to break. The same checkpoint run without exploration completes
    hundreds of steps untouched.

    Only the extremes are pulled in. The relative structure the walker learned
    is left alone, and nothing here limits what the policy can command -- the
    mean action is untouched, and the actuator's effort limit is still the
    only bound on what the robot may do.

    Args:
        runner: The RSL-RL on-policy runner, already loaded.
        ceiling: Largest per-joint standard deviation to keep [rad].
    """
    actor = runner.alg.actor
    for name, param in actor.named_parameters():
        if not name.endswith("std_param"):
            continue
        if floor is not None and floor > ceiling:
            # Contradictory bounds. Applied in sequence they set every joint
            # to exactly the floor -- which is what --min-action-std 0.5 with
            # the default --max-action-std 0.3 did to every recover run,
            # continuations included, overwriting the std the run had
            # learned. Treat the floor as the operative bound and lift the
            # ceiling to it, and say so.
            print(
                f"[train] WARNING --min-action-std {floor} > --max-action-std "
                f"{ceiling}: ceiling raised to the floor"
            )
            ceiling = floor
        with torch.no_grad():
            before = param.detach().clone()
            param.clamp_(max=ceiling)
            if floor is not None:
                param.clamp_(min=floor)
        print(
            f"[train] exploration std capped at {ceiling}"
            f"{f', floored at {floor}' if floor is not None else ''}: "
            f"max {float(before.max()):.2f} -> {float(param.max()):.2f}, "
            f"mean {float(before.mean()):.2f} -> {float(param.mean()):.2f}"
        )


def _plain(value):
    """Config values as YAML-safe plain data: paths and classes as strings."""
    if isinstance(value, dict):
        return {str(k): _plain(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_plain(v) for v in value]
    if isinstance(value, (str, int, float, bool)) or value is None:
        return value
    if isinstance(value, type):
        return f"{value.__module__}.{value.__qualname__}"
    return str(value)


def _monitored_ppo(std_floor: float | None, std_ceiling: float | None) -> type:
    """PPO that reports how far each update moved the policy.

    rsl_rl 5.0.1 measures KL only inside the adaptive schedule and logs
    neither KL nor the clip fraction, so a run at a fixed rate has no record
    of its step size. That is how recover_official_val trained at 3e-4 for
    31 iterations with a per-update KL of about 0.4-0.8 against ~0.015 at
    the 1e-5 its predecessor sat at, and collapsed (6/37 -> 2/37) without a
    logged trace of why. After each update this re-evaluates the actor on
    the rollout it was trained on and adds ``Loss/kl`` and
    ``Loss/clip_frac`` to the log.

    With bounds given, the exploration std is also held inside them after
    every update. The cap at load is applied once; afterwards the std is a
    free parameter the entropy bonus pushes up (0.50 -> 0.66 over the 171
    iterations of recover_official_main).

    Args:
        std_floor: Smallest per-joint std to keep after each update [rad], or None.
        std_ceiling: Largest per-joint std to keep after each update [rad], or None.
    """
    from rsl_rl.algorithms import PPO

    class MonitoredPPO(PPO):
        def update(self):  # noqa: D102 - see _monitored_ppo
            storage = self.storage
            obs = storage.observations.flatten(0, 1).clone()
            actions = storage.actions.flatten(0, 1).clone()
            old_log_prob = storage.actions_log_prob.flatten(0, 1).squeeze(-1).clone()
            old_params = tuple(p.flatten(0, 1).clone() for p in storage.distribution_params)
            # How much of the return the critic explained BEFORE this update
            # (1 = exact, 0 = a constant, negative = worse than a constant). No
            # sand run logged it, and the S3-S5 fine-tunes turned out to have
            # moved the actor on a critic that was nearly a constant.
            returns = storage.returns.flatten(0, 1).squeeze(-1)
            values = storage.values.flatten(0, 1).squeeze(-1)
            var_returns = returns.var()
            explained = 1.0 - (returns - values).var() / var_returns if var_returns > 0 else torch.zeros(())
            loss_dict = super().update()
            loss_dict["explained_variance"] = float(explained)
            # The measuring forward pass replaces the actor's current
            # distribution, which the runner's logger reads for
            # Policy/mean_std; a no-grad view of std_param left there made
            # that read fail. Put the update's own distribution back.
            distribution = self.actor.distribution
            kept = distribution._distribution
            with torch.no_grad():
                self.actor(obs, stochastic_output=True)
                new_params = self.actor.output_distribution_params
                kl = self.actor.get_kl_divergence(old_params, new_params).mean()
                ratio = torch.exp(self.actor.get_output_log_prob(actions) - old_log_prob)
                clip_frac = ((ratio - 1.0).abs() > self.clip_param).float().mean()
            distribution._distribution = kept
            loss_dict["kl"] = float(kl)
            loss_dict["clip_frac"] = float(clip_frac)
            if std_floor is not None or std_ceiling is not None:
                for name, param in self.actor.named_parameters():
                    if name.endswith("std_param"):
                        with torch.no_grad():
                            param.clamp_(min=std_floor, max=std_ceiling)
            return loss_dict

    return MonitoredPPO


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=16)
    parser.add_argument("--iterations", type=int, default=400)
    parser.add_argument("--steps-per-env", type=int, default=64)
    parser.add_argument("--save-interval", type=int, default=25)
    parser.add_argument("--episode-seconds", type=float, default=10.0)
    parser.add_argument(
        "--max-action-std",
        type=float,
        default=0.3,
        help=(
            "Cap on the warm-started policy's per-joint exploration standard "
            "deviation [rad]. The published walking checkpoint explores its "
            "ankles at 1.15, which is the joint sitting in the soil."
        ),
    )
    parser.add_argument(
        "--load-actor-only",
        action="store_true",
        help=(
            "Warm-start the actor only; critic and optimizer start fresh. "
            "Use with --critic-warmup-iterations when the checkpoint comes "
            "from a different task."
        ),
    )
    parser.add_argument(
        "--min-action-std",
        type=float,
        default=None,
        help=(
            "Floor on the warm-started policy's per-joint exploration std "
            "[rad]. The release walker explores at 0.07-0.30, which is 50 Hz "
            "jitter a PD-held pose filters out -- nothing in it discovers a "
            "multi-second roll or push-up -- and a narrow std also makes the "
            "adaptive-KL budget ~16x tighter than at the IsaacLab init std "
            "of 1.0, which is what drives the rate to its floor. Set this "
            "together with --desired-kl for a task the checkpoint never did."
        ),
    )
    parser.add_argument(
        "--learning-rate",
        type=float,
        default=None,
        help=(
            "Override PPO's initial learning rate (23's config: 3e-4). Every "
            "walk fine-tuning round at 3e-4 with 1024 samples per update got "
            "slower iteration over iteration, whatever the reward weights."
        ),
    )
    parser.add_argument(
        "--desired-kl",
        type=float,
        default=None,
        help="Override the adaptive learning-rate schedule's KL target (23's config: 0.01).",
    )
    parser.add_argument(
        "--schedule",
        choices=("adaptive", "fixed"),
        default=None,
        help=(
            "Learning-rate schedule [default: 23's config, adaptive]. With a "
            "warm-started actor of narrow std the adaptive-KL schedule cuts "
            "the rate 1.5x per minibatch whenever KL exceeds twice the target, "
            "which drove recover_valid1 to rsl_rl's 1e-5 floor in its first "
            "main iteration and kept it there on 158 of 201 iterations, so the "
            "configured --learning-rate was only ever the starting value. "
            "'fixed' trains at --learning-rate throughout; pick it small."
        ),
    )
    parser.add_argument(
        "--num-learning-epochs",
        type=int,
        default=None,
        help=(
            "PPO epochs per update [default: 23's config, 5]. Each epoch is "
            "--num-mini-batches Adam steps on the same rollout, so this sets "
            "how far one update can move the policy."
        ),
    )
    parser.add_argument(
        "--num-mini-batches",
        type=int,
        default=None,
        help="Minibatches per epoch [default: 23's config, 4].",
    )
    parser.add_argument(
        "--hold-action-std",
        action="store_true",
        help=(
            "Clamp the exploration std to [--min-action-std, --max-action-std] "
            "after every update, not only at load (the entropy bonus otherwise "
            "drifts it upward)."
        ),
    )
    parser.add_argument(
        "--critic-warmup-iterations",
        type=int,
        default=0,
        help=(
            "Train only the critic for this many iterations, actor frozen, before PPO proper. "
            "The warm-started critic learned IsaacLab's reward, not this one, and every walk "
            "round peaked near iteration 25 and then slowed whatever the reward shape or step "
            "size. Checkpoint numbers afterwards count actor iterations."
        ),
    )
    parser.add_argument(
        "--critic-warmup-lr",
        type=float,
        default=None,
        help=(
            "Fixed learning rate of the critic warm-up [default: the PPO rate]. The warm-ups so "
            "far ran at 1e-5 (the adaptive floor the start checkpoint carried) and left the critic "
            "near a constant; the critic alone tolerates the usual 3e-4."
        ),
    )
    parser.add_argument(
        "--no-value-clip",
        action="store_true",
        help=(
            "Train the critic without PPO's clipped value loss. The clip (0.2) is meant for "
            "normalised returns; this env's rewards are not scaled by dt, so returns sit near "
            "10^2-10^3 and a clipped critic can move at most 0.2 per update towards them."
        ),
    )
    parser.add_argument(
        "--symmetry",
        choices=("off", "log", "augment", "mirror", "both"),
        default="off",
        help=(
            "Left-right symmetry through rsl_rl's symmetry_cfg and h1_symmetry.py. log: record "
            "Loss/symmetry only. augment: mirrored samples in the PPO update. mirror: rsl_rl's mirror "
            "loss. both: the two together. A warm-started policy that is not symmetric gets no actor "
            "gradient from augmentation alone (its mirrored samples fall outside the PPO clip), so use "
            "mirror or both when fine-tuning."
        ),
    )
    parser.add_argument(
        "--mirror-loss-coeff",
        type=float,
        default=0.1,
        help="Weight of rsl_rl's mirror loss with --symmetry mirror or both.",
    )
    parser.add_argument(
        "--log-dir", type=Path, default=Path("terrain/output/escape_training")
    )
    parser.add_argument(
        "--snapshot-path", type=Path, default=VEC.DEFAULT_SNAPSHOT
    )
    parser.add_argument(
        "--init-checkpoint",
        type=Path,
        default=None,
        help=(
            "Warm-start from this checkpoint (walking or a previous escape "
            "round); the network shape [512, 256, 128] and state-dict layout "
            "match, so learned balance transfers directly."
        ),
    )
    cli, passthrough = parser.parse_known_args()

    env_args = VEC.build_args(
        [
            "--num-envs",
            str(cli.num_envs),
            "--episode-seconds",
            str(cli.episode_seconds),
        ]
        + passthrough
    )
    env_args.snapshot_path = cli.snapshot_path

    core = VEC.EscapeEnvVec(env_args)
    env = EscapeVecAdapter(core)

    from rsl_rl.runners import OnPolicyRunner

    log_dir = cli.log_dir.expanduser().resolve() / time.strftime("%m%d_%H%M")
    log_dir.mkdir(parents=True, exist_ok=True)
    cfg = TRAIN_SINGLE.train_cfg(cli)
    cfg["run_name"] = f"vec_{cli.num_envs}env"
    if cli.learning_rate is not None:
        cfg["algorithm"]["learning_rate"] = cli.learning_rate
    if cli.desired_kl is not None:
        cfg["algorithm"]["desired_kl"] = cli.desired_kl
    if cli.schedule is not None:
        cfg["algorithm"]["schedule"] = cli.schedule
    if cli.num_learning_epochs is not None:
        cfg["algorithm"]["num_learning_epochs"] = cli.num_learning_epochs
    if cli.num_mini_batches is not None:
        cfg["algorithm"]["num_mini_batches"] = cli.num_mini_batches
    if cli.no_value_clip:
        cfg["algorithm"]["use_clipped_value_loss"] = False
    std_floor = std_ceiling = None
    if cli.hold_action_std:
        std_floor = cli.min_action_std
        std_ceiling = cli.max_action_std
        if std_floor is not None and std_floor > std_ceiling:
            std_ceiling = std_floor
    cfg["algorithm"]["class_name"] = _monitored_ppo(std_floor, std_ceiling)
    if cli.symmetry != "off":
        symmetry = load_by_path("h1_symmetry", "h1_symmetry.py")
        mirrors = cli.symmetry in ("mirror", "both")
        cfg["algorithm"]["symmetry_cfg"] = {
            "use_data_augmentation": cli.symmetry in ("augment", "both"),
            "use_mirror_loss": mirrors,
            "data_augmentation_func": symmetry.compute_symmetric_states,
            "mirror_loss_coeff": cli.mirror_loss_coeff if mirrors else 0.0,
        }
        if cli.symmetry == "augment" and cli.init_checkpoint is not None:
            print(
                "[train] WARNING --symmetry augment on a warm start: mirrored samples of a "
                "non-symmetric policy fall outside the PPO clip and give the actor no gradient; "
                "use --symmetry both"
            )
    if (
        cli.init_checkpoint is not None
        and cfg["algorithm"].get("schedule", "adaptive") == "fixed"
        and cfg["algorithm"]["learning_rate"] > 3.0e-5
    ):
        # recover_official_val: fixed 3e-4 on a warm-started actor took
        # ~30x the steps its predecessor trained at and collapsed it in 31
        # iterations (6/37 -> 2/37); the adaptive control run of the same
        # command sat at 1e-5 and improved.
        print(
            f"[train] WARNING fixed lr {cfg['algorithm']['learning_rate']:g} on a "
            "warm-started policy: above 3e-5 this broke PPO's trust region "
            "for recover (see Loss/kl); prefer --schedule adaptive or <=3e-5"
        )
    print(
        f"[train] PPO lr {cfg['algorithm']['learning_rate']:g}, "
        f"desired_kl {cfg['algorithm']['desired_kl']:g}, "
        f"schedule {cfg['algorithm'].get('schedule', 'adaptive')}, "
        f"{cfg['num_steps_per_env']} steps/env, "
        f"{cfg['algorithm'].get('num_learning_epochs', '?')} epochs x "
        f"{cfg['algorithm'].get('num_mini_batches', '?')} minibatches"
        f"{f', std held in [{std_floor}, {std_ceiling}]' if cli.hold_action_std else ''}"
        f"{', value clip off' if cli.no_value_clip else ''}"
        f"{f', symmetry {cli.symmetry} (mirror coeff {cli.mirror_loss_coeff:g})' if cli.symmetry != 'off' else ''}"
    )
    # Kept before the runner is built: rsl_rl pops class_name out of cfg.
    cfg_record = copy.deepcopy(cfg)
    runner = OnPolicyRunner(
        env, cfg, log_dir=str(log_dir), device=str(env.device)
    )
    # Run provenance the way Isaac Lab's own rsl_rl train script records it:
    # the repo's git state through the runner, and the configs as YAML. Until
    # now every run's git/ folder held only rsl_rl's own diff, and the CLI
    # flags that shaped a run (init checkpoint, schedule, warm-up) were
    # nowhere but the shell history.
    from isaaclab.utils.io import dump_yaml

    runner.add_git_repo_to_log(__file__)
    params = log_dir / "params"
    dump_yaml(str(params / "agent.yaml"), _plain(cfg_record))
    dump_yaml(str(params / "env.yaml"), _plain(vars(env_args)))
    dump_yaml(str(params / "train_cli.yaml"), _plain(vars(cli)))
    if cli.init_checkpoint is not None:
        load_cfg = None
        if cli.load_actor_only:
            # The checkpoint's critic was fit to another task's reward and
            # its Adam moments to that task's gradients; carrying both in
            # normalises the first ~40 iterations of this task by the wrong
            # scale. Take the actor, start the rest fresh.
            load_cfg = {"actor": True, "critic": False, "optimizer": False, "iteration": False}
        runner.load(str(cli.init_checkpoint.expanduser().resolve()), load_cfg=load_cfg)
        runner.current_learning_iteration = 0
        # load() restores the checkpoint's optimizer state, learning rate
        # included, and both release checkpoints carry 1e-5 -- the adaptive
        # schedule's floor, where their own training ended. Until 2026-10-03
        # this was written back only when --learning-rate was passed, so
        # every warm-started recover run spent its critic warm-up at 1e-5,
        # and the adaptive schedule then kept it there (see the floor note
        # on --desired-kl). Always start from the configured rate.
        for group in runner.alg.optimizer.param_groups:
            group["lr"] = runner.alg.learning_rate
        print(
            f"[train] warm-started from {cli.init_checkpoint}"
            f"{' (actor only)' if cli.load_actor_only else ''}, "
            f"lr {runner.alg.learning_rate:g}"
        )
        _cap_exploration(runner, cli.max_action_std, cli.min_action_std)
    print(f"[train] envs={cli.num_envs}  logging to {log_dir}")
    if cli.critic_warmup_iterations > 0:
        actor_params = list(runner.alg.actor.parameters())
        for param in actor_params:
            param.requires_grad_(False)
        # A frozen actor reads KL ~ 0, and the adaptive schedule would take
        # that as licence to raise the rate by 1.5x every minibatch.
        schedule = runner.alg.schedule
        runner.alg.schedule = "fixed"
        main_lr = runner.alg.learning_rate
        if cli.critic_warmup_lr is not None:
            runner.alg.learning_rate = cli.critic_warmup_lr
            for group in runner.alg.optimizer.param_groups:
                group["lr"] = cli.critic_warmup_lr
        print(
            f"[train] critic warm-up: {cli.critic_warmup_iterations} iterations, actor frozen, "
            f"lr {runner.alg.learning_rate:g}"
        )
        # Warm-up writes its events and checkpoints to a subdirectory. In the
        # same directory it opened a second TensorBoard writer over steps
        # 0..N-1 and left a model_{N-1}.pt that is not an actor iteration, and
        # the recipe's "read Loss/learning_rate at iteration 0" check read the
        # warm-up's fixed 3e-4 -- hiding that the main run sat at the floor.
        # rsl_rl 5 keeps the directory on runner.logger and opens a new
        # writer at the start of every learn() call, so pointing the logger
        # at a subdirectory for the warm-up and back afterwards is enough.
        main_log_dir = runner.logger.log_dir
        runner.logger.log_dir = str(Path(main_log_dir) / "critic_warmup")
        Path(runner.logger.log_dir).mkdir(parents=True, exist_ok=True)
        runner.learn(num_learning_iterations=cli.critic_warmup_iterations)
        if getattr(runner.logger, "writer", None) is not None:
            runner.logger.writer.close()
        runner.logger.log_dir = main_log_dir
        for param in actor_params:
            param.requires_grad_(True)
        runner.alg.schedule = schedule
        runner.alg.learning_rate = main_lr
        for group in runner.alg.optimizer.param_groups:
            group["lr"] = main_lr
        runner.current_learning_iteration = 0
        print("[train] critic warm-up done; actor unfrozen")
    runner.learn(num_learning_iterations=cli.iterations)
    print("[train] done")


if __name__ == "__main__":
    main()
