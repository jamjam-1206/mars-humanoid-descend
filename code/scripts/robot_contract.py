"""Robot contract: every robot-specific constant the crisis tasks assume, in one place.

Without a contract file the loader returns the built-in Unitree H1 tables, byte-for-byte the values the
scripts carried before (07_h1_mars_newton.py, 26_escape_env_vec.py, h1_symmetry.py, getup_lab/*), so the
existing H1 runs are unchanged. With ``--robot <name|path.yaml>`` (or the environment variable
``CAPSTONE_ROBOT``) the same scripts read ``package/robots/<name>.yaml`` instead.

Usage::

    from robot_contract import load
    robot = load(args.robot)            # None -> $CAPSTONE_ROBOT -> built-in H1
    robot.joint_order, robot.default_pos, robot.gains[name], robot.links.feet, robot.judging[...]

The contract never imports simulators; ``newton_asset_path()`` and ``import_symbol()`` resolve lazily.

No ``from __future__ import annotations`` here on purpose: the module is loaded by path (spec_from_file_location)
and dataclasses cannot resolve string annotations for a module that is not in ``sys.modules``.
"""
import importlib
import os
import re
from dataclasses import dataclass, field
from pathlib import Path

_SCRIPTS = Path(__file__).resolve().parent
_PACKAGE_ROBOTS = _SCRIPTS.parents[1] / "package" / "robots"

# ---------------------------------------------------------------- built-in H1 (the values the code had)
_H1_JOINT_ORDER = (
    "left_hip_yaw", "right_hip_yaw", "torso", "left_hip_roll", "right_hip_roll",
    "left_shoulder_pitch", "right_shoulder_pitch", "left_hip_pitch", "right_hip_pitch",
    "left_shoulder_roll", "right_shoulder_roll", "left_knee", "right_knee",
    "left_shoulder_yaw", "right_shoulder_yaw", "left_ankle", "right_ankle", "left_elbow", "right_elbow",
)
_H1_DEFAULT_POS = {
    "left_hip_yaw": 0.0, "left_hip_roll": 0.0, "left_hip_pitch": -0.28, "left_knee": 0.79, "left_ankle": -0.52,
    "right_hip_yaw": 0.0, "right_hip_roll": 0.0, "right_hip_pitch": -0.28, "right_knee": 0.79, "right_ankle": -0.52,
    "torso": 0.0,
    "left_shoulder_pitch": 0.28, "left_shoulder_roll": 0.0, "left_shoulder_yaw": 0.0, "left_elbow": 0.52,
    "right_shoulder_pitch": 0.28, "right_shoulder_roll": 0.0, "right_shoulder_yaw": 0.0, "right_elbow": 0.52,
}
_H1_MIRROR_PERM = (1, 0, 2, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17)
_H1_MIRROR_SIGN = (-1, -1, -1, -1, -1, 1, 1, 1, 1, -1, -1, 1, 1, -1, -1, 1, 1, 1, 1)
_H1_RANGES = {
    ".*_hip_yaw": (-0.43, 0.43), ".*_hip_roll": (-0.43, 0.43), ".*_hip_pitch": (-3.14, 2.53),
    ".*_knee": (-0.26, 2.05), ".*_ankle": (-0.87, 0.52), "torso": (-2.35, 2.35),
    ".*_shoulder_pitch": (-2.87, 2.87), "left_shoulder_roll": (-0.34, 3.11), "right_shoulder_roll": (-3.11, 0.34),
    "left_shoulder_yaw": (-1.3, 4.45), "right_shoulder_yaw": (-4.45, 1.3), ".*_elbow": (-1.25, 2.61),
}


def _h1_gains(name: str) -> tuple[float, float]:
    if "ankle" in name:
        return 20.0, 4.0
    if "shoulder" in name or "elbow" in name:
        return 40.0, 10.0
    if "hip_yaw" in name or "hip_roll" in name:
        return 150.0, 5.0
    return 200.0, 5.0


def _h1_rating(name: str) -> tuple[float, float]:
    """H1 URDF rating (effort [N*m], speed [rad/s]) as getup_lab's _MOTORS groups them."""
    if "knee" in name:
        return 300.0, 14.0
    if "ankle" in name:
        return 40.0, 9.0
    if "shoulder_yaw" in name or "elbow" in name:
        return 18.0, 20.0
    if "shoulder" in name:
        return 40.0, 9.0
    return 200.0, 23.0


def _first(patterns: dict, name: str, default=None):
    for pat, val in patterns.items():
        if re.fullmatch(pat, name):
            return val
    return default


@dataclass(frozen=True)
class Links:
    root: str = "pelvis"
    torso: str = "torso_link"
    feet: tuple[str, ...] = ("left_ankle_link", "right_ankle_link")
    knees: tuple[str, ...] = ("left_knee_link", "right_knee_link")
    limbs: tuple[str, ...] = ("ankle_link", "pelvis", "torso_link", "knee_link", "elbow_link")
    """Suffixes of the bodies that meet the sand with --soil-contact-links limbs (feet included)."""


@dataclass(frozen=True)
class RobotContract:
    name: str
    joint_order: tuple[str, ...]
    default_pos: dict[str, float]
    gains: dict[str, tuple[float, float]]
    effort: dict[str, float]
    speed: dict[str, float]
    ranges: dict[str, tuple[float, float]]
    mirror_perm: tuple[int, ...]
    mirror_sign: tuple[int, ...]
    links: Links = field(default_factory=Links)
    sim_aliases: dict[str, str] = field(default_factory=lambda: {"torso_1": "torso"})
    """Simulator joint name -> policy joint name (the Newton H1 asset calls the waist joint torso_1)."""
    sim_effort_limits: dict[str, float] = field(default_factory=lambda: {"ankle": 100.0, "default": 300.0})
    """--effort-limits sim: substring -> limit [N*m] (07/26 used 100 for ankles, 300 elsewhere)."""
    leg_joints: tuple[str, ...] = (".*_hip_yaw", ".*_hip_roll", ".*_hip_pitch", ".*_knee", ".*_ankle")
    judging: dict = field(default_factory=lambda: {
        "stand_height_m": 0.70, "stand_height_rigid_lab_m": 0.90, "stand_tilt_rad": 0.20,
        "fall_height_m": 0.50, "fall_tilt_rad": 0.65, "knee_over_foot_m": 0.20, "nonfoot_clearance_m": 0.12,
        "down_seconds": 2.0, "leg_extension_m": 0.88, "foot_contact_force_n": 48.0, "foot_slide_force_n": 5.0,
        "pull_force_start_n": 115.0, "speed_ceiling_mps": 0.3,
    })
    assets: dict = field(default_factory=lambda: {
        "newton_usd": "newton_asset:unitree_h1/usd_structured/h1.usda",
        "isaaclab_cfg": "isaaclab_assets:H1_CFG",
        "isaaclab_rough_env_cfg": "isaaclab_tasks.manager_based.locomotion.velocity.config.h1.rough_env_cfg:H1RoughEnvCfg",
        "isaaclab_rewards_cfg": "isaaclab_tasks.manager_based.locomotion.velocity.config.h1.rough_env_cfg:H1Rewards",
    })
    scan_rows: int = 11
    scan_cols: int = 17
    mass_kg: float = 51.6
    pelvis_height_m: float = 1.05
    """Root height in the default standing pose on rigid ground [m] (the lab spawns the H1 at 1.05)."""
    lab_actuator: str = "dc"
    """Isaac Lab actuator model of the lab stack: ``"dc"`` (DCMotorCfg, explicit PD with the rated torque-speed curve;
    the H1) or ``"implicit"`` (PhysX drive PD clamped at the rated torque and speed). The explicit PD is unstable at
    the lab's 5 ms step on light distal links (G1 ankles/forearms: kd*dt/I > 2 -> chatter at 10^4 rad/s^2)."""
    lab_regularizer_scope: str = "all"
    """Joints the lab's joint-acceleration/torque/velocity penalties sum over: ``"all"`` (the H1 recipe, weights then
    scaled by 19/n joints) or ``"legs"`` (:attr:`leg_joints` only, raw H1 weights -- Isaac Lab's own G1 recipe; a light
    37-joint robot otherwise pays 3-8x the H1 per step and PPO learns to fall at once)."""
    lab_reset_scale: float = 1.0
    """Factor on the lab walk task's reset perturbation (spawn roll/pitch up to 0.15 rad, root velocity up to 0.5 m/s
    and 0.5 rad/s -- the state the get-up hands over, sized for the H1). 1.0 = the H1 recipe."""
    lab_resume_lr: str = "restart"
    """Learning rate of a resumed lab stage (walk3b/walk4/v8sb), read by ``package/common/launch.ps1``: ``"restart"``
    (rsl_rl's own behaviour -- the adaptive rate restarts at the config's 1e-3; the H1 recipe) or ``"carry"`` (the
    launcher passes the previous checkpoint's rate). The restart wrecked the G1 walker in one iteration (2026-11-01)."""
    lab_entropy_coef: float | None = None
    """Cap on the PPO entropy bonus of every lab stage (``None`` = each recipe's own value, 0.01 for the H1 walk and
    get-up). Robots with many lightly-penalised joints let the bonus inflate the action noise until the walker falls:
    the G1's mean action std rose 1.97 -> 2.47 over walk4 (legs 0.21 -> 0.85) and tracking decayed 0.42 -> 0.08
    before a cliff at iteration ~4950 (2026-11-01); the H1 legs stay at 0.05-0.44 under 0.01. 0.002 is the value the
    H1 get-up refine stage already uses for the same symptom."""
    lab_rewards: dict = field(default_factory=dict)
    """Reward-weight overrides of the lab stacks, ``{"walk": {term: weight}, "getup": {term: weight}}`` (``getup_lab`` applies
    them after each recipe's own ``__post_init__``; ``None`` removes a term). Term names are the attributes of the recipe's
    rewards class (``walk_env_cfg.H1WalkRewards*``, ``getup_env_cfg.GetupRewards*``); the weights are absolute, i.e. after the
    recipe's own ``JOINT_COUNT_SCALE``. Empty = the H1 recipe. This is the tuning knob for stages 1-2 without editing Python."""
    fallen_states: str | None = None
    """Harvested fallen poses of this robot for the get-up judge and recording (``56_fall_harvest.py`` npz, path
    relative to the repository root). ``None`` = the H1 release set ``terrain/release/fsm/fallen_states_it25_irregular.npz``
    that ``package/common/physics.yaml`` names. The set is a joint-state table of one robot: the G1 judge crashed on the
    H1 set (26 vs 44 values per env, 2026-11-02). ``package/tasks/getup/harvest.ps1`` writes ``package/robots/<name>_fallen_states.npz``."""
    collision_from_geometry: bool = False
    """True: 26 adds the fitted boxes of ``<name>_soil_geometry.json`` as colliders (assets whose limbs have no
    primitive collider, e.g. the G1's visual-mesh limbs). False for the H1, whose asset carries primitives."""
    soil_params_file: str | None = None
    """Optional file name next to the contract for the lab soil-law parameters (e.g. ``g1_soil_params_S2.json``
    from a calibration on another soil preset); None uses ``<name>_soil_params.json``."""
    walk_clip: dict[str, tuple[float, float]] = field(default_factory=dict)
    """Joint-name regex -> (lo, hi) [rad]: a narrower position-target clip for the walking policy only
    (the lab walk envs and the sand env outside ``recover`` apply it on top of :attr:`ranges`)."""
    source: str = "built-in"

    def soil_geometry_path(self) -> Path:
        """``package/robots/<name>_soil_geometry.json`` (written by package/tools/draft_soil_geometry.py)."""
        if self.source == "built-in":
            return _PACKAGE_ROBOTS / "h1_soil_geometry.json"
        return Path(self.source).with_name(f"{self.name}_soil_geometry.json")

    def soil_params_path(self, fallback: bool = True) -> Path:
        """The lab soil-law parameter file for this robot (81_fit_soil_law.py output).

        Built-in H1: ``terrain/getup_lab/soil_params_gusev_center.json`` (the team file, never overwritten).
        A contract: ``package/robots/<name>_soil_params.json``; when it does not exist yet and ``fallback`` is
        true the H1 file is returned with a warning (results are then "uncalibrated" for this robot).
        """
        team = _SCRIPTS.parents[0] / "getup_lab" / "soil_params_gusev_center.json"
        if self.source == "built-in":
            return team
        own = Path(self.source).with_name(self.soil_params_file or f"{self.name}_soil_params.json")
        if own.exists() or not fallback:
            return own
        print(f"[robot_contract] WARNING: {own.name} not found; using the H1 soil parameters for '{self.name}' "
              f"(uncalibrated). Run package/tasks/soil_calibration/calibrate.ps1 -Robot {self.name}.")
        return team

    def soil_geometry(self) -> dict:
        import json

        with open(self.soil_geometry_path(), encoding="utf-8") as f:
            return json.load(f)

    def collision_boxes(self) -> list[dict]:
        """Fitted link boxes to add as colliders (empty unless ``collision_from_geometry``)."""
        if not self.collision_from_geometry:
            return []
        import json

        p = self.soil_geometry_path()
        if not p.exists():
            raise FileNotFoundError(f"{p} missing: run python package/tools/draft_soil_geometry.py {self.name}")
        with open(p, encoding="utf-8") as f:
            return list(json.load(f).get("collision_boxes", []))

    # ----------------------------------------------------------------------------------- derived
    @property
    def action_dim(self) -> int:
        return len(self.joint_order)

    @property
    def obs_dim(self) -> int:
        return 12 + 3 * self.action_dim + self.scan_rows * self.scan_cols

    def policy_name(self, sim_name: str) -> str:
        """Policy joint name for a simulator joint label (``.../torso_1`` -> ``torso``)."""
        short = sim_name.rsplit("/", 1)[-1]
        return self.sim_aliases.get(short, short)

    def sim_name(self, policy_name: str) -> str:
        for sim, pol in self.sim_aliases.items():
            if pol == policy_name:
                return sim
        return policy_name

    def default_pos_sim(self, sim_name: str) -> float:
        return self.default_pos[self.policy_name(sim_name)]

    def gains_sim(self, sim_name: str) -> tuple[float, float]:
        return self.gains[self.policy_name(sim_name)]

    def sim_effort_limit(self, name: str) -> float:
        for key, val in self.sim_effort_limits.items():
            if key != "default" and key in name:
                return float(val)
        return float(self.sim_effort_limits.get("default", 300.0))

    def joint_range(self, name: str) -> tuple[float, float] | None:
        return _first(self.ranges, name)

    def walk_clip_for(self, name: str) -> tuple[float, float] | None:
        """The walking clip of joint ``name`` (patterns may omit the ``_joint`` suffix), or None."""
        for pat, lo_hi in self.walk_clip.items():
            if re.fullmatch(pat, name) or re.fullmatch(pat + "_joint", name):
                return lo_hi
        return None

    def foot_regex(self) -> str:
        return "|".join(".*" + re.escape(f.split("/")[-1]) for f in self.links.feet)

    def newton_asset_path(self) -> Path:
        """Resolve ``assets.newton_usd``: ``newton_asset:<name>/<sub/path>`` downloads via Newton, else a file path."""
        spec = str(self.assets["newton_usd"])
        if spec.startswith("newton_asset:"):
            import newton  # lazy: the contract itself needs no simulator

            name, _, sub = spec[len("newton_asset:"):].partition("/")
            return Path(newton.utils.download_asset(name)) / sub
        return Path(spec).expanduser().resolve()

    def import_symbol(self, key: str):
        """Import ``assets[key]`` written as ``package.module:Name`` (or ``package.Name``)."""
        spec = str(self.assets[key])
        mod, _, attr = spec.partition(":")
        if not attr:
            mod, _, attr = spec.rpartition(".")
        return getattr(importlib.import_module(mod), attr)

    def check_sim_joints(self, sim_joint_names: list[str]) -> None:
        got = {self.policy_name(n) for n in sim_joint_names}
        if got != set(self.joint_order):
            raise RuntimeError(
                f"robot '{self.name}': simulator joints {sorted(got)} do not match the contract joint order "
                f"{sorted(self.joint_order)}"
            )


def h1() -> RobotContract:
    """The built-in H1 contract (identical to the constants the scripts used before the package)."""
    return RobotContract(
        name="h1",
        joint_order=_H1_JOINT_ORDER,
        default_pos=dict(_H1_DEFAULT_POS),
        gains={n: _h1_gains(n) for n in _H1_JOINT_ORDER},
        effort={n: _h1_rating(n)[0] for n in _H1_JOINT_ORDER},
        speed={n: _h1_rating(n)[1] for n in _H1_JOINT_ORDER},
        ranges=dict(_H1_RANGES),
        mirror_perm=_H1_MIRROR_PERM,
        mirror_sign=_H1_MIRROR_SIGN,
    )


def from_yaml(path: Path) -> RobotContract:
    import yaml

    with open(path, encoding="utf-8") as f:
        y = yaml.safe_load(f)
    joints = sorted(y["joints"], key=lambda j: int(j["i"]))
    names = tuple(str(j["name"]) for j in joints)
    if [int(j["i"]) for j in joints] != list(range(len(joints))):
        raise ValueError(f"{path}: joints[].i must be 0..{len(joints) - 1} without gaps")
    by_name = {j["name"]: j for j in joints}
    perm = tuple(names.index(str(j["mirror"])) for j in joints)
    sign = tuple(int(j["sign"]) for j in joints)
    links_y = y.get("links", {})
    limbs = links_y.get("contact_sets", {}).get("limbs")
    links = Links(
        root=links_y.get("root", "pelvis"),
        torso=links_y.get("torso", "torso_link"),
        feet=tuple(links_y.get("feet", Links.feet)),
        knees=tuple(links_y.get("knees", Links.knees)),
        limbs=tuple(limbs) if isinstance(limbs, list) else Links.limbs,
    )
    base = h1()
    judging = dict(base.judging)
    judging.update({k: v for k, v in (y.get("judging") or {}).items() if isinstance(v, (int, float))})
    assets = dict(base.assets)
    assets.update(y.get("assets") or {})
    scan = (y.get("observation") or {}).get("scan") or {}
    return RobotContract(
        name=str(y.get("name", path.stem)),
        joint_order=names,
        default_pos={n: float(by_name[n]["default"]) for n in names},
        gains={n: (float(by_name[n]["kp"]), float(by_name[n]["kd"])) for n in names},
        effort={n: float(by_name[n]["effort"]) for n in names},
        speed={n: float(by_name[n]["speed"]) for n in names},
        ranges={n: (float(by_name[n]["range"][0]), float(by_name[n]["range"][1])) for n in names if "range" in by_name[n]},
        mirror_perm=perm,
        mirror_sign=sign,
        links=links,
        sim_aliases=dict(y.get("sim_joint_aliases") or base.sim_aliases),
        sim_effort_limits=dict(y.get("sim_effort_limits") or base.sim_effort_limits),
        leg_joints=tuple(y.get("leg_joints") or base.leg_joints),
        judging=judging,
        assets=assets,
        scan_rows=int(scan.get("rows", 11)),
        scan_cols=int(scan.get("cols", 17)),
        mass_kg=float(y.get("mass_kg", base.mass_kg)) if isinstance(y.get("mass_kg"), (int, float)) else base.mass_kg,
        pelvis_height_m=float(y.get("pelvis_height_default_m", base.pelvis_height_m))
        if isinstance(y.get("pelvis_height_default_m"), (int, float)) else base.pelvis_height_m,
        collision_from_geometry=bool(y.get("collision_from_geometry", False)),
        fallen_states=str(y["fallen_states"]) if y.get("fallen_states") else None,
        lab_rewards={str(g): dict(terms or {}) for g, terms in (y.get("lab_rewards") or {}).items()},
        lab_actuator=str(y.get("lab_actuator", "dc")),
        lab_reset_scale=float(y.get("lab_reset_scale", 1.0)),
        lab_regularizer_scope=str(y.get("lab_regularizer_scope", "all")),
        lab_resume_lr=str(y.get("lab_resume_lr", "restart")),
        lab_entropy_coef=float(y["lab_entropy_coef"]) if y.get("lab_entropy_coef") is not None else None,
        walk_clip={str(k): (float(v[0]), float(v[1])) for k, v in (y.get("walk_clip") or {}).items()},
        soil_params_file=str(y["soil_params_file"]) if y.get("soil_params_file") else None,
        source=str(path),
    )


def resolve_path(spec: str) -> Path:
    p = Path(spec).expanduser()
    if p.suffix.lower() in (".yaml", ".yml") or p.exists():
        return p.resolve()
    cand = _PACKAGE_ROBOTS / f"{spec}.yaml"
    if cand.exists():
        return cand.resolve()
    raise FileNotFoundError(f"robot contract '{spec}' not found (looked for {cand})")


def load(spec: str | os.PathLike | None = None) -> RobotContract:
    """``None`` -> ``$CAPSTONE_ROBOT`` -> built-in H1. A name resolves to package/robots/<name>.yaml."""
    if spec is None or str(spec) == "":
        spec = os.environ.get("CAPSTONE_ROBOT") or None
    if spec is None:
        return h1()
    return from_yaml(resolve_path(str(spec)))


if __name__ == "__main__":
    import sys

    r = load(sys.argv[1] if len(sys.argv) > 1 else None)
    print(f"{r.name} ({r.source}): {r.action_dim} joints, obs {r.obs_dim}, feet {r.links.feet}, torso {r.links.torso}")
    for i, n in enumerate(r.joint_order):
        print(f"  {i:2d} {n:22s} q0 {r.default_pos[n]:+.2f}  kp/kd {r.gains[n]}  rating {r.effort[n]}/{r.speed[n]}"
              f"  mirror {r.joint_order[r.mirror_perm[i]]} x{r.mirror_sign[i]:+d}")
