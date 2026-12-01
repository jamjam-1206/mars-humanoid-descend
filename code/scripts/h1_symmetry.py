# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Left-right (sagittal) symmetry of the H1 observation and action for rsl_rl PPO.

It follows the structure of Isaac
Lab's ANYmal symmetry function
(``isaaclab_tasks.manager_based.locomotion.velocity.mdp.symmetry.anymal``),
which is the form rsl_rl 5's ``symmetry_cfg["data_augmentation_func"]`` expects:
``f(env, obs, actions) -> (obs_aug, actions_aug)``. The original samples come
first and the mirrored ones second. Isaac Lab has no H1 version.

The mirror is the reflection ``y -> -y`` about the pelvis x-z plane. The joint
pairing and signs below were derived from the H1 asset's joint axes. For a
revolute joint the rule is ``q_partner = -dot(a_partner, M a) * q``, with
``M = diag(1, -1, 1)``. ``test_h1_symmetry.py`` derives them again from the
asset, so any change to the asset fails the test rather than giving a wrong
mirror.

Observation layout (``26_escape_env_vec.py`` ``EscapeEnvVec._observation``):

====================  =========  ==========================================
slice                 size       mirror
====================  =========  ==========================================
0:3 base lin vel      3          (x, -y, z)        polar vector
3:6 base ang vel      3          (-x, y, -z)       axial vector
6:9 projected grav    3          (x, -y, z)
9:12 command          3          (vx, -vy, -yaw rate)
12:31 joint pos       19         permute + sign    (relative to default)
31:50 joint vel       19         permute + sign
50:69 last action     19         permute + sign
69:256 height scan    187        11 rows (y) x 17 cols (x), flip the rows
====================  =========  ==========================================
"""

from __future__ import annotations

import numpy as np
import torch
from tensordict import TensorDict

__all__ = [
    "H1_JOINT_ORDER",
    "H1_MIRROR_PERM",
    "H1_MIRROR_SIGN",
    "OBS_DIM",
    "compute_symmetric_states",
    "mirror_actions",
    "mirror_joints",
    "mirror_policy_obs",
    "mirror_root_joint_q",
]

H1_JOINT_ORDER = (
    "left_hip_yaw",
    "right_hip_yaw",
    "torso",
    "left_hip_roll",
    "right_hip_roll",
    "left_shoulder_pitch",
    "right_shoulder_pitch",
    "left_hip_pitch",
    "right_hip_pitch",
    "left_shoulder_roll",
    "right_shoulder_roll",
    "left_knee",
    "right_knee",
    "left_shoulder_yaw",
    "right_shoulder_yaw",
    "left_ankle",
    "right_ankle",
    "left_elbow",
    "right_elbow",
)
"""Policy joint order (Isaac Lab's H1 order, ``07_h1_mars_newton.ISAACLAB_H1_JOINT_ORDER``)."""

H1_MIRROR_PERM = (1, 0, 2, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17)
"""Index of each joint's left-right partner, in policy order."""

H1_MIRROR_SIGN = (-1, -1, -1, -1, -1, 1, 1, 1, 1, -1, -1, 1, 1, -1, -1, 1, 1, 1, 1)
"""Sign applied after the permutation. The yaw and roll joints (axis z or x)
and the torso flip. The pitch joints, knees, ankles and elbows (axis y) keep
their sign."""

NUM_JOINTS = 19
SCAN_ROWS = 11  # y, linspace(-0.5, 0.5, 11) [m]
SCAN_COLS = 17  # x, linspace(-0.8, 0.8, 17) [m]
OBS_DIM = 12 + 3 * NUM_JOINTS + SCAN_ROWS * SCAN_COLS  # 256

_LIN = slice(0, 3)
_ANG = slice(3, 6)
_GRAV = slice(6, 9)
_CMD = slice(9, 12)
_JPOS = slice(12, 12 + NUM_JOINTS)
_JVEL = slice(12 + NUM_JOINTS, 12 + 2 * NUM_JOINTS)
_LAST = slice(12 + 2 * NUM_JOINTS, 12 + 3 * NUM_JOINTS)
_SCAN = slice(12 + 3 * NUM_JOINTS, OBS_DIM)

_POLAR = (1.0, -1.0, 1.0)
_AXIAL = (-1.0, 1.0, -1.0)
_COMMAND = (1.0, -1.0, -1.0)


def mirror_joints(joint_data: torch.Tensor) -> torch.Tensor:
    """Mirror per-joint data in policy order: swap left and right, flip yaw and roll.

    Valid for joint positions measured from the default pose, joint velocities
    and actions. The default pose is its own mirror, so the offset cancels.

    Args:
        joint_data: Joint positions [rad], velocities [rad/s] or actions, shape [..., 19].

    Returns:
        The mirrored data, same shape.
    """
    perm = torch.as_tensor(H1_MIRROR_PERM, device=joint_data.device)
    sign = torch.as_tensor(H1_MIRROR_SIGN, device=joint_data.device, dtype=joint_data.dtype)
    return joint_data[..., perm] * sign


def mirror_root_joint_q(
    joint_q: np.ndarray, policy_to_sim: np.ndarray, default_policy: np.ndarray
) -> np.ndarray:
    """Mirror the generalized position of the floating-base robot left to right.

    The result is the pose of the reflected robot: forward kinematics of the
    output equals the reflection of the forward kinematics of the input, with
    the left and right bodies exchanged.

    Args:
        joint_q: Root position [m] (3), root orientation as an XYZW quaternion (4)
            and the 19 joint positions [rad] in the simulator's joint order,
            shape [26].
        policy_to_sim: Simulator joint index of each policy joint, shape [19].
        default_policy: Default joint positions [rad] in policy order, shape [19].

    Returns:
        The mirrored coordinates, a new array of the same shape and dtype.
    """
    joint_q = np.asarray(joint_q)
    policy_to_sim = np.asarray(policy_to_sim)
    default_policy = np.asarray(default_policy, dtype=joint_q.dtype).reshape(-1)
    out = joint_q.copy()
    out[1] = -joint_q[1]
    # M R M for M = diag(1, -1, 1): the rotation axis is an axial vector.
    out[3:7] = joint_q[3:7] * np.array([-1.0, 1.0, -1.0, 1.0], dtype=joint_q.dtype).reshape(-1)
    relative = joint_q[7:][policy_to_sim] - default_policy
    sign = np.array(H1_MIRROR_SIGN, dtype=joint_q.dtype).reshape(-1)
    out[7 + policy_to_sim] = relative[list(H1_MIRROR_PERM)] * sign + default_policy
    return out


def mirror_actions(actions: torch.Tensor) -> torch.Tensor:
    """Mirror a batch of policy actions, shape [N, 19]."""
    return mirror_joints(actions)


def mirror_policy_obs(obs: torch.Tensor) -> torch.Tensor:
    """Mirror a batch of 256-wide policy observations (layout in the module docstring).

    Args:
        obs: Observations, shape [N, 256].

    Returns:
        The mirrored observations, a new tensor of the same shape.
    """
    if obs.shape[-1] != OBS_DIM:
        raise ValueError(f"expected {OBS_DIM}-wide H1 observations, got {obs.shape[-1]}")
    out = obs.clone()
    kw = {"device": obs.device, "dtype": obs.dtype}
    out[:, _LIN] = obs[:, _LIN] * torch.tensor(_POLAR, **kw)
    out[:, _ANG] = obs[:, _ANG] * torch.tensor(_AXIAL, **kw)
    out[:, _GRAV] = obs[:, _GRAV] * torch.tensor(_POLAR, **kw)
    out[:, _CMD] = obs[:, _CMD] * torch.tensor(_COMMAND, **kw)
    out[:, _JPOS] = mirror_joints(obs[:, _JPOS])
    out[:, _JVEL] = mirror_joints(obs[:, _JVEL])
    out[:, _LAST] = mirror_joints(obs[:, _LAST])
    # meshgrid(scan_x, scan_y, indexing="xy").reshape(-1): flat index = iy * 17 + ix
    out[:, _SCAN] = obs[:, _SCAN].reshape(-1, SCAN_ROWS, SCAN_COLS).flip(dims=[1]).reshape(-1, SCAN_ROWS * SCAN_COLS)
    return out


@torch.no_grad()
def compute_symmetric_states(
    env: object,
    obs: TensorDict | None = None,
    actions: torch.Tensor | None = None,
) -> tuple[TensorDict | None, torch.Tensor | None]:
    """Append the left-right mirror of a batch to the batch (rsl_rl symmetry hook).

    Same contract as Isaac Lab's ANYmal ``compute_symmetric_states``: the
    output batch is ``[original; mirrored]``, twice the input size, and each
    output is None when its input is None.

    Args:
        env: The rsl_rl ``VecEnv``. Not used; the layout is fixed by 26.
        obs: Observation groups. Every group must use the 256-wide policy layout.
        actions: Actions, shape [N, 19].

    Returns:
        The augmented observations and actions.
    """
    obs_aug = None
    if obs is not None:
        mirrored = obs.clone()
        for key in obs.keys():
            mirrored[key] = mirror_policy_obs(obs[key])
        obs_aug = torch.cat([obs, mirrored], dim=0)
    actions_aug = None
    if actions is not None:
        actions_aug = torch.cat([actions, mirror_actions(actions)], dim=0)
    return obs_aug, actions_aug
