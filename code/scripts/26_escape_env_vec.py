# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Vectorised escape environment: N trapped H1s in one Newton model.

Every training round so far ran a single environment — 25k steps per round,
eight minutes of experience. This builds ``--num-envs`` copies of the
entrapment scenario into one model, stepped by one MuJoCo solver and one
implicit-MPM solve, which the scaling measurements showed is nearly free
(2.1 M particles across 256 windows stepped at 0.57 s/frame).

Two deliberate simplifications versus the single-env wrapper (22):

* **Static soil windows.** The escape task moves the robot about a metre, so
  each env gets a fixed 1.6 m window around its pocket instead of the moving,
  particle-recycling window of the walking runtime. Outside the window is
  rigid ground — consistent with the task definition, where outside the
  hazard zone the terrain is trafficable.
* **Flat ground at training time.** Real-DTM sites differ in height and slope
  per env, which breaks snapshot replication. Training runs on flat ground
  with the calibrated gusev soil; evaluation stays on the real-terrain
  single-env (22/24), doubling as a sim-to-sim generalisation check.

Episodes start from the same entrapment snapshot as the single-env version,
replicated to every env with its spatial offset applied.

Usage
-----
    python terrain/scripts/26_escape_env_vec.py --num-envs 4 --smoke
"""

from __future__ import annotations

import argparse
import atexit
import math
import importlib.util
import pickle
import sys
from pathlib import Path
from types import ModuleType

import numpy as np
import torch
import warp as wp

import newton
import newton.utils
from newton import JointTargetMode
from newton.solvers import SolverImplicitMPM

# Newton 1.5 moved joint position targets to a coordinate-indexed layout
# (``joint_target_q``). This project indexes targets per DOF, so keep the
# legacy DOF layout. Model snapshots the flag at build time, so set it here.
newton.use_coord_layout_targets = False


def load_by_path(name: str, filename: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        name, Path(__file__).with_name(filename)
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


MARS = load_by_path("h1_mars_newton", "07_h1_mars_newton.py")

MARS_G = -3.721
# Fall direction index (front, back, left, right) of the mirrored state.
FALL_DIRECTION_MIRRORED = (0, 1, 3, 2)
CONTROL_DT = 0.02
SIM_SUBSTEPS = 4
# Two-way coupling constants, identical to 07_h1_mars_newton.py defaults: the
# soil calibration (ppc=3, substeps=2) and the anchoring-budget measurements
# were made with these values.
MPM_SUBSTEPS = 2
REACTION_FORCE_LIMIT_N = 400.0
REACTION_TORQUE_LIMIT_NM = 80.0
# 07's height scan reports the sand surface (DTM + mpm_surface_offset), not
# the bare DTM; the snapshot was made with --mpm-depth 0.30.
SOIL_SURFACE_OFFSET_M = 0.30
PARTICLE_DAMPING = 0.98
PARTICLE_MAX_SPEED = 1.5
ACTION_DIM = 19
OBS_DIM = 256
SCAN_POINTS = 187

_WORKING_SNAPSHOT = Path("terrain/output/escape_env/entrapment_snapshot.pkl")
_RELEASE_SNAPSHOT = Path("terrain/release/entrapment_snapshot.pkl")
# terrain/output/ is not in the repository, so a fresh clone only has the
# released copy; prefer the working one when it exists.
DEFAULT_SNAPSHOT = (
    _WORKING_SNAPSHOT if _WORKING_SNAPSHOT.is_file() else _RELEASE_SNAPSHOT
)

SUPPORT_SINK_LIMIT_M = 0.20
# Functional support test, in place of a torso angle: the robot is on its
# feet when nothing except the feet is near the ground. The knees are the
# lowest non-foot links, so the margin has to clear a deep crouch without
# admitting a robot resting on its shins.
NONFOOT_CLEARANCE_M = 0.12
# Torso height above the sand in a settled fall [m]. Measured over the 37
# settled falls in the harvested set (-0.085 to -0.205, median -0.132) and
# reproduced by the reset probe, which lands at -0.095 to -0.188. Used as
# the bottom of the rise the recovery reward is normalised against.
FALLEN_TORSO_Z_M = -0.15

# H1 sole footprint, used to read the material directly under a foot
# rather than over a window the site's slope dominates.
FOOT_HALF_LENGTH_M = 0.12
FOOT_HALF_WIDTH_M = 0.06
# Recovered locomotion: planar speed at least half the 0.3 m/s command.
WALK_SPEED_MIN_MPS = 0.15
# How long the robot may be off its feet before the episode ends. A leap or a
# flip passes through this state and is allowed to land; only a robot that
# stays down has failed to recover.
DOWN_GRACE_STEPS = int(0.6 / CONTROL_DT)
EXIT_RADIUS_M = 1.0
# Burial that counts as having been caught by the hazard, so a walk-in
# episode cannot be scored as an escape it never needed to make.
# What counts as a foot being caught, as opposed to standing on soft ground.
#
# Insufficient bearing reaction is what makes a foot sink, but it cannot test
# for being caught: a foot that has come to rest is by definition carrying its
# share of the weight, so the reaction balances exactly when the robot is most
# stuck. Spirit sat still at Troy with its wheels in equilibrium.
#
# Being caught is about extraction: the force to free the foot exceeds what
# the robot can apply while holding itself up. The plate measurements put that
# budget at -6 N for H1 -- 93 N to pull a foot out of 226 mm of material,
# against a support foot that tops out 6 N short of the 284 N it would have to
# carry. Two things have to be true of the material for that to be the case,
# and both are measured under the foot itself:
#   * it is deep enough to swallow the foot (TRAPPED_BURIAL_M), and
#   * enough of it lies on top of the foot to resist lifting
#     (TRAPPED_OVERBURDEN).
# A foot resting on the surface reads about 0.05 for the second.
TRAPPED_BURIAL_M = 0.10
TRAPPED_OVERBURDEN = 0.50
# Cost of a diverged solve, kept on the scale of an episode return (roughly
# -20 to +10). At 200 it was a ten-fold outlier: value targets and advantages
# blew up and the policy's weights went non-finite mid-update. Divergence is
# kept rare by the action-rate term instead, which removes the violent
# motions that cause it, so the penalty does not have to carry that load.
DIVERGENCE_PENALTY = 20.0
# H1 pelvis height in the nominal standing pose [m], used to seat a walk-in
# start on the sand surface.
STANDING_ROOT_HEIGHT_M = 1.06
# 1.5 s upright hold past the exit radius: a 0.3 s hold was satisfiable by
# leaping out and crashing after the bonus banked (torso stays high through
# the flight); 1.5 s forces a landed, stabilised exit.
HOLD_STEPS = int(1.5 / CONTROL_DT)
# 1.5 s upright hold past the exit radius: a 0.3 s hold was satisfiable by
# leaping out and crashing after the bonus banked (torso stays high through
# the flight); 1.5 s forces a landed, stabilised exit.


@wp.kernel
def interpolate_body_q(
    start: wp.array(dtype=wp.transform),
    end: wp.array(dtype=wp.transform),
    t: float,
    out: wp.array(dtype=wp.transform),
):
    """Body pose a fraction ``t`` of the way through the frame.

    The robot advances a whole control frame before the soil is stepped. With
    more than one MPM step per frame, handing every MPM step the end-of-frame
    pose makes the first step see the whole frame's motion over one substep
    (twice the true collider speed at 2 substeps, under backward velocity)
    and the rest see none. The plate benchmark the soil was calibrated with
    (09) moves its tool along the frame for every substep instead; this does
    the same for the robot.
    """
    i = wp.tid()
    a = start[i]
    b = end[i]
    p = wp.lerp(wp.transform_get_translation(a), wp.transform_get_translation(b), t)
    qa = wp.transform_get_rotation(a)
    qb = wp.transform_get_rotation(b)
    if wp.dot(qa, qb) < 0.0:
        qb = -qb
    q = wp.normalize(wp.lerp(qa, qb, t))
    out[i] = wp.transform(p, q)


@wp.kernel
def count_wrench_saturation(
    body_forces: wp.array(dtype=wp.spatial_vector),
    body_ids: wp.array(dtype=int),
    force_limit: float,
    torque_limit: float,
    saturation_counts: wp.array(dtype=int),
):
    """Count would-be clamp saturations without changing the wrench."""
    k = wp.tid()
    w = body_forces[body_ids[k]]
    if wp.length(wp.spatial_top(w)) > force_limit or wp.length(wp.spatial_bottom(w)) > torque_limit:
        wp.atomic_add(saturation_counts, k, 1)


@wp.kernel
def subtract_sand_force(
    dt: float,
    body_q: wp.array(dtype=wp.transform),
    body_f: wp.array(dtype=wp.spatial_vector),
    body_inv_inertia: wp.array(dtype=wp.mat33),
    body_inv_mass: wp.array(dtype=float),
    body_qd: wp.array(dtype=wp.spatial_vector),
):
    """Remove from each body's velocity what last frame's sand force added.

    Port of ``subtract_body_force`` in Newton's two-way coupling example.
    With dynamic colliders the soil solve must see the velocity the body
    would have had without the soil, so that the impulse it returns is the
    whole contact impulse rather than an increment on top of the last one.
    The example keeps a separate sand state for this; here the velocity is
    edited in place and restored after the soil step.
    """
    i = wp.tid()
    f = body_f[i]
    dv = dt * body_inv_mass[i] * wp.spatial_top(f)
    r = wp.transform_get_rotation(body_q[i])
    dw = dt * wp.quat_rotate(r, body_inv_inertia[i] * wp.quat_rotate_inv(r, wp.spatial_bottom(f)))
    body_qd[i] = body_qd[i] - wp.spatial_vector(dv, dw)


@wp.kernel
def recycle_window_env(
    particle_q: wp.array(dtype=wp.vec3),
    particle_qd: wp.array(dtype=wp.vec3),
    particle_qd_grad: wp.array(dtype=wp.mat33),
    particle_elastic_strain: wp.array(dtype=wp.mat33),
    particle_jp: wp.array(dtype=float),
    particle_stress: wp.array(dtype=wp.mat33),
    particle_transform: wp.array(dtype=wp.mat33),
    reference_q: wp.array(dtype=wp.vec3),
    rest_z_offset: wp.array(dtype=float),
    recycle_count: wp.array(dtype=int),
    terrain_height: wp.array(dtype=float),
    rows: int,
    cols: int,
    dx: float,
    dy: float,
    center_x: float,
    center_y: float,
    length: float,
    width: float,
    env_offset_x: float,
    env_offset_y: float,
    young_modulus: wp.array(dtype=float),
    yield_pressure: wp.array(dtype=float),
    pristine_young: wp.array(dtype=float),
    pristine_yield: wp.array(dtype=float),
    pocket_x: float,
    pocket_y: float,
    pocket_radius: float,
    pocket_scale: float,
):
    """07's robot-following window recycler with an env-offset terrain lookup.

    Particle and centre coordinates are world coordinates (env offset
    included); the DTM grid is shared, so the height sample shifts back into
    site-local coordinates first.

    Recycled particles also revert to the pristine regional material:
    material is stored per particle index, so without this the soft-pocket
    particles left behind the walking robot teleport ahead of it and lay an
    invisible soft patch directly on the exit path.

    The wrap is decided and applied on the particle's lattice home
    (``reference_q``), not on where it currently is. A trodden column is
    scattered by centimetres, so judged by live position its 24 particles
    cross the boundary on different steps and the leading edge receives
    columns with layers missing -- fresh ground ahead of the robot then
    measures 30-45 mm RMS of relief where a lattice gives 2 mm. Judged by
    the home, the whole column moves together and lands exactly on the
    lattice, so recycled ground is pristine regardless of what the robot did
    to it. A particle knocked outside the window while its home is still
    inside is simply snapped back onto its home.
    """
    index = wp.tid()
    home = reference_q[index]
    live = particle_q[index]
    shift_x = 0.0
    shift_y = 0.0
    if home[0] < center_x - 0.5 * length:
        shift_x = length
    elif home[0] > center_x + 0.5 * length:
        shift_x = -length
    if home[1] < center_y - 0.5 * width:
        shift_y = width
    elif home[1] > center_y + 0.5 * width:
        shift_y = -width
    strayed = (
        live[0] < center_x - 0.5 * length
        or live[0] > center_x + 0.5 * length
        or live[1] < center_y - 0.5 * width
        or live[1] > center_y + 0.5 * width
    )
    if shift_x == 0.0 and shift_y == 0.0 and not strayed:
        return
    position = wp.vec3(home[0] + shift_x, home[1] + shift_y, home[2])

    surface_z = MARS.sample_height_warp(
        terrain_height,
        rows,
        cols,
        dx,
        dy,
        position[0] - env_offset_x,
        position[1] - env_offset_y,
    )
    position = wp.vec3(position[0], position[1], surface_z + rest_z_offset[index])
    identity = wp.mat33(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)
    particle_q[index] = position
    particle_qd[index] = wp.vec3(0.0)
    particle_qd_grad[index] = wp.mat33(0.0)
    particle_elastic_strain[index] = identity
    particle_jp[index] = 1.0
    particle_stress[index] = wp.mat33(0.0)
    particle_transform[index] = identity
    reference_q[index] = position
    # Material belongs to the ground, not to the particle. Assigning it by
    # index meant the soft pocket travelled with whichever particles the
    # window happened to wrap, so it followed the robot instead of staying
    # in the hazard. Re-derive it from where the particle now sits.
    young = pristine_young[index]
    yield_p = pristine_yield[index]
    radial = wp.sqrt(
        (position[0] - pocket_x) * (position[0] - pocket_x)
        + (position[1] - pocket_y) * (position[1] - pocket_y)
    )
    if radial < pocket_radius:
        young = young * pocket_scale
        yield_p = yield_p * pocket_scale
    young_modulus[index] = young
    yield_pressure[index] = yield_p
    wp.atomic_add(recycle_count, 0, 1)


def measure_lattice_spacing(rel: np.ndarray) -> float:
    """Particle pitch of the bed, read from the snapshot it was built with.

    The bed is spawned as a cubic lattice, so its layers sit at
    ``(i + 0.5) * spacing`` above the DTM. Sorted by height above the terrain,
    particles within one layer differ only by the DTM sampling residual --
    fractions of a millimetre -- while consecutive layers are a full pitch
    apart. Counting the large gaps therefore recovers the layer count exactly,
    and the pitch follows from the span.

    This is measured rather than written down because the pitch feeds particle
    mass as ``spacing ** 3``: a constant that disagrees with the file being
    loaded silently changes the bulk density, and an eightfold error there put
    the whole bed past its absolute yield cap.

    Args:
        rel: Height of each particle above the DTM [m], shape [particle_count].

    Returns:
        Lattice pitch [m].
    """
    order = np.sort(np.asarray(rel, dtype=np.float64))
    # Between-layer gaps exceed within-layer jitter by two orders of magnitude,
    # so any threshold between them recovers the same layer count.
    layers = 1 + int((np.diff(order) > 0.002).sum())
    if layers < 2:
        raise ValueError("cannot resolve bed layers; snapshot may not be a lattice")
    spacing = float((order[-1] - order[0]) / (layers - 1))
    print(f"[EscapeVec] bed lattice: {layers} layers, pitch {spacing * 1000:.2f} mm")
    return spacing


def _h1_urdf_velocity_ratings(asset_root: Path) -> dict[str, float]:
    """Rated joint speeds [rad/s] from the H1 URDF's ``<limit velocity>``.

    The USD the env loads carries the torque ratings (as MuJoCo actuators) but
    no speed rating, and Newton's URDF importer drops the attribute, so it is
    read from the URDF that ships in the same asset folder.

    Args:
        asset_root: The ``unitree_h1`` asset folder.

    Returns:
        Rating per joint name without the ``_joint`` suffix (``torso`` for the waist).
    """
    import xml.etree.ElementTree as ET

    root = ET.parse(asset_root / "urdf" / "h1.urdf").getroot()
    ratings = {}
    for joint in root.iter("joint"):
        limit = joint.find("limit")
        if limit is not None and limit.get("velocity"):
            ratings[joint.get("name").removesuffix("_joint")] = float(limit.get("velocity"))
    return ratings


class EscapeEnvVec:
    """N-fold entrapment scenario sharing one robot solver and one MPM solve."""

    def __init__(self, args: argparse.Namespace):
        self.args = args
        if getattr(args, "task", "escape") == "recover":
            # Getting up happens on the team-standard bed, not over the
            # escape task's soft pocket. Until 2026-10-03 only the walk task
            # switched the pocket off, so every recover episode -- train and
            # eval -- had a 0.6 m column at a tenth of the calibrated yield
            # 0.47 m from the root, exactly where the chest, elbows or knees
            # come down and have to push. The fallen states themselves were
            # harvested under --task walk, i.e. on a bed with no pocket.
            args.pocket_radius = 0.0
            args.pocket_dx = 0.0
            args.pocket_dy = 0.0
            args.approach_m = 0.0
        if getattr(args, "task", "escape") == "walk":
            # Commanded walking on undisturbed soil. Every episode starts the
            # way an escape walk-in does -- nominal stance on the pristine
            # bed -- but there is no pocket to walk toward: the soft patch is
            # switched off and the approach offset zeroed, so the robot
            # stands at the env origin on a uniform bed and is scored on
            # following its command from there. Set here, before the bed is
            # built, because the pocket softening is applied at build time.
            args.start_mode = "walk_in"
            args.pocket_radius = 0.0
            args.pocket_dx = 0.0
            args.pocket_dy = 0.0
            args.approach_m = 0.0
            # Every link meets the sand, as in 07. With feet-only contact a
            # walking robot sinks 200-250 mm, the shins and thighs then sit
            # inside the bed without displacing it, and recycled material
            # stacks up in that volume (bed read 300-600 mm thick against a
            # 294 mm lattice) and keeps landing on the feet: measured, the
            # untouched walker was pushed to 2.4 m/s and thrown by 6.5 s,
            # and a robot commanded to stand still was pushed uphill at
            # 0.67 m/s. With limbs colliding it walks at 0.3-0.4 m/s and
            # the bed stays 250-280 mm. The slide tasks never stepped this
            # deep, which is why feet-only was enough for them.
            if getattr(args, "soil_contact_links", "feet") == "feet":
                args.soil_contact_links = "limbs"
        self.num_envs = int(args.num_envs)
        self.pitch = float(args.env_pitch)
        side = int(np.ceil(np.sqrt(self.num_envs)))
        self.offsets = np.array(
            [
                (
                    (i % side - 0.5 * (side - 1)) * self.pitch,
                    (i // side - 0.5 * (side - 1)) * self.pitch,
                )
                for i in range(self.num_envs)
            ],
            dtype=np.float64,
        )

        with open(args.snapshot_path, "rb") as stream:
            snap = pickle.load(stream)
        self.trapped_index = int(snap.pop("trapped_index"))
        self.support_index = 1 - self.trapped_index
        # Undisturbed particle positions: sinkage is measured as surface-
        # particle depression against these, exactly like 07/22.
        self._reference_q = snap.pop("reference_q")
        self._snap = snap

        # The snapshot site is NOT flat: the real DTM has ~0.6 m of relief
        # across the 2x2 m soil window (particle z spans ~0.9 m). A flat
        # ground plane therefore cannot support the soil, and a constant
        # height scan misleads the policy by up to 0.74. Each env gets a
        # rigid copy of the local DTM patch instead, and the scan samples it.
        self.site_xy = np.array(args.site_xy, dtype=np.float64)
        height_full, self.tdx, self.tdy = MARS.load_terrain_grid(
            Path(args.terrain_usd).expanduser().resolve()
        )
        # Slope curriculum: scale the relief about the site height, which
        # scales every slope's tangent by k (25.4 deg x0.77 -> ~20 deg). The
        # snapshot's lattice, robot and bodies keep their height above the
        # ground under them.
        k = float(getattr(args, "terrain_slope_scale", 1.0))
        self.slope_z0 = float(MARS.sample_height_numpy(
            height_full, self.tdx, self.tdy, self.site_xy[:1], self.site_xy[1:]
        )[0])
        if k != 1.0:
            scaled = (self.slope_z0 + k * (height_full - self.slope_z0)).astype(height_full.dtype)

            def dz(p):
                return (
                    MARS.sample_height_numpy(scaled, self.tdx, self.tdy, p[:, 0], p[:, 1])
                    - MARS.sample_height_numpy(height_full, self.tdx, self.tdy, p[:, 0], p[:, 1])
                ).astype(np.float32)

            self._snap["particle_q"][:, 2] += dz(self._snap["particle_q"])
            self._reference_q[:, 2] += dz(self._reference_q)
            root_dz = float(dz(self._snap["joint_q"][None, :3])[0])
            self._snap["joint_q"][2] += root_dz
            self._snap["body_q"][:, 2] += root_dz
            height_full = scaled
            print(f"[EscapeVec] terrain slope scale {k:g} about z0={self.slope_z0:.2f} m")
        self.height_full = height_full
        rows, cols = height_full.shape
        half = 0.5 * self.pitch
        grid_x = (np.arange(cols) - (cols - 1) * 0.5) * self.tdx
        grid_y = ((rows - 1) * 0.5 - np.arange(rows)) * self.tdy
        col_keep = np.abs(grid_x - self.site_xy[0]) <= half + self.tdx
        row_keep = np.abs(grid_y - self.site_xy[1]) <= half + self.tdy
        self.patch_h = height_full[np.ix_(row_keep, col_keep)].astype(np.float32)
        self.patch_x = (grid_x[col_keep] - self.site_xy[0]).astype(np.float32)
        self.patch_y = (grid_y[row_keep] - self.site_xy[1]).astype(np.float32)

        # Surface-particle mask, reconstructed from the undisturbed heights:
        # spawn layers sit at DTM + (i + 0.5) * spacing for i in 0..11, so the
        # top layer is the band above DTM + 0.26 m.
        ref = self._reference_q
        rel = ref[:, 2] - MARS.sample_height_numpy(
            height_full, self.tdx, self.tdy, ref[:, 0], ref[:, 1]
        )
        self.surface_mask_np = rel > 0.26
        # Per-particle spawn height above the DTM: the recycler re-seats
        # recycled particles at surface + this offset (07's rest_z_offsets).
        #
        # These come from reference_q, which is the spawn lattice, not a
        # settled state: measured against the DTM the particles sit within
        # 0.22 mm RMS of the 24 layer centres at (i + 0.5) * spacing. So
        # recycled ground is re-seated uniform, and the patchiness seen in
        # recordings comes from elsewhere -- do not "fix" this by rebuilding
        # the profile.
        self.rest_z_np = rel.astype(np.float32)
        self.lattice_spacing = measure_lattice_spacing(rel)
        # Catcher floor for any particle that leaks past the patch edge.
        self.ground_z = float(self.patch_h.min()) - 0.30

        self._build()
        self._init_torch()
        print(
            f"[EscapeVec] envs={self.num_envs} particles={self.model.particle_count} "
            f"bodies={self.model.body_count} pitch={self.pitch} m "
            f"trapped_foot={'left' if self.trapped_index == 0 else 'right'}"
        )

    # ------------------------------------------------------------------
    def _build(self) -> None:
        # The soil follows the terrain it is laid on. This was hard-wired to
        # gusev_center for every USD -- so the highland slope runs used the
        # centre site's material -- and the seven crops carry seven
        # calibrations (friction 0.32-0.55). ``--soil-material gusev_center``
        # reproduces the old behaviour.
        if getattr(self.args, "soil_material", "auto") == "auto":
            usd_path = Path(self.args.terrain_usd)
            material = MARS.material_for_usd(usd_path)
            calibration = MARS.calibration_for_usd(usd_path)
        else:
            material = MARS.material_for_usd(Path("gusev_center.usd"))
            calibration = MARS.REGIONAL_MATERIAL_CALIBRATIONS["gusev_center"]
        print(f"[EscapeVec] soil material: {material.key} (calibration mu x{calibration.friction:g} E x{calibration.young_modulus:g} yield x{calibration.yield_pressure:g})")

        builder = newton.ModelBuilder(up_axis=newton.Axis.Z)
        newton.solvers.SolverMuJoCo.register_custom_attributes(builder)
        SolverImplicitMPM.register_custom_attributes(builder)

        # Flat ground shared by all envs.
        builder.default_shape_cfg = newton.ModelBuilder.ShapeConfig(
            ke=material.terrain_ke,
            kd=material.terrain_kd,
            kf=0.1 * material.terrain_ke,
            mu=material.friction,
            density=0.0,
            has_particle_collision=True,
            has_shape_collision=True,
        )
        # World-attached (body -1): terrain added as a body would get its own
        # free joint and shift every per-env joint index by one.
        # Each env gets a rigid copy of the real DTM patch under its soil
        # window, replicating the single-env support geometry exactly.
        pr, pc = self.patch_h.shape
        verts = np.empty((pr * pc, 3), dtype=np.float32)
        verts[:, 0] = np.tile(self.patch_x, pr)
        verts[:, 1] = np.repeat(self.patch_y, pc)
        verts[:, 2] = self.patch_h.ravel()
        quad_r, quad_c = np.meshgrid(
            np.arange(pr - 1), np.arange(pc - 1), indexing="ij"
        )
        p00 = (quad_r * pc + quad_c).ravel()
        p01 = p00 + 1
        p10 = p00 + pc
        p11 = p10 + 1
        # CCW seen from +z (y decreases with row index): normals point up.
        indices = np.concatenate(
            [
                np.stack([p00, p10, p11], axis=1).ravel(),
                np.stack([p00, p11, p01], axis=1).ravel(),
            ]
        ).astype(np.int32)
        patch_mesh = newton.Mesh(verts, indices, compute_inertia=False)
        for ox, oy in self.offsets:
            builder.add_shape_mesh(
                -1,
                xform=wp.transform(wp.vec3(float(ox), float(oy), 0.0), wp.quat_identity()),
                mesh=patch_mesh,
            )
        # Catcher floor far below for particles that leak past patch edges.
        side_extent = 0.5 * self.pitch * np.ceil(np.sqrt(self.num_envs)) + 3.0
        builder.add_shape_box(
            -1,
            xform=wp.transform(
                wp.vec3(0.0, 0.0, self.ground_z - 0.25), wp.quat_identity()
            ),
            hx=side_extent,
            hy=side_extent,
            hz=0.25,
        )

        robot_usd = (
            newton.utils.download_asset("unitree_h1") / "usd_structured" / "h1.usda"
        )
        snap_root = self._snap["joint_q"][:7].copy()

        self.joint_q_size = None
        self.joint_qd_size = None
        # Each robot lives in its own MJWarp world; separate_worlds batches
        # the identical articulations instead of building one giant tree.
        for env in range(self.num_envs):
            builder.begin_world()
            builder.add_usd(
                str(robot_usd),
                xform=wp.transform(wp.vec3(0.0, 0.0, 0.0), wp.quat_identity()),
                enable_self_collisions=False,
                collapse_fixed_joints=True,
                schema_resolvers=[
                    newton.usd.SchemaResolverNewton(),
                    newton.usd.SchemaResolverPhysx(),
                ],
            )
            builder.end_world()

        # Per-joint drives copied from the walking runtime's gains.
        joints_per_env = len(builder.joint_label) // self.num_envs
        actuator_ratings = None
        velocity_ratings = None
        for joint_id, label in enumerate(builder.joint_label):
            if joint_id % joints_per_env == 0:
                continue  # free base joint of each env
            name = label.rsplit("/", 1)[-1]
            name = "torso" if name == "torso_1" else name
            dof = builder.joint_qd_start[joint_id]
            stiffness, damping = MARS.H1MarsNewton._joint_gains(name)
            builder.joint_target_mode[dof] = int(JointTargetMode.POSITION)
            builder.joint_target_ke[dof] = stiffness
            builder.joint_target_kd[dof] = damping
            if getattr(self.args, "effort_limits", "sim") == "urdf":
                # The robot's own ratings, as the H1 asset carries them: one
                # MuJoCo motor per joint (gear 1, so ctrlrange is torque),
                # parsed by add_usd into these custom attributes. They equal
                # the Unitree URDF's effort limits (hip/torso 200, knee 300,
                # ankle 40, shoulder pitch/roll 40, shoulder yaw/elbow 18
                # N*m); the sim default (Isaac Lab's H1_CFG, 300 / ankles 100)
                # sits above them on every joint but the knee.
                if actuator_ratings is None:
                    attrs = builder.custom_attributes
                    actuator_ratings = {
                        str(target): float(max(abs(lo_hi[0]), abs(lo_hi[1])))
                        for target, lo_hi in zip(
                            attrs["mujoco:actuator_target_label"].values,
                            attrs["mujoco:actuator_ctrlrange"].values,
                        )
                    }
                if label not in actuator_ratings:
                    raise ValueError(f"the H1 asset has no actuator for joint {label}")
                builder.joint_effort_limit[dof] = actuator_ratings[label]
            else:
                builder.joint_effort_limit[dof] = 100.0 if "ankle" in name else 300.0
            if getattr(self.args, "velocity_limits", "none") == "urdf":
                # The robot's speed ratings as a DC-motor torque-speed
                # envelope, built from Newton's own actuator library the way
                # Isaac Lab builds a DCMotorCfg on its Newton backend: a PD
                # drive with the walker's gains, clamped so the available
                # torque falls linearly to zero at the rated speed. MuJoCo
                # ignores Model.joint_velocity_limit, and a hard speed clamp
                # is not how a motor behaves. The joint's own PD drive is
                # switched off; the actuator writes Control.joint_f instead.
                from newton.actuators import ClampingDCMotor, DrivePD

                if velocity_ratings is None:
                    velocity_ratings = _h1_urdf_velocity_ratings(robot_usd.parents[1])
                    self._speed_rating_by_dof = {}
                self._speed_rating_by_dof[dof] = velocity_ratings[name]
                effort = float(builder.joint_effort_limit[dof])
                builder.joint_target_ke[dof] = 0.0
                builder.joint_target_kd[dof] = 0.0
                builder.add_actuator(
                    DrivePD,
                    index=dof,
                    pos_index=builder.joint_q_start[joint_id],
                    clamping=[
                        (
                            ClampingDCMotor,
                            {
                                "saturation_effort": float(self.args.motor_saturation_ratio) * effort,
                                "velocity_limit": velocity_ratings[name],
                                "max_motor_effort": effort,
                            },
                        )
                    ],
                    kp=stiffness,
                    kd=damping,
                )

        # Feet: only they touch particles.
        self.foot_body_ids = [
            index
            for index, label in enumerate(builder.body_label)
            if label.endswith("ankle_link")
        ]
        per_env_feet = len(self.foot_body_ids) // self.num_envs
        assert per_env_feet == 2, f"expected 2 feet per env, got {per_env_feet}"
        torso_ids = [
            index
            for index, label in enumerate(builder.body_label)
            if label.endswith("torso_link")
        ]
        self.torso_ids = np.array(torso_ids, dtype=np.int64)
        foot_set = set(self.foot_body_ids)
        # Links a robot puts on the ground once it is off its feet. Without
        # them nothing below the ankles exists to the ground: a robot that
        # tipped over fell straight through the terrain -- measured at 1.7 m
        # under the surface after 400 undriven steps, a free fall -- and it
        # had nothing to push against, so crawling out and standing up were
        # not merely unlearned but unavailable. Driving a robot half inside
        # the terrain is also what broke the solve.
        GROUND_CONTACT_LINKS = (
            "pelvis",
            "torso_link",
            "knee_link",
            "elbow_link",
        )
        ground_contact_bodies = {
            index
            for index, label in enumerate(builder.body_label)
            if any(label.endswith(suffix) for suffix in GROUND_CONTACT_LINKS)
        }
        soil_bodies = set(foot_set)
        if getattr(self.args, "soil_contact_links", "feet") == "all":
            # 07's arrangement: every link of the robot displaces sand.
            soil_bodies = {b for b in builder.shape_body if b >= 0}
        if getattr(self.args, "soil_contact_links", "feet") == "limbs":
            # Four-limb mode: the contact links that already meet the rigid
            # terrain also meet the sand. Everything else still skips the
            # soft-contact pass -- it allocates per particle and per shape,
            # and opening it to every link is what exhausts memory.
            soil_bodies |= ground_contact_bodies
        for shape_id, body_id in enumerate(builder.shape_body):
            if body_id >= 0 and body_id not in soil_bodies:
                builder.shape_flags[shape_id] &= ~newton.ShapeFlags.COLLIDE_PARTICLES
                if body_id not in ground_contact_bodies:
                    builder.shape_flags[shape_id] &= ~newton.ShapeFlags.COLLIDE_SHAPES
            elif body_id >= 0 and body_id not in foot_set:
                # Limb-soil coupling is exploratory, not calibrated: the
                # plate benchmarks pressed foot-sized plates. Contact still
                # resists penetration correctly; treat force MAGNITUDES on
                # limbs as approximate.
                pass
        self.ground_contact_bodies = sorted(ground_contact_bodies)

        # Soil: the snapshot's particle block replicated at each env offset.
        base = self._snap["particle_q"].copy()
        base[:, 0] -= self.site_xy[0]
        base[:, 1] -= self.site_xy[1]
        count = len(base)
        # The recycler's wrap period MUST equal the bed's own extent. It was
        # hardcoded at 2.0 m against a 0.9 m bed, so a particle exiting the
        # window reappeared a full metre beyond the bed's far edge -- watched
        # in the recordings as sand popping in sparsely ahead of the robot --
        # and over a long traverse the bed diluted toward
        # (wrap / bed)^2 = five times thinner than the calibrated depth.
        # Measured from the reference block, plus one spacing for the
        # cell-centred lattice, the wrap tiles the bed seamlessly.
        ref0 = self._reference_q
        spacing = self.lattice_spacing
        self.wrap_length = float(
            round((ref0[:, 0].max() - ref0[:, 0].min()) / spacing) + 1
        ) * spacing
        self.wrap_width = float(
            round((ref0[:, 1].max() - ref0[:, 1].min()) / spacing) + 1
        ) * spacing
        print(
            f"[EscapeVec] recycle wrap {self.wrap_length:.2f} x "
            f"{self.wrap_width:.2f} m (bed extent)"
        )
        self.particles_per_env = count
        positions = np.concatenate(
            [base + np.array([ox, oy, 0.0]) for ox, oy in self.offsets]
        ).astype(np.float32)
        velocities = np.tile(self._snap["particle_qd"], (self.num_envs, 1)).astype(
            np.float32
        )

        total = len(positions)
        # Was hard-coded 0.025 here while the bed is laid out on a 12.5 mm
        # lattice. Particle mass goes as spacing**3, so each point carried the
        # mass of a 25 mm cube on a 12.5 mm grid: bulk density 13,600 kg/m3
        # against the calibrated 1,700, self-weight 15.2 kPa at the bed base
        # against an absolute yield cap of 5.0 kPa. The whole lower bed sat
        # past yield, and the measured angle of repose of the bed as built was
        # 0.7 degrees rather than 30.9 -- making the sand eight times heavier
        # made it a liquid. Read the pitch from the snapshot instead; it is a
        # property of the file being loaded, and writing it here as a constant
        # is exactly how a 12.5 mm bed ends up measured on a 25 mm ruler.
        spacing = self.lattice_spacing
        friction = np.full(total, material.friction * calibration.friction, np.float32)
        young = np.full(
            total, material.young_modulus * calibration.young_modulus, np.float32
        )
        yield_p = np.full(
            total, material.yield_pressure * calibration.yield_pressure, np.float32
        )
        density = np.full(total, material.density, np.float32)
        dilatancy = np.full(total, material.dilatancy, np.float32)
        # 07's loose_surface profile caps the bed with a looser layer. The
        # calibration beds (07 and the plate press in 09) make that cap 25 mm
        # -- two lattice layers -- but this env hard-coded the top 80 mm of a
        # 300 mm bed for a year, so the training soil was 0.35x the
        # calibrated yield over the whole depth a foot sinks into, and on a
        # 600 mm bed the same constant would have made the top 380 mm loose.
        # Match the calibration by default and count from the bed top.
        # Layer identity comes from the spawn height above the DTM, which
        # recycling preserves.
        top = float(self.rest_z_np.max())
        cap_layers = max(1, int(np.ceil(self.args.loose_cap_m / spacing)))
        loose = np.tile(
            self.rest_z_np > top - cap_layers * spacing + 0.5 * spacing,
            self.num_envs,
        )
        print(
            f"[EscapeVec] loose cap: top {cap_layers} layer(s) = "
            f"{cap_layers * spacing * 1000:.1f} mm of {top * 1000:.0f} mm bed"
        )
        prof = MARS.LOOSE_SURFACE_PROFILE
        density[loose] *= prof.density_scale
        friction[loose] *= prof.friction_scale
        young[loose] *= prof.young_modulus_scale
        yield_p[loose] *= prof.yield_pressure_scale
        dilatancy[loose] = prof.dilatancy
        # Firmer-than-calibrated soil, for the hazard course's base material:
        # multiplies the whole bed's yield cap and stiffness after the
        # regional profile and the loose cap, so 1.0 reproduces the
        # calibrated bed. The MER wheel plate (0.16 x 0.10 m, 112 N) reaches
        # its load at ~80 mm on the calibrated soil and at ~25 mm with the
        # yield cap doubled, which is the firm-ground figure the rovers drove on.
        young *= self.args.soil_young_scale
        yield_p *= self.args.soil_yield_scale
        # Pristine (pre-pocket) per-particle material for the recycler.
        self._pristine_young_arr = young.copy()
        self._pristine_yield_arr = yield_p.copy()
        # Pocket: soft column at each env centre, matching the walk-in scenario.
        for env, (ox, oy) in enumerate(self.offsets):
            sl = slice(env * count, (env + 1) * count)
            radial = np.hypot(
                positions[sl, 0] - (ox + self.args.pocket_dx),
                positions[sl, 1] - (oy + self.args.pocket_dy),
            )
            mask = radial < self.args.pocket_radius
            young[sl][mask] *= self.args.pocket_scale
            yield_p[sl][mask] *= self.args.pocket_scale
        # Pocketed layout for restoring materials on reset (the recycler
        # mutates the runtime arrays).
        self._material_young0 = young.copy()
        self._material_yield0 = yield_p.copy()

        attributes = {
            "mpm:friction": friction,
            "mpm:young_modulus": young,
            "mpm:poisson_ratio": np.full(total, material.poisson_ratio, np.float32),
            "mpm:yield_pressure": yield_p,
            "mpm:dilatancy": dilatancy,
        }
        # Opt-in cohesion (the "typical soil" test condition). Left out entirely
        # at the defaults, so the calibrated team soil is laid exactly as before.
        cohesion = float(getattr(self.args, "soil_cohesion_pa", 0.0))
        tensile = float(getattr(self.args, "soil_tensile_yield_ratio", 0.0))
        if cohesion > 0.0:
            attributes["mpm:yield_stress"] = np.full(total, cohesion, np.float32)
        if tensile > 0.0:
            attributes["mpm:tensile_yield_ratio"] = np.full(total, tensile, np.float32)
        if cohesion > 0.0 or tensile > 0.0:
            print(
                f"[EscapeVec] soil cohesion (opt-in): yield stress {cohesion:g} Pa, "
                f"tensile yield ratio {tensile:g}"
            )
        builder.add_particles(
            pos=positions,
            vel=velocities,
            mass=density * spacing**3,
            radius=np.full(total, 0.5 * spacing, np.float32),
            custom_attributes=attributes,
        )

        self.model = builder.finalize()
        self.model.set_gravity((0.0, 0.0, MARS_G))

        # separate_worlds batches the N identical robots as MJWarp worlds
        # instead of one giant kinematic tree, whose per-thread stack blows up
        # past ~8 H1s (mj_stackAlloc overflow at 16).
        self.robot_solver = newton.solvers.SolverMuJoCo(
            self.model,
            separate_worlds=True,
            solver="newton",
            # MuJoCo's defaults are 100 / 50 (the official ANYmal-on-sand
            # example sets ls_iterations=50); at 20 the line search runs out
            # on a few percent of solves and MJWarp prints a warning.
            iterations=int(getattr(self.args, "mujoco_iterations", 50)),
            ls_iterations=int(getattr(self.args, "mujoco_ls_iterations", 20)),
            njmax=2000,
            nconmax=1000,
            use_mujoco_contacts=False,
        )
        options = SolverImplicitMPM.Config()
        # Grid resolution, as a multiple of the particle pitch. Three samples
        # per cell per axis is what the material was calibrated at, giving a
        # 37.5 mm voxel on this bed; the stale 25 mm spacing constant had been
        # doubling it to 75 mm, so features thinner than 75 mm -- including a
        # 28 mm foot capsule -- did not exist to the soil. Grid cells go as the
        # inverse cube of this, so halving the voxel costs eight times the
        # cells; it is exposed rather than fixed so the fidelity/throughput
        # trade is made deliberately and recorded per run.
        options.voxel_size = float(self.args.mpm_particles_per_cell) * spacing
        print(
            f"[EscapeVec] MPM voxel {options.voxel_size * 1000:.1f} mm "
            f"({self.args.mpm_particles_per_cell:g} particles/cell)"
        )
        options.grid_type = "sparse"
        options.transfer_scheme = "pic"
        options.strain_basis = "P0"
        options.max_iterations = self.args.mpm_iterations
        options.tolerance = 1.0e-4
        options.air_drag = 1.0
        # Opt-in official-usage switches (defaults reproduce the runs to
        # date). Forward mode takes collider velocity from body_qd, as the
        # official two-way coupling example does; backward differences the
        # pose against the one the solver saw last.
        options.collider_velocity_mode = getattr(
            self.args, "mpm_collider_velocity", "backward"
        )
        if getattr(self.args, "collider_basis", None):
            # Newton 1.6 moved the default from Q1 to S2; the soil was
            # calibrated before that.
            options.collider_basis = self.args.collider_basis
        if getattr(self.args, "particle_max_velocity", None) is not None:
            # Newton's own limiter, applied consistently to displacement and
            # velocity inside advection (default 1e5 m/s, i.e. off).
            self.model.particle_max_velocity = float(self.args.particle_max_velocity)
        self.mpm_solver = SolverImplicitMPM(self.model, options)
        print(
            f"[EscapeVec] MPM coupling: collider velocity {options.collider_velocity_mode}, "
            f"basis {getattr(options, 'collider_basis', '?')}, "
            f"substeps {self._mpm_substeps()}, "
            f"pose interp {'on' if getattr(self.args, 'mpm_pose_interp', False) else 'off'}, "
            f"damping {self._particle_damping():g}, "
            f"speed cap {self.args.particle_speed_cap:g}, "
            f"model max velocity {float(self.model.particle_max_velocity):g}, "
            f"reaction clamp {getattr(self.args, 'reaction_clamp', 'apply')} "
            f"x{float(getattr(self.args, 'reaction_limit_scale', 1.0)):g}, "
            f"mpm reset {getattr(self.args, 'mpm_reset', 'private')}, "
            f"collider mass {getattr(self.args, 'mpm_collider_mass', 'zero')}, "
            f"subtract sand force {'on' if getattr(self.args, 'mpm_subtract_sand_force', False) else 'off'}, "
            f"effort limits {getattr(self.args, 'effort_limits', 'sim')}, "
            f"velocity limits {getattr(self.args, 'velocity_limits', 'none')}, "
            f"mujoco iterations {getattr(self.args, 'mujoco_iterations', 50)}"
            f"/{getattr(self.args, 'mujoco_ls_iterations', 20)}"
        )

        self.state_0 = self.model.state()
        self.state_1 = self.model.state()
        self.control = self.model.control()
        # Newton's soft-contact (particle-shape) pass cannot scale here: its
        # buffers AND its tid bookkeeping are sized particles x ALL shapes
        # (12.7 GB at 16 envs, past int32 at 64), and create_soft_contacts
        # writes soft_contact_tids[tid] unconditionally, so a smaller
        # soft_contact_max corrupts memory. We do not need that pass at all --
        # feet<->soil is handled by the MPM solver's own collider and MuJoCo
        # never consumes soft contacts -- so allocate a token-size buffer and
        # skip the pass by hiding particles from collide() (see step()).
        from newton._src.sim import collide as _collide

        # Newton 1.6 moved the same scaling problem one step earlier: the
        # pipeline's constructor now enumerates every particle x shape
        # candidate pair on the host before any buffer is sized, and the MPM
        # particles carry no world id, so each one is paired with every
        # shape of every env -- 4.8 M particles x 881 shapes = 4.2 G pairs,
        # 63 GiB, at 16 envs. The token buffer above does not reach that
        # code. Same reasoning as before: the pass is unused here, so the
        # candidate set is simply empty.
        _collide._build_soft_particle_rigid_contact_pairs = lambda model: wp.array(
            np.empty((0, 2), np.int32), dtype=wp.vec2i, device=model.device
        )
        # soft_contact_max=0 skips the particle-shape pass inside collide()
        # (collide.py gates it on soft_contact_max > 0), so the real state can
        # be passed in step() -- as Newton's MuJoCo+MPM example does.
        self.collision_pipeline = newton.CollisionPipeline(self.model, soft_contact_max=0)
        self.contacts = self.collision_pipeline.contacts()
        newton.eval_fk(
            self.model, self.model.joint_q, self.model.joint_qd, self.state_0
        )
        collider_mass = getattr(self.args, "mpm_collider_mass", "zero")
        self._collider_inv_mass = self.model.body_inv_mass
        self._collider_inv_inertia = self.model.body_inv_inertia
        if collider_mass == "robot":
            # setup_collider takes a per-body *effective* mass. A link of an
            # articulation is backed by the rest of the robot through its
            # joints, so its own mass understates what the soil pushes
            # against; the whole robot's mass is the upper bound. Inertia is
            # scaled by the same factor per link.
            link_mass = self.model.body_mass.numpy()
            robot_mass = float(link_mass.sum()) / self.num_envs
            scale = robot_mass / np.maximum(link_mass, 1.0e-6)
            inv_inertia = self.model.body_inv_inertia.numpy() / scale[:, None, None]
            self._collider_inv_mass = wp.array(
                np.full_like(link_mass, 1.0 / robot_mass), dtype=float, device=self.model.device
            )
            self._collider_inv_inertia = wp.array(inv_inertia, dtype=wp.mat33, device=self.model.device)
            self.mpm_solver.setup_collider(
                body_mass=wp.array(np.full_like(link_mass, robot_mass), dtype=float, device=self.model.device),
                body_inv_inertia=self._collider_inv_inertia,
                body_com=self.model.body_com,
                body_q=self.state_0.body_q,
            )
        elif collider_mass == "link":
            # Dynamic colliders with the links' own mass and inertia, as in
            # Newton's two-way coupling example. The soil solve then limits
            # the impulse by the momentum a link can exchange instead of
            # treating the robot as infinitely heavy.
            self.mpm_solver.setup_collider(
                body_mass=self.model.body_mass,
                body_inv_inertia=self.model.body_inv_inertia,
                body_com=self.model.body_com,
                body_q=self.state_0.body_q,
            )
        else:
            # Kinematic colliders (zero effective mass), as in Newton's
            # ANYmal-on-sand example, which does not feed the soil reaction
            # back to the robot; this env does, below.
            self.mpm_solver.setup_collider(
                body_mass=wp.zeros_like(self.model.body_mass),
                body_q=self.state_0.body_q,
            )
        self._subtract_sand_force = bool(getattr(self.args, "mpm_subtract_sand_force", False))
        if self._subtract_sand_force and options.collider_velocity_mode != "forward":
            raise ValueError(
                "--mpm-subtract-sand-force needs --mpm-collider-velocity forward "
                "(with backward the solver reads poses, not body_qd)"
            )
        if self._subtract_sand_force and collider_mass == "zero":
            raise ValueError(
                "--mpm-subtract-sand-force needs dynamic colliders "
                "(--mpm-collider-mass link or robot); kinematic ones have no mass to subtract with"
            )
        # Two-way coupling state (ported from 07_h1_mars_newton.py): soil
        # reaction impulses become body wrenches applied on the next frame's
        # robot substeps. Without this the robots fall through the soil and
        # anchor within a few steps.
        self.collider_body_indices = self.mpm_solver.collider_body_index
        self.body_sand_forces = wp.zeros_like(self.state_0.body_f)
        self.foot_body_ids_wp = wp.array(
            self.foot_body_ids, dtype=int, device=self.model.device
        )
        self.all_body_ids = list(range(self.model.body_count))
        self.all_body_ids_wp = wp.array(
            self.all_body_ids, dtype=int, device=self.model.device
        )
        self.reaction_saturation_counts = wp.zeros(
            len(self.all_body_ids), dtype=int, device=self.model.device
        )
        # Opt-in per-frame link-wrench recorder (--dump-link-wrenches). Without
        # the flag nothing is allocated and step() never looks at it.
        self._link_wrench_dump = None
        if getattr(self.args, "dump_link_wrenches", None) is not None:
            self._init_link_wrench_dump()

        # Per-env joint layout (identical robots).
        jq = self.model.joint_q.numpy()
        self.jq_per_env = len(jq) // self.num_envs
        jqd = self.model.joint_qd.numpy()
        self.jqd_per_env = len(jqd) // self.num_envs
        self._snap_jq = self._snap["joint_q"].copy()
        self._snap_jqd = self._snap["joint_qd"].copy()
        # Snapshot root recentred on the env origin.
        self._snap_jq[0] -= self.site_xy[0]
        self._snap_jq[1] -= self.site_xy[1]

        self._snap_particles_local = base
        self._snap_particle_qd = self._snap["particle_qd"].copy()
        self._mpm_snap = {
            k: self._snap[k].copy()
            for k in (
                "mpm_qd_grad",
                "mpm_elastic_strain",
                "mpm_Jp",
                "mpm_stress",
                "mpm_transform",
            )
        }
        # The stored MPM state can be corrupt: the slope snapshots carry Jp
        # (plastic volume ratio) from 0.000 to 2492 and elastic-strain
        # determinants of 0.74-1.94 on ~3,000 particles under the feet, where
        # the flat beds sit at 0.97-1.00 / 0.99-1.00. Restoring that state
        # ejects those particles on the first step -- 1,800 of them jump
        # 2-70 m straight up while their (capped) velocity stays 1.5 m/s --
        # leaving a void under the feet at t=0 and raining sand on the robot
        # for the rest of the episode. Fresh state on those particles alone
        # removes it (0 ejected over three steps); the bed re-stresses under
        # gravity within a few steps.
        mode = getattr(self.args, "snapshot_mpm_state", "sanitized")
        jp = self._mpm_snap["mpm_Jp"]
        det = np.linalg.det(self._mpm_snap["mpm_elastic_strain"])
        bad = (np.abs(jp - 1.0) > 0.5) | (np.abs(det - 1.0) > 0.5)
        if mode == "fresh":
            bad = np.ones_like(bad)
        elif mode == "stored":
            bad = np.zeros_like(bad)
        if bad.any():
            eye = np.eye(3, dtype=self._mpm_snap["mpm_transform"].dtype)
            self._mpm_snap["mpm_transform"][bad] = eye
            self._mpm_snap["mpm_elastic_strain"][bad] = eye
            self._mpm_snap["mpm_stress"][bad] = 0.0
            self._mpm_snap["mpm_qd_grad"][bad] = 0.0
            self._mpm_snap["mpm_Jp"][bad] = 1.0
            self._snap_particle_qd[bad] = 0.0
        print(
            f"[EscapeVec] snapshot MPM state: {mode}, reset on {int(bad.sum())} of "
            f"{len(jp)} particles (Jp {jp.min():.3f}~{jp.max():.3f}, strain det "
            f"{det.min():.3f}~{det.max():.3f} before)"
        )

    # ------------------------------------------------------------------
    def _init_torch(self) -> None:
        self.device = torch.device(wp.device_to_torch(self.model.device))
        self.joint_q_t = wp.to_torch(self.state_0.joint_q)
        self.joint_qd_t = wp.to_torch(self.state_0.joint_qd)
        self.body_q_t = wp.to_torch(self.state_0.body_q)
        self.control_t = wp.to_torch(MARS.joint_target_pos_array(self.control))
        # Speed-rating telemetry (--velocity-limits urdf): rating per actuated
        # DOF, laid out like joint_qd so it broadcasts over the envs.
        self._speed_rating_t = None
        ratings = getattr(self, "_speed_rating_by_dof", None)
        if ratings:
            flat = torch.full((self.model.joint_dof_count,), float("inf"), device=self.device)
            for dof, rating in ratings.items():
                flat[dof] = rating
            self._speed_rating_t = flat.view(self.num_envs, -1)[:, 6:]
        self.command = torch.tensor(
            [[self.args.command_x, 0.0, 0.0]], device=self.device
        ).repeat(self.num_envs, 1)
        self._cmd_mode = getattr(self.args, "walk_command_mode", "hold")
        self._omni = self._cmd_mode == "omni"
        # 'fixed' also turns the heading PI off, but the command is constant
        # [command_x, command_y, command_yaw_rate] -- used at eval time to ask
        # for a specific strafe or turn and measure how well it is tracked.
        if self._cmd_mode == "fixed":
            self.command = torch.tensor(
                [[self.args.command_x, self.args.command_y, self.args.command_yaw_rate]],
                device=self.device,
            ).repeat(self.num_envs, 1)
        # 'waypoint' mode: parse a world-XY path once. The heading toward the
        # current target is fed through the same heading PI as 'hold', so the
        # walker follows the course with no retraining; forward speed ramps to
        # zero at the last target.
        self._waypoints = None
        self._wp_idx = None
        self._wp_done = None
        # Dwell waypoints (course task): "idx:sec;idx:sec". On arrival the
        # command drops to zero for `sec` seconds before the course advances;
        # the position at arrival is the anchor the hold is priced against.
        # "idx:sec" or "idx:min-max" (seconds drawn per episode in [min, max]).
        self._wp_dwell = {}
        for seg in str(getattr(self.args, "waypoint_dwell", None) or "").split(";"):
            if ":" in seg:
                i, s = seg.split(":")
                lo, _, hi = s.partition("-")
                self._wp_dwell[int(i)] = (float(lo), float(hi or lo))
        self._dwell_sec_env = {
            i: torch.full((self.num_envs,), lo, device=self.device) for i, (lo, _hi) in self._wp_dwell.items()
        }
        # --waypoint-dwell-pick "2,3,4": of these dwell waypoints only one, drawn
        # uniformly per episode, is a dwell; the others get 0 s (a waypoint is
        # a dwell exactly when its per-env seconds are > 0).
        self._dwell_pick = [int(x) for x in str(getattr(self.args, "waypoint_dwell_pick", "") or "").split(",") if x.strip()]
        missing = [i for i in self._dwell_pick if i not in self._wp_dwell]
        if missing:
            raise ValueError(f"--waypoint-dwell-pick {missing} not in --waypoint-dwell")
        shape = getattr(self.args, "waypoint_shape", "mix")
        if shape != "mix" and not set(shape.split(",")) <= {"straight", "S", "V", "W"}:
            raise ValueError(f"--waypoint-shape {shape!r}: use mix or a comma list of straight, S, V, W")
        # Per-env course copy; --waypoint-jitter-m redraws every waypoint but
        # the first by a uniform offset on reset, so no two episodes share a
        # course and the policy learns to follow waypoints, not a path.
        self._wp_env = None
        self._dwell_left = torch.full((self.num_envs,), -1.0, device=self.device)
        self._dwell_anchor = torch.zeros(self.num_envs, 2, device=self.device)
        self._anchor_set = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._dwelling = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        self._dwell_drift = torch.zeros(self.num_envs, device=self.device)
        # --waypoint-end-on-hold: steps the goal hold has stayed within the
        # drift limit of its own anchor (re-latched on a breach).
        self._hold_anchor = torch.zeros(self.num_envs, 2, device=self.device)
        self._hold_steps = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        # --waypoint-goal-miss-penalty: metres outside the goal radius while
        # stationary on the last leg (stopped short of, or past, the goal).
        self._goal_miss = torch.zeros(self.num_envs, device=self.device)
        self._cross_track = torch.zeros(self.num_envs, device=self.device)
        # Per-env cruise speed: fixed command_x unless --waypoint-speed-range
        # asks for a per-episode draw (so the policy learns to track, not a gait).
        self._wp_cruise = torch.full((self.num_envs,), float(self.args.command_x), device=self.device)
        if self._cmd_mode == "waypoint" and getattr(self.args, "waypoints", None):
            pts = []
            for seg in str(self.args.waypoints).split(";"):
                seg = seg.strip()
                if not seg:
                    continue
                xy = seg.split(",")
                pts.append([float(xy[0]), float(xy[1])])
            if pts:
                self._waypoints = torch.tensor(
                    pts, device=self.device, dtype=torch.float32
                )
                self._wp_idx = torch.zeros(
                    self.num_envs, device=self.device, dtype=torch.long
                )
                self._wp_done = torch.zeros(
                    self.num_envs, device=self.device, dtype=torch.bool
                )
                self._wp_env = self._waypoints.unsqueeze(0).repeat(self.num_envs, 1, 1)
                print(f"[EscapeVec] waypoint course: {len(pts)} targets {pts}")
        self.gravity_dir = torch.tensor(
            [[0.0, 0.0, -1.0]], device=self.device
        ).repeat(self.num_envs, 1)
        self.last_action = torch.zeros(
            (self.num_envs, ACTION_DIM), device=self.device
        )

        order = [
            MARS.ISAACLAB_H1_JOINT_ORDER.index(
                "torso" if n == "torso_1" else n
            )
            for n in (
                "torso" if n == "torso_1" else n
                for n in [
                    l.rsplit("/", 1)[-1]
                    for l in self.model.joint_label[1 : self.jq_per_env and 20]
                ]
            )
        ] if False else None
        # Policy joint order mapping, computed once from env 0's labels.
        labels = [
            l.rsplit("/", 1)[-1] for l in self.model.joint_label
        ]
        env0 = labels[1:20]
        env0 = ["torso" if n == "torso_1" else n for n in env0]
        if len(env0) != 19 or 'right_elbow' not in env0:
            raise RuntimeError(f'env0 joint labels wrong ({len(env0)}): {env0}')
        self.policy_to_newton = torch.tensor(
            [env0.index(name) for name in MARS.ISAACLAB_H1_JOINT_ORDER],
            device=self.device,
        )
        self.default_pos_policy = torch.tensor(
            [
                MARS.H1_DEFAULT_JOINT_POS[
                    "torso_1" if n == "torso" else n
                ]
                for n in MARS.ISAACLAB_H1_JOINT_ORDER
            ],
            device=self.device,
            dtype=torch.float32,
        ).unsqueeze(0)
        self.default_pos_newton = torch.tensor(
            [MARS.H1_DEFAULT_JOINT_POS["torso_1" if n == "torso" else n] for n in env0],
            device=self.device,
            dtype=torch.float32,
        ).unsqueeze(0)
        limits_lo = np.asarray(self.model.joint_limit_lower.numpy(), dtype=np.float32)
        limits_hi = np.asarray(self.model.joint_limit_upper.numpy(), dtype=np.float32)
        actuated = self.default_pos_newton.shape[1]
        self.joint_limit_lo = torch.tensor(
            limits_lo[6 : 6 + actuated], device=self.device
        ).unsqueeze(0)
        self.joint_limit_hi = torch.tensor(
            limits_hi[6 : 6 + actuated], device=self.device
        ).unsqueeze(0)

        # Height-scan grid identical to the walking policy's.
        scan_x = torch.linspace(-0.8, 0.8, 17, device=self.device)
        scan_y = torch.linspace(-0.5, 0.5, 11, device=self.device)
        gx, gy = torch.meshgrid(scan_x, scan_y, indexing="xy")
        self.scan_x = gx.reshape(-1)
        self.scan_y = gy.reshape(-1)

        self.offsets_t = torch.tensor(
            self.offsets, device=self.device, dtype=torch.float32
        )
        self.pocket_xy = self.offsets_t + torch.tensor(
            [[self.args.pocket_dx, self.args.pocket_dy]],
            device=self.device,
            dtype=torch.float32,
        )
        self.foot_ids_t = torch.tensor(
            np.array(self.foot_body_ids).reshape(self.num_envs, 2),
            device=self.device,
        )
        self.torso_ids_t = torch.tensor(self.torso_ids, device=self.device)
        # Every link except the feet, grouped by env, for the contact test.
        feet_set = set(self.foot_body_ids)
        bodies_per_env = self.model.body_count // self.num_envs
        nonfoot = [b for b in range(self.model.body_count) if b not in feet_set]
        nonfoot.sort(key=lambda b: (b // bodies_per_env, b))
        self.nonfoot_ids_t = torch.tensor(nonfoot, device=self.device)
        self.nonfoot_env_t = torch.tensor(
            [b // bodies_per_env for b in nonfoot], device=self.device
        )
        self.max_episode_steps = int(self.args.episode_seconds / CONTROL_DT)
        self._steps = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        # Stop schedule (hold mode): 1 = the command is live, 0 = the command
        # is [0, 0, 0] for this segment. The walker trained on a fixed 0.3 m/s
        # never saw a zero command and kept walking through the supervisor's
        # STAND state (0.14 m/s after 2 s, 55_mode_fsm harness); the mode
        # handoff needs it to stand, so a fraction of segments command rest,
        # resampled every --walk-stop-resample-seconds so walk->stop->walk
        # transitions are in the training data (legged_gym command resampling).
        self._cmd_gate = torch.ones(self.num_envs, device=self.device)
        self._still_prev_h = None  # torso height above the soil top, previous step (sink-rate term)
        self._scan_drop_mask = None
        self._hold = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._tilt_run = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self._was_trapped = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        # Escape is latched rather than read live. The hold counter resets the
        # moment the robot stops moving, so without a latch an episode that
        # escaped and then paused would report failure, and the escape bonus
        # would be paid again every step the condition happened to hold.
        self._worst_drift = torch.zeros(
            self.num_envs, dtype=torch.float32, device=self.device
        )
        self._descended_latch = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._escaped = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        # Reporting only: time spent tilted past upright and peak torso
        # height. They describe how a given escape was achieved -- a leap
        # shows brief tilt with a high torso, a walk neither, a tumble a long
        # tilt -- without entering the objective.
        self._airborne_steps = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self._peak_torso_z = torch.zeros(self.num_envs, device=self.device)
        self._prev_exit = torch.zeros(self.num_envs, device=self.device)
        # Furthest the robot has been from the hazard this episode. The
        # distance reward is paid against it, so an oscillation cannot
        # collect twice for the same ground.
        self._best_exit = torch.zeros(self.num_envs, device=self.device)
        self._prev_burial = torch.zeros(self.num_envs, device=self.device)
        self._prev_action = torch.zeros(
            self.num_envs, ACTION_DIM, device=self.device
        )
        self.hold_steps = int(
            getattr(self.args, "hold_seconds", 1.5) / CONTROL_DT
        )
        self.down_limit_steps = int(
            getattr(self.args, "down_seconds", 2.0) / CONTROL_DT
        )
        # Recovery starts off its feet by construction, so the off-feet
        # episode end would fire on the first step of every episode and
        # the task would never run. Forced off rather than left to a flag
        # the caller has to remember.
        if getattr(self.args, "task", "escape") == "recover":
            if self.down_limit_steps > 0:
                print(
                    "[EscapeVec] recover task: off-feet episode end "
                    "disabled (--down-seconds ignored)"
                )
            self.down_limit_steps = 0
        self._stand_run = torch.zeros(
            self.num_envs, dtype=torch.long, device=self.device
        )
        self._recovered = torch.zeros(
            self.num_envs, dtype=torch.bool, device=self.device
        )
        self._best_rise = torch.zeros(self.num_envs, device=self.device)
        # Torso xy at the start of the recover episode, for the travel
        # telemetry and the opt-in --recover-home-weight term.
        self._recover_start_xy = torch.zeros(self.num_envs, 2, device=self.device)
        # Upright-start episodes that fell over (telemetry): steps the chain's
        # fall test has held, and the latch.
        self._down_run = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        self._refell = torch.zeros(self.num_envs, dtype=torch.bool, device=self.device)
        # Env-steps since construction, for the recovery curriculum.
        self._total_env_steps = 0
        self.recover_stand_steps = max(
            1,
            int(
                getattr(self.args, "recover_stand_seconds", 0.5) / CONTROL_DT
            ),
        )
        self.recover_settle_steps = max(
            0,
            int(
                getattr(self.args, "recover_settle_seconds", 0.5) / CONTROL_DT
            ),
        )

        # DTM patch (site-local coords) for the height scan, plus the
        # undisturbed reference and surface mask for sinkage measurement.
        self.patch_h_t = torch.tensor(self.patch_h, device=self.device)
        self.patch_x0 = float(self.patch_x[0])
        self.patch_y0 = float(self.patch_y[0])
        self.surface_mask_t = torch.tensor(
            self.surface_mask_np, device=self.device, dtype=torch.bool
        )
        # Sample grid over the moving soil window, plus the spawn-layer depth
        # offsets above the DTM. Both follow the snapshot's own geometry: the
        # window and the spacing changed together when the bed moved to the
        # 12.5 mm the material was calibrated at, and hard-coding either here
        # silently mismatches the measurement against the bed it measures.
        ref = self._reference_q
        half = 0.5 * float(
            max(ref[:, 0].max() - ref[:, 0].min(), ref[:, 1].max() - ref[:, 1].min())
        )
        win = torch.linspace(-half, half, 17, device=self.device)
        wx, wy = torch.meshgrid(win, win, indexing="xy")
        self.win_x = wx.reshape(-1)
        self.win_y = wy.reshape(-1)
        # Spawn heights above the DTM, sampled from the snapshot rather than
        # assumed. The bed's depth and spacing are properties of the file being
        # loaded; writing them here as constants is how a 12.5 mm bed ends up
        # measured on a 25 mm ruler. Quantiles rather than distinct values:
        # the bed is draped over sloped ground, so its heights form a
        # continuum, and one level per two hundred particles describes the
        # profile without carrying thousands of them through every step.
        levels = np.quantile(self.rest_z_np.astype(np.float64), np.linspace(0, 1, 24))
        self.layer_offsets = torch.tensor(
            levels, device=self.device, dtype=torch.float32
        )
        self._soiltop_bias: torch.Tensor | None = None
        self._burial_ref: float | None = None
        self._snap_soil_p95 = float(
            np.percentile(self._snap["particle_q"][:, 2], 95)
        )

        # Robot-following window recycling state (07 parity): per-env world-
        # coordinate reference positions (updated by the recycler), shared
        # rest offsets, and the full DTM grid for re-seating heights.
        ref_world = np.concatenate(
            [
                (self._reference_q - np.array([*self.site_xy, 0.0]))
                + np.array([ox, oy, 0.0])
                for ox, oy in self.offsets
            ]
        ).astype(np.float32)
        self.reference_wp = wp.array(ref_world, dtype=wp.vec3, device=self.model.device)
        self.rest_z_wp = wp.array(
            np.tile(self.rest_z_np, self.num_envs), dtype=float, device=self.model.device
        )
        self.terrain_wp = wp.array(
            self.height_full.ravel(), dtype=float, device=self.model.device
        )
        self.recycle_count = wp.zeros(1, dtype=int, device=self.model.device)
        self._snap_ref_world = ref_world
        self.pristine_young_wp = wp.array(
            self._pristine_young_arr, dtype=float, device=self.model.device
        )
        self.pristine_yield_wp = wp.array(
            self._pristine_yield_arr, dtype=float, device=self.model.device
        )
        self._soil_scale = np.ones(self.num_envs, dtype=np.float32)
        self._soil_mix = np.zeros(self.num_envs, dtype=np.float32)

        # Walk-in starts: undisturbed soil (the snapshot's reference positions,
        # before the foot dug into it) and a robot standing upstream of the
        # pocket in the nominal pose, so the episode contains the whole arc --
        # walk, sink, escape, walk on -- instead of beginning already trapped.
        self.start_mode = getattr(self.args, "start_mode", "trapped")
        self.task = getattr(self.args, "task", "escape")
        if self.task == "recover":
            # Zero command, as the supervisor hands the mode over (A3, B1).
            # The channel was inheriting --command-x 0.3 from the shared env
            # args, so the policy saw "walk forward" while on its back and
            # its warm-started prior cycled the legs instead of standing.
            self.command.zero_()
        if self.task.startswith("slope") and self.start_mode != "trapped":
            # Walk-in starts place the robot upstream of a pocket that a
            # slope snapshot does not have.
            raise ValueError("--task slope requires --start-mode trapped")
        self._downhill_t = None
        self._start_torso_xy = None
        self._start_yaw = None
        self._walk_v_avg = None
        self._foot_ema = None
        self._heading_int = None
        # Anchor to the pretrained walker (PPF-style preservative fine-tuning,
        # done in the reward): every round of unconstrained PPO from that
        # checkpoint collapsed after ~25 iterations, which is the forgetting
        # the 2025-26 fine-tuning papers describe. The penalty prices the
        # distance between the policy's action and what the frozen walker
        # would have done for the same observation.
        self._anchor = None
        self._last_obs = None
        if getattr(self.args, "anchor_checkpoint", None) and self.args.anchor_weight > 0.0:
            import importlib.util as _ilu
            _spec = _ilu.spec_from_file_location(
                "record_successes_anchor", Path(__file__).with_name("28_record_successes.py")
            )
            _mod = _ilu.module_from_spec(_spec)
            _spec.loader.exec_module(_mod)
            self._anchor, _ = _mod.load_policy(Path(self.args.anchor_checkpoint), str(self.device))
            print(f"[EscapeVec] anchor policy: {self.args.anchor_checkpoint} (weight {self.args.anchor_weight})")
        self.approach_m = float(getattr(self.args, "approach_m", 1.5))
        n = self.particles_per_env
        self._pristine_particles = ref_world
        self._fresh_qd = np.zeros((n, 3), dtype=np.float32)
        self._fresh_mat = np.tile(np.eye(3, dtype=np.float32), (n, 1, 1))
        self._fresh_zero_mat = np.zeros((n, 3, 3), dtype=np.float32)
        self._fresh_jp = np.ones(n, dtype=np.float32)
        self._standing_jq = self._snap_jq.copy()
        self._standing_jq[3:7] = [0.0, 0.0, 0.0, 1.0]
        self._standing_jq[7:] = (
            self.default_pos_newton[0].detach().cpu().numpy().astype(self._snap_jq.dtype)
        )
        self._fallen = None
        self._h1_symmetry = None
        self._stand_joints = None
        if self.task == "recover":
            self._load_recover_states()
        print(
            f"[EscapeVec] patch {self.patch_h.shape} "
            f"z=[{self.patch_h.min():.2f},{self.patch_h.max():.2f}] "
            f"surface particles={int(self.surface_mask_np.sum())}/{len(self.surface_mask_np)}"
        )

    def _recover_stand_height(self) -> float:
        """The standing height this episode is scored against right now [m].

        Walks from ``--recover-height-start-m`` up to the team criterion
        (``--recover-stand-height-m``) over ``--recover-curriculum-steps``
        env-steps. Four conditions x 37 states x 201 iterations produced zero
        successes at the team bar, so the terminal bonus never entered a
        single update and the policy only ever optimised the dense posture
        term -- parking at torso 0.14 m and 90 deg under three different
        reward shapes. A bar it can clear makes the bonus real; the schedule
        walks it to the real one.

        Flat at the team value when no schedule is set, and evaluation never
        sets one, so the bar that gets reported is always the team's.
        """
        target = float(self.args.recover_stand_height_m)
        start = float(getattr(self.args, "recover_height_start_m", 0.0))
        span = float(getattr(self.args, "recover_curriculum_steps", 0.0))
        if span <= 0.0 or start <= 0.0 or start >= target:
            return target
        done = min(1.0, max(0.0, float(self._total_env_steps) / span))
        return start + (target - start) * done

    def _load_recover_states(self) -> None:
        """Read the harvested fallen states, and the STAND pose if given.

        Only falls that settled are usable: a state captured mid-tumble
        carries the velocity that was still taking the robot down, so an
        episode starting there spends its first second finishing the fall
        rather than getting up.

        What is kept per state is the robot pose, the root-to-torso height
        offset in that pose, and the fall direction for the per-direction
        success breakdown the team scorecard asks for.
        """
        path = getattr(self.args, "fallen_states", None)
        if path is None:
            raise ValueError("--task recover requires --fallen-states")
        data = np.load(Path(path).expanduser().resolve())
        keep = data["fell"].astype(bool) & data["settled"].astype(bool)
        if not keep.any():
            raise ValueError(f"no settled falls in {path}")
        bodies_per_env = self.model.body_count // self.num_envs
        torso_local = int(self.torso_ids[0]) % bodies_per_env
        jq = data["jq"][keep].astype(np.float32)
        body_q = data["body_q"][keep]
        # Root z is placed from the torso at reset, so what the pose
        # contributes is the rigid root-to-torso offset, not either
        # absolute height. The harvested ``height`` cancels out of that.
        # Which envs began their current episode on the floor. Episodes that
        # start upright (the --recover-stand-frac share) exist to keep the
        # hand-off state in distribution; they must not be scored as a
        # recovery. Until 2026-10-03 they were: an upright start satisfies
        # the success test on its first 25 steps, so every "success" in the
        # training logs was a start condition and the bonus never once paid
        # for getting up.
        self._start_down_np = np.ones(self.num_envs, dtype=bool)
        # Which envs began their current episode from a mirrored fallen state
        # (--recover-mirror-states); the scorecards swap left and right for those.
        self._start_mirrored_np = np.zeros(self.num_envs, dtype=bool)
        self._fallen = {
            "jq": jq,
            "jqd": data["jqd"][keep].astype(np.float32),
            "root_minus_torso_z": (
                jq[:, 2] - body_q[:, torso_local, 2]
            ).astype(np.float32),
            "direction": data["direction"][keep].astype(np.int64),
            "tilt_deg": data["tilt_deg"][keep].astype(np.float32),
        }
        counts = np.bincount(self._fallen["direction"], minlength=4)
        print(
            f"[EscapeVec] recover states: {int(keep.sum())} settled falls "
            f"(front {counts[0]} back {counts[1]} left {counts[2]} "
            f"right {counts[3]}), tilt "
            f"{self._fallen['tilt_deg'].min():.0f}-"
            f"{self._fallen['tilt_deg'].max():.0f} deg"
        )
        stand_path = getattr(self.args, "stand_pose", None)
        frac = float(getattr(self.args, "recover_stand_frac", 0.0))
        if stand_path is not None and frac > 0.0:
            stand = np.load(Path(stand_path).expanduser().resolve())
            policy_order = stand["joint_policy_order"].astype(np.float32)
            # Stored in policy order; the state vector wants Newton order.
            inverse = np.argsort(self.policy_to_newton.cpu().numpy())
            self._stand_joints = policy_order[:, inverse]
            print(
                f"[EscapeVec] recover STAND pool: {len(self._stand_joints)} "
                f"poses, {frac:.0%} of episodes"
            )
        elif frac > 0.0:
            print(
                "[EscapeVec] recover: --recover-stand-frac set without "
                "--stand-pose; every episode starts from a fall"
            )

    def _sample_patch(self, x_local: torch.Tensor, y_local: torch.Tensor) -> torch.Tensor:
        """Bilinear DTM patch height at env-local XY [m]; clamps at the border."""
        rows, cols = self.patch_h_t.shape
        # clamp() propagates NaN, and NaN cast to long is an arbitrary index,
        # which trips a device-side assert deep in an unrelated kernel. A
        # violent landing can put NaN in body_q, so scrub it first (07's
        # sampler does the same).
        col_f = torch.nan_to_num(
            (x_local - self.patch_x0) / self.tdx, nan=0.0, posinf=cols, neginf=0.0
        )
        row_f = torch.nan_to_num(
            (self.patch_y0 - y_local) / self.tdy, nan=0.0, posinf=rows, neginf=0.0
        )
        col_f = torch.clamp(col_f, 0.0, cols - 1.0001)
        row_f = torch.clamp(row_f, 0.0, rows - 1.0001)
        col0 = col_f.floor().long()
        row0 = row_f.floor().long()
        col1 = torch.clamp(col0 + 1, max=cols - 1)
        row1 = torch.clamp(row0 + 1, max=rows - 1)
        tc = col_f - col0
        tr = row_f - row0
        h = self.patch_h_t
        return (
            h[row0, col0] * (1 - tr) * (1 - tc)
            + h[row0, col1] * (1 - tr) * tc
            + h[row1, col0] * tr * (1 - tc)
            + h[row1, col1] * tr * tc
        )

    # ------------------------------------------------------------------
    def reset_all(self) -> torch.Tensor:
        jq = np.concatenate([self._snap_jq] * self.num_envs).astype(np.float32)
        jqd = np.concatenate([self._snap_jqd] * self.num_envs).astype(np.float32)
        for env, (ox, oy) in enumerate(self.offsets):
            jq[env * self.jq_per_env + 0] = self._snap_jq[0] + ox
            jq[env * self.jq_per_env + 1] = self._snap_jq[1] + oy
        self.state_0.joint_q.assign(jq)
        self.state_0.joint_qd.assign(jqd)
        self.state_1.joint_q.assign(jq)
        self.state_1.joint_qd.assign(jqd)

        particles = np.concatenate(
            [
                self._snap_particles_local + np.array([ox, oy, 0.0])
                for ox, oy in self.offsets
            ]
        ).astype(np.float32)
        self.state_0.particle_q.assign(particles)
        def rep(array: np.ndarray) -> np.ndarray:
            # Shape-agnostic replication along axis 0: np.tile mis-broadcasts
            # matrix-valued MPM arrays such as the (n, 3, 3) velocity gradient.
            return np.concatenate([array] * self.num_envs, axis=0)

        self.state_0.particle_qd.assign(rep(self._snap_particle_qd).astype(np.float32))
        mpm = self.state_0.mpm
        mpm.particle_qd_grad.assign(rep(self._mpm_snap["mpm_qd_grad"]))
        mpm.particle_elastic_strain.assign(rep(self._mpm_snap["mpm_elastic_strain"]))
        mpm.particle_Jp.assign(rep(self._mpm_snap["mpm_Jp"]))
        mpm.particle_stress.assign(rep(self._mpm_snap["mpm_stress"]))
        mpm.particle_transform.assign(rep(self._mpm_snap["mpm_transform"]))
        self.reference_wp.assign(self._snap_ref_world)
        young_all = self._material_young0.copy()
        yield_all = self._material_yield0.copy()
        self._randomize_soil(range(self.num_envs), young_all, yield_all)
        self.model.mpm.young_modulus.assign(young_all)
        self.model.mpm.yield_pressure.assign(yield_all)

        # Walk-in envs replace the snapshot placement with a standing pose on
        # pristine soil, upstream of the pocket; recover envs replace it with
        # a fallen pose on the same pristine soil.
        if self.start_mode != "trapped" or self.task == "recover":
            grads = mpm.particle_qd_grad.numpy()
            strain = mpm.particle_elastic_strain.numpy()
            jp_arr = mpm.particle_Jp.numpy()
            stress = mpm.particle_stress.numpy()
            xform = mpm.particle_transform.numpy()
            pvel = self.state_0.particle_qd.numpy()
            ref_all = self.reference_wp.numpy()
            for env in range(self.num_envs):
                if self.task == "recover":
                    self._place_fallen(env, jq, jqd, particles, pvel, grads,
                                       strain, jp_arr, stress, xform, ref_all)
                elif self._walk_in_env(env):
                    self._place_walk_in(env, jq, jqd, particles, pvel, grads,
                                        strain, jp_arr, stress, xform, ref_all)
            self.state_0.joint_q.assign(jq)
            self.state_0.joint_qd.assign(jqd)
            self.state_1.joint_q.assign(jq)
            self.state_1.joint_qd.assign(jqd)
            self.state_0.particle_q.assign(particles)
            self.state_0.particle_qd.assign(pvel)
            self.reference_wp.assign(ref_all)
            mpm.particle_qd_grad.assign(grads)
            mpm.particle_elastic_strain.assign(strain)
            mpm.particle_Jp.assign(jp_arr)
            mpm.particle_stress.assign(stress)
            mpm.particle_transform.assign(xform)

        newton.eval_fk(
            self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0
        )
        # Same on the full reset: joint coordinates alone leave the second
        # buffer's body transforms untouched.
        newton.eval_fk(
            self.model, self.state_1.joint_q, self.state_1.joint_qd, self.state_1
        )
        self.state_0.clear_forces()
        self.state_1.clear_forces()
        self._steps.zero_()
        if getattr(self.args, "stagger_episodes", False):
            # The robots still start from rest; only the first episode's
            # length varies, and the envs stay out of phase from then on.
            self._steps.random_(0, self.max_episode_steps)
        self._hold.zero_()
        self._tilt_run.zero_()
        self._stand_run.zero_()
        self._recovered.zero_()
        self._best_rise.zero_()
        self._down_run.zero_()
        self._refell.zero_()
        self._was_trapped.zero_()
        self._escaped.zero_()
        self._airborne_steps.zero_()
        self._peak_torso_z.zero_()
        self.last_action.zero_()
        self._prev_action.zero_()
        self.body_sand_forces.zero_()
        self._refresh_torch_views()
        self._reset_collider_history()
        # Hazard centre. For a trapped start it is the buried foot (22's
        # convention); for a walk-in start the robot is still upstream, so the
        # centre has to be the pocket the soft material was actually built
        # around.
        self.pocket_xy = self.body_q_t[
            self.foot_ids_t[:, self.trapped_index], 0:2
        ].clone()
        if self.start_mode != "trapped":
            built = self.offsets_t + torch.tensor(
                [[self.args.pocket_dx, self.args.pocket_dy]],
                device=self.device,
                dtype=torch.float32,
            )
            walk_in = torch.tensor(
                [self._walk_in_env(env) for env in range(self.num_envs)],
                device=self.device,
            )
            self.pocket_xy = torch.where(
                walk_in.unsqueeze(1), built, self.pocket_xy
            )
        self._prev_exit = self._exit_distances()
        self._best_exit = self._prev_exit.clone()
        # Snapshot restore is identical for every env and every reset, so the
        # reset-time references are constants (22 recomputes them per reset;
        # the value is the same).
        soil_top = self._soil_top_per_env()
        self._initial_soil_top = soil_top.clone()
        feet_z = self.body_q_t[self.foot_ids_t.flatten(), 2].view(self.num_envs, 2)
        # Under the foot, not over the window: see _soil_top_under_feet.
        foot_top0 = self._soil_top_under_feet()[:, self.trapped_index]
        self._burial0 = torch.clamp(
            foot_top0 - feet_z[:, self.trapped_index], min=1e-3
        )
        self._prev_burial = torch.clamp(
            foot_top0 - feet_z[:, self.trapped_index], min=0.0
        )
        over0 = self._overburden_fraction()[:, self.trapped_index]
        print(
            f"[EscapeVec] reset burial {float(self._burial0.mean()) * 1000:.0f} mm, "
            f"overburden {float(over0.mean()):.2f} "
            f"(a foot resting on the surface reads about 0.05)"
        )
        # Fixed reference for the burial-progress term: how deep the snapshot
        # foot was. Trapped starts set it directly; walk-in starts begin on
        # the surface, so they must not define their own scale.
        if self._burial_ref is None:
            trapped_depth = float(self._burial0.max())
            self._burial_ref = max(trapped_depth, 0.05)
        # Level-match the under-torso upright criterion to the window-p95 one
        # at the reset pose (identical there; diverges only away from reset).
        torso_xy = self.body_q_t[self.torso_ids_t, 0:2]
        surface_torso = self._sample_patch(
            torso_xy[:, 0] - self.offsets_t[:, 0],
            torso_xy[:, 1] - self.offsets_t[:, 1],
        ) + SOIL_SURFACE_OFFSET_M
        self._upright_offset = soil_top - surface_torso
        if self.task.startswith("slope"):
            if self._downhill_t is None:
                self._downhill_t = self._compute_downhill()
                print(
                    f"[EscapeVec] slope task: downhill="
                    f"({float(self._downhill_t[0]):+.2f}, "
                    f"{float(self._downhill_t[1]):+.2f}), "
                    f"drift limit {self.args.drift_limit_m:.2f} m"
                )
            self._start_torso_xy = torso_xy.clone()
            self._worst_drift.zero_()
            self._descended_latch.zero_()
        if self.task == "recover":
            self._recover_start_xy = torso_xy.clone()
        if self.task == "walk":
            self._start_torso_xy = torso_xy.clone()
            self._start_yaw = self._torso_yaw()
            self._heading_int = torch.zeros_like(self._start_yaw)
            self._walk_v_avg = torch.zeros(self.num_envs, 2, device=self.device)
            # Per-foot contact share, EMA over ~1 s. Starts balanced so a
            # fresh episode pays no asymmetry toll before it has stepped.
            self._foot_ema = torch.full((self.num_envs, 2), 0.5, device=self.device)
            if self._wp_idx is not None:
                self._wp_idx.zero_()
            if self._wp_done is not None:
                self._wp_done.zero_()
            self._reset_course_state(torch.ones(self.num_envs, dtype=torch.bool, device=self.device))
            self._scan_src_bias = None
            self._sample_walk_commands(
                torch.ones(self.num_envs, dtype=torch.bool, device=self.device)
            )
        self._last_obs = self._observation()
        return self._last_obs

    def _compute_downhill(self) -> torch.Tensor:
        """Unit downhill vector at the slope site, from a patch-scale probe.

        The probe spans +-1.5 m. A +-0.5 m probe lives inside a single DTM
        pixel, where bilinear interpolation can point anywhere -- measured on
        the 22.7 degree site, it returned a direction 52 degrees off the fall
        line. At 3 m the probe reads the same plane the slope survey fitted.
        """
        # _sample_patch works in env-local coordinates: the DTM patch is
        # already re-centred on the site, so the probe straddles the local
        # origin. Probing at absolute site coordinates lands off the patch
        # and clamps at its border, which reads as zero gradient.
        probe = 1.5
        xs = torch.tensor([-probe, probe, 0.0, 0.0], device=self.device)
        ys = torch.tensor([0.0, 0.0, -probe, probe], device=self.device)
        z = self._sample_patch(xs, ys)
        gradient = torch.stack(
            [(z[1] - z[0]) / (2 * probe), (z[3] - z[2]) / (2 * probe)]
        )
        norm = torch.linalg.norm(gradient)
        if float(norm) < 1e-6:
            raise ValueError(
                "slope task on a site with no measurable gradient -- check "
                "--site-xy against the slope survey"
            )
        return -gradient / norm

    def _nonfoot_clearance(self) -> torch.Tensor:
        """Height of the lowest non-foot link above the local surface [m].

        This is the contact test the task actually cares about: a robot
        standing on its soles keeps every other link clear of the ground,
        while one that has gone down rests on a shin, a hip or the torso. It
        needs no notion of a correct pose, so an unusual but recovered
        posture is not penalised.
        """
        z = self.body_q_t[self.nonfoot_ids_t, 2]
        xy = self.body_q_t[self.nonfoot_ids_t, 0:2]
        env_of_body = self.nonfoot_env_t
        surface = self._sample_patch(
            xy[:, 0] - self.offsets_t[env_of_body, 0],
            xy[:, 1] - self.offsets_t[env_of_body, 1],
        ) + SOIL_SURFACE_OFFSET_M
        clearance = (z - surface).view(self.num_envs, -1)
        return clearance.min(dim=1).values

    def _walk_in_env(self, env: int) -> bool:
        """Whether this env's next episode starts upstream, walking in."""
        if self.start_mode == "walk_in":
            return True
        if self.start_mode == "mixed":
            return env % 2 == 1
        return False

    def _place_fallen(
        self, env, jq, jqd, particles, pvel, grads, strain, jp, stress, xform,
        refs=None,
    ) -> None:
        """Undisturbed soil and a robot lying on it, from the harvested set.

        The soil is re-seated the same way the walk-in start does it: the
        snapshot's reference positions are the bed before anything touched
        it, re-heighted onto the terrain under the site. The robot pose
        comes from one settled fall, with the root placed so the torso
        starts ``--recover-lift-m`` clear of that surface.

        A share of the episodes (``--recover-stand-frac``) start from the
        STAND pose instead, upright: the supervisor switches this mode in
        from STAND, and a policy trained only on the floor has never seen
        the state it is handed.
        """
        ox, oy = self.offsets[env]
        n = self.particles_per_env
        sl = slice(env * n, (env + 1) * n)
        block = self._pristine_particles[sl].copy()
        block[:, 2] = (
            MARS.sample_height_numpy(
                self.height_full,
                self.tdx,
                self.tdy,
                block[:, 0] - ox + self.site_xy[0],
                block[:, 1] - oy + self.site_xy[1],
            )
            + self.rest_z_np
        )
        particles[sl] = block
        if refs is not None:
            refs[sl] = block
        pvel[sl] = self._fresh_qd
        grads[sl] = self._fresh_zero_mat
        strain[sl] = self._fresh_mat
        jp[sl] = self._fresh_jp
        stress[sl] = self._fresh_zero_mat
        xform[sl] = self._fresh_mat

        surface = MARS.sample_height_numpy(
            self.height_full,
            self.tdx,
            self.tdy,
            np.array([self.site_xy[0]]),
            np.array([self.site_xy[1]]),
        )[0] + SOIL_SURFACE_OFFSET_M
        base = env * self.jq_per_env
        forced = int(getattr(self.args, "recover_state_index", -1))
        stand_frac = float(getattr(self.args, "recover_stand_frac", 0.0))
        upright = (
            forced < 0
            and self._stand_joints is not None
            and float(np.random.random()) < stand_frac
        )
        self._start_down_np[env] = not upright
        self._start_mirrored_np[env] = False
        if upright:
            pose = self._stand_joints[
                int(np.random.randint(len(self._stand_joints)))
            ]
            jq[base : base + self.jq_per_env] = self._standing_jq
            jq[base + 7 :][: len(pose)] = pose
            jq[base + 2] = surface + STANDING_ROOT_HEIGHT_M
        else:
            pick = (
                forced % len(self._fallen["jq"])
                if forced >= 0
                else int(np.random.randint(len(self._fallen["jq"])))
            )
            state = self._fallen["jq"][pick]
            mirror_share = float(getattr(self.args, "recover_mirror_states", 0.0))
            # The draw happens only when the option is on, so the default
            # random stream -- and with it every earlier run -- is unchanged.
            if mirror_share > 0.0 and float(np.random.random()) < mirror_share:
                state = self._mirrored_fallen_jq(state)
                self._start_mirrored_np[env] = True
            jq[base : base + self.jq_per_env] = state
            jq[base + 2] = (
                surface
                + float(self.args.recover_lift_m)
                + float(self._fallen["root_minus_torso_z"][pick])
            )
        jq[base + 0] = ox
        jq[base + 1] = oy
        # The harvested velocity is the residual of a settled fall, but it
        # was settled against sand that had already yielded under the body.
        # Released on a pristine bed it only adds a kick, so the episode
        # starts from rest in that pose.
        jqd[env * self.jqd_per_env : (env + 1) * self.jqd_per_env] = 0.0

    def _mirrored_fallen_jq(self, state: np.ndarray) -> np.ndarray:
        """Left-right mirror of one fallen pose (``--recover-mirror-states``).

        The harvested set is whatever the walker happened to fall into: 5 left
        and 4 right side falls, and a kip-up that always rolls over the left
        side. The mirrored set is the same 37 bodies reflected about the
        sagittal plane, which is what tells a policy that gets up apart from
        one that gets up *leftwards*. The bed is not mirrored with it, so the
        mirrored state is a new state on the same sand, not a replay.

        Args:
            state: Root position [m], root quaternion (XYZW) and joint
                positions [rad] in Newton joint order, shape [26].

        Returns:
            The mirrored coordinates, same shape.
        """
        if self._h1_symmetry is None:
            self._h1_symmetry = load_by_path("h1_symmetry", "h1_symmetry.py")
        return self._h1_symmetry.mirror_root_joint_q(
            state,
            self.policy_to_newton.cpu().numpy(),
            self.default_pos_policy.reshape(-1).cpu().numpy(),
        )

    def _place_walk_in(
        self, env, jq, jqd, particles, pvel, grads, strain, jp, stress, xform,
        refs=None,
    ) -> None:
        """Undisturbed soil and a standing robot upstream of the pocket.

        The snapshot's *reference* particle positions are the soil before the
        foot dug into it, so they double as the pristine bed. The robot starts
        ``approach_m`` behind the pocket in the nominal standing pose and
        walks in under its own policy.
        """
        ox, oy = self.offsets[env]
        pocket_x = ox + self.args.pocket_dx
        pocket_y = oy + self.args.pocket_dy
        n = self.particles_per_env
        sl = slice(env * n, (env + 1) * n)
        # Seat the soil window on the robot's start position. Leaving it at
        # the snapshot site means the recycler has to wrap half the window in
        # a single frame once stepping begins, and the re-seated particles
        # land inside the robot's feet -- the contact impulse from that is
        # what was breaking the solve.
        block = self._pristine_particles[sl].copy()
        block[:, 0] += (pocket_x - self.approach_m) - (ox + self.args.pocket_dx)
        # Re-seat the heights: the block moved across sloped terrain, so its
        # original z values would leave particles buried or floating.
        block[:, 2] = (
            MARS.sample_height_numpy(
                self.height_full,
                self.tdx,
                self.tdy,
                block[:, 0] - ox + self.site_xy[0],
                block[:, 1] - oy + self.site_xy[1],
            )
            + self.rest_z_np
        )
        particles[sl] = block
        if refs is not None:
            refs[sl] = block
        pvel[sl] = self._fresh_qd
        grads[sl] = self._fresh_zero_mat
        strain[sl] = self._fresh_mat
        jp[sl] = self._fresh_jp
        stress[sl] = self._fresh_zero_mat
        xform[sl] = self._fresh_mat

        surface = MARS.sample_height_numpy(
            self.height_full,
            self.tdx,
            self.tdy,
            np.array([pocket_x - self.approach_m - ox + self.site_xy[0]]),
            np.array([pocket_y - oy + self.site_xy[1]]),
        )[0] + SOIL_SURFACE_OFFSET_M
        base = env * self.jq_per_env
        jq[base : base + self.jq_per_env] = self._standing_jq
        jq[base + 0] = pocket_x - self.approach_m
        jq[base + 1] = pocket_y
        jq[base + 2] = surface + STANDING_ROOT_HEIGHT_M
        if self.task == "walk":
            # The command is "forward", so the heading decides where the
            # robot walks. On a cropped DTM the flat ground is not always in
            # the +x direction from the flattest site, and the terrain patch
            # ends 3 m from the origin.
            # Start-heading jitter: the course starts downhill, but the robot
            # need not face it exactly (S4: +-15 deg).
            yaw_jit = float(getattr(self.args, "walk_yaw_jitter_deg", 0.0) or 0.0)
            half_yaw = 0.5 * math.radians(self.args.walk_yaw_deg + np.random.uniform(-yaw_jit, yaw_jit))
            jq[base + 3 : base + 7] = [0.0, 0.0, math.sin(half_yaw), math.cos(half_yaw)]
        jqd[env * self.jqd_per_env : (env + 1) * self.jqd_per_env] = 0.0

    def _soil_top_under_feet(self) -> torch.Tensor:
        """Height of the material surface directly under each foot [m].

        Shape ``[num_envs, 2]``, ordered as :attr:`foot_ids_t`.

        Burial has to be read against the ground the foot is standing on, and
        a percentile over a two-metre window is not that. The site falls 620 mm
        across that window, so the percentile returns the height of the uphill
        edge; subtracting a downhill foot from it reports the slope as burial.
        That is where the snapshot's advertised 220 mm came from -- measured
        against the particles the foot is actually in, it is 12 mm.

        The analytic surface is no substitute either: the settled bed is
        thinner than its spawn depth wherever material has run downhill, by
        about 110 mm at the trapped foot. Only the particles say where the
        surface is, so this reads them, and falls back to the analytic height
        for a foot with no material beneath it at all.
        """
        cur = wp.to_torch(self.state_0.particle_q)
        n = self.particles_per_env
        out = torch.zeros(self.num_envs, 2, device=self.device)
        for env in range(self.num_envs):
            block = cur[env * n : (env + 1) * n]
            for slot in range(2):
                foot = self.body_q_t[self.foot_ids_t[env, slot]]
                near = (
                    (torch.abs(block[:, 0] - foot[0]) < FOOT_HALF_LENGTH_M)
                    & (torch.abs(block[:, 1] - foot[1]) < FOOT_HALF_WIDTH_M)
                )
                if bool(near.any()):
                    out[env, slot] = torch.quantile(block[near, 2], 0.95)
                else:
                    out[env, slot] = self._sample_patch(
                        foot[0:1] - self.offsets_t[env, 0],
                        foot[1:2] - self.offsets_t[env, 1],
                    ).squeeze() + SOIL_SURFACE_OFFSET_M
        return out

    def _overburden_fraction(self) -> torch.Tensor:
        """Fraction of the material under each foot that lies above it.

        Shape ``[num_envs, 2]``. This is what has to be pushed aside to lift
        the foot, so it is the measure that says whether a foot is buried
        rather than merely resting on soft ground. A foot standing on the
        surface reads near zero; the snapshot currently reads 0.06.
        """
        cur = wp.to_torch(self.state_0.particle_q)
        n = self.particles_per_env
        out = torch.zeros(self.num_envs, 2, device=self.device)
        for env in range(self.num_envs):
            block = cur[env * n : (env + 1) * n]
            for slot in range(2):
                foot = self.body_q_t[self.foot_ids_t[env, slot]]
                near = (
                    (torch.abs(block[:, 0] - foot[0]) < FOOT_HALF_LENGTH_M)
                    & (torch.abs(block[:, 1] - foot[1]) < FOOT_HALF_WIDTH_M)
                )
                total = int(near.sum())
                if total:
                    out[env, slot] = (block[near, 2] > foot[2]).sum() / total
        return out

    def _soil_top_per_env(self) -> torch.Tensor:
        """95th-percentile sand-surface height over the robot-centred 2x2 m
        window [m].

        22 takes the p95 of the moving soil window's particles; that window is
        centred on the root, so its p95 follows the local terrain as the robot
        walks. A static particle percentile would not, and on this sloped site
        it misclassifies downhill walking as falling. The undisturbed surface
        (DTM patch + soil depth) sampled over the same window reproduces the
        moving percentile: the feet disturb <5 % of the window area, which a
        95th percentile ignores.
        """
        jq = self.joint_q_t.view(self.num_envs, self.jq_per_env)
        root_xy = jq[:, 0:2]
        x_loc = root_xy[:, 0:1] + self.win_x - self.offsets_t[:, 0:1]
        y_loc = root_xy[:, 1:2] + self.win_y - self.offsets_t[:, 1:2]
        surface = self._sample_patch(x_loc, y_loc) + SOIL_SURFACE_OFFSET_M
        # 22's percentile runs over the full particle VOLUME (12 spawn layers
        # below the surface), not the surface alone; reproduce that mixture.
        z = surface.unsqueeze(-1) - SOIL_SURFACE_OFFSET_M + self.layer_offsets
        raw = torch.quantile(z.reshape(self.num_envs, -1), 0.95, dim=1)
        # Level-match to the settled snapshot's particle p95 at reset: the
        # analytic undisturbed model sits ~40 mm above the settled particles.
        if self._soiltop_bias is None:
            self._soiltop_bias = raw - self._snap_soil_p95
        return raw - self._soiltop_bias

    def _speed_rating_info(self) -> dict[str, torch.Tensor]:
        """Per-env speed-rating diagnostics at the end of the frame.

        A motor can be driven past its rated speed by an outside load (a limb
        swinging down, a landing), so speed above the rating is reported, not
        gated. What the DC-motor clamp must guarantee is that no joint is
        *driven* past it: above the rating the actuator torque may only brake.

        Returns:
            ``joint_speed_over_rating`` -- largest |qd| / rating over the joints,
            and ``joint_driven_over_rating`` -- number of joints above their
            rating with torque along the motion; empty without the ratings.
        """
        if self._speed_rating_t is None:
            return {}
        qd = self.joint_qd_t.view(self.num_envs, self.jqd_per_env)[:, 6:]
        torque = wp.to_torch(self.control.joint_f).view(self.num_envs, self.jqd_per_env)[:, 6:]
        over = qd.abs() > self._speed_rating_t
        return {
            "joint_speed_over_rating": (qd.abs() / self._speed_rating_t).max(dim=1).values,
            "joint_driven_over_rating": (over & (torque * qd > 0.0)).sum(dim=1).float(),
        }

    def _randomize_soil(self, envs, young_now: np.ndarray, yield_now: np.ndarray) -> None:
        """Redraw the soil of ``envs`` on reset.

        ``--soil-yield-dr``: log-uniform multiplier on the yield pressure.
        ``--soil-mix-dr Y E C``: one uniform t in [0, 1] per env, blending
        linearly from the calibrated bed (yield x1, Young x1, cohesion 0) to
        the firm end (yield xY, Young xE, cohesion C Pa) -- t = 0 is the S1
        sand, t = 1 the S2 "typical soil" condition. Both stack.
        ``--soil-mix-prob P``: instead of uniform t, draw t = 1 with
        probability P and t = 0 otherwise (a two-soil curriculum).

        Writes the restored bed in place (``young_now``/``yield_now``) and the
        recycler's pristine copies, so re-seated sand keeps the episode's
        firmness; the cohesion goes straight to the model array.
        """
        dr = getattr(self.args, "soil_yield_dr", None)
        mix = getattr(self.args, "soil_mix_dr", None)
        prob = getattr(self.args, "soil_mix_prob", None)
        if not dr and not mix:
            return
        n = self.particles_per_env
        p_young = self.pristine_young_wp.numpy()
        p_yield = self.pristine_yield_wp.numpy()
        cohesion = self.model.mpm.yield_stress.numpy()
        for env in envs:
            ys = yg = 1.0
            if dr:
                ys *= math.exp(np.random.uniform(math.log(dr[0]), math.log(dr[1])))
            if mix:
                t = float(np.random.uniform())
                if prob is not None:
                    t = 1.0 if t < prob else 0.0
                ys *= 1.0 + t * (mix[0] - 1.0)
                yg *= 1.0 + t * (mix[1] - 1.0)
                self._soil_mix[env] = t
            sl = slice(env * n, (env + 1) * n)
            young_now[sl] = self._material_young0[sl] * yg
            yield_now[sl] = self._material_yield0[sl] * ys
            p_young[sl] = self._pristine_young_arr[sl] * yg
            p_yield[sl] = self._pristine_yield_arr[sl] * ys
            if mix:
                cohesion[sl] = t * mix[2]
            self._soil_scale[env] = ys
        self.pristine_young_wp.assign(p_young)
        self.pristine_yield_wp.assign(p_yield)
        if mix:
            self.model.mpm.yield_stress.assign(cohesion)

    def _reset_envs(self, mask: torch.Tensor) -> None:
        """Restore the snapshot for the flagged envs only."""
        idx = torch.nonzero(mask).flatten().tolist()
        if not idx:
            return
        jq = self.state_0.joint_q.numpy()
        jqd = self.state_0.joint_qd.numpy()
        particles = self.state_0.particle_q.numpy()
        pvel = self.state_0.particle_qd.numpy()
        refs = self.reference_wp.numpy()
        young_now = self.model.mpm.young_modulus.numpy()
        yield_now = self.model.mpm.yield_pressure.numpy()
        mpm = self.state_0.mpm
        grads = mpm.particle_qd_grad.numpy()
        strain = mpm.particle_elastic_strain.numpy()
        jp = mpm.particle_Jp.numpy()
        stress = mpm.particle_stress.numpy()
        xform = mpm.particle_transform.numpy()
        n = self.particles_per_env
        for env in idx:
            ox, oy = self.offsets[env]
            jq[env * self.jq_per_env : (env + 1) * self.jq_per_env] = self._snap_jq
            jq[env * self.jq_per_env + 0] += ox
            jq[env * self.jq_per_env + 1] += oy
            jqd[env * self.jqd_per_env : (env + 1) * self.jqd_per_env] = self._snap_jqd
            sl = slice(env * n, (env + 1) * n)
            particles[sl] = self._snap_particles_local + np.array([ox, oy, 0.0])
            pvel[sl] = self._snap_particle_qd
            grads[sl] = self._mpm_snap["mpm_qd_grad"]
            strain[sl] = self._mpm_snap["mpm_elastic_strain"]
            jp[sl] = self._mpm_snap["mpm_Jp"]
            stress[sl] = self._mpm_snap["mpm_stress"]
            xform[sl] = self._mpm_snap["mpm_transform"]
            refs[sl] = self._snap_ref_world[sl]
            young_now[sl] = self._material_young0[sl]
            yield_now[sl] = self._material_yield0[sl]
            if self.task == "recover":
                self._place_fallen(env, jq, jqd, particles, pvel, grads,
                                   strain, jp, stress, xform, refs)
            elif self._walk_in_env(env):
                self._place_walk_in(env, jq, jqd, particles, pvel, grads,
                                    strain, jp, stress, xform, refs)
        self._randomize_soil(idx, young_now, yield_now)
        self.state_0.joint_q.assign(jq)
        self.state_0.joint_qd.assign(jqd)
        # The solver alternates between the two state buffers every substep,
        # so restoring only state_0 leaves the old values -- including a NaN
        # from a broken solve -- to come straight back on the next swap. An
        # environment that diverged once could then never recover: it
        # re-diverged every step, which is why a quarter of them were
        # reporting divergence continuously while the same policy run
        # standalone never diverged at all.
        self.state_1.joint_q.assign(jq)
        self.state_1.joint_qd.assign(jqd)
        self.state_0.particle_q.assign(particles)
        self.state_0.particle_qd.assign(pvel)
        self.reference_wp.assign(refs)
        mpm.particle_qd_grad.assign(grads)
        mpm.particle_elastic_strain.assign(strain)
        mpm.particle_Jp.assign(jp)
        mpm.particle_stress.assign(stress)
        mpm.particle_transform.assign(xform)
        self.model.mpm.young_modulus.assign(young_now)
        self.model.mpm.yield_pressure.assign(yield_now)
        newton.eval_fk(
            self.model, self.state_0.joint_q, self.state_0.joint_qd, self.state_0
        )
        # Restoring joint coordinates on the second buffer is not enough: the
        # body transforms derived from them are separate arrays, and nothing
        # was recomputing them, so a NaN body pose survived every reset. That
        # is the state a reset does not touch, and it matches what the logs
        # show -- once an environment diverges, all of them diverge on the
        # first step after every reset, for good, while the soil stays finite.
        newton.eval_fk(
            self.model, self.state_1.joint_q, self.state_1.joint_qd, self.state_1
        )
        self.state_0.clear_forces()
        self.state_1.clear_forces()
        # Restoring an env writes Newton state, but MuJoCo keeps its own
        # acceleration warm start; once that holds a NaN every later solve
        # starts from it -- every world diverging on the first step after
        # every reset, permanently. SolverMuJoCo.reset clears it (with
        # qfrc/xfrc_applied, act, ctrl); flags=0 leaves the restored
        # joint state alone (None would reset it to the model defaults).
        self.robot_solver.reset(self.state_0, world_mask=None, flags=0)
        mask_t = mask.to(self.device)
        self._steps[mask_t] = 0
        self._hold[mask_t] = 0
        self._tilt_run[mask_t] = 0
        self._stand_run[mask_t] = 0
        self._recovered[mask_t] = False
        self._best_rise[mask_t] = 0.0
        self._down_run[mask_t] = 0
        self._refell[mask_t] = False
        self._was_trapped[mask_t] = False
        self._escaped[mask_t] = False
        self._airborne_steps[mask_t] = 0
        self._peak_torso_z[mask_t] = 0.0
        self.last_action[mask_t] = 0.0
        self._prev_action[mask_t] = 0.0
        # Stale pre-reset soil wrenches must not push the restored pose.
        sand_t = wp.to_torch(self.body_sand_forces)
        bodies_per_env = sand_t.shape[0] // self.num_envs
        for env in idx:
            sand_t[env * bodies_per_env : (env + 1) * bodies_per_env] = 0.0
        self._reset_collider_history(idx)
        self._prev_exit[mask_t] = self._exit_distances()[mask_t]
        self._best_exit[mask_t] = self._prev_exit[mask_t]
        feet_now = self.body_q_t[self.foot_ids_t.flatten(), 2].view(self.num_envs, 2)
        self._prev_burial[mask_t] = torch.clamp(
            self._soil_top_under_feet()[:, self.trapped_index]
            - feet_now[:, self.trapped_index],
            min=0.0,
        )[mask_t]
        if self.task.startswith("slope") and self._start_torso_xy is not None:
            torso_now = self.body_q_t[self.torso_ids_t, 0:2]
            self._start_torso_xy[mask_t] = torso_now[mask_t]
            self._worst_drift[mask_t] = 0.0
            self._descended_latch[mask_t] = False
        if self.task == "recover":
            self._recover_start_xy[mask_t] = self.body_q_t[self.torso_ids_t, 0:2][mask_t]
        if self.task == "walk" and self._start_torso_xy is not None:
            torso_now = self.body_q_t[self.torso_ids_t, 0:2]
            self._start_torso_xy[mask_t] = torso_now[mask_t]
            self._start_yaw[mask_t] = self._torso_yaw()[mask_t]
            if self._heading_int is not None:
                self._heading_int[mask_t] = 0.0
            if self._walk_v_avg is not None:
                self._walk_v_avg[mask_t] = 0.0
            if self._foot_ema is not None:
                self._foot_ema[mask_t] = 0.5
            if self._wp_idx is not None:
                self._wp_idx[mask_t] = 0
            if self._wp_done is not None:
                self._wp_done[mask_t] = False
            self._reset_course_state(mask_t)
            self._sample_walk_commands(mask_t)

    def _reset_course_state(self, mask_t) -> None:
        """Clear dwell timers and redraw the cruise speed for the reset envs."""
        self._dwell_left[mask_t] = -1.0
        self._dwelling[mask_t] = False
        self._dwell_drift[mask_t] = 0.0
        self._hold_steps[mask_t] = 0
        self._goal_miss[mask_t] = 0.0
        self._cross_track[mask_t] = 0.0
        self._anchor_set[mask_t] = False
        n = int(mask_t.sum())
        if n == 0:
            return
        rng = getattr(self.args, "waypoint_speed_range", None)
        if rng:
            self._wp_cruise[mask_t] = torch.empty(n, device=self.device).uniform_(float(rng[0]), float(rng[1]))
        for i, (lo, hi) in self._wp_dwell.items():
            self._dwell_sec_env[i][mask_t] = torch.empty(n, device=self.device).uniform_(lo, hi)
        if self._dwell_pick:
            choice = torch.randint(len(self._dwell_pick), (n,), device=self.device)
            for j, i in enumerate(self._dwell_pick):
                sec = self._dwell_sec_env[i][mask_t]
                self._dwell_sec_env[i][mask_t] = torch.where(choice == j, sec, torch.zeros_like(sec))
        jit = getattr(self.args, "waypoint_jitter_m", None)
        rot = float(getattr(self.args, "waypoint_rotate_deg", 0.0) or 0.0)
        zz = float(getattr(self.args, "waypoint_zigzag_m", 0.0) or 0.0)
        if (jit or rot > 0.0 or zz > 0.0) and self._wp_env is not None:
            base = self._waypoints.unsqueeze(0).repeat(n, 1, 1)
            n_wp = base.shape[1]
            if zz > 0.0 and n_wp >= 3:
                # Bend the course into a V (apex at the middle waypoint) or,
                # with five or more points, a W (alternating sides): lateral
                # offsets of 0.5-1x the amplitude, random side, perpendicular
                # to the start->goal axis. Waypoints stop being collinear, so
                # the policy has to turn on the slope, not just hold a bearing.
                axis = base[:, -1] - base[:, 0]
                axis = axis / (torch.linalg.norm(axis, dim=1, keepdim=True) + 1e-6)
                perp = torch.stack([-axis[:, 1], axis[:, 0]], dim=1)
                amp = (0.5 + 0.5 * torch.rand(n, device=self.device)) * zz
                side = torch.where(torch.rand(n, device=self.device) < 0.5, -1.0, 1.0)
                w_mode = (torch.rand(n, device=self.device) < 0.5) & (n_wp >= 5)
                k = torch.arange(n_wp, device=self.device)
                inner = (k > 0) & (k < n_wp - 1)
                # W legs are one spacing long, so damp the W offsets to keep
                # its corners near 60 deg.
                w_pat = torch.where(inner, 0.6 * (-1.0) ** (k - 1).float(), 0.0)
                # V: offsets ramp linearly to the middle waypoint, so both legs
                # are straight and the whole course bends once (moving only
                # the middle point made a spike on a straight line instead).
                # Doubled so the apex turns 25-48 deg on a 13.5 m course;
                # checked on gusev_highland to stay within 17-28.6 deg slope.
                mid = 0.5 * (n_wp - 1)
                v_pat = 2.0 * (1.0 - (k.float() - mid).abs() / mid)
                pat = torch.where(w_mode.view(n, 1), w_pat.view(1, -1), v_pat.view(1, -1))
                # S-curve: one sinusoidal bend each way (sin(2*pi*k/(n-1)) is
                # exactly 0,+1,0,-1,0 on five points; more points only
                # smooth it). The middle waypoint stays on the axis.
                # One draw picks the course family so the modes are mutually
                # exclusive with exactly the requested shares: straight with
                # --waypoint-straight-prob, S with --waypoint-curve-prob, and
                # V/W (50:50) with the remainder.
                p_straight = float(self.args.waypoint_straight_prob)
                p_curve = float(self.args.waypoint_curve_prob)
                u = torch.rand(n, device=self.device)
                straight = u < p_straight
                s_mode = (u >= p_straight) & (u < p_straight + p_curve)
                shape = getattr(self.args, "waypoint_shape", "mix")
                if shape != "mix":  # fixed family (demo / per-shape eval)
                    # "straight,S,V,W" assigns env e the family e % 4, so one
                    # vectorized eval covers every family in equal numbers.
                    names = shape.split(",")
                    env_ids = mask_t.nonzero().flatten()
                    fam = [names[int(e) % len(names)] for e in env_ids]
                    straight = torch.tensor([f == "straight" for f in fam], device=self.device)
                    s_mode = torch.tensor([f == "S" for f in fam], device=self.device)
                    w_mode = torch.tensor([f == "W" for f in fam], device=self.device)
                    pat = torch.where(w_mode.view(n, 1), w_pat.view(1, -1), v_pat.view(1, -1))
                s_pat = torch.sin(2.0 * math.pi * k.float() / max(n_wp - 1, 1)) * inner.float()
                pat = torch.where(s_mode.view(n, 1), s_pat.view(1, -1), pat)
                pat = torch.where(straight.view(n, 1), torch.zeros_like(pat), pat)
                base = base + (side * amp).view(n, 1, 1) * pat.unsqueeze(-1) * perp.view(n, 1, 2)
            if rot > 0.0:
                # Rotate the whole course about the first waypoint by a random
                # heading, so the policy sees diagonal descents (traversing the
                # slope) as well as straight ones.
                ang = (torch.rand(n, device=self.device) * 2.0 - 1.0) * math.radians(rot)
                c, s = torch.cos(ang).view(n, 1), torch.sin(ang).view(n, 1)
                rel = base - base[:, :1]
                base = base[:, :1] + torch.stack([c * rel[..., 0] - s * rel[..., 1], s * rel[..., 0] + c * rel[..., 1]], dim=-1)
            if jit:
                # In the course frame (lateral, along the start->goal axis), so
                # the spread means the same at any site heading or rotation;
                # in world x/y it depended on which way the course pointed.
                amp = torch.tensor([float(jit[0]), float(jit[1])], device=self.device)
                noise = (torch.rand(n, base.shape[1], 2, device=self.device) * 2.0 - 1.0) * amp
                noise[:, 0] = 0.0  # the first waypoint is where the robot stands
                ax = base[:, -1] - base[:, 0]
                ax = ax / (torch.linalg.norm(ax, dim=1, keepdim=True) + 1e-6)
                pp = torch.stack([-ax[:, 1], ax[:, 0]], dim=1)
                base = base + noise[..., :1] * pp.unsqueeze(1) + noise[..., 1:] * ax.unsqueeze(1)
            self._wp_env[mask_t] = base

    def _sample_walk_commands(self, mask_t) -> None:
        """Fill self.command for the reset envs. In omni mode each episode
        draws its own forward speed, lateral speed and yaw rate, so the policy
        learns to TRACK a velocity command rather than only walk straight --
        the lateral channel that used to read as uncommanded crabbing becomes
        a commanded strafe and yaw becomes a commanded turn. Half the envs
        keep a pure-forward command so straight walking stays well sampled.
        In hold mode the command stays the fixed [command_x, 0, 0]."""
        self._sample_cmd_gate(mask_t)
        self._resample_scan_dropout(mask_t)
        if not self._omni:
            return
        n = int(mask_t.sum())
        if n == 0:
            return
        dev = self.device
        vx = torch.empty(n, device=dev).uniform_(
            self.args.walk_cmd_vx_min, self.args.walk_cmd_vx_max
        )
        vy = torch.empty(n, device=dev).uniform_(
            -self.args.walk_cmd_vy_max, self.args.walk_cmd_vy_max
        )
        yaw = torch.empty(n, device=dev).uniform_(
            -self.args.walk_cmd_yaw_max, self.args.walk_cmd_yaw_max
        )
        straight = torch.rand(n, device=dev) < 0.5
        vy = torch.where(straight, torch.zeros_like(vy), vy)
        yaw = torch.where(straight, torch.zeros_like(yaw), yaw)
        idx = torch.nonzero(mask_t, as_tuple=False).flatten()
        self.command[idx] = torch.stack([vx, vy, yaw], dim=1)

    def _resample_scan_dropout(self, mask_t) -> None:
        p_drop = float(getattr(self.args, "scan_dropout", 0.0))
        if p_drop <= 0.0 or self._scan_drop_mask is None:
            return
        idx = torch.nonzero(mask_t, as_tuple=False).flatten()
        if len(idx) == 0:
            return
        nx, ny = 17, 11  # scan grid, index = iy * 17 + ix
        if getattr(self.args, "scan_dropout_mode", "cell") == "block":
            m = torch.zeros((len(idx), ny, nx), dtype=torch.bool, device=self.device)
            area = p_drop * nx * ny
            for k in range(len(idx)):
                w = int(torch.randint(max(1, int(area // ny)), nx + 1, (1,)).item())
                h = max(1, min(ny, int(round(area / w))))
                x0 = int(torch.randint(0, nx - w + 1, (1,)).item())
                y0 = int(torch.randint(0, ny - h + 1, (1,)).item())
                m[k, y0:y0 + h, x0:x0 + w] = True
            self._scan_drop_mask[idx] = m.view(len(idx), nx * ny)
        else:
            self._scan_drop_mask[idx] = torch.rand((len(idx), nx * ny), device=self.device) < p_drop

    def _sample_cmd_gate(self, mask_t) -> None:
        frac = float(getattr(self.args, "walk_stop_frac", 0.0))
        if frac <= 0.0 or self.task != "walk":
            return
        idx = torch.nonzero(mask_t, as_tuple=False).flatten()
        if len(idx) == 0:
            return
        self._cmd_gate[idx] = (torch.rand(len(idx), device=self.device) >= frac).float()

    def _mpm_substeps(self) -> int:
        """MPM steps per control frame: --mpm-substeps, else the module constant."""
        value = getattr(self.args, "mpm_substeps", None)
        return int(value) if value is not None else int(MPM_SUBSTEPS)

    def _particle_damping(self) -> float:
        value = getattr(self.args, "particle_damping", None)
        return float(value) if value is not None else float(PARTICLE_DAMPING)

    def _reset_collider_history(self, envs=None) -> None:
        """Tell the soil solver the colliders did not move into the reset pose.

        'private' overwrites the solver's remembered pose for the reset envs
        (the original method). 'public' calls the solver's own reset with
        BODY_Q, which refreshes the remembered pose from the state and clears
        the warm starts -- for every env, since a masked reset is not
        possible on a shared multi-world grid.
        """
        if getattr(self.args, "mpm_reset", "private") == "public":
            self.mpm_solver.reset(self.state_0, flags=newton.StateFlags.BODY_Q)
        else:
            self._sync_collider_history(envs)

    def _sync_collider_history(self, envs=None) -> None:
        """Tell the MPM solver the colliders did not move into this pose.

        The solver derives collider velocities by finite difference against
        the pose it saw last (``collider_velocity_mode = "backward"``), and
        that pose is set at ``setup_collider`` -- the builder's pose, root at
        z = 1.06 m -- and after every step. A reset teleports the robot: on
        the highland slope the first episode's first substep therefore sweeps
        the limb colliders 37 m up through the bed at thousands of m/s and
        flings ~1,800 particles from under the feet into the air (they rain
        down for the rest of the episode); a mid-run reset sweeps them back
        from wherever the episode ended and scatters ~1,400 particles at
        the start. Flat sites were spared only because the sweep there was
        short and downward. Overwrite the remembered pose with the current
        one for the reset envs, so the first substep sees colliders at rest.
        Static colliders (body index -1) keep their remembered pose.
        """
        data = getattr(self.mpm_solver, "_last_step_data", None)
        if data is None or data.body_q_prev is None:
            return
        index = self.mpm_solver.collider_body_index.numpy()
        prev = data.body_q_prev.numpy()
        body_q = self.state_0.body_q.numpy()
        body_count = self.model.body_count
        bodies_per_env = body_count // self.num_envs
        if prev.shape[0] == body_count:
            # Newton >= 1.5 keeps the remembered pose per BODY (it clones
            # the body_q handed to setup_collider), while collider_body_index
            # is per collider. The guard below, written for the older
            # per-collider layout, never passed on 1.6, so this whole method
            # was dead and every reset still swept the colliders -- measured
            # as 3,000-6,500 particles at the speed cap on the first step of
            # every recover episode, and the slope task's "first-episode
            # kick" that TEAM_GUIDE lists as unresolved.
            rows = np.ones(body_count, dtype=bool)
            if envs is not None:
                rows = np.isin(
                    np.arange(body_count) // bodies_per_env, np.asarray(list(envs))
                )
            prev[rows] = body_q[rows]
        elif prev.shape[0] == index.shape[0]:
            rows = index >= 0
            if envs is not None:
                rows &= np.isin(index // bodies_per_env, np.asarray(list(envs)))
            prev[rows] = body_q[index[rows]]
        else:
            return
        data.body_q_prev.assign(prev)

    # ------------------------------------------------------------------
    def _exit_distances(self) -> torch.Tensor:
        torso_xy = self.body_q_t[self.torso_ids_t, :2]
        return torch.linalg.norm(torso_xy - self.pocket_xy, dim=1)

    def _torso_yaw(self) -> torch.Tensor:
        """Torso heading about world z [rad], one per env."""
        torso = self.body_q_t[self.torso_ids_t]
        x, y, z, w = torso[:, 3], torso[:, 4], torso[:, 5], torso[:, 6]
        return torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y.square() + z.square()))

    def _observation(self) -> torch.Tensor:
        if (
            self.task == "walk"
            and self._cmd_mode == "waypoint"
            and self._waypoints is not None
        ):
            # Lookahead pure-pursuit path following. Three things the naive
            # "aim at the next unvisited point" version got wrong on a U-turn:
            # (1) once the robot overshot a corner the target sat BEHIND it and
            # it spiralled away; (2) the heading integral wound up while the
            # command sat on the +-1 rad/s clip; (3) a clip far above what the
            # walker can track (~0.3 rad/s) only deepens the overshoot.
            # So: advance when passed OR near, aim at a point `lookahead` ahead
            # along the path, reset the integral on advance, clip to yaw_clip.
            # Site-local frame: waypoints are given relative to --site-xy, and
            # each env's copy of the site sits at its grid offset.
            torso_xy = self.body_q_t[self.torso_ids_t, :2] - self.offsets_t
            n_wp = self._waypoints.shape[0]
            radius = float(self.args.waypoint_radius)
            ar = torch.arange(self.num_envs, device=self.device)
            wps = self._wp_env  # [envs, n_wp, 2], per-env (jittered) course
            cur = wps[ar, self._wp_idx]
            dist = torch.linalg.norm(cur - torso_xy, dim=1)
            nxt = torch.clamp(self._wp_idx + 1, max=n_wp - 1)
            seg = wps[ar, nxt] - cur
            seg_n = seg / (torch.linalg.norm(seg, dim=1, keepdim=True) + 1e-6)
            passed = ((torso_xy - cur) * seg_n).sum(dim=1) > 0.0
            arrived = (dist < radius) | passed
            # Dwell state machine: arrive -> timer starts (anchor = where it
            # stopped) -> command held at zero while the timer runs -> advance.
            dwell_sec = torch.zeros_like(dist)
            for i, sec_env in self._dwell_sec_env.items():
                dwell_sec = torch.where(self._wp_idx == i, sec_env, dwell_sec)
            is_dwell_wp = dwell_sec > 0.0
            start = is_dwell_wp & arrived & (self._dwell_left < 0.0)
            self._dwell_left = torch.where(start, dwell_sec, self._dwell_left)
            self._anchor_set = self._anchor_set & ~start
            self._dwelling = is_dwell_wp & (self._dwell_left > 0.0)
            # The hold is priced from where the robot actually STOPPED, not
            # from the arrival step (it is still at cruise then, and the
            # braking distance is physics, not drift): the anchor latches on
            # the first dwelling step with the root under 0.1 m/s, or 1 s in.
            elapsed = dwell_sec - self._dwell_left
            root_speed = torch.linalg.norm(
                self.joint_qd_t.view(self.num_envs, self.jqd_per_env)[:, 0:2], dim=1
            )
            latch = self._dwelling & ~self._anchor_set & ((root_speed < 0.1) | (elapsed >= 1.0))
            self._dwell_anchor = torch.where(latch.unsqueeze(1), torso_xy, self._dwell_anchor)
            self._anchor_set = self._anchor_set | latch
            self._dwell_left = torch.where(
                self._dwelling, torch.clamp(self._dwell_left - CONTROL_DT, min=0.0), self._dwell_left
            )
            self._dwell_drift = torch.where(
                self._dwelling & self._anchor_set,
                torch.linalg.norm(torso_xy - self._dwell_anchor, dim=1),
                torch.zeros_like(dist),
            )
            # Goal hold timer: counts steps the torso stays within
            # --waypoint-end-on-hold-drift of where it settled at the LAST
            # waypoint; a breach re-anchors and restarts the count.
            held = (self._wp_idx >= n_wp - 1) & self._dwelling & self._anchor_set
            hold_thr = float(getattr(self.args, "waypoint_end_on_hold_drift", 0.3))
            breach = held & (torch.linalg.norm(torso_xy - self._hold_anchor, dim=1) > hold_thr)
            relatch = held & ((self._hold_steps == 0) | breach)
            self._hold_anchor = torch.where(relatch.unsqueeze(1), torso_xy, self._hold_anchor)
            self._hold_steps = torch.where(
                held & ~breach, self._hold_steps + 1, torch.zeros_like(self._hold_steps)
            )
            # A finished dwell advances on its own: pelvis sway can carry the
            # torso back outside the radius on the timer-zero step, and
            # waiting for 'arrived' again would strand the course there.
            # Cross-track distance: how far the torso sits off the leg it is
            # on (previous waypoint -> current target). Pure pursuit only
            # steers through the yaw command; this prices the path itself,
            # so cutting or overshooting a corner costs reward directly.
            prev_wp = wps[ar, torch.clamp(self._wp_idx - 1, min=0)]
            leg = cur - prev_wp
            leg_len2 = (leg * leg).sum(dim=1).clamp(min=1e-6)
            t_on = (((torso_xy - prev_wp) * leg).sum(dim=1) / leg_len2).clamp(0.0, 1.0)
            foot_pt = prev_wp + leg * t_on.unsqueeze(1)
            self._cross_track = torch.where(
                self._wp_idx > 0, torch.linalg.norm(torso_xy - foot_pt, dim=1), torch.zeros_like(dist)
            )
            dwell_done = is_dwell_wp & (self._dwell_left == 0.0)
            advance = (self._wp_idx < n_wp - 1) & torch.where(is_dwell_wp, dwell_done, arrived)
            self._dwell_left = torch.where(advance, torch.full_like(dist, -1.0), self._dwell_left)
            self._anchor_set = self._anchor_set & ~advance
            self._wp_idx = torch.where(advance, self._wp_idx + 1, self._wp_idx)
            if self._heading_int is not None and self._heading_int.shape[0] == advance.shape[0]:
                self._heading_int = torch.where(advance, torch.zeros_like(self._heading_int), self._heading_int)
            # lookahead target: first waypoint from the current one that is at
            # least `lookahead` away (or the last waypoint)
            la = float(self.args.waypoint_lookahead)
            j = self._wp_idx.clone()
            for _ in range(n_wp):
                dj = torch.linalg.norm(wps[ar, j] - torso_xy, dim=1)
                can = (dj < la) & (j < n_wp - 1)
                if not bool(can.any()):
                    break
                j = torch.where(can, j + 1, j)
            target = wps[ar, j]
            dvec = target - torso_xy
            target_yaw = torch.atan2(dvec[:, 1], dvec[:, 0])
            err = (
                torch.remainder(target_yaw - self._torso_yaw() + torch.pi, 2.0 * torch.pi)
                - torch.pi
            )
            if self._heading_int is None or self._heading_int.shape[0] != err.shape[0]:
                self._heading_int = torch.zeros_like(err)
            self._heading_int = torch.clamp(
                self._heading_int + err * CONTROL_DT, -2.0, 2.0
            )
            yaw_clip = float(self.args.waypoint_yaw_clip)
            self.command[:, 1] = 0.0
            self.command[:, 2] = torch.clamp(
                self.args.heading_gain * err + self.args.heading_ki * self._heading_int,
                -yaw_clip,
                yaw_clip,
            )
            # cruise, and ramp to a stop approaching the LAST waypoint
            cruise = self._wp_cruise
            dist_last = torch.linalg.norm(wps[:, -1] - torso_xy, dim=1)
            is_last = self._wp_idx >= (n_wp - 1)
            # Standing still on the last leg outside the goal radius -- short
            # of it, or past it after the latch zeroed the command -- is the
            # one way to end a run without ever holding at the goal, and
            # nothing else prices it: the dwell cost only runs once a hold
            # has started inside the radius. Metres outside, per step.
            # Any speed: priced only while standing, the policy learned to keep
            # walking past the goal instead (stage 5: 11/40 left the patch).
            self._goal_miss = torch.where(
                is_last & (dist_last > radius),
                dist_last - radius,
                torch.zeros_like(dist_last),
            )
            # Latch the goal: once the last waypoint is reached, hold zero
            # forward and zero yaw for the rest of the episode. Without the
            # latch the unstable stop drifted the robot past the point, the
            # cruise snapped back on, and it chased a goal now behind it.
            # Arrival at the LAST waypoint: within the radius OR having passed it
            # along the final segment's direction. The last point has no "next"
            # segment, so without this the goal could only be hit by the strict
            # radius test; a lateral miss > radius (pelvis swings +-0.3 m per
            # stride) then never latched and the robot walked on past the goal.
            fin_seg = wps[:, -1] - wps[:, max(n_wp - 2, 0)]
            fin_n = fin_seg / (torch.linalg.norm(fin_seg, dim=1, keepdim=True) + 1e-6)
            passed_last = ((torso_xy - wps[:, -1]) * fin_n).sum(dim=1) > 0.0
            self._wp_done = self._wp_done | (is_last & ((dist_last < radius) | passed_last))
            span = max(float(self.args.waypoint_brake_radius) - radius, 1e-3)
            ramp = torch.clamp((dist_last - radius) / span, 0.0, 1.0)
            # Approaching a dwell waypoint the command ramps down the same way
            # it does for the goal, so the stop is announced through the
            # command the policy observes instead of arriving as a step
            # change; a 0.1 m/s creep floor keeps it from stalling just
            # outside the radius.
            ramp_dwell = torch.clamp((dist - radius) / span, 0.0, 1.0)
            creep = torch.minimum(cruise, torch.full_like(cruise, float(self.args.waypoint_creep)))
            vx_dwell = torch.maximum(cruise * ramp_dwell, creep)
            vx_goal = torch.maximum(cruise * ramp, creep) if self.args.waypoint_creep_goal else cruise * ramp
            vx = torch.where(is_last, vx_goal, torch.where(is_dwell_wp, vx_dwell, cruise))
            stop = self._wp_done | self._dwelling
            self.command[:, 0] = torch.where(stop, torch.zeros_like(vx), vx)
            self.command[:, 2] = torch.where(self._dwelling, torch.zeros_like(vx), self.command[:, 2])
            self.command[:, 2] = torch.where(
                self._wp_done, torch.zeros_like(self.command[:, 2]), self.command[:, 2]
            )
        if (
            self.task == "walk"
            and self._start_yaw is not None
            and self.args.heading_hold
            and self._cmd_mode == "hold"
        ):
            # The walker was trained with a heading command: its yaw-rate
            # channel carried k * (target heading - heading), clipped to
            # +-1 rad/s (IsaacLab heading_control_stiffness 0.5). Fed the
            # same signal here -- an IMU yaw is available on the real robot,
            # so this is not privileged -- it corrects a drift it could not
            # see before. Without it the only handle on heading was a
            # yaw-rate penalty, and every round ended 12-45 deg off.
            err = torch.remainder(self._start_yaw - self._torso_yaw() + torch.pi, 2.0 * torch.pi) - torch.pi
            # A proportional heading controller on sand leaves an offset --
            # the bed pushes the robot round at a fairly steady rate and P
            # alone only balances it at a nonzero error (10-12 deg at the
            # end of an 8 s walk). An integral term, still driven by the
            # IMU yaw, removes that offset; it is reset with the episode.
            if self._heading_int is None or self._heading_int.shape[0] != err.shape[0]:
                self._heading_int = torch.zeros_like(err)
            self._heading_int = torch.clamp(
                self._heading_int + err * CONTROL_DT, -2.0, 2.0
            )
            self.command[:, 2] = torch.clamp(
                self.args.heading_gain * err + self.args.heading_ki * self._heading_int,
                -1.0,
                1.0,
            )
            # Stop segments: the whole command goes to zero (the supervisor's
            # STAND state hands the policy exactly this observation).
            self.command[:, 0] = float(self.args.command_x) * self._cmd_gate
            self.command[:, 2] = self.command[:, 2] * self._cmd_gate
        jq = self.joint_q_t.view(self.num_envs, self.jq_per_env)
        jqd = self.joint_qd_t.view(self.num_envs, self.jqd_per_env)
        root_q = jq[:, 3:7]
        lin = MARS.quaternion_rotate_inverse(root_q, jqd[:, :3])
        ang = MARS.quaternion_rotate_inverse(root_q, jqd[:, 3:6])
        grav = MARS.quaternion_rotate_inverse(root_q, self.gravity_dir)
        joint_pos = jq[:, 7:][:, self.policy_to_newton] - self.default_pos_policy
        joint_vel = jqd[:, 6:][:, self.policy_to_newton]

        torso = self.body_q_t[self.torso_ids_t]
        x, y, z, w = torso[:, 3], torso[:, 4], torso[:, 5], torso[:, 6]
        yaw = torch.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y.square() + z.square()))
        cos_yaw, sin_yaw = torch.cos(yaw), torch.sin(yaw)
        # Height scan against the rigid DTM patch, exactly as in 07: grid
        # centred on the root XY, rotated by torso yaw, bilinear DTM sample.
        root_xy = jq[:, 0:2]
        scan_wx = root_xy[:, 0:1] + cos_yaw.unsqueeze(1) * self.scan_x - sin_yaw.unsqueeze(1) * self.scan_y
        scan_wy = root_xy[:, 1:2] + sin_yaw.unsqueeze(1) * self.scan_x + cos_yaw.unsqueeze(1) * self.scan_y
        height = self._sample_patch(
            scan_wx - self.offsets_t[:, 0:1], scan_wy - self.offsets_t[:, 1:2]
        )
        surface_z = height + getattr(self.args, "scan_surface_offset", SOIL_SURFACE_OFFSET_M)
        if getattr(self.args, "scan_source", "dtm") == "surface":
            # Real-sensor parity: sample the SAND SURFACE (topmost material point
            # per scan cell) instead of the rigid DTM under it. On a uniform bed
            # the two differ by a constant; on an irregular bed the DTM version
            # leaks the local sand thickness, which no surface sensor can see.
            # Empty cells (outside the recycled window) fall back to the DTM model.
            pq = wp.to_torch(self.state_0.particle_q).view(self.num_envs, self.particles_per_env, 3)
            dx = pq[:, :, 0] - root_xy[:, 0:1]
            dy = pq[:, :, 1] - root_xy[:, 1:2]
            bx = cos_yaw.unsqueeze(1) * dx + sin_yaw.unsqueeze(1) * dy
            by = -sin_yaw.unsqueeze(1) * dx + cos_yaw.unsqueeze(1) * dy
            ix = torch.round((bx + 0.8) / 0.1).long()
            iy = torch.round((by + 0.5) / 0.1).long()
            ok = (ix >= 0) & (ix < 17) & (iy >= 0) & (iy < 11)
            env_i = torch.arange(self.num_envs, device=self.device).unsqueeze(1).expand_as(ix)
            flat = (env_i * SCAN_POINTS + iy * 17 + ix)[ok]
            top = torch.full((self.num_envs * SCAN_POINTS,), float("-inf"), device=self.device)
            top.scatter_reduce_(0, flat, pq[:, :, 2][ok], reduce="amax", include_self=True)
            top = top.view(self.num_envs, SCAN_POINTS)
            has = torch.isfinite(top)
            surf = torch.where(has, top, surface_z)
            # level-match once per reset so the obs scale matches the DTM-trained
            # policies (the analytic surface sits ~40 mm above settled particles)
            if getattr(self, "_scan_src_bias", None) is None:
                self._scan_src_bias = (surface_z - surf).mean(dim=1, keepdim=True).detach()
            surface_z = surf + self._scan_src_bias
        scan = torch.clamp(torso[:, 2:3] - surface_z - 0.5, -1.0, 1.0)
        # Sensor occlusion model (real-sensor question: sand on the LiDAR/depth
        # lens blinds part of the elevation map for the whole episode, not just a
        # frame). --scan-dropout p: per episode, a fixed random set of cells (mode
        # 'cell') or one contiguous rectangle covering p of the grid (mode
        # 'block', a smear on the lens) reads the nominal level 0 = "flat ground
        # at the expected height", which is what a map filler would put there.
        p_drop = float(getattr(self.args, "scan_dropout", 0.0))
        if p_drop > 0.0:
            if self._scan_drop_mask is None or self._scan_drop_mask.shape[0] != scan.shape[0]:
                self._scan_drop_mask = torch.zeros_like(scan, dtype=torch.bool)
                self._resample_scan_dropout(torch.ones(scan.shape[0], dtype=torch.bool, device=self.device))
            scan = torch.where(self._scan_drop_mask, torch.zeros_like(scan), scan)
        return torch.cat(
            (lin, ang, grav, self.command, joint_pos, joint_vel, self.last_action, scan),
            dim=1,
        )

    # ------------------------------------------------------------------
    def step(
        self, actions: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, dict]:
        # A policy whose weights have gone bad emits non-finite actions, and
        # those turn into non-finite joint targets and state, which then read
        # back as a broken solve. Count it separately from a physics
        # divergence and neutralise it, so the two failures stay
        # distinguishable in the logs.
        raw_action = actions.to(self.device)
        self._action_nan = ~torch.isfinite(raw_action).all(dim=1)
        self.last_action = torch.nan_to_num(raw_action)
        targets = self.default_pos_newton.repeat(self.num_envs, 1).clone()
        targets[:, self.policy_to_newton] = (
            self.default_pos_policy + 0.5 * self.last_action
        )
        # Hold targets inside the joint's own range. Commanding past a
        # mechanical stop means driving the actuator into it and holding it
        # there, which is not a motion the robot can perform -- and it is
        # what breaks the solve: measured across action magnitudes, x1 and
        # x3 run clean while x6 diverges 552 times in 100 steps. Every
        # reachable motion survives, including saturating the actuator,
        # since a target at the far limit still commands full torque.
        if getattr(self.args, "target_clamp", True):
            targets = torch.clamp(targets, self.joint_limit_lo, self.joint_limit_hi)
        limp_steps = int(getattr(self.args, "recover_limp_steps", 0))
        if self.task == "recover" and limp_steps > 0:
            # Unactuated settling window (opt-in), the counterpart of HoST's
            # unactuated_timesteps and of getup_lab's SettlingJointPositionAction:
            # for the first steps of an episode that began on the ground the
            # target of every joint is its current position, so the drive only
            # damps. A get-up policy trained with that window has never had
            # its first second of output executed -- on this env, without the
            # window, those untrained commands (|action| up to 9) threw the
            # body into a twist before the get-up began (73/74 traces, v5).
            limp = (self._steps < limp_steps) & torch.as_tensor(
                self._start_down_np, device=self.device
            )
            current = self.joint_q_t.view(self.num_envs, self.jq_per_env)[:, 7:]
            targets = torch.where(limp.unsqueeze(1), current, targets)
        control = self.control_t.view(self.num_envs, self.jqd_per_env)
        control.zero_()
        control[:, 6:] = targets

        push_int = float(getattr(self.args, "push_interval_s", 0.0))
        if push_int > 0.0:
            # Random horizontal velocity kick on the root, Poisson-timed with the given
            # mean interval. A posture is only "stable" if it survives being shoved.
            hit = torch.rand(self.num_envs, device=self.device) < (CONTROL_DT / push_int)
            if bool(hit.any()):
                ang = torch.rand(self.num_envs, device=self.device) * 2.0 * torch.pi
                mag = 0.3 + (float(self.args.push_dv_max) - 0.3) * torch.rand(self.num_envs, device=self.device)
                dv = torch.stack([mag * torch.cos(ang), mag * torch.sin(ang), torch.zeros_like(mag)], dim=1)
                jqd_v = self.joint_qd_t.view(self.num_envs, self.jqd_per_env)
                jqd_v[:, 0:3] += dv * hit.float().unsqueeze(1)
        self.collision_pipeline.collide(self.state_0, self.contacts)
        pose_interp = bool(getattr(self.args, "mpm_pose_interp", False))
        if pose_interp:
            if getattr(self, "_frame_start_body_q", None) is None:
                self._frame_start_body_q = wp.clone(self.state_0.body_q)
                self._frame_end_body_q = wp.clone(self.state_0.body_q)
            else:
                wp.copy(self._frame_start_body_q, self.state_0.body_q)
        actuators = getattr(self.model, "actuators", None)
        for _ in range(SIM_SUBSTEPS):
            self.state_0.clear_forces()
            self.state_0.body_f.assign(self.body_sand_forces)
            if actuators:
                # Newton actuators (--velocity-limits urdf) accumulate their
                # clamped torque into joint_f every rigid substep.
                self.control.joint_f.zero_()
                for actuator in actuators:
                    actuator.step(self.state_0, self.control, dt=CONTROL_DT / SIM_SUBSTEPS)
            self.robot_solver.step(
                self.state_0, self.state_1, self.control, self.contacts, CONTROL_DT / SIM_SUBSTEPS
            )
            self.state_0, self.state_1 = self.state_1, self.state_0

        # Robot-following soil windows (07 parity): re-centre each env's
        # particle window before the soil solve, so the robot always walks
        # on soil and the +0.30 scan offset stays true.
        #
        # Centred on the FEET, not the root. On a slope the root leans well
        # ahead of the stance -- the whole descent is a controlled forward
        # lean -- so a root-centred window leaves the trailing foot near the
        # uphill edge and off it entirely once the lean deepens: measured at
        # 20 percent of steps with a foot on bare rock, in the same rounds
        # where posture was improving. The feet are what the soil is for.
        jq_view = wp.to_torch(self.state_0.joint_q).view(
            self.num_envs, self.jq_per_env
        )
        if getattr(self.args, "window_center", "feet") == "root":
            # Debug: 07's centring, the root instead of the feet midpoint.
            centers = (
                self.joint_q_t.view(self.num_envs, self.jq_per_env)[:, 0:2]
                .detach()
                .cpu()
                .numpy()
            )
        else:
            centers = (
                self.body_q_t[self.foot_ids_t.flatten(), 0:2]
                .view(self.num_envs, 2, 2)
                .mean(dim=1)
                .detach()
                .cpu()
                .numpy()
            )
        n = self.particles_per_env
        mpm_state = self.state_0.mpm
        for env in range(self.num_envs):
            s, e = env * n, (env + 1) * n
            wp.launch(
                recycle_window_env,
                dim=n,
                inputs=[
                    self.state_0.particle_q[s:e],
                    self.state_0.particle_qd[s:e],
                    mpm_state.particle_qd_grad[s:e],
                    mpm_state.particle_elastic_strain[s:e],
                    mpm_state.particle_Jp[s:e],
                    mpm_state.particle_stress[s:e],
                    mpm_state.particle_transform[s:e],
                    self.reference_wp[s:e],
                    self.rest_z_wp[s:e],
                    self.recycle_count,
                    self.terrain_wp,
                    self.height_full.shape[0],
                    self.height_full.shape[1],
                    self.tdx,
                    self.tdy,
                    float(centers[env, 0]),
                    float(centers[env, 1]),
                    self.wrap_length,
                    self.wrap_width,
                    # The kernel converts world to DTM coordinates by
                    # subtracting this, and DTM = world - env_offset +
                    # site_xy: the env-local frame is re-centred on the
                    # site, so the site shift must ride along. Passing the
                    # bare offset sampled terrain 9.6 m away from the true
                    # position, and recycled sand appeared in mid-air over
                    # the descent path -- invisible on the escape task,
                    # whose site sat at the crop origin, and caught by eye
                    # in the first slope recording that moved the site.
                    float(self.offsets[env, 0] - self.site_xy[0]),
                    float(self.offsets[env, 1] - self.site_xy[1]),
                    self.model.mpm.young_modulus[s:e],
                    self.model.mpm.yield_pressure[s:e],
                    self.pristine_young_wp[s:e],
                    self.pristine_yield_wp[s:e],
                    float(self.offsets[env, 0] + self.args.pocket_dx),
                    float(self.offsets[env, 1] + self.args.pocket_dy),
                    float(self.args.pocket_radius),
                    float(self.args.pocket_scale),
                ],
                device=self.model.device,
            )

        # Soil solve with explicit two-way reaction, exactly as in 07: the
        # impulse of every MPM substep is divided by the frame dt and summed,
        # yielding the frame-average wrench applied on the next frame.
        if self._subtract_sand_force:
            # The wrench applied over this frame's rigid substeps (after the
            # clamp), kept before it is rebuilt from the coming soil step.
            if getattr(self, "_applied_sand_forces", None) is None:
                self._applied_sand_forces = wp.clone(self.body_sand_forces)
            else:
                wp.copy(self._applied_sand_forces, self.body_sand_forces)
        self.body_sand_forces.zero_()
        mpm_substeps = self._mpm_substeps()
        substep_dt = CONTROL_DT / mpm_substeps
        if pose_interp:
            wp.copy(self._frame_end_body_q, self.state_0.body_q)
        if self._subtract_sand_force:
            # The rigid state keeps its true velocity; only the soil step
            # sees the sand-free one.
            if getattr(self, "_true_body_qd", None) is None:
                self._true_body_qd = wp.clone(self.state_0.body_qd)
            else:
                wp.copy(self._true_body_qd, self.state_0.body_qd)
            wp.launch(
                subtract_sand_force,
                dim=self.model.body_count,
                inputs=[
                    CONTROL_DT,
                    self.state_0.body_q,
                    self._applied_sand_forces,
                    # The same mass the soil solve was given, so the two
                    # sides of the exchange agree.
                    self._collider_inv_inertia,
                    self._collider_inv_mass,
                    self.state_0.body_qd,
                ],
                device=self.model.device,
            )
        for substep in range(mpm_substeps):
            if pose_interp:
                wp.launch(
                    interpolate_body_q,
                    dim=self.model.body_count,
                    inputs=[
                        self._frame_start_body_q,
                        self._frame_end_body_q,
                        (substep + 1) / mpm_substeps,
                        self.state_0.body_q,
                    ],
                    device=self.model.device,
                )
            self.mpm_solver.step(self.state_0, self.state_0, None, None, substep_dt)
            self.mpm_solver.project_outside(self.state_0, self.state_0, substep_dt)
            impulses, impulse_positions, collider_ids = (
                self.mpm_solver.collect_collider_impulses(self.state_0)
            )
            wp.launch(
                MARS.compute_body_forces,
                dim=collider_ids.shape[0],
                inputs=[
                    CONTROL_DT,
                    collider_ids,
                    impulses,
                    impulse_positions,
                    self.collider_body_indices,
                    self.state_0.body_q,
                    self.model.body_com,
                    self.body_sand_forces,
                ],
                device=self.model.device,
            )
        # Clamp every body's soil wrench, not only the feet. While a fall
        # ended the episode this never mattered -- nothing but a foot was in
        # the soil for long. Now that a robot may lie in it for the rest of
        # a 16 s episode, a buried shin or torso was taking an unbounded
        # reaction, which is the regime the twenty earlier rounds never
        # entered.
        if pose_interp:
            # The robot is at the end of the frame; only the soil saw the
            # intermediate poses.
            wp.copy(self.state_0.body_q, self._frame_end_body_q)
        if self._subtract_sand_force:
            wp.copy(self.state_0.body_qd, self._true_body_qd)
        limit_scale = float(getattr(self.args, "reaction_limit_scale", 1.0))
        clamp_kernel = (
            count_wrench_saturation
            if getattr(self.args, "reaction_clamp", "apply") == "count-only"
            else MARS.clamp_foot_wrenches
        )
        if self._link_wrench_dump is not None:
            # The wrench as the soil solve produced it, before the clamp.
            wp.copy(self._link_wrench_dump["pre_clamp_wp"], self.body_sand_forces)
        wp.launch(
            clamp_kernel,
            dim=len(self.all_body_ids),
            inputs=[
                self.body_sand_forces,
                self.all_body_ids_wp,
                REACTION_FORCE_LIMIT_N * limit_scale,
                REACTION_TORQUE_LIMIT_NM * limit_scale,
                self.reaction_saturation_counts,
            ],
            device=self.model.device,
        )
        damping = self._particle_damping()
        if damping != 1.0 or self.args.particle_speed_cap < 1.0e4:
            # Not a Newton feature: per-frame velocity damping and a speed
            # cap applied after advection. With damping 1 and the cap off
            # the launch is skipped, i.e. removed rather than neutralised.
            wp.launch(
                MARS.stabilize_particle_velocity,
                dim=self.model.particle_count,
                inputs=[
                    self.state_0.particle_qd,
                    damping,
                    self.args.particle_speed_cap,
                ],
                device=self.model.device,
            )
        self._refresh_torch_views()
        if self._link_wrench_dump is not None:
            self._record_link_wrench_frame()
        self._steps += 1
        self._total_env_steps += int(self.num_envs)
        stop_rs = float(getattr(self.args, "walk_stop_resample_seconds", 0.0))
        if stop_rs > 0.0 and self.task == "walk":
            self._sample_cmd_gate((self._steps % max(int(round(stop_rs / CONTROL_DT)), 1)) == 0)

        # Reward and termination: the exact single-env (22) shaping, batched,
        # so a policy warm-started from those rounds sees the same objective.
        exit_d = self._exit_distances()
        progress_dist = exit_d - self._prev_exit
        self._prev_exit = exit_d
        # Pay for ground gained, not for the rate of gaining it. Paying the
        # per-step change under a symmetric clamp was farmable: drifting out
        # at the clamp earns the full rate every step, while dashing back is
        # cut to the same rate over far fewer steps, so an oscillation nets a
        # profit without ever leaving. The measurements show the policy found
        # it -- between iterations 45 and 90 the mean reward rose from 44 to
        # 63 while the distance reached fell from 2.47 m to 1.68 m and time on
        # the feet fell from 0.61 to 0.50.
        #
        # Against the furthest point reached so far, returning earns nothing
        # and costs nothing, and the only way to be paid again is to get
        # further out than the robot has ever been.
        ground_gained = torch.clamp(exit_d - self._best_exit, min=0.0, max=0.02)
        self._best_exit = torch.maximum(self._best_exit, exit_d)
        torso_z = self.body_q_t[self.torso_ids_t, 2]
        soil_top = self._soil_top_per_env()
        torso_xy = self.body_q_t[self.torso_ids_t, 0:2]
        surface_torso = self._sample_patch(
            torso_xy[:, 0] - self.offsets_t[:, 0],
            torso_xy[:, 1] - self.offsets_t[:, 1],
        ) + SOIL_SURFACE_OFFSET_M
        # Functional recovery, not a pose: the robot is back on task when it
        # carries itself on its soles (nothing but the feet near the ground)
        # and is moving again. This says nothing about how it got there, so a
        # leap or a flip is judged by whether it lands and walks off.
        on_feet = self._nonfoot_clearance() > NONFOOT_CLEARANCE_M
        if self.task == "walk" and getattr(self.args, "walk_onfeet", "surface") == "feet":
            # Measured against the feet rather than the undisturbed surface: a
            # foot 300 mm into the sand carries the knee down with it, and that
            # is sinkage, not kneeling. Kneeling or lying down still brings a
            # non-foot link level with the feet.
            nonfoot_z = self.body_q_t[self.nonfoot_ids_t, 2].view(self.num_envs, -1).min(dim=1).values
            foot_z = self.body_q_t[self.foot_ids_t.flatten(), 2].view(self.num_envs, -1).min(dim=1).values
            on_feet = (nonfoot_z - foot_z) > self.args.walk_knee_over_foot_m
        speed = torch.linalg.norm(
            self.joint_qd_t.view(self.num_envs, self.jqd_per_env)[:, 0:2], dim=1
        )
        walking = speed >= WALK_SPEED_MIN_MPS
        upright = on_feet

        feet_z = self.body_q_t[self.foot_ids_t.flatten(), 2].view(self.num_envs, 2)
        # Read against the material under this foot, not a window percentile.
        # On a site that falls 620 mm across the window the percentile is the
        # uphill edge, and subtracting a downhill foot from it reports the
        # slope as burial -- which is how a foot 12 mm into the sand came to
        # be described as 220 mm buried.
        foot_soil_top = self._soil_top_under_feet()
        overburden = self._overburden_fraction()
        burial = torch.clamp(
            foot_soil_top[:, self.trapped_index] - feet_z[:, self.trapped_index],
            min=0.0,
        )
        # Normalise against the snapshot's burial depth, not the episode's own
        # starting depth: a walk-in episode starts on the surface, so dividing
        # by its (near-zero) initial burial turned a normal step into a
        # reward of -200. Clamped, so this term can never dominate.
        # Reward the *change* in burial, not its level. As a level it pays a
        # constant toll every step the foot is still down, and with episodes
        # now running to their full length that toll dwarfs anything else.
        progress_burial = torch.clamp(
            (self._prev_burial - burial) / self._burial_ref, -1.0, 1.0
        )
        self._prev_burial = burial
        # Bound the measured sinkage: when the solve is on the edge of
        # breaking, particle positions can be enormous yet still finite, and
        # an unbounded depression term then swamps the return (a mean of
        # -5e16 was observed) without ever tripping the non-finite check.
        support_sink = torch.clamp(self._support_sink_m(), 0.0, 1.0)

        # What the task pays for: getting the foot free and putting distance
        # between the robot and the hazard. Nothing here prescribes a gait --
        # crawling out on all fours earns the same as walking out. The
        # distance term is capped at 1 m/s so a ballistic leap is worth no
        # more per step than brisk progress.
        # Action rate, the smoothness term standard in locomotion rewards.
        # Freeing the foot pays well, and chasing that reward drove the
        # policy into motions violent enough to break the solve -- the
        # environment itself never diverges under the pretrained walker. A
        # real actuator cannot slam from one extreme to another in 20 ms
        # either, so this costs nothing physical while removing the
        # destructive regime. No strategy is forbidden by it.
        action_rate = (self.last_action - self._prev_action).square().mean(dim=1)
        self._prev_action = self.last_action.clone()
        # A per-step cost, however small, is worth hundreds over a 16 s
        # episode, so ending early always beat finishing and the policy kept
        # finding ways to do it. Surviving now pays instead: the stream of
        # alive credit a diverged episode forfeits is the real cost of
        # breaking the solve, and it carries no outlier for PPO to choke on.
        # Weights back to what ran for twenty rounds without instability.
        # Raising burial to 5 and cutting the action penalty to 0.01 pushed
        # the policy to actions near 20 where normal is 1, which left the
        # physics riding every limiter it has -- 390 N of 400 in sand
        # reaction, particle speed pinned at its cap -- and divergence then
        # appears at random, differently on each run of the same setup.
        # Alive credit is paid for being on the feet, not merely for existing.
        # Paid flat, it was the best-paying thing the robot could do: lying in
        # the sand collects the same 0.5 a step as standing, and it collects
        # it without the sinkage penalty a supporting foot pays, so going down
        # was worth more than staying up. Measured against the untouched
        # walking policy on the same task, the fine-tuned policy fell in 47 of
        # 48 episodes where the walker fell in 10 of 32, and its mean reward
        # climbed the whole time. That is what it had been taught to do.
        #
        # Posture is still not judged. Distance from the hazard pays whatever
        # the robot's shape, so crawling out on all fours earns while it
        # crawls and earns the alive credit back the moment it stands. What no
        # longer earns is lying still.
        reward = (
            0.5 * on_feet.float()
            + 1.0 * progress_burial
            - 1.0 * support_sink
            - 0.05 * self.last_action.square().mean(dim=1)
            - 0.05 * action_rate
            + 25.0 * ground_gained * self._was_trapped.float()
        )

        # "Fallen" must not mean "tilted right now". The task is to escape the
        # hazard; how the robot does it is left to the policy, so an airborne
        # manoeuvre has to be allowed to finish rather than being cut off the
        # instant the torso tips. Only a tilt that persists -- the robot did
        # not recover -- is a fall.
        # Going down is not failure: crawling out on all fours and standing
        # up at the end is a legitimate escape. The run counter is kept only
        # as a description of how the episode went.
        tilted = ~on_feet
        self._tilt_run = torch.where(
            tilted, self._tilt_run + 1, torch.zeros_like(self._tilt_run)
        )
        # A landing hard enough to blow up the solve leaves NaN in the state.
        # Ending that episode keeps the corruption out of the rollout instead
        # of letting it propagate into indices and kernels downstream.
        diverged = ~torch.isfinite(
            self.joint_q_t.view(self.num_envs, self.jq_per_env)
        ).all(dim=1)
        # Separate the soil going bad from the robot going bad. Resetting an
        # environment restores its particles and its joints, so an episode
        # that diverges on its first step after a reset is being poisoned by
        # something a reset does not touch -- and the two candidates, the
        # robot's articulated state and the material state, are told apart
        # only by measuring them apart.
        bad_particle = ~torch.isfinite(
            wp.to_torch(self.state_0.particle_q)
        ).all(dim=1)
        soil_bad = bad_particle.view(
            self.num_envs, self.particles_per_env
        ).any(dim=1)
        # Staying down is allowed in principle -- crawling out and standing
        # up counts -- but it puts limbs in the soil for the rest of a long
        # episode, a regime the earlier rounds never ran. --down-seconds
        # bounds how long that lasts; 0 disables the cut-off entirely.
        fallen = diverged
        if self.down_limit_steps > 0:
            fallen = fallen | (self._tilt_run >= self.down_limit_steps)
        # Anchoring is a failure only inside the hazard: outside it the task
        # is already "walked out", and the implicit-MPM quasi-static creep
        # (documented long-hold support decay) slowly grows the sink measure
        # under a robot that is simply standing.
        # Deep sinkage is reported, not terminal: the robot may still work
        # itself free.
        anchored = torch.zeros_like(fallen)
        deeply_sunk = (support_sink > SUPPORT_SINK_LIMIT_M) & (exit_d < EXIT_RADIUS_M)
        # Escape means out of the hazard, back on the feet, and moving
        # again -- locomotion recovered, not a posture held. A walk-in episode
        # starts outside the radius, so it only counts once the robot has
        # actually been caught: without this it "escapes" by strolling past
        # the pocket it never fell into.
        self._was_trapped |= (burial >= TRAPPED_BURIAL_M) & (
            overburden[:, self.trapped_index] >= TRAPPED_OVERBURDEN
        )
        out_now = (
            (exit_d >= EXIT_RADIUS_M) & on_feet & walking & self._was_trapped
        )
        self._hold = torch.where(out_now, self._hold + 1, torch.zeros_like(self._hold))
        # Paid once, on the step the hold completes. Reading the live
        # condition instead would pay it every step it stays true, which is a
        # reward for loitering just outside the radius rather than for the
        # escape itself.
        newly_escaped = (self._hold >= self.hold_steps) & ~self._escaped
        self._escaped |= newly_escaped
        escaped = self._escaped.clone()
        # Falling must never pay: -20 makes leap-and-crash strictly worse
        # than standing still, while the dense out_now bonus accumulates
        # toward the sparse escape reward during the required hold.
        # Falling is free -- crawling out is allowed -- but a diverged solve
        # is not something that happened to the robot, it is the simulator
        # failing to integrate the state it was driven into. Left unpriced,
        # episodes end there for nothing and the policy has no gradient away
        # from the regime that causes it.
        reward = (
            reward
            + 0.3 * out_now.float()
            + 10.0 * newly_escaped.float()
            - DIVERGENCE_PENALTY * diverged.float()
        )

        # Composure, shared by both slope tasks: how far from upright, and
        # how fast the body is rotating. Bounded to [0, 1] each.
        composure = torch.zeros_like(reward)
        if (
            self.task.startswith("slope") or self.task == "walk"
        ) and self.args.composure_weight > 0.0:
            quat = self.joint_q_t.view(self.num_envs, self.jq_per_env)[:, 3:7]
            up_z = 1.0 - 2.0 * (quat[:, 0].square() + quat[:, 1].square())
            # Linear in the ANGLE, not in 1 - cos(angle). The first version
            # used the cosine and was measured to make composure worse: at
            # the 15 to 30 degrees where the flailing actually lives, 1-cos
            # is 0.03 to 0.11, three to five times smaller than the angle
            # itself, so the term the policy felt in its working range was
            # nearly nothing while the distance reward was full strength.
            tilt = torch.clamp(
                torch.arccos(torch.clamp(up_z, -1.0, 1.0)) / (0.5 * torch.pi),
                0.0,
                1.0,
            )
            spin = torch.clamp(
                self.joint_qd_t.view(self.num_envs, self.jqd_per_env)[:, 3:6]
                .norm(dim=1)
                / 5.0,
                0.0,
                1.0,
            )
            composure = self.args.composure_weight * (tilt + spin)

        drift = torch.zeros_like(reward)
        if self.task == "slope_ascend":
            # Uphill is the mirror: pay for new ground gained AGAINST the
            # fall line. Same anti-farming shape -- only progress past the
            # best point ever reached counts, capped per step -- so a lunge
            # earns no more than a climb, and sliding back down costs
            # nothing but earns nothing either.
            #
            # Climbing is the problem the rovers actually had. Spirit and
            # Perseverance both fought their way up loose slopes; descent
            # is the direction nobody has attempted. It is also a harder
            # problem for the same mechanics: a descending foot is helped
            # by gravity and only has to stay under the body, while a
            # climbing foot must push material backwards to make progress,
            # and that thrust is exactly what fluidises the bed.
            torso_xy_now = self.body_q_t[self.torso_ids_t, 0:2]
            climb = -(
                (torso_xy_now - self._start_torso_xy) * self._downhill_t
            ).sum(dim=1)
            ground_up = torch.clamp(
                climb - self._worst_drift,
                min=0.0,
                max=self.args.descend_pay_cap,
            )
            self._worst_drift = torch.maximum(self._worst_drift, climb)
            reward = (
                0.5 * on_feet.float()
                + self.args.progress_weight * ground_up
                - composure
                - 0.05 * self.last_action.square().mean(dim=1)
                - 0.05 * action_rate
                - DIVERGENCE_PENALTY * diverged.float()
            )
            drift = climb

        # Getting up. Measured on the torso's height above the sand, which
        # is the same quantity the FSM detector and the harvested states
        # use, so the training signal and the integration test agree on
        # what standing means.
        #
        # Posture is deliberately not judged. The escape task established
        # the principle and the reason: a reward that prices how the robot
        # gets there picks the demonstrator's answer over the one the
        # physics allows, and on this bed nobody knows which that is --
        # the 22.5 deg braking study found the prone brace beating the
        # upright stance 9/10 against 3/10. Rolling, kneeling or kipping
        # up all count; only height and uprightness are paid.
        rise = torch.zeros_like(reward)
        stand_frac_h = torch.zeros_like(reward)
        recover_terms: dict[str, torch.Tensor] = {}
        if self.task == "recover":
            torso_h = torso_z - soil_top
            # Normalised against the span the robot actually has to cross:
            # the harvested falls settle near -0.15 m and standing is
            # +0.70 m, so the span is ~0.85 m and one unit of this term is
            # the whole job.
            low = FALLEN_TORSO_Z_M
            span = max(self.args.recover_stand_height_m - low, 1e-3)
            stand_frac_h = torch.clamp((torso_h - low) / span, 0.0, 1.0)
            # Only new height above the best ever reached pays, capped per
            # step. Paying the level instead would let a policy sit at half
            # height and collect forever, and paying the delta uncapped
            # would make a flail that bounces the torso up and down worth
            # more than standing up once -- both failure modes the slope
            # tasks measured before arriving at this shape.
            # The reset drops the body a few centimetres above the sand
            # and it sinks for ~0.5 s to the harvested rest; latching the
            # best height from step 1 seeded it at the drop and the progress
            # term then paid nothing for the first 0.22 m of any real
            # get-up. Track the latch DOWN through the settle window and
            # start paying from the settled pose.
            settling = self._steps < self.recover_settle_steps
            gained = torch.where(
                settling,
                torch.zeros_like(stand_frac_h),
                torch.clamp(stand_frac_h - self._best_rise, min=0.0, max=0.05),
            )
            self._best_rise = torch.where(
                settling,
                stand_frac_h,
                torch.maximum(self._best_rise, stand_frac_h),
            )
            quat = self.joint_q_t.view(self.num_envs, self.jq_per_env)[:, 3:7]
            up_z = 1.0 - 2.0 * (quat[:, 0].square() + quat[:, 1].square())
            tilt_rad = torch.arccos(torch.clamp(up_z, -1.0, 1.0))
            # (1 + cos tilt) / 2: 1 upright, 0.5 on its side, 0 inverted.
            # The first version was 1 - tilt/90deg clamped at zero, which is
            # flat across the entire region every episode starts in -- the
            # harvested falls sit at 84 to 99 degrees, so turning a body from
            # 98 to 91 degrees paid exactly the same nothing, and the measured
            # 26-iteration run duly learned to lie still (tilt 80 -> 93 deg,
            # height fraction 0.41 -> 0.19). The cosine form has gradient
            # everywhere, and is steepest at 90 degrees where the work is.
            upright = 0.5 * (1.0 + torch.clamp(up_z, -1.0, 1.0))
            joint_speed = (
                self.joint_qd_t.view(self.num_envs, self.jqd_per_env)[:, 6:]
                .square()
                .mean(dim=1)
            )
            # Level AND increment. Increment alone was measured to pay
            # 0.002 per step against ~0.1 of penalty, because a robot that
            # cannot finish stops gaining new height within a second and
            # then earns nothing for continuing to try -- so trying became
            # strictly worse than lying still. The level term pays for
            # holding a raised posture at every instant; the capped
            # increment still carries the progress, so a body bouncing its
            # torso up and down cannot out-earn standing up once.
            # Height and uprightness MULTIPLY, the same shape the walk task
            # adopted to kill its slow-walk collapse ("one factor low and the
            # whole thing is zero"). Added, they produced the same pathology
            # here: a half-risen posture (height 0.31, tilt 73 deg) pays
            # 0.87 per step against 1.5 for standing, only 1.7x, and standing
            # on this sand risks falling back -- so 500 steps of safe
            # half-sitting beat finishing, and the measured 26-iteration run
            # converged exactly there (height 0.51 -> 0.31). Multiplied, the
            # same pair is 0.20 against 0.88, a 4.5x gap, and the gradient
            # runs all the way to standing.
            posture = stand_frac_h * upright
            rise = (
                self.args.recover_rise_weight * gained
                + self.args.recover_height_weight * posture
            )
            # Standing where it got up (opt-in). The mode runs under a zero
            # command, but height x uprightness pays a robot hopping away at
            # 1 m/s the same as one standing still -- and the measured policy
            # arrives upright moving backward at a median 1.0 m/s and travels
            # 1.9 m (up to 4.2 m) before it settles, which is what took it
            # off the rigid patch in 85 % of the failed get-up-to-walk runs.
            # Paid on the same posture product, so lying still earns ~nothing.
            root_speed = torch.linalg.norm(
                self.joint_qd_t.view(self.num_envs, self.jqd_per_env)[:, 0:2], dim=1
            )
            still = posture * torch.exp(
                -(root_speed / self.args.recover_still_width).square()
            )
            if self.args.recover_still_weight != 0.0:
                rise = rise + self.args.recover_still_weight * still
            # Standing up where it fell (opt-in). The still term bounded the
            # speed at the moment of standing (1.0 -> 0.3 m/s) but not the
            # ground covered before it: on the chunk-5 policy of 2026-10-06
            # the first stand came a median 2.3 m from the start, 48 of 96
            # chain runs ended with the robot off the rigid patch, and 20 of
            # 22 hand-offs taken 3 m or more from the start re-fell. The
            # still term's kernel, applied to displacement, on the same
            # posture product: lying still earns nothing, and the launch of
            # the kip-up is not taxed the way a speed penalty would tax it.
            travel = torch.linalg.norm(
                self.body_q_t[self.torso_ids_t, 0:2] - self._recover_start_xy, dim=1
            )
            home = posture * torch.exp(
                -(travel / self.args.recover_home_width).square()
            )
            if self.args.recover_home_weight != 0.0:
                rise = rise + self.args.recover_home_weight * home
            # Holding the stand (opt-in). The posture product is flat across
            # the stand test's own gates: the height factor saturates exactly
            # at the 0.70 m bar and the upright factor changes by 0.30 per rad
            # around the 0.20 rad gate, so a body standing just outside both
            # gates earns 98 % of a body standing inside them -- and the
            # deterministic chunk-4 policy of R3, started upright from the
            # STAND pose, fell within 10 s in 5 of 12 runs. This term is the
            # slope the gates lack: a height ramp from 5 cm under the bar to
            # 5 cm over it, a tilt kernel that pays 0.5 at the gate, and the
            # still kernel so a hop through upright is not paid.
            hold = (
                torch.clamp((torso_h - (self._recover_stand_height() - 0.05)) / 0.10, 0.0, 1.0)
                * torch.exp(-(tilt_rad / self.args.recover_hold_tilt_width).square())
                * torch.exp(-(root_speed / self.args.recover_still_width).square())
            )
            if self.args.recover_hold_weight != 0.0:
                rise = rise + self.args.recover_hold_weight * hold
            # A calmer launch (opt-in). Over 169 scored get-ups the success
            # rate fell with the peak planar speed of the root: 83 % under
            # 1.5 m/s, 42 % at 2.0-2.5 m/s, 17 % above 2.5 m/s, and the
            # violent attempts are the ones thrown off the rigid patch. A
            # one-sided quadratic above --recover-overspeed-mps leaves every
            # motion slower than that untaxed.
            overspeed = torch.clamp(root_speed - self.args.recover_overspeed_mps, min=0.0).square()
            if self.args.recover_overspeed_weight != 0.0:
                rise = rise - self.args.recover_overspeed_weight * overspeed
            reward = (
                rise
                - self.args.recover_action_weight
                * self.last_action.square().mean(dim=1)
                - self.args.recover_action_rate_weight * action_rate
                - self.args.recover_joint_speed_weight * joint_speed
                - DIVERGENCE_PENALTY * diverged.float()
            )
            recover_terms = {
                "recover_posture": posture,
                "recover_bar_m": torch.full_like(
                    posture, self._recover_stand_height()
                ),
                "recover_rise": rise,
                "recover_still": still,
                "recover_speed": root_speed,
                "recover_home": home,
                "recover_hold": hold,
                "recover_overspeed": overspeed,
                "recover_travel_m": travel,
                "recover_upright": upright,
                "recover_height_frac": stand_frac_h,
                "recover_tilt_rad": tilt_rad,
            }

        walk_along = torch.zeros_like(reward)
        walk_cross = torch.zeros_like(reward)
        heading_drift = torch.zeros_like(reward)
        track_lin = torch.zeros_like(reward)
        walk_terms: dict[str, torch.Tensor] = {}
        if self.task == "walk":
            # Commanded locomotion, scored the way the walking policy was
            # scored where it came from: how closely the body velocity
            # tracks the command, and how still the heading stays. Nothing
            # in this environment had ever paid for following the command --
            # ``self.command`` reached the observation and nothing else -- so
            # a policy fine-tuned here on any task was free to let that skill
            # go, and on sand, where trying to walk risks a fall for no
            # reward, letting it go was the optimum. Measured: the ascent
            # policy climbed 0.00 m in ten of ten after 1800 iterations, and
            # the untouched walker covers 34 % of its command on flat sand
            # against 103 % on the rigid ground it was trained on.
            #
            # Both tracking terms are gated on the feet so a fast crawl earns
            # nothing; the alive credit stays as in every other task. Heading
            # is held through the yaw RATE rather than a heading error
            # because the observation carries no absolute yaw: the policy
            # can feel itself turning, but not which way it faces.
            jq = self.joint_q_t.view(self.num_envs, self.jq_per_env)
            jqd = self.joint_qd_t.view(self.num_envs, self.jqd_per_env)
            v_body = MARS.quaternion_rotate_inverse(jq[:, 3:7], jqd[:, 0:3])
            # Per-env, like cmd_y / cmd_yaw_r below. Upstream read env 0's
            # scalar here, which scored every env against env 0's command --
            # latent while all envs shared --command-x, wrong the moment
            # cruise speed, dwell stops or the goal latch differ per env.
            cmd_x = self.command[:, 0]
            v_track = v_body[:, 0:2]
            if self.args.walk_track_window_s > 0.0 and self._walk_v_avg is not None:
                alpha = min(1.0, CONTROL_DT / self.args.walk_track_window_s)
                self._walk_v_avg += alpha * (v_body[:, 0:2] - self._walk_v_avg)
                v_track = self._walk_v_avg
            cmd_y = self.command[:, 1]
            cmd_yaw_r = self.command[:, 2]
            v_err = (v_track[:, 0] - cmd_x).square() + (v_track[:, 1] - cmd_y).square()
            # Tracking width 0.2 m/s. The first round used 0.5, and at that
            # width an undershoot of 0.15 m/s cost 8 % of the term: the
            # policy at iteration 75 walked at half the command with the
            # term still reading 0.90. Lateral velocity is priced on its own
            # as well -- the untouched walker crabs 0.5-0.8 m sideways in
            # 8 s with its heading nearly unchanged, and a squared term
            # inside the exponential never felt that.
            # Width 0.25 m/s (IsaacLab's), and the lateral price at 0.5: the
            # round at width 0.2 with the price at 2.0 collapsed to standing
            # still within 25 iterations -- a 0.3 m/s tracking error earned
            # 0.1 while every step's sway cost 0.2-0.4, so not walking was
            # the optimum. The term has to leave a gradient from rest.
            # Yaw-rate width 0.1 rad/s and weight 1.0: at width 0.5 a steady
            # 0.1 rad/s drift -- 46 deg over an 8 s episode -- cost 4 % of
            # the term, and the round trained at that width ended its
            # episodes 36-40 deg off heading. Speed is paid at 2.0 so the
            # lateral and yaw terms cannot buy their way out by slowing down
            # (the previous round settled at 67 % of the command).
            track_lin = torch.exp(-v_err / self.args.walk_track_width**2)
            track_ang = torch.exp(-(jqd[:, 5] - cmd_yaw_r).square() / 0.01)
            # Price deviation from the COMMANDED lateral speed, not raw |v_y|,
            # so a commanded strafe is not penalised in omni mode.
            lateral = (v_track[:, 1] - cmd_y).abs()
            avg_track = torch.zeros_like(reward)
            if self.args.walk_avg_speed_weight > 0.0 and self._start_torso_xy is not None:
                elapsed = self._steps.float() * CONTROL_DT
                moved = self.body_q_t[self.torso_ids_t, 0:2] - self._start_torso_xy
                along_now = moved[:, 0] * torch.cos(self._start_yaw) + moved[:, 1] * torch.sin(self._start_yaw)
                avg_speed = along_now / torch.clamp(elapsed, min=CONTROL_DT)
                avg_track = torch.where(
                    elapsed >= self.args.walk_avg_speed_after_s,
                    torch.exp(-(avg_speed - cmd_x).square() / self.args.walk_avg_speed_width**2),
                    torch.zeros_like(elapsed),
                )
            anchor_cost = torch.zeros_like(reward)
            if self._anchor is not None and self._last_obs is not None:
                with torch.no_grad():
                    a_ref = self._anchor(self._last_obs)
                anchor_cost = (
                    self.args.anchor_weight * (self.last_action - a_ref).square().mean(dim=1) * self._cmd_gate
                )
            # Upright factor in [0, 1] for the multiplicative core, computed
            # here so it does not depend on composure_weight being on: 1 when
            # vertical, 0 at 90 deg. Sliding factor likewise, from the lateral
            # body velocity through the tracking kernel.
            quat_w = self.joint_q_t.view(self.num_envs, self.jq_per_env)[:, 3:7]
            up_z_w = 1.0 - 2.0 * (quat_w[:, 0].square() + quat_w[:, 1].square())
            upright = torch.clamp(up_z_w, 0.0, 1.0)
            no_slide = torch.exp(-(v_track[:, 1].square()) / self.args.walk_track_width**2)
            # 51's airborne test, priced in training: both feet more than
            # 30 mm above the soil under them. Same margin as 51's readout.
            foot_contact = ((feet_z - foot_soil_top) < 0.03).float()
            air_cost = self.args.walk_air_penalty * (
                1.0 - foot_contact.max(dim=1).values
            )
            # One-foot-hopping toll: the two feet's contact shares must match
            # over a window covering several gait cycles (3 s). A shorter
            # window swings with each stance phase and pays the policy to
            # quick-step; over 3 s alternating steps and two-foot bounds are
            # both symmetric (~0 toll) at any cadence, while a single-foot
            # hop parks one foot in the air for good and reads ~0.5.
            balance_cost = torch.zeros_like(reward)
            if self.args.walk_foot_balance_penalty > 0.0 and self._foot_ema is not None:
                self._foot_ema += (CONTROL_DT / 3.0) * (foot_contact - self._foot_ema)
                balance_cost = self.args.walk_foot_balance_penalty * (
                    self._foot_ema[:, 0] - self._foot_ema[:, 1]
                ).abs()
            # Dwell hold: distance from where the robot stopped, while the
            # dwell timer runs. Positional only -- stepping in place is fine.
            dwell_cost = self.args.waypoint_dwell_drift_penalty * self._dwell_drift
            goal_miss_cost = self.args.waypoint_goal_miss_penalty * self._goal_miss
            xtrack_cost = self.args.waypoint_cross_track_penalty * self._cross_track
            # Runaway on the slope: the tracking kernel only stops paying when
            # the robot outruns its command, so nothing pushes it to brake.
            # Price forward speed above command + 0.05 m/s (also catches
            # sliding through a dwell or goal hold, where the command is 0).
            overspeed_cost = self.args.walk_overspeed_penalty * torch.clamp(
                v_track[:, 0] - cmd_x - 0.05, min=0.0
            )
            # Stand-still term for stop segments (legged_gym "stand_still"):
            # the tracking kernel (width 0.15 m/s) still pays 0.8 at a 0.07 m/s
            # creep, which is where the first stop fine-tune plateaued (55
            # harness: v_x +0.07 after 2 s at it25 and it50 alike). Price the
            # residual body speed and the joint motion directly while the
            # command is zero, so a true stop is worth more than a creep.
            stand_w = float(getattr(self.args, "walk_stand_still_weight", 0.0))
            stand_still = torch.zeros_like(reward)
            if stand_w > 0.0:
                stopped = 1.0 - self._cmd_gate
                if self._wp_env is not None and self._wp_done is not None:
                    # Waypoint mode has no STOP gate: the command is zero while
                    # dwelling at a waypoint and after the goal latch.
                    stopped = torch.maximum(stopped, (self._dwelling | self._wp_done).float())
                qd_w = float(getattr(self.args, "walk_stand_still_qd_weight", 0.02))
                stand_still = stand_w * stopped * (
                    torch.linalg.norm(v_track[:, 0:2], dim=1)
                    + qd_w * jqd[:, 6:].abs().mean(dim=1)
                )
            penalties = (
                anchor_cost
                + stand_still
                + composure
                + air_cost
                + balance_cost
                + dwell_cost
                + goal_miss_cost
                + xtrack_cost
                + overspeed_cost
                + 0.05 * self.last_action.square().mean(dim=1)
                + 0.05 * action_rate
                + DIVERGENCE_PENALTY * diverged.float()
            )
            if self.args.walk_reward_mode == "still":
                # Posture-agnostic rest: no on_feet gate, no tilt cut-off (run with
                # --down-seconds 0). Whatever shape the robot finds -- two feet, four
                # points, something else -- it is paid only for being motionless with
                # the torso clear of the sand and not sinking further, under random
                # pushes (--push-interval-s). The one hard rule is "torso not buried".
                h_now = torso_z - soil_top
                above = torch.clamp((h_now - 0.10) / 0.20, 0.0, 1.0)  # 0 at 10 cm, 1 at 30 cm clear
                speed_xy = torch.linalg.norm(v_body[:, 0:2], dim=1)
                spin = torch.linalg.norm(jqd[:, 3:6], dim=1)
                still_lin = torch.exp(-(speed_xy / 0.05).square())
                still_ang = torch.exp(-(spin / 0.3).square())
                qd_mean = jqd[:, 6:].abs().mean(dim=1)
                still_joint = torch.exp(-qd_mean / 0.5)
                if self._still_prev_h is None or self._still_prev_h.shape != h_now.shape:
                    self._still_prev_h = h_now.detach().clone()
                sink_rate = torch.clamp(self._still_prev_h - h_now, min=0.0) / CONTROL_DT  # m/s downward
                self._still_prev_h = h_now.detach().clone()
                reward = (
                    0.5 * above
                    + 2.0 * still_lin * still_ang * above
                    + 0.5 * still_joint * above
                    - 0.05 * self.last_action.square().mean(dim=1)
                    - 0.05 * action_rate
                    - 2.0 * torch.clamp(sink_rate, 0.0, 1.0)
                    - DIVERGENCE_PENALTY * diverged.float()
                )
                walk_core = still_lin * still_ang
                # buried torso ends the episode (the only posture rule)
                fallen = fallen | (h_now < 0.05)
            elif self.args.walk_reward_mode == "multiplicative":
                # The terms that must all hold at once are multiplied, so one
                # low factor collapses the whole tracking reward -- a fast
                # crawl that slides, or a steady gait that faces the wrong
                # way, scores near zero instead of banking the good half.
                # Alive stays additive so there is a gradient from rest, and
                # the average-speed term is added (it is off by default).
                core = track_lin * track_ang * no_slide * upright
                # Keep the standalone lateral penalty even in multiplicative
                # mode. The no_slide FACTOR prices instantaneous v_y, but a
                # persistent small heading bias still accumulates cross-track
                # over a stride without ever showing a large v_y; on the
                # five-site round-robin that let the walker crab 0.70 m on the
                # flat beds. The explicit term prices the drift directly.
                reward = (
                    0.5 * on_feet.float()
                    + self.args.walk_track_weight * core * on_feet.float()
                    + self.args.walk_avg_speed_weight * avg_track * on_feet.float()
                    - self.args.walk_lateral_weight * lateral * on_feet.float()
                    - penalties
                )
                walk_core = core
            else:
                reward = (
                    0.5 * on_feet.float()
                    + self.args.walk_track_weight * track_lin * on_feet.float()
                    + 1.0 * track_ang * on_feet.float()
                    + self.args.walk_avg_speed_weight * avg_track * on_feet.float()
                    - self.args.walk_lateral_weight * lateral * on_feet.float()
                    - penalties
                )
                walk_core = track_lin
            # Reporting only: the reward term by term, so the terms that make a
            # slower gait score higher can be read off instead of guessed at.
            walk_terms = {
                "r_alive": 0.5 * on_feet.float(),
                "r_track_lin": self.args.walk_track_weight * track_lin * on_feet.float(),
                "r_core": self.args.walk_track_weight * walk_core * on_feet.float(),
                "r_track_ang": 1.0 * track_ang * on_feet.float(),
                "r_track_avg": self.args.walk_avg_speed_weight * avg_track * on_feet.float(),
                "r_lateral": -self.args.walk_lateral_weight * lateral * on_feet.float(),
                "r_anchor": -anchor_cost,
                "r_air": -air_cost,
                "r_balance": -balance_cost,
                "r_dwell": -dwell_cost,
                "r_goal_miss": -goal_miss_cost,
                "r_xtrack": -xtrack_cost,
                "r_overspeed": -overspeed_cost,
                "r_stand_still": -stand_still,
                "r_composure": -composure,
                "r_action": -0.05 * self.last_action.square().mean(dim=1),
                "r_action_rate": -0.05 * action_rate,
            }
            # Reporting only: ground covered along and across the heading
            # the episode started with, and how far the heading has turned.
            torso_xy_now = self.body_q_t[self.torso_ids_t, 0:2]
            delta = torso_xy_now - self._start_torso_xy
            hx, hy = torch.cos(self._start_yaw), torch.sin(self._start_yaw)
            walk_along = delta[:, 0] * hx + delta[:, 1] * hy
            walk_cross = delta[:, 1] * hx - delta[:, 0] * hy
            heading_drift = (
                torch.remainder(
                    self._torso_yaw() - self._start_yaw + torch.pi, 2.0 * torch.pi
                )
                - torch.pi
            )

        if self.task == "slope_descend":
            # The mirror task: downhill ground is the objective, not the
            # loss. Paid exactly like the escape task's ground_gained -- only
            # NEW downhill distance, against the furthest point reached,
            # capped per step -- so an uncontrolled slide is worth no more
            # per step than a deliberate descent, and oscillating on the
            # spot earns nothing. The on_feet gate stays: descending pays
            # regardless of posture, but the alive credit does not, so
            # tumbling down the slope collects the distance once and forfeits
            # the stream a standing descent keeps.
            torso_xy_now = self.body_q_t[self.torso_ids_t, 0:2]
            drift = (
                (torso_xy_now - self._start_torso_xy) * self._downhill_t
            ).sum(dim=1)
            ground_down = torch.clamp(
                drift - self._worst_drift,
                min=0.0,
                max=self.args.descend_pay_cap,
            )
            self._worst_drift = torch.maximum(self._worst_drift, drift)
            # Past the success line, calm pays. The -10 overshoot price sets
            # the right ordering but carries no gradient toward braking: a
            # policy that has never once stopped cannot learn from a
            # terminal penalty that stopping was available -- two rounds
            # and twenty deterministic episodes measured exactly zero
            # arrests. This pays continuously for being slow in the zone
            # where slow is the task.
            # Posture-free on purpose: an arrest on all fours is an arrest.
            # The alive credit stays gated on the feet, so standing back up
            # after the stop still pays more than staying down.
            calm = self._descended_latch.float() * torch.exp(-3.0 * speed)
            reward = (
                0.5 * on_feet.float()
                + self.args.progress_weight * ground_down
                + 0.5 * calm
                - composure
                - 0.05 * self.last_action.square().mean(dim=1)
                - 0.05 * action_rate
                - DIVERGENCE_PENALTY * diverged.float()
            )
        if self.task == "slope":
            # Hold ground against the measured creep. The penalty pays only
            # for NEW ground lost -- the mirror of the escape task's
            # ground_gained -- because a symmetric per-step drift term is
            # farmable in reverse: slide at the clamp, recover at the same
            # clamped rate over fewer steps, pocket the difference. Against
            # the worst point reached so far, recovering uphill costs
            # nothing and earns nothing, and the only way to keep losing
            # reward is to keep losing ground the robot never lost before.
            torso_xy_now = self.body_q_t[self.torso_ids_t, 0:2]
            drift = (
                (torso_xy_now - self._start_torso_xy) * self._downhill_t
            ).sum(dim=1)
            drift_lost = torch.clamp(
                drift - self._worst_drift, min=0.0, max=0.05
            )
            self._worst_drift = torch.maximum(self._worst_drift, drift)
            # Escape-specific terms (burial progress, exit distance, escape
            # bonuses) are replaced wholesale rather than reweighted: on a
            # slope bed with no pocket they measure noise. support_sink is
            # dropped too -- the implicit-MPM quasi-static creep grows it
            # under a robot that is simply standing, which on a 16 s episode
            # becomes a fine for existing.
            # The hold task had no positive objective -- only "do not slide"
            # and, once composure arrived, "do not tilt". Two costs and no
            # income, so the cheapest way to stop sliding was to stop being
            # a standing robot: measured, the trained hold policy drifted
            # under 0.3 m in eight of ten episodes and fell over in all
            # eight, at three to five seconds. Standing has to pay, and it
            # has to pay MORE than the composure term costs, or the optimum
            # is still to lie down.
            upright_pay = 1.5 * on_feet.float() * (1.0 - torch.clamp(
                torch.arccos(
                    torch.clamp(
                        1.0
                        - 2.0
                        * (
                            self.joint_q_t.view(self.num_envs, self.jq_per_env)[
                                :, 3
                            ].square()
                            + self.joint_q_t.view(
                                self.num_envs, self.jq_per_env
                            )[:, 4].square()
                        ),
                        -1.0,
                        1.0,
                    )
                )
                / (0.5 * torch.pi),
                0.0,
                1.0,
            ))
            reward = (
                0.5 * on_feet.float()
                + upright_pay
                - 10.0 * drift_lost
                - composure
                - 0.05 * self.last_action.square().mean(dim=1)
                - 0.05 * action_rate
                - DIVERGENCE_PENALTY * diverged.float()
            )

        self._airborne_steps += tilted.long()
        self._peak_torso_z = torch.nan_to_num(
            torch.maximum(
                self._peak_torso_z, torso_z - surface_torso - self._upright_offset
            )
        )

        # A diverged solve can leave NaN anywhere upstream of the reward --
        # foot heights, particle percentiles, distances -- not only in
        # joint_q. Catch it on the reward itself, score it as a fall, and end
        # the episode: PPO rejects a NaN reward outright, so letting one
        # through costs the whole run.
        # Same reasoning one level up: keep the return itself in a range the
        # value function can represent.
        reward = torch.clamp(reward, -DIVERGENCE_PENALTY, 50.0)
        bad = ~torch.isfinite(reward)
        if bad.any():
            fallen = fallen | bad
            reward = torch.where(
                bad, torch.full_like(reward, -DIVERGENCE_PENALTY), reward
            )

        timeout = self._steps >= self.max_episode_steps
        # Escaping must not end the episode. It did, and since surviving pays
        # 0.5 a step, an escape at step 100 of 500 threw away four fifths of
        # the return it could still have earned -- against which a one-off
        # bonus of 10 is nothing. The policy was being taught to stay in the
        # hazard, which is what the flat escape rate against a steadily
        # climbing reward was showing. Leaving the episode running makes
        # escaping strictly better than not escaping, with no outlier for the
        # value function to swallow. It also matches the task: the robot has
        # to keep walking afterwards, not stop the moment it is clear.
        done = fallen | anchored | timeout
        held_done = torch.zeros_like(fallen)
        swept = torch.zeros_like(fallen)
        descended = torch.zeros_like(fallen)
        newly_descended = torch.zeros_like(fallen)
        newly_recovered = torch.zeros_like(fallen)
        newly_refell = torch.zeros_like(fallen)
        if self.task == "walk":
            # The rigid ground under each env is a DTM patch of half-width
            # pitch/2; past it there is nothing to stand on. At 0.3 m/s over
            # 8 s the robot cannot reach the edge, so this is a guard, not a
            # judgement, booked as swept so the trainer's logs show it if it
            # ever fires.
            torso_xy_now = self.body_q_t[self.torso_ids_t, 0:2]
            swept = (
                (torso_xy_now - self.offsets_t).abs() > (0.5 * self.pitch - 0.5)
            ).any(dim=1)
            # A fall only forfeited the discounted tail (a few seconds of
            # reward at gamma 0.99); price it like a patch exit.
            reward = reward - self.args.walk_fall_penalty * fallen.float()
            done = fallen | swept | timeout
            if (
                self._cmd_mode == "waypoint"
                and self._wp_done is not None
                and bool(getattr(self.args, "waypoint_end_on_goal", False))
            ):
                done = done | self._wp_done
            hold_sec = float(getattr(self.args, "waypoint_end_on_hold", 0.0))
            if self._cmd_mode == "waypoint" and hold_sec > 0.0:
                held_done = self._hold_steps >= int(round(hold_sec / CONTROL_DT))
                done = done | held_done
        if self.task == "slope":
            swept = self._worst_drift >= self.args.drift_limit_m
            done = fallen | swept | timeout
        elif self.task == "slope_ascend":
            # Success is climbing the target distance on the feet. Unlike
            # the descent there is no arrest to demand: stopping while
            # climbing is what a climber does every step, and the failure
            # that matters is sliding back -- so the episode ends if the
            # robot loses more than the runway below its best height.
            climbed_now = (
                self._worst_drift >= self.args.descend_target_m
            ) & on_feet
            newly_descended = climbed_now & ~self._descended_latch
            self._descended_latch |= newly_descended
            descended = self._descended_latch.clone()
            reward = reward + 10.0 * newly_descended.float()
            lost = self._worst_drift - drift
            swept = lost >= self.args.arrest_runway_m
            reward = reward - 10.0 * swept.float()
            done = fallen | swept | timeout
        elif self.task == "recover":
            # Standing is the team FSM exit condition, held long enough
            # that a body passing through upright on its way over does not
            # count: height above the sand and tilt, both for 0.5 s.
            torso_h = torso_z - soil_top
            quat = self.joint_q_t.view(self.num_envs, self.jq_per_env)[:, 3:7]
            up_z = 1.0 - 2.0 * (quat[:, 0].square() + quat[:, 1].square())
            tilt_rad = torch.arccos(torch.clamp(up_z, -1.0, 1.0))
            bar = self._recover_stand_height()
            standing = (torso_h > bar) & (
                tilt_rad < self.args.recover_stand_tilt_rad
            )
            self._stand_run = torch.where(
                standing,
                self._stand_run + 1,
                torch.zeros_like(self._stand_run),
            )
            held = self._stand_run >= self.recover_stand_steps
            start_down = torch.as_tensor(
                self._start_down_np, device=self.device
            )
            newly_recovered = held & ~self._recovered & start_down
            self._recovered |= newly_recovered
            # Telemetry only: an upright start that fell over, by the chain's
            # fall test (tilt > 0.65 rad or torso < 0.5 m for 0.2 s = 10
            # steps). The training logs had no number for "could it keep
            # standing", only the mixture of upright and fallen starts.
            falling = (tilt_rad > 0.65) | (torso_h < 0.5)
            self._down_run = torch.where(
                falling, self._down_run + 1, torch.zeros_like(self._down_run)
            )
            newly_refell = ~start_down & (self._down_run == 10) & ~self._refell
            self._refell |= newly_refell
            # Weighed against the episode, not against nothing: at ~0.9 per
            # step a full episode returns ~450, so a bonus of 10 was 2 % of
            # the return and could not move the optimum. Priced instead at
            # the order of the stream it has to compete with.
            reward = reward + self.args.recover_success_bonus * newly_recovered.float()
            # Sinking is the one physical failure that is not a fall: the
            # body is already lying down, so the usual off-feet test says
            # nothing, and a torso disappearing into the bed has to end the
            # episode on its own. Set clear of the start state -- the
            # harvested falls bottom out at -0.21 m.
            buried = torso_h < self.args.recover_bury_m
            reward = reward - 10.0 * buried.float()
            # Wandering off (opt-in). Training envs have no edge -- their
            # patches overlap -- so nothing in the episode ever said that
            # getting up 4 m away is not getting up, while the chain test
            # scores exactly that as a failure (the robot leaves the rigid
            # patch). Ending the episode at --recover-travel-end-m, the way
            # Isaac Lab's terrain_out_of_bounds termination ends a walk,
            # forfeits the rest of the posture stream, which is the one
            # cost the dense terms cannot express. Priced like burial.
            travel_end = torch.zeros_like(buried)
            if self.args.recover_travel_end_m > 0.0:
                travel_end = (
                    torch.linalg.norm(
                        self.body_q_t[self.torso_ids_t, 0:2] - self._recover_start_xy, dim=1
                    )
                    > self.args.recover_travel_end_m
                )
                reward = reward - 10.0 * travel_end.float()
            swept = buried | travel_end
            # Success latches and the episode RUNS ON, the same way escape
            # and slope_descend do, and for the reason both of them record:
            # with a positive per-step credit, ending on success forfeits
            # the rest of it, so hovering just under the threshold pays far
            # better than crossing it. Priced out on this task's own
            # numbers: reaching the line at step 100 and stopping earns
            # about 100 x 1.0 + 10 = 110, while loitering below it for the
            # full 500 steps earns about 500 x 1.33 = 665. Left running,
            # standing is also the best-paying state per step (height 1.0
            # and upright 1.0 together beat any crouch), so the gradient
            # points at the line instead of just short of it.
            #
            # It matches the handoff too: the supervisor takes the robot
            # back while it is standing, so continuing to stand is the
            # behaviour being asked for, not padding.
            done = fallen | buried | travel_end | timeout
        elif self.task == "slope_descend":
            # Success is reaching the target ON THE FEET -- and it must NOT
            # end the episode. Ending on success forfeits the remaining
            # alive-credit stream, which is worth more than the whole
            # distance payment, so a policy near the target learns to hover
            # just short of it instead of crossing -- the exact defect the
            # escape task documented and fixed the same way. The flag
            # latches, a one-off bonus marks the crossing, and the episode
            # runs on: to keep earning, the robot has to cross and then
            # arrest its slide before the patch edge 0.2 m further down.
            # That is the full mission profile -- descend, then stop.
            descended_now = (
                (self._worst_drift >= self.args.descend_target_m) & on_feet
            )
            newly_descended = descended_now & ~self._descended_latch
            self._descended_latch |= newly_descended
            descended = self._descended_latch.clone()
            reward = reward + 10.0 * newly_descended.float()
            # The patch edge is a physical boundary, not a judgement; label
            # it via the swept flag so the timeout bookkeeping treats it as
            # a hard termination in both slope tasks.
            swept = self._worst_drift >= (
                self.args.descend_target_m + self.args.arrest_runway_m
            )
            # Overshooting must not be cheap. A run that shoots past the
            # edge earned distance and alive credit the whole way down and
            # loses only the tail of the episode, so against an arrest --
            # which costs braking effort -- it was nearly free, and round 8
            # measured the drift: overshoot terminations quintupled while
            # time on feet fell from 0.97 to 0.86. Priced symmetrically
            # with the success bonus.
            reward = reward - 10.0 * swept.float()
            done = fallen | swept | timeout
        info = {
            "escaped": escaped,
            # The transition, not the latched flag: counting the flag would
            # score one escape once for every step that follows it.
            "newly_escaped": newly_escaped,
            "fallen": fallen,
            "anchored": anchored,
            "held": held_done,
            # PPO bootstraps the value of a time-out and does not bootstrap a
            # termination, so this flag decides whether an episode's future is
            # written off. Escape must not appear here: it no longer ends the
            # episode, and excluding it would mark an episode that escaped and
            # then ran out the clock as a hard termination -- throwing away
            # exactly the return the escape was supposed to earn.
            "timeout": (
                timeout & ~(fallen | swept)
                if self.task.startswith("slope")
                else timeout & ~(fallen | anchored)
            ),
            "swept": swept,
            "descended": descended,
            "newly_descended": newly_descended,
            "drift_m": drift,
            "worst_drift_m": self._worst_drift.clone(),
            "exit_distance": exit_d,
            "support_sink": support_sink,
            # The gate on both the alive credit and the escape test. Without
            # it in the logs, every explanation of a falling return was a
            # guess between "off its feet" and "penalties dominate".
            "on_feet": on_feet,
            "progress_dist": progress_dist,
            # Burial read under the foot, and the share of the material
            # there that sits above it -- the part that has to be pushed
            # aside to lift the foot. A foot resting on the surface reads
            # near zero for both.
            "burial_m": burial,
            "overburden": overburden[:, self.trapped_index],
            # How the escape was achieved (reporting only).
            "tilted_seconds": self._airborne_steps.float() * CONTROL_DT,
            "peak_torso_height": self._peak_torso_z.clone(),
            "walk_speed": speed,
            # Walk task: progress along and across the start heading, the
            # heading change, and the velocity-tracking term itself.
            "walk_along_m": walk_along,
            "walk_cross_m": walk_cross,
            "heading_drift_rad": heading_drift,
            "track_lin": track_lin,
            **walk_terms,
            # Recovery: the success test, its transition, and the two
            # quantities it is made of, so a flat learning curve can be
            # read as 'never got high' or 'never got upright' rather than
            # guessed at.
            "standing": (
                self._stand_run > 0
                if self.task == "recover"
                else torch.zeros_like(fallen)
            ),
            "recovered": self._recovered.clone(),
            "newly_recovered": newly_recovered,
            "newly_refell": newly_refell,
            "started_down": (
                torch.as_tensor(self._start_down_np, device=self.device)
                if self.task == "recover"
                else torch.ones_like(fallen)
            ),
            **recover_terms,
            **self._speed_rating_info(),
            "deeply_sunk": deeply_sunk,
            "was_trapped": self._was_trapped.clone(),
            "diverged": diverged,
            "soil_bad": soil_bad,
            "action_nan": self._action_nan,
        }
        if done.any():
            self._reset_envs(done.cpu())
        # Last line of defence: the reset restores a clean state, but a stale
        # NaN reaching the policy would poison the update the same way.
        obs = torch.nan_to_num(self._observation())
        self._last_obs = obs
        return obs, reward, done, info

    def _support_sink_m(self) -> torch.Tensor:
        """Support-foot surface depression per env [m], the 07/22 measure:
        95th percentile of (reference z - current z) over surface particles
        inside the foot footprint, in the foot's local frame."""
        cur = wp.to_torch(self.state_0.particle_q)
        ref_z = wp.to_torch(self.reference_wp)[:, 2]
        depression = torch.clamp(ref_z - cur[:, 2], min=0.0)
        n = self.particles_per_env
        support_ids = self.foot_ids_t[:, self.support_index]
        out = torch.zeros(self.num_envs, device=self.device)
        for env in range(self.num_envs):
            sl = slice(env * n, (env + 1) * n)
            foot_q = self.body_q_t[support_ids[env]]
            relative = cur[sl] - foot_q[:3]
            local = MARS.quaternion_rotate_inverse(
                foot_q[3:7].unsqueeze(0).expand(n, -1), relative
            )
            under = (
                self.surface_mask_t
                & (local[:, 0].abs() <= 0.16)
                & (local[:, 1].abs() <= 0.08)
            )
            if torch.any(under):
                out[env] = torch.quantile(depression[sl][under], 0.95)
        return out

    def _refresh_torch_views(self) -> None:
        # state_0 identity changes each frame because of the substep swap.
        self.joint_q_t = wp.to_torch(self.state_0.joint_q)
        self.joint_qd_t = wp.to_torch(self.state_0.joint_qd)
        self.body_q_t = wp.to_torch(self.state_0.body_q)

    # ------------------------------------------------------------------
    # Opt-in link-wrench dump (--dump-link-wrenches). Diagnostic only: the
    # soil-surrogate calibration (80/81_*.py) replays the recorded link
    # kinematics through the lab's force law and compares the wrench it
    # produces with the one the MPM sand produced here.
    # ------------------------------------------------------------------
    def _init_link_wrench_dump(self) -> None:
        """Allocate the per-frame recorder behind ``--dump-link-wrenches``.

        The pre-clamp wrench is copied into a private buffer right before the
        clamp launch and the applied wrench is read after it, so the recorded
        pair is exactly what the sand solve produced and what the next frame's
        rigid substeps receive. The physics path is untouched.
        """
        path = Path(self.args.dump_link_wrenches).expanduser().resolve()
        path.parent.mkdir(parents=True, exist_ok=True)
        labels = [
            str(label).rsplit("/", 1)[-1]
            for label in getattr(self.model, "body_label", [])
        ]
        self._link_wrench_dump = {
            "path": path,
            "pre_clamp_wp": wp.zeros_like(self.body_sand_forces),
            "labels": labels,
            "frames": [],
            "written": 0,
        }
        atexit.register(self.flush_link_wrench_dump)
        print(f"[EscapeVec] link-wrench dump -> {path}")

    def _record_link_wrench_frame(self) -> None:
        """Append this frame's link poses, velocities and sand wrenches to the dump.

        Recorded at the end of the control frame, after the soil solve and the
        clamp: ``body_q`` is the pose the soil step saw (end-of-frame pose),
        ``wrench_pre`` the frame-average MPM reaction before the clamp [N, N*m],
        ``wrench_post`` the wrench the next frame's rigid substeps receive.
        """
        dump = self._link_wrench_dump
        pre = dump["pre_clamp_wp"].numpy().astype(np.float32)
        post = self.body_sand_forces.numpy().astype(np.float32)
        body_q = self.state_0.body_q.numpy().astype(np.float32)
        body_qd = self.state_0.body_qd.numpy().astype(np.float32)
        com_local = self.model.body_com.numpy().astype(np.float32)
        # World CoM = p + R(q) c for q = (x, y, z, w):
        # R v = v + 2 w (u x v) + 2 u x (u x v) with u = (x, y, z).
        u = body_q[:, 3:6]
        t = 2.0 * np.cross(u, com_local)
        com_w = body_q[:, 0:3] + com_local + body_q[:, 6:7] * t + np.cross(u, t)
        limit_scale = float(getattr(self.args, "reaction_limit_scale", 1.0))
        clamped = (
            np.linalg.norm(pre[:, 0:3], axis=1) > REACTION_FORCE_LIMIT_N * limit_scale
        ) | (
            np.linalg.norm(pre[:, 3:6], axis=1) > REACTION_TORQUE_LIMIT_NM * limit_scale
        )
        soil_top = self._soil_top_per_env().detach().cpu().numpy().astype(np.float32)
        # One step counter per env; the frame keeps env 0's (the workers
        # that dump run their envs in lockstep).
        dump["frames"].append(
            (
                int(self._steps.reshape(-1)[0].item()),
                int(getattr(self.args, "recover_state_index", -1)),
                soil_top,
                body_q,
                body_qd,
                com_w.astype(np.float32),
                pre,
                post,
                clamped,
            )
        )

    def flush_link_wrench_dump(self) -> None:
        """Write every recorded frame to the ``--dump-link-wrenches`` npz.

        Idempotent: a call with no new frames since the last write does
        nothing, so the atexit hook is harmless after an explicit flush.
        Arrays are stacked per frame; bodies are in Newton model order (all
        envs, ``bodies_per_env`` each), ``body_labels`` names them.
        """
        dump = getattr(self, "_link_wrench_dump", None)
        if dump is None or not dump["frames"] or dump["written"] == len(dump["frames"]):
            return
        frames = dump["frames"]

        def stack(index: int) -> np.ndarray:
            return np.stack([frame[index] for frame in frames])

        steps = np.asarray([frame[0] for frame in frames], dtype=np.int64)
        np.savez_compressed(
            dump["path"],
            step=steps,
            frame_time_s=steps.astype(np.float64) * CONTROL_DT,
            state_index=np.asarray([frame[1] for frame in frames], dtype=np.int64),
            soil_top=stack(2),
            body_q=stack(3),
            body_qd=stack(4),
            com_w=stack(5),
            wrench_pre=stack(6),
            wrench_post=stack(7),
            clamped=stack(8),
            body_labels=np.asarray(dump["labels"]),
            body_mass=self.model.body_mass.numpy().astype(np.float32),
            bodies_per_env=np.int64(self.model.body_count // self.num_envs),
            num_envs=np.int64(self.num_envs),
            env_offsets=np.asarray(self.offsets, dtype=np.float32),
            force_limit_n=np.float32(
                REACTION_FORCE_LIMIT_N * float(getattr(self.args, "reaction_limit_scale", 1.0))
            ),
            torque_limit_nm=np.float32(
                REACTION_TORQUE_LIMIT_NM * float(getattr(self.args, "reaction_limit_scale", 1.0))
            ),
            reaction_clamp=np.asarray(str(getattr(self.args, "reaction_clamp", "apply"))),
            control_dt=np.float32(CONTROL_DT),
            soil_surface_offset_m=np.float32(SOIL_SURFACE_OFFSET_M),
            conventions=np.asarray(
                "body_q: (x, y, z, qx, qy, qz, qw) world link pose [m]; "
                "body_qd: Newton spatial velocity, [0:3] linear velocity of the "
                "CoM [m/s], [3:6] angular velocity [rad/s] (world); com_w: world "
                "CoM [m]; wrench_*: [0:3] force [N], [3:6] torque about the CoM "
                "[N*m], world frame, frame-average of the MPM substep impulses; "
                "clamped: |force| or |torque| of wrench_pre over the limit; "
                "soil_top: the judge's per-env sand datum (DTM + 0.30 m, "
                "level-matched) [m]; step: zero-based control frame since env "
                "creation; state_index: --recover-state-index at that frame."
            ),
        )
        dump["written"] = len(frames)
        print(f"[EscapeVec] link-wrench dump: {len(frames)} frames -> {dump['path']}")


def build_args(extra: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--num-envs", type=int, default=4)
    # 6 m pitch gives each env a +-3 m DTM patch, so the robot-following
    # 2x2 m soil window (root can reach ~1.5 m before termination) never
    # recycles particles past its own patch onto a neighbour's.
    parser.add_argument("--env-pitch", type=float, default=6.0)
    parser.add_argument("--episode-seconds", type=float, default=10.0)
    parser.add_argument("--command-x", type=float, default=0.3)
    official = parser.add_argument_group(
        "official Newton usage (opt-in; defaults reproduce the runs to date)"
    )
    official.add_argument(
        "--mpm-substeps",
        type=int,
        default=None,
        help="MPM steps per 20 ms control frame [default: module MPM_SUBSTEPS, 2]. Official examples: 1.",
    )
    official.add_argument(
        "--mpm-collider-velocity",
        choices=("backward", "forward"),
        default="backward",
        help=(
            "How the soil solver gets collider velocity. backward differences "
            "the pose against the last one it saw; with more than one MPM step "
            "per frame and no --mpm-pose-interp that sees the whole frame's "
            "motion on the first step and none after. forward reads body_qd, "
            "as the official two-way example does."
        ),
    )
    official.add_argument(
        "--mpm-pose-interp",
        action="store_true",
        help="Move the colliders along the frame for each MPM step, as the calibration benchmark (09) does.",
    )
    official.add_argument(
        "--collider-basis",
        default=None,
        help="SolverImplicitMPM collider basis (Q1, S2, picN). Unset: Newton default (S2 on 1.6, Q1 before).",
    )
    official.add_argument(
        "--particle-damping",
        type=float,
        default=None,
        help="Per-frame particle velocity factor [default: module PARTICLE_DAMPING, 0.98]. 1.0 is off (official).",
    )
    official.add_argument(
        "--particle-max-velocity",
        type=float,
        default=None,
        help="Newton's own particle speed limiter, model.particle_max_velocity [m/s; unset: 1e5, off].",
    )
    official.add_argument(
        "--reaction-limit-scale",
        type=float,
        default=1.0,
        help="Multiplier on the 400 N / 80 N*m sand reaction clamp.",
    )
    official.add_argument(
        "--reaction-clamp",
        choices=("apply", "count-only"),
        default="apply",
        help="apply rescales over-limit reactions (default); count-only leaves them and only counts.",
    )
    official.add_argument(
        "--dump-link-wrenches",
        type=Path,
        default=None,
        help=(
            "Opt-in diagnostic: record per control frame and per body the link "
            "pose (body_q), spatial velocity (body_qd), world CoM, the MPM sand "
            "wrench before and after the reaction clamp and whether the clamp "
            "bound, into this .npz (written at exit or by "
            "flush_link_wrench_dump()). Off by default; the physics is unchanged."
        ),
    )
    official.add_argument(
        "--effort-limits",
        choices=("sim", "urdf"),
        default="sim",
        help=(
            "Joint torque limits: sim (default; Isaac Lab's H1_CFG, 300 N*m, ankles 100) or the "
            "robot's own ratings read from the H1 asset's MuJoCo actuators, equal to the Unitree "
            "URDF (hip/torso 200, knee 300, ankle 40, shoulder pitch/roll 40, shoulder yaw/elbow 18)."
        ),
    )
    official.add_argument(
        "--velocity-limits",
        choices=("none", "urdf"),
        default="none",
        help=(
            "Joint speed ratings: none (default, as to date) or the H1 URDF's (hip/torso 23, knee 14, "
            "ankle 9, shoulder pitch/roll 9, shoulder yaw/elbow 20 rad/s), modelled with Newton's "
            "DrivePD + ClampingDCMotor actuators: motor torque falls linearly to zero at the rated speed."
        ),
    )
    official.add_argument(
        "--motor-saturation-ratio",
        type=float,
        default=1.0,
        help="With --velocity-limits urdf: stall torque as a multiple of the effort limit in effect.",
    )
    official.add_argument(
        "--mpm-collider-mass",
        choices=("zero", "link", "robot"),
        default="zero",
        help=(
            "Effective mass of the robot links in the soil solve. zero: kinematic "
            "colliders (default; Newton's ANYmal example). link: the links' own "
            "mass and inertia (Newton's two-way coupling example). robot: every "
            "link at the whole robot's mass, inertia scaled alike -- the upper "
            "bound of a link's effective mass in an articulation."
        ),
    )
    official.add_argument(
        "--mpm-subtract-sand-force",
        action="store_true",
        help=(
            "Before the soil step, remove last frame's sand force from the body "
            "velocity the solver sees (Newton's two-way example). Needs "
            "--mpm-collider-velocity forward."
        ),
    )
    official.add_argument(
        "--mujoco-iterations",
        type=int,
        default=50,
        help="MuJoCo Newton-solver iterations per rigid substep [default: 50; MuJoCo default 100].",
    )
    official.add_argument(
        "--mujoco-ls-iterations",
        type=int,
        default=20,
        help="MuJoCo line-search iterations [default: 20; MuJoCo default and the official ANYmal example: 50].",
    )
    official.add_argument(
        "--mpm-reset",
        choices=("private", "public"),
        default="private",
        help="private overwrites the solver's remembered collider pose; public calls SolverImplicitMPM.reset(BODY_Q).",
    )
    parser.add_argument(
        "--particle-speed-cap",
        type=float,
        default=PARTICLE_MAX_SPEED,
        help=(
            "Ceiling on material point speed [m/s]. At the inherited 1.5 this "
            "is not a safety net: measured under a driven policy it binds on "
            "246 of 250 steps, so the velocity field is being cut back every "
            "frame and no longer matches the stress state it was solved with. "
            "At 6.0 it binds on 18 of 250. Raise it before blaming anything "
            "else for a soil solve that will not stay finite."
        ),
    )
    parser.add_argument("--pocket-radius", type=float, default=0.3)
    parser.add_argument("--pocket-scale", type=float, default=0.1)
    parser.add_argument("--pocket-dx", type=float, default=0.45)
    parser.add_argument("--pocket-dy", type=float, default=0.12)
    # 200 matches 07/22 and the soil calibration; the implicit solve is
    # highly iteration-sensitive (plate tests: 0.96 kPa at 50 vs 3.27 kPa at
    # 200), so fewer iterations silently soften the soil.
    parser.add_argument("--mpm-iterations", type=int, default=200)
    parser.add_argument(
        "--hold-seconds",
        type=float,
        default=1.5,
        help=(
            "Upright time past the exit radius required for escape success. "
            "Lower values are curriculum stages; the graded criterion is 1.5 s."
        ),
    )
    parser.add_argument(
        "--task",
        choices=(
            "escape",
            "slope",
            "slope_descend",
            "slope_ascend",
            "walk",
            "recover",
        ),
        default="escape",
        help=(
            "'recover' is getting up after a fall: episodes start from a "
            "harvested fallen state (--fallen-states) and are paid for "
            "rising to the team standard standing state. Posture is not "
            "judged -- rolling, crawling or kipping up all count -- and the "
            "off-feet episode end is forced off, since lying down is the "
            "start condition rather than a failure. "
            "'walk' is commanded locomotion on undisturbed flat soil: the "
            "robot starts standing at the site and is paid for tracking its "
            "velocity command and holding its heading, nothing else. It is "
            "the capability every other task assumed and none of them paid "
            "for. "
            "'slope_ascend' is the mirror of slope_descend: uphill progress "
            "pays, and the target is reached by climbing. It is the problem "
            "Spirit and Perseverance actually had -- both fought their way "
            "UP loose slopes -- where descent is the one nobody has tried. "
            "'escape' is the original entrapment task. 'slope' turns the same "
            "runtime into slope-slip training: episodes restore a settled "
            "stance on a sloped bed (build one with 22 --capture-mode "
            "settled), the reward pays for staying on the feet and holding "
            "ground against the measured downhill creep, and the episode ends "
            "when the robot falls, is swept past --drift-limit-m, or times "
            "out. Escape-specific machinery (burial, exit distance, pockets) "
            "stays inert."
        ),
    )
    parser.add_argument(
        "--drift-limit-m",
        type=float,
        default=1.5,
        help="Downhill drift that ends a slope episode as 'swept' [m].",
    )
    parser.add_argument(
        "--soil-contact-links",
        choices=("feet", "limbs", "all"),
        default="feet",
        help=(
            "Which links interact with the MPM soil. 'feet' is the "
            "calibrated default. 'limbs' adds knees, elbows, pelvis and "
            "torso, opening four-limb strategies -- braking a descent on "
            "all fours was not unlearned but unavailable: arms swept "
            "through the sand and touched only the rigid terrain 0.3 m "
            "below it. Costs soft-contact memory per added shape; drop "
            "--num-envs if allocation fails."
        ),
    )
    parser.add_argument(
        "--composure-weight",
        type=float,
        default=0.0,
        help=(
            "Penalty on body tilt and angular speed during the slope tasks. "
            "0 reproduces the runs up to 2026-08-10, whose reward judged "
            "only whether the robot was technically still on its feet: it "
            "descended at a median 15.7 degrees of tilt, a 90th percentile "
            "of 27.3, and angular speeds spiking to 13 rad/s -- distance "
            "without composure, exactly as a viewer described it. Both terms "
            "are bounded so neither can dominate the distance objective."
        ),
    )
    parser.add_argument(
        "--progress-weight",
        type=float,
        default=25.0,
        help=(
            "Reward per metre of new ground, for the slope_descend and "
            "slope_ascend tasks. At 25 with a 0.01 m/step cap a walking "
            "step earns at most 0.25 while its posture and action costs run "
            "about 0.37, so standing still nets 0.05 per step MORE than "
            "walking -- 40 over a 16 s episode. Descent never exposed this "
            "because gravity supplied the distance for free; ascent and "
            "walking did, both converging on refusing to move. Uphill work "
            "needs this raised."
        ),
    )
    parser.add_argument(
        "--descend-pay-cap",
        type=float,
        default=0.02,
        help=(
            "slope_descend: per-step cap on paid downhill gain [m]. This is "
            "the speed the reward endorses -- 0.02 at 50 Hz is 1 m/s. Two "
            "evaluations showed descents entering the arrest zone at 0.7+ "
            "m/s and failing to stop in it every single time; halving the "
            "cap makes the paid descent slow enough that braking inside "
            "the runway is dynamically feasible."
        ),
    )
    parser.add_argument(
        "--arrest-runway-m",
        type=float,
        default=1.0,
        help=(
            "slope_descend: room past the target in which to arrest the "
            "slide [m]. The first arrest round gave 0.2 m and recorded zero "
            "successes: at descent speed that is under 1.5 s to kill the "
            "momentum and stand, so every crossing slid through the window "
            "and out the patch edge. Target + runway must stay inside the "
            "per-env terrain patch."
        ),
    )
    parser.add_argument(
        "--descend-target-m",
        type=float,
        default=3.0,
        help=(
            "slope_descend: downhill distance that counts as success [m]. "
            "The episode ends shortly past it, before the robot walks off "
            "its +-4 m terrain patch."
        ),
    )
    parser.add_argument(
        "--start-mode",
        choices=("trapped", "walk_in", "mixed"),
        default="trapped",
        help=(
            "'trapped' restores the entrapment snapshot (dense escape practice, "
            "but the episode contains no walking). 'walk_in' starts the robot "
            "upstream on undisturbed soil so it walks into the hazard itself, "
            "giving the full walk-trap-escape-walk arc. 'mixed' alternates, "
            "which keeps escape practice dense while walking stays exercised."
        ),
    )
    parser.add_argument(
        "--approach-m",
        type=float,
        default=1.5,
        help="Walk-in start distance upstream of the pocket [m].",
    )
    parser.add_argument(
        "--down-seconds",
        type=float,
        default=2.0,
        help=(
            "How long the robot may stay off its feet before the episode "
            "ends. 0 lets it keep trying for the whole episode."
        ),
    )
    parser.add_argument(
        "--mpm-particles-per-cell",
        type=float,
        default=3.0,
        help=(
            "MPM grid cells sized at this many particle pitches per axis. "
            "3.0 reproduces the calibration (37.5 mm voxel on a 12.5 mm bed). "
            "Raising it coarsens the grid and cuts cost as the cube, at the "
            "price of not resolving features thinner than one voxel."
        ),
    )
    parser.add_argument(
        "--loose-cap-m",
        type=float,
        default=0.025,
        help=(
            "Thickness of the loose surface layer [m], 07's loose_surface "
            "profile applied from the bed top. 0.025 matches the calibration "
            "beds; the runs up to 2026-09-11 used a hard-coded 0.08."
        ),
    )
    parser.add_argument(
        "--soil-yield-scale",
        type=float,
        default=1.0,
        help=(
            "Multiplier on the bed's yield pressure after the regional "
            "calibration. 1.0 is the calibrated loose soil; 2.0 is firm "
            "regolith (MER wheel load carried at ~25 mm instead of ~80 mm)."
        ),
    )
    parser.add_argument(
        "--soil-yield-dr",
        type=float,
        nargs=2,
        default=None,
        metavar=("LO", "HI"),
        help=(
            "Per-env domain randomisation of the yield pressure: each reset "
            "draws a log-uniform multiplier in [LO, HI] on top of "
            "--soil-yield-scale (0.5 2 spans loose to firm regolith)."
        ),
    )
    parser.add_argument(
        "--soil-mix-dr",
        type=float,
        nargs=3,
        default=None,
        metavar=("YIELD_HI", "YOUNG_HI", "COHESION_HI_PA"),
        help=(
            "Per-env soil blend: each reset draws t in [0, 1] and sets yield "
            "x(1+t(YIELD_HI-1)), Young x(1+t(YOUNG_HI-1)), cohesion t*COHESION_HI_PA, "
            "i.e. anywhere between the calibrated sand (S1) and the firm end "
            "(2 2 1000 = the typical-soil S2 condition). Stacks on --soil-yield-dr; "
            "overrides --soil-cohesion-pa per env."
        ),
    )
    parser.add_argument(
        "--soil-mix-prob",
        type=float,
        default=None,
        help=(
            "With --soil-mix-dr: draw the firm end (t = 1) with this probability "
            "and the calibrated sand (t = 0) otherwise, instead of a uniform t."
        ),
    )
    parser.add_argument(
        "--soil-young-scale",
        type=float,
        default=1.0,
        help="Multiplier on the bed's Young's modulus after the regional calibration.",
    )
    parser.add_argument(
        "--soil-cohesion-pa",
        type=float,
        default=0.0,
        help=(
            "Deviatoric yield stress of the bed [Pa], its cohesion. 0 is the calibrated "
            "cohesionless team soil; Mars soils measured in situ show 0.2-3 kPa."
        ),
    )
    parser.add_argument(
        "--soil-tensile-yield-ratio",
        type=float,
        default=0.0,
        help="Tensile yield of the bed as a fraction of its yield pressure [-]. 0 is the team soil.",
    )
    parser.add_argument(
        "--walk-track-weight",
        type=float,
        default=2.0,
        help="walk: weight of the velocity-tracking term. Every round so far traded speed away (86 -> 64 % over 75 iterations under the anchor), so this is the knob to raise.",
    )
    parser.add_argument(
        "--walk-lateral-weight",
        type=float,
        default=0.5,
        help="walk: weight on |v_y|; the heading command already holds the line, so 0 is a legitimate setting.",
    )
    parser.add_argument(
        "--scan-source",
        choices=("dtm", "surface"),
        default="dtm",
        help="Height-scan source: 'dtm' = rigid terrain under the sand (as trained; leaks sand thickness on irregular beds); 'surface' = topmost material point per cell = real elevation-sensor parity.",
    )
    parser.add_argument(
        "--scan-surface-offset",
        type=float,
        default=SOIL_SURFACE_OFFSET_M,
        help=(
            "Height [m] above the DTM that the policy's height scan treats as the ground. The "
            "default is the undisturbed sand surface; walking feet sit 250-350 mm into it, so the "
            "torso reads about 0.25 m lower than on the rigid ground the walker was trained on."
        ),
    )
    parser.add_argument(
        "--walk-track-window-s",
        type=float,
        default=0.0,
        help=(
            "walk: time constant [s] of an exponential average of the body velocity that the tracking "
            "and lateral terms read; 0 reads the instantaneous velocity. On sand the torso speed swings "
            "with every step, and a Gaussian kernel of the instantaneous error charges that swing, so a "
            "smaller, slower gait scores higher. 0.5 covers a stride (~0.55 s at 3.6 steps/s)."
        ),
    )
    parser.add_argument(
        "--walk-track-width",
        type=float,
        default=0.25,
        help=(
            "walk: width [m/s] of the velocity-tracking kernel. At 0.25 against a 0.3 m/s command, "
            "walking at 85 %% of it costs 3 %% of the term."
        ),
    )
    parser.add_argument(
        "--stagger-episodes",
        action="store_true",
        help=(
            "Start each env's first episode at a random step count so time-outs are staggered. "
            "Without it every env resets on the same step and a 64-step rollout holds one slice of "
            "an 8 s episode, so successive PPO batches alternate between the start ramp and the late "
            "overshoot (v8's value loss spiked once per episode and never settled). Training only."
        ),
    )
    parser.add_argument(
        "--walk-onfeet",
        choices=("surface", "feet"),
        default="surface",
        help=(
            "walk: how 'on its feet' is judged. surface: every non-foot link 0.12 m above the "
            "undisturbed sand surface (the escape tasks' test). feet: the lowest non-foot link at "
            "least --walk-knee-over-foot-m above the lowest foot, which does not depend on how deep "
            "the feet sink. Measured: the surface test is false on 13-23 %% of a full-speed gait's "
            "steps (deep steps bring the knees near the surface) and gates alive and both tracking "
            "terms, so a 57 %% gait out-earned the 104 %% one by 22 %% per step."
        ),
    )
    parser.add_argument(
        "--walk-avg-speed-weight",
        type=float,
        default=0.0,
        help=(
            "walk: weight of a term that tracks the episode's AVERAGE forward speed (ground covered "
            "along the start heading / time since the start) to the command. The instantaneous term "
            "is satisfied by a walk that settles at the command after a 3 s start, which covers ~80 %% "
            "of the commanded distance; this one pays for making the start up. 0 disables."
        ),
    )
    parser.add_argument(
        "--walk-avg-speed-width",
        type=float,
        default=0.1,
        help="walk: width [m/s] of the average-speed kernel.",
    )
    parser.add_argument(
        "--walk-avg-speed-after-s",
        type=float,
        default=1.0,
        help="walk: seconds into the episode before the average-speed term is paid (the first second is a standing start).",
    )
    parser.add_argument(
        "--walk-knee-over-foot-m",
        type=float,
        default=0.20,
        help="walk, --walk-onfeet feet: required height of the lowest non-foot link over the lowest foot [m].",
    )
    parser.add_argument(
        "--walk-air-penalty",
        type=float,
        default=0.0,
        help=(
            "walk: per-step cost while BOTH feet are more than 30 mm above the soil "
            "under them -- 51's airborne test, priced in training. The on_feet gate "
            "is a posture test (knee over foot) and stays true mid-leap, so nothing "
            "else in the walk reward sees flight; a low-gravity policy bounds at "
            "34 %% airtime against 51's 5 %% ceiling. 0 disables (team default)."
        ),
    )
    parser.add_argument(
        "--walk-foot-balance-penalty",
        type=float,
        default=0.0,
        help=(
            "walk: cost on the absolute difference of the two feet's contact "
            "shares (EMA over ~1 s). Kills single-foot hopping (one foot never "
            "touching reads ~0.5) while leaving alternating steps and two-foot "
            "bounds alone (both symmetric). 0 disables (team default)."
        ),
    )
    parser.add_argument("--command-y", type=float, default=0.0)
    parser.add_argument("--command-yaw-rate", type=float, default=0.0)
    parser.add_argument(
        "--walk-command-mode",
        choices=("hold", "omni", "fixed", "waypoint"),
        default="hold",
        help="walk: 'hold' walks a fixed forward command with the heading PI; 'omni' samples a (vx, vy, yaw-rate) command per episode and tracks it (heading PI off); 'waypoint' follows a path of world-XY targets (pure-pursuit heading through the same PI) and brakes to a stop at the last one.",
    )
    parser.add_argument(
        "--waypoint-dwell",
        type=str,
        default=None,
        help="waypoint mode: 'idx:sec;idx:sec' or 'idx:min-max' (seconds drawn per episode) -- on reaching waypoint idx the command is held at zero for that long before the course advances (slope course task).",
    )
    parser.add_argument(
        "--waypoint-dwell-pick",
        type=str,
        default="",
        help="waypoint mode: comma list of --waypoint-dwell indices of which one, drawn uniformly per episode, is the dwell (e.g. '2,3,4').",
    )
    parser.add_argument(
        "--waypoint-goal-miss-penalty",
        type=float,
        default=0.0,
        help="waypoint mode: per-step cost per metre the torso is outside --waypoint-radius of the goal while on the last leg (any speed). 0 disables.",
    )
    parser.add_argument(
        "--waypoint-dwell-drift-penalty",
        type=float,
        default=0.0,
        help="waypoint mode: per-step cost per metre the torso has drifted from where it stopped, while a dwell timer runs. 0 disables.",
    )
    parser.add_argument(
        "--waypoint-jitter-m",
        type=float,
        nargs=2,
        default=None,
        help="waypoint mode: per-episode uniform offset [+-lateral, +-along] m (course frame) added to every waypoint but the first (anti-overfitting: no two episodes share a course).",
    )
    parser.add_argument(
        "--waypoint-cross-track-penalty",
        type=float,
        default=0.0,
        help="waypoint mode: per-step cost per metre of torso distance from the current course leg (previous -> target waypoint). 0 disables.",
    )
    parser.add_argument(
        "--waypoint-curve-prob",
        type=float,
        default=0.0,
        help="waypoint mode: probability that an episode bends the course into an S-curve (sinusoidal offsets) instead of the V/W from --waypoint-zigzag-m.",
    )
    parser.add_argument(
        "--waypoint-straight-prob",
        type=float,
        default=0.0,
        help="waypoint mode: probability that an episode keeps the straight course instead of the V/W bend from --waypoint-zigzag-m.",
    )
    parser.add_argument(
        "--waypoint-shape",
        default="mix",
        help="waypoint mode: force one course family (straight, S, V or W; needs --waypoint-zigzag-m > 0), or a comma "
        "list assigned to env e as list[e %% len]; mix draws from the probabilities above.",
    )
    parser.add_argument(
        "--waypoint-zigzag-m",
        type=float,
        default=0.0,
        help="waypoint mode: bend the course per episode into a V (apex at the middle waypoint) or W (alternating, needs >=5 points) with lateral offsets of 0.5-1x this amplitude [m], random side. 0 disables.",
    )
    parser.add_argument(
        "--waypoint-rotate-deg",
        type=float,
        default=0.0,
        help="waypoint mode: per-episode rotation of the whole course about the first waypoint, uniform in [-deg, +deg] (diagonal descents). 0 disables.",
    )
    parser.add_argument(
        "--waypoint-speed-range",
        type=float,
        nargs=2,
        default=None,
        help="waypoint mode: draw the cruise speed per episode from [min, max] m/s instead of the fixed --command-x.",
    )
    parser.add_argument(
        "--walk-stop-frac",
        type=float,
        default=0.0,
        help="walk/hold: probability that a command segment is a STOP (command [0,0,0]); 0 = off.",
    )
    parser.add_argument(
        "--walk-stop-resample-seconds",
        type=float,
        default=0.0,
        help="walk/hold: redraw the stop/walk gate every this many seconds within an episode; 0 = per episode only.",
    )
    parser.add_argument(
        "--walk-stand-still-weight",
        type=float,
        default=0.0,
        help="walk/hold: penalty weight on body speed + joint motion during STOP segments (needs --walk-stop-frac).",
    )
    parser.add_argument(
        "--walk-stand-still-qd-weight",
        type=float,
        default=0.02,
        help="coefficient on mean |joint velocity| inside the stand-still term (0.02 was too weak to stop marching in place).",
    )
    parser.add_argument("--scan-dropout", type=float, default=0.0,
                        help="fraction of height-scan cells blinded per episode (sensor occlusion model); 0 = off")
    parser.add_argument("--scan-dropout-mode", choices=("cell", "block"), default="cell",
                        help="'cell' = random cells, 'block' = one contiguous rectangle (lens smear)")
    parser.add_argument("--push-interval-s", type=float, default=0.0,
                        help="mean interval of random horizontal root velocity kicks [s]; 0 = off")
    parser.add_argument("--push-dv-max", type=float, default=1.5, help="max kick magnitude [m/s] (min 0.3)")
    parser.add_argument("--walk-cmd-vx-min", type=float, default=0.2)
    parser.add_argument("--walk-cmd-vx-max", type=float, default=0.4)
    parser.add_argument("--walk-cmd-vy-max", type=float, default=0.3)
    parser.add_argument("--walk-cmd-yaw-max", type=float, default=0.3)
    parser.add_argument(
        "--waypoints",
        type=str,
        default=None,
        help="waypoint mode: world-XY targets as 'x1,y1;x2,y2;...' [m]. The robot pure-pursues each in turn and stops at the last.",
    )
    parser.add_argument(
        "--waypoint-radius",
        type=float,
        default=0.5,
        help="waypoint mode: advance to the next target once the torso is within this planar distance [m].",
    )
    parser.add_argument(
        "--waypoint-creep",
        type=float,
        default=0.1,
        help="waypoint mode: floor [m/s] of the ramped-down command when approaching a dwell waypoint (keeps the walker from stalling outside the radius).",
    )
    parser.add_argument(
        "--waypoint-creep-goal",
        action="store_true",
        help="waypoint mode: apply --waypoint-creep to the final-target ramp as well (training runs so far ramped the goal command to zero).",
    )
    parser.add_argument(
        "--waypoint-brake-radius",
        type=float,
        default=1.0,
        help="waypoint mode: start ramping the forward command down this far [m] before the final target, reaching zero at --waypoint-radius.",
    )
    parser.add_argument(
        "--waypoint-lookahead",
        type=float,
        default=0.6,
        help="waypoint mode: aim at the first path point at least this far ahead [m] (pure-pursuit lookahead).",
    )
    parser.add_argument(
        "--waypoint-yaw-clip",
        type=float,
        default=0.45,
        help="waypoint mode: clip on the yaw-rate command [rad/s]; keep near what the walker tracks (~0.3) to avoid overshoot/wind-up.",
    )
    parser.add_argument(
        "--waypoint-end-on-goal",
        action="store_true",
        help="waypoint mode: end the episode when the last waypoint is reached (clean recordings; the goal is latched to zero command either way).",
    )
    parser.add_argument(
        "--waypoint-end-on-hold",
        type=float,
        default=0.0,
        help="waypoint mode: end the episode once the goal hold has stayed within --waypoint-end-on-hold-drift for this many seconds [s] (0 = off; eval/recording only -- ending on success starves the alive reward in training).",
    )
    parser.add_argument(
        "--waypoint-end-on-hold-drift",
        type=float,
        default=0.3,
        help="waypoint mode: drift limit [m] for --waypoint-end-on-hold; a breach re-anchors and restarts the hold timer.",
    )
    parser.add_argument(
        "--walk-reward-mode",
        choices=("additive", "multiplicative", "still"),
        default="additive",
        help=(
            "walk: how the tracking terms combine. 'additive' (default) sums "
            "speed, heading and lateral so a good one offsets a bad one; "
            "'multiplicative' multiplies speed x heading x no-slide x upright "
            "so any single low factor collapses the tracking reward."
        ),
    )
    parser.add_argument(
        "--anchor-checkpoint",
        type=Path,
        default=None,
        help="walk: frozen policy whose actions the reward anchors to (the pretrained walker).",
    )
    parser.add_argument(
        "--anchor-weight",
        type=float,
        default=0.0,
        help="walk: weight on the squared action distance to the anchor policy; 0 disables.",
    )
    parser.add_argument(
        "--no-heading-hold",
        dest="heading_hold",
        action="store_false",
        help="walk: leave the yaw-rate command at zero instead of steering back to the start heading.",
    )
    parser.add_argument(
        "--heading-gain",
        type=float,
        default=0.5,
        help="walk: yaw-rate command per radian of heading error [1/s]; IsaacLab's 0.5.",
    )
    parser.add_argument(
        "--heading-ki",
        type=float,
        default=0.0,
        help="walk: integral gain on the heading error [1/s^2]; 0 keeps the pure P controller the walker was trained with.",
    )
    parser.add_argument(
        "--walk-yaw-deg",
        type=float,
        default=0.0,
        help="walk: heading at spawn [deg about +z]; the command points this way.",
    )
    parser.add_argument(
        "--walk-yaw-jitter-deg",
        type=float,
        default=0.0,
        help="walk: per-reset uniform jitter on --walk-yaw-deg [deg]; 0 keeps the fixed heading.",
    )
    parser.add_argument(
        "--walk-fall-penalty",
        type=float,
        default=0.0,
        help="walk: one-off reward subtracted on the step the robot falls.",
    )
    parser.add_argument(
        "--walk-overspeed-penalty",
        type=float,
        default=0.0,
        help="walk: per-step cost per m/s of forward speed above the command + 0.05 m/s.",
    )
    parser.add_argument(
        "--terrain-slope-scale",
        type=float,
        default=1.0,
        help="Scale the DTM relief about the site height (slope curriculum: tan(slope) x k); 1 keeps the real terrain.",
    )
    parser.add_argument(
        "--no-target-clamp",
        dest="target_clamp",
        action="store_false",
        help="Debug: let joint targets pass the joint limits, as 07 does.",
    )
    parser.add_argument(
        "--window-center",
        choices=("feet", "root"),
        default="feet",
        help="Debug: what the soil window follows; 'root' is 07's arrangement.",
    )
    parser.add_argument(
        "--soil-material",
        choices=("auto", "gusev_center"),
        default="auto",
        help="Which regional soil to lay: the terrain USD's own (auto) or the gusev_center soil every run before 2026-09-14 used.",
    )
    parser.add_argument(
        "--snapshot-mpm-state",
        choices=("sanitized", "fresh", "stored"),
        default="sanitized",
        help=(
            "What to do with the MPM state stored in the snapshot: reset it on "
            "particles whose Jp or elastic-strain determinant is more than 0.5 "
            "from 1 (default), on every particle, or keep it as stored (the "
            "behaviour before 2026-09-16, which ejects corrupt particles)."
        ),
    )
    parser.add_argument(
        "--fallen-states",
        type=Path,
        default=None,
        help=(
            "npz of harvested fallen states for --task recover "
            "(56_fall_harvest.py). Episodes sample one of its settled "
            "falls as the initial robot state. Required for that task."
        ),
    )
    parser.add_argument(
        "--stand-pose",
        type=Path,
        default=None,
        help=(
            "npz of the team standard STAND pose (joint angles under the "
            "walker at zero command). With --recover-stand-frac it seeds "
            "the already-standing share of the initial states."
        ),
    )
    parser.add_argument(
        "--recover-stand-frac",
        type=float,
        default=0.25,
        help=(
            "Share of recover episodes that start from the STAND pose "
            "instead of a fallen one [0..1]. The FSM hands this mode the "
            "robot from STAND, so a policy that has only ever seen the "
            "floor would be out of distribution the moment it is switched "
            "in while still upright; the team interface asks for 20-30 %."
        ),
    )
    parser.add_argument(
        "--recover-mirror-states",
        type=float,
        default=0.0,
        help=(
            "Share of fallen starts that use the left-right mirror of the "
            "drawn state [0..1]. 1.0 scores a policy on the mirrored set "
            "(left and right falls exchanged); a share in between adds the "
            "mirrored poses to training. 0 leaves the reset untouched."
        ),
    )
    parser.add_argument(
        "--recover-state-index",
        type=int,
        default=-1,
        help=(
            "Force every reset to one fallen state by index instead of "
            "sampling [-1 = sample]. For paired comparisons: two runs that "
            "differ in one setting have to start from the same body on the "
            "same bed, or the difference between them is the draw. Also "
            "suppresses the STAND share, since that is a different start."
        ),
    )
    parser.add_argument(
        "--recover-lift-m",
        type=float,
        default=0.05,
        help=(
            "Torso height above the pristine sand surface at reset [m]. "
            "The harvested states rest in a dimple they dug themselves; "
            "re-seating that pose on an undisturbed bed would start the "
            "body interpenetrating the sand and kick particles on step 1. "
            "Starting just clear of the surface lets it settle instead."
        ),
    )
    parser.add_argument(
        "--recover-stand-height-m",
        type=float,
        default=0.70,
        help=(
            "Torso height above the sand that counts as standing [m]. "
            "0.70 is the team FSM detector; the walker holds 0.73-0.75."
        ),
    )
    parser.add_argument(
        "--recover-stand-tilt-rad",
        type=float,
        default=0.20,
        help='Body tilt from upright that still counts as standing [rad].',
    )
    parser.add_argument(
        "--recover-stand-seconds",
        type=float,
        default=0.5,
        help=(
            "How long the standing state must hold before the episode is "
            "a success [s]. The team exit condition is 0.5 s -- long "
            "enough that a body flying through upright does not count."
        ),
    )
    parser.add_argument(
        "--recover-travel-end-m",
        type=float,
        default=0.0,
        help=(
            "End the recover episode, as a failure, once the torso is this "
            "far from where it started [m; 0 = off]. The chain test counts "
            "a robot that leaves the rigid patch as a failure; this puts the "
            "same boundary into training, whose patches have no edge."
        ),
    )
    parser.add_argument(
        "--recover-bury-m",
        type=float,
        default=-0.40,
        help=(
            "Torso height above the sand below which the episode ends as "
            "buried [m]. Must sit clear below the start state: the "
            "harvested falls bottom out at -0.21 m, so -0.40 reads as "
            "sinking rather than as lying down."
        ),
    )
    parser.add_argument(
        "--recover-rise-weight",
        type=float,
        default=4.0,
        help="Payment for new height gained toward standing, per unit of the "
        "fallen-to-standing span.",
    )
    parser.add_argument(
        "--recover-height-start-m",
        type=float,
        default=0.0,
        help=(
            "Torso height the success test starts at during training [m], "
            "rising to --recover-stand-height-m over "
            "--recover-curriculum-steps; 0 disables the schedule. Zero "
            "successes came out of 201 iterations at the team bar, so the "
            "terminal bonus never entered an update. Evaluation never sets "
            "this -- the reported bar is always the team's."
        ),
    )
    parser.add_argument(
        "--recover-curriculum-steps",
        type=float,
        default=0.0,
        help="Env-steps over which the success bar rises [0 = no schedule].",
    )
    parser.add_argument(
        "--recover-settle-seconds",
        type=float,
        default=0.5,
        help=(
            "Window after reset during which the body is still sinking to "
            "its rest [s]; progress is not paid and the best-height latch "
            "follows the body down. The reset probe measures the settle at "
            "about 0.5 s."
        ),
    )
    parser.add_argument(
        "--recover-success-bonus",
        type=float,
        default=50.0,
        help=(
            "One-off payment the first time the standing state is held. Must "
            "be comparable to the per-step stream over an episode or it "
            "cannot move the optimum: at 10 against a ~450 return it was 2 %."
        ),
    )
    parser.add_argument(
        "--recover-height-weight",
        type=float,
        default=1.5,
        help=(
            "Payment per step for the posture held, as height fraction TIMES "
            "uprightness. Pays the level rather than the progress, so holding "
            "a raised posture is worth something once no new height is being "
            "gained -- but as a product, so a half-risen crouch cannot "
            "approximate standing."
        ),
    )
    parser.add_argument(
        "--recover-action-weight",
        type=float,
        default=0.01,
        help=(
            "Action magnitude penalty for the recovery task. A fifth of the "
            "walking value: getting off the floor needs large joint motion, "
            "and at the walking weight the penalties outweighed everything "
            "the task paid, which the 26-iteration check measured as a "
            "policy learning to lie still."
        ),
    )
    parser.add_argument(
        "--recover-action-rate-weight",
        type=float,
        default=0.01,
        help="Action-rate penalty for the recovery task (walking uses 0.05).",
    )
    parser.add_argument(
        "--recover-joint-speed-weight",
        type=float,
        default=0.0005,
        help=(
            "Joint speed penalty for the recovery task. Rolling and kipping "
            "are fast by nature, so this only discourages buzzing."
        ),
    )
    parser.add_argument(
        "--recover-still-weight",
        type=float,
        default=0.0,
        help=(
            "Recovery task: payment per step for posture x exp(-(root planar speed / width)^2), "
            "i.e. for standing where the robot got up instead of hopping away. 0 = off (as to date)."
        ),
    )
    parser.add_argument(
        "--recover-still-width",
        type=float,
        default=1.0,
        help="Speed scale of --recover-still-weight [m/s].",
    )
    parser.add_argument(
        "--recover-home-weight",
        type=float,
        default=0.0,
        help=(
            "Payment for standing up where it fell, per step: posture x "
            "exp(-(travel / --recover-home-width)^2) with travel the planar "
            "distance of the torso from its position at reset [0 = off]."
        ),
    )
    parser.add_argument(
        "--recover-home-width",
        type=float,
        default=1.5,
        help="Distance scale of --recover-home-weight [m].",
    )
    parser.add_argument(
        "--recover-limp-steps",
        type=int,
        default=0,
        help=(
            "Recover task: control steps after a fallen start during which the "
            "joint targets follow the current joint positions (damping only), so "
            "the body settles before the policy acts [0 = off; 50 = 1.0 s]. "
            "Use the value the get-up policy was trained with."
        ),
    )
    parser.add_argument(
        "--recover-overspeed-weight",
        type=float,
        default=0.0,
        help=(
            "Cost per step on the root's planar speed above "
            "--recover-overspeed-mps, squared [0 = off]."
        ),
    )
    parser.add_argument(
        "--recover-overspeed-mps",
        type=float,
        default=1.5,
        help="Root planar speed above which --recover-overspeed-weight applies [m/s].",
    )
    parser.add_argument(
        "--recover-hold-weight",
        type=float,
        default=0.0,
        help=(
            "Payment for holding the stand, per step: a height ramp from "
            "5 cm under the stand bar to 5 cm over it, times "
            "exp(-(tilt / --recover-hold-tilt-width)^2), times the still "
            "kernel of --recover-still-width [0 = off]."
        ),
    )
    parser.add_argument(
        "--recover-hold-tilt-width",
        type=float,
        default=0.24,
        help="Tilt scale of --recover-hold-weight [rad]; 0.24 pays 0.5 at the 0.20 rad gate.",
    )
    parser.add_argument(
        "--recover-upright-weight",
        type=float,
        default=1.0,
        help='Payment for being near upright, per step, scaled to [0, 1].',
    )
    parser.add_argument("--site-xy", type=float, nargs=2, default=(0.0, 0.0))
    parser.add_argument("--snapshot-path", type=Path, default=DEFAULT_SNAPSHOT)
    parser.add_argument(
        "--terrain-usd",
        type=Path,
        default=Path("terrain/mars_terrain/mars_real_terrain_env/usd/crop30m")
        / "gusev_spirit_center_columbia_hills_1024px_stride2_crop30m_r530c380_env.usd",
        help="Env USD whose DTM the snapshot was made on (patch + scan source).",
    )
    parser.add_argument("--smoke", action="store_true")
    return parser.parse_args(extra if extra is not None else [])


def main() -> None:
    args = build_args(sys.argv[1:])
    env = EscapeEnvVec(args)
    obs = env.reset_all()
    print(f"obs shape: {tuple(obs.shape)}")
    if args.smoke:
        import time

        for warm in range(3):
            env.step(0.1 * torch.randn(env.num_envs, ACTION_DIM, device=env.device))
        wp.synchronize()
        started = time.perf_counter()
        frames = 20
        escapes = 0
        for _ in range(frames):
            _, reward, done, info = env.step(
                0.1 * torch.randn(env.num_envs, ACTION_DIM, device=env.device)
            )
            escapes += int(info["escaped"].sum())
        wp.synchronize()
        dt = (time.perf_counter() - started) / frames
        feet = env.body_q_t[env.foot_ids_t.flatten(), 2].view(env.num_envs, 2)
        soil_top = env._initial_soil_top
        trapped = feet[:, env.trapped_index] - soil_top
        support = feet[:, env.support_index] - soil_top
        print(
            f"smoke: {frames} frames  {dt:.3f} s/frame  "
            f"{env.num_envs / dt:.1f} env-steps/s  reward[0]={float(reward[0]):+.3f}"
        )
        print(
            "  trapped foot vs soil top [mm]:",
            [int(1000 * v) for v in trapped.tolist()][:8],
        )
        print(
            "  support foot vs soil top [mm]:",
            [int(1000 * v) for v in support.tolist()][:8],
        )
        print(
            "  support local sink [mm]:",
            [int(1000 * v) for v in env._support_sink_m().tolist()][:8],
        )
        print(f"  escapes in smoke: {escapes}")


if __name__ == "__main__":
    main()
