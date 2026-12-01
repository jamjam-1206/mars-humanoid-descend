# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Polish a 52_space_wrapper output for Isaac Sim: usable light levels and a demo camera.

52's light intensities (sun 3, dome 800 on a near-black starfield) read as an
unlit scene in Isaac Sim's RTX path, and Kit's default camera sits near the
origin -- below a terrain that stands 10 m high at the jezero site. This edits
the wrapper layer in place:

* Sun -> 3000 (Isaac Lab's DistantLight default), warm colour kept; dome -> 1500
  so the starfield shows while contributing a little ambient.
* /root/DemoCamera: above and beside the spawn, looking down the course at its
  midpoint. The course is the recorder's env-local frame (spawn at the origin,
  z = world height), so the camera height comes from the recorded robot itself.
  58_open_demo.py makes it the active viewport camera and starts playback.

Usage
-----
    python terrain/scripts/57_demo_polish.py <attempt_00_space.usd> [--course "0,0;0.2,-4.5;0.4,-9.0"]
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from pxr import Gf, Sdf, Usd, UsdGeom, UsdLux


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", type=Path)
    parser.add_argument("--course", type=str, default="0,0;0.2,-4.5;0.4,-9.0", help="env-local waypoints x,y;...")
    parser.add_argument("--sun", type=float, default=3000.0)
    parser.add_argument("--dome", type=float, default=1500.0)
    parser.add_argument(
        "--terrain-usd", type=Path, default=None,
        help="Team Mars env USD to composite under the recording (its /World: terrain material + rocks). "
        "The recorder's flat-shaded DTM patch and ground box are hidden; geometry is the same height data.",
    )
    parser.add_argument(
        "--site-xy", type=float, nargs=2, default=(0.0, 0.0),
        help="--site-xy the recording was made with: the recording frame is world minus this.",
    )
    cli = parser.parse_args()

    stage = Usd.Stage.Open(str(cli.stage))
    sun = UsdLux.DistantLight(stage.GetPrimAtPath("/root/Sky/Sun"))
    if sun:
        sun.CreateIntensityAttr().Set(cli.sun)
    dome = UsdLux.DomeLight(stage.GetPrimAtPath("/root/Sky/Starfield"))
    if dome:
        dome.CreateIntensityAttr().Set(cli.dome)

    # Course geometry straight from the recorder's overlay (env-local xy,
    # z following the terrain): start height, midpoint and goal. Fall back to
    # --course at z=0 if the recording carries no overlay.
    pts3 = None
    wp_prim = stage.GetPrimAtPath("/root/course_waypoints")
    if wp_prim:
        pos = UsdGeom.PointInstancer(wp_prim).GetPositionsAttr().Get(Usd.TimeCode(stage.GetStartTimeCode()))
        if pos:
            pts3 = [(float(p[0]), float(p[1]), float(p[2])) for p in pos]
    if pts3 is None:
        pts3 = [tuple(float(v) for v in p.split(",")) + (0.0,) for p in cli.course.split(";") if p.strip()]
    z0 = pts3[0][2] + 1.0
    mid = pts3[len(pts3) // 2]
    goal = pts3[-1]
    # Downhill direction from start to goal; camera sits uphill-left of the
    # spawn, elevated, aimed at the course midpoint a little below the start.
    dx, dy = goal[0], goal[1]
    n = math.hypot(dx, dy) or 1.0
    dx, dy = dx / n, dy / n
    left = (-dy, dx)
    eye = Gf.Vec3d(-dx * 4.0 + left[0] * 6.0, -dy * 4.0 + left[1] * 6.0, z0 + 3.0)
    target = Gf.Vec3d(mid[0], mid[1], mid[2] + 0.8)

    if cli.terrain_usd is not None:
        terrain = cli.terrain_usd.expanduser().resolve()
        if not terrain.is_file():
            raise FileNotFoundError(terrain)
        xf_prim = UsdGeom.Xform.Define(stage, "/root/MarsTerrain")
        xf_prim.ClearXformOpOrder()
        xf_prim.AddTranslateOp().Set(Gf.Vec3d(-cli.site_xy[0], -cli.site_xy[1], 0.0))
        xf_prim.GetPrim().GetReferences().AddReference(terrain.as_posix(), "/World")
        for name in ("mesh_0", "box_1"):
            prim = stage.GetPrimAtPath(f"/root/geometry/{name}")
            if prim:
                UsdGeom.Imageable(prim).CreateVisibilityAttr().Set(UsdGeom.Tokens.invisible)
        print(f"[polish] terrain composite: {terrain.name} shifted by ({-cli.site_xy[0]:+.1f}, {-cli.site_xy[1]:+.1f}); recorder patch hidden")

    cam = UsdGeom.Camera.Define(stage, "/root/DemoCamera")
    cam.CreateFocalLengthAttr().Set(24.0)
    cam.CreateClippingRangeAttr().Set(Gf.Vec2f(0.05, 2000.0))
    xf = Gf.Matrix4d().SetLookAt(eye, target, Gf.Vec3d(0, 0, 1)).GetInverse()
    cam.ClearXformOpOrder()
    cam.AddTransformOp().Set(xf)
    stage.GetRootLayer().Save()
    print(f"[polish] sun={cli.sun} dome={cli.dome} camera eye={tuple(round(v, 2) for v in eye)} -> {tuple(round(v, 2) for v in target)} (z0={z0:.2f})")


if __name__ == "__main__":
    main()
