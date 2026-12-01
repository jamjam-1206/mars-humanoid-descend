# Copyright (c) 2022-2026, The Isaac Lab Project Developers (https://github.com/isaac-sim/IsaacLab/blob/main/CONTRIBUTORS.md).
# All rights reserved.
#
# SPDX-License-Identifier: BSD-3-Clause

"""Open a demo USD in the Isaac Sim GUI, look through /root/DemoCamera, and press play.

25_open_usd.py leaves the viewer on Kit's default camera (near the origin, under
a 10 m-high terrain) with the timeline stopped. This sets the active viewport
camera to the one 57_demo_polish.py placed and starts looping playback.

Usage
-----
    python terrain/scripts/58_open_demo.py terrain/output/.../attempt_00_space.usd
"""

from __future__ import annotations

import argparse
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("stage", type=Path, help="USD file to open.")
parser.add_argument("--camera", type=str, default="/root/DemoCamera")
AppLauncher.add_app_launcher_args(parser)
args_cli = parser.parse_args()
args_cli.headless = False
if not getattr(args_cli, "visualizer", None):
    args_cli.visualizer = ["kit"]

app_launcher = AppLauncher(args_cli)
simulation_app = app_launcher.app

import omni.timeline  # noqa: E402
import omni.usd  # noqa: E402


def main() -> None:
    stage_path = args_cli.stage.expanduser().resolve()
    if not stage_path.is_file():
        raise FileNotFoundError(stage_path)
    context = omni.usd.get_context()
    opened = context.open_stage(str(stage_path))
    print(f"\n  opened: {stage_path}  (ok={opened})")
    for _ in range(30):  # let the stage and viewport settle
        simulation_app.update()
    try:
        from omni.kit.viewport.utility import get_active_viewport

        vp = get_active_viewport()
        if context.get_stage().GetPrimAtPath(args_cli.camera):
            vp.camera_path = args_cli.camera
            print(f"  camera: {args_cli.camera}")
        else:
            print(f"  camera {args_cli.camera} not in stage; keeping the default")
    except Exception as exc:  # viewport API differs across Kit versions; the stage still opens
        print(f"  could not set camera: {exc}")
    tl = omni.timeline.get_timeline_interface()
    tl.set_looping(True)
    tl.play()
    print("  playing (looping).\n")
    while simulation_app.is_running():
        simulation_app.update()
    simulation_app.close()


if __name__ == "__main__":
    main()
