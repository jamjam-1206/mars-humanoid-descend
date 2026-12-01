"""Move a settled walk snapshot to another terrain/site.

Walk resets re-seat the bed lattice on the DTM and start MPM state fresh, so
a snapshot only has to supply a lattice laid on the target terrain plus a
standing pose. This translates the source block by (dst_site - src_site) and
re-lays every height on the target DTM, keeping each particle's height above
the ground it was spawned on.

Usage:
    python terrain/scripts/60_relocate_snapshot.py SRC.pkl SRC_TERRAIN.usd SRC_X SRC_Y DST_TERRAIN.usd DST_X DST_Y OUT.pkl
"""

import importlib.util
import pickle
import sys
from pathlib import Path

import numpy as np

spec = importlib.util.spec_from_file_location("m07", Path(__file__).with_name("07_h1_mars_newton.py"))
M = importlib.util.module_from_spec(spec)
sys.modules["m07"] = M
spec.loader.exec_module(M)

src_pkl, src_usd, sx, sy, dst_usd, tx, ty, out = sys.argv[1:9]
delta = np.array([float(tx) - float(sx), float(ty) - float(sy)])
Hs, sdx, sdy = M.load_terrain_grid(Path(src_usd))
Hd, ddx, ddy = M.load_terrain_grid(Path(dst_usd))


def relay(p):
    p = np.array(p, dtype=np.float32, copy=True)
    zs = M.sample_height_numpy(Hs, sdx, sdy, p[:, 0], p[:, 1])
    p[:, 0] += delta[0]
    p[:, 1] += delta[1]
    p[:, 2] += M.sample_height_numpy(Hd, ddx, ddy, p[:, 0], p[:, 1]) - zs
    return p


snap = pickle.load(open(src_pkl, "rb"))
snap["particle_q"] = relay(snap["particle_q"])
snap["reference_q"] = relay(snap["reference_q"])
# Rigid bodies move as one: shift by the ground change under the root.
root_new = relay(snap["joint_q"][None, :3])[0]
shift = root_new - snap["joint_q"][:3]
snap["joint_q"] = snap["joint_q"].copy()
snap["joint_q"][:3] = root_new
snap["body_q"] = snap["body_q"].copy()
snap["body_q"][:, :3] += shift
with open(out, "wb") as stream:
    pickle.dump(snap, stream)
print(f"relocated by {delta} root z {shift[2]:+.2f} -> {out}")
