"""C1 screen summary. Usage: c1_sum.py <label> [<label> ...]  (reads ~/claude_stab/speed/c1s_<label>/)
Per label: P (10 kg x 9 PS COM) ok counts on uneven / bars, failing COMs; L ok per delay x terrain; LP ok; flat peak
mean / min (vx_peak, 6 noise seeds), held mean, falls / self-contacts; min same-side wheel-centre gap (FK, t >= 1 s) on
flat (F) and on unloaded 0 ms rough (L l0) runs. ok = completed, no fall, no self-contact, no body contact."""
import glob
import json
import os
import sys

import mujoco
import numpy as np

H = os.path.expanduser("~/claude_stab")
m = mujoco.MjModel.from_xml_path(f"{H}/rith/xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml")
d = mujoco.MjData(m)
LEGS = ("FL", "FR", "RL", "RR")
ADR = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{l}_{p}_joint")]
       for l in LEGS for p in ("hip", "thigh", "calf", "wheel")]
WB = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{l}_wheel") for l in LEGS]
POS = ("c0", "x+7", "x-7", "y+7", "y-7", "cFL", "cFR", "cRL", "cRR")


def min_gap(p):
    z = np.load(os.path.join(p, "timeseries.npz"))
    q = z["jpos"][z["t"] >= z["t"][0] + 1.0]
    g = np.inf
    for row in q:
        d.qpos[:] = m.qpos0
        d.qpos[ADR] = row
        mujoco.mj_kinematics(m, d)
        x = [d.xpos[b] for b in WB]
        g = min(g, np.linalg.norm(x[0] - x[2]), np.linalg.norm(x[1] - x[3]))
    return 1000 * g


def load(o, name):
    try:
        return json.load(open(os.path.join(o, name, "metrics.json")))["metrics"]
    except Exception:                                                   # noqa: BLE001
        return None


def ok(me):
    return bool(me) and bool(me.get("completed")) and not me.get("fell") and not me.get("self_collision") \
        and not me.get("body_contact")


for lab in sys.argv[1:]:
    o = f"{H}/speed/c1s_{lab}"
    n = len(glob.glob(f"{o}/*/metrics.json"))
    print(f"=== {lab}   ({n}/90 runs)")
    for tt in ("uneven", "bars"):
        res = {p: [load(o, f"P__{p}__{tt}__s{s}") for s in range(3)] for p in POS}
        tot = sum(ok(me) for v in res.values() for me in v)
        bad = " ".join(f"{p}:{sum(ok(me) for me in v)}" for p, v in res.items() if sum(ok(me) for me in v) < 3)
        print(f"  P {tt:6s} {tot:2d}/27   short: {bad}")
    line = []
    for tt in ("uneven", "bars"):
        for lat in (0, 10, 20):
            line.append(f"{tt[:3]} {lat:2d}ms {sum(ok(load(o, f'L__l{lat}__{tt}__s{s}')) for s in range(3))}/3")
    print("  L  " + " | ".join(line))
    lp = sum(ok(load(o, f"LP__{p}__{tt}__s{s}")) for p in ("c0", "cFL") for tt in ("uneven", "bars") for s in range(3))
    print(f"  LP 20 ms + c0/cFL {lp}/12")
    f = [load(o, f"F__flat__s{s}") for s in range(6)]
    f = [me for me in f if me]
    if f:
        pk = [me.get("vx_peak") or np.nan for me in f]
        hd = [me.get("vx_held") or np.nan for me in f]
        print(f"  F  peak mean {np.nanmean(pk):.3f} min {np.nanmin(pk):.3f}  held {np.nanmean(hd):.3f}  "
              f"falls {sum(bool(me.get('fell')) for me in f)} self {sum(bool(me.get('self_collision')) for me in f)}  n {len(f)}")
    gf = [min_gap(p) for p in sorted(glob.glob(f"{o}/F__flat__s*")) if os.path.exists(f"{p}/timeseries.npz")]
    gr = {tt: [min_gap(p) for p in sorted(glob.glob(f"{o}/L__l0__{tt}__s*")) if os.path.exists(f"{p}/timeseries.npz")]
          for tt in ("uneven", "bars")}
    print("  gap mm (min same-side, unloaded 0 ms): flat " + (f"{min(gf):.1f}" if gf else "-") + "  " +
          "  ".join(f"{tt} {min(v):.1f}" if v else f"{tt} -" for tt, v in gr.items()))
print("C1SUM_DONE")
