"""ChatGPT round 5 diagnostics: what happens in the ~1.2 s before a loaded fall.
Usage: fall_diag.py <case dir with timeseries.npz> [<case dir> ...]
Per 0.1 s: pitch (deg, + = nose down), pitch rate (deg/s), vx, front thigh / calf torque use = |tau| / available torque on the
judge's measured curve at that joint speed (thigh: min(38.71, 53.34 - 0.9759 w - 0.04997 w^2); knee: 2 x that curve at w / 2,
the knee's 2:1 gearing as implemented in teammate A's scripts/_actuator.py), front calf angle (rad), leg saturation flag, total GRF.
Joint order (deploy.yaml): FL hip/thigh/calf/wheel, FR ..., RL ..., RR ...
If the front legs are at ~100 % before the pitch diverges, more pitch penalty cannot help (ChatGPT)."""
import json
import os
import sys

import numpy as np

FL_THIGH, FL_CALF, FR_THIGH, FR_CALF = 1, 2, 5, 6


def thigh_avail(w):
    w = np.abs(w)
    return np.clip(np.minimum(38.71, 53.34 - 0.9759 * w - 0.04997 * w * w), 0.0, None)


def knee_avail(w):
    return 2.0 * thigh_avail(2.0 * np.abs(w))


for d in sys.argv[1:]:
    z = np.load(os.path.join(d, "timeseries.npz"))
    m = json.load(open(os.path.join(d, "metrics.json")))["metrics"]
    t, pitch = z["t"], np.degrees(z["pitch"])
    end = len(t) - 1
    if m.get("fell"):
        over = np.flatnonzero(pitch > 60)
        end = int(over[0]) if over.size else end
    t_end = t[end]
    print(f"== {d}  fell={m.get('fell')} cause={m.get('fall_cause')} dist={m.get('distance_m', 0):.1f} m")
    print("   t-end  pitch  rate   vx   | FLthigh FRthigh FLcalf FRcalf (|tau|/avail) | FLcalf q  FRcalf q | legsat  grf")
    rate = np.gradient(pitch, t)
    tau, w, q = z["tau"], z["jvel"], z["jpos"]
    for dt in np.arange(-1.2, 0.01, 0.1):
        i = int(np.searchsorted(t, t_end + dt))
        i = min(max(i, 0), end)
        use = [abs(tau[i, j]) / max(thigh_avail(w[i, j]), 1e-3) for j in (FL_THIGH, FR_THIGH)]
        use += [abs(tau[i, j]) / max(knee_avail(w[i, j]), 1e-3) for j in (FL_CALF, FR_CALF)]
        print(f"   {dt:+.1f}  {pitch[i]:+5.1f} {rate[i]:+6.0f} {z['vx'][i]:4.2f} | "
              + " ".join(f"{u * 100:6.0f}%" for u in use)
              + f" | {q[i, FL_CALF]:+.2f}  {q[i, FR_CALF]:+.2f} | {z['leg_sat'][i]:.2f} {z['grf_total'][i]:6.0f}")
