"""Does a policy step (lift wheels >= 30 mm) under ANY low-speed command? (26 Nov, Arm21Y design.) Judge-style evaluator,
measured law, obs-noise 1, seed 0, 8 s, last 5 s: per command, mean vx / vy / wz achieved, steps/s per wheel (lift-off
whose swing reaches >= 30 mm), lift share per wheel, scrub, roll. Usage (Mars): step_probe.py <out> <label>=<jit> [...]"""
import concurrent.futures as cf
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from yaw_gate import LIFT, PY, R_WHEEL, RITH, STEP_H, wheel_tracks  # noqa: E402

OUT = os.path.abspath(sys.argv[1])
POL = dict(a.split("=", 1) for a in sys.argv[2:])
CMDS = [(0, 0.3, 0), (0, 0.5, 0), (0.3, 0, 0), (0.6, 0, 0), (0, 0, 0.3), (0.3, 0, 0.5), (0, 0.3, 0.5), (1.0, 0, 1.0)]


def run(lab, pol, c):
    out = os.path.join(OUT, f"{lab}_{c[0]}_{c[1]}_{c[2]}")
    if not os.path.exists(os.path.join(out, "metrics.json")):
        a = [PY, "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--name", "probe", "--leg-curve", "measured",
             "--no-plot", "--seed", "0", "--noise-seed", "0", "--obs-noise", "1", "--cmd-vel", *map(str, c),
             "--duration", "8", "--out", out]
        env = {**os.environ, "PYTHONPATH": RITH, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1"}
        subprocess.run(a, cwd=RITH, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return lab, c, out


with cf.ThreadPoolExecutor(12) as ex:
    res = [f.result() for f in [ex.submit(run, lab, p, c) for lab, p in POL.items() for c in CMDS]]
print("label      cmd              | vx    vy    wz    | steps/s FL FR RL RR | lift % FL FR RL RR | scrub | roll")
for lab, c, out in res:
    try:
        z = np.load(os.path.join(out, "timeseries.npz"))
    except Exception as e:                                       # noqa: BLE001
        print(lab, c, "failed", e)
        continue
    t = z["t"]
    w = t >= t[-1] - 5.0
    idx = np.nonzero(w)[0]
    pos, ax = wheel_tracks(z, idx)
    h = pos[..., 2] - R_WHEEL
    lifted = h > LIFT
    steps = np.zeros(4)
    for j in range(4):
        up = np.nonzero(np.diff(lifted[:, j].astype(int)) == 1)[0]
        dn = np.nonzero(np.diff(lifted[:, j].astype(int)) == -1)[0]
        for u in up:
            e = dn[dn > u]
            steps[j] += float(h[u:(e[0] + 1 if e.size else len(h)), j].max() >= STEP_H)
    vel = np.diff(pos, axis=0) / np.diff(t[idx])[:, None, None]
    axh = ax[1:] / np.maximum(np.linalg.norm(ax[1:, :, :2], axis=-1, keepdims=True), 1e-6)
    side = np.abs((vel[..., :2] * axh[..., :2]).sum(-1))
    g = ~lifted[1:]
    scrub = np.nanmean([side[:, j][g[:, j]].mean() if g[:, j].any() else np.nan for j in range(4)])
    print(f"{lab:10s} {str(c):16s} | {z['vx'][w].mean():5.2f} {z['vy'][w].mean():5.2f} {z['wz'][w].mean():5.2f} | "
          f"{' '.join(f'{v / 5:4.1f}' for v in steps)} | {' '.join(f'{100 * v:3.0f}' for v in lifted.mean(0))} | "
          f"{scrub:.3f} | {np.degrees(np.abs(z['roll'][w])).max():4.1f}")
