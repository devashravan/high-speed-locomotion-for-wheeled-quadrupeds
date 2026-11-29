"""Moving-turn gate (26 Nov, the team lead: at (vx, 0, wz) the robot drags its wheels; it should lift its feet there too).
Judge-style evaluator, measured law, obs-noise 1, noise seeds 0-1, 12 s, last 6 s. Cases (vx, wz): (1,1) (2,1) (3,1)
(4,1) (5,1) (3,0.5) (5,0.5) (-1? no). Per case: vx held, wz held, lateral acceleration vx*wz achieved, steps / s per wheel
(lift-off reaching >= 30 mm), lift share, scrub (sideways wheel-centre speed on the ground), max roll, falls, self-contacts.
Usage (Mars): mt_gate.py <out_dir> <label>=<jit> [...]"""
import concurrent.futures as cf
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(__file__))
from yaw_gate import LIFT, PY, R_WHEEL, RITH, STEP_H, wheel_tracks  # noqa: E402

OUT = os.path.abspath(sys.argv[1])
POL = dict(a.split("=", 1) for a in sys.argv[2:])
CASES = [(1.0, 1.0), (2.0, 1.0), (2.5, 1.0), (3.0, 1.0), (3.5, 1.0), (4.0, 1.0), (5.0, 1.0), (3.0, 0.5), (2.0, -1.0)]


def run(lab, pol, c, s):
    out = os.path.join(OUT, f"{lab}_{c[0]}_{c[1]}_s{s}")
    if not os.path.exists(os.path.join(out, "metrics.json")):
        a = [PY, "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--name", "mt", "--leg-curve", "measured",
             "--no-plot", "--seed", "0", "--noise-seed", str(s), "--obs-noise", "1", "--cmd-vel", str(c[0]), "0", str(c[1]),
             "--duration", "12", "--track-width", "60", "--out", out]
        env = {**os.environ, "PYTHONPATH": RITH, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1"}
        subprocess.run(a, cwd=RITH, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return lab, c, out


def stats(out):
    mt = json.load(open(os.path.join(out, "metrics.json")))["metrics"]
    z = np.load(os.path.join(out, "timeseries.npz"))
    t = z["t"]
    w = t >= t[-1] - 6.0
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
    vx, wz = float(z["vx"][w].mean()), float(z["wz"][w].mean())
    return dict(vx=vx, wz=wz, ay=abs(vx * wz), sps=steps / 6.0, lift=lifted.mean(0),
                scrub=float(np.nanmean([side[:, j][g[:, j]].mean() if g[:, j].any() else np.nan for j in range(4)])),
                roll=float(np.degrees(np.abs(z["roll"][w])).max()), fell=float(bool(mt.get("fell"))),
                sc=float(bool(mt.get("self_collision"))))


os.makedirs(OUT, exist_ok=True)
with cf.ThreadPoolExecutor(12) as ex:
    res = [f.result() for f in [ex.submit(run, lab, p, c, s) for lab, p in POL.items() for c in CASES for s in (0, 1)]]
rows = {}
for lab, c, out in res:
    try:
        rows.setdefault((lab, c), []).append(stats(out))
    except Exception as e:                                       # noqa: BLE001
        print("failed", out, e)
print("label        cmd (vx, wz) | vx held  wz held  |ay| | steps/s FL FR RL RR | lift % FL FR RL RR | scrub | roll | fall sc")
for lab in POL:
    for c in CASES:
        r = rows.get((lab, c), [])
        if not r:
            continue
        g = lambda k: np.nanmean([x[k] for x in r], axis=0)  # noqa: E731
        print(f"{lab:12s} ({c[0]:3.1f}, {c[1]:+4.1f})  | {g('vx'):5.2f}   {g('wz'):+5.2f}  {g('ay'):4.2f} | "
              f"{' '.join(f'{v:4.2f}' for v in g('sps'))} | {' '.join(f'{100 * v:3.0f}' for v in g('lift'))} | "
              f"{g('scrub'):.3f} | {g('roll'):4.1f} | {sum(x['fell'] for x in r):.0f} {sum(x['sc'] for x in r):.0f}")
