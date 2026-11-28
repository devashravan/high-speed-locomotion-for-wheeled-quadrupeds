"""Replay one falling strong-derating dash with per-wheel forces and print the last strides before the fall
(Codex 112). Usage (from ~/claude_stab): stumble.py <label> <jit> <noise seed> [window_s=0.9]
Runs the dash with derating 0.05 rad / kp x0.1 (and once without, same seed) into speed/stumble/, then prints per policy
tick: t, vx, roll, pitch, height, calf margin to the straight stop FL FR RL RR (rad), derated flag (window share),
wheel normal force FL FR RL RR (N)."""
import json
import os
import subprocess
import sys

import numpy as np

lab, jit, seed = sys.argv[1], sys.argv[2], sys.argv[3]
win = float(sys.argv[4]) if len(sys.argv) > 4 else 0.9
H = os.path.expanduser("~/claude_stab"); RITH = f"{H}/rith"; PY = os.path.expanduser("~/venvs/dhav/bin/python")


def run(der):
    out = f"{H}/speed/stumble/{lab}_s{seed}_d{der}"
    if not os.path.exists(f"{out}/metrics.json"):
        cmd = [PY, "scripts/eval_scenario_dhav1w.py", "--policy", jit, "--name", "st", "--leg-curve", "measured", "--no-plot",
               "--seed", "0", "--noise-seed", seed, "--obs-noise", "1", "--out", out, "--cmd-vel", "max", "0", "0",
               "--distance", "100", "--heading-hold", "line"]
        if der:
            cmd += ["--derate-margin", "0.05", "--derate-kp-scale", "0.1"]
        env = {**os.environ, "PYTHONPATH": RITH, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "-1", "XT_EVAL_WHEEL_LOG": "1"}
        subprocess.run(cmd, cwd=RITH, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return out


for der in (1, 0):
    out = run(der)
    m = json.load(open(f"{out}/metrics.json"))["metrics"]
    z = np.load(f"{out}/timeseries.npz")
    t = z["t"]
    print(f"== {os.path.basename(out)}: fell {m.get('fell')} cause {m.get('fall_cause')} end t {t[-1]:.2f} "
          f"dist {float(m.get('distance_m', float('nan'))):.1f} derated share {m.get('derate_frac')}")
    if der == 1:
        t_end = t[-1]
    sel = (t >= t_end - win) & (t <= t_end + 1e-6)
    marg = -0.86 - z["jpos"][:, [2, 6, 10, 14]]
    fz = -z["wheel_force_w"][:, :, 2] if "wheel_force_w" in z else np.full((len(t), 4), np.nan)
    print("    t     vx   roll  pitch  height | calf margin FL    FR    RL    RR  | der | Fz FL   FR   RL   RR")
    for i in np.nonzero(sel)[0]:
        if i >= len(fz) or i >= len(marg):
            break
        print(f"{t[i]:6.2f} {z['vx'][i]:5.2f} {np.degrees(z['roll'][i]):6.1f} {np.degrees(z['pitch'][i]):6.1f} "
              f"{z['height'][i]:6.3f} |      {marg[i, 0]:+.2f} {marg[i, 1]:+.2f} {marg[i, 2]:+.2f} {marg[i, 3]:+.2f} | "
              f"{z['derated'][i]:.1f} | {fz[i, 0]:5.0f} {fz[i, 1]:4.0f} {fz[i, 2]:4.0f} {fz[i, 3]:4.0f}")
