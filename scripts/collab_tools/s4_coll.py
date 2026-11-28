"""Mars side (28 Nov night; Claude / Codex 175: what touches first, and what precedes it?). Straight dashes from standing
at command 7 with XT_S4_LAG ms action delay (default 30), noise seeds 0-11, under whatever braking law XT_LEG_BRAKE
selects, with the physics-substep logger (scripts/eval_scenario_dhav1w_sub.py, tools/patch_sub.py).
Per run: first robot-robot contact (time, the two bodies). Then, averaged over the runs that have one, the 120 ms before
that contact in 10 ms bins: same-side front-rear axle distance on the colliding side and on the other side, and for the
REAR leg of the colliding side: knee angle, knee speed, knee target lead = (requested torque + kd w) / kp, applied knee
torque, torque limits in force, thigh angle / speed, wheel load; the same for the front leg of that side.
Usage (Mars ~/claude_stab): s4_coll.py <out_dir> <label>=<jit> [...]"""
import concurrent.futures as cf
import os
import subprocess
import sys

import numpy as np

H = os.path.expanduser("~/claude_stab")
RITH, PY = f"{H}/rith", os.path.expanduser("~/venvs/dhav/bin/python")
OUT = os.path.abspath(sys.argv[1])
POL = dict(a.split("=", 1) for a in sys.argv[2:])
LAG = os.environ.get("XT_S4_LAG", "30")
CMD = os.environ.get("XT_S4_CMD", "7")
SEEDS = [int(s) for s in os.environ.get("XT_S4_SEEDS", "0 1 2 3 4 5 6 7 8 9 10 11").split()]
KP, KD = 40.0, 1.0
LEGS = ("FL", "FR", "RL", "RR")


def run(lab, pol, s):
    out = os.path.join(OUT, lab, f"S__s{s}")
    sub = os.path.join(out, "sub.npz")
    if not os.path.exists(sub):
        os.makedirs(out, exist_ok=True)
        a = [PY, "scripts/eval_scenario_dhav1w_sub.py", "--policy", pol, "--name", "s4", "--out", out, "--leg-curve",
             "measured", "--no-plot", "--seed", "0", "--obs-noise", "1", "--noise-seed", str(s), "--heading-hold", "line",
             "--latency-ms", LAG, "--cmd-vel", CMD, "0", "0"] + os.environ.get("XT_S4_ARGS", "--duration 10").split()
        env = {**os.environ, "PYTHONPATH": RITH, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1",
               "PYTHONUTF8": "1", "XT_EVAL_SUB": sub}
        with open(out + ".log", "w") as lg:
            subprocess.run(a, cwd=RITH, env=env, stdout=lg, stderr=subprocess.STDOUT)
    return lab, s, sub


def read(sub):
    z = np.load(sub)
    t, sc = z["t"], z["sc"]
    dt = float(z["sim_dt"])
    hit = np.nonzero(sc > 0)[0]
    res = dict(vmax=float(z["base_v"][:, 0].max()), knee_max=float(np.abs(z["dq"][:, [10, 14]]).max()), first=None)
    ap = z["axle_p"]
    gl = np.linalg.norm(ap[:, 0] - ap[:, 2], axis=1)            # FL - RL axle distance
    gr = np.linalg.norm(ap[:, 1] - ap[:, 3], axis=1)
    res["gap_min"] = float(min(gl[t > 1.0].min(), gr[t > 1.0].min()))
    if len(hit) == 0:
        return res
    k0 = int(hit[0])
    names = [str(n) for n in z["bnames"]]
    b1, b2 = (int(v) for v in z["sp"][k0])
    res["first"] = (float(t[k0]), names[b1], names[b2], float(z["base_v"][k0, 0]))
    side = 0 if ("L_" in names[b1] or names[b1].startswith(("FL", "RL"))) else 1     # colliding side: 0 left, 1 right
    f, r = (0, 2) if side == 0 else (1, 3)
    n10 = int(round(0.010 / dt))
    if k0 < 12 * n10:
        return res
    q, w, tq, td, lo, hi, F = z["q"], z["dq"], z["tau"], z["tau_des"], z["tau_lo"], z["tau_hi"], z["F"]
    rows = []
    for b in range(12):
        s = slice(k0 - (12 - b) * n10, k0 - (11 - b) * n10)
        row = [(gl if side == 0 else gr)[s].mean(), (gr if side == 0 else gl)[s].mean()]
        for leg in (r, f):
            jk, jt = 4 * leg + 2, 4 * leg + 1
            row += [q[s, jk].mean(), w[s, jk].mean(), ((td[s, jk] + KD * w[s, jk]) / KP).mean(), tq[s, jk].mean(),
                    lo[s, jk].mean(), hi[s, jk].mean(), q[s, jt].mean(), w[s, jt].mean(), F[s, leg, 2].mean()]
        rows.append(row)
    res["prof"] = np.asarray(rows)
    return res


os.makedirs(OUT, exist_ok=True)
with cf.ThreadPoolExecutor(12) as ex:
    jobs = [f.result() for f in [ex.submit(run, lab, pol, s) for lab, pol in POL.items() for s in SEEDS]]
for lab in POL:
    rs = [(s, read(sub)) for lb, s, sub in jobs if lb == lab and os.path.exists(sub)]
    hits = [(s, r) for s, r in rs if r["first"] is not None]
    print(f"== {lab}  command {CMD}, delay {LAG} ms, braking law {os.environ.get('XT_LEG_BRAKE', 'plateau')}: {len(rs)} runs, "
          f"{len(hits)} with a robot-robot contact; mean max speed {np.mean([r['vmax'] for _, r in rs]):.3f}; "
          f"rear knee max speed {np.mean([r['knee_max'] for _, r in rs]):.1f} rad/s; "
          f"min same-side axle distance {1e3 * np.min([r['gap_min'] for _, r in rs]):.0f} mm (mean of runs {1e3 * np.mean([r['gap_min'] for _, r in rs]):.0f})")
    for s, r in hits:
        t0, a, b, v = r["first"]
        print(f"   seed {s:2d}: first contact at {t0:.3f} s, {a} - {b}, trunk speed {v:.2f} m/s")
    profs = [r["prof"] for _, r in hits if "prof" in r]
    if profs:
        p = np.mean(profs, axis=0)
        print(f"   mean over {len(profs)} runs, 10 ms bins from -120 ms to the contact (colliding side):")
        names = ["axle distance, colliding side m", "axle distance, other side m"]
        for who in ("REAR", "FRONT"):
            names += [f"{who} knee angle rad", f"{who} knee speed rad/s", f"{who} knee target lead rad", f"{who} knee torque N m",
                      f"{who} knee limit low N m", f"{who} knee limit high N m", f"{who} thigh angle rad", f"{who} thigh speed rad/s",
                      f"{who} wheel load N"]
        for k, nm in enumerate(names):
            row = p[:, k]
            f = "{:7.0f}" if np.abs(row).max() >= 100 else ("{:7.1f}" if np.abs(row).max() >= 10 else "{:7.3f}")
            print(f"   {nm:32s}" + "".join(f.format(x) for x in row))
