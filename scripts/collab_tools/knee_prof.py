"""Laptop (30 Nov, no training): WHERE in the stride is a motor asked for 95 % or more of its limit, and where does a
wheel turn faster than 40 rad/s. Flat 100 m dash from standing at the top command on the local evaluator copy with the
physics-rate logger (scripts/eval_scenario_dhav1w_sub.py = the evaluator + tools/patch_duty.py, patch_duty2.py,
patch_sub.py), measured leg curve, braking = the motoring curve flipped, sensor noise on. Window = 25 m to 100 m.

"Asked for >= 95 %" is the team lead's definition (collab/evalhs, sub95_frac): per PHYSICS substep the raw PD request divided by
the limit of the same sign at the present joint speed; a request against a limit of zero counts as over.

Per motor group it prints the share of time over, split into
  Z  the joint is faster than the motor's no-load speed (limit zero on both sides: any request counts),
  M  slower than no-load, the request pushes WITH the motion (motoring),
  B  slower than no-load, the request pushes AGAINST the motion (braking),
each split by the leg's wheel on the ground / in the air, then a 20-bin stride profile for the rear and front knee
(phase 0 = that leg's touchdown) and the wheel-speed profile.

Usage: python knee_prof.py <label>=<jit> [...]     env KP_SEEDS="0 1", KP_DELAY=0, KP_JOBS=2, KP_KEEP=1 (keep sub.npz)
"""
import concurrent.futures as cf
import os
import subprocess
import sys

import numpy as np

EV = r"D:\inter iit\rith-eval-local"
PY = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\.venv\Scripts\python.exe"
DEPLOY = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\runs\m3_2380\deploy.yaml"
POL = dict(a.split("=", 1) for a in sys.argv[1:])
SEEDS = os.environ.get("KP_SEEDS", "0 1").split()
LAT = os.environ.get("KP_DELAY", "0")
F_ON = 10.0
TYPES = ("hip", "thigh", "knee", "wheel")
AX = (("F", (0, 1)), ("R", (2, 3)))
NB = 20


def run(job):
    lab, pol, seed = job
    out = os.path.join(EV, "out", f"kp_{lab}_s{seed}_l{LAT}")
    sub = os.path.join(out, "sub.npz")
    # 2 Dec: a cached run counts only if it is newer than the policy file (labels get reused: on 2 Dec three "slow mode"
    # results were 30 Nov caches of other policies with the same label)
    if not os.path.exists(sub) or os.path.getmtime(sub) < os.path.getmtime(pol):
        os.makedirs(out, exist_ok=True)
        a = [PY, "-W", "ignore", "scripts/eval_scenario_dhav1w_sub.py", "--policy", pol, "--deploy-cfg", DEPLOY, "--name", "dash",
             "--leg-curve", "measured", "--obs-noise", "1", "--noise-seed", seed, "--seed", "0", "--no-plot", "--out", out,
             "--cmd-vel", "max", "0", "0", "--distance", "100", "--heading-hold", "line", "--latency-ms", LAT]
        env = {**os.environ, "PYTHONPATH": EV, "XT_LEG_BRAKE": "mirror", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "2",
               "XT_EVAL_SUB": sub, "PYTHONUTF8": "1"}
        r = subprocess.run(a, cwd=EV, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        if not os.path.exists(sub):
            print("RUN FAILED", lab, seed, r.stdout[-300:], r.stderr[-300:])
    return lab, seed, sub


def runs_of(mask):
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]


def read(sub):
    z = np.load(sub)
    x = z["base_p"][:, 0]
    x = x - x[0]
    i = np.nonzero((x >= 25.0) & (x <= 100.0))[0]
    dt = float(z["sim_dt"])
    q, w, tq, td = z["q"][i], z["dq"][i], z["tau"][i], z["tau_des"][i]
    lo, hi = z["tau_lo"][i], z["tau_hi"][i]
    F = z["F"][i]
    bv = z["base_v"][i]
    on = F[..., 2] >= F_ON
    n10 = int(round(0.010 / dt))
    onc = on.copy()
    for leg in range(4):
        a, b = runs_of(~on[:, leg])
        for s0, s1 in zip(a, b):
            if s0 > 0 and s1 < len(on) and s1 - s0 < n10:
                onc[s0:s1, leg] = True
    with np.errstate(divide="ignore", invalid="ignore"):
        up = np.where(hi > 1e-9, td / hi, np.where(td > 1e-9, 10.0, 0.0))
        un = np.where(lo < -1e-9, td / lo, np.where(td < -1e-9, 10.0, 0.0))
    u = np.where(td >= 0.0, up, un)
    over = u >= 0.95
    zero = (hi < 1e-9) & (lo > -1e-9)                       # above the no-load speed: no torque either way
    mot = td * w > 0
    r = dict(dt=dt, vx=float(bv[:, 0].mean()), vmax=float(bv[:, 0].max()), n=len(i))
    for k, ty in enumerate(TYPES):
        for ax, legs in AX:
            acc = []
            for leg in legs:
                j = 4 * leg + k
                st = onc[:, leg]
                o = over[:, j]
                zz, mm, bb = o & zero[:, j], o & ~zero[:, j] & mot[:, j], o & ~zero[:, j] & ~mot[:, j]
                app = np.abs(tq[:, j]) >= 0.95 * np.where(tq[:, j] >= 0, hi[:, j], -lo[:, j]) - 1e-9
                app &= np.abs(tq[:, j]) > 1e-6
                acc.append([100 * o.mean(), 100 * (zz & st).mean(), 100 * (zz & ~st).mean(), 100 * (mm & st).mean(),
                            100 * (mm & ~st).mean(), 100 * (bb & st).mean(), 100 * (bb & ~st).mean(), 100 * zero[:, j].mean(),
                            100 * app.mean(), np.percentile(np.abs(w[:, j]), 50), np.percentile(np.abs(w[:, j]), 99),
                            np.abs(w[:, j]).max(), 100 * (np.abs(w[:, j]) > 40.0).mean(), 100 * st.mean(),
                            100 * (np.abs(w[:, j]) > 40.0)[st].mean() if st.any() else 0.0,
                            100 * (np.abs(w[:, j]) > 40.0)[~st].mean() if (~st).any() else 0.0])
            r[(ty, ax)] = np.mean(acc, axis=0)
    # stride profile per axle for knee and wheel: phase 0 = that leg's touchdown (after >= 15 ms in the air)
    n15 = int(round(0.015 / dt))
    for ax, legs in AX:
        prof, per = [], []
        for leg in legs:
            st = onc[:, leg]
            a, _ = runs_of(st)
            a = np.array([s for s in a if s > n15 and not st[s - n15:s].any()])
            jk, jt, jw = 4 * leg + 2, 4 * leg + 1, 4 * leg + 3
            limk = np.where(td[:, jk] >= 0, hi[:, jk], -lo[:, jk])
            ser = np.stack([st.astype(float), w[:, jk], np.abs(w[:, jk]), td[:, jk], tq[:, jk], limk, over[:, jk].astype(float),
                            zero[:, jk].astype(float), q[:, jk], w[:, jt], td[:, jt], tq[:, jt], over[:, jt].astype(float),
                            q[:, jt], w[:, jw], (np.abs(w[:, jw]) > 40.0).astype(float), td[:, jw], tq[:, jw], F[:, leg, 2],
                            (over[:, jk] & ~zero[:, jk] & mot[:, jk]).astype(float),
                            (over[:, jk] & ~zero[:, jk] & ~mot[:, jk]).astype(float), tq[:, jk] * w[:, jk]], axis=1)
            for s0, s1 in zip(a[:-1], a[1:]):
                if not 0.15 <= (s1 - s0) * dt <= 0.45:
                    continue
                per.append((s1 - s0) * dt)
                prof.append(np.asarray([c.mean(axis=0) for c in np.array_split(ser[s0:s1], NB)]))
        r[("prof", ax)] = np.mean(prof, axis=0) if prof else np.full((NB, 22), np.nan)
        r[("per", ax)] = float(np.mean(per)) if per else np.nan
    return r


jobs = [(lab, pol, s) for lab, pol in POL.items() for s in SEEDS]
with cf.ThreadPoolExecutor(max_workers=int(os.environ.get("KP_JOBS", "2"))) as ex:
    res = list(ex.map(run, jobs))
for lab in POL:
    rs = [read(sub) for lb, s, sub in res if lb == lab and os.path.exists(sub)]
    if not rs:
        print(f"== {lab}: no runs")
        continue
    m = lambda k: np.nanmean([r[k] for r in rs], axis=0)       # noqa: E731
    print(f"== {lab}: {len(rs)} dashes, delay {LAT} ms, 25-100 m, physics step {rs[0]['dt'] * 1e3:.1f} ms, trunk speed mean {m('vx'):.3f}, max {m('vmax'):.3f} m/s")
    print("   share of time (%) the motor is ASKED for >= 95 % of its limit, mean of the two legs of an axle")
    print("   motor     asked>=95 | Z above no-load: ground  air | M motoring: ground  air | B braking: ground  air | time above no-load | "
          "applied>=95 | |w| p50  p99   max | >40 rad/s: all  ground  air | on ground")
    for ty in TYPES:
        for ax, _ in AX:
            v = m((ty, ax))
            print(f"   {ax} {ty:5s}   {v[0]:7.1f} | {v[1]:22.1f} {v[2]:5.1f} | {v[3]:18.1f} {v[4]:5.1f} | {v[5]:17.1f} {v[6]:5.1f} | {v[7]:18.1f} | "
                  f"{v[8]:11.1f} | {v[9]:6.1f} {v[10]:5.1f} {v[11]:5.1f} | {v[12]:14.2f} {v[14]:7.2f} {v[15]:5.2f} | {v[13]:8.1f}")
    names = ("on ground (share)", "knee speed rad/s", "|knee speed| rad/s", "knee asked N m", "knee applied N m", "knee limit N m",
             "knee asked>=95 (share)", "knee above no-load (share)", "knee angle rad", "thigh speed rad/s", "thigh asked N m",
             "thigh applied N m", "thigh asked>=95 (share)", "thigh angle rad", "wheel speed rad/s", "wheel >40 rad/s (share)",
             "wheel asked N m", "wheel applied N m", "tyre load N", "knee over, motoring", "knee over, braking", "knee power W")
    for ax, _ in AX:
        pr = m(("prof", ax))
        print(f"   -- {ax} leg, stride {m(('per', ax)) * 1e3:.0f} ms in {NB} equal parts from that leg's touchdown")
        for k, nm in enumerate(names):
            row = pr[:, k]
            mx = np.nanmax(np.abs(row))
            f = "{:6.0f}" if mx >= 100 else ("{:6.1f}" if mx >= 10 else "{:6.2f}")
            print(f"   {nm:27s}" + "".join(f.format(x) for x in row))
if os.environ.get("KP_KEEP", "1") != "1":
    for lb, s, sub in res:
        if os.path.exists(sub):
            os.remove(sub)
print("KNEE_PROF_DONE")
