"""Laptop (30 Nov): second look at the sub.npz files of knee_prof.py (out/kp_<label>_s<seed>_l<delay>/sub.npz).
 1. true strides (touchdown after >= 60 ms in the air), 25 equal parts: rear / front knee speed, request, limit,
    target lead, share over the limit; the same for the wheel.
 2. wheel faster than 40 rad/s: by leg, by 15 m piece of the dash, on the ground / in the air, the longest burst, and
    the trunk speed and tyre load at those instants.
 3. what the rear-knee number would be if the request were held inside the limit wherever the knee is slower than its
    no-load speed (= the floor a target governor can reach without changing the motion).
Usage: python knee_prof2.py <label> [...]     env KP_SEEDS="0 1", KP_DELAY=0
"""
import os
import sys

import numpy as np

EV = r"D:\inter iit\rith-eval-local"
SEEDS = os.environ.get("KP_SEEDS", "0 1").split()
LAT = os.environ.get("KP_DELAY", "0")
NB = 25
F_ON = 10.0
LEGS = ("FL", "FR", "RL", "RR")


def runs_of(mask):
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]


def load(sub):
    z = np.load(sub)
    x = z["base_p"][:, 0]
    x = x - x[0]
    i = np.nonzero((x >= 25.0) & (x <= 100.0))[0]
    d = {k: z[k][i] for k in ("q", "dq", "tau", "tau_des", "tau_lo", "tau_hi", "F", "base_v")}
    d["x"] = x[i]
    d["dt"] = float(z["sim_dt"])
    return d


def over_of(d):
    td, lo, hi = d["tau_des"], d["tau_lo"], d["tau_hi"]
    with np.errstate(divide="ignore", invalid="ignore"):
        up = np.where(hi > 1e-9, td / hi, np.where(td > 1e-9, 10.0, 0.0))
        un = np.where(lo < -1e-9, td / lo, np.where(td < -1e-9, 10.0, 0.0))
    u = np.where(td >= 0.0, up, un)
    zero = (hi < 1e-9) & (lo > -1e-9)
    return u, u >= 0.95, zero


for lab in sys.argv[1:]:
    ds = []
    for s in SEEDS:
        p = os.path.join(EV, "out", f"kp_{lab}_s{s}_l{LAT}", "sub.npz")
        if os.path.exists(p):
            ds.append(load(p))
    if not ds:
        print(f"== {lab}: no sub.npz")
        continue
    dt = ds[0]["dt"]
    n10, n60 = int(round(0.010 / dt)), int(round(0.060 / dt))
    print(f"== {lab}: {len(ds)} dashes, delay {LAT} ms, 25-100 m, trunk speed mean {np.mean([d['base_v'][:, 0].mean() for d in ds]):.3f} m/s")
    # ---------------- 1. stride profiles
    names = ("on ground", "knee speed rad/s", "knee asked N m", "knee applied N m", "knee limit N m", "target lead rad",
             "asked>=95", "above no-load", "knee angle rad", "thigh speed rad/s", "thigh angle rad", "wheel speed rad/s",
             "wheel >40", "tyre load N", "thigh asked N m", "thigh asked>=95")
    for ax, legs in (("R", (2, 3)), ("F", (0, 1))):
        prof, per, stance = [], [], []
        for d in ds:
            u, over, zero = over_of(d)
            on = d["F"][..., 2] >= F_ON
            for leg in legs:
                st = on[:, leg].copy()
                a, b = runs_of(~st)
                for s0, s1 in zip(a, b):
                    if s0 > 0 and s1 < len(st) and s1 - s0 < n10:
                        st[s0:s1] = True
                a, b = runs_of(st)
                td0 = np.array([s for s in a if s > n60 and not st[s - n60:s].any()])
                jk, jt, jw = 4 * leg + 2, 4 * leg + 1, 4 * leg + 3
                w, tdq, tq = d["dq"], d["tau_des"], d["tau"]
                lim = np.where(tdq[:, jk] >= 0, d["tau_hi"][:, jk], -d["tau_lo"][:, jk])
                lead = (tdq[:, jk] + w[:, jk]) / 40.0
                ser = np.stack([st.astype(float), w[:, jk], tdq[:, jk], tq[:, jk], lim, lead, over[:, jk].astype(float),
                                zero[:, jk].astype(float), d["q"][:, jk], w[:, jt], d["q"][:, jt], w[:, jw],
                                (np.abs(w[:, jw]) > 40.0).astype(float), d["F"][:, leg, 2], tdq[:, jt],
                                over[:, jt].astype(float)], axis=1)
                for s0, s1 in zip(td0[:-1], td0[1:]):
                    if not 0.18 <= (s1 - s0) * dt <= 0.40:
                        continue
                    per.append((s1 - s0) * dt)
                    stance.append(st[s0:s1].mean())
                    prof.append(np.asarray([c.mean(axis=0) for c in np.array_split(ser[s0:s1], NB)]))
        pr = np.mean(prof, axis=0)
        print(f"   -- {ax} leg: {len(per)} strides, {np.mean(per) * 1e3:.0f} ms ({1 / np.mean(per):.2f} Hz), wheel on the ground {100 * np.mean(stance):.0f} % of the stride; "
              f"{NB} equal parts ({np.mean(per) * 1e3 / NB:.0f} ms each) from the first touchdown")
        for k, nm in enumerate(names):
            row = pr[:, k]
            mx = np.nanmax(np.abs(row))
            f = "{:6.0f}" if mx >= 100 else ("{:6.1f}" if mx >= 10 else "{:6.2f}")
            print(f"   {nm:19s}" + "".join(f.format(v) for v in row))
    # ---------------- 2. wheels above 40 rad/s
    print("   -- wheels faster than 40 rad/s (share of time %, physics rate)")
    for leg in range(4):
        jw = 4 * leg + 3
        sh, gr, air, mx, burst, vv, piece = [], [], [], [], [], [], []
        for d in ds:
            w = np.abs(d["dq"][:, jw])
            o = w > 40.0
            st = d["F"][:, leg, 2] >= F_ON
            sh.append(100 * o.mean())
            gr.append(100 * (o & st).mean())
            air.append(100 * (o & ~st).mean())
            mx.append(w.max())
            a, b = runs_of(o)
            burst.append((b - a).max() * dt * 1e3 if len(a) else 0.0)
            vv.append(d["base_v"][o, 0].mean() if o.any() else np.nan)
            piece.append([100 * o[(d["x"] >= x0) & (d["x"] < x0 + 15)].mean() for x0 in (25, 40, 55, 70, 85)])
        print(f"   {LEGS[leg]}: {np.mean(sh):5.2f} % (on the ground {np.mean(gr):.2f}, in the air {np.mean(air):.2f}), max {np.max(mx):.1f} rad/s, longest burst {np.max(burst):.0f} ms, "
              f"trunk speed then {np.nanmean(vv):.2f} m/s; by piece 25-40 / 40-55 / 55-70 / 70-85 / 85-100 m: "
              + " / ".join(f"{v:.2f}" for v in np.mean(piece, axis=0)))
    # ---------------- 3. floors for the rear and front knee
    for ax, legs in (("R", (2, 3)), ("F", (0, 1))):
        tot, zz, fast, bands = [], [], [], []
        for d in ds:
            u, over, zero = over_of(d)
            for leg in legs:
                jk = 4 * leg + 2
                aw = np.abs(d["dq"][:, jk])
                tot.append(100 * over[:, jk].mean())
                zz.append(100 * zero[:, jk].mean())
                bands.append([100 * (over[:, jk] & (aw >= a0) & (aw < a1)).mean() for a0, a1 in ((0, 8), (8, 10), (10, 11), (11, 11.6), (11.6, 12.165), (12.165, 99))])
                fast.append([100 * (aw >= v).mean() for v in (9.0, 10.0, 10.5, 11.0, 11.5, 12.165)])
        print(f"   -- {ax} knee asked >= 95 %: {np.mean(tot):.1f} % of the time; above no-load {np.mean(zz):.1f} % (the floor of a request governor)")
        print("      over the limit by knee speed band 0-8 / 8-10 / 10-11 / 11-11.6 / 11.6-12.2 / above 12.2 rad/s: " + " / ".join(f"{v:.1f}" for v in np.mean(bands, axis=0)))
        print("      time with |knee speed| above 9 / 10 / 10.5 / 11 / 11.5 / 12.2 rad/s: " + " / ".join(f"{v:.1f}" for v in np.mean(fast, axis=0)))
print("KNEE_PROF2_DONE")
