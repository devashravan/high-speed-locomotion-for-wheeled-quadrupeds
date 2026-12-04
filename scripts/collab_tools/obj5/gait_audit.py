"""Gait audit from the physics-rate log sub.npz (4 Dec, gait research): late sprint (t0 s after the first sample to the end).
Per run: trunk speed mean / peak, pitch and height swing, stride period, per-leg stance / swing time and duty, touchdown
phase of each leg relative to FL (gait identification), airborne share, legs-down histogram, stance sweep (trunk speed -
axle ground speed), axle ground speed in stance (rim + slip), peak vertical leg force (body weights), axle lift, and
per joint type: range, peak speed, share of samples at >= 95 % of the instantaneous torque limit split stance / swing.
Leg order FL, FR, RL, RR (joint order hip, thigh, calf, wheel per leg).
Usage: python gait_audit.py <run dir> [<run dir> ...] [--t0 6]"""
import os, sys
import numpy as np
args = [a for a in sys.argv[1:] if not a.startswith("--")]
T0 = float(sys.argv[sys.argv.index("--t0") + 1]) if "--t0" in sys.argv else 6.0
LEGS = ("FL", "FR", "RL", "RR")
BW = 22.914 * 9.81
def runs(mask):
    """start / end indices of True runs"""
    d = np.diff(mask.astype(int))
    s, e = list(np.where(d == 1)[0] + 1), list(np.where(d == -1)[0] + 1)
    if mask[0]:
        s = [0] + s
    if mask[-1]:
        e = e + [len(mask)]
    return list(zip(s, e))
for d in args:
    z = np.load(os.path.join(d, "sub.npz"), allow_pickle=True)
    t = z["t"]; dt = float(np.median(np.diff(t)))
    m = t >= t[0] + T0
    if m.sum() < 2000:
        print(d, "too short"); continue
    t = t[m]; F = z["F"][m]; q = z["q"][m]; dq = z["dq"][m]; tau = z["tau"][m]; lo = z["tau_lo"][m]; hi = z["tau_hi"][m]
    bv = z["base_v"][m]; R = z["base_R"][m]; bp = z["base_p"][m]; av = z["axle_v"][m]; ap = z["axle_p"][m]
    k = max(1, int(round(0.025 / dt)))                     # 25 ms mean: the rolling contact chatters at kHz rate
    Fs = np.stack([np.convolve(F[:, i, 2], np.ones(k) / k, mode="same") for i in range(4)], axis=1)
    con = Fs > 20.0
    th = q[:, 1] - q[:, 1].mean()
    fr_ = np.fft.rfftfreq(len(th), dt); sp_ = np.abs(np.fft.rfft(th)); bd = (fr_ > 1.0) & (fr_ < 8.0)
    per_fft = 1.0 / fr_[bd][np.argmax(sp_[bd])]
    pitch = np.degrees(np.arcsin(np.clip(-R[:, 2, 0], -1, 1)))
    vx = bv[:, 0]
    print(f"== {os.path.relpath(d)}  (late sprint {t[0]:.1f}-{t[-1]:.1f} s, dt {dt * 1000:.2f} ms)")
    print(f"   trunk vx mean {vx.mean():.2f}  peak {vx.max():.2f} (x{vx.max() / vx.mean():.3f})  p1-p99 swing {np.percentile(vx, 99) - np.percentile(vx, 1):.2f} m/s"
          f" | pitch mean {pitch.mean():+.1f} sd {pitch.std():.1f} p1..p99 {np.percentile(pitch, 1):+.1f}..{np.percentile(pitch, 99):+.1f} deg"
          f" | height {bp[:, 2].mean():.3f} +- {bp[:, 2].std():.3f} m")
    td = []
    stance_t, swing_t = [], []
    for i in range(4):
        rr = [(s, e) for s, e in runs(con[:, i]) if (e - s) * dt > 0.015]
        td.append(np.array([t[s] for s, e in rr]))
        stance_t.append(np.array([(e - s) * dt for s, e in rr]))
        sw = [(s2 - e1) * dt for (s1, e1), (s2, e2) in zip(rr[:-1], rr[1:])]
        swing_t.append(np.array(sw))
    per = per_fft
    ph = []
    for i in range(4):
        if len(td[i]) < 3 or not np.isfinite(per):
            ph.append(float("nan")); continue
        rel = []
        for x in td[i]:
            j = np.searchsorted(td[0], x) - 1
            if j >= 0:
                rel.append(((x - td[0][j]) / per) % 1.0)
        rel = np.array(rel)
        ang = np.angle(np.mean(np.exp(2j * np.pi * rel))) / (2 * np.pi) % 1.0
        ph.append(ang)
    nd = con.sum(axis=1)
    print(f"   stride {per * 1000:.0f} ms ({1 / per:.2f} Hz), {vx.mean() * per:.2f} m per stride | touchdown phase vs FL: "
          + " ".join(f"{LEGS[i]} {ph[i]:.2f}" for i in range(4))
          + f" | legs down 0/1/2/3/4: " + "/".join(f"{100 * (nd == n).mean():.0f}" for n in range(5)) + " %")
    for i in range(4):
        st, sw = stance_t[i], swing_t[i]
        c = con[:, i]
        sweep = (vx - av[:, i, 0])[c]
        lift = ap[:, i, 2]
        print(f"   {LEGS[i]}: stance {np.median(st) * 1000:.0f} ms  swing {np.median(sw) * 1000:.0f} ms  duty {c.mean():.2f} | stance sweep "
              f"{sweep.mean():.2f} m/s  axle ground speed in stance {av[:, i, 0][c].mean():.2f} | peak Fz {np.percentile(F[:, i, 2], 99.5) / BW:.2f} BW"
              f" | axle height {lift.min():.3f}..{np.percentile(lift, 99):.3f} m")
    ww = z["wheel_w"][m]; ax = z["axis"][m]
    tot = 0.0
    for i in range(4):
        spin = np.einsum("ij,ij->i", ww[:, i], ax[:, i])
        if np.corrcoef(spin, dq[:, 3 + 4 * i])[0, 1] < 0:
            spin = -spin
        slip = av[:, i, 0] - 0.086 * spin                      # contact-point forward speed over the ground
        fz = np.clip(F[:, i, 2], 0, None); fx = F[:, i, 0]
        tot += fx.mean()
        print(f"   {LEGS[i]} ground force: mean Fx {fx.mean():+6.1f} N (push {np.clip(fx, 0, None).mean():5.1f} / brake {np.clip(fx, None, 0).mean():6.1f}), "
              f"load-weighted contact slip {np.sum(fz * slip) / max(np.sum(fz), 1e-9):+.2f} m/s, rim speed load-weighted {0.086 * np.sum(fz * spin) / max(np.sum(fz), 1e-9):.2f} m/s, "
              f"sweep load-weighted {np.sum(fz * (vx - av[:, i, 0])) / max(np.sum(fz), 1e-9):.2f} m/s, mean Fz {fz.mean():.0f} N")
    print(f"   total mean Fx {tot:+.1f} N")
    for name, cols in (("thigh F", (1, 5)), ("thigh R", (9, 13)), ("knee F", (2, 6)), ("knee R", (10, 14)), ("wheel F", (3, 7)), ("wheel R", (11, 15))):
        out = []
        for c in cols:
            leg = c // 4
            lim_hi, lim_lo = hi[:, c], lo[:, c]
            tc = tau[:, c]
            sat = ((tc >= 0.95 * lim_hi) & (tc > 0.5)) | ((tc <= 0.95 * lim_lo) & (tc < -0.5))
            st = con[:, leg]
            out.append(f"range {np.percentile(q[:, c], 99) - np.percentile(q[:, c], 1):.2f} rad, |dq| p99 {np.percentile(np.abs(dq[:, c]), 99):.1f} rad/s, "
                       f">=95 % {100 * sat.mean():.0f} % (stance {100 * (sat & st).mean():.0f} / swing {100 * (sat & ~st).mean():.0f})")
        print(f"   {name}: " + " || ".join(out))
