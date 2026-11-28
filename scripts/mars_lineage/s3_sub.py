"""Mars side (28 Nov evening, speed plan step 1; Codex 170 / 172): the sprint at the PHYSICS rate.
Straight runs from standing at command XT_S3_CMD (default 7), 10 s, measured leg law, sensor noise on, noise seeds 0-2,
with the substep logger (tools/patch_sub.py on a COPY of the evaluator: scripts/eval_scenario_dhav1w_sub.py).
Last 5 s. Legs FL FR RL RR; joint column = 4 * leg + (hip, thigh, calf, wheel). World x = forward.
 A. motors: synchronous power (+ = motor adds energy) split by the leg's stance / swing, torque peak / RMS, speed,
    share of time the APPLIED and the REQUESTED torque is >= 95 % of the limit at that speed, wheel time above 40 rad/s,
    and the power the knee makes while the thigh of the same leg absorbs at the same instant.
 B. tyre in stance: trunk speed, axle speed, and the patch speed over the ground split into axle movement, rim speed
    from wheel spin and rim speed from calf rotation (patch speed + = slides forward = friction brakes).
 C. touchdown: patch speed (fore-aft, vertical) one substep before contact, fore-aft impulse in the first 20 ms, their
    correlation over all touchdowns, and the push / brake impulse per stance.
 D. gait: stride time, stance time, share on the ground, all-four-off share, exactly-one-diagonal share, stroke, load.
Usage (Mars ~/claude_stab): s3_sub.py <out_dir> <label>=<jit> [...]"""
import concurrent.futures as cf
import os
import subprocess
import sys

import numpy as np

H = os.path.expanduser("~/claude_stab")
RITH, PY = f"{H}/rith", os.path.expanduser("~/venvs/dhav/bin/python")
OUT = os.path.abspath(sys.argv[1])
POL = dict(a.split("=", 1) for a in sys.argv[2:])
CMD = float(os.environ.get("XT_S3_CMD", "7"))
R, F_ON = 0.086, 10.0
TYPES = ("hip", "thigh", "calf", "wheel")
AX = (("F", (0, 1)), ("R", (2, 3)))


def run(lab, pol, s):
    out = os.path.join(OUT, lab, f"S__s{s}")
    sub = os.path.join(out, "sub.npz")
    if not os.path.exists(sub):
        os.makedirs(out, exist_ok=True)
        a = [PY, "scripts/eval_scenario_dhav1w_sub.py", "--policy", pol, "--name", "s3", "--out", out, "--leg-curve",
             "measured", "--no-plot", "--seed", "0", "--obs-noise", "1", "--noise-seed", str(s), "--heading-hold", "line",
             "--cmd-vel", f"{CMD:g}", "0", "0", "--duration", "10"]
        env = {**os.environ, "PYTHONPATH": RITH, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1",
               "PYTHONUTF8": "1", "XT_EVAL_SUB": sub}
        with open(out + ".log", "w") as lg:
            subprocess.run(a, cwd=RITH, env=env, stdout=lg, stderr=subprocess.STDOUT)
    return lab, s, sub


def runs_of(mask):
    """Start and end (exclusive) indices of the True runs of a boolean series."""
    d = np.diff(np.concatenate([[0], mask.astype(int), [0]]))
    return np.nonzero(d == 1)[0], np.nonzero(d == -1)[0]


def read(sub):
    z = np.load(sub)
    t = z["t"]
    i = np.nonzero(t >= t[-1] - 5.0)[0]
    dt = float(z["sim_dt"])
    q, w, tq, td = z["q"][i], z["dq"][i], z["tau"][i], z["tau_des"][i]
    lo, hi = z["tau_lo"][i], z["tau_hi"][i]
    F, cpw = z["F"][i], z["cpw"][i]
    av, ww, cw, axis = z["axle_v"][i], z["wheel_w"][i], z["calf_w"][i], z["axis"][i]
    bv, bp = z["base_v"][i], z["base_p"][i]
    on = F[..., 2] >= F_ON
    r = dict(vx=float(bv[:, 0].mean()), vx_max=float(bv[:, 0].max()), dt=dt)
    th = q[:, 1] - q[:, 1].mean()                                  # limb cycle from the FL thigh angle (Codex 173)
    sp, fr = np.abs(np.fft.rfft(th)), np.fft.rfftfreq(len(th), dt)
    band = (fr >= 1.0) & (fr <= 12.0)
    r["stride_hz"] = float(fr[band][np.argmax(sp[band])])
    r["height"] = float(bp[:, 2].mean())
    P = tq * w
    lim = np.where(tq >= 0, hi, -lo)
    limd = np.where(td >= 0, hi, -lo)
    u = np.abs(tq) / np.maximum(lim, 1e-3)
    ud = np.abs(td) / np.maximum(limd, 1e-3)
    # ---- A. motors
    for k, ty in enumerate(TYPES):
        for ax, legs in AX:
            acc = []
            for leg in legs:
                j = 4 * leg + k
                st = on[:, leg]
                acc.append([np.percentile(np.abs(w[:, j]), 50), np.percentile(np.abs(w[:, j]), 99), np.abs(w[:, j]).max(),
                            np.abs(tq[:, j]).max(), np.sqrt((tq[:, j] ** 2).mean()),
                            (np.maximum(P[:, j], 0) * st).mean(), (np.maximum(P[:, j], 0) * ~st).mean(),
                            (np.minimum(P[:, j], 0) * st).mean(), (np.minimum(P[:, j], 0) * ~st).mean(),
                            P[:, j].max(), 100 * (u[:, j] >= 0.95).mean(), 100 * (ud[:, j] >= 0.95).mean(),
                            100 * (np.abs(w[:, j]) > 40.0).mean()])
            r[(ty, ax)] = np.mean(acc, axis=0)
    # ---- F. braking against the MIRRORED leg curve (review meet: "for braking, flip the existing curve for now").
    # The evaluator as I run it lets a leg motor brake at the 38.71 plateau at any speed; here: how often the applied
    # braking torque is above the motoring curve at that speed, and by how much.
    gr = np.where(np.arange(16) % 4 == 2, 2.0, 1.0)
    wm = np.abs(w) * gr
    drv = np.clip(np.minimum(38.71, 53.34 - 0.9759 * wm - 0.04997 * wm * wm), 0.0, None)
    drv = np.where(wm >= 24.33, 0.0, drv) * gr
    brk = tq * w < 0
    exc = np.where(brk & (np.abs(tq) > drv + 1e-6), np.abs(tq) - drv, 0.0)
    for k, ty in enumerate(TYPES[:3]):
        for ax, legs in AX:
            acc = []
            for leg in legs:
                j = 4 * leg + k
                ov = exc[:, j] > 0
                acc.append([100 * brk[:, j].mean(), 100 * ov.mean(), exc[ov, j].mean() if ov.any() else 0.0, exc[:, j].max(),
                            np.abs(w[ov, j]).mean() if ov.any() else 0.0, 100 * (ov & on[:, leg]).mean(),
                            100 * (w[ov, j] > 0).mean() if ov.any() else 0.0])
            r[("mir", ty, ax)] = np.mean(acc, axis=0)
    for ax, legs in AX:
        acc = []
        for leg in legs:
            pk, pt, st = P[:, 4 * leg + 2], P[:, 4 * leg + 1], on[:, leg]
            both = np.minimum(np.maximum(pk, 0), np.maximum(-pt, 0))
            acc.append([(both * st).mean(), (both * ~st).mean()])
        r[("cancel", ax)] = np.mean(acc, axis=0)
    # ---- B. tyre in stance, C. touchdown, D. gait, E. stance profile
    # wheel spin as a world vector from the SAME velocity pass as the calf (exact split of the wheel body's rotation)
    spin_w = ww - cw
    r["calf_check"] = float(np.abs(w[:, 3::4][..., None] * axis - spin_w).max())
    down = np.array([0.0, 0.0, -R])
    n10, n15, n5 = int(round(0.010 / dt)), int(round(0.015 / dt)), int(round(0.005 / dt))
    n20 = 2 * n10
    onc = on.copy()                                                 # debounced contact: gaps under 10 ms are closed
    for leg in range(4):
        a, b = runs_of(~on[:, leg])
        for s0, s1 in zip(a, b):
            if s0 > 0 and s1 < len(on) and s1 - s0 < n10:
                onc[s0:s1, leg] = True
    for ax, legs in AX:
        acc, td_rows, st_rows, prof = [], [], [], []
        for leg in legs:
            st, raw = onc[:, leg], on[:, leg]
            fz = np.maximum(F[:, leg, 2], 1e-6)
            cp = np.where(raw[:, None], cpw[:, leg] / fz[:, None], down)   # contact point, or the lowest tyre point in the air
            patch = av[:, leg] + np.cross(ww[:, leg], cp)
            spin_x = -np.cross(spin_w[:, leg], cp)[:, 0]             # rim speed from wheel spin
            carr_x = -np.cross(cw[:, leg], cp)[:, 0]                 # rim speed from calf rotation
            fx = F[:, leg, 0]
            jw, jk, jt = 4 * leg + 3, 4 * leg + 2, 4 * leg + 1
            acc.append([100 * st.mean(), bv[st, 0].mean(), av[st, leg, 0].mean(), spin_x[st].mean(), carr_x[st].mean(),
                        patch[st, 0].mean(), np.abs(patch[st, 0]).mean(), np.linalg.norm(cp[raw], axis=1).mean(),
                        np.maximum(fx, 0).mean(), np.minimum(fx, 0).mean(), F[:, leg, 2].mean(),
                        (tq[st, jw] / R).mean()])
            roll = (z["M"][i][:, leg] * axis[:, leg]).sum(axis=1) / R if "M" in z.files else np.full(len(fx), np.nan)
            ser = np.stack([F[:, leg, 2], fx, patch[:, 0], patch[:, 2], av[:, leg, 0], bv[:, 0] - av[:, leg, 0], spin_x, carr_x,
                            w[:, jw], tq[:, jw], tq[:, jw] / R, P[:, jk], P[:, jt], u[:, jk], u[:, jt], tq[:, jk], tq[:, jt],
                            roll, q[:, jk], q[:, jt], bp[:, 2]], axis=1)
            a, b = runs_of(st)
            for s0, s1 in zip(a, b):
                if s0 < n15 + 1 or s1 + n10 >= len(st) or s1 - s0 < n10 or st[s0 - n15:s0].any():
                    continue
                td_rows.append([patch[s0 - 1, 0], patch[s0 - 1, 2], fx[s0:s0 + n20].sum() * dt, F[s0:s0 + n20, leg, 2].max(),
                                np.minimum(fx[s0:s1], 0).sum() * dt, np.maximum(fx[s0:s1], 0).sum() * dt,
                                (s1 - s0) * dt, ((bv[s0:s1, 0] - av[s0:s1, leg, 0]).sum()) * dt,
                                (bv[s0:s1, 0] - av[s0:s1, leg, 0]).mean(), F[s0:s1, leg, 2].max(), F[s0:s1, leg, 2].sum() * dt])
                cols = [ser[s0 - n15 + k * n5:s0 - n15 + (k + 1) * n5].mean(axis=0) for k in range(3)]
                cols += [c.mean(axis=0) for c in np.array_split(ser[s0:s1], 10)]
                cols += [ser[s1 + k * n5:s1 + (k + 1) * n5].mean(axis=0) for k in range(2)]
                prof.append(np.asarray(cols))
            st_rows.append(np.diff(a) * dt if len(a) > 2 else np.array([np.nan]))
        r[("tyre", ax)] = np.mean(acc, axis=0)
        tdr = np.asarray(td_rows) if td_rows else np.full((1, 11), np.nan)
        cc = np.corrcoef(tdr[:, 0], tdr[:, 2])[0, 1] if len(tdr) > 3 else np.nan
        r[("td", ax)] = np.concatenate([np.nanmean(tdr, axis=0), [cc, len(td_rows), np.nanmedian(np.concatenate(st_rows))]])
        r[("prof", ax)] = np.mean(prof, axis=0) if prof else np.full((15, 21), np.nan)
    d1, d2 = onc[:, 0] & onc[:, 3], onc[:, 1] & onc[:, 2]
    o1, o2 = ~onc[:, 0] & ~onc[:, 3], ~onc[:, 1] & ~onc[:, 2]
    r["gait"] = np.array([100 * (~onc.any(axis=1)).mean(), 100 * ((d1 & o2) | (d2 & o1)).mean(),
                          100 * (onc.sum(axis=1) >= 3).mean(), 100 * (onc.sum(axis=1) == 1).mean(),
                          F[:, 0, 2].mean(), F[:, 1, 2].mean(), F[:, 2, 2].mean(), F[:, 3, 2].mean(),
                          100 * (~on.any(axis=1)).mean()])
    return r


os.makedirs(OUT, exist_ok=True)
with cf.ThreadPoolExecutor(3) as ex:
    jobs = [f.result() for f in [ex.submit(run, lab, pol, s) for lab, pol in POL.items() for s in (0, 1, 2)]]
for lab in POL:
    rs = []
    for lb, s, sub in jobs:
        if lb == lab and os.path.exists(sub):
            rs.append(read(sub))
    if not rs:
        print(f"== {lab}: no runs"); continue
    m = lambda k: np.nanmean([r[k] for r in rs], axis=0)       # noqa: E731
    print(f"== {lab}  command {CMD:g}, {len(rs)} runs, last 5 s, physics step {rs[0]['dt'] * 1e3:.1f} ms: trunk speed mean "
          f"{m('vx'):.3f}, max {m('vx_max'):.3f} m/s; calf-rotation check {m('calf_check'):.2e} rad/s")
    print("A. MOTORS (mean of the two legs of an axle; power in W per motor, averaged over all time)")
    print("   motor     |w| p50   p99   max   torque peak  RMS   +P stance  +P swing  -P stance  -P swing  P peak  applied>=95%  requested>=95%  >40 rad/s %")
    for ty in TYPES:
        for ax, _ in AX:
            v = m((ty, ax))
            print(f"   {ax} {ty:5s}  {v[0]:6.1f} {v[1]:5.1f} {v[2]:5.1f}   {v[3]:8.1f}  {v[4]:5.1f}   {v[5]:8.1f}  {v[6]:8.1f}  {v[7]:9.1f}  {v[8]:8.1f}  {v[9]:6.0f}  {v[10]:11.1f}  {v[11]:13.1f}  {v[12]:10.2f}")
    for ax, _ in AX:
        v = m(("cancel", ax))
        print(f"   {ax}: knee makes while the same leg's thigh absorbs: {v[0]:.1f} W in stance, {v[1]:.1f} W in swing (per leg)")
    print("F. BRAKING ABOVE THE MIRRORED LEG CURVE (share of all time; excess = applied braking torque minus the motoring curve at that speed)")
    print("   motor     braking %   above mirrored curve %   of which in stance %   mean excess N m   max excess N m   mean |w| there rad/s")
    for ty in TYPES[:3]:
        for ax, _ in AX:
            v = m(("mir", ty, ax))
            print(f"   {ax} {ty:5s}  {v[0]:8.1f}   {v[1]:20.2f}   {v[5]:18.2f}   {v[2]:14.1f}   {v[3]:13.1f}   {v[4]:17.1f}   "
                  f"joint angle rising (knee extending) in {v[6]:.0f} % of those instants")
    print("B. TYRE IN STANCE, contact gaps under 10 ms closed (m/s; patch = axle - rim from spin - rim from calf rotation; + = slides forward)")
    print("   axle  stance%  trunk   axle   rim(spin)  rim(calf)  patch  |patch|  contact radius  push N  brake N  load N  wheel torque / r in stance N")
    for ax, _ in AX:
        v = m(("tyre", ax))
        print(f"   {ax}     {v[0]:5.1f}  {v[1]:6.3f} {v[2]:6.3f}  {v[3]:8.3f}  {v[4]:9.3f} {v[5]:6.3f}  {v[6]:6.3f}  {v[7]:13.4f}  {v[8]:6.1f}  {v[9]:7.1f}  {v[10]:6.1f}  {v[11]:8.1f}")
    print("C. TOUCHDOWN after >= 15 ms in the air (tyre's lowest point one substep before contact; impulses in N s per stance)")
    print("   axle  fore-aft m/s  vertical m/s  impulse first 20 ms  peak load first 20 ms N  brake / stance  push / stance  corr(fore-aft, 20 ms impulse)  n")
    for ax, _ in AX:
        v = m(("td", ax))
        print(f"   {ax}     {v[0]:10.3f}  {v[1]:11.3f}  {v[2]:18.3f}  {v[3]:22.0f}  {v[4]:14.3f}  {v[5]:13.3f}  {v[11]:28.2f}  {v[12]:.0f}")
    print("D. GAIT")
    for ax, _ in AX:
        v = m(("td", ax))
        print(f"   {ax}: stride {v[13] * 1e3:.0f} ms ({1 / v[13]:.2f} Hz), stance {v[6] * 1e3:.0f} ms, stroke (trunk minus axle over a stance) {v[7] * 1e3:.0f} mm, "
              f"sweep speed {v[8]:.3f} m/s, peak load {v[9]:.0f} N, vertical impulse {v[10]:.2f} N s per stance")
    g = m("gait")
    print(f"   limb cycle from the FL thigh angle: {m('stride_hz'):.2f} Hz; mean trunk height {m('height'):.3f} m")
    print(f"   all four wheels off {g[0]:.1f} % (raw contact, no gap closing: {g[8]:.1f} %), exactly one diagonal pair down {g[1]:.1f} %, three or four down {g[2]:.1f} %, "
          f"one wheel down {g[3]:.1f} %; mean load FL / FR / RL / RR {g[4]:.0f} / {g[5]:.0f} / {g[6]:.0f} / {g[7]:.0f} N")
    print("E. STANCE PROFILE (mean over stances; columns: 15-10, 10-5, 5-0 ms before touchdown | ten equal parts of the stance | 0-5, 5-10 ms after lift-off)")
    names = ("load N", "fore-aft force N", "patch fore-aft m/s", "patch vertical m/s", "axle speed m/s", "sweep (trunk - axle) m/s",
             "rim from spin m/s", "rim from calf m/s", "wheel joint speed rad/s", "wheel torque N m", "wheel torque / r N",
             "knee power W", "thigh power W", "knee torque / limit", "thigh torque / limit", "knee torque N m", "thigh torque N m",
             "contact moment on axle / r N", "knee angle rad", "thigh angle rad", "trunk height m")
    for ax, _ in AX:
        pr = m(("prof", ax))
        print(f"   -- {ax}")
        for k, nm in enumerate(names):
            row = pr[:, k]
            f = "{:7.0f}" if np.nanmax(np.abs(row)) >= 100 else ("{:7.1f}" if np.nanmax(np.abs(row)) >= 10 else "{:7.2f}")
            print(f"   {nm:26s}" + "".join(f.format(x) for x in row[:3]) + "  |" + "".join(f.format(x) for x in row[3:13]) + "  |" + "".join(f.format(x) for x in row[13:]))
