"""Objective 5 step 1: touchdown events from the physics-step logger (sub.npz of eval_obj4_sub.py).
Per wheel (FL FR RL RR), onset = first substep with ground normal force > F_ON for >= 2 substeps after >= 20 ms with no
contact. Pre-impact sample = last substep with no contact before onset. At that sample:
  contact-point velocity v_c = v_axle + w_wheel x r_c, r_c = -r * (unit vector in the wheel plane pointing down)
  v_t = forward (world x) component of v_c, v_n = vertical component (negative = moving down)
  hip-axle line angle phi = atan2(x_axle - x_hip, -(z_axle - z_hip)) (world frame, + = axle ahead of hip); its rate
  averaged over the last 20 ms before onset = executed retraction rate (negative = swinging back)
Braking impulse J_brake = integral over the first 20 ms after onset of min(F_x, 0) (N s, negative = braking); the same
integral over the 20 ms BEFORE onset is the noise floor (should be ~0). Whole-stride: per wheel, positive and negative
forward impulse over each stance. Entry speed = trunk vx at onset.
Usage: python rt_events.py <run dir> [<run dir> ...]  (writes events.csv next to each sub.npz and prints a summary)"""
import csv, glob, json, os, sys
import numpy as np

R_WHEEL = 0.086
F_ON = 5.0
NAMES = ("FL", "FR", "RL", "RR")


def events(run):
    z = np.load(os.path.join(run, "sub.npz"))
    dt = float(z["sim_dt"])
    t, F, nc = z["t"], z["F"], z["nc"]
    ap, av, ww, ax = z["axle_p"], z["axle_v"], z["wheel_w"], z["axis"]
    hp = z["hip_p"]
    bv = z["base_v"]
    n = len(t)
    quiet = int(round(0.020 / dt))
    w20 = int(round(0.020 / dt))
    rows = []
    for k in range(4):
        fz = F[:, k, 2]
        on = (fz > F_ON)
        free = 0
        i = 0
        while i < n - 2:
            if nc[i, k] == 0:
                free += 1
            else:
                free = 0 if not on[i] else free
            if on[i] and on[i + 1] and free == 0 and i > 0 and nc[i - 1, k] == 0:
                pass
            if on[i] and on[i + 1]:
                # count no-contact substeps immediately before i
                j = i - 1
                while j >= 0 and nc[j, k] == 0:
                    j -= 1
                gap_steps = i - 1 - j
                if gap_steps >= quiet:
                    pre = i - 1
                    a = ax[pre, k] / max(np.linalg.norm(ax[pre, k]), 1e-9)
                    d = np.array([0.0, 0.0, 1.0]) - a[2] * a
                    d = d / max(np.linalg.norm(d), 1e-9)
                    rc = -R_WHEEL * d
                    vc = av[pre, k] + np.cross(ww[pre, k], rc)
                    lo = max(0, pre - w20)
                    dx = ap[lo:pre + 1, k, 0] - hp[lo:pre + 1, k, 0]
                    dz = ap[lo:pre + 1, k, 2] - hp[lo:pre + 1, k, 2]
                    phi = np.arctan2(dx, -dz)
                    phidot = (phi[-1] - phi[0]) / max((len(phi) - 1) * dt, dt)
                    seg = slice(i, min(n, i + w20))
                    jb = float(np.minimum(F[seg, k, 0], 0.0).sum() * dt)
                    jpos = float(np.maximum(F[seg, k, 0], 0.0).sum() * dt)
                    segp = slice(max(0, i - w20), i)
                    jnoise = float(np.minimum(F[segp, k, 0], 0.0).sum() * dt)
                    # whole stance: until the force stays off for 10 ms
                    e = i
                    off = 0
                    while e < n and off < int(round(0.010 / dt)):
                        off = off + 1 if fz[e] <= F_ON else 0
                        e += 1
                    st = slice(i, e)
                    rows.append(dict(wheel=NAMES[k], t=float(t[i]), vx=float(bv[i, 0]), v_t=float(vc[0]), v_n=float(vc[2]),
                                     v_axle_x=float(av[pre, k, 0]), phi=float(phi[-1]), phidot=float(phidot),
                                     J_brake20=jb, J_push20=jpos, J_noise=jnoise,
                                     J_neg_stance=float(np.minimum(F[st, k, 0], 0.0).sum() * dt),
                                     J_pos_stance=float(np.maximum(F[st, k, 0], 0.0).sum() * dt),
                                     stance_ms=float((e - i) * dt * 1000), Fz_peak=float(fz[st].max())))
                    i = e
                    continue
            i += 1
    return rows


def summary(run, rows):
    rear = [r for r in rows if r["wheel"] in ("RL", "RR")]
    out = {}
    for band, (lo, hi) in (("5.5-5.8", (5.5, 5.8)), ("6.1-6.3", (6.1, 6.3)), ("sprint>5.5", (5.5, 9.0))):
        b = [r for r in rear if lo <= r["vx"] < hi]
        if b:
            out[band] = dict(n=len(b), J_brake_med=float(np.median([r["J_brake20"] for r in b])),
                             J_noise_med=float(np.median([r["J_noise"] for r in b])),
                             v_t_med=float(np.median([r["v_t"] for r in b])), v_n_med=float(np.median([r["v_n"] for r in b])),
                             phidot_med=float(np.median([r["phidot"] for r in b])),
                             stance_ms_med=float(np.median([r["stance_ms"] for r in b])),
                             J_neg_stance_med=float(np.median([r["J_neg_stance"] for r in b])),
                             J_pos_stance_med=float(np.median([r["J_pos_stance"] for r in b])))
    return out


if __name__ == "__main__":
    for run in sys.argv[1:]:
        rows = events(run)
        with open(os.path.join(run, "events.csv"), "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)
        s = summary(run, rows)
        json.dump(s, open(os.path.join(run, "events_summary.json"), "w"), indent=1)
        print(os.path.basename(run), "events", len(rows), "(rear", sum(r["wheel"] in ("RL", "RR") for r in rows), ")")
        for k, v in s.items():
            print(f"  {k:10s} n {v['n']:3d} | J_brake20 med {v['J_brake_med']:+.3f} N s (noise {v['J_noise_med']:+.4f}) | "
                  f"v_t {v['v_t_med']:+.2f} v_n {v['v_n_med']:+.2f} m/s | phidot {v['phidot_med']:+.2f} rad/s | "
                  f"stance {v['stance_ms_med']:.0f} ms | stance J- {v['J_neg_stance_med']:+.3f} J+ {v['J_pos_stance_med']:+.3f}")
