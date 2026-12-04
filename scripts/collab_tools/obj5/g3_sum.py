"""Summarise gear-3 takeover dashes: end reason, 100 m time, peak, mean speed after takeover (and over the last 5 s),
pitch range, airborne share, same-side gap minimum, self contacts. Usage: python g3_sum.py <run dir> [...]"""
import json, os, re, sys
import numpy as np
for d in sys.argv[1:]:
    try:
        m = json.load(open(os.path.join(d, "metrics.json")))
    except Exception as e:
        print(d, "no metrics", e); continue
    flat = {}
    def walk(x, p=""):
        if isinstance(x, dict):
            for k, v in x.items():
                walk(v, f"{p}{k}.")
        else:
            flat[p[:-1]] = x
    walk(m)
    get = lambda *ks: next((flat[k] for k in flat if any(k.endswith(q) for q in ks)), None)
    log = open(os.path.join(d, "log.txt"), errors="ignore").read()
    tk = re.search(r"takeover at t ([\d.]+)", log)
    t_on = float(tk.group(1)) if tk else None
    ts = np.load(os.path.join(d, "timeseries.npz"), allow_pickle=True)
    t, vx, pitch = ts["t"], ts["vx"], np.degrees(ts["pitch"])
    s = ""
    if t_on is not None:
        a = t >= t_on + 0.5
        if a.sum() > 5:
            s = (f"after takeover: mean {vx[a].mean():.2f} peak {vx[a].max():.2f}, last-2s mean {vx[t >= t[-1] - 2].mean():.2f},"
                 f" pitch {np.percentile(pitch[a], 1):+.1f}..{np.percentile(pitch[a], 99):+.1f} deg, ran {t[-1] - t_on:.1f} s")
    air = ""
    sp = os.path.join(d, "sub.npz")
    if os.path.exists(sp) and t_on is not None:
        z = np.load(sp, allow_pickle=True)
        tt = z["t"]; F = z["F"]; dt = float(np.median(np.diff(tt))); k = max(1, int(round(0.025 / dt)))
        con = np.stack([np.convolve(F[:, i, 2], np.ones(k) / k, mode="same") for i in range(4)], 1) > 20.0
        mm = tt >= t_on + 0.5
        if mm.sum() > 100:
            air = f" airborne {100 * (con[mm].sum(1) == 0).mean():.0f} %"
            ap = z["axle_p"][mm]
            g = min(np.linalg.norm(ap[:, 0] - ap[:, 2], axis=1).min(), np.linalg.norm(ap[:, 1] - ap[:, 3], axis=1).min())
            air += f", gap after takeover {1000 * g:.0f} mm"
    print(f"{os.path.relpath(d)}: end {get('end_reason')} t100 {get('time_to_distance_s', 'finish_time_s')} peak {get('vx_peak', 'peak_vx')}"
          f" self {get('self_contacts')} gapmin {get('wheel_gap_min_mm')} | {s}{air}")
