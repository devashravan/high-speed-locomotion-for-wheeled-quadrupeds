"""Table for delay_diag.sh + what the evaluator records about the self-collision (keys, first time, pairs)."""
import glob
import json
import os

import numpy as np

H = os.path.expanduser("~/claude_stab/speed")
print("case       | n fall sc | held  peak | rollRMS | first self-contact t (s) | self-contact ticks %")
for tag in ("l10_vmax", "l20_vmax", "l30_v3", "l30_v4", "l30_v5"):
    n = fall = sc = 0; held, peak, rr, t1, share = [], [], [], [], []
    for p in sorted(glob.glob(f"{H}/b1_diag/{tag}_s*")):
        try:
            m = json.load(open(f"{p}/metrics.json"))["metrics"]; z = np.load(f"{p}/timeseries.npz")
        except Exception:                                      # noqa: BLE001
            continue
        n += 1; fall += bool(m.get("fell")); sc += bool(m.get("self_collision"))
        held.append(float(m.get("vx_held", np.nan))); peak.append(float(m.get("vx_peak", np.nan)))
        roll = np.degrees(z["roll"]); st = z["vx"] >= 0.9 * max(held[-1], 0.1)
        rr.append(float(np.sqrt(np.mean((roll[st] - roll[st].mean()) ** 2))) if st.any() else np.nan)
        if "self_contacts" in z.files:
            c = z["self_contacts"] > 0
            share.append(100 * c.mean())
            if c.any():
                t1.append(float(z["t"][np.argmax(c)]))
    if n:
        print(f"{tag:10s} | {n} {fall:4d} {sc:2d} | {np.nanmean(held):5.2f} {np.nanmean(peak):5.2f} | {np.nanmean(rr):7.2f} | "
              f"{' '.join(f'{x:.2f}' for x in t1) or '-':24s} | {np.mean(share) if share else float('nan'):.2f}")
# what does the evaluator say about the pair? (one 30 ms run of the sweep)
for p in sorted(glob.glob(f"{H}/b1_delay/b919c7_l30_p0_s0"))[:1]:
    j = json.load(open(f"{p}/metrics.json"))
    def walk(d, pre=""):
        for k, v in d.items():
            if isinstance(v, dict):
                walk(v, pre + k + ".")
            elif any(w in (pre + k).lower() for w in ("self", "collision", "contact_pair", "pairs")):
                print("  ", pre + k, "=", str(v)[:300])
    walk(j)
    z = np.load(f"{p}/timeseries.npz")
    c = z["self_contacts"] > 0
    print(f"   30 ms cap 7 seed 0: self-contact ticks {100 * c.mean():.2f} %, first at t = {z['t'][np.argmax(c)]:.2f} s, "
          f"vx then {z['vx'][np.argmax(c)]:.2f}")
