"""Where in knee speed are the rear knee's >= 95 % samples (dash window, physics rate)? Per run: share of dash time
the worst rear knee is >= 95 % (the rule's number) split by |dq| band and by driving / braking, so one can see how many
points a cap acting only above a speed would remove. Usage: python knee_sat_hist.py <run dir> [...]"""
import glob, os, sys
import numpy as np
BANDS = [0, 6, 9, 10, 10.5, 11, 11.5, 12.2, 99]
for d in sys.argv[1:]:
    ts = glob.glob(os.path.join(d, "**", "timeseries.npz"), recursive=True)[0]
    with np.load(ts) as tz:
        t0 = float(tz["t"][np.argmax(tz["cmd_vx"] > 0.1)])
    s = np.load(os.path.join(d, "sub.npz"))
    m = s["t"] >= t0
    print(f"== {d}")
    for k in (2, 6, 10, 14):
        tau, lo, hi, dq = s["tau"][m, k], s["tau_lo"][m, k], s["tau_hi"][m, k], s["dq"][m, k]
        b = np.where(tau >= 0, hi, -lo)
        u = np.where(np.abs(tau) < 1e-9, 0.0, np.abs(tau) / np.maximum(b, 1e-9))
        sat = u >= 0.95
        drv = tau * dq > 0
        ad = np.abs(dq)
        row = []
        for a, c in zip(BANDS[:-1], BANDS[1:]):
            inb = (ad >= a) & (ad < c)
            row.append(f"{a:g}-{c:g}: {100 * (sat & inb & drv).mean():4.1f}/{100 * (sat & inb & ~drv).mean():3.1f}")
        print(f"   knee {k}: total {100 * sat.mean():4.1f} % (drive/brake by |dq| band, % of dash time) " + " | ".join(row))
