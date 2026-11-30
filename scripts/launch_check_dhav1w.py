"""Launch-squat check on finished ladder (or any eval_scenario) runs: the stance at the start.

XTerra does not deploy a policy that breaks its stance before / at the start of a run. For every run
folder holding a ``timeseries.npz`` this prints the stance while standing, the ride-height drop and
the nose-down pitch in the 1.5 s after the forward command steps up, and PASS / FAIL against

    drop <= 2.5 cm  and  pitch change <= 3 deg  (reference sprint: 2.1-2.4 cm; p16f_500: 6.6-9.3 cm)

    python scripts/launch_check_dhav1w.py results/p16g_500/ladder [more dirs ...] [--csv out.csv]
"""

from __future__ import annotations

import argparse
import csv
from pathlib import Path

import numpy as np


def check(npz: Path, drop_max: float, pitch_max: float, window: float) -> dict | None:
    z = np.load(npz)
    t, h, c = z["t"], z["height"], z["cmd_vx"]
    on = np.flatnonzero(np.abs(c) > 0.01)
    stand = t < (t[on[0]] if on.size else 1.0)
    row = {"run": str(npz.parent), "stand_min": float(h[stand].min()) if stand.any() else float("nan"),
           "stand_max": float(h[stand].max()) if stand.any() else float("nan")}
    if not on.size or c[on[0]] <= 0.5:
        return None
    i0 = on[0]
    w = (t >= t[i0]) & (t < t[i0] + window)
    p = np.degrees(z["pitch"])
    drop = float(h[i0] - h[w].min())
    dp = float(np.abs(p[w] - p[i0]).max())
    row.update(cmd=float(c[i0]), h0=float(h[i0]), drop_cm=100 * drop, pitch_deg=dp,
               ok=bool(drop <= drop_max and dp <= pitch_max))
    return row


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("dirs", nargs="+")
    ap.add_argument("--drop", type=float, default=0.025)
    ap.add_argument("--pitch", type=float, default=3.0)
    ap.add_argument("--window", type=float, default=1.5)
    ap.add_argument("--csv", default=None)
    a = ap.parse_args()
    rows = []
    for d in a.dirs:
        for f in sorted(Path(d).expanduser().rglob("timeseries.npz")):
            r = check(f, a.drop, a.pitch, a.window)
            if r:
                rows.append(r)
    for r in rows:
        print(f"{'PASS' if r['ok'] else 'FAIL'}  {r['run']:60s} cmd {r['cmd']:4.1f}  stand {r['h0']:.3f} m  "
              f"drop {r['drop_cm']:4.1f} cm  pitch {r['pitch_deg']:4.1f} deg")
    n = len(rows)
    print(f"[launch] {sum(r['ok'] for r in rows)}/{n} launches within {100 * a.drop:.1f} cm / {a.pitch:.0f} deg"
          + (f", worst drop {max(r['drop_cm'] for r in rows):.1f} cm" if n else ""))
    if a.csv and rows:
        with open(a.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=list(rows[0].keys()))
            w.writeheader()
            w.writerows(rows)


if __name__ == "__main__":
    main()
