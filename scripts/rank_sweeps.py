"""Rank scenario-sweep folders with the report's lexicographic checkpoint-selection rule.

    python scripts/rank_sweeps.py analysis/scenario_sweep_dhav1w/abscaps_4400 analysis/scenario_sweep_dhav1w/abscaps_5400_v5.5 ...

Per sweep folder (``<out>/<group>/<case>_s<seed>/metrics.json``) it counts

  1. runs with a self-collision (judge: any self-contact fails)            -> fewer is better
  2. falls (``fell``) or runs that did not finish                          -> fewer
  3. runs with a leg joint beyond the judge's knee-speed limit             -> fewer
     (``leg_speed_peak_frac`` > 12.15 / 9.5157 on the DC model of the sweep; the official rule is unconfirmed)
  4. pass count on the hard groups E (terrain) and H (stacked)             -> more
  5. flat dash time (A/dash_flat_s0)                                       -> faster, among sweeps equal on 1-4
  6. total passes, then mean wheel peak                                    -> tie-breakers

A run passes when it did not fall, finished and had no self-collision (``scripts/_sweep_summary.py``). The sweeps being
compared must use the same actuator model and the same deploy limits. Prints a table, best first.
"""

from __future__ import annotations

import glob
import json
import math
import os
import sys

KNEE_FRAC = 12.15 / 9.5157


def load(folder: str) -> dict:
    runs = []
    for p in sorted(glob.glob(os.path.join(folder, "*", "*", "metrics.json"))):
        case = os.path.basename(os.path.dirname(p))
        group = os.path.basename(os.path.dirname(os.path.dirname(p)))
        runs.append((group, case, json.load(open(p))["metrics"]))
    return {"folder": folder, "runs": runs}


def score(s: dict) -> dict:
    selfc = fell = knee = hard_pass = passes = 0
    wheel = []
    dash = math.inf
    for g, c, m in s["runs"]:
        bad_fall = bool(m["fell"]) or m["end_reason"] not in ("distance", "duration")
        ok = not bad_fall and not m["self_collision"]
        selfc += bool(m["self_collision"])
        fell += bad_fall
        knee += m["leg_speed_peak_frac"] > KNEE_FRAC
        passes += ok
        hard_pass += ok and g in ("E", "H")
        wheel.append(m["wheel_speed_peak"])
        if g == "A" and c == "dash_flat_s0" and m.get("dash_time_s"):
            dash = m["dash_time_s"]
    return {
        "name": os.path.basename(s["folder"].rstrip("/\\")), "runs": len(s["runs"]), "self_collision": selfc,
        "falls": fell, "knee_over": knee, "hard_pass": hard_pass, "dash_flat_s": dash, "passes": passes,
        "wheel_peak_mean": sum(wheel) / max(len(wheel), 1),
    }


def key(r: dict):
    return (r["self_collision"], r["falls"], r["knee_over"], -r["hard_pass"], r["dash_flat_s"], -r["passes"], r["wheel_peak_mean"])


def main(argv: list[str]) -> int:
    if not argv:
        print(__doc__)
        return 2
    rows = sorted((score(load(f)) for f in argv), key=key)
    print("%-34s %4s %7s %5s %10s %9s %9s %7s %8s" % (
        "sweep", "runs", "selfcol", "falls", "knee>12.15", "hard(E+H)", "dash_flat", "passes", "wheel_pk"))
    for r in rows:
        print("%-34s %4d %7d %5d %10d %9d %9.2f %7d %8.1f" % (
            r["name"], r["runs"], r["self_collision"], r["falls"], r["knee_over"], r["hard_pass"],
            r["dash_flat_s"], r["passes"], r["wheel_peak_mean"]))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
