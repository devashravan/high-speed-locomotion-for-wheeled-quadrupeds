"""Rank scenario-sweep folders with the report's lexicographic checkpoint-selection rule.

    python scripts/rank_sweeps.py analysis/scenario_sweep_dhav1w/abscaps_4400 analysis/scenario_sweep_dhav1w/abscaps_5400_v5.5 ...

Per sweep folder (``<out>/<group>/<case>_s<seed>/metrics.json``) it counts

  1. runs with a self-collision (judge: any self-contact fails)            -> fewer is better
  2. falls (``fell``) or runs that did not finish                          -> fewer
  3. runs with a leg joint beyond the judge's knee-speed limit             -> fewer
     (``leg_speed_peak_frac`` is relative to the sweep's own no-load speed: > 12.15 / 9.5157 on the deploy-file
     DC model, > 1 on ``--actuator-model measured``, whose knee no-load speed is 12.15 itself; the official rule is
     unconfirmed)
  4. pass count on the hard groups E (terrain) and H (stacked)             -> more
  5. flat dash time (A/dash_flat_s0)                                       -> faster, among sweeps equal on 1-4
  6. total passes, then mean wheel peak                                    -> tie-breakers

A run passes when it did not fall, finished and had no self-collision (``scripts/_sweep_summary.py``). The sweeps being
compared must use the same actuator model and the same deploy limits. Prints a table, best first.

    --max-payload KG       drop the payload cases above KG (group C ``m<kg>_*``): the evaluator on the server ignores
                           SWEEP_PAYLOADS and runs 10-25 kg; ``--max-payload 10`` gives the judge's 93-case set
    --constrained          also print the CONSTRAINED pick: the fastest flat dash among the sweeps that keep
                           passes >= --min-pass, self-collision runs <= --max-selfcol, falls <= --max-falls and
                           knee-overspeed runs <= --max-knee (Findings_and_suggestions.md: maximise speed only among
                           checkpoints that meet the safety bar). Defaults against clear_6800 (85 / 5 / 6 / 8 on the
                           93-case set, the best-balanced checkpoint): 2 passes less, 8 self-collision runs, 6 falls,
                           twice the knee runs (16): some robustness may go for speed, not much.
"""

from __future__ import annotations

import glob
import json
import math
import os
import sys

KNEE_FRAC = 12.15 / 9.5157  # deploy-file DC model (knee no-load 9.5157 rad/s)
KNEE_FRAC_MEASURED = 1.0  # xTerra's measured curve (knee zero torque at 12.15 rad/s)


def knee_frac(actuator_model: str | None) -> float:
    """The ``leg_speed_peak_frac`` threshold for the judge's 12.15 rad/s knee speed under a run's actuator model."""
    return KNEE_FRAC_MEASURED if actuator_model == "measured" else KNEE_FRAC


def _payload_kg(group: str, case: str) -> float | None:
    """Payload of a group-C case named ``m<kg>_...``, else None."""
    if group != "C" or not case.startswith("m"):
        return None
    head = case[1:].split("_", 1)[0]
    return float(head) if head.isdigit() else None


def load(folder: str, max_payload: float | None = None) -> dict:
    runs = []
    for p in sorted(glob.glob(os.path.join(folder, "*", "*", "metrics.json"))):
        case = os.path.basename(os.path.dirname(p))
        group = os.path.basename(os.path.dirname(os.path.dirname(p)))
        kg = _payload_kg(group, case)
        if max_payload is not None and kg is not None and kg > max_payload:
            continue
        d = json.load(open(p))
        runs.append((group, case, d["metrics"], d.get("meta", {}).get("args", {}).get("actuator_model")))
    return {"folder": folder, "runs": runs}


def score(s: dict) -> dict:
    selfc = fell = knee = hard_pass = passes = 0
    wheel = []
    dash = math.inf
    for g, c, m, model in s["runs"]:
        bad_fall = bool(m["fell"]) or m["end_reason"] not in ("distance", "duration")
        ok = not bad_fall and not m["self_collision"]
        selfc += bool(m["self_collision"])
        fell += bad_fall
        knee += m["leg_speed_peak_frac"] > knee_frac(model)
        passes += ok
        hard_pass += ok and g in ("E", "H")
        wheel.append(m["wheel_speed_peak"])
        if g == "A" and c == "dash_flat_s0" and m.get("dash_time_s"):
            dash = m["dash_time_s"]
    return {
        "name": os.path.basename(s["folder"].rstrip("/\\")), "runs": len(s["runs"]), "self_collision": selfc,
        "falls": fell, "knee_over": knee, "hard_pass": hard_pass, "dash_flat_s": dash, "passes": passes,
        "wheel_peak_mean": sum(wheel) / max(len(wheel), 1),
        "actuator_models": sorted({str(r[3]) for r in s["runs"]}),
    }


def key(r: dict):
    return (r["self_collision"], r["falls"], r["knee_over"], -r["hard_pass"], r["dash_flat_s"], -r["passes"], r["wheel_peak_mean"])


def main(argv: list[str]) -> int:
    import argparse

    ap = argparse.ArgumentParser(add_help=False)
    ap.add_argument("folders", nargs="*")
    ap.add_argument("--max-payload", type=float, default=None)
    ap.add_argument("--constrained", action="store_true")
    ap.add_argument("--min-pass", type=int, default=83)
    ap.add_argument("--max-selfcol", type=int, default=8)
    ap.add_argument("--max-falls", type=int, default=6)
    ap.add_argument("--max-knee", type=int, default=16)
    a = ap.parse_args(argv)
    if not a.folders:
        print(__doc__)
        return 2
    rows = sorted((score(load(f, a.max_payload)) for f in a.folders), key=key)
    models = sorted({m for r in rows for m in r["actuator_models"]})
    if len(models) > 1:
        print(f"WARNING: these sweeps mix actuator models {models}; their dash times and leg numbers are not "
              "comparable (re-sweep with the same --actuator-model)\n")
    print("%-34s %4s %7s %5s %10s %9s %9s %7s %8s" % (
        "sweep", "runs", "selfcol", "falls", "knee>12.15", "hard(E+H)", "dash_flat", "passes", "wheel_pk"))
    for r in rows:
        print("%-34s %4d %7d %5d %10d %9d %9.2f %7d %8.1f" % (
            r["name"], r["runs"], r["self_collision"], r["falls"], r["knee_over"], r["hard_pass"],
            r["dash_flat_s"], r["passes"], r["wheel_peak_mean"]))
    if a.constrained:
        ok = [r for r in rows if r["passes"] >= a.min_pass and r["self_collision"] <= a.max_selfcol
              and r["falls"] <= a.max_falls and r["knee_over"] <= a.max_knee]
        print(f"\nconstrained (passes >= {a.min_pass}, self-collision <= {a.max_selfcol}, falls <= {a.max_falls}, "
              f"knee runs <= {a.max_knee}), fastest flat dash first:")
        for r in sorted(ok, key=lambda r: (r["dash_flat_s"], -r["passes"])):
            print("  %-32s dash %.2f s  passes %d  selfcol %d  falls %d  knee %d" % (
                r["name"], r["dash_flat_s"], r["passes"], r["self_collision"], r["falls"], r["knee_over"]))
        if not ok:
            print("  none: every sweep breaks a limit")
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
