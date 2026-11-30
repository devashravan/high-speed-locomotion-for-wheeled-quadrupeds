"""Pass / fail summary of one Blade Runner test folder (``eval_bladerunner_dhav1w.sh``).

    python scripts/_bladerunner_summary.py <out dir>

Reads ``<out>/cases.tsv`` and each run's ``metrics.json``; writes ``<out>/summary.md`` and
``<out>/summary.csv``.

Every run is judged by the ``_sweep_summary.judge`` next to this script, the rule the team evaluator's
sweep uses: on DOD's evaluator (xterra_eval) that is no fall (70 deg roll / pitch, trunk
on the ground), finished its distance or duration (no progress for 5 s = stuck), no self
collision, every push survived and recovered, and no leaving the track on line-hold runs.

The 52 new runs (groups I-O) must also pass:

* a run that ends on a zero command must come to rest (under 0.15 m/s for 0.5 s);
* a standing run (``zero_*``) must hold the stance over its rest window: drift <= 10 cm,
  yaw drift <= 5 deg, sinking (start height - lowest) <= 2.5 cm.

Exit code 0 when every run passes, 1 otherwise.
"""

from __future__ import annotations

import csv
import inspect
import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from _sweep_summary import judge as sweep_judge  # noqa: E402

SWEEP_GROUPS = ("A", "B", "C", "D", "E", "F", "G")
GROUP_NAMES = {
    "A": "dash", "B": "control", "C": "payload", "D": "pushes", "E": "terrain", "F": "friction",
    "G": "sim-to-real", "I": "standing / zero calibration", "J": "ground types",
    "K": "inclines and plateaus", "L": "ridges", "M": "wet and ice", "N": "braking",
    "O": "extra robustness",
}
STAND_DRIFT_M = 0.10
STAND_YAW_DEG = 5.0
STAND_SINK_M = 0.025

COLS = ("group", "case", "seed", "status", "reason", "end_reason", "distance_m", "dash_time_s", "dash_mean_speed",
        "vx_mean", "vx_held", "tilt_peak_deg", "lateral_peak_m", "wheel_speed_peak", "wheel_over_max_frac",
        "leg_sat_frac", "cot", "stop_time_s", "stop_dist_m", "brake_pitch_peak_deg", "rest_drift_m",
        "rest_yaw_drift_deg", "rest_height_drop_m", "rest_joint_drift_max", "stand_joint_dev_max")


def _f(x, nd=2):
    return "-" if x is None or (isinstance(x, float) and not math.isfinite(x)) else (
        f"{x:.{nd}f}" if isinstance(x, (int, float)) else str(x))


def base_judge(m: dict, args: dict) -> tuple[str, str]:
    """The sweep's own judge; two signatures exist (repo: judge(m) -> (status, reason);
    xterra_eval: judge(m, args) -> (passed, fails, warnings))."""
    if len(inspect.signature(sweep_judge).parameters) >= 2:
        passed, fails, _warns = sweep_judge(m, args)
        return ("PASS", "") if passed else ("FAIL", "; ".join(fails))
    return sweep_judge(m)


def br_judge(name: str, m: dict, args: dict) -> tuple[str, str]:
    status, reason = base_judge(m, args)
    reasons = [reason] if reason else []
    if m.get("stop_cmd_t_s") is not None and m.get("stop_time_s") is None and not m.get("fell"):
        reasons.append("did not come to rest after the stop command")
    if name.startswith("zero_") and not m.get("fell"):
        d, y, h = m.get("rest_drift_m"), m.get("rest_yaw_drift_deg"), m.get("rest_height_drop_m")
        if d is None or y is None or h is None:
            reasons.append("no rest window")
        else:
            if d > STAND_DRIFT_M:
                reasons.append(f"drifted {d * 100:.1f} cm")
            if abs(y) > STAND_YAW_DEG:
                reasons.append(f"yaw drift {y:.1f} deg")
            if h > STAND_SINK_M:
                reasons.append(f"sank {h * 100:.1f} cm")
    return ("PASS", "") if not reasons else ("FAIL", "; ".join(reasons))


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__)
        return 2
    out = Path(sys.argv[1])
    tsv = out / "cases.tsv"
    if not tsv.exists():
        print(f"[summary] no {tsv}")
        return 2
    rows = []
    for line in tsv.read_text().splitlines():
        if not line.strip():
            continue
        g, name, seed, run_dir, _args, _ev = (line.split("\t") + [""] * 6)[:6]
        p = Path(run_dir) / "metrics.json"
        if not p.exists():
            rows.append({"group": g, "case": name, "seed": seed, "status": "ERROR",
                         "reason": f"no metrics.json (see {Path(run_dir) / 'run.log'})"})
            continue
        rep = json.loads(p.read_text())
        m, args = rep.get("metrics", {}), (rep.get("meta") or {}).get("args") or {}
        status, reason = base_judge(m, args) if g in SWEEP_GROUPS else br_judge(name, m, args)
        rows.append({"group": g, "case": name, "seed": seed, "status": status, "reason": reason,
                     **{k: m.get(k) for k in COLS[5:]}})

    with open(out / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    def ok(rs):
        return sum(r["status"] == "PASS" for r in rs)

    base_rows = [r for r in rows if r["group"] in SWEEP_GROUPS]
    new = [r for r in rows if r["group"] not in SWEEP_GROUPS]
    n, bad = len(rows), [r for r in rows if r["status"] != "PASS"]
    policy = (out / "policy.txt").read_text().strip() if (out / "policy.txt").exists() else "?"
    L = [f"# Blade Runner test: {ok(rows)}/{n} runs passed", "",
         f"Policy `{policy}`.", "",
         f"- the scenario sweep (A-G): **{ok(base_rows)}/{len(base_rows)}**",
         f"- Blade Runner new runs (I-O): **{ok(new)}/{len(new)}**", "",
         "| group | what | passed | failed runs |", "|---|---|---|---|"]
    groups = sorted({r["group"] for r in rows})
    for g in groups:
        rg = [r for r in rows if r["group"] == g]
        fails = sorted({f"{r['case']}_s{r['seed']}" for r in rg if r["status"] != "PASS"})
        L.append(f"| {g} | {GROUP_NAMES.get(g, '')} | {ok(rg)}/{len(rg)} | {', '.join(fails) or '-'} |")
    L += ["", "| group | case | seed | status | reason | dist m | dash s | vx mean | tilt peak | wheel peak | "
          "stop s | stop m | rest drift cm | rest yaw | sink cm |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        cm = lambda k: _f(r.get(k) * 100, 1) if isinstance(r.get(k), (int, float)) else "-"  # noqa: E731
        L.append(f"| {r['group']} | {r['case']} | {r['seed']} | {r['status']} | {r['reason'] or ''} | "
                 f"{_f(r.get('distance_m'), 1)} | {_f(r.get('dash_time_s'))} | {_f(r.get('vx_mean'))} | "
                 f"{_f(r.get('tilt_peak_deg'), 1)} | {_f(r.get('wheel_speed_peak'), 1)} | "
                 f"{_f(r.get('stop_time_s'))} | {_f(r.get('stop_dist_m'))} | {cm('rest_drift_m')} | "
                 f"{_f(r.get('rest_yaw_drift_deg'), 1)} | {cm('rest_height_drop_m')} |")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:9 + len(groups)]))
    print(f"[summary] wrote {out / 'summary.md'} and {out / 'summary.csv'}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
