"""Pass / fail summary of one ``eval_scenario_dhav1w.sh`` sweep folder.

    python scripts/_sweep_summary.py <sweep out dir>

Reads ``<out>/cases.tsv`` (group, case, seed, run dir, args) and each run's
``metrics.json``, and writes ``<out>/summary.md`` and ``<out>/summary.csv``.

A run PASSES when it did not fall (70 deg roll / pitch or trunk contact), it
completed (reached its distance, or ran its duration; a distance run that made
no progress for 5 s ends ``stuck`` and fails), and it had no self collision:
the problem statement's "must not fall" and "no self collisions". A run with no
``metrics.json`` (crashed) counts as an ERROR. The sweep passes only if every
run passes. Exit code 0 on a full pass, 1 otherwise.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

COLS = ("group", "case", "seed", "status", "reason", "dash_time_s", "vx_held", "vx_mean", "speed_peak",
        "tilt_peak_deg", "distance_m", "end_reason")


def _f(x, nd=2):
    return "-" if x is None or (isinstance(x, float) and not math.isfinite(x)) else (
        f"{x:.{nd}f}" if isinstance(x, (int, float)) else str(x))


def judge(m: dict) -> tuple[str, str]:
    reasons = []
    if m.get("fell"):
        reasons.append(f"fell ({m.get('fall_cause')})")
    if not m.get("completed"):
        reasons.append(f"not completed ({m.get('end_reason')})")
    if m.get("self_collision"):
        reasons.append(f"self collision ({_f(m.get('self_collision_s'))} s)")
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
        g, name, seed, run_dir, _args = (line.split("\t") + [""] * 5)[:5]
        p = Path(run_dir) / "metrics.json"
        if not p.exists():
            rows.append({"group": g, "case": name, "seed": seed, "status": "ERROR",
                         "reason": f"no metrics.json (see {Path(run_dir) / 'run.log'})"})
            continue
        m = json.loads(p.read_text()).get("metrics", {})
        status, reason = judge(m)
        rows.append({"group": g, "case": name, "seed": seed, "status": status, "reason": reason,
                     **{k: m.get(k) for k in COLS if k not in ("group", "case", "seed", "status", "reason")}})

    with open(out / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    n = len(rows)
    bad = [r for r in rows if r["status"] != "PASS"]
    policy = (out / "policy.txt").read_text().strip() if (out / "policy.txt").exists() else "?"
    L = [f"# Scenario sweep: {'PASS' if not bad else 'FAIL'} ({n - len(bad)}/{n} runs passed)", "",
         f"Policy `{policy}`.", ""]
    groups = sorted({r["group"] for r in rows})
    L += ["| group | passed | failed cases |", "|---|---|---|"]
    for g in groups:
        rg = [r for r in rows if r["group"] == g]
        fails = sorted({f"{r['case']}_s{r['seed']}" for r in rg if r["status"] != "PASS"})
        L.append(f"| {g} | {sum(r['status'] == 'PASS' for r in rg)}/{len(rg)} | {', '.join(fails) or '-'} |")
    L += ["", "| group | case | seed | status | reason | dash s | vx held | vx mean | tilt peak | dist m |",
          "|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['group']} | {r['case']} | {r['seed']} | {r['status']} | {r['reason'] or ''} | "
                 f"{_f(r.get('dash_time_s'))} | {_f(r.get('vx_held'))} | {_f(r.get('vx_mean'))} | "
                 f"{_f(r.get('tilt_peak_deg'), 1)} | {_f(r.get('distance_m'), 1)} |")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    print("\n".join(L[:4 + len(groups) + 2]))
    print(f"[summary] wrote {out / 'summary.md'} and {out / 'summary.csv'}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
