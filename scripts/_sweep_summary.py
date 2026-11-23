"""Pass / fail summary of one ``eval_scenario_dhav1w.sh`` sweep folder.

    python scripts/_sweep_summary.py <sweep out dir>

Reads ``<out>/cases.tsv`` (group, case, seed, run dir, args) and each run's
``metrics.json``, and writes ``<out>/summary.md`` and ``<out>/summary.csv``.

A run PASSES when it did not fall (70 deg roll / pitch or trunk contact), it
completed (reached its distance, or ran its duration; a distance run that made
no progress for 5 s ends ``stuck`` and fails), and it had no self collision:
the problem statement's "must not fall" and "no self collisions". A run with no
``metrics.json`` (crashed) counts as an ERROR.

OUT OF SPEC: a run whose payload is above the judge's 10 kg cap (16 Nov; the
15 / 20 / 25 kg cases of Deva's original 114-run sweep) is marked OUT OF SPEC
in every table and reported on its own line. The verdict and the exit code
count IN-SPEC runs only (exit 0 when every in-spec run passes, 1 otherwise);
out-of-spec runs are a robustness margin, never a requirement.
"""

from __future__ import annotations

import csv
import json
import math
import sys
from pathlib import Path

COLS = ("group", "case", "seed", "spec", "status", "reason", "dash_time_s", "vx_held", "vx_mean", "speed_peak",
        "tilt_peak_deg", "distance_m", "end_reason")

PAYLOAD_CAP_KG = 10.0  # judge, 16 Nov (CLAUDE.md section 1, item 9)
OOS = "OUT OF SPEC"


def spec_of(args: str) -> str:
    """``"in"``, or ``"OUT OF SPEC (payload N kg > 10 kg cap)"`` from the run's eval args."""
    toks = args.replace("\\", " ").split()
    for i, t in enumerate(toks[:-1]):
        if t == "--payload-kg":
            try:
                kg = float(toks[i + 1])
            except ValueError:
                continue
            if kg > PAYLOAD_CAP_KG + 1e-9:
                return f"{OOS} (payload {kg:g} kg > {PAYLOAD_CAP_KG:g} kg cap)"
    return "in"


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
        g, name, seed, run_dir, args = (line.split("\t") + [""] * 5)[:5]
        spec = spec_of(args)
        p = Path(run_dir) / "metrics.json"
        if not p.exists():
            rows.append({"group": g, "case": name, "seed": seed, "spec": spec, "status": "ERROR",
                         "reason": f"no metrics.json (see {Path(run_dir) / 'run.log'})"})
            continue
        m = json.loads(p.read_text()).get("metrics", {})
        status, reason = judge(m)
        rows.append({"group": g, "case": name, "seed": seed, "spec": spec, "status": status, "reason": reason,
                     **{k: m.get(k) for k in COLS if k not in ("group", "case", "seed", "spec", "status", "reason")}})

    with open(out / "summary.csv", "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)

    def oos(r):
        return r["spec"] != "in"

    def tag(r):
        return f"{r['status']} [{OOS}]" if oos(r) else r["status"]

    ins = [r for r in rows if not oos(r)]
    outs = [r for r in rows if oos(r)]
    bad = [r for r in ins if r["status"] != "PASS"]
    npass_out = sum(r["status"] == "PASS" for r in outs)
    policy = (out / "policy.txt").read_text().strip() if (out / "policy.txt").exists() else "?"
    L = [f"# Scenario sweep: {'PASS' if not bad else 'FAIL'} in spec ({len(ins) - len(bad)}/{len(ins)} in-spec runs passed)", ""]
    if outs:
        L += [f"**{OOS}: {npass_out}/{len(outs)} passed** (payload above the judge's {PAYLOAD_CAP_KG:g} kg cap, "
              f"16 Nov). Not required, not counted in the verdict.", ""]
    L += [f"Policy `{policy}`.", ""]
    groups = sorted({r["group"] for r in rows})
    L += ["| group | in spec passed | in-spec failed cases | out of spec passed | out-of-spec failed cases |",
          "|---|---|---|---|---|"]
    for g in groups:
        rg = [r for r in rows if r["group"] == g]
        gi, go = [r for r in rg if not oos(r)], [r for r in rg if oos(r)]
        fi = sorted({f"{r['case']}_s{r['seed']}" for r in gi if r["status"] != "PASS"})
        fo = sorted({f"{r['case']}_s{r['seed']}" for r in go if r["status"] != "PASS"})
        so = f"{sum(r['status'] == 'PASS' for r in go)}/{len(go)} ({OOS})" if go else "-"
        L.append(f"| {g} | {sum(r['status'] == 'PASS' for r in gi)}/{len(gi)} | {', '.join(fi) or '-'} | "
                 f"{so} | {', '.join(fo) or '-'} |")
    L += ["", "| group | case | seed | spec | status | reason | dash s | vx held | vx mean | tilt peak | dist m |",
          "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['group']} | {r['case']} | {r['seed']} | {'in' if not oos(r) else OOS} | {tag(r)} | "
                 f"{r['reason'] or ''} | "
                 f"{_f(r.get('dash_time_s'))} | {_f(r.get('vx_held'))} | {_f(r.get('vx_mean'))} | "
                 f"{_f(r.get('tilt_peak_deg'), 1)} | {_f(r.get('distance_m'), 1)} |")
    (out / "summary.md").write_text("\n".join(L) + "\n")
    head = L.index("| group | in spec passed | in-spec failed cases | out of spec passed | out-of-spec failed cases |")
    print("\n".join(L[:head + 2 + len(groups)]))
    print(f"[summary] wrote {out / 'summary.md'} and {out / 'summary.csv'}")
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
