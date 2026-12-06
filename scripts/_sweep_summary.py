#!/usr/bin/env python3
"""Summarise an eval_scenario_dhav1w.sh sweep: one row per run, pass / fail per
the sweep's rule, a table per group and the failed runs with the command that
reproduces each.

    python scripts/_sweep_summary.py <sweep_dir>

Reads ``<sweep_dir>/cases.tsv`` (written by the sweep: group, name, seed,
output dir, the case's eval_scenario args) and each run's ``metrics.json``.
Writes ``summary.csv`` and ``summary.md`` into ``<sweep_dir>``.

A run PASSES when it ends by finishing its distance or its duration, and has
no fall (70 deg tilt or trunk contact), no self-collision, every push survived
and recovered within the push window, and (for runs holding the track centre
line) never left the track. Leg / calf contact with the ground, wheel speed
above the wheel free-spin ceiling (40 rad/s, or --wheel-max-speed) and joint-target clipping are reported as warnings only.
"""

from __future__ import annotations

import csv
import json
import math
import shlex
import sys
from pathlib import Path

GROUPS = {
    "A": "Dash",
    "B": "Control",
    "C": "Payload and COM shift",
    "D": "Push (250 N, 0.1 s)",
    "E": "Terrain",
    "F": "Friction",
    "G": "Sim-to-real",
    "H": "Stacked worst cases",
}

COLUMNS = [
    "group", "name", "seed", "result", "reason", "warnings", "end_reason",
    "distance_m", "run_time_s", "dash_time_s", "dash_mean_speed", "vx_mean", "speed_held",
    "vx_err_rms", "wz_err_rms", "tilt_peak_deg", "tilt_margin_deg", "heading_err_peak_deg",
    "lateral_peak_m", "push_count", "push_survived", "push_recover_s_max", "cot",
    "cot_worst_1s", "power_peak_W", "wheel_slip_mean", "out",
]


def _num(v):
    return v if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def judge(m: dict, args: dict) -> tuple[bool, list[str], list[str]]:
    """(passed, fail reasons, warnings) for one run's metrics."""
    fails, warns = [], []
    end = m.get("end_reason")
    if m.get("fell"):
        fails.append(f"fell ({m.get('fall_cause')}) at {m.get('fall_distance_m') or 0:.1f} m")
    elif end not in ("distance", "duration"):
        fails.append(f"ended: {end}")
    if m.get("self_collision"):
        fails.append("self-collision")
    n_push = m.get("push_count") or 0
    if n_push:
        if (m.get("push_survived") or 0) < n_push:
            fails.append(f"push: survived {m.get('push_survived')}/{n_push}")
        elif _num(m.get("push_recover_s_max")) is None:
            fails.append("push: not recovered")
    if args.get("heading_hold") == "line" and (m.get("off_track_frac") or 0) > 0:
        fails.append("left the track")
    if m.get("body_contact"):
        warns.append(f"leg contact {m.get('body_contact_s', 0):.2f} s")
    if (m.get("wheel_over_max_frac") or 0) > 0:
        warns.append(f"wheel > {m.get('wheel_max_speed', 40.0):g} rad/s {100 * m['wheel_over_max_frac']:.1f} %")
    if (m.get("target_clip_frac") or 0) > 0:
        warns.append(f"target clip {100 * m['target_clip_frac']:.1f} %")
    return not fails, fails, warns


def _fmt(v, nd=2):
    if v is None or v == "":
        return "-"
    if isinstance(v, bool):
        return "yes" if v else "no"
    if isinstance(v, float):
        return f"{v:.{nd}f}" if math.isfinite(v) else "-"
    return str(v)


def main() -> int:
    if len(sys.argv) != 2:
        print(__doc__, file=sys.stderr)
        return 2
    root = Path(sys.argv[1])
    manifest = root / "cases.tsv"
    if not manifest.exists():
        print(f"[summary] no {manifest}", file=sys.stderr)
        return 2
    policy = (root / "policy.txt").read_text().strip() if (root / "policy.txt").exists() else "<policy>"

    rows, meta0 = [], None
    with open(manifest) as f:
        for line in f:
            if not line.strip():
                continue
            group, name, seed, out, argstr = line.rstrip("\n").split("\t")
            row = {"group": group, "name": name, "seed": int(seed), "out": out,
                   "cmd": f"python scripts/eval_scenario_dhav1w.py --policy {shlex.quote(policy)} "
                          f"--name {name} --seed {seed} {argstr}"}
            mpath = Path(out) / "metrics.json"
            if not mpath.exists():
                row.update(result="MISSING", reason="no metrics.json (crashed or not run)", warnings="")
                rows.append(row)
                continue
            rep = json.loads(mpath.read_text())
            meta0 = meta0 or rep["meta"]
            m = rep["metrics"]
            ok, fails, warns = judge(m, rep["meta"].get("args", {}))
            row.update({k: m.get(k) for k in COLUMNS if k in m})
            row.update(result="PASS" if ok else "FAIL", reason="; ".join(fails), warnings="; ".join(warns))
            rows.append(row)

    with open(root / "summary.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=COLUMNS, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if r.get(k) is None else r.get(k)) for k in COLUMNS})

    md = ["# Scenario sweep", ""]
    md.append(f"- Policy: `{policy}`")
    if meta0:
        md.append(f"- deploy.yaml twist limits: `{meta0.get('deploy_twist_limits')}`")
        md.append(f"- Robot mass: {meta0.get('mass_robot_kg', 0):.2f} kg")
    n_pass = sum(r["result"] == "PASS" for r in rows)
    md += [f"- Runs: {len(rows)}, passed {n_pass}, failed "
           f"{sum(r['result'] == 'FAIL' for r in rows)}, missing {sum(r['result'] == 'MISSING' for r in rows)}", ""]

    md += ["## Overview", "",
           "| Group | Runs | Pass | Worst tilt margin [deg] | Slowest push recovery [s] | Mean CoT | Worst 1 s CoT |",
           "|---|---|---|---|---|---|---|"]
    for g, title in GROUPS.items():
        gr = [r for r in rows if r["group"] == g]
        if not gr:
            continue
        done = [r for r in gr if r["result"] != "MISSING"]
        tm = [_num(r.get("tilt_margin_deg")) for r in done]
        rec = [_num(r.get("push_recover_s_max")) for r in done]
        cot = [_num(r.get("cot")) for r in done]
        cw = [_num(r.get("cot_worst_1s")) for r in done]
        tm, rec, cot, cw = ([v for v in x if v is not None] for x in (tm, rec, cot, cw))
        md.append(f"| {g}. {title} | {len(gr)} | {sum(r['result'] == 'PASS' for r in gr)}/{len(gr)} | "
                  f"{_fmt(min(tm) if tm else None, 1)} | {_fmt(max(rec) if rec else None)} | "
                  f"{_fmt(sum(cot) / len(cot) if cot else None)} | {_fmt(max(cw) if cw else None)} |")
    md.append("")

    for g, title in GROUPS.items():
        gr = [r for r in rows if r["group"] == g]
        if not gr:
            continue
        md += [f"## {g}. {title}", "",
               "| Case | Seed | Result | Distance [m] | Dash [s] | vx mean | Held speed | vx err | wz err | "
               "Tilt peak [deg] | Heading peak [deg] | Lateral peak [m] | Push recover [s] | CoT | Notes |",
               "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
        for r in gr:
            notes = "; ".join(x for x in (r.get("reason"), r.get("warnings")) if x)
            md.append(f"| {r['name']} | {r['seed']} | {r['result']} | {_fmt(r.get('distance_m'), 1)} | "
                      f"{_fmt(r.get('dash_time_s'), 1)} | {_fmt(r.get('vx_mean'))} | {_fmt(r.get('speed_held'))} | "
                      f"{_fmt(r.get('vx_err_rms'))} | {_fmt(r.get('wz_err_rms'))} | "
                      f"{_fmt(r.get('tilt_peak_deg'), 1)} | {_fmt(r.get('heading_err_peak_deg'), 1)} | "
                      f"{_fmt(r.get('lateral_peak_m'))} | {_fmt(r.get('push_recover_s_max'))} | "
                      f"{_fmt(r.get('cot'))} | {notes} |")
        md.append("")

    bad = [r for r in rows if r["result"] != "PASS"]
    md += ["## Failed runs", ""]
    if not bad:
        md.append("None.")
    for r in bad:
        md += [f"- **{r['group']}/{r['name']} seed {r['seed']}**: {r.get('reason')}", "",
               f"  ```bash\n  {r['cmd']}\n  ```", ""]
    (root / "summary.md").write_text("\n".join(md) + "\n")

    print(f"[summary] {n_pass}/{len(rows)} runs passed")
    for g in GROUPS:
        gr = [r for r in rows if r["group"] == g]
        if gr:
            print(f"  {g}. {GROUPS[g]:<24} {sum(r['result'] == 'PASS' for r in gr):>3}/{len(gr)}")
    for r in bad:
        print(f"  {r['result']:<7} {r['group']}/{r['name']} seed {r['seed']}: {r.get('reason')}")
    print(f"[summary] {root / 'summary.md'}, {root / 'summary.csv'}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
