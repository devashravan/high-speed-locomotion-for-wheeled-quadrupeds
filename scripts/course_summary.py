#!/usr/bin/env python3
"""Summarise eval_course_dhav1w.py output: per speed (and seed), the result,
the 1 s top speed, the average over the whole course and over each section,
the worst tilt and its margin to the 70 deg cutoff, near-falls, and for a
fall the forensic narrative (where, at what speed, why).

  python scripts/course_summary.py analysis/course100/<name> [<name2> ...]
  python scripts/course_summary.py analysis/course100/<name> --brief    # one line per run
"""
import csv
import sys
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8", errors="replace")


def f(x, fmt="{:.2f}"):
    try:
        return fmt.format(float(x))
    except (TypeError, ValueError):
        return "-"


def main(argv):
    brief = "--brief" in argv
    for d in map(Path, [a for a in argv if not a.startswith("--")]):
        print(f"\n== {d}")
        if not (d / "course_runs.csv").exists():
            print("   (no course_runs.csv: the course eval did not run or crashed)")
            continue
        runs = list(csv.DictReader(open(d / "course_runs.csv", encoding="utf-8")))
        segs = list(csv.DictReader(open(d / "course_segments.csv", encoding="utf-8"))) \
            if (d / "course_segments.csv").exists() else []
        for r in runs:
            dist, t = float(r["distance_m"]), float(r["course_time_s"])
            seed = f" seed {r['seed']}" if r.get("seed") not in (None, "", "0") else ""
            print(f"cmd {f(r['speed_cmd'], '{:.1f}')} m/s{seed} | {r['result']:>12s} | {dist:6.1f} m in {t:5.1f} s | "
                  f"avg {dist / max(t, 1e-6):.2f} m/s | top 1 s {f(r['vx_peak_1s'])} m/s | max {f(r['vx_max'])} m/s | "
                  f"worst tilt {f(r.get('tilt_worst_deg'), '{:.1f}')} deg (margin {f(r.get('margin_to_fall_deg'), '{:.0f}')})"
                  f" | near-falls {r.get('near_falls') or 0}")
            if r.get("fall_detail"):
                print(f"    FALL: {r['fall_detail']}")
            elif r.get("near_fall_where"):
                print(f"    near-falls: {r['near_fall_where']}")
            if brief:
                continue
            for s in segs:
                if s.get("entered") == "True" and s.get("speed_cmd") == r["speed_cmd"] \
                        and s.get("seed", r.get("seed")) == r.get("seed"):
                    print(f"    {s['section']:8s} {f(s['time_s'], '{:5.1f}')} s | avg {f(s['progress_speed'])} m/s | "
                          f"top 1 s {f(s['vx_peak_1s'])} | roll {f(s['roll_max_deg'], '{:.0f}')} deg | "
                          f"pitch {f(s['pitch_max_deg'], '{:.0f}')} deg"
                          + (" | FELL HERE" if s.get("fell_here") == "True" else "")
                          + (" | STUCK HERE" if s.get("stuck_here") == "True" else ""))


if __name__ == "__main__":
    main(sys.argv[1:])
