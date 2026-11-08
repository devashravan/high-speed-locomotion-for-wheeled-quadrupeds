#!/usr/bin/env python3
"""Summarise eval_course_dhav1w.py output: per speed, the 1 s top speed and the
average speed over the whole course and over each section.

  python scripts/course_summary.py analysis/course100/<name> [<name2> ...]
"""
import csv
import sys
from pathlib import Path


def f(x, fmt="{:.2f}"):
    try:
        return fmt.format(float(x))
    except (TypeError, ValueError):
        return "-"


for d in map(Path, sys.argv[1:]):
    print(f"\n== {d}")
    for r in csv.DictReader(open(d / "course_runs.csv")):
        dist, t = float(r["distance_m"]), float(r["course_time_s"])
        print(f"cmd {f(r['speed_cmd'], '{:.1f}')} m/s | {r['result']:>10s} | {dist:6.1f} m in {t:5.1f} s | "
              f"avg {dist / max(t, 1e-6):.2f} m/s | top 1 s {f(r['vx_peak_1s'])} m/s | max {f(r['vx_max'])} m/s")
    for r in csv.DictReader(open(d / "course_segments.csv")):
        if r.get("entered") == "True":
            print(f"    {r['section']:8s} {f(r['time_s'], '{:5.1f}')} s | avg {f(r['progress_speed'])} m/s | "
                  f"top 1 s {f(r['vx_peak_1s'])} | roll {f(r['roll_max_deg'], '{:.0f}')} deg | "
                  f"pitch {f(r['pitch_max_deg'], '{:.0f}')} deg")
