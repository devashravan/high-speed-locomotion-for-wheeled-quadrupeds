#!/usr/bin/env python3
"""Stall guard for leaderboard-proxy results: does the robot actually follow
the forward command everywhere, not only in the dash?

The stability gate counts falls, so a policy that stands still passes it
(``highspeed_stride3_gait_eval`` model_1900: 23/23 while 2.0-3.5 m/s commands
left it at 0.02-0.13 m/s; CHANGES §9). This reads one or more
``analysis/leaderboard/<label>/`` folders and checks, per scenario:

* ``sweep_vx_*``, ``yaw_speed_*``, ``slalom``, ``terrain_uneven10_v*``,
  ``terrain_blocks_*``, ``terrain_curbs_*``, ``payload_*``, ``friction_*``:
  ``vx_mean >= ratio * min(cmd_vx, vx_cap)`` (default ratio 0.85, cap 4.5 m/s);
* no falls anywhere; minimum joint-limit margin >= 0 (warning only).

  python scripts/stall_guard.py analysis/leaderboard/<label> [<label2> ...]

Exit code 1 if any folder fails, so it can gate a checkpoint loop.
"""
import argparse
import csv
import json
import sys
from pathlib import Path

CHECKED = ("sweep_vx_", "yaw_speed_", "slalom", "terrain_uneven10_v", "terrain_blocks_",
           "terrain_curbs_", "payload_", "friction_")


def check(folder: Path, ratio: float, vx_cap: float) -> bool:
    rows = list(csv.DictReader(open(folder / "scenarios.csv")))
    res = json.load(open(folder / "results.json"))
    lb = res["score"]["leaderboard"]
    print(f"\n== {folder.name}: top {lb['top_speed_mps']:.2f} m/s | 100 m {lb['dash_100m_s']} s | "
          f"gate {lb['gate_passed']}")
    ok = True
    bad = []
    for r in rows:
        name = r["name"]
        if str(r.get("fell", "False")) == "True":
            bad.append(f"  FELL   {name}")
            ok = False
        if not name.startswith(CHECKED):
            continue
        cmd = float(r["cmd_vx"] or 0.0)
        vx = float(r["vx_mean"] or 0.0)
        need = ratio * min(cmd, vx_cap)
        if cmd > 0.3 and vx < need:
            bad.append(f"  STALL  {name:28s} cmd {cmd:4.2f}  vx {vx:5.2f}  (< {need:.2f})")
            ok = False
    margins = [float(r["joint_margin_min_rad"]) for r in rows if r.get("joint_margin_min_rad") not in ("", None)]
    m = min(margins) if margins else float("nan")
    print("\n".join(bad) if bad else "  all forward scenarios follow the command")
    print(f"  min joint margin {m:+.3f} rad{'  (WARNING: < 0)' if m < 0 else ''}")
    print(f"  RESULT: {'PASS' if ok else 'FAIL'}")
    return ok


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("folders", nargs="+")
    ap.add_argument("--ratio", type=float, default=0.85)
    ap.add_argument("--vx-cap", type=float, default=4.5)
    a = ap.parse_args()
    results = [check(Path(f), a.ratio, a.vx_cap) for f in a.folders]
    sys.exit(0 if all(results) else 1)


if __name__ == "__main__":
    main()
