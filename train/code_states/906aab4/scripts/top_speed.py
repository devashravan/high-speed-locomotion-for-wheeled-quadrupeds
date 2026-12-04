#!/usr/bin/env python3
"""Top-speed probe: run checkpoints at fast forward commands in MuJoCo (sim2sim).

    python scripts/top_speed.py <run>/model_7800.pt <run>/model_7900.pt --cmds 4 5 6
    python scripts/top_speed.py <run>/model_*.pt --payloads 0 10 --out analysis/top_speed/s5

One ``sim2sim_mujoco_dhav1w.py`` subprocess per (checkpoint, command, payload)
on flat ground, ``--duration`` seconds each, then from the trace:

    mean v     forward body speed averaged over the second half of the run
    peak v     max of a 0.5 s moving average of the forward speed
    flight     fraction of time with all four wheels off the ground
    any-air    fraction of time with at least one wheel off the ground
    strides/s  flight-phase onsets per second (0 = pure rolling)
    wheel      mean |wheel joint speed| over the second half (40 = rolling limit)
    pitch      max |pitch| in degrees; >= 70 or a base lower than 0.15 m for
               0.5 s counts as a fall (roll is not in the trace)

Summary printed as a table and written to ``<out>/summary.csv``. Stateless
checkpoints (``model_N.pt``) and TorchScript exports (``*_jit.pt``) both work,
since sim2sim rebuilds either from the run's ``params/``.
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SIM2SIM = REPO / "scripts" / "sim2sim_mujoco_dhav1w.py"
MODEL = REPO / "xterra_loco" / "mjlab" / "assets" / "dhav1w" / "xmls" / "scene_flat.xml"  # flat plane + robot
WHEEL_R = 0.086
AIR_CLEARANCE = 0.03   # m above the rolling axle height before a wheel counts as airborne


def analyse(trace: Path, duration: float) -> dict:
    a = np.genfromtxt(trace, delimiter=",", names=True)
    t = a["t"]
    dt = float(np.median(np.diff(t))) if len(t) > 1 else 0.02
    half = t >= 0.5 * duration
    v = a["vfwd_body"]
    k = max(1, int(round(0.5 / dt)))
    v_ma = np.convolve(v, np.ones(k) / k, mode="valid") if len(v) >= k else v
    wz = np.stack([a[f"wheel_z_{w}"] for w in ("FL", "FR", "RL", "RR")], axis=1)
    airborne = wz > WHEEL_R + AIR_CLEARANCE
    flight = airborne.all(axis=1)
    onsets = int(np.sum(flight[1:] & ~flight[:-1]))
    low = a["base_z"] < 0.15
    low_run = 0
    longest_low = 0
    for x in low:
        low_run = low_run + 1 if x else 0
        longest_low = max(longest_low, low_run)
    fell = bool(np.max(np.abs(a["pitch_deg"])) >= 70.0 or longest_low * dt >= 0.5)
    span = max(float(t[-1] - t[0]), 1e-6)
    return {
        "mean_v": float(v[half].mean()) if half.any() else float("nan"),
        "peak_v": float(v_ma.max()),
        "flight": float(flight[half].mean()) if half.any() else float("nan"),
        "any_air": float(airborne.any(axis=1)[half].mean()) if half.any() else float("nan"),
        "strides_s": onsets / span,
        "wheel": float(a["mean_wheel_speed"][half].mean()) if half.any() else float("nan"),
        "max_pitch": float(np.max(np.abs(a["pitch_deg"]))),
        "fell": fell,
        "dist": float(a["base_x"][-1] - a["base_x"][0]),
        "t_end": float(t[-1]),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policies", type=Path, nargs="+")
    ap.add_argument("--cmds", type=float, nargs="+", default=[4.0, 5.0, 6.0])
    ap.add_argument("--payloads", type=float, nargs="+", default=[0.0])
    ap.add_argument("--duration", type=float, default=10.0)
    ap.add_argument("--out", type=Path, default=REPO / "analysis" / "top_speed")
    ap.add_argument("--python", default=sys.executable)
    args = ap.parse_args()

    args.out.mkdir(parents=True, exist_ok=True)
    rows = []
    for pol in args.policies:
        tag = pol.stem
        for cmd in args.cmds:
            for kg in args.payloads:
                d = args.out / f"{tag}__cmd{cmd:g}__{kg:g}kg"
                d.mkdir(parents=True, exist_ok=True)
                trace = d / "trace.csv"
                argv = [args.python, str(SIM2SIM), "--model", str(MODEL), "--policy", str(pol),
                        "--cmd-vel", f"{cmd}", "0", "0", "--duration", f"{args.duration}",
                        "--trace-out", str(trace)]
                if kg > 0:
                    argv += ["--payload-kg", f"{kg}"]
                res = subprocess.run(argv, cwd=REPO, capture_output=True, text=True)
                (d / "stdout.txt").write_text(res.stdout + "\n--- stderr ---\n" + res.stderr, encoding="utf-8")
                if res.returncode != 0 or not trace.exists():
                    print(f"{tag} cmd {cmd:g} {kg:g} kg: sim2sim failed (exit {res.returncode}), see {d / 'stdout.txt'}")
                    continue
                m = analyse(trace, args.duration)
                m.update(policy=tag, cmd=cmd, payload_kg=kg)
                rows.append(m)
                print(f"{tag:14s} cmd {cmd:3.1f} {kg:4.0f} kg  mean {m['mean_v']:4.2f}  peak {m['peak_v']:4.2f}  "
                      f"flight {m['flight']:4.2f}  any-air {m['any_air']:4.2f}  strides/s {m['strides_s']:4.1f}  "
                      f"wheel {m['wheel']:4.1f}  pitch {m['max_pitch']:3.0f}  {'FELL' if m['fell'] else 'ok'}", flush=True)

    if rows:
        keys = ["policy", "cmd", "payload_kg", "mean_v", "peak_v", "flight", "any_air", "strides_s",
                "wheel", "max_pitch", "fell", "dist", "t_end"]
        with open(args.out / "summary.csv", "w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=keys)
            w.writeheader()
            for r in rows:
                w.writerow({k: r[k] for k in keys})
        print(f"[top_speed] wrote {args.out / 'summary.csv'}")


if __name__ == "__main__":
    main()
