"""Speed ladder: the hardware gate's test, every integer forward command, no fall, no self-collision.

The deployment gate runs the policy at every integer forward command from the deploy.yaml
minimum to its maximum and only clears it for hardware if no run falls or self-collides.
This driver runs ``eval_scenario_dhav1w.py`` (the latest evaluator) once per (condition, speed):

    flat      flat ground, no payload
    pay20     flat, 20 kg at the centre
    corner10  flat, 10 kg at a corner (+7, +7, +14 cm), 3 x 250 N pushes
    uneven    6 cm uneven ground
    stacked   6 cm uneven, 10 kg corner, 3 x 250 N pushes   (the team evaluator's stack_uneven, at each speed)
    bars      10 cm bars, 10 kg corner, 3 x 250 N pushes     (the team evaluator's stack_bars, at each speed)
    lateral   vy = +-max at each forward speed up to 3 m/s (the lateral jitter)

A run passes when it does not fall, never touches itself and never touches the trunk.
Held speed is reported but not judged: on hard ground a slower robot is a safe robot.

    python scripts/speed_ladder_dhav1w.py ~/Desktop/p17_run/model_2200_jit.pt \\
        --eval-dir <evaluator>/scripts --out ladder/p17_2200 --jobs 8
    python scripts/speed_ladder_dhav1w.py ... --conds flat pay20 --speeds 0 1 2
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import yaml

PUSH = ["--push-force", "250", "--push-dur", "0.1", "--push-count", "3", "--push-side", "alternate"]
CORNER = ["--payload-kg", "10", "--com-shift", "0.07", "0.07", "0.14"]
CONDS = {
    "flat": [],
    "pay20": ["--payload-kg", "20"],
    "corner10": CORNER + PUSH,
    "uneven": ["--terrain", "uneven", "--terrain-height", "0.06"],
    "stacked": CORNER + PUSH + ["--terrain", "uneven", "--terrain-height", "0.06"],
    "bars": CORNER + PUSH + ["--terrain", "bars", "--terrain-height", "0.10"],
    "lateral": [],
    # factor runs (not in the default set)
    "bars_plain": ["--terrain", "bars", "--terrain-height", "0.10"],
    "bars_pay": CORNER + ["--terrain", "bars", "--terrain-height", "0.10"],
    "bars_push": PUSH + ["--terrain", "bars", "--terrain-height", "0.10"],
    "bars8_stack": CORNER + PUSH + ["--terrain", "bars", "--terrain-height", "0.08"],
}
DEFAULT_CONDS = ("flat", "pay20", "corner10", "uneven", "stacked", "bars", "lateral")


def deploy_limits(ckpt: Path, override: str | None) -> dict:
    cands = [Path(override)] if override else [ckpt.parent / "deploy.yaml", ckpt.parent / "params" / "deploy.yaml",
                                               ckpt.parent.parent / "params" / "deploy.yaml"]
    path = next((p for p in cands if p.exists()), None)
    if path is None:
        sys.exit(f"[ladder] no deploy.yaml next to {ckpt}")
    lim = (yaml.unsafe_load(open(path)) or {}).get("twist_command") or {}
    return {k: sorted(float(v) for v in lim[k]) for k in ("lin_vel_x", "lin_vel_y", "ang_vel_z")}


def integer_speeds(lo: float, hi: float) -> list[float]:
    return [float(v) for v in range(math.ceil(lo), math.floor(hi) + 1)]


def cases(conds, speeds, vy_max: float, duration: float):
    for c in conds:
        for v in speeds:
            if c == "lateral":
                if v < 0 or v > 3:
                    continue
                for vy, tag in ((vy_max, "L"), (-vy_max, "R")):
                    yield f"{c}{tag}", v, ["--cmd-vel", f"{v:g}", f"{vy:g}", "0", "--duration", f"{duration:g}",
                                           "--heading-hold", "heading"]
                continue
            extra = CONDS[c]
            if v == 0.0:
                cmd = ["--cmd-vel", "0", "0", "0", "--duration", f"{duration:g}"]
            else:
                cmd = ["--cmd-vel", f"{v:g}", "0", "0", "--duration", f"{duration:g}", "--heading-hold", "line"]
            if c.startswith("bars") and v <= 0:
                continue                                  # bars only make sense moving forward
            yield c, v, cmd + extra


def judge(m: dict) -> tuple[bool, str]:
    mm = m.get("metrics", {})
    why = []
    if mm.get("fell"):
        why.append(f"fell ({mm.get('fall_cause')}) at {mm.get('fall_distance_m', 0):.1f} m")
    if mm.get("self_collision"):
        pairs = ", ".join(sorted((m.get("contacts", {}).get("self_pairs") or {}).keys()))[:60]
        why.append(f"self-collision {mm.get('self_collision_s', 0):.2f} s [{pairs}]")
    if mm.get("body_contact"):
        why.append("trunk contact")
    return (not why), "; ".join(why)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("policy")
    ap.add_argument("--eval-dir", default=str(Path(__file__).resolve().parent),
                    help="folder holding eval_scenario_dhav1w.py (the latest evaluator's scripts/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--conds", nargs="+", default=list(DEFAULT_CONDS), choices=list(CONDS))
    ap.add_argument("--speeds", type=float, nargs="+", default=None, help="default: every integer of deploy.yaml lin_vel_x")
    ap.add_argument("--duration", type=float, default=15.0)
    ap.add_argument("--seeds", type=int, default=1)
    ap.add_argument("--jobs", type=int, default=8)
    ap.add_argument("--deploy-cfg", default=None)
    ap.add_argument("--py", default=os.environ.get("PY", sys.executable))
    a, extra = ap.parse_known_args()

    ckpt = Path(a.policy).expanduser().resolve()
    lim = deploy_limits(ckpt, a.deploy_cfg)
    speeds = a.speeds if a.speeds is not None else integer_speeds(*lim["lin_vel_x"])
    vy_max = lim["lin_vel_y"][1]
    out = Path(a.out).expanduser().resolve()
    out.mkdir(parents=True, exist_ok=True)
    script = Path(a.eval_dir).expanduser().resolve() / "eval_scenario_dhav1w.py"

    jobs = []
    for cond, v, args in cases(a.conds, speeds, vy_max, a.duration):
        for s in range(a.seeds):
            d = out / cond / f"v{v:g}_s{s}"
            cmd = [a.py, str(script), "--policy", str(ckpt), "--name", f"{cond}_v{v:g}", "--seed", str(s),
                   "--out", str(d), *args, *extra]
            if a.deploy_cfg:
                cmd += ["--deploy-cfg", a.deploy_cfg]
            jobs.append((cond, v, s, d, cmd))

    def run(job):
        cond, v, s, d, cmd = job
        d.mkdir(parents=True, exist_ok=True)
        with open(d / "run.log", "w") as log:
            subprocess.run(cmd, stdout=log, stderr=subprocess.STDOUT, check=False,
                           env={**os.environ, "OMP_NUM_THREADS": "1"}, cwd=str(script.parent.parent))
        mj = d / "metrics.json"
        if not mj.exists():
            return cond, v, s, False, "no metrics (see run.log)", {}
        m = json.load(open(mj))
        ok, why = judge(m)
        return cond, v, s, ok, why, m.get("metrics", {})

    print(f"[ladder] {len(jobs)} runs, speeds {speeds}, conds {a.conds}", flush=True)
    rows = []
    with ThreadPoolExecutor(max_workers=a.jobs) as ex:
        for i, r in enumerate(ex.map(run, jobs), 1):
            rows.append(r)
            if i % 10 == 0 or i == len(jobs):
                print(f"[ladder] {i}/{len(jobs)}", flush=True)

    with open(out / "ladder.csv", "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["cond", "vx_cmd", "seed", "pass", "reason", "vx_held", "vy_held", "tilt_peak_deg",
                    "pitch_mean_deg", "action_rate_mean", "leg_sat_frac", "distance_m"])
        for cond, v, s, ok, why, mm in sorted(rows, key=lambda r: (r[0], r[1], r[2])):
            w.writerow([cond, v, s, int(ok), why, mm.get("vx_held"), mm.get("vy_held"), mm.get("tilt_peak_deg"),
                        mm.get("pitch_mean_deg"), mm.get("action_rate_mean"), mm.get("leg_sat_frac"),
                        mm.get("distance_m")])

    # grid: one row per condition, one column per speed (P = pass, F = fail; held vx below)
    conds = sorted({r[0] for r in rows}, key=lambda c: (list(CONDS).index(c.rstrip("LR")) if c.rstrip("LR") in CONDS else 99, c))
    print(f"\n{'':10}" + "".join(f"{v:>7g}" for v in speeds))
    total = sum(r[3] for r in rows)
    for c in conds:
        line, held = f"{c:10}", f"{'  held':10}"
        for v in speeds:
            rr = [r for r in rows if r[0] == c and r[1] == v]
            if not rr:
                line += f"{'':>7}"; held += f"{'':>7}"; continue
            okc = sum(r[3] for r in rr)
            line += f"{('P' if okc == len(rr) else f'F{len(rr) - okc}'):>7}"
            hv = [r[5].get("vx_held") for r in rr if r[5].get("vx_held") is not None]
            held += f"{(sum(hv) / len(hv)) if hv else float('nan'):>7.2f}"
        print(line); print(held)
    print(f"\n[ladder] passed {total}/{len(rows)}")
    for cond, v, s, ok, why, _ in sorted(rows, key=lambda r: (r[0], r[1])):
        if not ok:
            print(f"  FAIL {cond} v={v:g} s{s}: {why}")


if __name__ == "__main__":
    main()
