"""Paired slope battery for the r8l stage (agreed plan, plans/rl_ownfast/28_slope_legs_discussion.md).

    python eval_critic/run_slope_battery.py --policy <jit> --label r7t2_70 --set screen [--laws flip] [--jobs 14]
    python eval_critic/run_slope_battery.py --policy <jit> --label r7t2_70 --set confirm --laws plateau,flip

Every policy runs the same cases with the same seeds (pairing by case name). Cases: grade 20 / 25 deg x command
3 / 4 / 5 (target) and 1 / 2 (descent non-regression) x delay 0 / 15 / 20 ms x ramp 2 m and 10.5 m x seeds
(screen 0 - 2, confirm 100 - 109), plus stress cases (screen seeds only): 30 deg at 3 / 4, 10 kg at 25 / 30 deg
cmd 2, 6 m/s at 20 / 25 deg (15 ms, both ramps). Measured actuator curve, training-level sensor noise (as run_gate.py).
Output: analysis/slopebat/<label>/<law>/<case>/{metrics.json, timeseries.npz}. Resumable. Analysis: eval_critic/slopelegs.py.
"""
from __future__ import annotations

import argparse
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import run_gate

SEEDS = {"screen": (0, 1, 2), "confirm": tuple(range(100, 110))}
OUT = run_gate.REPO / "analysis" / "slopebat"


def _track(ramp):
    # one hill per segment; the 10.5 m ramp needs a 25 m segment (1 m lead-in, 10.5 up, 1 top, 10.5 down)
    return ["--slope-ramp", ramp, "--segment-len", 25 if ramp > 5 else 10]


def cases(which: str):
    c = []

    def add(name, *args):
        c.append(("slope", name, [str(a) for a in args]))

    for seed in SEEDS[which]:
        for ramp in (2.0, 10.5):
            dist = 30 if ramp < 5 else 27
            for deg in (20, 25):
                for v in (1, 2, 3, 4, 5):
                    for ms in (0, 15, 20):
                        add(f"g{deg}_r{ramp:g}_v{v}_lat{ms}_s{seed}", "--cmd-vel", v, 0, 0, "--distance", dist,
                            "--heading-hold", "line", "--terrain", "slope", "--slope-deg", deg, *_track(ramp),
                            "--latency-ms", ms, "--seed", seed)
    if which == "screen":
        for seed in SEEDS["screen"]:
            for ramp in (2.0, 10.5):
                dist = 30 if ramp < 5 else 27
                base = ["--distance", dist, "--heading-hold", "line", "--terrain", "slope", *_track(ramp),
                        "--latency-ms", 15, "--seed", seed]
                for v in (3, 4):
                    add(f"stress_g30_r{ramp:g}_v{v}_s{seed}", "--cmd-vel", v, 0, 0, "--slope-deg", 30, *base)
                for deg in (25, 30):
                    add(f"stress_10kg_g{deg}_r{ramp:g}_v2_s{seed}", "--cmd-vel", 2, 0, 0, "--slope-deg", deg, *base,
                        "--payload-kg", 10, "--com-shift", 0, 0, 0)
                for deg in (20, 25):
                    add(f"stress_v6_g{deg}_r{ramp:g}_s{seed}", "--cmd-vel", 6, 0, 0, "--slope-deg", deg, *base)
    names = [n for _, n, _ in c]
    assert len(names) == len(set(names))
    return c


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--set", choices=tuple(SEEDS), default="screen")
    ap.add_argument("--laws", default="flip")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    run_gate.OUT = OUT                       # run_one writes under OUT / label / law / case
    policy = Path(a.policy).resolve()
    todo = [(policy, a.label, law, g, n, args) for law in a.laws.split(",") for g, n, args in cases(a.set)]
    print(f"{a.label} ({a.set}): {len(todo)} runs", flush=True)
    res = {"ok": 0, "skip": 0, "ERROR": 0}
    with ThreadPoolExecutor(a.jobs) as ex:
        for item, r in zip(todo, ex.map(run_gate.run_one, todo)):
            res[r] += 1
            if r == "ERROR":
                print("ERROR", item[2], item[4], flush=True)
    print("finished", res, flush=True)
    if res["ERROR"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
