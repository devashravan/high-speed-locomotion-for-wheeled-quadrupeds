"""Leg-replay attribution for the r8l stage (agreed plan, plans/rl_ownfast/28_slope_legs_discussion.md).

    python eval_critic/leg_replay.py --policy <jit> --label r8ll_60 [--law flip] [--jobs 30]

For every target case of the policy's slope battery screen (grade 20 / 25, cmd 3 / 4 / 5, 15 / 20 ms, both ramps,
screen seeds), the mean leg actions per track segment (asc / top / desc / flat) are taken from the policy's own run,
and the case is rerun with the policy live but its leg actions replaced by those means (wheels stay live). Output:
analysis/slopebat/<label>_legrep/<law>/<case>. Compare with
    python eval_critic/slopelegs.py paired <label>_legrep <label>
(B = the live policy vs A = the replay: a positive climb gain / lower descent MAE is what the active legs add.)
"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import run_gate
import run_slope_battery as bat
from eval_critic_dhav1w import slope_bins

LEG_ACT = [i for i in range(16) if i % 4 != 3]


def target(name: str) -> bool:
    m = bat_name(name)
    return m is not None and m[2] in (3, 4, 5) and m[3] in (15, 20)


def bat_name(name):
    import re
    mt = re.match(r"^g(\d+)_r([\d.]+)_v(\d+)_lat(\d+)_s(\d+)$", name)
    return None if mt is None else (int(mt[1]), float(mt[2]), int(mt[3]), int(mt[4]), int(mt[5]))


def make_bins(run_dir: Path, out_json: Path) -> bool:
    if not (run_dir / "timeseries.npz").exists():
        return False
    meta = json.loads((run_dir / "metrics.json").read_text())["meta"]
    t = np.load(run_dir / "timeseries.npz")
    live = t["cmd_vx"] > 0.0
    seg = np.full(len(t["px"]), "flat", dtype=object)
    for x0, x1, s in slope_bins(meta["track_segments"], float(meta["args"].get("slope_ramp", 2.0))):
        seg[(t["px"] >= x0) & (t["px"] <= x1)] = s
    bins = {}
    for s in ("flat", "asc", "top", "desc"):
        k = live & (seg == s)
        if k.sum() >= 3:
            bins[s] = t["actions"][k][:, LEG_ACT].mean(0).tolist()
    for s in ("asc", "top", "desc"):          # a segment the run never reached falls back to flat
        bins.setdefault(s, bins.get("flat"))
    if bins.get("flat") is None:
        return False
    out_json.write_text(json.dumps({"bins": bins, "source": str(run_dir)}))
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", required=True)
    ap.add_argument("--label", required=True)
    ap.add_argument("--law", default="flip")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    a = ap.parse_args()
    src = bat.OUT / a.label / a.law
    run_gate.OUT = bat.OUT
    todo = []
    for g, name, args in bat.cases("screen"):
        if not target(name):
            continue
        out_json = bat.OUT / f"{a.label}_legrep" / "bins" / f"{name}.json"
        out_json.parent.mkdir(parents=True, exist_ok=True)
        if not make_bins(src / name, out_json):
            print("no live run for", name, flush=True)
            continue
        todo.append((Path(a.policy).resolve(), f"{a.label}_legrep", a.law, g, name, [*args, "--leg-replay", str(out_json)]))
    print(f"{a.label}_legrep: {len(todo)} runs", flush=True)
    res = {"ok": 0, "skip": 0, "ERROR": 0}
    with ThreadPoolExecutor(a.jobs) as ex:
        for item, r in zip(todo, ex.map(run_gate.run_one, todo)):
            res[r] += 1
            if r == "ERROR":
                print("ERROR", item[4], flush=True)
    print("finished", res, flush=True)
    if res["ERROR"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
