"""Speed-vs-command sweep (plan 36): 100 m dashes at several forward commands and delays, flip law, training noise,
no timeseries. For each policy: held / mean speed, 100 m time and tracking error per command and delay.
    python eval_critic/run_cmdsweep.py --policy <jit> --label <name> [--cmds 5.5,6,...] [--lats 0,15,20] [--seeds 3]
    python eval_critic/run_cmdsweep.py --summary <label> ...
Output: analysis/cmdsweep/<label>/flip/c<cmd>_lat<ms>_s<seed>/metrics.json"""
from __future__ import annotations

import argparse
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

import run_gate

run_gate.OUT = run_gate.REPO / "analysis" / "cmdsweep"
CMDS = "5.5,6,6.25,6.5,6.75,7,7.2"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy")
    ap.add_argument("--label")
    ap.add_argument("--cmds", default=CMDS)
    ap.add_argument("--lats", default="0,15,20")
    ap.add_argument("--seeds", type=int, default=3)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--summary", nargs="+", default=None)
    a = ap.parse_args()
    cmds = [float(c) for c in a.cmds.split(",")]
    lats = [int(x) for x in a.lats.split(",")]
    if a.summary:
        for lab in a.summary:
            for ms in lats:
                cells = []
                for c in cmds:
                    ms_ = [json.loads(p.read_text())["metrics"] for p in
                           sorted((run_gate.OUT / lab / "flip").glob(f"c{c:g}_lat{ms}_s*/metrics.json"))]
                    if not ms_:
                        cells.append(f"{c:g}: -")
                        continue
                    h = np.mean([m["vx_held"] for m in ms_])
                    t = np.mean([m["dash_time_s"] for m in ms_])
                    bad = sum(bool(m.get("fell") or m.get("self_collision")) for m in ms_)
                    clr = min(m.get("min_clearance_m") or 9.0 for m in ms_)
                    cells.append(f"{c:g}: {t:.2f}s {h:.2f} ({h - c:+.2f}) {clr:.3f}" + (f" c{bad}" if bad else ""))
                print(f"{lab:9} {ms:2d}ms | " + " | ".join(cells))
        return
    policy = Path(a.policy).resolve()
    todo = []
    for c in cmds:
        for ms in lats:
            for s in range(a.seeds):
                args = [str(v) for v in ("--cmd-vel", c, 0, 0, *run_gate.DASH[4:], "--latency-ms", ms, "--seed", s,
                                         "--no-timeseries")]
                todo.append((policy, a.label, "flip", "sweep", f"c{c:g}_lat{ms}_s{s}", args))
    print(f"{a.label}: {len(todo)} runs", flush=True)
    res = {"ok": 0, "skip": 0, "ERROR": 0}
    with ThreadPoolExecutor(a.jobs) as ex:
        for item, r in zip(todo, ex.map(run_gate.run_one, todo)):
            res[r] += 1
    print("finished", res, flush=True)


if __name__ == "__main__":
    main()
