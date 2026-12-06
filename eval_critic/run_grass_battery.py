"""Football-field (grass) 100 m dash battery (1 Dec 2026; owner: the hardware run is on a football ground).

    python eval_critic/run_grass_battery.py --policy <jit> --label r9tb_89 [--laws flip] [--jobs 24]
    python eval_critic/run_grass_battery.py --summary r7t2_70 r9tb_89 [--law flip]

Grass emulation (evaluator options): grip = random wheel friction per metre (dry U[0.5, 0.8], wet U[0.3, 0.55]);
surface = contact softness of ground and wheels + rolling resistance (firm: MJCF solref 0.02 1, rolling 0.01, ~16 mm max
sprint sinkage; turf: solref 0.04 1.5, rolling 0.015, ~30 mm; long / wet turf: same, rolling 0.02). Calibration (1 Dec,
r9tb, 60 m at 15 ms): rolling 0.015 / 0.02 / 0.03 cost 0.43 / 0.81 / 1.6 m/s of held speed; MuJoCo softness alone makes
the robot FASTER (less impact loss), so it tests stability under sinkage, not the grass slowdown. Field = flat or 2 cm bumps (uneven, no potholes).
Command 7 straight, 100 m, delays 15 / 20 ms (seeds 0-3) and 0 ms (seeds 0-1), sensor noise as the gate.
Output analysis/grass/<label>/<law>/<case>.
"""
from __future__ import annotations

import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import run_gate

OUT = run_gate.REPO / "analysis" / "grass2"        # v2 (v1 in analysis/grass: softness too deep, ~85 mm sprint sinkage)
GRIP = {"dry": (0.5, 0.8), "wet": (0.3, 0.55)}
SURF = {"firm": None, "turf": (0.04, 1.5, 0.015), "long": (0.04, 1.5, 0.02)}   # (solref timeconst, dampratio, rolling)
FIELD = {"flat": [], "bumpy": ["--terrain", "uneven", "--terrain-height", 0.02, "--pothole-depth", 0]}


def cases():
    c = []
    for gk, (lo, hi) in GRIP.items():
        for sk, sv in SURF.items():
            for fk, fa in FIELD.items():
                for ms, seeds in ((15, range(4)), (20, range(4)), (0, range(2))):
                    for s in seeds:
                        a = ["--cmd-vel", 7, 0, 0, "--distance", 100, "--heading-hold", "line",
                             "--friction-random", lo, hi, 1.0, *fa, "--latency-ms", ms, "--seed", s]
                        if sv is not None:
                            a += ["--ground-solref", sv[0], sv[1], "--wheel-rolling", sv[2]]
                        c.append(("grass", f"{gk}_{sk}_{fk}_lat{ms}_s{s}", [str(x) for x in a]))
    return c


def summary(labels, law):
    import numpy as np
    for lab in labels:
        print(f"== {lab} ({law})   per condition at 15 / 20 ms: done/n, falls, wheel-wheel / other self, body, t100, held, min clearance")
        tot = [0, 0, 0, 0, 0]
        for gk in GRIP:
            for sk in SURF:
                for fk in FIELD:
                    ms_ = []
                    for _, n, _ in cases():
                        if not n.startswith(f"{gk}_{sk}_{fk}_lat") or "_lat0_" in n:
                            continue
                        p = OUT / lab / law / n / "metrics.json"
                        if p.exists():
                            d = json.loads(p.read_text())
                            ms_.append((d["metrics"], d.get("contacts", {}).get("self_pairs", {})))
                    if not ms_:
                        continue
                    done = sum(bool(m["completed"]) and not m["fell"] for m, _ in ms_)
                    fell = sum(bool(m["fell"]) for m, _ in ms_)
                    ww = sum(any("wheel_collision | R" in k for k in sp) for m, sp in ms_)
                    so = sum(bool(m["self_collision"]) and not any("wheel_collision | R" in k for k in sp) for m, sp in ms_)
                    bo = sum(bool(m["body_contact"]) for m, _ in ms_)
                    ok = [m for m, _ in ms_ if m["completed"] and not m["fell"]]
                    t = np.mean([m["dash_time_s"] for m in ok]) if ok else float("nan")
                    h = np.mean([m["vx_held"] for m in ok]) if ok else float("nan")
                    cl = min((m["min_clearance_m"] if m["min_clearance_m"] is not None else 1.0) for m, _ in ms_)
                    tot = [tot[0] + done, tot[1] + len(ms_), tot[2] + fell, tot[3] + ww + so, tot[4] + bo]
                    print(f"  {gk:3s} {sk:5s} {fk:5s}  {done}/{len(ms_)}  fell {fell}  self {ww}/{so}  body {bo}  t100 {t:.2f}  held {h:.2f}  clr {cl:.3f}")
        print(f"  TOTAL clean-done {tot[0]}/{tot[1]}, falls {tot[2]}, self-contact runs {tot[3]}, body-contact runs {tot[4]}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy")
    ap.add_argument("--label")
    ap.add_argument("--laws", default="flip")
    ap.add_argument("--law", default="flip")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--summary", nargs="+")
    ap.add_argument("--cases", default=None, help="comma-separated case names (screens)")
    ap.add_argument("--all", action="store_true", help="also the long-grass surface (eval_critic/lean.py)")
    a = ap.parse_args()
    if a.summary:
        summary(a.summary, a.law)
        return
    run_gate.OUT = OUT
    pol = Path(a.policy).resolve()
    sel = set(a.cases.split(",")) if a.cases else None
    todo = [(pol, a.label, law, g, n, args) for law in a.laws.split(",") for g, n, args in cases()
            if (sel is None or n in sel) and (a.all or __import__("lean").keep_grass(n))]
    print(f"{a.label} grass: {len(todo)} runs", flush=True)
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
