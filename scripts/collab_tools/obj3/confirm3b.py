"""Objective 3 confirm b (wheel-speed gate w_on 3 rad/s added). Objective 3 confirm (autopilot 3 Dec): standing-posture rule, rear wheels forward 40 / 60 mm, stand-only gate
(v_off 0: full at zero command, off by 0.5 m/s), front 0. Fresh seeds 3-14, paired vs the parent. Grid3 showed a
small, consistent +0.03 s on the 0 ms dash for every rear-shift setting although the rule is off at sprint commands:
this run checks it with 12 pairs. Usage: python confirm3.py run | report"""
import json, os, sys
import numpy as np
import spanel3 as P

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, f"confirm3b_{P.PTAG}.json")
SEEDS = tuple(range(3, 15))
CELLS = ("stand", "stand_pf", "stand_pr", "stand_up15", "stand_dn15", "stand_pushf", "brake", "gostop", "dash0", "dash20")
CANDS = [("parent", None), ("r40", dict(dx_r=40.0, v_off=0.0, w_on=3.0)), ("r60", dict(dx_r=60.0, v_off=0.0, w_on=3.0))]


def run():
    out = P.evaluate_many(CANDS, SEEDS, cells=CELLS)
    json.dump(out, open(RES, "w"), indent=0)
    print("CONFIRM3_DONE errors", sum("err" in r for v in out.values() for r in v), flush=True)


def report():
    R = json.load(open(RES)); par = R["parent"]
    v = lambda rr, c, k: np.array([next(r[k] for r in rr if r["cell"] == c and r["seed"] == s) for s in SEEDS], dtype=float)
    for k in ("r40", "r60"):
        rr = R[k]
        print(f"== {k} vs parent, paired over seeds {SEEDS[0]}-{SEEDS[-1]}: mean +- sd (t)")
        for c in ("stand", "stand_pf", "stand_pr", "stand_up15", "stand_dn15", "gostop"):
            for m in ("E300", "mech_W", "cu"):
                a, b = v(rr, c, m), v(par, c, m)
                d = 100 * (a / b - 1)
                print(f"   {c:11s} {m:6s} {d.mean():+6.1f} % +- {d.std(ddof=1):4.1f}  (t {d.mean() / (d.std(ddof=1) / np.sqrt(len(d))):+5.1f})")
        for c, m in (("dash0", "peak"), ("dash0", "time"), ("dash20", "peak"), ("dash20", "time"), ("brake", "pitch_max"),
                     ("stand_up15", "drift_m"), ("stand_dn15", "drift_m"), ("stand_pushf", "drift_m"), ("stand_pf", "pitch_max")):
            d = v(rr, c, m) - v(par, c, m)
            print(f"   {c:11s} {m:9s} {d.mean():+7.3f} +- {d.std(ddof=1):.3f}  (t {d.mean() / (d.std(ddof=1) / np.sqrt(len(d))) if d.std() > 0 else 0:+5.1f})")
        bad = [(r["cell"], r["seed"]) for r in rr if not r["ok"]]
        print("   fails:", bad or "none", " parent fails:", [(r["cell"], r["seed"]) for r in par if not r["ok"]] or "none")


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
