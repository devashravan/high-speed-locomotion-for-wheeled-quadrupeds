"""Objective 3 step 1 (autopilot): one-knob stance probes on the parent, seeds 0-1, paired.
Probes: hip centring kappa 0.5 / 1.0 (h_ref 0, cap 0.1); hip tuck-in h_ref -0.05 rad kappa 1 (the geometry says a
tucked hip shortens the hip lever, the opposite of "hip at 0"); front shift -15 / +15 / +30 mm; rear shift +30 / +60 mm.
Usage: python probe1.py run | report"""
import json, os, sys
import numpy as np
import spanel3 as P

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, f"probe1_{P.PTAG}.json")
SEEDS = (0, 1)
CANDS = [("parent", None), ("H0.5", dict(kappa=0.5)), ("H1", dict(kappa=1.0)), ("Hin05", dict(kappa=1.0, h_ref=-0.05)),
         ("Xf-15", dict(dx_f=-15.0)), ("Xf+15", dict(dx_f=15.0)), ("Xf+30", dict(dx_f=30.0)), ("Xr+30", dict(dx_r=30.0)),
         ("Xr+60", dict(dx_r=60.0))]


def run():
    out = P.evaluate_many(CANDS, SEEDS)
    json.dump(out, open(RES, "w"), indent=0)
    print("PROBE1_DONE errors", sum("err" in r for v in out.values() for r in v), flush=True)


def report():
    R = json.load(open(RES)); par = R["parent"]
    val = lambda rr, c, k: np.array([next(r[k] for r in rr if r["cell"] == c and r["seed"] == s) for s in SEEDS], dtype=float)
    for c in ("stand", "v1", "v3"):
        print(f"\n== {c} (mean of seeds; energy deltas paired vs parent, %)")
        for k, rr in R.items():
            hip = np.mean([next(r["hip_deg"] for r in rr if r["cell"] == c and r["seed"] == s) for s in SEEDS], axis=0)
            lat = np.mean([next(r["lat_mm"] for r in rr if r["cell"] == c and r["seed"] == s) for s in SEEDS], axis=0)
            fa = np.mean([next(r["fa_mm"] for r in rr if r["cell"] == c and r["seed"] == s) for s in SEEDS], axis=0)
            line = f"  {k:7s} hip deg {' '.join(f'{x:+5.1f}' for x in hip)} | lat mm {' '.join(f'{x:4.0f}' for x in lat)} | fa mm {' '.join(f'{x:+5.0f}' for x in fa)} |"
            per_m = c != "stand"              # moving cells: energy per metre (divide by achieved speed)
            for e in ("mech_W", "cu", "cu_hip", "cu_thigh", "cu_calf", "E100", "E300", "E1000"):
                a, b = val(rr, c, e), val(par, c, e)
                if per_m:
                    a, b = a / np.maximum(val(rr, c, "vx"), 0.05), b / np.maximum(val(par, c, "vx"), 0.05)
                line += f" {e}{'/m' if per_m else ''} {a.mean():.3g}" + ("" if k == "parent" else f" ({100 * (a / b - 1).mean():+.1f}%)")
            line += f" | vx {val(rr, c, 'vx').mean():.2f} gap {min(val(rr, c, 'gap')):.0f}"
            print(line)
    print("\n== speed and safety (paired deltas vs parent)")
    for k, rr in R.items():
        dd = []
        for c, m in (("dash0", "peak"), ("dash0", "time"), ("dash20", "peak"), ("dash20", "time"), ("uneven4", "time")):
            dd.append(f"{c} {m} {np.mean(val(rr, c, m) - val(par, c, m)):+.3f}")
        bad = [(r["cell"], r["seed"]) for r in rr if not r["ok"]]
        print(f"  {k:7s} " + " | ".join(dd) + f" | yaw wz {val(rr, 'yaw', 'wz').mean():.2f} side vy {val(rr, 'side', 'vy').mean():.2f} | fails {bad or 'none'}")


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
