"""Objective 3 standing-posture grid (autopilot 3 Dec). After the one-knob probes: hip operators and front shifts give
no consistent gain; rear wheels forward cut standing energy 27-40 % but hurt 3 m/s tracking. So the rule acts only at
(near) zero command: knobs dx_r {20, 40, 60} mm, dx_f {0, -15} mm, gate v_off {0 (stand only, off by 0.5 m/s),
0.5 (on to 0.5, off by 1.0)}; + parent. Cells: standing variants (flat, 10 kg front / rear, 15 deg facing up / down,
150 N pushes front / left), 0.5 / 1 m/s, go-stop, braking 7 -> 0, dash 0 / 20 ms (identity), seeds 0-2.
Usage: python grid3.py run | report"""
import json, os, sys
import numpy as np
import spanel3 as P

HERE = os.path.dirname(os.path.abspath(__file__))
RES = os.path.join(HERE, f"grid3_{P.PTAG}.json")
SEEDS = (0, 1, 2)
CELLS = ("stand", "stand_pf", "stand_pr", "stand_up15", "stand_dn15", "stand_pushf", "stand_pushl", "v05", "v1", "gostop",
         "brake", "dash0", "dash20")
CANDS = [("parent", None)] + [(f"r{r}_f{-f}_g{g}", dict(dx_r=float(r), dx_f=float(f), v_off=float(g)))
                              for r in (20, 40, 60) for f in (0, -15) for g in (0.0, 0.5)]


def run():
    out = P.evaluate_many(CANDS, SEEDS, cells=CELLS)
    json.dump(out, open(RES, "w"), indent=0)
    print("GRID3_DONE errors", sum("err" in r for v in out.values() for r in v), flush=True)


def report():
    R = json.load(open(RES)); par = R["parent"]
    v = lambda rr, c, k: np.array([next(r[k] for r in rr if r["cell"] == c and r["seed"] == s) for s in SEEDS], dtype=float)
    print("energy: % change vs parent (paired, mean of seeds) of E300 (pos work + 300 x copper proxy) and mech W; moving cells per metre")
    hdr = ["stand", "stand_pf", "stand_pr", "stand_up15", "stand_dn15", "v05", "v1", "gostop"]
    print(f"{'cand':12s} " + " ".join(f"{c[:10]:>11s}" for c in hdr) + " | dash0 peak/time  dash20 peak/time | brake pitch | worst drift / pitch on stands | fails")
    for k, rr in R.items():
        line = f"{k:12s} "
        for c in hdr:
            a, b = v(rr, c, "E300"), v(par, c, "E300")
            if c in ("v05", "v1"):
                a, b = a / np.maximum(v(rr, c, "vx"), 0.05), b / np.maximum(v(par, c, "vx"), 0.05)
            line += f" {100 * (a / b - 1).mean():+10.1f}%"
        d = lambda c, m: np.mean(v(rr, c, m) - v(par, c, m))
        line += f" | {d('dash0', 'peak'):+.3f}/{d('dash0', 'time'):+.3f} {d('dash20', 'peak'):+.3f}/{d('dash20', 'time'):+.3f}"
        line += f" | {v(rr, 'brake', 'pitch_max').max():5.1f}"
        st = [c for c in CELLS if c.startswith("stand")]
        line += f" | {max(v(rr, c, 'drift_m').max() for c in st):.2f} m / {max(v(rr, c, 'pitch_max').max() for c in st):.1f} deg"
        bad = [(r["cell"], r["seed"]) for r in rr if not r["ok"]]
        line += f" | {bad or 'none'}"
        print(line)
    print("\ntracking: achieved vx at v05 / v1 (parent)", f"{v(par, 'v05', 'vx').mean():.3f} / {v(par, 'v1', 'vx').mean():.3f}")
    for k, rr in R.items():
        print(f"  {k:12s} v05 {v(rr, 'v05', 'vx').mean():.3f}  v1 {v(rr, 'v1', 'vx').mean():.3f}  gap(stand) {v(rr, 'stand', 'gap').min():.0f} mm  "
              f"rear fa(stand) {np.mean([next(r['fa_mm'][2] for r in rr if r['cell'] == 'stand' and r['seed'] == s) for s in SEEDS]):+.0f} mm")


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
