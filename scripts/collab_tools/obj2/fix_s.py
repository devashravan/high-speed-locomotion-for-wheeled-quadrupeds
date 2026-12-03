"""Objective 2 fix round (3 Dec, after the obstacle failure in qualification): the panel + obstacle cells (bars 10 cm,
mixed chain, blocks 10 cm) on fresh seeds 3-8 for the parent m18v, the failed rule (calf 0.6 / thigh 0.7), calves
only (0.6), and both with the jolt release at jr 80 / 120 / 160 deg/s (jw 50).
Usage: python fix_s.py run | report"""
import json, os, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import spanel
import morris_s as M

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = (3, 4, 5, 6, 7, 8)
RES = os.path.join(HERE, "fix_s_results.json")
CANDS = [("parent", None), ("ct", dict(r_fc=0.6, r_th=0.7)), ("c", dict(r_fc=0.6))]
for jr in (80, 120, 160):
    CANDS += [(f"ct_rel{jr}", dict(r_fc=0.6, r_th=0.7, jr=float(jr), jw=50.0)), (f"c_rel{jr}", dict(r_fc=0.6, jr=float(jr), jw=50.0))]


def run():
    pk = {k: spanel.package(th) for k, th in CANDS}
    jobs = [(pk[k][0], pk[k][1], c, s) for k, th in CANDS for c in spanel.CELLS for s in SEEDS]
    with ThreadPoolExecutor(spanel.JOBS) as ex:
        runs = list(ex.map(spanel._run, jobs))
    out = {k: [r for j, r in zip(jobs, runs) if j[0] == pk[k][0]] for k, th in CANDS}
    json.dump(out, open(RES, "w"), indent=0)
    print("FIX_DONE errors", sum("err" in r for r in runs), flush=True)


def report():
    R = json.load(open(RES))
    P = R["parent"]
    get = lambda rr, c, k: np.array([r.get(k, np.nan) for r in sorted(rr, key=lambda r: r["seed"]) if r["cell"] == c], dtype=float)
    print("rates for the release threshold (deg/s, from logged attitude): parent dash0 pitch / roll p99 "
          f"{np.mean(get(P, 'dash0', 'pr99')):.0f} / {np.mean(get(P, 'dash0', 'rr99')):.0f}, bars10 {np.mean(get(P, 'bars10', 'pr99')):.0f} / "
          f"{np.mean(get(P, 'bars10', 'rr99')):.0f}")
    sc = [(k, r["cell"], r["seed"], r["sc_pr"], r["sc_rr"]) for k, rr in R.items() for r in rr if "sc_pr" in r and r["cell"] in spanel.OBS_CELLS]
    if sc:
        print("max pitch / roll rate in the 0.4 s before each first self-contact (obstacle cells):",
              "; ".join(f"{k} {c} s{s} {a:.0f}/{b:.0f}" for k, c, s, a, b in sc))
    print(f"\n{'cand':10s} | smooth calf thigh brake | peak0  t0     | peak20 t20    | obstacles ok bars/mixed/blocks (of 6) | panel fails | d peak0 d t0 d peak20 d t20 (paired, mean +- sd)")
    for k, rr in R.items():
        s = M.summarise([r for r in rr if r["cell"] in spanel.PANEL_CELLS])
        ob = [int(sum(r["ok"] for r in rr if r["cell"] == c)) for c in spanel.OBS_CELLS]
        dd = []
        for c, m in (("dash0", "peak"), ("dash0", "time"), ("dash20", "peak"), ("dash20", "time")):
            d = get(rr, c, m) - get(P, c, m)
            dd.append(f"{d.mean():+.3f}+-{d.std(ddof=1):.3f}")
        print(f"{k:10s} | {s['S']:.3f} {s['S_calf']:.2f} {s['S_thigh']:.2f} {s['S_brake']:.2f} | {s['peak0']:.3f} {s['time0']:.2f} | "
              f"{s['peak20']:.3f} {s['time20']:.2f} | {ob[0]} / {ob[1]} / {ob[2]}  (total {sum(ob)}/18)            | {s['fails']} {','.join(s['fail_cells'])} | {' '.join(dd)}")
    for k, rr in R.items():
        bad = [(r["cell"], r["seed"], "fell" if r["fell"] else "self" if r["selfc"] else "not done") for r in rr if not r["ok"]]
        print(" ", k, "failures:", bad or "none")


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
