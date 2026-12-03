"""Objective 2, SSD step 5 (3 Dec): confirm the step-4 candidates on FRESH seeds 3-8 (never used in the search),
parent m18v @4724, all 8 panel cells. Reports means, limits, and paired per-seed differences against the parent
(same seed = same sensor noise, so pairs cancel most of the seed noise).
Usage: python confirm_s.py run | report"""
import json, os, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import spanel
import morris_s as M

HERE = os.path.dirname(os.path.abspath(__file__))
SEEDS = (3, 4, 5, 6, 7, 8)
RES = os.path.join(HERE, "confirm_s_results.json")
CANDS = [("parent", None), ("fc0.6_th0.7", dict(r_fc=0.6, r_th=0.7)), ("fc0.7_th0.7", dict(r_fc=0.7, r_th=0.7)),
         ("fc0.55_th0.8", dict(r_fc=0.55, r_th=0.8)), ("fc0.6_thoff", dict(r_fc=0.6))]
PAIRED = [("dash0", "smooth"), ("dash0", "smooth_calf"), ("dash0", "smooth_thigh"), ("brake", "smooth"), ("dash0", "peak"),
          ("dash0", "time"), ("dash20", "peak"), ("dash20", "time"), ("dash0", "clr"), ("dash20", "clr"), ("push", "clr"),
          ("uneven", "clr"), ("slope15", "up"), ("slope25", "up"), ("dash0", "dip")]


def run():
    pk = {k: spanel.package(th) for k, th in CANDS}
    jobs = [(pk[k][0], pk[k][1], c, s) for k, th in CANDS for c in spanel.CELLS for s in SEEDS]
    with ThreadPoolExecutor(spanel.JOBS) as ex:
        runs = list(ex.map(spanel._run, jobs))
    out = {k: [r for j, r in zip(jobs, runs) if j[0] == pk[k][0]] for k, th in CANDS}
    json.dump(out, open(RES, "w"), indent=0)
    print("CONFIRM_DONE errors", sum("err" in r for r in runs), flush=True)


def report():
    R = json.load(open(RES))
    S = {k: M.summarise(rr) for k, rr in R.items()}
    p = S["parent"]
    print("means over fresh seeds 3-8 and the step-1 limits (relative to the parent on the same seeds):")
    for k, s in S.items():
        print(f"  {k:13s} S {s['S']:.3f} calf {s['S_calf']:.3f} thigh {s['S_thigh']:.3f} brake {s['S_brake']:.3f} | peak {s['peak0']:.3f} "
              f"t {s['time0']:.2f} | 20ms {s['peak20']:.3f} t {s['time20']:.2f} | clr {s['clr0']:.1f}/{s['clr20']:.1f} push {s['push_clr']:.1f} "
              f"uneven {s['uneven_clr']:.1f} | up15 {s['up15']:.2f} up25 {s['up25']:.2f} dip {s['dip']:.2f} | fails {s['fails']} "
              f"| {'parent' if k == 'parent' else (M.limits(s, p) or 'INSIDE')}")
    print("\npaired differences vs the parent (candidate - parent, same seed): mean +- sd of the 6 differences, t = mean / (sd / sqrt 6)")
    for k in R:
        if k == "parent":
            continue
        print(f"  {k}")
        for c, m in PAIRED:
            a = {r["seed"]: r[m] for r in R[k] if r["cell"] == c}
            b = {r["seed"]: r[m] for r in R["parent"] if r["cell"] == c}
            d = np.array([a[s] - b[s] for s in SEEDS])
            sd = d.std(ddof=1)
            print(f"    {c:7s} {m:12s} {d.mean():+8.3f} +- {sd:6.3f}   t {d.mean() / (sd / np.sqrt(len(d))) if sd > 0 else np.nan:+6.1f}   worst {d.min() if m in ('peak', 'clr', 'up') else d.max():+8.3f}")
    for k, rr in R.items():
        bad = [(r["cell"], r["seed"], "fell" if r["fell"] else "self" if r["selfc"] else "not done") for r in rr if not r["ok"]]
        print(k, "failures:", bad or "none")


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
