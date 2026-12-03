"""Autopilot (3 Dec night): evaluate trained checkpoints against the parent on the panel, paired, fresh seeds.
Cells: the 8 panel cells + blocks 10 cm + uneven 8 cm at max speed (bars / step / mixed excluded by the team lead's
rule). Usage: python eval_ckpt.py run <seeds a-b> label=pkg [...] | report <label> ...  (first label = parent)
Results: obj2/evalck_<labels>.json"""
import json, os, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import spanel
import morris_s as M

HERE = os.path.dirname(os.path.abspath(__file__))
spanel.CELLS["uneven8"] = spanel.DASH + ["--latency-ms", "0", "--terrain", "uneven", "--terrain-height", "0.08"]
CELLS = list(spanel.PANEL_CELLS) + ["blocks10", "uneven8"]
OBS = ("blocks10", "uneven8")


def fname(labels):
    return os.path.join(HERE, "evalck_" + "_".join(labels) + ".json")


def run(seeds, pk):
    jobs = [(l, p, c, s) for l, p in pk for c in CELLS for s in seeds]
    with ThreadPoolExecutor(spanel.JOBS) as ex:
        runs = list(ex.map(spanel._run, jobs))
    out = {l: [r for j, r in zip(jobs, runs) if j[0] == l] for l, p in pk}
    json.dump(out, open(fname([l for l, p in pk]), "w"), indent=0)
    print("EVALCK_DONE errors", sum("err" in r for r in runs), flush=True)


def report(labels):
    R = json.load(open(fname(labels)))
    P = R[labels[0]]
    seeds = sorted({r["seed"] for r in P})
    get = lambda rr, c, k: np.array([next(r.get(k, np.nan) for r in rr if r["cell"] == c and r["seed"] == s) for s in seeds], dtype=float)
    print(f"seeds {seeds[0]}-{seeds[-1]} ({len(seeds)}), parent = {labels[0]}")
    for l in labels:
        rr = R[l]
        s = M.summarise([r for r in rr if r["cell"] in spanel.PANEL_CELLS])
        ob = {c: int(sum(r["ok"] for r in rr if r["cell"] == c)) for c in OBS}
        print(f"{l:12s} S {s['S']:.3f} calf {s['S_calf']:.3f} thigh {s['S_thigh']:.3f} brake {s['S_brake']:.3f} | peak0 {s['peak0']:.3f} t0 {s['time0']:.2f} "
              f"| peak20 {s['peak20']:.3f} t20 {s['time20']:.2f} | up15 {s['up15']:.2f} up25 {s['up25']:.2f} | clr {s['clr0']:.1f}/{s['clr20']:.1f} "
              f"push {s['push_clr']:.1f} | panel fails {s['fails']} {','.join(s['fail_cells'])} | obstacles ok " + " ".join(f"{c} {v}/{len(seeds)}" for c, v in ob.items()))
    print("\npaired vs parent (mean +- sd, t):")
    for l in labels[1:]:
        print(" ", l)
        for c, k in (("dash0", "smooth"), ("dash0", "smooth_calf"), ("dash0", "smooth_thigh"), ("brake", "smooth"), ("dash0", "peak"),
                     ("dash0", "time"), ("dash20", "peak"), ("dash20", "time"), ("dash0", "clr"), ("dash20", "clr"), ("slope15", "up"),
                     ("slope25", "up"), ("dash0", "dip"), ("push", "push_lat")):
            d = get(R[l], c, k) - get(P, c, k)
            sd = d.std(ddof=1)
            print(f"    {c:7s} {k:12s} {d.mean():+8.3f} +- {sd:6.3f}  t {d.mean() / (sd / np.sqrt(len(d))) if sd > 0 else 0:+6.1f}")
    for l in labels:
        bad = [(r["cell"], r["seed"], "fell" if r["fell"] else "self" if r["selfc"] else "not done") for r in R[l] if not r["ok"]]
        print(" ", l, "failures:", bad or "none")


if __name__ == "__main__":
    if sys.argv[1] == "run":
        a, b = (int(x) for x in sys.argv[2].split("-"))
        run(tuple(range(a, b + 1)), [tuple(x.split("=", 1)) for x in sys.argv[3:]])
    else:
        report(sys.argv[2:])
