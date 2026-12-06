"""Multi-seed re-run of selected gate cases (plan 30: obstacles / payload / edge cases judged over matched seeds).

    python eval_critic/run_multiseed.py --policy <jit> --label r9sb_89 [--law flip] [--jobs 24]

Cases: the payload group, kp1.2_lat30, lat40, slope30_10kg, slope25_10kg (seeds 1-5) and the obstacle group (seeds 3-8),
with the gate's arguments plus --seed. Output analysis/gate_ms/<label>/<law>/<case>_ms<seed>. Summary:
    python eval_critic/run_multiseed.py --summary r7t2_70 r9sb_89
"""
from __future__ import annotations

import argparse
import json
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import run_gate

OUT = run_gate.REPO / "analysis" / "gate_ms"
EXTRA = {"kp1.2_lat30", "lat40", "slope30_10kg", "slope25_10kg"}


def cases(mid: bool = False):
    c = []
    for g, n, args in run_gate.cases(6):
        if g == "mid" and mid:                  # r9t: mid-speed tracking on more seeds (--mid)
            seeds = range(1, 4)
        elif g == "payload" or n in EXTRA:
            seeds = range(1, 6)
        elif g == "obst":
            if not n.endswith("_s0"):
                continue
            n = n[:-3]
            seeds = range(3, 9)
        else:
            continue
        base = list(args)
        if "--seed" in base:
            i = base.index("--seed")
            del base[i:i + 2]
        for s in seeds:
            c.append((g, f"{n}_ms{s}", [*base, "--seed", str(s)]))
    return c


def summary(labels, law):
    import numpy as np
    for lab in labels:
        err = {}
        for g, n, _ in cases(True):
            d = OUT / lab / law / n / "timeseries.npz"
            if g == "mid" and d.exists():
                t = np.load(d)
                v, ms = re.match(r"mid([\d.]+)_lat(\d+)_ms\d+", n).groups()
                err.setdefault(int(ms), []).append(float(t["vx"][t["t"] > 6.0].mean()) - float(v))
        if err:
            print(lab, law, "mid rms over seeds:", "  ".join(f"{k} ms {np.sqrt(np.mean(np.square(e))):.3f} (n {len(e)})" for k, e in sorted(err.items())))
        groups = {}
        for g, n, _ in cases():
            p = OUT / lab / law / n / "metrics.json"
            if not p.exists():
                continue
            m = json.loads(p.read_text())["metrics"]
            key = g if g in ("payload", "obst") else re.sub(r"_ms\d+$", "", n)
            ok, fell, selfc, tot = groups.get(key, (0, 0, 0, 0))
            bad_f, bad_s = bool(m.get("fell")), bool(m.get("self_collision") or m.get("body_contact"))
            groups[key] = (ok + (m.get("completed") and not bad_f and not bad_s), fell + bad_f, selfc + bad_s, tot + 1)
        print(lab, law, "  ".join(f"{k}: {v[0]}/{v[3]} (fell {v[1]}, contact {v[2]})" for k, v in sorted(groups.items())))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy")
    ap.add_argument("--label")
    ap.add_argument("--law", default="flip")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--summary", nargs="+")
    ap.add_argument("--mid", action="store_true", help="also the mid-speed group on seeds 1-3")
    ap.add_argument("--all", action="store_true", help="also the cases eval_critic/lean.py drops")
    ap.add_argument("--groups", default=None, help="only these groups, e.g. obst (plan 36: obstacle-fall recheck)")
    a = ap.parse_args()
    if a.summary:
        summary(a.summary, a.law)
        return
    run_gate.OUT = OUT
    sel = set(a.groups.split(",")) if a.groups else None
    import lean
    todo = [(Path(a.policy).resolve(), a.label, a.law, g, n, args) for g, n, args in cases(a.mid)
            if a.all or lean.keep_gate(n)
            if sel is None or g in sel]
    print(f"{a.label}: {len(todo)} runs", flush=True)
    res = {"ok": 0, "skip": 0, "ERROR": 0}
    with ThreadPoolExecutor(a.jobs) as ex:
        for item, r in zip(todo, ex.map(run_gate.run_one, todo)):
            res[r] += 1
            if r == "ERROR":
                print("ERROR", item[4], flush=True)
    print("finished", res, flush=True)


if __name__ == "__main__":
    main()
