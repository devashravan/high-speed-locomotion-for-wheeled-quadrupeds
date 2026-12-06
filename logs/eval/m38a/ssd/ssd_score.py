"""Score SSD configs against the parent (m38, seed 0) on the 1348 cases. From suite3303/:
    python ~/wheeltest/ssd/ssd_score.py [names...]   (default: every ssd_* folder with results.json)"""
import glob, json, os, statistics as st, sys
from collections import Counter

man = json.load(open("docs/eval_suite/manifest_v1.json"))
oos, rs = man["removed_out_of_scope"], man["removed_similar"]
C = {c["id"]: c for k in ("cases", "bad_day", "s2r_plus", "prehw", "bladerunner", "dune", "ownfast") for c in man[k]}


def load(label):
    p = f"analysis/eval_suite/{label}/results.json"
    if not os.path.exists(p):
        return None
    return {r["id"]: r for r in json.load(open(p)) if r["ran"] and r["group"] != "1b_dash_line_hold" and r["id"] not in oos
            and r["id"] not in rs}


def theme(i):
    c = C[i]; be = c["params"].get("backend")
    if be == "ownfast":
        x = c["params"]["ownfast"]; return f"{x['battery']}:{x['group'].split('@')[0]}"
    if be == "m40_sim":
        return f"prehw:{c['family']}"
    if be in ("bladerunner_br", "bladerunner_ladder", "bladerunner_field"):
        return "bladerunner/dune"
    return c["group"]


base = load("c10_m38_k0")
names = sys.argv[1:] or sorted(os.path.basename(d)[4:] for d in glob.glob("analysis/eval_suite/ssd_*") if
                               os.path.exists(f"{d}/results.json"))
times = {}
tp = os.path.expanduser("~/wheeltest/ssd/times.tsv")
if os.path.exists(tp):
    for ln in open(tp):
        f = ln.rstrip("\n").split("\t"); times[f[0]] = f[1]
nb = sum(r["clean"] for r in base.values())
print(f"parent m38 seed 0: {nb} / {len(base)}")
print("| config | knobs | pass | vs m38 | fixed | broken | dash time change (s, mean over 100 m dashes both finish) | fixed themes | broken themes |")
print("|---|---|---|---|---|---|---|---|---|")
for n in names:
    R = load(f"ssd_{n}")
    if R is None or len(R) < len(base):
        print(f"| {n} | {times.get(n, '')} | running ({0 if R is None else len(R)}/{len(base)}) |"); continue
    ok = sum(R[i]["clean"] for i in base)
    fx = [i for i in base if R[i]["clean"] and not base[i]["clean"]]
    br = [i for i in base if base[i]["clean"] and not R[i]["clean"]]
    dt = [R[i]["metrics"].get("dash_time_s") - base[i]["metrics"].get("dash_time_s") for i in base
          if R[i]["metrics"].get("dash_time_s") and base[i]["metrics"].get("dash_time_s")
          and (C[i]["params"].get("command") or {}).get("distance_m", 100) in (100, None)]
    ft = Counter(theme(i) for i in fx).most_common(4); bt = Counter(theme(i) for i in br).most_common(4)
    print(f"| {n} | {times.get(n, '')} | {ok} | {ok - nb:+d} | {len(fx)} | {len(br)} | "
          f"{(st.mean(dt) if dt else float('nan')):+.3f} (n {len(dt)}) | "
          + ", ".join(f"{t} {c}" for t, c in ft) + " | " + ", ".join(f"{t} {c}" for t, c in bt) + " |")
    if "-v" in os.environ.get("SSD_VERBOSE", "") or len(names) == 1:
        print("  fixed:", fx); print("  broken:", br)
