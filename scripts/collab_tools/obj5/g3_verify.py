"""Mars: re-check the best CLEAN candidate of each gear-3 CMA tag on seeds 0-11 at 0 and 20 ms (W 34), paired with m36b
alone (no takeover). Clean = finished, no self-contact, gap >= 285, duty within m36b's. Picks the highest single-dash
mean speed. Usage: python g3_verify.py <tag> [<tag> ...]   (tags as in g3/<tag>_all.jsonl, e.g. c2_A057)"""
import json, os, sys
import multiprocessing as mp
import numpy as np
sys.path.insert(0, os.path.expanduser("~/claude_stab/obj5"))
import g3_cma as G
jobs, labels = [], []
base = G.decode(np.zeros(20), "A", 0.57)
# m36b alone: paired numbers come from zero5_sp_m36b.json (same evaluator args and seeds)
for tag in sys.argv[1:]:
    R = [json.loads(l) for l in open(os.path.join(G.H, "obj5", "g3", f"{tag}_all.jsonl"))]
    if "by_lat" in R[0]:     # two-delay runs: every gate at each delay, pick the best mean score
        gm = {"0": 293, "20": 260}
        ok = [r for r in R if not r["selfc"] and all(v and v.get("fell") is False and v["gap"] >= gm.get(k, 285)
              and (v.get("duty_worst") or 0) <= 0 for k, v in r["by_lat"].items())]
        b = max(ok, key=lambda r: r["score"])
    else:
        ok = [r for r in R if r["duty_worst"] <= 0.0 and not r["selfc"] and r["gap"] >= 285]
        b = max(ok, key=lambda r: r["v_mean"])
    fam, lag = tag.split("_")[1][0], float("0." + tag.split("_")[1][2:])
    cfg = G.decode(np.asarray(b["u"]), fam, lag)
    labels.append((tag, cfg))
    json.dump({"tag": tag, "pick": b, "cfg": cfg}, open(os.path.join(G.H, "obj5", "g3", f"pick_{tag}.json"), "w"), indent=1)
    print(tag, "pick gen", b["gen"], "seed", b["seed"], "mean", round(b["v_mean"], 3), "knobs",
          {k: round(v, 3) for k, v in cfg["knobs"].items()}, "fb", [round(v, 3) for v in cfg["fb"]], flush=True)
for lab, cfg in labels:
    for lat in (0, 20):
        for s in range(12):
            jobs.append((lab, lat, s, cfg))
def one(j):
    lab, lat, s, cfg = j
    r = G.evaluate((cfg, s, lat))
    return lab, lat, s, r
with mp.Pool(18) as p:
    res = p.map(one, jobs)
out = {}
for lab, lat, s, r in res:
    out.setdefault((lab, lat), {})[s] = r
json.dump({f"{k[0]}|{k[1]}": v for k, v in out.items()}, open(os.path.join(G.H, "obj5", "g3", "verify_last.json"), "w"), indent=1)
for lat in (0, 20):
    for lab, _ in labels:
        R = out[(lab, lat)]
        fin = [R[s] for s in range(12) if "v_mean" in R[s]]
        fails = sum(1 for s in range(12) if R[s].get("fell") or R[s].get("selfc"))
        if lab == "m36b":   # no takeover -> score_dir returns -40; use t100 from a plain read below
            pass
        vm = np.mean([r["v_mean"] for r in fin]) if fin else float("nan")
        vp = np.mean([r["v_peak"] for r in fin]) if fin else float("nan")
        t1 = np.mean([r["t100"] for r in fin if r.get("t100")]) if fin else float("nan")
        gp = min(R[s]["gap"] for s in range(12))
        air = np.mean([r["air"] for r in fin]) if fin else float("nan")
        dw = max((r["duty_worst"] for r in fin), default=float("nan"))
        print(f"{lat:2d} ms {lab:8s}: finished {len(fin)}/12, falls/self {fails}, mean {vm:.3f} peak {vp:.3f} t100 {t1:.3f}"
              f" air {air:.2f} gap min {gp:.0f} duty excess max {dw:+.3f}")
