"""Gear-3 search with pycma (cma 4.6.0, ~/claude_stab/pylib on Mars), 4 Dec ~21:30. Same rig, decoding and score as
g3_cma.py (imported), ask-and-tell loop, box bounds from g3_cma.LO / HI, each candidate scored at every delay in LATS
(mean score), seeds rotate per generation. Optional warm start from an earlier run's mean (JSON with "mean_u").
Usage (Mars): PYTHONPATH=~/claude_stab/pylib python g3_pycma.py <tag> <A|B> <lag> [gens 60] [popsize 9] [lats 0,20]
              [warm.json] [sigma0 0.5]
Writes g3/<tag>.log, g3/<tag>.json, g3/<tag>_all.jsonl (as g3_cma)."""
import json, os, sys, time
import multiprocessing as mp
import numpy as np
import cma
sys.path.insert(0, os.path.expanduser("~/claude_stab/obj5"))
import g3_cma as G


def main():
    tag, fam, lag = sys.argv[1], sys.argv[2], float(sys.argv[3])
    gens = int(sys.argv[4]) if len(sys.argv) > 4 else 60
    lam = int(sys.argv[5]) if len(sys.argv) > 5 else 9
    lats = [int(v) for v in (sys.argv[6] if len(sys.argv) > 6 else "0,20").split(",")]
    warm = sys.argv[7] if len(sys.argv) > 7 and sys.argv[7] != "-" else None
    sigma0 = float(sys.argv[8]) if len(sys.argv) > 8 else 0.5
    gdir = os.path.join(G.H, "obj5", "g3")
    os.makedirs(os.path.join(gdir, "tmp"), exist_ok=True)
    logf = open(os.path.join(gdir, f"{tag}.log"), "a")
    def log(s):
        logf.write(s + "\n"); logf.flush()
    n = len(G.X0)
    x0 = np.zeros(n)
    if warm:
        x0 = np.asarray(json.load(open(warm))["mean_u"], float)
    lo, hi = (G.LO - G.X0) / G.SC, (G.HI - G.X0) / G.SC
    es = cma.CMAEvolutionStrategy(x0.tolist(), sigma0, {"popsize": lam, "bounds": [lo.tolist(), hi.tolist()],
                                                         "seed": int(1000 * lag) + 11, "verbose": -9})
    pool = mp.Pool(lam * len(lats))
    best = (-1e9, None, None)
    log(f"start {time.strftime('%H:%M')} pycma {cma.__version__} fam {fam} lag {lag} gens {gens} pop {lam} lats {lats}"
        f" warm {warm} sigma0 {sigma0}")
    for g in range(gens):
        X = es.ask()
        seed = g % 12
        raw = pool.map(G.evaluate, [(G.decode(np.asarray(x), fam, lag), seed, L) for x in X for L in lats])
        res = []
        for i in range(len(X)):
            rr = raw[i * len(lats):(i + 1) * len(lats)]
            r = dict(rr[0]); r["score"] = float(np.mean([q["score"] for q in rr]))
            r["fell"] = any(q.get("fell", True) for q in rr); r["gap"] = min(q.get("gap", 0.0) for q in rr)
            r["selfc"] = any(q.get("selfc", False) for q in rr)
            r["by_lat"] = {str(L): {k: q.get(k) for k in ("v_mean", "v_peak", "t100", "air", "gap", "fell", "duty_worst")}
                           for L, q in zip(lats, rr)}
            if any("v_mean" not in q for q in rr):
                r.pop("v_mean", None)
            res.append(r)
        f = np.array([r["score"] for r in res])
        es.tell(X, (-f).tolist())
        i0 = int(np.argmax(f))
        if f[i0] > best[0]:
            best = (float(f[i0]), np.asarray(X[i0]).copy(), res[i0])
        log(f"gen {g:3d} seed {seed} best {f[i0]:+.3f} median {np.median(f):+.3f} sigma {es.sigma:.3f} | top: "
            + json.dumps({k: (round(v, 3) if isinstance(v, float) else v) for k, v in res[i0].items() if k != "by_lat"})
            + " | " + json.dumps(res[i0].get("by_lat")))
        with open(os.path.join(gdir, f"{tag}_all.jsonl"), "a") as fa:
            for x, r in zip(X, res):
                if not r.get("fell", True) and "v_mean" in r:
                    fa.write(json.dumps({"gen": g, "seed": seed, "u": list(map(float, x)), **r}) + "\n")
        m = np.asarray(es.mean)
        json.dump({"tag": tag, "fam": fam, "lag": lag, "gen": g, "best_score": best[0], "best_res": best[2],
                   "best_u": best[1].tolist(), "best_cfg": G.decode(best[1], fam, lag), "mean_u": m.tolist(),
                   "mean_cfg": G.decode(m, fam, lag), "sigma": float(es.sigma)},
                  open(os.path.join(gdir, f"{tag}.json"), "w"), indent=1)
        if es.stop():
            log(f"pycma stop: {es.stop()}")
            break
    log(f"done {time.strftime('%H:%M')} best {best[0]:+.3f}")
    pool.close()


if __name__ == "__main__":
    main()
