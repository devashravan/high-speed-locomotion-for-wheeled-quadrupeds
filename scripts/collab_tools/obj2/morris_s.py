"""Objective 2, SSD step 3 (3 Dec): Morris elementary-effects screen of the smoothing rule's 7 knobs around the parent
(SP_PARENT, now m18v @4724). Same design recipe as the slope screen: p = 4 levels, step 2/3 of the range, r = 8
trajectories of d + 1 = 8 settings (64 settings), chosen far apart from a pool of 400 (Campolongo et al. 2007).
Each setting: the 8 panel cells (spanel.py) on seeds 0-2. Wrappers are built in chunks and deleted after their runs
(training-machine disk). Usage: python morris_s.py design | run | report"""
import json, os, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import spanel

HERE = os.path.dirname(os.path.abspath(__file__))
BOX = [("alpha", 0.4, 1.0),    # C blend: share of the new action (1 = off)
       ("r_fc", 0.25, 1.0),    # A rate limit, front calves, rad per 20 ms step
       ("r_rc", 0.25, 1.0),    # A rate limit, rear calves
       ("r_th", 0.25, 1.0),    # A rate limit, thighs
       ("e_ca", 0.4, 1.6),     # B gap limit, calves, rad from the joint's current angle
       ("e_th", 0.4, 1.4),     # B gap limit, thighs
       ("g", 0.0, 1.0)]        # gate: < 0.5 always on, >= 0.5 only at commands above ~5 m/s
VAR = os.environ.get("MS_VARIANT", "")
if VAR == "3b":      # step 3b: box narrowed after the step-3 screen (0 of 64 inside the speed limits); gate dropped
    BOX = [("alpha", 0.9, 1.0), ("r_fc", 0.4, 1.0), ("r_rc", 0.4, 1.0), ("r_th", 0.4, 1.0), ("e_ca", 1.3, 1.7),
           ("e_th", 1.0, 1.4)]
D, P, R, POOL, SEED = len(BOX), 4, 8, 400, 2 if not VAR else 3
STEP = P / (2.0 * (P - 1))
SEEDS = (0, 1, 2)
CHUNK = int(os.environ.get("MS_CHUNK", "8"))
_sfx = f"_{VAR}" if VAR else ""
DES, RES = os.path.join(HERE, f"morris_s{_sfx}_design.json"), os.path.join(HERE, f"morris_s{_sfx}_results.json")
OUTS = ["S", "S_calf", "S_thigh", "gap_calf", "gap_thigh", "dtau", "S_brake", "peak0", "time0", "peak20", "time20",
        "clr0", "clr20", "up15", "up25", "push_clr", "uneven_clr", "dip", "fails"]


def theta(u):
    th = {n: lo + float(x) * (hi - lo) for (n, lo, hi), x in zip(BOX, u)}
    if "g" in th:
        th["g"] = 1.0 if th["g"] >= 0.5 else 0.0
    return th


def edges():
    """One-knob edge probes: each knob alone at the strict end of its range, all others off."""
    return [(f"edge_{n}", {n: lo}, None) for n, lo, hi in BOX if n != "g"]


def trajectory(rng):
    base = rng.choice([0.0, 1.0 / 3.0], size=D)
    sign = rng.choice([-1.0, 1.0], size=D)
    x = np.where(sign > 0, base, base + STEP)
    pts, order = [x.copy()], rng.permutation(D)
    for i in order:
        x = x.copy(); x[i] += sign[i] * STEP; pts.append(x)
    return np.array(pts), order.tolist(), sign.tolist()


def design():
    rng = np.random.default_rng(SEED)
    pool = [trajectory(rng) for _ in range(POOL)]
    dist = lambda a, b: float(np.sqrt(((a[0][:, None, :] - b[0][None, :, :]) ** 2).sum(-1)).sum())
    dm = np.array([[dist(a, b) for b in pool] for a in pool])
    chosen = list(np.unravel_index(np.argmax(dm), dm.shape))
    while len(chosen) < R:
        rest = [k for k in range(POOL) if k not in chosen]
        chosen.append(max(rest, key=lambda k: dm[k, chosen].sum()))
    out = [dict(points=pool[k][0].tolist(), order=pool[k][1], sign=pool[k][2]) for k in chosen]
    json.dump(out, open(DES, "w"), indent=1)
    print(f"{R} trajectories x {D + 1} settings = {R * (D + 1)} settings -> {DES}")


def summarise(runs):
    c = lambda cell, k: [r[k] for r in runs if r["cell"] == cell]
    m = lambda cell, k: float(np.mean(c(cell, k)))
    return dict(S=m("dash0", "smooth"), S_calf=m("dash0", "smooth_calf"), S_thigh=m("dash0", "smooth_thigh"),
                gap_calf=m("dash0", "gap_calf"), gap_thigh=m("dash0", "gap_thigh"), dtau=m("dash0", "dtau"),
                S_brake=m("brake", "smooth"), peak0=m("dash0", "peak"), time0=m("dash0", "time"), peak20=m("dash20", "peak"),
                time20=m("dash20", "time"), clr0=m("dash0", "clr"), clr20=m("dash20", "clr"), up15=m("slope15", "up"),
                up25=m("slope25", "up"), push_clr=float(min(c("push", "clr"))), uneven_clr=float(min(c("uneven", "clr"))),
                dip=m("dash0", "dip"), fails=int(sum(not r["ok"] for r in runs)),
                fail_cells=sorted({r["cell"] for r in runs if not r["ok"]}))


def _settings():
    des = json.load(open(DES))
    out = [("parent", None, None)] + (edges() if VAR else [])
    for ti, tr in enumerate(des):
        for pi, u in enumerate(tr["points"]):
            out.append((f"{ti}_{pi}", theta(u), u))
    return out


def run():
    res = json.load(open(RES)) if os.path.exists(RES) else {}
    todo = [s for s in _settings() if s[0] not in res]
    seen = {}
    for k in range(0, len(todo), CHUNK):
        free = int(subprocess.run(["df", "-Pm", "/"], capture_output=True, text=True).stdout.split("\n")[1].split()[3]) \
            if os.name != "nt" else 10 ** 6
        if free < 715:
            print("MORRIS_S_STOP disk", free, flush=True); return
        chunk = todo[k:k + CHUNK]; t0 = time.time()
        pk = {key: spanel.package(th) for key, th, u in chunk}
        jobs = [(pk[key][0], pk[key][1], cell, s) for key, th, u in chunk for cell in spanel.CELLS for s in SEEDS]
        with ThreadPoolExecutor(spanel.JOBS) as ex:
            runs = list(ex.map(spanel._run, jobs))
        for key, th, u in chunk:
            rr = [r for j, r in zip(jobs, runs) if j[0] == pk[key][0]]
            bad = [r for r in rr if "err" in r]
            res[key] = dict(err=bad[0]["err"]) if bad else dict(th=th, u=u, tag=pk[key][0], **summarise(rr))
            if th is not None and os.environ.get("SP_KEEP", "1") == "0":
                shutil.rmtree(pk[key][1], ignore_errors=True)
        json.dump(res, open(RES, "w"), indent=0)
        print(f"MORRIS_S {min(k + CHUNK, len(todo))}/{len(todo)} chunk {time.time() - t0:.0f} s, errors "
              f"{sum('err' in res[key] for key, _, _ in chunk)}", flush=True)
    print("MORRIS_S_DONE", flush=True)


def limits(r, p):
    """Step-1 limits relative to the parent (noise allowances from step 2)."""
    fails = []
    if r["peak0"] < p["peak0"] - 0.10: fails.append("peak0")
    if r["time0"] > p["time0"] + 0.20: fails.append("time0")
    if r["peak20"] < p["peak20"] - 0.05: fails.append("peak20")
    if r["time20"] > p["time20"] + 0.10: fails.append("time20")
    if r["fails"] > 0: fails.append("fall/self:" + ",".join(r["fail_cells"]))
    if r["clr0"] < p["clr0"] - 1.0 or r["clr20"] < p["clr20"] - 1.0: fails.append("clr")
    if r["push_clr"] < p["push_clr"] - 3.0 or r["uneven_clr"] < p["uneven_clr"] - 3.0: fails.append("clr_guard")
    if r["up15"] < p["up15"] - 0.15 or r["up25"] < p["up25"] - 0.10: fails.append("slope")
    if r["dip"] > p["dip"] + 0.3: fails.append("dip")
    return fails


def report():
    des, res = json.load(open(DES)), json.load(open(RES))
    p = res["parent"]
    print("parent:", {k: (round(v, 3) if isinstance(v, float) else v) for k, v in p.items() if k in OUTS})
    ee = {o: [[] for _ in range(D)] for o in OUTS}
    for ti, tr in enumerate(des):
        for k, i in enumerate(tr["order"]):
            a, b = res.get(f"{ti}_{k}"), res.get(f"{ti}_{k + 1}")
            if not a or not b or "err" in a or "err" in b:
                continue
            for o in OUTS:
                ee[o][i].append((b[o] - a[o]) / (tr["sign"][i] * STEP))
    print("\nelementary effects (change when the knob goes from the bottom to the top of its range): mean / mu* / sigma")
    for o in ["S", "S_calf", "S_thigh", "S_brake", "gap_calf", "gap_thigh", "peak0", "time0", "peak20", "clr0", "clr20",
              "up15", "up25", "dip", "fails"]:
        print(f"\n{o}")
        for i, (nm, lo, hi) in enumerate(BOX):
            e = np.array(ee[o][i])
            if e.size:
                print(f"  {nm:5s} [{lo:g}, {hi:g}]  mean {e.mean():+8.3f}  mu* {np.abs(e).mean():7.3f}  sigma {e.std(ddof=1):7.3f}")
    eds = [(k, r) for k, r in res.items() if k.startswith("edge_") and "err" not in r]
    if eds:
        print("\none-knob edge probes (knob alone at its strict end):")
        for k, r in eds:
            print(f"  {k:11s} S {r['S']:.3f} (calf {r['S_calf']:.2f} thigh {r['S_thigh']:.2f} brake {r['S_brake']:.2f}) "
                  f"peak {r['peak0']:.3f} t {r['time0']:.2f} | 20ms {r['peak20']:.3f} | up15 {r['up15']:.2f} | {limits(r, p) or 'inside'}")
    print("\nsettings inside every limit, smoothest first:")
    rows = sorted(((k, r) for k, r in res.items() if k != "parent" and not k.startswith("edge_") and "err" not in r),
                  key=lambda kr: kr[1]["S"])
    nin = 0
    for k, r in rows:
        f = limits(r, p)
        th = r["th"]
        knobs = " ".join(f"{n}={th[n]:.2f}" for n, _, _ in BOX)
        line = (f"  {k:5s} S {r['S']:.3f} (calf {r['S_calf']:.2f} thigh {r['S_thigh']:.2f} brake {r['S_brake']:.2f}) "
                f"peak {r['peak0']:.3f} t {r['time0']:.2f} | 20ms {r['peak20']:.3f} | up15 {r['up15']:.2f} up25 {r['up25']:.2f} | {knobs}")
        if not f:
            nin += 1; print(line)
    print(f"  ({nin} of {len(rows)} inside)")
    print("\nwhy the others fail (count per limit):")
    cnt = {}
    for k, r in rows:
        for f in limits(r, p):
            cnt[f.split(":")[0]] = cnt.get(f.split(":")[0], 0) + 1
    print(" ", cnt)


if __name__ == "__main__":
    {"design": design, "run": run, "report": report}[sys.argv[1]]()
