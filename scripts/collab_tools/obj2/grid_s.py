"""Objective 2, SSD step 4 (3 Dec): local grid on the two knobs that matter after the screens (front-calf rate r_fc,
thigh rate r_th), all other knobs off, parent m18v @4724; 8 panel cells x seeds 0-2. Then a quadratic response surface
per output (least squares in (r_fc, r_th), with residual check) and the smoothest point inside the limits.
Usage: python grid_s.py run | report"""
import json, os, shutil, subprocess, sys, time
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import spanel
import morris_s as M

HERE = os.path.dirname(os.path.abspath(__file__))
RFC = [0.45, 0.5, 0.55, 0.6, 0.7, 0.8]
RTH = [0.6, 0.7, 0.8, 1.0]
RES = os.path.join(HERE, "grid_s_results.json")
SETS = [("parent", None)] + [(f"fc{a:g}_th{b:g}", dict(r_fc=a, r_th=b)) for a in RFC for b in RTH]


def run():
    res = json.load(open(RES)) if os.path.exists(RES) else {}
    todo = [s for s in SETS if s[0] not in res]
    for k in range(0, len(todo), M.CHUNK):
        free = int(subprocess.run(["df", "-Pm", "/"], capture_output=True, text=True).stdout.split("\n")[1].split()[3]) \
            if os.name != "nt" else 10 ** 6
        if free < 715:
            print("GRID_S_STOP disk", free, flush=True); return
        chunk = todo[k:k + M.CHUNK]; t0 = time.time()
        pk = {key: spanel.package(th) for key, th in chunk}
        jobs = [(pk[key][0], pk[key][1], cell, s) for key, th in chunk for cell in spanel.CELLS for s in M.SEEDS]
        with ThreadPoolExecutor(spanel.JOBS) as ex:
            runs = list(ex.map(spanel._run, jobs))
        for key, th in chunk:
            rr = [r for j, r in zip(jobs, runs) if j[0] == pk[key][0]]
            bad = [r for r in rr if "err" in r]
            res[key] = dict(err=bad[0]["err"]) if bad else dict(th=th, tag=pk[key][0], **M.summarise(rr))
            if th is not None and os.environ.get("SP_KEEP", "1") == "0":
                shutil.rmtree(pk[key][1], ignore_errors=True)
        json.dump(res, open(RES, "w"), indent=0)
        print(f"GRID_S {min(k + M.CHUNK, len(todo))}/{len(todo)} chunk {time.time() - t0:.0f} s", flush=True)
    print("GRID_S_DONE", flush=True)


def quad(x, y):
    return np.stack([np.ones_like(x), x, y, x * x, y * y, x * y], 1)


def report():
    res = json.load(open(RES)); p = res["parent"]
    pts = [(k, r) for k, r in res.items() if k != "parent" and "err" not in r]
    X = np.array([r["th"]["r_fc"] for k, r in pts]); Y = np.array([r["th"]["r_th"] for k, r in pts])
    print("parent:", {k: round(p[k], 3) for k in ("S", "S_calf", "S_thigh", "S_brake", "peak0", "time0", "peak20", "time20", "clr0", "clr20", "up15")})
    for o in ("S", "S_calf", "S_thigh", "S_brake", "peak0", "peak20", "time0", "time20", "clr0", "clr20"):
        print(f"\n{o}   (rows r_fc, columns r_th {RTH})")
        for a in RFC:
            print(f"  {a:4.2f} " + " ".join(f"{res[f'fc{a:g}_th{b:g}'][o]:8.3f}" for b in RTH))
    print("\nquadratic surfaces: R^2 and residual sd (compare with the seed-noise sd from step 2)")
    G = np.array([(a, b) for a in np.linspace(0.45, 0.8, 36) for b in np.linspace(0.6, 1.0, 41)])
    fit = {}
    for o in ("S", "S_calf", "S_thigh", "peak0", "peak20", "time0", "time20", "clr0", "clr20"):
        Yv = np.array([r[o] for k, r in pts]); A = quad(X, Y)
        c, *_ = np.linalg.lstsq(A, Yv, rcond=None)
        e = Yv - A @ c
        print(f"  {o:7s} R^2 {1 - e.var() / Yv.var():.3f}  residual sd {e.std(ddof=6):.4f}")
        fit[o] = quad(G[:, 0], G[:, 1]) @ c
    ok = ((fit["peak0"] >= p["peak0"] - 0.10) & (fit["time0"] <= p["time0"] + 0.20) & (fit["peak20"] >= p["peak20"] - 0.05)
          & (fit["time20"] <= p["time20"] + 0.10) & (fit["clr0"] >= p["clr0"] - 1.0) & (fit["clr20"] >= p["clr20"] - 1.0))
    if ok.any():
        for o in ("S", "S_calf"):
            i = np.argmin(np.where(ok, fit[o], 9))
            print(f"surface optimum for {o}: r_fc {G[i, 0]:.3f} r_th {G[i, 1]:.3f} -> S {fit['S'][i]:.3f} calf {fit['S_calf'][i]:.3f} "
                  f"thigh {fit['S_thigh'][i]:.3f} peak {fit['peak0'][i]:.3f} 20ms {fit['peak20'][i]:.3f}")
    print("\nmeasured grid points inside every limit, smoothest first:")
    for k, r in sorted(pts, key=lambda kr: (kr[1]["S"], kr[1]["S_calf"])):
        f = M.limits(r, p)
        if not f:
            print(f"  {k:12s} S {r['S']:.3f} calf {r['S_calf']:.3f} thigh {r['S_thigh']:.3f} brake {r['S_brake']:.3f} | peak {r['peak0']:.3f} "
                  f"t {r['time0']:.2f} | 20ms {r['peak20']:.3f} t {r['time20']:.2f} | clr {r['clr0']:.1f}/{r['clr20']:.1f} up15 {r['up15']:.2f}")
    print("\nfailing:", {k: M.limits(r, p) for k, r in pts if M.limits(r, p)})


if __name__ == "__main__":
    {"run": run, "report": report}[sys.argv[1]]()
