"""5 Dec (the team lead): vx tracking at wheel peak W35 for m38 @7296 and d1b @199, latency 0 / 20 ms, commands -1..7,
3 seeds each, flat, measured leg curve, mirrored braking, obs noise 1, 20 s runs from standing.
Per run: peak = max forward speed (the leaderboard's max vx), held = mean over the last 8 s (12-20 s, steady state),
mean = mean over the whole run after the 0.5 s settle (includes the launch), t90 = time to reach 90 % of the held speed.
Usage (Mars): python vx_hp.py run | report"""
import glob, json, os, subprocess, sys, tempfile
from concurrent.futures import ProcessPoolExecutor
import numpy as np
H = os.path.expanduser("~/claude_stab"); EV = os.path.join(H, "rith_hw"); PY = os.path.expanduser("~/venvs/dhav/bin/python")
OUT = os.path.join(H, "speed", "hs_measured", "vxhp_5dec.jsonl")
PK = {"m38": "pkg_m38_7296", "d1b": "pkg_d1b_199"}
CMDS = [-1, 1, 2, 3, 4, 5, 6, 7]


def one(job):
    m, L, c, s = job
    d = tempfile.mkdtemp(prefix="vxhp_")
    P = os.path.join(H, "ckpt", PK[m])
    env = dict(os.environ, XT_WHEEL_W="35", XT_LEG_BRAKE="mirror", MUJOCO_GL="egl", OMP_NUM_THREADS="1",
               CUDA_VISIBLE_DEVICES="-1", PYTHONPATH=EV)
    cmd = [PY, "-W", "ignore", "scripts/eval_obj4.py", "--policy", f"{P}/final.pt", "--deploy-cfg", f"{P}/deploy.yaml",
           "--name", "vx", "--seed", str(s), "--noise-seed", str(s), "--obs-noise", "1", "--leg-curve", "measured",
           "--no-plot", "--out", d, "--cmd-vel", str(c), "0", "0", "--duration", "20", "--heading-hold", "line",
           "--latency-ms", str(L)]
    r = dict(m=m, L=L, c=c, s=s)
    subprocess.run(cmd, cwd=EV, env=env, capture_output=True, text=True, timeout=1200)
    try:
        z = np.load(glob.glob(os.path.join(d, "**", "timeseries.npz"), recursive=True)[0])
        mt = json.load(open(glob.glob(os.path.join(d, "**", "metrics.json"), recursive=True)[0]))["metrics"]
        t, vx = z["t"], z["vx"].astype(float)
        sg = 1.0 if c >= 0 else -1.0
        v = sg * vx                                   # speed along the commanded direction
        t0 = t[0]
        held = float(np.mean(v[t > t0 + 12])); peak = float(np.max(v)); mean = float(np.mean(v[t > t0 + 0.5]))
        k = np.nonzero(v >= 0.9 * held)[0]
        r.update(peak=peak, held=held, mean=mean, t90=float(t[k[0]] - t0) if len(k) and held > 0 else None,
                 fell=bool(mt.get("fell")), selfc=len((mt.get("self_pairs") or {})) > 0)
    except Exception as e:
        r["err"] = str(e)[-200:]
    subprocess.run(["rm", "-rf", d])
    return r


def report():
    R = [json.loads(l) for l in open(OUT)]
    print("signed speed along the command; mean of 3 seeds (min held over seeds)")
    for L in (0, 20):
        print(f"\n== latency {L} ms, W35")
        print("  cmd |   m38 peak  held (min)  mean  t90 |   d1b peak  held (min)  mean  t90")
        for c in CMDS:
            row = f"  {c:3d} |"
            for m in ("m38", "d1b"):
                g = [r for r in R if r["m"] == m and r["L"] == L and r["c"] == c and "err" not in r]
                if not g:
                    row += "  (none)                              |"; continue
                f = sum(r["fell"] for r in g)
                t9 = [r["t90"] for r in g if r["t90"] is not None]
                row += (f"  {np.mean([r['peak'] for r in g]):5.2f}  {np.mean([r['held'] for r in g]):5.2f} "
                        f"({min(r['held'] for r in g):5.2f}) {np.mean([r['mean'] for r in g]):5.2f} "
                        f"{(np.mean(t9) if t9 else float('nan')):4.1f}{' F' + str(f) if f else '   '} |")
            print(row)


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report(); sys.exit()
    J = [(m, L, c, s) for m in PK for L in (0, 20) for c in CMDS for s in range(3)]
    with open(OUT, "w") as fo, ProcessPoolExecutor(20) as ex:
        for r in ex.map(one, J):
            fo.write(json.dumps(r) + "\n"); fo.flush()
    report()
