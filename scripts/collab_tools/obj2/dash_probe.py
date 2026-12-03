"""100 m dash at command 7 (line hold), measured leg curve, flipped braking, noise 1, seeds 0-2, delays 0 / 20 ms:
peak, held, 100 m time, calf target jump p99 (rad), thigh torque p99 / limit, self-contact, smallest clearance.
Usage: python dash_probe.py label=pkg_dir [...]"""
import glob, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np

PY = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\.venv\Scripts\python.exe"
EV = r"D:\inter iit\rith-eval-local"
HERE = os.path.dirname(os.path.abspath(__file__))
pk = [a.split("=", 1) for a in sys.argv[1:]]
jobs = [(l, p, s, d) for l, p in pk for d in ("0", "20") for s in ("0", "1", "2")]


def run(j):
    l, p, s, d = j
    out = os.path.join(HERE, "dash", f"{l}_s{s}_d{d}")
    f = glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True)
    if not f:
        cmd = [PY, "-W", "ignore", "scripts/eval_scenario_dhav1w.py", "--policy", os.path.join(p, "final.pt"), "--deploy-cfg",
               os.path.join(p, "deploy.yaml"), "--name", "dash", "--seed", s, "--noise-seed", s, "--obs-noise", "1", "--leg-curve",
               "measured", "--no-plot", "--out", out, "--cmd-vel", "7", "0", "0", "--distance", "100", "--heading-hold", "line",
               "--latency-ms", d]
        subprocess.run(cmd, cwd=EV, env={**os.environ, "PYTHONPATH": EV, "XT_LEG_BRAKE": "mirror", "OMP_NUM_THREADS": "2"},
                       capture_output=True)
        f = glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True)
    z = np.load(f[0]); me = json.load(open(glob.glob(os.path.join(out, "**", "metrics.json"), recursive=True)[0]))["metrics"]
    a = z["actions"]; t = z["t"]; m = t > t[-1] - 4
    jump = np.percentile(np.abs(np.diff(a[m][:, [2, 6, 10, 14]], axis=0)), 99) * 0.25
    return j, dict(peak=me["speed_peak"], held=me.get("speed_held", np.nan), time=me.get("dash_time_s") or np.nan,
                   jump=jump, th=np.percentile(np.abs(z["tau"][m][:, [1, 5, 9, 13]]), 99) / 40.0,
                   selfc=bool(me.get("self_collision")), clr=1000 * (me.get("min_clearance_m") or 0.1))


with ThreadPoolExecutor(2) as ex:
    res = list(ex.map(run, jobs))
print("label      delay | peak  held  100m s | calf target jump p99 rad | thigh tau p99/lim | self | min clr mm   (mean of seeds 0-2)")
for l, p in pk:
    for d in ("0", "20"):
        rr = [r for (jl, jp, js, jd), r in res if jl == l and jd == d]
        g = lambda k: np.mean([r[k] for r in rr])
        print(f"{l:10s} {d:>3s} ms | {g('peak'):.3f} {g('held'):.3f} {g('time'):6.2f} | {g('jump'):24.2f} | {g('th'):17.2f} | {sum(r['selfc'] for r in rr):4d} | {min(r['clr'] for r in rr):6.1f}")
