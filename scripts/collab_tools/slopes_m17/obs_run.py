"""Battery group E (obstacles at the 7 m/s command) on the laptop: uneven 4 / 8 cm, bars, blocks, step 10 cm, mixed;
100 m dash with the line hold, measured leg curve, flipped braking, noise 1. Pass = reached 100 m, no fall, no
self-contact (the battery's rule for these cases). Also: fraction of time the uphill gate of vbias.py would be on
(nose-up incline > 5.7 deg with command > 2.5).
Usage: python obs_run.py label=pkg [...]   env: OB_SEEDS="0 1 2" OB_NOISE="0 1" OB_JOBS=2
"""
import os, sys, glob, json, itertools, subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np

PY = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\.venv\Scripts\python.exe"
EV = r"D:\inter iit\rith-eval-local"
HERE = os.path.dirname(os.path.abspath(__file__))
CASES = {
    "uneven_4cm": ["--terrain", "uneven", "--terrain-height", "0.04"],
    "uneven_8cm": ["--terrain", "uneven", "--terrain-height", "0.08"],
    "bars_10cm": ["--terrain", "bars", "--terrain-height", "0.10"],
    "blocks_10cm": ["--terrain", "blocks", "--terrain-height", "0.10"],
    "step_10cm": ["--terrain", "step", "--terrain-height", "0.10"],
    "mixed": ["--terrain", "uneven", "bars", "blocks", "step"],
}
SEEDS = os.environ.get("OB_SEEDS", "0 1 2").split()
NOISES = os.environ.get("OB_NOISE", "0 1").split()


def job(a):
    lab, pkg, case, s, n = a
    out = os.path.join(HERE, "obs", lab, f"{case}_s{s}_n{n}")
    mj = glob.glob(os.path.join(out, "**", "metrics.json"), recursive=True)
    if not mj:
        cmd = [PY, "-W", "ignore", "scripts/eval_scenario_dhav1w.py", "--policy", os.path.join(pkg, "final.pt"),
               "--deploy-cfg", os.path.join(pkg, "deploy.yaml"), "--name", case, "--seed", s, "--leg-curve", "measured",
               "--obs-noise", "1", "--noise-seed", n, "--no-plot", "--out", out,
               "--cmd-vel", "max", "0", "0", "--distance", "100", "--heading-hold", "line"] + CASES[case]
        env = {**os.environ, "PYTHONPATH": EV, "XT_LEG_BRAKE": "mirror", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "3"}
        subprocess.run(cmd, cwd=EV, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        mj = glob.glob(os.path.join(out, "**", "metrics.json"), recursive=True)
        if not mj:
            return a, None
    m = json.load(open(mj[0]))
    z = np.load(glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True)[0])
    me = m["metrics"]
    selfc = int(z["self_contacts"].max() > 0)
    fell = bool(me.get("fell", False))
    reached = float(z["progress"][-1]) >= 99.0
    gate = ((np.sin(z["pitch"]) - 0.10) / 0.10).clip(0, 1) * ((z["cmd_vx"] - 2.5) / 1.0).clip(0, 1)
    return a, dict(ok=(not fell) and reached and not selfc, fell=fell, self=selfc, reached=reached,
                   t=float(z["t"][-1]), gate=float(gate.mean()), gmax=float(gate.max()))


pk = [v.split("=", 1) for v in sys.argv[1:]]
jobs = [(l, p, c, s, n) for (l, p), c, n, s in itertools.product(pk, CASES, NOISES, SEEDS)]
with ThreadPoolExecutor(int(os.environ.get("OB_JOBS", "2"))) as ex:
    res = list(ex.map(job, jobs))
for l, _ in pk:
    rr = [(a, r) for a, r in res if a[0] == l and r]
    print(f"{l}: {sum(r['ok'] for a, r in rr)}/{len(rr)} pass, falls {sum(r['fell'] for a, r in rr)}, self {sum(r['self'] for a, r in rr)}, "
          f"uphill-gate on {100 * np.mean([r['gate'] for a, r in rr]):.2f} % of the time (max {max(r['gmax'] for a, r in rr):.2f})")
    for a, r in rr:
        if not r["ok"]:
            print(f"   FAIL {a[2]} s{a[3]} n{a[4]}: fell {r['fell']} self {r['self']} reached {r['reached']}")
