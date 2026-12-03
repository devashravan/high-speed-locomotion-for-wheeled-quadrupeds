"""Objective 4 baseline (3 Dec): m18v under actuator latency resampled every action (uniform 0-20 ms, the team lead's
item 7) vs fixed 0 / 20 ms. Cells: 100 m dash at command 7 (line hold), 5 m/s on 6 cm uneven ground (60 m), turn
(3, 0, 0.5) 10 s; noise seeds 0-5. Usage: python lat_base.py <label> <pkg>"""
import glob, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
PY = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\.venv\Scripts\python.exe"
EV = r"D:\inter iit\rith-eval-local"
H = os.path.dirname(os.path.abspath(__file__))
lab, pkg = sys.argv[1], os.path.abspath(sys.argv[2])
CELLS = {"dash": ["--cmd-vel", "7", "0", "0", "--distance", "100", "--heading-hold", "line"],
         "uneven": ["--cmd-vel", "5", "0", "0", "--distance", "60", "--heading-hold", "line", "--terrain", "uneven", "--terrain-height", "0.06"],
         "turn": ["--cmd-vel", "3", "0", "0.5", "--duration", "10"]}
LATS = {"fix0": ["0"], "fix20": ["20"], "jit0-20": ["0", "20"]}
SEEDS = ("0", "1", "2", "3", "4", "5")


def run(j):
    c, l, s = j
    out = os.path.join(H, "runs", lab, f"{c}_{l}_s{s}")
    mj = glob.glob(os.path.join(out, "**", "metrics.json"), recursive=True)
    if not mj:
        cmd = [PY, "-W", "ignore", "scripts/eval_scenario_dhav1w.py", "--policy", os.path.join(pkg, "final.pt"), "--deploy-cfg",
               os.path.join(pkg, "deploy.yaml"), "--name", c, "--seed", s, "--noise-seed", s, "--obs-noise", "1", "--leg-curve",
               "measured", "--no-plot", "--no-timeseries", "--out", out, "--latency-ms"] + LATS[l] + CELLS[c]
        subprocess.run(cmd, cwd=EV, env={**os.environ, "PYTHONPATH": EV, "XT_LEG_BRAKE": "mirror", "OMP_NUM_THREADS": "2"}, capture_output=True)
        mj = glob.glob(os.path.join(out, "**", "metrics.json"), recursive=True)
    m = json.load(open(mj[0]))["metrics"]
    return j, dict(peak=m["speed_peak"], time=m.get("dash_time_s") or np.nan, selfc=bool(m["self_collision"]), fell=bool(m["fell"]),
                   clr=1000 * (m.get("min_clearance_m") or 0.1), wz=m.get("wz_mean", np.nan))


jobs = [(c, l, s) for c in CELLS for l in LATS for s in SEEDS]
with ThreadPoolExecutor(3) as ex:
    R = list(ex.map(run, jobs))
json.dump([[list(j), r] for j, r in R], open(os.path.join(H, f"lat_{lab}.json"), "w"))
print(f"== {lab}: mean over noise seeds {SEEDS}")
for c in CELLS:
    for l in LATS:
        rr = [r for (jc, jl, js), r in R if jc == c and jl == l]
        print(f"{c:6s} {l:8s} peak {np.mean([r['peak'] for r in rr]):.3f}  time {np.nanmean([r['time'] for r in rr]):6.2f}  "
              f"self {sum(r['selfc'] for r in rr)}/6  fell {sum(r['fell'] for r in rr)}/6  min clr {min(r['clr'] for r in rr):5.1f} mm  wz {np.mean([r['wz'] for r in rr]):.2f}")
