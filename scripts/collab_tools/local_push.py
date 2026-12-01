"""Laptop (30 Nov, no training): push cases of the battery on the local evaluator copy (D:\\inter iit\\rith-eval-local,
same numbers as Mars), flipped braking law. For each policy: 100 m dash at the top command with the line hold, one
250 N x 0.1 s push from the given side, seeds 0 1 2. Prints the evaluator's pass / fail and its push line.
Usage: python local_push.py <label>=<jit> [...]     env LP_SIDES="right left", LP_SEEDS="0 1 2", LP_JOBS=2, LP_EXTRA="..."
"""
import concurrent.futures as cf
import json
import os
import subprocess
import sys

EV = r"D:\inter iit\rith-eval-local"
PY = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\.venv\Scripts\python.exe"
DEPLOY = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\runs\m3_2380\deploy.yaml"
POL = dict(a.split("=", 1) for a in sys.argv[1:])
SIDES = os.environ.get("LP_SIDES", "right left").split()
SEEDS = os.environ.get("LP_SEEDS", "0 1 2").split()
EXTRA = os.environ.get("LP_EXTRA", "").split()


def run(job):
    lab, pol, side, seed = job
    out = os.path.join(EV, "out", f"lp_{lab}_{side}_s{seed}")
    a = [PY, "-W", "ignore", "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--deploy-cfg", DEPLOY, "--name", f"max_{side}",
         "--leg-curve", "measured", "--obs-noise", "1", "--noise-seed", "0", "--seed", seed, "--no-plot", "--out", out,
         "--cmd-vel", "max", "0", "0", "--distance", "100", "--heading-hold", "line",
         "--push-force", "250", "--push-dur", "0.1", "--push-side", side] + EXTRA
    env = {**os.environ, "PYTHONPATH": EV, "XT_LEG_BRAKE": "mirror", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "2"}
    r = subprocess.run(a, cwd=EV, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    line = [ln.strip() for ln in r.stdout.splitlines() if "push" in ln.lower() and ("recover" in ln.lower() or "surviv" in ln.lower())]
    m = {}
    try:
        m = json.load(open(os.path.join(out, "metrics.json")))["metrics"]
    except Exception:
        pass
    return lab, side, seed, m, (line[-1] if line else r.stdout[-200:].replace("\n", " | "))


jobs = [(lab, pol, sd, s) for lab, pol in POL.items() for sd in SIDES for s in SEEDS]
with cf.ThreadPoolExecutor(max_workers=int(os.environ.get("LP_JOBS", "2"))) as ex:
    res = list(ex.map(run, jobs))
keys = sorted({k for r in res for k in r[3] if "push" in k or "recover" in k})
print("push metric names:", keys)
tot = {}
for lab, side, seed, m, line in res:
    rec = m.get("push_recover_s_max")
    ok = (rec is not None) and (rec == rec) and (not m.get("fell")) and (not m.get("self_collision")) and (m.get("off_track_frac", 0.0) in (0, 0.0, None) or m.get("off_track_frac", 0.0) < 1e-9)
    tot.setdefault(lab, [0, 0])
    tot[lab][1] += 1
    tot[lab][0] += 1 if ok else 0
    print(f"{lab:8s} {side:5s} seed {seed} | {'PASS' if ok else 'fail'} | recovered in {rec} s | lateral {m.get('push_peak_lateral_m', float('nan')):.2f} m | off track {m.get('off_track_frac', float('nan')):.3f} "
          f"| held {m.get('vx_held', float('nan')):.2f} | fell {m.get('fell')} self {m.get('self_collision')}")
for lab, (a, b) in tot.items():
    print(f"== {lab}: recovered {a} of {b}")
