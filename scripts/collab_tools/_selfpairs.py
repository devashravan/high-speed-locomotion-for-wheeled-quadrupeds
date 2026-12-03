"""Laptop (1 Dec): which robot parts touch in m14's obstacle-group failures (self pairs + body contacts), group E style:
dash at the package max, measured law, flipped braking, noise on. Usage: python _selfpairs.py <jit dir>"""
import concurrent.futures as cf, json, os, subprocess, sys
EV = r"D:\inter iit\rith-eval-local"; PY = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\.venv\Scripts\python.exe"
D = sys.argv[1]
TER = {"mixed": ["uneven", "bars", "blocks", "step"], "blocks": ["blocks"], "bars": ["bars"], "step": ["step"]}
jobs = [(t, s, n) for t in ("mixed", "blocks", "step", "bars") for s in (0, 1, 2) for n in (0, 1)]
def run(j):
    t, s, n = j
    out = os.path.join(EV, "out", f"sp_{os.path.basename(D)}_{t}_{s}_{n}")
    if not os.path.exists(os.path.join(out, "metrics.json")):
        a = [PY, "-W", "ignore", "scripts/eval_scenario_dhav1w.py", "--policy", os.path.join(D, "final.pt"), "--deploy-cfg", os.path.join(D, "deploy.yaml"),
             "--name", "sp", "--leg-curve", "measured", "--obs-noise", "1", "--noise-seed", str(n), "--seed", str(s), "--no-plot", "--no-timeseries",
             "--out", out, "--cmd-vel", "max", "0", "0", "--distance", "100", "--heading-hold", "line", "--terrain"] + TER[t] + (["--terrain-height", "0.10"] if t != "mixed" else [])
        subprocess.run(a, cwd=EV, env={**os.environ, "PYTHONPATH": EV, "XT_LEG_BRAKE": "mirror", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "2"}, capture_output=True)
    j2 = json.load(open(os.path.join(out, "metrics.json")))
    m = j2["metrics"]; c = j2.get("contacts", {})
    return t, s, n, m.get("fell"), m.get("fall_cause"), m.get("self_collision"), m.get("body_contact"), c.get("self_pairs"), c.get("body_geoms") or {k: v for k, v in c.items() if k not in ("self_pairs",)}
with cf.ThreadPoolExecutor(2) as ex:
    for r in ex.map(run, jobs):
        print(*r[:7], "| self:", r[7], "| other:", json.dumps(r[8])[:300], flush=True)
