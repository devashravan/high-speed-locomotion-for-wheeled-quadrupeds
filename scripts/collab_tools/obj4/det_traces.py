"""Detector rule, step 1 (4 Dec): labelled m22 traces for training the 6-frame delay-rise detector (laptop).
Positives come from drifting delay (tau 50 / 100 / 200 ms) during dashes; negatives from constant 3 ms, fixed 20 ms,
per-step jitter 0-20 ms, pushes, braking, uneven ground, turning (the detector must stay quiet there).
Traces in obj4/det_runs/. Usage: python det_traces.py"""
import glob, os, subprocess
from concurrent.futures import ThreadPoolExecutor
PY = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\.venv\Scripts\python.exe"
EV = r"D:\inter iit\rith-eval-local"
H = os.path.dirname(os.path.abspath(__file__))
PKG = r"D:\inter iit\collab\sub_m22\m22_5342"
DASH = ["--cmd-vel", "7", "0", "0", "--distance", "100", "--heading-hold", "line"]
J = []
for tau in (50, 100, 200):
    J += [(f"drift{tau}", s, DASH + ["--latency-ms", "0", "20"], {"XT_LAT_TAU_MS": str(tau)}) for s in range(200, 212)]
J += [("const3", s, DASH + ["--latency-ms", "3"], {}) for s in range(200, 205)]
J += [("fix20", s, DASH + ["--latency-ms", "20"], {}) for s in range(200, 205)]
J += [("jit", s, DASH + ["--latency-ms", "0", "20"], {}) for s in range(200, 205)]
J += [("push", s, DASH + ["--latency-ms", "3", "--push-force", "250", "--push-dur", "0.1", "--push-side", "left", "--push-times", "9"], {}) for s in range(200, 204)]
J += [("brake", s, ["--cmd-schedule", "0:7,0,0", "8:0,0,0", "--duration", "14", "--latency-ms", "3"], {}) for s in range(200, 204)]
J += [("brakedrift", s, ["--cmd-schedule", "0:7,0,0", "8:0,0,0", "--duration", "14", "--latency-ms", "0", "20"], {"XT_LAT_TAU_MS": "100"}) for s in range(200, 204)]
J += [("uneven", s, ["--cmd-vel", "5", "0", "0", "--distance", "60", "--heading-hold", "line", "--terrain", "uneven", "--terrain-height", "0.06", "--latency-ms", "3"], {}) for s in range(200, 204)]
J += [("turn", s, ["--cmd-vel", "3", "0", "0.5", "--duration", "10", "--latency-ms", "0", "20"], {"XT_LAT_TAU_MS": "100"}) for s in range(200, 204)]


def run(j):
    kind, s, args, env = j
    out = os.path.join(H, "det_runs", f"{kind}_s{s}")
    if glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True):
        return
    cmd = [PY, "-W", "ignore", "scripts/eval_obj4.py", "--policy", os.path.join(PKG, "final.pt"), "--deploy-cfg",
           os.path.join(PKG, "deploy.yaml"), "--name", kind, "--seed", str(s), "--noise-seed", str(s), "--obs-noise", "1",
           "--leg-curve", "measured", "--no-plot", "--out", out] + args
    subprocess.run(cmd, cwd=EV, env={**os.environ, "PYTHONPATH": EV, "XT_LEG_BRAKE": "mirror", "OMP_NUM_THREADS": "2", **env},
                   capture_output=True)


with ThreadPoolExecutor(3) as ex:
    list(ex.map(run, J))
print("traces", len(glob.glob(os.path.join(H, "det_runs", "*", "**", "timeseries.npz"), recursive=True)), "of", len(J))
