"""Drift fix step 4 prep (4 Dec): full traces of m22 for the offline lag probe. 100 m dash at command 7:
drifting delay 0-20 ms (tau 100 ms) seeds 100-119; constant 3 ms seeds 100-104; fixed 20 ms seeds 100-104.
Traces kept in obj4/probe_runs/. Usage: python probe_traces.py"""
import glob, os, subprocess
from concurrent.futures import ThreadPoolExecutor
PY = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\.venv\Scripts\python.exe"
EV = r"D:\inter iit\rith-eval-local"
H = os.path.dirname(os.path.abspath(__file__))
PKG = r"D:\inter iit\collab\sub_m22\m22_5342"
JOBS = [("drift", s, ["--latency-ms", "0", "20"], {"XT_LAT_TAU_MS": "100"}) for s in range(100, 120)]
JOBS += [("const3", s, ["--latency-ms", "3"], {}) for s in range(100, 105)]
JOBS += [("fix20", s, ["--latency-ms", "20"], {}) for s in range(100, 105)]


def run(j):
    kind, s, args, env = j
    out = os.path.join(H, "probe_runs", f"{kind}_s{s}")
    if glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True):
        return j
    cmd = [PY, "-W", "ignore", "scripts/eval_obj4.py", "--policy", os.path.join(PKG, "final.pt"), "--deploy-cfg",
           os.path.join(PKG, "deploy.yaml"), "--name", kind, "--seed", str(s), "--noise-seed", str(s), "--obs-noise", "1",
           "--leg-curve", "measured", "--no-plot", "--out", out, "--cmd-vel", "7", "0", "0", "--distance", "100",
           "--heading-hold", "line"] + args
    subprocess.run(cmd, cwd=EV, env={**os.environ, "PYTHONPATH": EV, "XT_LEG_BRAKE": "mirror", "OMP_NUM_THREADS": "2", **env},
                   capture_output=True)
    return j


with ThreadPoolExecutor(3) as ex:
    list(ex.map(run, JOBS))
print("traces", len(glob.glob(os.path.join(H, "probe_runs", "*", "**", "timeseries.npz"), recursive=True)))
