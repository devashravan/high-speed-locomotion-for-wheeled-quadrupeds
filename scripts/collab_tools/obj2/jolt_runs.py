"""Bars 10 cm (noise seed 8, course seeds 0-2) for m18v and the 0.6 / 0.7 rule: where do the rule's self-collisions
start, and which body-rate signal separates obstacle hits from the clean sprint."""
import glob, json, os, subprocess
from concurrent.futures import ThreadPoolExecutor
PY = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\.venv\Scripts\python.exe"
EV = r"D:\inter iit\rith-eval-local"
H = os.path.dirname(os.path.abspath(__file__))
P = {"m18v": os.path.join(H, "..", "sub_m18s", "m18v_4724"), "sm": os.path.join(H, "cand", "m18v_fc06_th07")}
def run(j):
    lab, cs = j
    out = os.path.join(H, "jolt", f"{lab}_bars_c{cs}")
    if not glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True):
        cmd = [PY, "-W", "ignore", "scripts/eval_scenario_dhav1w.py", "--policy", os.path.abspath(os.path.join(P[lab], "final.pt")),
               "--deploy-cfg", os.path.abspath(os.path.join(P[lab], "deploy.yaml")), "--name", "bars", "--seed", cs, "--noise-seed", "8",
               "--obs-noise", "1", "--leg-curve", "measured", "--no-plot", "--out", out, "--cmd-vel", "7", "0", "0", "--distance", "100",
               "--heading-hold", "line", "--terrain", "bars", "--terrain-height", "0.10"]
        subprocess.run(cmd, cwd=EV, env={**os.environ, "PYTHONPATH": EV, "XT_LEG_BRAKE": "mirror", "OMP_NUM_THREADS": "2"}, capture_output=True)
    return j
with ThreadPoolExecutor(3) as ex:
    list(ex.map(run, [(l, c) for l in P for c in ("0", "1", "2")]))
print("done")
