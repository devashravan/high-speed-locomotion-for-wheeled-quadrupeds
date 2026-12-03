import glob, os, subprocess, sys, numpy as np
from concurrent.futures import ThreadPoolExecutor
PY = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\.venv\Scripts\python.exe"; EV = r"D:\inter iit\rith-eval-local"
pk = {"m17a": r"D:\inter iit\collab\sub_m15\m17a", "m18s_4724": r"D:\inter iit\collab\sub_m18s\m18s_4724"}
jobs = [(m, tilt, c, s) for m in pk for tilt in ("0", "15", "25") for c in ("3", "7") for s in ("0", "1")]
def run(j):
    m, tilt, c, s = j
    out = os.path.join(os.getcwd(), "drift", f"{m}_t{tilt}_c{c}_s{s}")
    f = glob.glob(out + "/**/timeseries.npz", recursive=True)
    if not f:
        env = {**os.environ, "PYTHONPATH": EV, "XT_LEG_BRAKE": "mirror", "XT_SLOPE_TILT": tilt, "OMP_NUM_THREADS": "2"}
        subprocess.run([PY, "-W", "ignore", "scripts/eval_scenario_dhav1w.py", "--policy", pk[m] + r"\final.pt", "--deploy-cfg", pk[m] + r"\deploy.yaml",
                        "--name", "d", "--seed", s, "--noise-seed", s, "--obs-noise", "1", "--leg-curve", "measured", "--no-plot", "--out", out,
                        "--cmd-vel", c, "0", "0", "--duration", "10"], cwd=EV, env=env, capture_output=True)
        f = glob.glob(out + "/**/timeseries.npz", recursive=True)
    z = np.load(f[0])
    return j, np.degrees(z["yaw"][-1] - z["yaw"][0]), z["py"][-1] - z["py"][0], np.abs(z["wz"]).mean()
with ThreadPoolExecutor(2) as ex:
    for (m, tilt, c, s), dyaw, lat, wz in ex.map(run, jobs):
        print(f"{m:10s} incline {tilt:>2s} deg cmd {c}: heading change {dyaw:+6.1f} deg, sideways {lat:+5.2f} m in 10 s, mean |yaw rate| {wz:.3f}")
