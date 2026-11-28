"""Runs the stop-check 'dash0, derating off' case (6 noise seeds) for extra labels into speed/stops, same naming as
stop_eval.py, so air_stops.py / peak_stops.py can read them. Usage: air_run.py <label>=<jit> [...]"""
import concurrent.futures as cf
import os
import subprocess
import sys

OUT = os.path.expanduser("~/claude_stab/speed/stops")
POL = dict(a.split("=", 1) for a in sys.argv[1:])
RITH, PY = os.path.expanduser("~/claude_stab/rith"), os.path.expanduser("~/venvs/dhav/bin/python")


def run(lab, pol, s):
    out = os.path.join(OUT, f"{lab}_dash0_d0_s{s}")
    if not os.path.exists(os.path.join(out, "metrics.json")):
        cmd = [PY, "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--name", "st", "--leg-curve", "measured",
               "--no-plot", "--seed", "0", "--noise-seed", str(s), "--obs-noise", "1", "--out", out,
               "--cmd-vel", "max", "0", "0", "--distance", "100", "--heading-hold", "line"]
        env = {**os.environ, "PYTHONPATH": RITH, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1"}
        subprocess.run(cmd, cwd=RITH, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


with cf.ThreadPoolExecutor(8) as ex:
    list(ex.map(lambda j: run(*j), [(lab, p, s) for lab, p in POL.items() for s in range(6)]))
print("AIR_RUN_DONE")
