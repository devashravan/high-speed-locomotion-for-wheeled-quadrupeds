"""Laptop (1 Dec): top-speed push cases of the team battery (group D max_left / max_right / max_back / brake_front) for
several policies, scored two ways:
  battery   the evaluator's own push verdict: recovered = planar speed error back inside max(0.2, 1.5 x its mean in
            the second before the push) for 0.5 s within 4 s. NOTE the tolerance is RELATIVE to how far the robot ran
            below the command before the push: a robot that tracks the command more closely gets a tighter tolerance.
  absolute  forward speed back to 95 % of its own pre-push speed (held 0.5 s): time; lowest speed after the push;
            sideways displacement; peak roll / pitch; fall.
Usage: python push_abs.py <label>=<folder with final.pt + deploy.yaml> [...]
  env PA_CASES="max_left max_right brake_front" PA_NOISE="0 1 2" PA_RUNS="0 1 2" PA_JOBS=2"""
import concurrent.futures as cf
import glob
import json
import os
import subprocess
import sys

import numpy as np

EV = r"D:\inter iit\rith-eval-local"
PY = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\.venv\Scripts\python.exe"
POL = dict(a.split("=", 1) for a in sys.argv[1:])
CASES = os.environ.get("PA_CASES", "max_left max_right brake_front").split()
NOISE = os.environ.get("PA_NOISE", "0 1 2").split()
RUNS = os.environ.get("PA_RUNS", "0 1 2").split()
ARGS = {
    "max_left": ["--cmd-vel", "max", "0", "0", "--distance", "100", "--heading-hold", "line", "--push-side", "left"],
    "max_right": ["--cmd-vel", "max", "0", "0", "--distance", "100", "--heading-hold", "line", "--push-side", "right"],
    "max_back": ["--cmd-vel", "max", "0", "0", "--distance", "100", "--heading-hold", "line", "--push-side", "back"],
    "brake_front": ["--cmd-schedule", "0:max,0,0", "8:0,0,0", "--duration", "14", "--heading-hold", "heading",
                    "--push-times", "8.3", "--push-side", "front"],
}


def run(job):
    lab, case, ns, rs = job
    d = POL[lab]
    out = os.path.join(EV, "out", f"pa_{lab}_{case}_n{ns}_r{rs}")
    if not os.path.exists(os.path.join(out, "metrics.json")):
        a = [PY, "-W", "ignore", "scripts/eval_scenario_dhav1w.py", "--policy", os.path.join(d, "final.pt"),
             "--deploy-cfg", os.path.join(d, "deploy.yaml"), "--name", "pa", "--leg-curve", "measured", "--obs-noise", "1",
             "--noise-seed", ns, "--seed", rs, "--no-plot", "--out", out, "--push-force", "250", "--push-dur", "0.1"] + ARGS[case]
        subprocess.run(a, cwd=EV, env={**os.environ, "PYTHONPATH": EV, "XT_LEG_BRAKE": "mirror", "CUDA_VISIBLE_DEVICES": "-1",
                                       "OMP_NUM_THREADS": "2"}, capture_output=True)
    try:
        j = json.load(open(os.path.join(out, "metrics.json")))
    except OSError:
        return job, None
    m = j["metrics"]
    p = (j.get("pushes") or [{}])[0]
    z = np.load(glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True)[0])
    t, vx, py_ = z["t"], z["vx"], z["py"]
    k0 = int(np.argmax(z["cmd_vx"] > 0.1))
    tpush = float(t[k0] + p.get("t_s", np.nan)) if p else np.nan
    res = {"fell": bool(m.get("fell")), "battery_ok": (p.get("recover_s") is not None and np.isfinite(p.get("recover_s", np.nan))
                                                         and bool(p.get("survived", False))),
           "roll": p.get("peak_roll_deg", np.nan), "pitch": p.get("peak_pitch_deg", np.nan), "lat": p.get("peak_lateral_m", np.nan)}
    if case != "brake_front" and np.isfinite(tpush):
        pre = (t >= tpush - 1.0) & (t < tpush)
        v0 = float(vx[pre].mean())
        res["v_pre"], res["tol"] = v0, max(0.2, 1.5 * float(np.hypot(vx[pre] - z["cmd_vx"][pre], z["vy"][pre] - z["cmd_vy"][pre]).mean()))
        aft = np.nonzero((t >= tpush + 0.1) & (t <= tpush + 4.0))[0]
        res["v_min"] = float(vx[aft].min()) if aft.size else np.nan
        dt = float(np.median(np.diff(t)))
        n = max(1, int(round(0.5 / dt)))
        good = vx[aft] >= 0.95 * v0
        rec = np.nan
        for i in range(len(good) - n + 1):
            if good[i:i + n].all():
                rec = float(t[aft[i]] - tpush)
                break
        res["rec95"] = rec
    return job, res


jobs = [(lab, c, ns, rs) for lab in POL for c in CASES for ns in NOISE for rs in (RUNS if c != "brake_front" else ["0"])]
R = {}
with cf.ThreadPoolExecutor(int(os.environ.get("PA_JOBS", "2"))) as ex:
    for job, r in ex.map(run, jobs):
        R[job] = r
print("top-speed pushes (250 N, 0.1 s), measured leg law, flipped braking, noise on")
print("model   case        runs | battery pass | falls | absolute: speed before  lowest after  back to 95 % (s, mean / worst, n never)"
      " | tolerance the battery used | sideways m  roll  pitch")
for lab in POL:
    for c in CASES:
        rs = [R[k] for k in R if k[0] == lab and k[1] == c and R[k] is not None]
        if not rs:
            continue
        mean = lambda key: float(np.nanmean([r.get(key, np.nan) for r in rs]))
        line = f"{lab:7s} {c:11s} {len(rs):4d} | {sum(r['battery_ok'] for r in rs):3d} / {len(rs):<3d}   | {sum(r['fell'] for r in rs):3d}   |"
        if c != "brake_front":
            rec = [r.get("rec95", np.nan) for r in rs]
            fin = [x for x in rec if np.isfinite(x)]
            line += (f"   {mean('v_pre'):5.2f}         {mean('v_min'):5.2f}        {np.mean(fin) if fin else np.nan:4.2f} / {max(fin) if fin else np.nan:4.2f},"
                     f" {sum(not np.isfinite(x) for x in rec)} never | {mean('tol'):4.2f}")
        else:
            line += " " * 74 + "|"
        line += f"              | {mean('lat'):5.2f}  {mean('roll'):5.1f}  {mean('pitch'):5.1f}"
        print(line)
print("PUSH_ABS_DONE")
