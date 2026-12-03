"""Objective 2, SSD step 2 (3 Dec): test panel for the smoothing rule (smooth.py around m17a).
Cells (measured leg curve, flipped braking, sensor noise 1, noise seed = seed):
  dash0   command 7, 100 m, line hold, 0 ms          -> score (smoothness), peak, 100 m time, launch dip
  dash20  same at 20 ms delay
  push    dash0 + 250 N side push for 0.1 s at t = 9 s (top speed)
  brake   7 m/s for 8 s, then 0 (14 s)
  uneven  command 5, 60 m, 6 cm uneven ground, line hold
  turn    command (3, 0, 0.5), 10 s
Smoothness = p99 over the last 4 s of the dash of |target change per 20 ms step| over the 12 leg joints (rad).
Each run is cached in obj2/sp_runs/<tag>/<cell>_s<seed>/res.json.
Env: SP_PY, SP_EV, SP_PARENT, SP_JOBS, SP_KEEP (0 = drop traces), SP_OMP."""
import glob, hashlib, json, os, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np
import yaml

PY = os.environ.get("SP_PY", r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\.venv\Scripts\python.exe")
EV = os.environ.get("SP_EV", r"D:\inter iit\rith-eval-local")
HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.environ.get("SP_PARENT", r"D:/inter iit/collab/sub_m15/m17a")
JOBS = int(os.environ.get("SP_JOBS", "2"))
KEEP = os.environ.get("SP_KEEP", "1") == "1"
ENV = {**os.environ, "PYTHONPATH": EV, "XT_LEG_BRAKE": "mirror", "CUDA_VISIBLE_DEVICES": "-1",
       "OMP_NUM_THREADS": os.environ.get("SP_OMP", "2")}
DASH = ["--cmd-vel", "7", "0", "0", "--distance", "100", "--heading-hold", "line"]
CELLS = {"dash0": DASH + ["--latency-ms", "0"],
         "dash20": DASH + ["--latency-ms", "20"],
         "push": DASH + ["--latency-ms", "0", "--push-force", "250", "--push-dur", "0.1", "--push-side", "left", "--push-times", "9"],
         "brake": ["--cmd-schedule", "0:7,0,0", "8:0,0,0", "--duration", "14"],
         "uneven": ["--cmd-vel", "5", "0", "0", "--distance", "60", "--heading-hold", "line", "--terrain", "uneven",
                    "--terrain-height", "0.06"],
         "turn": ["--cmd-vel", "3", "0", "0.5", "--duration", "10"],
         "slope15": ["--cmd-vel", "7", "0", "0", "--duration", "10", "--heading-hold", "heading"],
         "slope25": ["--cmd-vel", "5", "0", "0", "--duration", "10", "--heading-hold", "heading"]}
CELLS.update({"bars10": DASH + ["--latency-ms", "0", "--terrain", "bars", "--terrain-height", "0.10"],
              "mixed": DASH + ["--latency-ms", "0", "--terrain", "uneven", "bars", "blocks", "step"],
              "blocks10": DASH + ["--latency-ms", "0", "--terrain", "blocks", "--terrain-height", "0.10"]})
OBS_CELLS = ("bars10", "mixed", "blocks10")
PANEL_CELLS = ("dash0", "dash20", "push", "brake", "uneven", "turn", "slope15", "slope25")
CELL_ENV = {"slope15": {"XT_SLOPE_TILT": "15"}, "slope25": {"XT_SLOPE_TILT": "25"}}
PTAG = os.path.basename(os.path.normpath(PARENT))
KNOBS = ("alpha", "r_fc", "r_rc", "r_th", "e_ca", "e_th", "g", "jr", "jw")
OFF = dict(alpha=1.0, r_fc=1000.0, r_rc=1000.0, r_th=1000.0, e_ca=1000.0, e_th=1000.0, g=0.0, jr=1e6, jw=50.0)
LEG = [i for i in range(16) if i % 4 != 3]
SCALE = np.array([0.125, 0.25, 0.25, 5.0] * 4)
TC = [1, 2, 5, 6, 9, 10, 13, 14]
_dflt = yaml.safe_load(open(os.path.join(PARENT, "deploy.yaml")))["default_joint_pos"]
DEFAULT = np.array(_dflt if isinstance(_dflt, list) else list(_dflt.values()), dtype=float)


def package(th):
    """th None = the parent itself; else a dict of knobs (missing ones off). Returns (tag, package dir)."""
    if th is None:
        return PTAG, PARENT
    k = {**OFF, **th}
    spec = " ".join(f"{k[n]:g}" for n in KNOBS)
    tag = "s_" + hashlib.md5((PTAG + " " + spec).encode()).hexdigest()[:10]
    d = os.path.join(HERE, "sp_wr", tag)
    if not os.path.exists(os.path.join(d, "final.pt")):
        os.makedirs(d, exist_ok=True)
        r = subprocess.run([PY, "-W", "ignore", os.path.join(HERE, "smooth.py"), PARENT + "/final.pt",
                            os.path.join(d, "final.pt")] + spec.split(), capture_output=True, text=True)
        assert os.path.exists(os.path.join(d, "final.pt")), r.stderr[-400:]
        shutil.copy(os.path.join(PARENT, "deploy.yaml"), d)
        open(os.path.join(d, "spec.txt"), "w").write(spec)
    return tag, d


def _run(job):
    tag, pkg, cell, seed = job
    out = os.path.join(HERE, "sp_runs", tag, f"{cell}_s{seed}")
    res = os.path.join(out, "res.json")
    if os.path.exists(res):
        return json.load(open(res))
    cmd = [PY, "-W", "ignore", "scripts/eval_scenario_dhav1w.py", "--policy", os.path.join(pkg, "final.pt"),
           "--deploy-cfg", os.path.join(pkg, "deploy.yaml"), "--name", cell, "--seed", str(seed), "--noise-seed", str(seed),
           "--leg-curve", "measured", "--obs-noise", "1", "--no-plot", "--out", out] + CELLS[cell]
    r = subprocess.run(cmd, cwd=EV, env={**ENV, **CELL_ENV.get(cell, {})}, capture_output=True, text=True, encoding="utf-8", errors="replace")
    f = glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True)
    mj = glob.glob(os.path.join(out, "**", "metrics.json"), recursive=True)
    if not f or not mj:
        return dict(cell=cell, seed=seed, err=(r.stderr or r.stdout)[-300:])
    z = np.load(f[0]); me = json.load(open(mj[0]))["metrics"]; t = z["t"]; dt = float(np.median(np.diff(t)))
    tgt = DEFAULT + SCALE * z["actions"]
    dtg = np.abs(np.diff(tgt[:, LEG], axis=0))
    if cell.startswith("dash") or cell == "push" or cell in OBS_CELLS:
        w = t > t[-1] - 4.0
    elif cell == "brake":
        w = (t > 7.5) & (t < 11.0)
    elif cell.startswith("slope"):
        w = (t >= 5.0) & (t <= 9.0)
    else:
        w = t > 2.0
    w1 = w[1:]
    gap = np.abs(tgt[:, TC] - z["jpos"][:, TC])
    dtau = np.abs(np.diff(z["tau"][:, LEG], axis=0)) / dt
    d = dict(cell=cell, seed=seed, fell=bool(me.get("fell")), selfc=bool(me.get("self_collision")),
             clr=1000.0 * float(me["min_clearance_m"]) if me.get("min_clearance_m") is not None else 100.0,
             smooth=float(np.percentile(dtg[w1], 99)), smooth_all=float(np.percentile(dtg, 99)),
             smooth_calf=float(np.percentile(dtg[w1][:, [2, 5, 8, 11]], 99)),
             smooth_thigh=float(np.percentile(dtg[w1][:, [1, 4, 7, 10]], 99)),
             gap_calf=float(np.percentile(gap[w][:, [1, 3, 5, 7]], 99)), gap_thigh=float(np.percentile(gap[w][:, [0, 2, 4, 6]], 99)),
             dtau=float(np.percentile(dtau[w1], 99)), peak=float(me["speed_peak"]), t_end=float(t[-1]),
             dip=float(np.degrees(np.max(z["pitch"][t < 3.0]))), hmin=float(z["height"].min()))
    pr = np.degrees(np.abs(np.gradient(z["pitch"], t))); rr = np.degrees(np.abs(np.gradient(z["roll"], t)))
    d.update(pr50=float(np.percentile(pr, 50)), pr99=float(np.percentile(pr, 99)), rr99=float(np.percentile(rr, 99)))
    sc = z["self_contacts"] > 0
    if sc.any():
        t0 = float(t[sc][0]); k = (t > t0 - 0.4) & (t <= t0)
        d.update(sc_t=t0, sc_pr=float(pr[k].max()), sc_rr=float(rr[k].max()), sc_x=float(z["px"][sc][0]))
    if cell in ("dash0", "dash20", "push", "uneven") or cell in OBS_CELLS:
        d.update(reached=bool(me.get("completed")), time=float(me.get("dash_time_s") or np.nan),
                 held=float(me.get("speed_held", np.nan)))
    if cell == "push":
        d["push_lat"] = float(me.get("push_peak_lateral_m", np.nan))
        k = (t > 9.0) & (t < 11.0)
        d["push_vmin"] = float(z["vx"][k].min())
    if cell == "brake":
        k = t > 8.0
        d["stop_m"] = float(z["px"][k][-1] - z["px"][k][0])
        d["brake_pitch"] = float(np.degrees(np.abs(z["pitch"][k]).max()))
    if cell.startswith("slope"):
        d["up"] = float(np.gradient(z["px"], t)[w].mean())      # world +x = straight up the incline, 5-9 s
        d["done"] = bool(t[-1] >= 9.5)
    if cell == "turn":
        d["wz"] = float(z["wz"][t > 5.0].mean())
    d["ok"] = (not d["fell"]) and (not d["selfc"]) and d.get("reached", True) and d.get("done", True)
    json.dump(d, open(res, "w"))
    if not KEEP:
        for e in os.listdir(out):
            if e != "res.json":
                p = os.path.join(out, e)
                shutil.rmtree(p, ignore_errors=True) if os.path.isdir(p) else os.remove(p)
    return d


def evaluate(th, seeds=(0, 1), cells=tuple(CELLS)):
    tag, pkg = package(th)
    jobs = [(tag, pkg, c, s) for c in cells for s in seeds]
    with ThreadPoolExecutor(JOBS) as ex:
        runs = list(ex.map(_run, jobs))
    bad = [r for r in runs if "err" in r]
    if bad:
        return dict(tag=tag, err=bad[0]["err"])
    return dict(tag=tag, th=th, seeds=list(seeds), runs=runs)


if __name__ == "__main__":
    # step 2: the parent and the hand point (0.5 rad on calves) on seeds 0-2
    seeds = tuple(int(s) for s in (sys.argv[1] if len(sys.argv) > 1 else "0,1,2").split(","))
    pts = {"m17a": None, "hand": dict(r_fc=0.5, r_rc=0.5)}
    allr = {}
    for nm, th in pts.items():
        allr[nm] = evaluate(th, seeds)
    json.dump(allr, open(os.path.join(HERE, "spanel_step2.json"), "w"), indent=1)
    print("saved spanel_step2.json")
