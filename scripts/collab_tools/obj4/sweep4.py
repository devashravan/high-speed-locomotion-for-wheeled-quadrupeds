"""Objective 4 step 2 (autopilot 3 Dec): one-factor sim-to-real sensitivity sweep on a policy (Xie / Tan method).
Each factor alone, against the nominal (0 ms, measured leg curve, flipped braking, sensor noise 1), on gated cells
(bars / step / mixed excluded by the team lead's rule): 100 m dash at max (7), turn (3, 0, 0.5) 10 s, braking 7 -> 0,
250 N side push at top speed, uneven 4 / 8 cm and blocks 10 cm at max. Noise seed = course seed = seed.
Per run: ok (no fall / self-contact / missed finish), smallest same-side wheel gap (mm), peak, 100 m time.
Env: S4_PY, S4_EV (evaluator tree with scripts/eval_obj4.py), S4_JOBS, S4_KEEP.
Usage: python sweep4.py run <label=pkg> [seeds a-b] | report <label> [seeds a-b]"""
import glob, json, os, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np

PY = os.environ.get("S4_PY", r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\.venv\Scripts\python.exe")
EV = os.environ.get("S4_EV", r"D:\inter iit\rith-eval-local")
JOBS = int(os.environ.get("S4_JOBS", "2"))
KEEP = os.environ.get("S4_KEEP", "1") == "1"
HERE = os.path.dirname(os.path.abspath(__file__))
DASH = ["--cmd-vel", "7", "0", "0", "--distance", "100", "--heading-hold", "line"]
CELLS = {"dash": DASH, "turn": ["--cmd-vel", "3", "0", "0.5", "--duration", "10"],
         "brake": ["--cmd-schedule", "0:7,0,0", "8:0,0,0", "--duration", "14"],
         "push": DASH + ["--push-force", "250", "--push-dur", "0.1", "--push-side", "left", "--push-times", "9"],
         "uneven4": DASH + ["--terrain", "uneven", "--terrain-height", "0.04"],
         "uneven8": DASH + ["--terrain", "uneven", "--terrain-height", "0.08"],
         "blocks10": DASH + ["--terrain", "blocks", "--terrain-height", "0.10"]}
# factor: (extra evaluator args, extra env)
FACTORS = {"nominal": ([], {}),
           "jit0-10": (["--latency-ms", "0", "10"], {}), "jit0-20": (["--latency-ms", "0", "20"], {}),
           "jit0-30": (["--latency-ms", "0", "30"], {}),
           "cjit100": (["--latency-ms", "0", "20"], {"XT_LAT_TAU_MS": "100"}),
           "cjit500": (["--latency-ms", "0", "20"], {"XT_LAT_TAU_MS": "500"}),
           "fix20": (["--latency-ms", "20"], {}),
           "obslag20": ([], {"XT_OBS_LAG_FIX": "1"}), "obsjit": ([], {"XT_OBS_LAG_P": "0.5"}),
           "torque0.8": (["--torque-scale", "0.8"], {}), "torque0.9": (["--torque-scale", "0.9"], {}),
           "torque1.1": (["--torque-scale", "1.1"], {}),
           "kp0.8": (["--kp-scale", "0.8"], {}), "kp1.2": (["--kp-scale", "1.2"], {}),
           "kd0.8": (["--kd-scale", "0.8"], {}), "kd1.2": (["--kd-scale", "1.2"], {}),
           "encbias2": (["--encoder-bias", "0.03"], {})}


def _run(job):
    lab, pkg, fac, cell, seed = job
    out = os.path.join(HERE, "s4_runs", lab, f"{fac}_{cell}_s{seed}")
    res = os.path.join(out, "res.json")
    if os.path.exists(res):
        return json.load(open(res))
    args, env = FACTORS[fac]
    cmd = [PY, "-W", "ignore", "scripts/eval_obj4.py", "--policy", os.path.join(pkg, "final.pt"), "--deploy-cfg",
           os.path.join(pkg, "deploy.yaml"), "--name", cell, "--seed", str(seed), "--noise-seed", str(seed), "--obs-noise", "1",
           "--leg-curve", "measured", "--no-plot", "--out", out] + ([] if os.environ.get("S4_TS", "0") == "1" else ["--no-timeseries"]) + CELLS[cell] + args
    e = {**os.environ, "PYTHONPATH": EV, "XT_LEG_BRAKE": "mirror", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1", **env}
    r = subprocess.run(cmd, cwd=EV, env=e, capture_output=True, text=True, encoding="utf-8", errors="replace")
    mj = glob.glob(os.path.join(out, "**", "metrics.json"), recursive=True)
    if not mj:
        return dict(fac=fac, cell=cell, seed=seed, err=(r.stderr or r.stdout)[-300:])
    m = json.load(open(mj[0]))["metrics"]
    moving = cell != "turn" and cell != "brake"
    d = dict(fac=fac, cell=cell, seed=seed, fell=bool(m.get("fell")), selfc=bool(m.get("self_collision")),
             done=bool(m.get("completed")) if moving else True, gap=float(m.get("wheel_gap_min_mm", np.nan)),
             peak=float(m.get("speed_peak", np.nan)), time=float(m.get("dash_time_s") or np.nan), wz=float(m.get("wz_mean", np.nan)))
    d["ok"] = (not d["fell"]) and (not d["selfc"]) and d["done"]
    json.dump(d, open(res, "w"))
    if not KEEP:
        for x in os.listdir(out):
            if x != "res.json":
                pth = os.path.join(out, x)
                shutil.rmtree(pth, ignore_errors=True) if os.path.isdir(pth) else os.remove(pth)
    return d


def seeds_of(a):
    lo, hi = (int(v) for v in a.split("-"))
    return range(lo, hi + 1)


def run(lab, pkg, seeds):
    facs = [f for f in os.environ.get("S4_FACTORS", ",".join(FACTORS)).split(",") if f]
    jobs = [(lab, pkg, f, c, s) for f in facs for c in CELLS for s in seeds]
    with ThreadPoolExecutor(JOBS) as ex:
        R = list(ex.map(_run, jobs))
    json.dump(R, open(os.path.join(HERE, f"sweep4_{lab}.json"), "w"))
    print("SWEEP4_DONE errors", sum("err" in r for r in R), flush=True)


def report(lab):
    R = [r for r in json.load(open(os.path.join(HERE, f"sweep4_{lab}.json"))) if "err" not in r]
    print(f"== {lab}: failures (fall / self-contact / missed finish) per cell, worst same-side wheel gap (mm), dash peak / time")
    print(f"{'factor':10s} " + " ".join(f"{c:>9s}" for c in CELLS) + " | min gap | dash peak  time")
    for f in FACTORS:
        rr = [r for r in R if r["fac"] == f]
        if not rr:
            continue
        line = f"{f:10s} "
        for c in CELLS:
            x = [r for r in rr if r["cell"] == c]
            line += f" {sum(not r['ok'] for r in x):3d}/{len(x):<4d}"
        dd = [r for r in rr if r["cell"] == "dash"]
        line += f" | {min(r['gap'] for r in rr):6.0f}  | {np.mean([r['peak'] for r in dd]):.3f} {np.nanmean([r['time'] for r in dd]):6.2f}"
        print(line)


if __name__ == "__main__":
    if sys.argv[1] == "run":
        lab, pkg = sys.argv[2].split("=", 1)
        run(lab, pkg, seeds_of(sys.argv[3] if len(sys.argv) > 3 else "0-11"))
    else:
        report(sys.argv[2])
