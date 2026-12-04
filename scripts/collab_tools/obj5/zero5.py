"""Objective 5 (4 Dec), step 1: what the organiser's wheel change (actual max wheel speed 33-35 rad/s = higher wheel
joint damping, XT_WHEEL_W in scripts/eval_obj4.py) does to a FROZEN policy. No training.
Per W in {40 (unchanged), 35, 34, 33} x cell x seed: fall / self-contact / finish, dash time and peak, mean speed, the
worst same-side wheel gap, and how the wheels are used at speed (mean / peak wheel joint speed, share of time above W,
mean wheel torque and the share of time the wheel request is at its limit).
Cells: dash0, dash20 (100 m, command 7), brake 7 -> 0, 250 N push at top speed, turn (3, 0, 0.5), uneven 6 cm at 5 m/s,
blocks 10 cm, slope 15 / 25 deg (uphill speed 5-9 s), steady commands 2 / 3 / 4 / 5 (mean speed 4-8 s).
Env: Z5_PY, Z5_EV, Z5_JOBS. Usage: python zero5.py run label=pkg [...] seeds a-b [W list] | report label [...]"""
import glob, json, os, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np

PY = os.environ.get("Z5_PY", r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\.venv\Scripts\python.exe")
EV = os.environ.get("Z5_EV", r"D:\inter iit\rith-eval-local")
JOBS = int(os.environ.get("Z5_JOBS", "2"))
HERE = os.path.dirname(os.path.abspath(__file__))
DASH = ["--cmd-vel", "7", "0", "0", "--distance", "100", "--heading-hold", "line"]
CELLS = {"dash0": DASH + ["--latency-ms", "0"], "dash20": DASH + ["--latency-ms", "20"],
         "brake": ["--cmd-schedule", "0:7,0,0", "8:0,0,0", "--duration", "14"],
         "push": DASH + ["--latency-ms", "0", "--push-force", "250", "--push-dur", "0.1", "--push-side", "left", "--push-times", "9"],
         "turn": ["--cmd-vel", "3", "0", "0.5", "--duration", "10"],
         "uneven": ["--cmd-vel", "5", "0", "0", "--distance", "60", "--heading-hold", "line", "--terrain", "uneven", "--terrain-height", "0.06"],
         "blocks10": DASH + ["--latency-ms", "0", "--terrain", "blocks", "--terrain-height", "0.10"],
         "slope15": ["--cmd-vel", "7", "0", "0", "--duration", "10", "--heading-hold", "heading"],
         "slope25": ["--cmd-vel", "5", "0", "0", "--duration", "10", "--heading-hold", "heading"]}
CELLS.update({f"cmd{v}": ["--cmd-vel", str(v), "0", "0", "--duration", "8", "--heading-hold", "line"] for v in (2, 3, 4, 5, 6)})
CELL_ENV = {"slope15": {"XT_SLOPE_TILT": "15"}, "slope25": {"XT_SLOPE_TILT": "25"},
            "drift20": {"XT_LAT_TAU_MS": "100"}}
# 4 Dec (speed push step 1): drifting action delay 0-20 ms, redrawn with probability 1 - exp(-20/100) per action (held
# ~100 ms; objective 4's failure condition), command-7 dash
CELLS["drift20"] = DASH + ["--latency-ms", "0", "20"]
DEFAULT_CELLS = list(CELLS)       # the standard battery; the cells below run only when named in Z5_CELLS
# 4 Dec night: delay cells for the fold-condition sweep (training draws actuator lags 0-30 ms)
CELLS.update({f"dash{L}": DASH + ["--latency-ms", str(L)] for L in (10, 30)})
CELLS.update({f"push{L}": DASH + ["--latency-ms", str(L), "--push-force", "250", "--push-dur", "0.1", "--push-side", "left",
                                  "--push-times", "9"] for L in (20, 30)})
# 4 Dec: terrain-severity sweep at command 7 (does the distilled quiet-ground rule cap speed on mild vibration?)
CELLS.update({f"un{h}c7": ["--cmd-vel", "7", "0", "0", "--distance", "60", "--heading-hold", "line", "--terrain", "uneven",
                           "--terrain-height", f"0.0{h}"] for h in (2, 4, 6, 8)})
CELLS.update({"blk5c7": DASH + ["--latency-ms", "0", "--terrain", "blocks", "--terrain-height", "0.05"]})
# 4 Dec (Codex 254 pre-launch screen): 10 kg payload, centred / shifted, flat dash and 4 cm uneven at command 7
CELLS.update({"pl10": DASH + ["--latency-ms", "0", "--payload-kg", "10"],
              "pl10f": DASH + ["--latency-ms", "0", "--payload-kg", "10", "--com-shift", "0.04", "0", "0"],
              "pl10s": DASH + ["--latency-ms", "0", "--payload-kg", "10", "--com-shift", "0", "0.03", "0"],
              "pl10u4": ["--cmd-vel", "7", "0", "0", "--distance", "60", "--heading-hold", "line", "--terrain", "uneven",
                         "--terrain-height", "0.04", "--payload-kg", "10"]})
# 4 Dec (m35 teacher, mid commands): uneven 4 cm at commands 4 / 5 (60 m), blocks 5 cm at command 5 (100 m)
CELLS.update({f"un4c{c}": ["--cmd-vel", str(c), "0", "0", "--distance", "60", "--heading-hold", "line", "--terrain", "uneven",
                           "--terrain-height", "0.04"] for c in (4, 5)})
CELLS.update({"blk5c5": ["--cmd-vel", "5", "0", "0", "--distance", "100", "--heading-hold", "line", "--latency-ms", "0",
                         "--terrain", "blocks", "--terrain-height", "0.05"]})
# 4 Dec (team lead: 10 cm blocks mean speed ~3.5, never below 3): blocks 10 cm at commands 3 / 4 / 5 (100 m)
CELLS.update({f"blk10c{c}": ["--cmd-vel", str(c), "0", "0", "--distance", "100", "--heading-hold", "line", "--latency-ms", "0",
                             "--terrain", "blocks", "--terrain-height", "0.10"] for c in (3, 4, 5)})
WCOL = [3, 7, 11, 15]


def _run(job):
    lab, pkg, W, cell, seed = job
    out = os.path.join(HERE, "z5_runs", lab, f"w{W}_{cell}_s{seed}")
    res = os.path.join(out, "res.json")
    if os.path.exists(res):
        return json.load(open(res))
    cmd = [PY, "-W", "ignore", "scripts/eval_obj4.py", "--policy", os.path.join(pkg, "final.pt"), "--deploy-cfg",
           os.path.join(pkg, "deploy.yaml"), "--name", cell, "--seed", str(seed), "--noise-seed", str(seed), "--obs-noise", "1",
           "--leg-curve", "measured", "--no-plot", "--out", out] + CELLS[cell]
    e = {**os.environ, "PYTHONPATH": EV, "XT_LEG_BRAKE": "mirror", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1",
         **CELL_ENV.get(cell, {})}
    e.pop("XT_WHEEL_W", None)
    if W != 40:
        e["XT_WHEEL_W"] = str(W)
    r = subprocess.run(cmd, cwd=EV, env=e, capture_output=True, text=True, encoding="utf-8", errors="replace")
    f = glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True)
    mj = glob.glob(os.path.join(out, "**", "metrics.json"), recursive=True)
    if not f or not mj:
        return dict(W=W, cell=cell, seed=seed, err=(r.stderr or r.stdout)[-300:])
    with np.load(f[0]) as zz:
        z = {k: zz[k] for k in zz.files}
    m = json.load(open(mj[0]))["metrics"]; t = z["t"]
    moving = cell in ("dash0", "dash20", "push", "uneven", "blocks10", "dash10", "dash30", "push20", "push30",
                      "un2c7", "un4c7", "un6c7", "blk5c7", "pl10", "pl10f", "pl10s", "pl10u4", "un4c4", "un4c5", "blk5c5", "un8c7", "blk10c3", "blk10c4", "blk10c5", "drift20")
    d = dict(W=W, cell=cell, seed=seed, fell=bool(m.get("fell")), selfc=bool(m.get("self_collision")),
             done=bool(m.get("completed")) if moving else bool(t[-1] >= 7.5), gap=float(m.get("wheel_gap_min_mm", np.nan)),
             peak=float(m.get("speed_peak", np.nan)), time=float(m.get("dash_time_s") or np.nan),
             leg_sat=float(m.get("leg_sat_frac", np.nan)), wheel_sat=float(m.get("wheel_sat_frac", np.nan)))
    w = np.abs(z["jvel"][:, WCOL]); tw = z["tau"][:, WCOL] * np.sign(z["jvel"][:, WCOL] + 1e-9)
    if cell.startswith("dash"):
        k = z["vx"] > 0.8 * z["vx"].max()
        d["t20"] = float(t[np.argmax(z["px"] - z["px"][0] >= 20.0)] - t[np.argmax(z["vx"] > 0.3)]) if (z["px"] - z["px"][0]).max() >= 20 else float("nan")
    elif cell.startswith("slope"):
        k = (t >= 5.0) & (t <= 9.0)
        d["up"] = float(np.gradient(z["px"], t)[k].mean())
    elif cell.startswith("cmd"):
        k = (t >= 4.0) & (t <= 8.0)
        d["vmean"] = float(z["vx"][k].mean())
    else:
        k = t > 2.0
    if cell == "turn":
        d["wz"] = float(z["wz"][t > 5.0].mean())
    if cell == "brake":
        kb = t > 8.0
        d["stop_m"] = float(z["px"][kb][-1] - z["px"][kb][0])
    if k.any():
        d.update(w_mean=float(w[k].mean()), w_peak=float(w[k].max()), w_over=float((w[k] > W).mean()),
                 w_tau=float(tw[k].mean()), v_mean=float(z["vx"][k].mean()), power=float(z["power"][k].mean()))
    d["ok"] = (not d["fell"]) and (not d["selfc"]) and d["done"]
    json.dump(d, open(res, "w"))
    for x in os.listdir(out):
        if x != "res.json":
            p = os.path.join(out, x)
            shutil.rmtree(p, ignore_errors=True) if os.path.isdir(p) else os.remove(p)
    return d


def run(argv):
    pk = [a.split("=", 1) for a in argv if "=" in a]
    rest = [a for a in argv if "=" not in a]
    lo, hi = (int(v) for v in rest[0].split("-"))
    Ws = [int(v) for v in rest[1].split(",")] if len(rest) > 1 else [40, 35, 34, 33]
    cells = [c for c in os.environ.get("Z5_CELLS", ",".join(DEFAULT_CELLS)).split(",") if c]
    jobs = [(l, p, W, c, s) for l, p in pk for W in Ws for c in cells for s in range(lo, hi + 1)]
    with ThreadPoolExecutor(JOBS) as ex:
        runs = list(ex.map(_run, jobs))
    for l, p in pk:
        json.dump([r for j, r in zip(jobs, runs) if j[0] == l], open(os.path.join(HERE, f"zero5_{l}.json"), "w"))
    print("ZERO5_DONE errors", sum("err" in r for r in runs))


def report(labels):
    for l in labels:
        R = [r for r in json.load(open(os.path.join(HERE, f"zero5_{l}.json"))) if "err" not in r]
        Ws = sorted({r["W"] for r in R}, reverse=True)
        cells = [c for c in CELLS if any(r["cell"] == c for r in R)]
        mean = lambda xs: float(np.nanmean(xs)) if len(xs) else float("nan")
        print(f"== {l}: frozen policy under wheel limit W (rad/s); failures = fall / self-contact / not finished")
        print("failures   " + " ".join(f"{c:>8s}" for c in cells))
        for W in Ws:
            print(f"  W {W:2d}     " + " ".join(f"{sum(not r['ok'] for r in R if r['W'] == W and r['cell'] == c):3d}/{sum(1 for r in R if r['W'] == W and r['cell'] == c):<4d}" for c in cells))
        print("dash        peak0   time0   t20m0  | peak20  time20 | wheel mean / peak rad/s, share above W, mean wheel torque N.m, min gap mm")
        for W in Ws:
            a = [r for r in R if r["W"] == W and r["cell"] == "dash0"]; b = [r for r in R if r["W"] == W and r["cell"] == "dash20"]
            print(f"  W {W:2d}     {mean([r['peak'] for r in a]):.3f}  {mean([r['time'] for r in a]):.2f}  {mean([r.get('t20', np.nan) for r in a]):.2f}  | "
                  f"{mean([r['peak'] for r in b]):.3f}  {mean([r['time'] for r in b]):.2f} | {mean([r['w_mean'] for r in a]):.1f} / {mean([r['w_peak'] for r in a]):.1f}, "
                  f"{100 * mean([r['w_over'] for r in a]):.0f} %, {mean([r['w_tau'] for r in a]):+.2f}, {np.nanmin([r['gap'] for r in a + b]):.0f}")
        print("other       slope15 up  slope25 up | cmd2   cmd3   cmd4   cmd5  (mean speed) | turn wz | stop m")
        for W in Ws:
            g = lambda c, k: mean([r[k] for r in R if r["W"] == W and r["cell"] == c and k in r])
            print(f"  W {W:2d}     {g('slope15', 'up'):.2f}        {g('slope25', 'up'):.2f}       | " + "  ".join(f"{g(f'cmd{v}', 'vmean'):.2f}" for v in (2, 3, 4, 5))
                  + f"                | {g('turn', 'wz'):.2f}    | {g('brake', 'stop_m'):.1f}")


if __name__ == "__main__":
    run(sys.argv[2:]) if sys.argv[1] == "run" else report(sys.argv[2:])
