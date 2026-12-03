"""Objective 2 baseline (3 Dec): erratic-movement measurement of a policy across its behaviours.
Evaluator (MuJoCo CPU), measured leg curve, flipped braking, sensor noise 1, 0 ms; seeds 0, 1.
Per run and joint group (hip / thigh / calf / wheel):
  rate   = mean |a_t - a_{t-1}| (policy action units; target = default + scale x a), p99 of the same
  flip   = share of steps where the action change reverses direction with |change| > 0.1 on both steps (chatter)
  hf     = share of the joint-velocity power above 10 Hz (policy runs at 50 Hz, Nyquist 25 Hz)
  tau99  = p99 of |torque| / joint limit
  astd   = std of the actions over the run, mean over joints (cf. the organiser's mean_action_std)
plus base jerk (p99 of |d accel / dt|, m/s^3, from vx, vy) and roll / pitch rate p99.
Worst moments: 0.5 s windows with the highest combined leg action change, with time and scenario.
Usage: python erratic.py <label> <pkg_dir>"""
import glob, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np

PY = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\.venv\Scripts\python.exe"
EV = r"D:\inter iit\rith-eval-local"
HERE = os.path.dirname(os.path.abspath(__file__))
lab, pkg = sys.argv[1], sys.argv[2]
SC = {  # name: (args, env extra)
    "stand": (["--cmd-vel", "0", "0", "0", "--duration", "8"], {}),
    "fwd1": (["--cmd-vel", "1", "0", "0", "--duration", "10"], {}),
    "fwd3": (["--cmd-vel", "3", "0", "0", "--duration", "10"], {}),
    "fwd5": (["--cmd-vel", "5", "0", "0", "--duration", "10"], {}),
    "dash7": (["--cmd-vel", "7", "0", "0", "--distance", "100", "--heading-hold", "line"], {}),
    "reverse": (["--cmd-vel", "-1", "0", "0", "--duration", "10"], {}),
    "side": (["--cmd-vel", "0", "0.5", "0", "--duration", "10"], {}),
    "yaw": (["--cmd-vel", "0", "0", "1", "--duration", "10"], {}),
    "turn3": (["--cmd-vel", "3", "0", "0.5", "--duration", "10"], {}),
    "brake": (["--cmd-schedule", "0:7,0,0", "8:0,0,0", "--duration", "14"], {}),
    "switch": (["--cmd-schedule", "0:3,0,0", "3:6,0,0", "6:2,0,0", "9:4,0,0.5", "12:0,0,0", "--duration", "15"], {}),
    "uneven": (["--cmd-vel", "5", "0", "0", "--distance", "60", "--heading-hold", "line", "--terrain", "uneven", "--terrain-height", "0.06"], {}),
    "slope15": (["--cmd-vel", "5", "0", "0", "--duration", "10", "--heading-hold", "heading"], {"XT_SLOPE_TILT": "15"}),
}
SEEDS = ("0", "1")
GROUPS = {"hip": [0, 4, 8, 12], "thigh": [1, 5, 9, 13], "calf": [2, 6, 10, 14], "wheel": [3, 7, 11, 15]}
LIM = np.array([40, 40, 80, 14] * 4, dtype=float)


def run(job):
    sc, s = job
    args, ex = SC[sc]
    out = os.path.join(HERE, "runs", lab, f"{sc}_s{s}")
    f = glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True)
    if not f:
        cmd = [PY, "-W", "ignore", "scripts/eval_scenario_dhav1w.py", "--policy", os.path.join(pkg, "final.pt"),
               "--deploy-cfg", os.path.join(pkg, "deploy.yaml"), "--name", sc, "--seed", s, "--noise-seed", s,
               "--obs-noise", "1", "--leg-curve", "measured", "--no-plot", "--out", out] + args
        env = {**os.environ, "PYTHONPATH": EV, "XT_LEG_BRAKE": "mirror", "OMP_NUM_THREADS": "2", **ex}
        r = subprocess.run(cmd, cwd=EV, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        f = glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True)
        if not f:
            return job, None, (r.stderr or r.stdout)[-300:]
    z = np.load(f[0]); t = z["t"]; dt = float(np.median(np.diff(t)))
    a = z["actions"]; da = np.diff(a, axis=0)
    m = {}
    for g, ix in GROUPS.items():
        d = np.abs(da[:, ix])
        big = (np.abs(da[1:, ix]) > 0.1) & (np.abs(da[:-1, ix]) > 0.1)
        flip = (np.sign(da[1:, ix]) != np.sign(da[:-1, ix])) & big
        v = z["jvel"][:, ix] - z["jvel"][:, ix].mean(0)
        P = np.abs(np.fft.rfft(v, axis=0)) ** 2; fr = np.fft.rfftfreq(v.shape[0], dt)
        hf = float(P[fr > 10].sum() / max(P[fr > 0.5].sum(), 1e-9))
        m[g] = dict(rate=float(d.mean()), rate99=float(np.percentile(d, 99)), flip=float(flip.mean()), hf=hf,
                    tau99=float(np.percentile(np.abs(z["tau"][:, ix]) / LIM[ix], 99)), astd=float(a[:, ix].std(0).mean()))
    acc = np.stack([np.gradient(z["vx"], t), np.gradient(z["vy"], t)], 1); jerk = np.linalg.norm(np.gradient(acc, t, axis=0), axis=1)
    rr = np.gradient(z["roll"], t); pr = np.gradient(z["pitch"], t)
    legs = np.abs(da[:, [i for g in ("hip", "thigh", "calf") for i in GROUPS[g]]]).sum(1)
    w = max(1, int(round(0.5 / dt)))
    roll = np.convolve(legs, np.ones(w) / w, mode="valid")
    k = int(np.argmax(roll))
    mj = json.load(open(glob.glob(os.path.join(out, "**", "metrics.json"), recursive=True)[0]))["metrics"]
    m.update(jerk99=float(np.percentile(jerk, 99)), rollrate99=float(np.degrees(np.percentile(np.abs(rr), 99))),
             pitchrate99=float(np.degrees(np.percentile(np.abs(pr), 99))), astd_all=float(a.std(0).mean()),
             worst_t=float(t[k + w // 2]), worst_val=float(roll[k]), median_val=float(np.median(roll)),
             fell=bool(mj.get("fell")), selfc=bool(mj.get("self_collision")), t_end=float(t[-1]))
    return job, m, ""


jobs = [(sc, s) for sc in SC for s in SEEDS]
with ThreadPoolExecutor(2) as ex:
    res = list(ex.map(run, jobs))
out = {f"{sc}_s{s}": m for (sc, s), m, e in res if m}
json.dump(out, open(os.path.join(HERE, f"erratic_{lab}.json"), "w"), indent=1)
for (sc, s), m, e in res:
    if m is None:
        print("ERR", sc, s, e)
print(f"== {lab}: mean of seeds 0 and 1")
print(f"{'scenario':9s} | {'action change mean / p99 (hip thigh calf wheel)':52s} | {'chatter flips %':24s} | {'>10 Hz vel power %':24s} | astd  jerk99 roll/pitch rate99 | worst 0.5 s (x median)")
for sc in SC:
    ms = [out.get(f"{sc}_s{s}") for s in SEEDS]
    ms = [x for x in ms if x]
    if not ms:
        continue
    g = lambda key, grp: np.mean([x[grp][key] for x in ms])
    rate = " ".join(f"{g('rate', k):.3f}/{g('rate99', k):.2f}" for k in GROUPS)
    flip = " ".join(f"{100 * g('flip', k):4.1f}" for k in GROUPS)
    hf = " ".join(f"{100 * g('hf', k):4.1f}" for k in GROUPS)
    worst = max(ms, key=lambda x: x["worst_val"] / max(x["median_val"], 1e-9))
    print(f"{sc:9s} | {rate:52s} | {flip:24s} | {hf:24s} | {np.mean([x['astd_all'] for x in ms]):.3f} {np.mean([x['jerk99'] for x in ms]):6.1f} "
          f"{np.mean([x['rollrate99'] for x in ms]):5.0f}/{np.mean([x['pitchrate99'] for x in ms]):3.0f} | t={worst['worst_t']:.2f} s x{worst['worst_val'] / max(worst['median_val'], 1e-9):.1f}"
          f"{'  FELL' if any(x['fell'] for x in ms) else ''}{'  SELF' if any(x['selfc'] for x in ms) else ''}")
