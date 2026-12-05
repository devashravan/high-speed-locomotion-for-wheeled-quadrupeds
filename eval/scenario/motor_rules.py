"""Motor rule (team lead, 4 Dec): every joint at >= 95 % of its signed torque limit for < 35 % of the 100 m dash, and the
wheels above 35 rad/s as rarely as possible. Physics-rate counts from eval_obj4.py with XT_EVAL_DUTY=1:
  a95 = APPLIED torque >= 95 % of the signed limit at that speed (the rule; it reproduces the published
        logs/eval/m36b/motor_rules_6997.txt and logs/eval/m38/motor_rules_7296.txt within 0.4 points),
  c95 = REQUESTED torque >= 95 % (reads higher: past no-load the limit is ~0), shown in brackets.
Dash: command 7, 100 m from standing, line hold, 0 ms delay, measured leg curve, mirror braking, obs noise 1.
Window: command step -> 100 m.
Usage (from the repository root, CPU):
  python eval/scenario/motor_rules.py run  <label>=<folder with final.pt, deploy.yaml> [...] [--W 35,34,33] [--seeds 1-3] [--jobs 9]
  python eval/scenario/motor_rules.py report <label> [...]
Runs go to eval/scenario/motor_rules/<label>/w<W>_s<seed>/."""
import glob, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np

EV = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(EV, "motor_rules")
TYPES = {"hip": "hip", "thigh": "thigh", "knee": "calf", "wheel": "wheel"}


def _opt(argv, name, default):
    if name in argv:
        i = argv.index(name); v = argv[i + 1]; del argv[i:i + 2]; return v
    return default


def _one(job):
    lab, pkg, W, s = job
    out = os.path.join(OUT, lab, f"w{W}_s{s}")
    if glob.glob(os.path.join(out, "**", "duty.npz"), recursive=True):
        return 0
    env = dict(os.environ, PYTHONPATH=EV, XT_EVAL_DUTY="1", XT_LEG_BRAKE="mirror", XT_WHEEL_W=str(W),
               CUDA_VISIBLE_DEVICES="-1", OMP_NUM_THREADS="1")
    cmd = [sys.executable, "-W", "ignore", "eval_obj4.py", "--policy", os.path.join(pkg, "final.pt"), "--deploy-cfg",
           os.path.join(pkg, "deploy.yaml"), "--name", "dash", "--seed", str(s), "--noise-seed", str(s), "--obs-noise", "1",
           "--leg-curve", "measured", "--no-plot", "--out", out, "--cmd-vel", "7", "0", "0", "--distance", "100",
           "--heading-hold", "line", "--latency-ms", "0"]
    return subprocess.run(cmd, cwd=EV, env=env, capture_output=True).returncode


def run(argv):
    Ws = [int(v) for v in _opt(argv, "--W", "35,34,33").split(",")]
    lo, hi = (int(v) for v in _opt(argv, "--seeds", "1-3").split("-"))
    jobs = int(_opt(argv, "--jobs", "9"))
    pk = [a.split("=", 1) for a in argv]
    todo = [(l, os.path.abspath(p), W, s) for l, p in pk for W in Ws for s in range(lo, hi + 1)]
    with ThreadPoolExecutor(jobs) as ex:
        rc = list(ex.map(_one, todo))
    print("MOTOR_RULES_DONE errors", sum(r != 0 for r in rc))
    report([l for l, _ in pk])


def _row(d, W):
    dz = glob.glob(os.path.join(d, "**", "duty.npz"), recursive=True)
    ts = glob.glob(os.path.join(d, "**", "timeseries.npz"), recursive=True)
    mj = glob.glob(os.path.join(d, "**", "metrics.json"), recursive=True)
    if not (dz and ts and mj):
        return None
    z, t, met = np.load(dz[0]), np.load(ts[0]), json.load(open(mj[0]))["metrics"]
    if "a95" not in z.files:
        raise SystemExit(f"{dz[0]}: no a95 counts (evaluator older than this script)")
    dec = int(z["decimation"]); names = [str(n) for n in z["names"]]
    x = t["px"] - t["px"][0]
    i0 = int(np.argmax(t["cmd_vx"] > 0.1)); i1 = int(np.argmax(x >= 100)) if x.max() >= 100 else len(x)
    r = {"time": met.get("dash_time_s"), "peak": met.get("speed_peak")}
    for key in ("a95", "c95"):
        c = z[key].astype(float); n = min(len(c), i1)
        share = c[i0:n].sum(0) / ((n - i0) * dec)
        for k, sub in TYPES.items():
            idx = [i for i, nm in enumerate(names) if sub in nm]
            j = idx[int(np.argmax(share[idx]))]
            r[f"{key}_{k}"], r[f"{key}_{k}_j"] = 100 * share[j], names[j]
    v = np.abs(t["jvel"][i0:i1][:, [3, 7, 11, 15]]).max(1)
    r["w35"], r["wW"] = 100 * float((v > 35).mean()), 100 * float((v > W).mean())
    return r


def report(labels):
    for W in (34, 33, 35):
        rows = [(l, s, _row(os.path.join(OUT, l, f"w{W}_s{s}"), W)) for l in labels for s in range(0, 100)
                if os.path.isdir(os.path.join(OUT, l, f"w{W}_s{s}"))]
        rows = [x for x in rows if x[2]]
        if not rows:
            continue
        print(f"== W {W}, 0 ms, dash window (command step -> 100 m), physics rate: worst joint's share of time at >= 95 % of "
              f"its signed limit, applied torque (rule < 35 %) [requested torque]; wheel speed above 35 / above W")
        for l, s, r in rows:
            ok = "PASS" if max(r[f"a95_{k}"] for k in TYPES) < 35 else "FAIL"
            print(f"  {l} s{s}: hip {r['a95_hip']:4.1f} % thigh {r['a95_thigh']:4.1f} % knee {r['a95_knee']:4.1f} % "
                  f"({r['a95_knee_j']}) wheel {r['a95_wheel']:4.1f} % -> {ok} [knee {r['c95_knee']:4.1f} %] | any wheel > 35 rad/s "
                  f"{r['w35']:4.1f} % of the time, > W {r['wW']:4.1f} % | 100 m {r['time']:.2f} s, peak {r['peak']:.2f}")


if __name__ == "__main__":
    a = sys.argv[1:]
    run(a[1:]) if a and a[0] == "run" else report(a[1:]) if a and a[0] == "report" else print(__doc__)
