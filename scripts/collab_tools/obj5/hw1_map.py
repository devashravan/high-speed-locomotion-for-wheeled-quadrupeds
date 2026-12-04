"""Real-robot plan step 1 (4 Dec ~23:15): operating-point map of m36b @6997 at flat-ground commands 5.0-6.0.
Each run = 100 m dash from standing at a constant command, line hold, obs noise 1, measured leg curve, mirrored braking,
W damping, evaluator duty logging (requested torque >= 95 % of the limit, per joint). Per run:
  t100, peak, mean speed over the middle 50 m (25-75 m, from track progress vs time), slowest 10 m split there,
  max |lateral| offset, pitch p1..p99 and peak after the launch (>= 25 m), 50 Hz same-side wheel-gap minimum (gate),
  per-joint duty share over the dash and over the cruise (>= 25 m), falls / self-contacts.
Usage (Mars): python hw1_map.py <label> <commands e.g. 5,5.25,5.5,5.75,6> <W list 33,34,35> <lat list 0,20> <seeds 12> [jobs 18]
Writes obj5/hw1/<label>.jsonl (one line per run) and prints a table."""
import glob, json, os, subprocess, sys, tempfile
import multiprocessing as mp
import numpy as np
H = os.path.expanduser("~/claude_stab")
EV = os.path.join(H, "rith_slope")
PY = os.path.expanduser("~/venvs/dhav/bin/python")
PK = os.path.join(H, "ckpt", os.environ.get("HW_PKG", "pkg_m36b_6997"))
NM = ["FL_hip", "FL_thigh", "FL_knee", "FL_wheel", "FR_hip", "FR_thigh", "FR_knee", "FR_wheel",
      "RL_hip", "RL_thigh", "RL_knee", "RL_wheel", "RR_hip", "RR_thigh", "RR_knee", "RR_wheel"]
OUT = os.path.join(H, "obj5", "hw1")


def one(job):
    cmd_v, W, lat, seed = job
    d = tempfile.mkdtemp(prefix="hw1_", dir=os.path.join(OUT, "tmp"))
    env = dict(os.environ, XT_WHEEL_W=str(W), XT_LEG_BRAKE="mirror", XT_EVAL_DUTY="1", MUJOCO_GL="egl",
               OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1", PYTHONPATH=EV)
    env.pop("XT_G3", None)
    cmd = [PY, "-W", "ignore", "scripts/eval_obj4.py", "--policy", os.path.join(PK, "final.pt"), "--deploy-cfg",
           os.path.join(PK, "deploy.yaml"), "--name", "hw1", "--seed", str(seed), "--noise-seed", str(seed), "--obs-noise", "1",
           "--leg-curve", "measured", "--no-plot", "--out", d, "--cmd-vel", str(cmd_v), "0", "0", "--distance", "100",
           "--heading-hold", "line", "--latency-ms", str(lat)]
    r = {"cmd": cmd_v, "W": W, "lat": lat, "seed": seed}
    try:
        subprocess.run(cmd, cwd=EV, env=env, capture_output=True, text=True, timeout=1200)
        m = json.load(open(glob.glob(os.path.join(d, "**", "metrics.json"), recursive=True)[0]))
        mt = m["metrics"]
        ts = np.load(glob.glob(os.path.join(d, "**", "timeseries.npz"), recursive=True)[0])
        t, pr, vx, py, pitch = ts["t"], ts["progress"], ts["vx"], ts["py"], np.degrees(ts["pitch"])
        r.update(fell=bool(mt.get("fell")), done=bool(mt.get("completed")), t100=mt.get("dash_time_s"),
                 peak=float(mt.get("vx_peak") or np.nan), gap=float(mt.get("wheel_gap_min_mm") or np.nan),
                 selfc=len((m.get("contacts", {}) or {}).get("self_pairs", {}) or {}) > 0,
                 lat_max=float(np.max(np.abs(py - py[0]))))
        def t_at(x):
            i = np.searchsorted(pr, x)
            return float(t[i]) if i < len(t) else np.nan
        marks = [t_at(x) for x in (25, 35, 45, 55, 65, 75)]
        if np.all(np.isfinite(marks)):
            r["mid50"] = 50.0 / (marks[-1] - marks[0])
            r["split_min"] = float(min(10.0 / (b - a) for a, b in zip(marks[:-1], marks[1:])))
        cr = pr >= 25
        if cr.sum() > 10:
            r["pitch_p1"], r["pitch_p99"] = float(np.percentile(pitch[cr], 1)), float(np.percentile(pitch[cr], 99))
            r["pitch_absmax"] = float(np.max(np.abs(pitch[cr])))
        dz = glob.glob(os.path.join(d, "**", "duty.npz"), recursive=True)
        if dz:
            z = np.load(dz[0]); c95 = z["c95"].astype(float); dec = int(z["decimation"])
            n = min(len(c95), len(t)); t0 = float(t[np.argmax(ts["cmd_vx"] > 0.1)])
            mm = t[:n] >= t0; mc = cr[:n]
            r["duty"] = (c95[:n][mm].sum(0) / max(1, mm.sum() * dec)).round(4).tolist()
            r["duty_cruise"] = (c95[:n][mc].sum(0) / max(1, mc.sum() * dec)).round(4).tolist()
    except Exception as e:  # noqa: BLE001
        r["err"] = str(e)[:200]
    finally:
        subprocess.run(["rm", "-rf", d])
    return r


def main():
    lab = sys.argv[1]
    cmds = [float(v) for v in sys.argv[2].split(",")]
    Ws = [int(v) for v in sys.argv[3].split(",")]
    lats = [int(v) for v in sys.argv[4].split(",")]
    ns = int(sys.argv[5]); jobs = int(sys.argv[6]) if len(sys.argv) > 6 else 18
    os.makedirs(os.path.join(OUT, "tmp"), exist_ok=True)
    J = [(c, W, L, s) for c in cmds for W in Ws for L in lats for s in range(ns)]
    path = os.path.join(OUT, f"{lab}.jsonl")
    with mp.Pool(jobs) as p, open(path, "w") as f:
        for r in p.imap_unordered(one, J):
            f.write(json.dumps(r) + "\n"); f.flush()
    report(path)


def report(path):
    R = [json.loads(l) for l in open(path)]
    print(f"{'cmd':>5} {'W':>3} {'lat':>3} | n fail | peak  t100   mid50 split_min | lat_max | pitch p1/p99 absmax | gap min "
          f"| worst duty dash (joint) | worst duty cruise")
    for key in sorted({(r["cmd"], r["W"], r["lat"]) for r in R}):
        g = [r for r in R if (r["cmd"], r["W"], r["lat"]) == key and "err" not in r]
        if not g:
            continue
        fails = sum(1 for r in g if r["fell"] or r["selfc"] or not r["done"])
        f = lambda k: np.nanmean([r.get(k, np.nan) for r in g])
        D = np.array([r["duty"] for r in g if "duty" in r]); Dc = np.array([r["duty_cruise"] for r in g if "duty_cruise" in r])
        wd = D.mean(0) if len(D) else np.zeros(16); wc = Dc.mean(0) if len(Dc) else np.zeros(16)
        print(f"{key[0]:5.2f} {key[1]:3d} {key[2]:3d} | {len(g):2d} {fails:3d} | {f('peak'):.2f} {f('t100'):6.2f} {f('mid50'):6.2f}"
              f" {np.nanmin([r.get('split_min', np.nan) for r in g]):6.2f} | {np.nanmax([r['lat_max'] for r in g]):5.2f} |"
              f" {f('pitch_p1'):+5.1f}/{f('pitch_p99'):+5.1f} {np.nanmax([r.get('pitch_absmax', np.nan) for r in g]):5.1f} |"
              f" {np.nanmin([r['gap'] for r in g]):5.0f} | {100 * wd.max():4.0f} % ({NM[int(wd.argmax())]}) |"
              f" {100 * wc.max():4.0f} % ({NM[int(wc.argmax())]})")


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report(sys.argv[2])
    else:
        main()
