"""Real-robot plan step 2 (4 Dec night): one-factor robustness sweep of m36b @6997 at the operating commands.
Evaluator copy ~/claude_stab/rith_hw (= rith_slope + XT_VSAG battery sag). Cells at command C (5.75 / 6.0), W 34:
  dash   100 m from standing, line hold
  push   dash + 250 N 0.1 s left push at 9 s
  brake  C for 8 s, then 0 (6 s more): must stop without falling
  un4    100 m on 4 cm uneven ground
Per run (hw1_map metrics): ok (no fall / self-contact / missed finish), mid-50 m mean, slowest 10 m split, peak, t100,
lateral max, pitch |max| (whole run), gap min (50 Hz gate), worst joint duty (dash and cruise).
Usage (Mars): python hw2_sweep.py <label> <cmds 5.75,6> <seeds 12> [jobs 18] [factors a,b,...] [cells dash,push,...] [W 34]
Writes obj5/hw2/<label>.jsonl; 'report <file>' prints the table."""
import glob, json, os, subprocess, sys, tempfile
import multiprocessing as mp
import numpy as np
H = os.path.expanduser("~/claude_stab")
EV = os.path.join(H, "rith_hw")
PY = os.path.expanduser("~/venvs/dhav/bin/python")
PK = os.path.join(H, "ckpt", os.environ.get("HW_PKG", "pkg_m36b_6997"))
OUT = os.path.join(H, "obj5", "hw2")
NM = ["FL_hip", "FL_thigh", "FL_knee", "FL_wheel", "FR_hip", "FR_thigh", "FR_knee", "FR_wheel",
      "RL_hip", "RL_thigh", "RL_knee", "RL_wheel", "RR_hip", "RR_thigh", "RR_knee", "RR_wheel"]
FACTORS = {
    "nominal": ([], {}),
    "fix20": (["--latency-ms", "20"], {}), "fix30": (["--latency-ms", "30"], {}), "fix40": (["--latency-ms", "40"], {}),
    "jit0-20": (["--latency-ms", "0", "20"], {}),
    "drift100": (["--latency-ms", "0", "20"], {"XT_LAT_TAU_MS": "100"}),
    "drift500": (["--latency-ms", "0", "20"], {"XT_LAT_TAU_MS": "500"}),
    "obslag20": ([], {"XT_OBS_LAG_FIX": "1"}), "obsjit": ([], {"XT_OBS_LAG_P": "0.5"}),
    "noise2": (["--obs-noise", "2"], {}), "encbias": (["--encoder-bias", "0.03"], {}),
    "torque0.8": (["--torque-scale", "0.8"], {}), "torque0.9": (["--torque-scale", "0.9"], {}),
    "vsag0.9": ([], {"XT_VSAG": "0.9"}), "vsag0.85": ([], {"XT_VSAG": "0.85"}),
    "weakbatt": (["--torque-scale", "0.8"], {"XT_VSAG": "0.85"}),
    "kp0.8": (["--kp-scale", "0.8"], {}), "kp1.2": (["--kp-scale", "1.2"], {}),
    "kd0.8": (["--kd-scale", "0.8"], {}), "kd1.2": (["--kd-scale", "1.2"], {}),
    "mu0.4": (["--friction", "0.4"], {}), "mu1.0": (["--friction", "1.0"], {}),
    "musplit": (["--friction-lanes", "0:3:0.4"], {}),
    "mass+15": (["--payload-kg", "3.4"], {}),
    "comx2": (["--com-shift", "0.02", "0", "0"], {}), "comy2": (["--com-shift", "0", "0.02", "0"], {}),
}


def cells(c):
    dash = ["--cmd-vel", str(c), "0", "0", "--distance", "100", "--heading-hold", "line"]
    return {"dash": dash,
            "push": dash + ["--push-force", "250", "--push-dur", "0.1", "--push-side", "left", "--push-times", "9"],
            "brake": ["--cmd-schedule", f"0:{c},0,0", "8:0,0,0", "--duration", "14", "--heading-hold", "line"],
            "un4": dash + ["--terrain", "uneven", "--terrain-height", "0.04"]}


def one(job):
    c, fac, cell, W, seed = job
    d = tempfile.mkdtemp(prefix="hw2_", dir=os.path.join(OUT, "tmp"))
    args, fenv = FACTORS[fac]
    env = dict(os.environ, XT_WHEEL_W=str(W), XT_LEG_BRAKE="mirror", XT_EVAL_DUTY="1", MUJOCO_GL="egl",
               OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1", PYTHONPATH=EV, **fenv)
    for k in ("XT_G3",):
        env.pop(k, None)
    cmd = [PY, "-W", "ignore", "scripts/eval_obj4.py", "--policy", os.path.join(PK, "final.pt"), "--deploy-cfg",
           os.path.join(PK, "deploy.yaml"), "--name", cell, "--seed", str(seed), "--noise-seed", str(seed), "--obs-noise", "1",
           "--leg-curve", "measured", "--no-plot", "--out", d] + cells(c)[cell] + args
    r = {"cmd": c, "fac": fac, "cell": cell, "W": W, "seed": seed}
    try:
        p = subprocess.run(cmd, cwd=EV, env=env, capture_output=True, text=True, timeout=1500)
        mjs = glob.glob(os.path.join(d, "**", "metrics.json"), recursive=True)
        if not mjs:
            r["err"] = (p.stderr or p.stdout)[-300:]
            return r
        m = json.load(open(mjs[0])); mt = m["metrics"]
        ts = np.load(glob.glob(os.path.join(d, "**", "timeseries.npz"), recursive=True)[0])
        t, pr, vx, py, pitch = ts["t"], ts["progress"], ts["vx"], ts["py"], np.degrees(ts["pitch"])
        moving = cell != "brake"
        r.update(fell=bool(mt.get("fell")), done=bool(mt.get("completed")) if moving else not bool(mt.get("fell")),
                 t100=mt.get("dash_time_s"), peak=float(mt.get("vx_peak") or np.nan),
                 gap=float(mt.get("wheel_gap_min_mm") or np.nan),
                 selfc=len((m.get("contacts", {}) or {}).get("self_pairs", {}) or {}) > 0,
                 lat_max=float(np.max(np.abs(py - py[0]))), pitch_absmax=float(np.max(np.abs(pitch))))
        if cell == "brake":
            r["v_end"] = float(np.mean(np.abs(vx[-25:])))
        def t_at(x):
            i = np.searchsorted(pr, x)
            return float(t[i]) if i < len(t) else np.nan
        marks = [t_at(x) for x in (25, 35, 45, 55, 65, 75)]
        if moving and np.all(np.isfinite(marks)):
            r["mid50"] = 50.0 / (marks[-1] - marks[0])
            r["split_min"] = float(min(10.0 / (b - a) for a, b in zip(marks[:-1], marks[1:])))
        dz = glob.glob(os.path.join(d, "**", "duty.npz"), recursive=True)
        if dz:
            z = np.load(dz[0]); c95 = z["c95"].astype(float); dec = int(z["decimation"])
            n = min(len(c95), len(t)); t0 = float(t[np.argmax(ts["cmd_vx"] > 0.1)])
            mm = t[:n] >= t0
            sh = c95[:n][mm].sum(0) / max(1, mm.sum() * dec)
            r["duty_max"], r["duty_joint"] = float(sh.max()), NM[int(sh.argmax())]
        r["ok"] = (not r["fell"]) and (not r["selfc"]) and r["done"]
    except Exception as e:  # noqa: BLE001
        r["err"] = str(e)[:200]
    finally:
        subprocess.run(["rm", "-rf", d])
    return r


def main():
    lab = sys.argv[1]
    cmds = [float(v) for v in sys.argv[2].split(",")]
    ns = int(sys.argv[3]); jobs = int(sys.argv[4]) if len(sys.argv) > 4 else 18
    facs = sys.argv[5].split(",") if len(sys.argv) > 5 and sys.argv[5] != "all" else list(FACTORS)
    cls = sys.argv[6].split(",") if len(sys.argv) > 6 else ["dash", "push", "brake", "un4"]
    Ws = [int(v) for v in sys.argv[7].split(",")] if len(sys.argv) > 7 else [34]
    os.makedirs(os.path.join(OUT, "tmp"), exist_ok=True)
    J = [(c, f, cl, W, s) for c in cmds for f in facs for cl in cls for W in Ws for s in range(ns)]
    path = os.path.join(OUT, f"{lab}.jsonl")
    with mp.Pool(jobs) as p, open(path, "w") as fo:
        for r in p.imap_unordered(one, J):
            fo.write(json.dumps(r) + "\n"); fo.flush()
    report(path)


def report(path):
    R = [json.loads(l) for l in open(path)]
    err = [r for r in R if "err" in r]
    R = [r for r in R if "err" not in r]
    print(f"{len(R)} runs, {len(err)} errors")
    for c in sorted({r["cmd"] for r in R}):
        print(f"\n== command {c}: failures / n per cell; dash mid-50 mean (min) and slowest split; worst gap; worst pitch;"
              f" worst duty")
        for f in FACTORS:
            g = [r for r in R if r["cmd"] == c and r["fac"] == f]
            if not g:
                continue
            row = []
            for cl in ("dash", "push", "brake", "un4"):
                h = [r for r in g if r["cell"] == cl]
                if h:
                    row.append(f"{cl} {sum(not r['ok'] for r in h)}/{len(h)}")
            dsh = [r for r in g if r["cell"] == "dash" and "mid50" in r]
            sp = (f"mid50 {np.mean([r['mid50'] for r in dsh]):.2f} ({min(r['mid50'] for r in dsh):.2f}) split "
                  f"{min(r['split_min'] for r in dsh):.2f}") if dsh else "mid50 -"
            print(f"  {f:10s} | {' '.join(row):38s} | {sp:36s} | gap {min(r['gap'] for r in g):4.0f} | pitch "
                  f"{max(r['pitch_absmax'] for r in g):5.1f} | duty {100 * max(r.get('duty_max', 0) for r in g):3.0f} %")


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report(sys.argv[2])
    else:
        main()
