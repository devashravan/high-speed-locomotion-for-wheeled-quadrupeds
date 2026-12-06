"""Real-robot plan step 2 (4 Dec night): one-factor robustness sweep of m36b @6997 at the operating commands.
Evaluator copy ~/train_root/eval_hw (= eval_slope + XT_VSAG battery sag). Cells at command C (5.75 / 6.0), W 34:
  dash   100 m from standing, line hold
  push   dash + 250 N 0.1 s left push at 9 s
  brake  C for 8 s, then 0 (6 s more): must stop without falling
  un4    100 m on 4 cm uneven ground
Per run (hw1_map metrics): ok (no fall / self-contact / missed finish), mid-50 m mean, slowest 10 m split, peak, t100,
lateral max, pitch |max| (whole run), gap min (50 Hz gate), worst joint duty (dash and cruise).
Usage: HW_PKG=<folder with final.pt, deploy.yaml> python eval/scenario/hw2_sweep.py <label> <cmds 5.75,6> <seeds 12> [jobs 18] [factors a,b,...] [cells dash,push,...] [W 34]
Writes obj5/hw2/<label>.jsonl; 'report <file>' prints the table."""
import glob, hashlib, json, os, subprocess, sys, tempfile
import multiprocessing as mp
import numpy as np
EV = os.path.dirname(os.path.abspath(__file__))                         # eval/scenario
PY = sys.executable
PK = os.path.abspath(os.environ.get("HW_PKG", "."))                       # folder with final.pt + deploy.yaml
OUT = os.environ.get("HW_OUT", os.path.join(EV, "hw2"))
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
    # 5 Dec: xTerra config stub 23.7 N m leg limit (0.61 of 38.7); Pi ~6 ms + missed ticks
    "torque0.6": (["--torque-scale", "0.6"], {}), "torque0.7": (["--torque-scale", "0.7"], {}),
    "lat6": (["--latency-ms", "6"], {}),
    "tick2": (["--latency-ms", "6"], {"XT_TICKMISS_P": "0.02"}), "tick5": (["--latency-ms", "6"], {"XT_TICKMISS_P": "0.05"}),
    "tick10": (["--latency-ms", "6"], {"XT_TICKMISS_P": "0.10"}),
    # 5 Dec day 1 (plan 263): scripted events at a seed-dependent stride phase t0 = T + 0.021 x seed (12 seeds = 0.25 s);
    # 6 ms base path. jump = 6 -> 20 ms for 200 ms; miss1 / miss2 = one / two missed targets; T = 6 s (cruise),
    # 9 s for *push (push at 9 s), 8 s for *brk (command released at 8 s)
    "jump": (["--latency-ms", "6"], {"XT_LAT_SCRIPT": "6,20,{t0},0.2"}),
    "miss1": (["--latency-ms", "6"], {"XT_TICKMISS_AT": "{t0}"}),
    "miss2": (["--latency-ms", "6"], {"XT_TICKMISS_AT": "{t0}:2"}),
    "miss2push": (["--latency-ms", "6"], {"XT_TICKMISS_AT": "{t9}:2"}),
    "miss2brk": (["--latency-ms", "6"], {"XT_TICKMISS_AT": "{t8}:2"}),
    # motor above no-load: braking floor alpha (patch_overspeed.py), all leg joints or rear knees only
    "osf05": ([], {"XT_OVERSPEED": "0.5"}), "osf1": ([], {"XT_OVERSPEED": "1"}),
    "osf1rk": ([], {"XT_OVERSPEED": "1;RL_calf,RR_calf"}),
    "osf1lat6": (["--latency-ms", "6"], {"XT_OVERSPEED": "1"}),
    # gain cliff
    "kp1.05": (["--kp-scale", "1.05"], {}), "kp1.1": (["--kp-scale", "1.1"], {}), "kp1.15": (["--kp-scale", "1.15"], {}),
    "kp1.1kd0.8": (["--kp-scale", "1.1", "--kd-scale", "0.8"], {}), "kp1.2kd1.2": (["--kp-scale", "1.2", "--kd-scale", "1.2"], {}),
    # 5 Dec phase 1: IMU mounting tilt (roll, pitch deg) and attitude-filter lag (ms) (patch_imu.py); thumb-like ramp
    "imu_p2": ([], {"XT_IMU": "0,2,0"}), "imu_pm2": ([], {"XT_IMU": "0,-2,0"}), "imu_r2": ([], {"XT_IMU": "2,0,0"}),
    "imu_lp10": ([], {"XT_IMU": "0,0,10"}), "imu_lp20": ([], {"XT_IMU": "0,0,20"}),
    "imu_mix": (["--latency-ms", "6"], {"XT_IMU": "1.5,-1.5,10"}),
    "ramp1": (["--ramp-s", "1.0"], {}),
    # 5 Dec risk checks (patch_risks.py): leg joint friction / armature / damping; IMU tilt under acceleration (both
    # signs); policy loop rate 45.5 / 55.6 Hz vs 50 Hz, all at 1 ms physics (deploy copies made by risk_pkgs.sh)
    "jfric02": ([], {"XT_JOINT": "0.2,0,0"}), "jfric05": ([], {"XT_JOINT": "0.5,0.01,0.2"}),
    "imuacc_p": ([], {"XT_IMU_ACC": "1,0.5"}), "imuacc_m": ([], {"XT_IMU_ACC": "-1,0.5"}),
    "hz50s": (["--sim-timestep", "0.001", "--deploy-cfg", "{pk}/deploy_hz50.yaml"], {}),
    "hz45": (["--sim-timestep", "0.001", "--deploy-cfg", "{pk}/deploy_hz45.yaml"], {}),
    "hz55": (["--sim-timestep", "0.001", "--deploy-cfg", "{pk}/deploy_hz55.yaml"], {}),
    # 5 Dec gap list: 10 kg payload; field proxy = friction of dry / damp / wet grass (0.5 / 0.35 / 0.2), use with un4
    "pay10": (["--payload-kg", "10"], {}),
    "mu05": (["--friction", "0.5"], {}), "mu035": (["--friction", "0.35"], {}), "mu02": (["--friction", "0.2"], {}),
    # 5 Dec: teammate suite (hard constraints v1.3) m38-only failures, re-run as distributions: delay drifting 10-40 ms,
    # 5 % missed ticks, grip dropping 0.5 -> 0.2 half way down the dash
    "drift1040": (["--latency-ms", "10", "40"], {"XT_LAT_TAU_MS": "100"}),
    "drift630": (["--latency-ms", "6", "30"], {"XT_LAT_TAU_MS": "100"}),
    "mustep": (["--friction", "0.5", "--friction-strips", "50:400:0.2"], {}),
    # realistic bundle: 6 ms + 2 % misses + kp x1.1 + half braking floor (+ weaker motors)
    "real": (["--latency-ms", "6", "--kp-scale", "1.1"], {"XT_TICKMISS_P": "0.02", "XT_OVERSPEED": "0.5"}),
    "realsag": (["--latency-ms", "6", "--kp-scale", "1.1", "--torque-scale", "0.9"],
                {"XT_TICKMISS_P": "0.02", "XT_OVERSPEED": "0.5", "XT_VSAG": "0.9"}),
}


def cells(c):
    dash = ["--cmd-vel", str(c), "0", "0", "--distance", "100", "--heading-hold", "line"]
    return {"dash": dash,
            "push": dash + ["--push-force", "250", "--push-dur", "0.1", "--push-side", "left", "--push-times", "9"],
            "brake": ["--cmd-schedule", f"0:{c},0,0", "8:0,0,0", "--duration", "14", "--heading-hold", "line"],
            "un4": dash + ["--terrain", "uneven", "--terrain-height", "0.04"],
            # 5 Dec phase 1 joystick cells (duration-based: pass = no fall / self-contact)
            "yawhi": ["--cmd-schedule", f"0:{c},0,0", f"6:{c},0,0.5", f"9:{c},0,-0.5", f"12:{c},0,0", "--duration", "14",
                      "--heading-hold", "off"],
            "lathi": ["--cmd-schedule", f"0:{c},0,0", f"6:{c},0.4,0", f"9:{c},-0.4,0", f"12:{c},0,0", "--duration", "14",
                      "--heading-hold", "off"],
            "relaunch": ["--cmd-schedule", f"0:{c},0,0", "8:0,0,0", f"10:{c},0,0", "--duration", "18", "--heading-hold", "line"],
            # 5 Dec gap list: operator mistakes. rev = full reverse (-1 m/s) commanded at cruise, held 6 s (pass = no fall
            # / self-contact); over10 = 100 m dash with the stick past the 7.0 clip (command 10)
            "rev": ["--cmd-schedule", f"0:{c},0,0", "6:-1,0,0", "--duration", "12", "--heading-hold", "line"],
            "over10": ["--cmd-vel", "10", "0", "0", "--distance", "100", "--heading-hold", "line"]}


_HZ = {"deploy_hz45.yaml": (0.022, 22), "deploy_hz50.yaml": (0.02, 20), "deploy_hz55.yaml": (0.018, 18)}


def _loop_rate_cfg(path):
    """hz45 / hz50s / hz55 read <package>/deploy_hz<NN>.yaml: the package's deploy.yaml with the policy loop at
    45.5 / 50 / 55.6 Hz on 1 ms physics (policy_dt 0.022 / 0.020 / 0.018 s, decimation 22 / 20 / 18, sim_dt 0.001).
    When the package has no such file, write it next to the sweep output from the package's own deploy.yaml."""
    name = os.path.basename(path)
    if name not in _HZ or os.path.exists(path):
        return path
    dt, dec = _HZ[name]
    out = os.path.join(OUT, "tmp", hashlib.md5(PK.encode()).hexdigest()[:8] + "_" + name)
    if not os.path.exists(out):
        lines = []
        for ln in open(os.path.join(PK, "deploy.yaml")).read().splitlines():
            k = ln.split(":", 1)[0]
            if k == "policy_dt":
                ln = f"policy_dt: {dt}"
            elif k == "decimation":
                ln = f"decimation: {dec}"
            elif k == "sim_dt":
                ln = "sim_dt: 0.001"
            lines.append(ln)
        tmp = out + f".{os.getpid()}"
        open(tmp, "w").write("\n".join(lines) + "\n")
        os.replace(tmp, out)
    return out


def one(job):
    c, fac, cell, W, seed = job
    d = tempfile.mkdtemp(prefix="hw2_", dir=os.path.join(OUT, "tmp"))
    args, fenv = FACTORS[fac]
    args = [_loop_rate_cfg(a.replace("{pk}", PK)) if "{pk}" in a else a for a in args]
    fenv = dict(fenv); fenv.setdefault("XT_TICKMISS_SEED", str(seed)) if "XT_TICKMISS_P" in fenv else None
    ph = 0.021 * (seed % 12) + 0.0035 * ((seed // 12) % 6)   # seeds 0-11 unchanged; fresh seeds fill phases between
    fenv = {k: v.format(t0=f"{6.0 + ph:.3f}", t9=f"{9.0 + ph:.3f}", t8=f"{8.0 + ph:.3f}") for k, v in fenv.items()}
    env = dict(os.environ, XT_WHEEL_W=str(W), XT_LEG_BRAKE="mirror", XT_EVAL_DUTY="1", MUJOCO_GL="egl",
               OMP_NUM_THREADS="1", CUDA_VISIBLE_DEVICES="-1", PYTHONPATH=EV, **fenv)
    for k in ("XT_G3",):
        env.pop(k, None)
    cmd = [PY, "-W", "ignore", "eval_obj4.py", "--policy", os.path.join(PK, "final.pt"), "--deploy-cfg",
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
        moving = cell in ("dash", "push", "un4", "over10")
        r.update(fell=bool(mt.get("fell")), done=bool(mt.get("completed")) if moving else not bool(mt.get("fell")),
                 t100=mt.get("dash_time_s"), peak=float(mt.get("vx_peak") or np.nan),
                 gap=float(mt.get("wheel_gap_min_mm") or np.nan),
                 selfc=len((m.get("contacts", {}) or {}).get("self_pairs", {}) or {}) > 0,
                 lat_max=float(np.max(np.abs(py - py[0]))), pitch_absmax=float(np.max(np.abs(pitch))))
        if cell == "brake":
            r["v_end"] = float(np.mean(np.abs(vx[-25:])))
            # 5 Dec (design review 264): a real stop = planar speed < 0.25 m/s through the last 0.5 s, no sustained reversal
            vpl = np.hypot(vx, ts["vy"]) if "vy" in ts.files else np.abs(vx)
            on = ts["ref_vx"] > 0.1 if "ref_vx" in ts.files else ts["cmd_vx"] > 0.1
            i_rel = int(np.flatnonzero(on)[-1]) + 1 if on.any() else 0   # first tick after the command is released
            rel = np.arange(len(t)) >= i_rel
            rev = vx[rel] < -0.25
            run_rev = max((len(s) for s in "".join("1" if v else "0" for v in rev).split("0")), default=0)
            r["stop_ok"] = bool(np.all(vpl[-25:] < 0.25) and run_rev < 25)
        def t_at(x):                                            # first FORWARD crossing, interpolated (design review 264)
            i = int(np.argmax(pr >= x)) if np.any(pr >= x) else len(t)
            if i >= len(t):
                return np.nan
            if i == 0:
                return float(t[0])
            f = (x - pr[i - 1]) / max(pr[i] - pr[i - 1], 1e-9)
            return float(t[i - 1] + f * (t[i] - t[i - 1]))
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
        r["ok"] = (not r["fell"]) and (not r["selfc"]) and r["done"] and r.get("stop_ok", True)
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
    s0 = int(os.environ.get("HW_SEED0", "0"))                   # holdout: fresh seeds s0 .. s0 + ns - 1
    J = [(c, f, cl, W, s) for c in cmds for f in facs for cl in cls for W in Ws for s in range(s0, s0 + ns)]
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
            for cl in [x for x in cells(0) if any(r["cell"] == x for r in g)]:
                h = [r for r in g if r["cell"] == cl]
                if h:
                    row.append(f"{cl} {sum(not r['ok'] for r in h)}/{len(h)}")
            dsh = [r for r in g if r["cell"] == "dash" and "mid50" in r] or [r for r in g if "mid50" in r]
            sp = (f"mid50 {np.mean([r['mid50'] for r in dsh]):.2f} ({min(r['mid50'] for r in dsh):.2f}) split "
                  f"{min(r['split_min'] for r in dsh):.2f}") if dsh else "mid50 -"
            print(f"  {f:10s} | {' '.join(row):38s} | {sp:36s} | gap {min(r['gap'] for r in g):4.0f} | pitch "
                  f"{max(r['pitch_absmax'] for r in g):5.1f} | duty {100 * max(r.get('duty_max', 0) for r in g):3.0f} %")


if __name__ == "__main__":
    if sys.argv[1] == "report":
        report(sys.argv[2])
    else:
        main()
