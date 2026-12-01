"""Objective D step 1 (27 Nov, the team lead "lets work on D"; Codex 141): measurement only, no training.
Judge-style evaluator (rith/scripts/eval_scenario_dhav1w.py), measured leg law, obs noise 1, --seed 0, noise seeds 0-2
(floors: 0-11). Cases per policy, results in <out>/<label>/<case>__s<n>/ (the layout posture_audit.py reads):
  Y  yaw with forward motion   (vx, 0, wz): vx 0 / 0.5 / 1 / 2 / 4 / 6 / 7 x wz +-0.5, and (0, 0, +-1); 10 s, heading hold
                               off; default friction and friction 1.5
  S  matched straight runs     (vx, 0, 0), vx 0.5 ... 7, heading hold off, 10 s (to tell turning steps from the gait)
  L  lateral                   (0, +-0.2, 0), (0, +-0.5, 0), (3, +-0.3, 0), (5, +-0.3, 0); 10 s, heading hold off
  T  speed tracking            (c, 0, 0) from standing, c 1 ... 7, line hold, 12 s
  F  hard floors               100 m dash at the package maximum, 0 and 30 ms action delay, noise seeds 0-11
Y / S / L numbers over the last 6 s: achieved vx / vy / wz and the share of the command; per wheel FL FR RL RR the share
of time the wheel centre is > 15 mm above rolling height and the lift-offs per second that reach >= 30 mm ("steps");
scrub = mean sideways speed of a grounded wheel along its axle; largest |roll|; falls / self-contact / body-contact runs.
T: last 4 s mean vx, bias to the command, mean abs error; overshoot = largest vx of the run minus the command;
t90 = time from the command to 90 % of it. F: leaderboard peak (vx_peak) per seed, held speed, 100 m time, the run's
minimum same-side wheel-centre distance (FK, after the first second).
Usage (Mars ~/claude_stab): d1_meas.py <out_dir> <label>=<jit> [...]"""
import concurrent.futures as cf
import json
import os
import subprocess
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_argv, sys.argv = sys.argv, sys.argv[:1]
import yaw_gate as yg  # noqa: E402  (FK helpers; its own main is guarded)
sys.argv = _argv

OUT = os.path.abspath(sys.argv[1])
POL = dict(a.split("=", 1) for a in sys.argv[2:])
RITH, PY = yg.RITH, yg.PY
JOBS = int(os.environ.get("XT_JOBS", "16"))
COMMON = ["--leg-curve", "measured", "--no-plot", "--seed", "0", "--obs-noise", "1"]
VX = (0.0, 0.5, 1.0, 2.0, 4.0, 6.0, 7.0)
TRACK = (1.0, 2.0, 2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0)


def g(v):
    return f"{v:g}"


CASES = []                                    # (name, kind, command (vx, vy, wz), extra args, seeds)
for mu in (None, 1.5):
    tag = "" if mu is None else "_mu1.5"
    fr = [] if mu is None else ["--friction", "1.5"]
    for vx in VX:
        for wz in (0.5, -0.5):
            CASES.append((f"Y__vx{g(vx)}_wz{wz:+g}{tag}", "Y", (vx, 0.0, wz), fr, (0, 1, 2)))
    for wz in (1.0, -1.0):
        CASES.append((f"Y__vx0_wz{wz:+g}{tag}", "Y", (0.0, 0.0, wz), fr, (0, 1, 2)))
for vx in VX[1:]:
    CASES.append((f"S__vx{g(vx)}", "S", (vx, 0.0, 0.0), [], (0, 1, 2)))
for vx, vy in ((0.0, 0.2), (0.0, -0.2), (0.0, 0.5), (0.0, -0.5), (3.0, 0.3), (3.0, -0.3), (5.0, 0.3), (5.0, -0.3)):
    CASES.append((f"L__vx{g(vx)}_vy{vy:+g}", "L", (vx, vy, 0.0), [], (0, 1, 2)))
for c in TRACK:
    CASES.append((f"T__c{g(c)}", "T", (c, 0.0, 0.0), [], (0, 1, 2)))
for lat in (0, 30):
    # XT_D1_NSEED (28 Nov night): more dash seeds when rare events (delayed self-collisions) have to be ranked
    # XT_D1_SEED0 (30 Nov): first noise seed of the dashes, for a fresh bank next to an earlier one (default 0)
    _s0 = int(os.environ.get("XT_D1_SEED0", "0"))
    CASES.append((f"F__lat{lat}", "F", None, ["--latency-ms", str(lat)] if lat else [],
                  tuple(range(_s0, _s0 + int(os.environ.get("XT_D1_NSEED", "12"))))))
if os.environ.get("XT_D1_KINDS"):                  # e.g. "F" = only the 12-seed dashes (checkpoint picking)
    CASES = [c for c in CASES if c[1] in os.environ["XT_D1_KINDS"]]
HAVE = {c[1] for c in CASES}


def run(lab, pol, case, s):
    name, kind, cmd, extra, _ = case
    out = os.path.join(OUT, lab, f"{name}__s{s}")
    if not (os.path.exists(os.path.join(out, "metrics.json")) and os.path.exists(os.path.join(out, "timeseries.npz"))):
        a = [PY, "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--name", "d1", "--out", out, "--noise-seed", str(s)] + COMMON + extra
        if kind == "F":
            a += ["--cmd-vel", "max", "0", "0", "--distance", "100", "--heading-hold", "line"]
        elif kind == "T":
            a += ["--cmd-vel", g(cmd[0]), "0", "0", "--heading-hold", "line", "--duration", "12"]
        else:
            a += ["--cmd-vel"] + [g(c) for c in cmd] + ["--heading-hold", "off", "--duration", "10"]
        env = {**os.environ, "PYTHONPATH": RITH, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1",
               "PYTHONUTF8": "1"}
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out + ".log", "w") as lg:
            subprocess.run(a, cwd=RITH, env=env, stdout=lg, stderr=subprocess.STDOUT)
    return lab, case, s, out


def verdict(mt):
    return "fell" if mt.get("fell") else "self" if mt.get("self_collision") else "body" if mt.get("body_contact") else "ok"


def motion(out, cmd):
    mt = json.load(open(os.path.join(out, "metrics.json")))["metrics"]
    z = np.load(os.path.join(out, "timeseries.npz"))
    t = z["t"]
    w = t >= t[-1] - 6.0
    idx = np.nonzero(w)[0]
    pos, ax = yg.wheel_tracks(z, idx)
    dt = np.diff(t[idx])[:, None, None]
    vel = np.diff(pos, axis=0) / dt
    axh = ax[1:] / np.maximum(np.linalg.norm(ax[1:, :, :2], axis=-1, keepdims=True), 1e-6)
    side = np.abs((vel[..., :2] * axh[..., :2]).sum(-1))
    h = pos[..., 2] - yg.R_WHEEL
    lifted = h > yg.LIFT
    ground = ~lifted[1:]
    steps = np.zeros(4)
    for j in range(4):
        up = np.nonzero(np.diff(lifted[:, j].astype(int)) == 1)[0]
        dn = np.nonzero(np.diff(lifted[:, j].astype(int)) == -1)[0]
        for u in up:
            e = dn[dn > u]
            end = e[0] + 1 if e.size else len(h)
            steps[j] += float(h[u:end, j].max() >= yg.STEP_H)
    span = max(float(t[idx[-1]] - t[idx[0]]), 1e-6)
    return dict(vx=float(z["vx"][w].mean()), vy=float(z["vy"][w].mean()), wz=float(z["wz"][w].mean()),
                lift=lifted.mean(0), sps=steps / span,
                scrub=float(np.nanmean([side[:, j][ground[:, j]].mean() if ground[:, j].any() else np.nan for j in range(4)])),
                roll=float(np.degrees(np.abs(z["roll"][w])).max()), v=verdict(mt), short=bool(t[-1] - t[0] < 9.0))


def track(out, c):
    mt = json.load(open(os.path.join(out, "metrics.json")))["metrics"]
    z = np.load(os.path.join(out, "timeseries.npz"))
    t, vx = z["t"], z["vx"]
    cmd = z["cmd_vx"] if "cmd_vx" in z.files else np.full_like(vx, c)
    k0 = int(np.argmax(cmd > 0.1))
    w = t >= t[-1] - 4.0
    hit = np.nonzero(vx[k0:] >= 0.9 * c)[0]
    return dict(v=float(vx[w].mean()), bias=float(vx[w].mean() - c), mae=float(np.abs(vx[w] - c).mean()),
                over=float(vx[k0:].max() - c), t90=float(t[k0 + hit[0]] - t[k0]) if hit.size else float("nan"),
                sd=float(vx[w].std()), verdict=verdict(mt), short=bool(t[-1] - t[k0] < 11.0))


def floor(out):
    mt = json.load(open(os.path.join(out, "metrics.json")))["metrics"]
    z = np.load(os.path.join(out, "timeseries.npz"))
    t = z["t"]
    q = z["jpos"][t >= t[0] + 1.0][::2]
    gap = np.inf
    for row in q:
        yg.d.qpos[:] = yg.m.qpos0
        yg.d.qpos[yg.ADR] = row
        mujoco.mj_kinematics(yg.m, yg.d)
        x = [yg.d.xpos[b] for b in yg.WB]
        gap = min(gap, np.linalg.norm(x[0] - x[2]), np.linalg.norm(x[1] - x[3]))
    f = lambda k: float(mt[k]) if mt.get(k) is not None else float("nan")  # noqa: E731
    # 30 Nov: travelling speed over metres 25-100 (the evaluator's "held" is the best 0.5 s window's MINIMUM, the
    # peak is one instant), speed ripple there, and two landing numbers from the 50 Hz log: the 99th percentile of the
    # largest single tyre load and the share of samples with no ground force at all.
    cruise = ripple = load99 = air = float("nan")
    try:
        pr = z["progress"] if "progress" in z.files else z["px"] - z["px"][0]
        i25, i100 = int(np.argmax(pr >= 25.0)), int(np.argmax(pr >= 100.0))
        if pr.max() >= 100.0 and i100 > i25 > 0:
            t25 = t[i25 - 1] + (25.0 - pr[i25 - 1]) / max(pr[i25] - pr[i25 - 1], 1e-9) * (t[i25] - t[i25 - 1])
            t100 = t[i100 - 1] + (100.0 - pr[i100 - 1]) / max(pr[i100] - pr[i100 - 1], 1e-9) * (t[i100] - t[i100 - 1])
            cruise = 75.0 / (t100 - t25)
            ripple = float(z["vx"][i25:i100].std())
            if "grf_foot_max" in z.files:
                load99 = float(np.percentile(z["grf_foot_max"][i25:i100], 99))
                air = 100.0 * float((z["grf_total"][i25:i100] < 1.0).mean())
    except Exception:                                                # noqa: BLE001
        pass
    return dict(peak=f("vx_peak"), held=f("vx_held"), time=f("dash_time_s"), gap=1000 * float(gap), v=verdict(mt),
                done=bool(mt.get("completed")), cruise=cruise, ripple=ripple, load99=load99, air=air)


os.makedirs(OUT, exist_ok=True)
jobs = [(lab, pol, c, s) for c in CASES for s in c[4] for lab, pol in POL.items()]
with cf.ThreadPoolExecutor(JOBS) as ex:
    done = [f.result() for f in [ex.submit(run, *j) for j in jobs]]
res, miss = {}, 0
for lab, case, s, out in done:
    name, kind, cmd = case[0], case[1], case[2]
    try:
        r = floor(out) if kind == "F" else track(out, cmd[0]) if kind == "T" else motion(out, cmd)
    except Exception as e:                                           # noqa: BLE001
        miss += 1
        print("FAILED", lab, name, s, type(e).__name__, str(e)[:100])
        continue
    r["seed"] = s
    res.setdefault((name, lab), []).append(r)
print(f"runs {len(done)}, failed to read {miss}; policies {list(POL)}")
labs = list(POL)
mean = lambda rs, k: np.nanmean([x[k] for x in rs], axis=0)  # noqa: E731


def bad(rs):
    c = {k: sum(x[v] == k for x in rs) for v in ("v",) for k in ("fell", "self", "body")}
    return f"{c['fell']}/{c['self']}/{c['body']}"


if HAVE & set("YSL"):
    print("\n######## Y / S / L: turning, straight and lateral motion (last 6 s; mean of 3 noise seeds)")
    print("case                   label      |  cmd vx   vy    wz |  got vx    vy     wz | share % | lift % FL FR RL RR | steps/s FL  FR  RL  RR "
          "| scrub m/s | roll deg | fell/self/body of n")
for case in CASES:
    name, kind, cmd = case[0], case[1], case[2]
    if kind not in "YSL":
        continue
    for lab in labs:
        rs = res.get((name, lab))
        if not rs:
            continue
        ref, got = (cmd[2], mean(rs, "wz")) if cmd[2] else (cmd[1], mean(rs, "vy")) if cmd[1] else (cmd[0], mean(rs, "vx"))
        fx = f" fwd {100 * mean(rs, 'vx') / cmd[0]:3.0f}" if (cmd[0] and (cmd[1] or cmd[2])) else ""
        print(f"{name:22s} {lab:10s} | {cmd[0]:5.1f} {cmd[1]:+5.1f} {cmd[2]:+5.1f} | {mean(rs, 'vx'):+6.2f} {mean(rs, 'vy'):+6.2f} {mean(rs, 'wz'):+6.2f} "
              f"| {100 * got / ref:5.0f}{fx:8s} | {' '.join(f'{100 * v:3.0f}' for v in mean(rs, 'lift'))}    | "
              f"{' '.join(f'{v:4.2f}' for v in mean(rs, 'sps'))} | {mean(rs, 'scrub'):.3f}     | {max(x['roll'] for x in rs):5.1f}    | {bad(rs)} of {len(rs)}"
              + ("  (a run ended early)" if any(x["short"] for x in rs) else ""))
    print()

if "T" in HAVE:
    print("######## T: speed tracking from standing (last 4 s of 12; mean of 3 noise seeds; per-seed bias in brackets)")
    print("command | " + " | ".join(f"{lab:>10s}: got   bias    MAE   sd  overshoot  t90 s  per-seed bias        " for lab in labs))
for c in TRACK if "T" in HAVE else ():
    cells = []
    for lab in labs:
        rs = res.get((f"T__c{g(c)}", lab))
        if not rs:
            cells.append(" " * 60)
            continue
        ps = " ".join(f"{x['bias']:+.2f}" for x in sorted(rs, key=lambda x: x["seed"]))
        flag = "" if all(x["verdict"] == "ok" for x in rs) else " !" + ",".join(x["verdict"] for x in rs)
        cells.append(f"{'':10s}  {mean(rs, 'v'):5.2f} {mean(rs, 'bias'):+6.2f} {mean(rs, 'mae'):6.2f} {mean(rs, 'sd'):5.2f} "
                     f"{max(x['over'] for x in rs):+7.2f}  {mean(rs, 't90'):6.2f}  [{ps}]{flag}")
    print(f"  {c:4.1f}  | " + " | ".join(cells))

print("\n######## F: hard floors, 100 m dash at the package maximum, per noise seed")
for lat in (0, 30):
    for lab in labs:
        rs = sorted(res.get((f"F__lat{lat}", lab), []), key=lambda x: x["seed"])
        if not rs:
            continue
        pk = [x["peak"] for x in rs]
        print(f"delay {lat:2d} ms {lab:10s} | peak mean {np.nanmean(pk):.4f} min {np.nanmin(pk):.4f} max {np.nanmax(pk):.4f}; seeds >= 6.15: "
              f"{sum(p >= 6.15 for p in pk)}/{len(pk)} | held {mean(rs, 'held'):.3f} | 100 m {mean(rs, 'time'):.2f} s | wheel gap min "
              f"{min(x['gap'] for x in rs):.1f} mm (per seed {' '.join(f'{x['gap']:.0f}' for x in rs)}) | finished {sum(x['done'] for x in rs)}/{len(rs)}"
              f" | fell/self/body {bad(rs)}")
        print(f"             per-seed peak: {' '.join(f'{p:.3f}' for p in pk)}")
        print(f"cruise {lat:2d} ms {lab:10s} | 25-100 m {np.nanmean([x['cruise'] for x in rs]):.3f} m/s | ripple sd {np.nanmean([x['ripple'] for x in rs]):.3f}"
              f" | tyre load p99 {np.nanmean([x['load99'] for x in rs]):.0f} N | no ground force {np.nanmean([x['air'] for x in rs]):.1f} %")
print("D1_MEAS_DONE")
