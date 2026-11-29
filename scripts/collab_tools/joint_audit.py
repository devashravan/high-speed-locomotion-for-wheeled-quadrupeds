"""Joint headroom audit (26 Nov, the team lead: "verify my claim that thighs are not used up to their potential; find other
under-used parts"). Runs the judge-style evaluator (measured leg curve, obs noise 1, line hold) at fixed forward
commands, then over the steady part (last 6 s) reports per joint (FL..RR x hip / thigh / calf / wheel):
  usage u = applied torque / limit in its direction at that speed (legs: judge's dyno curve, braking at the plateau;
    wheels: DC line 14 N m / 45 rad/s): mean, p90, share of ticks with u >= 0.95, share with u < 0.5;
  mechanical power: mean positive (driving) and negative (braking) W; driving power as a share of the motor's peak
    available power (legs ~ 210 W / 2:1 knee same, wheel 157 W at 22.5 rad/s), split stance / swing (wheel normal force
    > 10 N = stance);
  joint speed mean |w| and p95 |w| against the no-load speed; joint angle range; calf angle extremes (leg straightness:
    calf near 0 rad = straight knee).
Usage (Mars): joint_audit.py <out_dir> <cmd list e.g. 6.5,7.0> <label>=<jit> [...]"""
import concurrent.futures as cf
import json
import os
import subprocess
import sys

import numpy as np

OUT = os.path.abspath(sys.argv[1])
CMDS = [float(v) for v in sys.argv[2].split(",")]
POL = dict(a.split("=", 1) for a in sys.argv[3:])
RITH, PY = os.path.expanduser("~/claude_stab/rith"), os.path.expanduser("~/venvs/dhav/bin/python")
SEEDS = (0, 1)
LEGS, GROUPS = ("FL", "FR", "RL", "RR"), ("hip", "thigh", "calf", "wheel")
GEAR = np.array([1.0, 1.0, 2.0, 1.0] * 4)
WHEEL = np.array([False, False, False, True] * 4)


def run(lab, pol, v, s):
    out = os.path.join(OUT, f"{lab}_v{v}_s{s}")
    if not os.path.exists(os.path.join(out, "timeseries.npz")):
        cmd = [PY, "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--name", "ja", "--leg-curve", "measured",
               "--no-plot", "--seed", "0", "--noise-seed", str(s), "--obs-noise", "1", "--heading-hold", "line",
               "--cmd-vel", str(v), "0", "0", "--settle-s", "1", "--duration", "12", "--out", out]
        env = {**os.environ, "PYTHONPATH": RITH, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1",
               "XT_EVAL_WHEEL_LOG": "1"}
        subprocess.run(cmd, cwd=RITH, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return lab, v, out


def limits(w):
    """(lo, hi) [T, 16]."""
    wm = np.abs(w) * GEAR
    t = np.minimum(38.71, 53.34 - 0.9759 * wm - 0.04997 * wm * wm).clip(min=0.0)
    t = np.where(wm >= 24.33, 0.0, t)
    drive, brake = GEAR * t, 38.71 * GEAR
    hi_l = np.where(w >= 0, drive, brake)
    lo_l = np.where(w >= 0, -brake, -drive)
    wc = np.clip(w, -90, 90)
    hi_w = np.minimum(14.0 * (1 - wc / 45.0), 14.0)
    lo_w = np.maximum(14.0 * (-1 - wc / 45.0), -14.0)
    return np.where(WHEEL, lo_w, lo_l), np.where(WHEEL, hi_w, hi_l)


def peak_power(j):
    ws = np.linspace(0, 45 if WHEEL[j] else 24.33 / GEAR[j], 400)
    lo, hi = limits(np.tile(ws[:, None], (1, 16)))
    return float((hi[:, j] * ws).max())


PPEAK = np.array([peak_power(j) for j in range(16)])


def analyse(out):
    z = np.load(os.path.join(out, "timeseries.npz"))
    t = z["t"]
    keep = t >= t[-1] - 6.0
    w, tau, q = z["jvel"][keep], z["tau"][keep], z["jpos"][keep]
    fz = -z["wheel_force_w"][keep][:, :, 2]
    stance = np.repeat(fz > 10.0, 4, axis=1)                           # [T, 16]: leg's wheel loaded
    lo, hi = limits(w)
    u = np.where(tau >= 0, tau / np.maximum(hi, 1e-6), tau / np.minimum(lo, -1e-6))
    u = np.where((tau > 0) & (hi <= 0) | (tau < 0) & (lo >= 0), 2.0, u)
    p = tau * w
    res = {"vx": float(z["vx"][keep].mean()), "fell": bool(z["height"][keep].min() < 0.15)}
    rows = {}
    for j in range(16):
        name = f"{LEGS[j // 4]}_{GROUPS[j % 4]}"
        st, sw = stance[:, j], ~stance[:, j]
        pos = np.clip(p[:, j], 0, None)
        rows[name] = dict(
            u_mean=float(u[:, j].mean()), u_p90=float(np.percentile(u[:, j], 90)),
            over95=float((u[:, j] >= 0.95).mean()), under50=float((u[:, j] < 0.5).mean()),
            p_drive=float(pos.mean()), p_brake=float(np.clip(p[:, j], None, 0).mean()),
            p_drive_stance=float(pos[st].mean()) if st.any() else 0.0,
            p_drive_swing=float(pos[sw].mean()) if sw.any() else 0.0,
            p_drive_share_of_peak=float(pos.mean() / PPEAK[j]),
            stance_frac=float(st.mean()),
            w_mean=float(np.abs(w[:, j]).mean()), w_p95=float(np.percentile(np.abs(w[:, j]), 95)),
            q_min=float(q[:, j].min()), q_max=float(q[:, j].max()))
    res["joints"] = rows
    return res


os.makedirs(OUT, exist_ok=True)
with cf.ThreadPoolExecutor(8) as ex:
    done = [f.result() for f in [ex.submit(run, lab, pol, v, s) for lab, pol in POL.items() for v in CMDS for s in SEEDS]]
agg = {}
for lab, v, out in done:
    try:
        agg.setdefault((lab, v), []).append(analyse(out))
    except Exception as e:                                             # noqa: BLE001
        print("skip", out, e)
summary = {}
for (lab, v), rs in sorted(agg.items()):
    vx = np.mean([r["vx"] for r in rs])
    print(f"== {lab} cmd {v}: vx {vx:.2f} falls {sum(r['fell'] for r in rs)}")
    print("   joint     u_mean u_p90 >=95%  <50%  | drive W (stance / swing) brake W | drive/peak | |w| mean p95 | q min..max")
    summary[f"{lab}_{v}"] = {}
    for name in rs[0]["joints"]:
        m = {k: float(np.mean([r["joints"][name][k] for r in rs])) for k in rs[0]["joints"][name]}
        summary[f"{lab}_{v}"][name] = m
        print(f"   {name:9s} {m['u_mean']:5.2f} {m['u_p90']:5.2f} {100 * m['over95']:4.0f}% {100 * m['under50']:4.0f}%  | "
              f"{m['p_drive']:6.1f} ({m['p_drive_stance']:6.1f} / {m['p_drive_swing']:6.1f}) {m['p_brake']:7.1f} | "
              f"{100 * m['p_drive_share_of_peak']:5.1f} %   | {m['w_mean']:5.1f} {m['w_p95']:5.1f} | "
              f"{m['q_min']:+.2f}..{m['q_max']:+.2f}")
json.dump(summary, open(os.path.join(OUT, "summary.json"), "w"), indent=1)
print("peak available driving power per joint (W):", {f"{LEGS[j // 4]}_{GROUPS[j % 4]}": round(PPEAK[j]) for j in range(4)})
