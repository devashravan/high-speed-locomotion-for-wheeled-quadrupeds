"""Sim-to-real battery (plan 38): the 100 m dash at command 7 under changing delay and hardware mismatch.

m22's card names one open risk: a delay that jumps to ~20 ms mid-sprint and stays there 100-200 ms can make the
same-side wheels touch. Constant delays are in the gate; this battery covers the changing ones:
* jump: base 0 ms, a single window of 20 or 30 ms lasting 0.1 / 0.2 / 0.5 s, starting 2-8 s into the dash;
* drop: base 20 ms, a 0.2 s window at 0 ms;
* jitter: a new delay every action, uniform in [0, 20] or [10, 30] ms.
Hardware mismatch the gate does not cover, each at 0 and 20 ms:
* motor derating: all torque x0.85 / x0.7, legs only x0.8, wheels only x0.8;
* gains: damping x0.7 / x1.3; leg kp x0.9 combined with the rest in `combo`;
* sensors: noise x2 / x3, encoder bias +-0.03 / +-0.05 rad;
* ground: a 6 m patch at mu 0.3 from 40 m; random mu 0.3-1.0 every metre;
* combo: torque x0.85, kp x0.9, noise x2, bias 0.03, at 20 ms (the "everything a bit off" case);
* derated stop from 7 m/s and derated dash with 10 kg in a rear corner, at 20 ms;
* robot-model mismatch (`mm_*`, 2 seeds, 0 / 20 ms): wheel / leg joint damping, wheel / leg friction loss, armature,
  body and leg mass, wheel radius, no-load speed (battery sag), per-joint gain and torque spread, gyro bias,
  IMU mount tilt, sensor delay 5-20 ms, physics timestep 1 ms; stops from 7 m/s with the worst four;
* 250 N pushes on a leg (calf / thigh) at 3.5 and 7 m/s; a 30 s stand with noise x2 and a 10 kg corner payload.
Flip law, measured curve, training-level sensor noise unless stated, as in the gate. Resumable.

    python eval_critic/run_sim2real.py --policy runs/m22_5342/final.pt --label m22_5342 --jobs 28
    python eval_critic/run_sim2real.py --summary m22_5342 m15_3598 r14d_89
"""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
EVAL = HERE / "eval_critic_dhav1w.py"
OUT = REPO / "analysis" / "sim2real"
NOISE = ["--obs-noise", 1, "--encoder-bias", 0.015]
DASH = ["--cmd-vel", 7, 0, 0, "--distance", 100, "--heading-hold", "line"]
SETTLE = 1.0                                      # eval default --settle-s: jump times below are dash time + this
SEEDS = (0, 1, 2)


def cases():
    c = []

    def add(group, name, *args):
        c.append((group, name, [str(a) for a in args]))

    for s in SEEDS:
        add("base0", f"base0_s{s}", *DASH, "--latency-ms", 0, "--seed", s)
        add("base20", f"base20_s{s}", *DASH, "--latency-ms", 20, "--seed", s)
        for ms in (20, 30):
            for dur in (0.1, 0.2, 0.5):
                for at in (2, 4, 6, 8):
                    add(f"jump{ms}_{dur}", f"jump{ms}_d{dur}_t{at}_s{s}", *DASH, "--latency-ms", 0,
                        "--latency-jump", at + SETTLE, dur, ms, "--seed", s)
        for at in (2, 4, 6, 8):
            add("drop0_0.2", f"drop0_d0.2_t{at}_s{s}", *DASH, "--latency-ms", 20,
                "--latency-jump", at + SETTLE, 0.2, 0, "--seed", s)
        add("jit0_20", f"jit0_20_s{s}", *DASH, "--latency-ms", 0, 20, "--seed", s)
        add("jit10_30", f"jit10_30_s{s}", *DASH, "--latency-ms", 10, 30, "--seed", s)
        for ms in (0, 20):
            hw = {"torque0.85": ["--torque-scale", 0.85], "torque0.7": ["--torque-scale", 0.7],
                  "legtq0.8": ["--leg-torque-scale", 0.8], "whltq0.8": ["--wheel-torque-scale", 0.8],
                  "kd0.7": ["--kd-scale", 0.7], "kd1.3": ["--kd-scale", 1.3],
                  "noise2": ["--obs-noise", 2], "noise3": ["--obs-noise", 3],
                  "bias0.03": ["--encoder-bias", 0.03], "bias0.05": ["--encoder-bias", 0.05],
                  "patch0.3": ["--friction-strips", "40:46:0.3"], "murand": ["--friction-random", 0.3, 1.0, 1.0]}
            for k, extra in hw.items():
                add(f"{k}_lat{ms}", f"{k}_lat{ms}_s{s}", *DASH, "--latency-ms", ms, *extra, "--seed", s)
        add("combo_lat20", f"combo_lat20_s{s}", *DASH, "--latency-ms", 20, "--torque-scale", 0.85, "--kp-scale", 0.9,
            "--obs-noise", 2, "--encoder-bias", 0.03, "--seed", s)
        add("stop_tq0.85", f"stop_tq0.85_s{s}", "--cmd-schedule", "0:7,0,0", "8:0,0,0", "--duration", 13,
            "--heading-hold", "heading", "--latency-ms", 20, "--torque-scale", 0.85, "--seed", s)
        add("pl10_tq0.85", f"pl10_tq0.85_s{s}", *DASH, "--latency-ms", 20, "--torque-scale", 0.85,
            "--payload-kg", 10, "--com-shift", -0.07, 0.07, 0.14, "--seed", s)
    # robot-model mismatch (plan 38, part 2): passive joint losses, inertia, battery, motor spread, IMU, sensor delay
    mm = {"wdamp0.5": ["--joint-damping-scale", 1, 0.5], "wdamp2": ["--joint-damping-scale", 1, 2],
          "wdamp3": ["--joint-damping-scale", 1, 3], "ldamp3": ["--joint-damping-scale", 3, 1],
          "wfric0.5": ["--frictionloss-scale", 1, 0.5], "wfric2": ["--frictionloss-scale", 1, 2],
          "wfric4": ["--frictionloss-scale", 1, 4], "lfric2": ["--frictionloss-scale", 2, 1],
          "lfric4": ["--frictionloss-scale", 4, 1],
          "arm0.7": ["--armature-scale", 0.7], "arm1.5": ["--armature-scale", 1.5],
          "mass0.9": ["--mass-scale", 0.9], "mass1.1": ["--mass-scale", 1.1], "legmass1.2": ["--leg-mass-scale", 1.2],
          "rad0.95": ["--wheel-radius-scale", 0.95], "rad1.03": ["--wheel-radius-scale", 1.03],
          "vnl0.9": ["--motor-speed-scale", 0.9], "vnl0.8": ["--motor-speed-scale", 0.8],
          "gspread0.1": ["--gain-spread", 0.1], "gspread0.2": ["--gain-spread", 0.2],
          "tspread0.1": ["--torque-spread", 0.1], "tspread0.2": ["--torque-spread", 0.2],
          "gyro0.05": ["--gyro-bias", 0.05], "gyro0.1": ["--gyro-bias", 0.1],
          "tilt2": ["--imu-tilt-deg", 2, 2], "tilt4": ["--imu-tilt-deg", 4, -4],
          "olat5": ["--obs-latency-ms", 5], "olat10": ["--obs-latency-ms", 10], "olat20": ["--obs-latency-ms", 20],
          "dt1ms": ["--sim-timestep", 0.001]}
    for s in (0, 1):
        for ms in (0, 20):
            for k, extra in mm.items():
                add(f"mm_{k}_lat{ms}", f"mm_{k}_lat{ms}_s{s}", *DASH, "--latency-ms", ms, *extra, "--seed", s)
    # stop from 7 m/s with the losses that hurt most, at 20 ms
    for k in ("wdamp2", "wfric4", "vnl0.8", "olat10"):
        add(f"mm_stop_{k}", f"mm_stop_{k}", "--cmd-schedule", "0:7,0,0", "8:0,0,0", "--duration", 13,
            "--heading-hold", "heading", "--latency-ms", 20, *mm[k])
    # new wheel limit (organisers, 3 Dec): the wheel tops out at 33-35 rad/s instead of 40. Two ways to model it, both
    # giving that free-spin speed: wheel joint damping x3.159 / x2.454 (the team's constants-file change), or the wheel
    # no-load speed x0.8096 / x0.8632 at the MJCF damping (a weaker motor).
    plants = {"D33": ["--joint-damping-scale", 1, 3.159], "D35": ["--joint-damping-scale", 1, 2.454],
              "N33": ["--wheel-speed-scale", 0.8096], "N35": ["--wheel-speed-scale", 0.8632]}
    for pk, pa in plants.items():
        for ms in (0, 15, 20):
            for s in (0, 1):
                add(f"w_{pk}_dash_lat{ms}", f"w_{pk}_dash_lat{ms}_s{s}", *DASH, "--latency-ms", ms, *pa, "--seed", s)
        # plan 40: transition cells between the 0 ms and 15-20 ms regimes, plus 30 ms (separate prefix, so --groups w_
        # still selects exactly the original wheel cells)
        for ms in (5, 10, 30):
            for s in (0, 1):
                add(f"wt_{pk}_dash_lat{ms}", f"wt_{pk}_dash_lat{ms}_s{s}", *DASH, "--latency-ms", ms, *pa, "--seed", s)
        for v in (2, 3, 4, 5, 6):
            add(f"w_{pk}_track", f"w_{pk}_vx{v}", "--cmd-vel", v, 0, 0, "--duration", 12, "--latency-ms", 15, *pa)
        add(f"w_{pk}_stop", f"w_{pk}_stop7", "--cmd-schedule", "0:7,0,0", "8:0,0,0", "--duration", 13,
            "--heading-hold", "heading", "--latency-ms", 15, *pa)
        add(f"w_{pk}_payload", f"w_{pk}_stop5_10kg", "--cmd-schedule", "0:5,0,0", "8:0,0,0", "--duration", 13,
            "--heading-hold", "heading", "--payload-kg", 10, "--com-shift", 0.07, 0.07, 0.14, *pa)
        add(f"w_{pk}_payload", f"w_{pk}_turn4_10kg", "--cmd-vel", 4, 0, 1, "--duration", 10, "--payload-kg", 10,
            "--com-shift", -0.07, -0.07, 0.14, *pa)
        add(f"w_{pk}_slope", f"w_{pk}_slope20_v2", "--cmd-vel", 2, 0, 0, "--distance", 30, "--heading-hold", "line",
            "--terrain", "slope", "--slope-deg", 20, *pa)
        add(f"w_{pk}_push", f"w_{pk}_push_max", *DASH, "--push-force", 250, "--push-dur", 0.1, "--push-count", 3,
            "--push-side", "alternate", "--latency-ms", 15, *pa)
        add(f"w_{pk}_obst", f"w_{pk}_uneven8", *DASH, "--terrain", "uneven", "--terrain-height", 0.08, *pa)
        add(f"w_{pk}_lat", f"w_{pk}_vy0.5", "--cmd-vel", 0, 0.5, 0, "--duration", 10, *pa)
    # 250 N x 0.1 s on a leg instead of the trunk (29 Nov critique: training pushes the trunk only), and a long
    # stand with noisy sensors and a 10 kg corner payload (creep)
    for body in ("FL_calf_link", "RR_calf_link", "FR_thigh_link"):
        for v, d in ((3.5, 30), (7, 100)):
            for az in (90, 270):
                add("legpush", f"legpush_{body}_v{v}_az{az}", "--cmd-vel", v, 0, 0, "--distance", d,
                    "--heading-hold", "line", "--push-force", 250, "--push-dur", 0.1, "--push-body", body,
                    "--push-angle-deg", az, "--latency-ms", 15)
    add("stand_noisy", "stand_noise2_10kg", "--cmd-vel", 0, 0, 0, "--duration", 30, "--obs-noise", 2,
        "--payload-kg", 10, "--com-shift", 0.07, -0.07, 0.14)
    return c


def run_one(item):
    policy, label, group, name, args = item
    out = OUT / label / name
    if (out / "metrics.json").exists():
        return "skip"
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(EVAL), "--policy", str(policy), "--name", name, "--out", str(out),
           "--actuator-model", "measured", "--brake-flip", "--no-plot", *[str(a) for a in NOISE], *args]
    env = dict(os.environ, OMP_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    with open(out / "run.log", "w") as fh:
        fh.write(" ".join(cmd) + "\n")
        fh.flush()
        rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=REPO)
    if rc != 0 or not (out / "metrics.json").exists():   # scene files are shared: one retry covers a write race
        with open(out / "run.log", "a") as fh:
            rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=REPO)
    return "ok" if rc == 0 and (out / "metrics.json").exists() else "ERROR"


def summary(labels):
    import numpy as np
    groups = {}
    for g, n, _ in cases():
        groups.setdefault(g, []).append(n)
    print("per group: runs, falls, wheel-wheel contact runs, other self-contact runs, mean t100 of finished runs, "
          "min clearance [m]")
    for label in labels:
        print(f"== {label}")
        for g, names in groups.items():
            ms_ = []
            for nm in names:
                p = OUT / label / nm / "metrics.json"
                if p.exists():
                    d = json.loads(p.read_text())
                    ms_.append((d["metrics"], d.get("contacts", {}).get("self_pairs", {})))
            if not ms_:
                continue
            fell = sum(bool(m["fell"]) for m, _ in ms_)
            ww = sum(any("wheel_collision | R" in k for k in sp) for _, sp in ms_)
            so = sum(bool(m["self_collision"]) and not any("wheel_collision | R" in k for k in sp) for m, sp in ms_)
            ok = [m["dash_time_s"] for m, _ in ms_ if m["completed"] and not m["fell"] and m.get("dash_time_s") is not None]
            cl = min((m["min_clearance_m"] if m["min_clearance_m"] is not None else 1.0) for m, _ in ms_)
            hd = [m["vx_held"] for m, _ in ms_ if m["completed"] and not m["fell"] and m.get("vx_held") is not None]
            t = f"{np.mean(ok):.2f}" if ok else "  nan"
            h = f"{np.mean(hd):.2f}" if hd else " nan"
            pp = max(abs(m.get("pitch_peak_deg") or 0.0) for m, _ in ms_)
            print(f"  {g:<15} {len(ms_):>3}  fell {fell:>2}  ww {ww:>2}  self {so:>2}  t100 {t}  held {h}  "
                  f"clr {cl:+.3f}  pitch {pp:4.1f}" + (f"  creep {max(m.get('stand_creep_m') or 0.0 for m, _ in ms_):.3f}"
                                                       if g.startswith("stand") else ""))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy")
    ap.add_argument("--label")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--summary", nargs="+", default=None)
    ap.add_argument("--groups", default=None, help="comma-separated group-name prefixes to run (e.g. w_ for the wheel plants)")
    a = ap.parse_args()
    if a.summary:
        summary(a.summary)
        return
    policy = Path(a.policy).resolve()
    pre = tuple(a.groups.split(",")) if a.groups else ("",)
    todo = [(policy, a.label, g, n, args) for g, n, args in cases() if g.startswith(pre)]
    print(f"{a.label}: {len(todo)} runs", flush=True)
    res = {"ok": 0, "skip": 0, "ERROR": 0}
    with ThreadPoolExecutor(a.jobs) as ex:
        for item, r in zip(todo, ex.map(run_one, todo)):
            res[r] += 1
            if r == "ERROR":
                print("ERROR", item[3], flush=True)
    print("finished", res, flush=True)


if __name__ == "__main__":
    main()
