"""Limit-finding battery on the organisers' 33-35 rad/s wheel (4 Dec 2026, m36b evaluation).

The other batteries check fixed scenarios. This one sweeps one axis at a time until the policy breaks, then draws
random "plausible hardware" robots (Monte Carlo) to see which mismatches cost the most speed together. Every run is on a
33-35 rad/s wheel plant, with the measured leg curve, the flip braking law and training-level sensor noise (as in
run_sim2real.py).

Wheel plants (as run_sim2real.py): D33 = wheel joint damping x3.159 (free spin 33 rad/s, the team's constants-file
change); N35 = wheel no-load speed x0.8632 (free spin 35 rad/s, a weaker motor). The sweeps bracket the band with these
two; the W sweep and the Monte Carlo draw W itself.

Sweeps (2 seeds, both plants, actuator delay 0 and 20 ms unless stated):
  lat      actuator delay 0-50 ms                      olat     sensor delay 0-30 ms
  legtq    leg torque limit x0.9-0.5                   vnl      no-load speed of every motor x0.95-0.7 (battery sag)
  wheelW   wheel free spin 28-38 rad/s (N model)       kp / kd  leg gains x0.6-1.4 / x0.5-1.6
  mu       ground and wheel friction 0.2-1.0           pl       payload 2.5-12.5 kg on a rear trunk corner
  noise / bias / gyro / tilt     sensor errors         soft / roll   soft ground, rolling resistance
  spread   per-joint gain and torque spread            cmd      commanded speed 5-8 m/s
  uneven / blocks / step / slope   terrain at 15 ms   push      150-450 N trunk pushes at 3.5 and 7 m/s
  turn / rand / stop / side        manoeuvres at 0 and 20 ms
  mc       120 random robots (fixed draws, so policies are paired), dash at command 7

Only the baseline cells keep timeseries.npz (disk quota); the rest write metrics.json only.

    python eval_critic/run_limits.py --policy runs/m36b_6997/model_6997_jit.pt --label m36b_6997 --jobs 16
    python eval_critic/run_limits.py --summary m36b_6997 d1b_199
"""
import argparse
import json
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
EVAL = HERE / "eval_critic_dhav1w.py"
OUT = REPO / "analysis" / "limits"
NOISE = ["--obs-noise", 1, "--encoder-bias", 0.015]
DASH = ["--cmd-vel", 7, 0, 0, "--distance", 100, "--heading-hold", "line"]
W0 = 33.0 / 0.8096                                   # free spin [rad/s] at wheel-speed-scale 1 (N33 = 0.8096)
PLANTS = {"D33": ["--joint-damping-scale", 1, 3.159], "N35": ["--wheel-speed-scale", 0.8632]}
SEEDS = (0, 1)
MC2 = False          # --mc2: also the second random-robot set (group "mc2")
# payload on the trunk top at a corner (trunk box half-size 0.178 x 0.10 x 0.057 m). --com-shift is not used: it places
# the payload wherever the whole-robot shift needs, i.e. metres out for a light payload.
PL_X, PL_Y, PL_Z = 0.15, 0.08, 0.10
MC_N = 120


def mc_draws(n=MC_N, seed=2026):
    """Fixed random hardware draws (same for every policy)."""
    rng = np.random.default_rng(seed)
    out = []
    for i in range(n):
        d = {
            "W": float(rng.uniform(33, 35)), "wmodel": str(rng.choice(["D", "N"])),
            "lat": float(rng.uniform(0, 25)), "jit": float(rng.uniform(0, 10)) if rng.random() < 0.3 else 0.0,
            "olat": float(rng.uniform(0, 15)), "legtq": float(rng.uniform(0.75, 1.0)),
            "vnl": float(rng.uniform(0.85, 1.0)), "kp": float(rng.uniform(0.8, 1.2)), "kd": float(rng.uniform(0.7, 1.3)),
            "mu": float(rng.uniform(0.4, 1.0)), "noise": float(rng.uniform(1, 3)), "bias": float(rng.uniform(0, 0.04)),
            "gyro": float(rng.uniform(0, 0.08)), "tilt": float(rng.uniform(0, 3)),
            "gspread": float(rng.uniform(0, 0.15)), "tspread": float(rng.uniform(0, 0.15)),
            "mass": float(rng.uniform(0.95, 1.1)), "rad": float(rng.uniform(0.97, 1.02)),
            "pl": float(rng.uniform(0, 10)) if rng.random() < 0.5 else 0.0,
            "plx": float(rng.choice([-0.07, 0.07])), "ply": float(rng.choice([-0.07, 0.07])),
        }
        out.append(d)
    return out


def mc_args(d):
    a = []
    if d["wmodel"] == "D":   # damping that gives free spin W at the nominal motor (D33 x3.159, D35 x2.454: ~linear)
        a += ["--joint-damping-scale", 1, round(3.159 + (d["W"] - 33) * (2.454 - 3.159) / 2, 4)]
    else:
        a += ["--wheel-speed-scale", round(d["W"] / W0, 4)]
    lo, hi = d["lat"], d["lat"] + d["jit"]
    a += ["--latency-ms", round(lo, 2)] + ([round(hi, 2)] if d["jit"] > 0 else [])
    a += ["--obs-latency-ms", round(d["olat"], 2), "--leg-torque-scale", round(d["legtq"], 3),
          "--motor-speed-scale", round(d["vnl"], 3), "--kp-scale", round(d["kp"], 3), "--kd-scale", round(d["kd"], 3),
          "--friction", round(d["mu"], 3), "--floor-friction", round(d["mu"], 3),
          "--obs-noise", round(d["noise"], 2), "--encoder-bias", round(d["bias"], 4),
          "--gyro-bias", round(d["gyro"], 3), "--imu-tilt-deg", round(d["tilt"], 2), round(-d["tilt"], 2),
          "--gain-spread", round(d["gspread"], 3), "--torque-spread", round(d["tspread"], 3),
          "--mass-scale", round(d["mass"], 3), "--wheel-radius-scale", round(d["rad"], 3)]
    if d["pl"] > 0:          # on the trunk top at a corner (plx, ply are the corner signs x 0.07)
        a += ["--payload-kg", round(d["pl"], 2), "--payload-pos", round(d["plx"] / 0.07 * PL_X, 3),
              round(d["ply"] / 0.07 * PL_Y, 3), PL_Z]
    return a


def cases():
    """(group, level, name, args, keep_timeseries)"""
    c = []

    def add(group, level, name, *args, ts=False):
        c.append((group, str(level), name, [str(a) for a in args], ts))

    for pk, pa in PLANTS.items():
        for s in SEEDS:
            for ms in (0, 5, 10, 15, 20, 25, 30, 40, 50):
                add("lat", ms, f"lat{ms}_{pk}_s{s}", *DASH, "--latency-ms", ms, *pa, "--seed", s, ts=ms in (0, 20))
            for ms in (0, 20):
                L = ["--latency-ms", ms, *pa, "--seed", s]
                tag = f"{pk}_l{ms}_s{s}"
                for o in (5, 10, 15, 20, 30):
                    add(f"olat@{ms}", o, f"olat{o}_{tag}", *DASH, "--obs-latency-ms", o, *L)
                for v in (0.9, 0.8, 0.7, 0.6, 0.5):
                    add(f"legtq@{ms}", v, f"legtq{v}_{tag}", *DASH, "--leg-torque-scale", v, *L)
                for v in (0.95, 0.9, 0.85, 0.8, 0.7):
                    add(f"vnl@{ms}", v, f"vnl{v}_{tag}", *DASH, "--motor-speed-scale", v, *L)
                for v in (0.6, 0.7, 0.8, 1.2, 1.4):
                    add(f"kp@{ms}", v, f"kp{v}_{tag}", *DASH, "--kp-scale", v, *L)
                for v in (0.5, 0.7, 1.3, 1.6):
                    add(f"kd@{ms}", v, f"kd{v}_{tag}", *DASH, "--kd-scale", v, *L)
                for v in (0.2, 0.3, 0.4, 0.5, 0.6, 1.0):
                    add(f"mu@{ms}", v, f"mu{v}_{tag}", *DASH, "--friction", v, "--floor-friction", v, *L)
                for kg in (2.5, 5, 7.5, 10, 12.5):
                    add(f"pl@{ms}", kg, f"pl{kg}_{tag}", *DASH, "--payload-kg", kg, "--payload-pos", -PL_X,
                        PL_Y if s == 0 else -PL_Y, PL_Z, *L)
                for v in (2, 3, 4, 5):
                    add(f"noise@{ms}", v, f"noise{v}_{tag}", *DASH, *L, "--obs-noise", v)
                for v in (0.03, 0.05, 0.08):
                    add(f"bias@{ms}", v, f"bias{v}_{tag}", *DASH, *L, "--encoder-bias", v)
                for v in (0.05, 0.1, 0.2):
                    add(f"gyro@{ms}", v, f"gyro{v}_{tag}", *DASH, "--gyro-bias", v, *L)
                for v in (2, 4, 6):
                    add(f"tilt@{ms}", v, f"tilt{v}_{tag}", *DASH, "--imu-tilt-deg", v, -v, *L)
                for v in (0.04, 0.07, 0.1):
                    add(f"soft@{ms}", v, f"soft{v}_{tag}", *DASH, "--ground-solref", v, 1, *L)
                for v in (0.02, 0.04):
                    add(f"roll@{ms}", v, f"roll{v}_{tag}", *DASH, "--wheel-rolling", v, *L)
                for v in (0.1, 0.2, 0.3):
                    add(f"spread@{ms}", v, f"spread{v}_{tag}", *DASH, "--gain-spread", v, "--torque-spread", v, *L)
                for v in (5, 6, 6.5, 7.5, 8):
                    add(f"cmd@{ms}", v, f"cmd{v}_{tag}", "--cmd-vel", v, 0, 0, "--distance", 100, "--heading-hold",
                        "line", *L)
                for vx in (3, 5, 7):
                    for wz in (0.5, 1.0, 1.5):
                        add(f"turn@{ms}", f"{vx}/{wz}", f"turn{vx}_{wz}_{tag}", "--cmd-vel", vx, 0, wz, "--duration",
                            10, *L)
                add(f"rand@{ms}", "1-3s", f"rand_{tag}", "--cmd-random", 1, 3, "--duration", 30, *L)
                add(f"rand@{ms}", "1-3s+", f"rand2_{tag}", "--cmd-random", 1, 3, "--duration", 30, *L[:-1], s + 10)
                add(f"stop@{ms}", "7>0", f"stop7_{tag}", "--cmd-schedule", "0:7,0,0", "8:0,0,0", "--duration", 13,
                    "--heading-hold", "heading", *L)
                add(f"stop@{ms}", "7>-2", f"rev7_{tag}", "--cmd-schedule", "0:7,0,0", "8:-2,0,0", "--duration", 13,
                    "--heading-hold", "heading", *L)
                add(f"stop@{ms}", "7>0 10kg", f"stop7pl_{tag}", "--cmd-schedule", "0:7,0,0", "8:0,0,0", "--duration",
                    13, "--heading-hold", "heading", "--payload-kg", 10, "--payload-pos", PL_X, PL_Y, PL_Z, *L)
                add(f"side@{ms}", "5/0.5", f"side5_{tag}", "--cmd-vel", 5, 0.5, 0, "--duration", 10, *L)
                # plan 48 (6 Dec): knee-driver behaviour near the joint stops, not in training: targets clamped to the
                # joint range; assumed stop protection (leg kp x0.3 within 0.05 rad, x0.5 within 0.1 rad).
                add(f"drv@{ms}", "clip", f"drvclip_{tag}", *DASH, "--leg-target-clip-range", *L)
                add(f"drv@{ms}", "d05x3", f"drvd05x3_{tag}", *DASH, "--stop-derate", 0.05, 0.3, *L)
                add(f"drv@{ms}", "d10x5", f"drvd10x5_{tag}", *DASH, "--stop-derate", 0.1, 0.5, *L)
            # plan 49 goal cell (6 Dec, owner): 10 kg dash on a football-ground-like surface at the hardware latency.
            # Payload at the rear corner (as pl@), the centre and the front corner of the trunk top; firm dry ground
            # (mu 0.8) and wet short turf (solref 0.04 1.5, rolling 0.015, mu 0.45); 15 / 20 ms.
            for ms in (15, 20):
                for pos, (px, py) in (("rear", (-PL_X, PL_Y if s == 0 else -PL_Y)), ("mid", (0.0, 0.0)),
                                      ("front", (PL_X, -PL_Y if s == 0 else PL_Y))):
                    P = ["--payload-kg", 10, "--payload-pos", px, py, PL_Z, "--latency-ms", ms, *pa, "--seed", s]
                    add(f"goal@{ms}", f"firm_{pos}", f"goalfirm_{pos}_{pk}_l{ms}_s{s}", *DASH, *P, "--friction", 0.8,
                        "--floor-friction", 0.8)
                    add(f"goal@{ms}", f"turf_{pos}", f"goalturf_{pos}_{pk}_l{ms}_s{s}", *DASH, *P, "--friction",
                        0.45, "--floor-friction", 0.45, "--ground-solref", 0.04, 1.5, "--wheel-rolling", 0.015)
                    # a less pessimistic wet turf: MuJoCo rolling friction is a length, 0.015 m on the 0.086 m wheel is
                    # a rolling coefficient of about 0.17; 0.0125 is about 0.15 (plan 49 round 2)
                    add(f"goalm@{ms}", f"turfm_{pos}", f"goalturfm_{pos}_{pk}_l{ms}_s{s}", *DASH, *P, "--friction",
                        0.45, "--floor-friction", 0.45, "--ground-solref", 0.04, 1.5, "--wheel-rolling", 0.0125)
            # wheel free-spin speed itself (N model, so damping stays nominal)
            for W in (28, 30, 31, 32, 33, 34, 35, 36, 38):
                if pk != "N35":
                    continue
                for ms in (0, 20):
                    add(f"wheelW@{ms}", W, f"W{W}_l{ms}_s{s}", *DASH, "--latency-ms", ms, "--wheel-speed-scale",
                        round(W / W0, 4), "--seed", s)
            # terrain and pushes at 15 ms
            T = ["--latency-ms", 15, *pa, "--seed", s]
            tag = f"{pk}_s{s}"
            for h in (0.02, 0.04, 0.06, 0.08, 0.10, 0.12):
                for v in (5, 7):
                    add(f"uneven@cmd{v}", h, f"uneven{h}_v{v}_{tag}", "--cmd-vel", v, 0, 0, "--distance", 50,
                        "--heading-hold", "line", "--terrain", "uneven", "--terrain-height", h, *T)
            for h in (0.05, 0.08, 0.10, 0.12, 0.15):
                add("blocks@cmd4", h, f"blocks{h}_{tag}", "--cmd-vel", 4, 0, 0, "--distance", 40, "--heading-hold",
                    "line", "--terrain", "blocks", "--terrain-height", h, *T)
            for h in (0.05, 0.10, 0.15):
                add("step@cmd3", h, f"step{h}_{tag}", "--cmd-vel", 3, 0, 0, "--distance", 30, "--heading-hold", "line",
                    "--terrain", "step", "--terrain-height", h, *T)
            for deg in (10, 15, 20, 25, 30):
                for v in (2, 4):
                    add(f"slope@cmd{v}", deg, f"slope{deg}_v{v}_{tag}", "--cmd-vel", v, 0, 0, "--distance", 40,
                        "--heading-hold", "line", "--terrain", "slope", "--slope-deg", deg, "--slope-ramp", 5, *T)
            for f in (150, 250, 350, 450):
                for v, d in ((3.5, 40), (7, 100)):
                    add(f"push@{v}", f, f"push{f}_v{v}_{tag}", "--cmd-vel", v, 0, 0, "--distance", d, "--heading-hold",
                        "line", "--push-force", f, "--push-dur", 0.1, "--push-count", 3, "--push-side", "alternate", *T)
    for i, d in enumerate(mc_draws()):
        add("mc", i, f"mc{i:03d}", *DASH, *mc_args(d), "--seed", i % 4)
    if MC2:   # a second, independent set of random robots (draw seed 2027), for confirmations
        for i, d in enumerate(mc_draws(seed=2027)):
            add("mc2", i, f"mc2_{i:03d}", *DASH, *mc_args(d), "--seed", 4 + i % 4)
    return c


def run_one(item):
    policy, label, group, level, name, args, ts = item
    out = OUT / label / name
    if (out / "metrics.json").exists():
        return "skip"
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(EVAL), "--policy", str(policy), "--name", name, "--out", str(out),
           "--actuator-model", "measured", "--brake-flip", "--no-plot", *[str(a) for a in NOISE], *args]
    if not ts:
        cmd.append("--no-timeseries")
    env = dict(os.environ, OMP_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    rc = 1
    for _ in range(2):        # scene files are shared: one retry covers a write race
        with open(out / "run.log", "a") as fh:
            fh.write(" ".join(cmd) + "\n")
            fh.flush()
            rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=REPO)
        if rc == 0 and (out / "metrics.json").exists():
            return "ok"
    return "ERROR"


def _load(label, name):
    p = OUT / label / name / "metrics.json"
    if not p.exists():
        return None
    d = json.loads(p.read_text())
    m = d["metrics"]
    sp = d.get("contacts", {}).get("self_pairs", {})
    m["_ww"] = any("wheel_collision | R" in k for k in sp)
    return m


def _bad(m):
    return bool(m["fell"]) or bool(m["self_collision"]) or bool(m["body_contact"])


def summary(labels):
    groups = {}
    for g, lv, n, _, _ in cases():
        groups.setdefault(g, {}).setdefault(lv, []).append(n)
    print("per level: runs | fell / self-contact (wheel-wheel) / body | done | t100 (dash) or held vx | vx err rms | "
          "leg sat | min clearance")
    for g, lvs in groups.items():
        if g in ("mc", "mc2"):
            continue
        print(f"\n== {g}")
        for lv, names in lvs.items():
            row = f"  {lv:>9}"
            for label in labels:
                ms_ = [m for m in (_load(label, n) for n in names) if m]
                if not ms_:
                    row += f" | {label}: -"
                    continue
                fell = sum(bool(m["fell"]) for m in ms_)
                sc = sum(bool(m["self_collision"]) for m in ms_)
                ww = sum(m["_ww"] for m in ms_)
                bd = sum(bool(m["body_contact"]) for m in ms_)
                ok = [m for m in ms_ if m["completed"] and not m["fell"]]
                t = [m["dash_time_s"] for m in ok if m.get("dash_time_s") is not None]
                hv = [m["vx_held"] for m in ok if m.get("vx_held") is not None]
                err = [m["vx_err_rms"] for m in ms_ if m.get("vx_err_rms") is not None]
                sat = np.mean([m["leg_sat_frac"] for m in ms_])
                cl = min((m["min_clearance_m"] if m["min_clearance_m"] is not None else 1.0) for m in ms_)
                speed = f"t {np.mean(t):5.2f}" if t else (f"v {np.mean(hv):5.2f}" if hv else "   -   ")
                row += (f" | {label[:10]:<10} {len(ms_):>2} {fell}/{sc}({ww})/{bd} {len(ok):>2} {speed} "
                        f"e {np.mean(err):.2f} s {sat:.2f} c {cl:+.3f}")
            print(row)
    mc = groups.get("mc", {})
    draws = mc_draws()
    if MC2 and groups.get("mc2"):
        mc, draws = groups["mc2"], mc_draws(seed=2027)
    keys = [k for k in draws[0] if k not in ("wmodel", "plx", "ply")]
    for label in labels:
        rows = [(draws[int(lv)], _load(label, ns[0])) for lv, ns in mc.items()]
        rows = [(d, m) for d, m in rows if m]
        if not rows:
            continue
        bad = [_bad(m) or not m["completed"] for _, m in rows]
        t = np.array([m["dash_time_s"] if (m["completed"] and not m["fell"] and m.get("dash_time_s")) else np.nan
                      for _, m in rows])
        hv = np.array([m["vx_held"] if (m["completed"] and not m["fell"]) else np.nan for _, m in rows])
        print(f"\n== mc {label}: {len(rows)} robots, failed {sum(bad)} (fell {sum(bool(m['fell']) for _, m in rows)}, "
              f"self {sum(bool(m['self_collision']) for _, m in rows)}, body {sum(bool(m['body_contact']) for _, m in rows)}, "
              f"not finished {sum(not m['completed'] for _, m in rows)})")
        q = np.nanpercentile(t, [5, 25, 50, 75, 95])
        print(f"   t100 p5/25/50/75/95 = {' / '.join(f'{v:.2f}' for v in q)}   held vx median {np.nanmedian(hv):.2f}, "
              f"p10 {np.nanpercentile(hv, 10):.2f}")
        ok = ~np.isnan(t)
        X = {k: np.array([d[k] for d, _ in rows]) for k in keys}
        sens = []
        for k, x in X.items():
            if np.ptp(x[ok]) == 0:
                continue
            rx = np.argsort(np.argsort(x[ok]))
            rt = np.argsort(np.argsort(t[ok]))
            r = np.corrcoef(rx, rt)[0, 1]
            fb = np.array(bad)
            rf = np.corrcoef(np.argsort(np.argsort(x)), fb)[0, 1] if 0 < fb.sum() < len(fb) else np.nan
            sens.append((abs(r), k, r, rf))
        print("   rank correlation with t100 (+ = slower as the factor grows) and with failure:")
        for _, k, r, rf in sorted(sens, reverse=True):
            print(f"     {k:<8} t100 {r:+.2f}   fail {rf:+.2f}")
        worst = sorted([(t[i] if ok[i] else 99, i) for i in range(len(rows))], reverse=True)[:8]
        print("   worst robots:")
        for tv, i in worst:
            d, m = rows[i]
            why = "fell" if m["fell"] else ("self" if m["self_collision"] else ("body" if m["body_contact"] else
                  ("stuck" if not m["completed"] else "")))
            print(f"     mc{int(list(mc)[i]):03d} t {tv:5.2f} {why:<5} W {d['W']:.1f}{d['wmodel']} lat {d['lat']:.0f}"
                  f"+{d['jit']:.0f} olat {d['olat']:.0f} legtq {d['legtq']:.2f} vnl {d['vnl']:.2f} kp {d['kp']:.2f} "
                  f"kd {d['kd']:.2f} mu {d['mu']:.2f} pl {d['pl']:.1f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy")
    ap.add_argument("--label")
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--summary", nargs="+", default=None)
    ap.add_argument("--groups", default=None, help="comma-separated group-name prefixes to run (e.g. mc,lat)")
    ap.add_argument("--all", action="store_true", help="also the cases eval_critic/lean.py drops")
    ap.add_argument("--count", action="store_true", help="print the number of runs per group and exit")
    ap.add_argument("--seeds", default=None, help="comma-separated seeds for the sweeps (default 0,1); extra seeds add "
                    "cells, so pass the same list to --summary")
    ap.add_argument("--mc2", action="store_true", help="add a second, independent set of 120 random robots (group mc2)")
    a = ap.parse_args()
    if a.mc2:
        global MC2
        MC2 = True
    if a.seeds:
        global SEEDS
        SEEDS = tuple(int(v) for v in a.seeds.split(","))
    if a.count:
        from collections import Counter
        cnt = Counter(g for g, *_ in cases())
        print(sum(cnt.values()), dict(cnt))
        return
    if a.summary:
        summary(a.summary)
        return
    policy = Path(a.policy).resolve()
    pre = tuple(a.groups.split(",")) if a.groups else ("",)
    import lean
    todo = [(policy, a.label, g, lv, n, args, ts) for g, lv, n, args, ts in cases() if g.startswith(pre)
            and (a.all or lean.keep_limits(g, n))]
    print(f"{a.label}: {len(todo)} runs", flush=True)
    res = {"ok": 0, "skip": 0, "ERROR": 0}
    with ThreadPoolExecutor(a.jobs) as ex:
        for item, r in zip(todo, ex.map(run_one, todo)):
            res[r] += 1
            if r == "ERROR":
                print("ERROR", item[4], flush=True)
    print("finished", res, flush=True)


if __name__ == "__main__":
    main()
