"""Compact promotion gate for one DHAV-1W policy, on the critic evaluator in this folder.

    python eval_critic/run_gate.py --policy runs/m1_2460_c70/model_2460_jit.pt --label m1_2460 [--jobs 8]
    python eval_critic/run_gate.py --summary m1_2460 p2_2160 ...      # table over finished labels

Every case runs under both braking laws: "plateau" (full braking torque, the evaluator as first given) and
"flip" (braking limited by the measured motoring curve, confirmed by the organiser on 29 Nov). Leg motors use
the measured curve in both. Sensor noise at the training level is on everywhere. Resumable.
Output: analysis/gate/<label>/<law>/<case>/metrics.json (+ timeseries.npz).
"""
from __future__ import annotations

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
OUT = REPO / "analysis" / "gate"
NOISE = ["--obs-noise", 1, "--encoder-bias", 0.015]
PUSH = ["--push-force", 250, "--push-dur", 0.1]
DASH = ["--cmd-vel", 7, 0, 0, "--distance", 100, "--heading-hold", "line"]
STOP = ["--cmd-schedule", "0:7,0,0", "8:0,0,0", "--duration", 14, "--heading-hold", "heading"]
CORNER = {"c_pp": (0.07, 0.07, 0.14), "c_pm": (0.07, -0.07, 0.14), "c_mm": (-0.07, -0.07, 0.14),
          "c_mp": (-0.07, 0.07, 0.14)}


def cases(n_dash: int):
    c = []

    def add(group, name, *args):
        c.append((group, name, [str(a) for a in args]))

    for ms in (0, 15, 20, 30):          # 15-20 ms: the delay expected on the hardware (owner, 29 Nov)
        for s in range(n_dash):
            add("dash", f"dash_lat{ms}_s{s}", *DASH, "--latency-ms", ms, "--seed", s)
    for ms in (0, 15, 20, 30):          # r9s (1 Dec night): dash at command 6.5 must not lose speed (Codex plan 30); 0 / 30 ms: r13
        for s in range(n_dash):
            add("dash65", f"dash65_lat{ms}_s{s}", "--cmd-vel", 6.5, 0, 0, *DASH[4:], "--latency-ms", ms, "--seed", s)
    for kp in (0.8, 1.2):
        for ms in (0, 30):
            add("gain", f"kp{kp}_lat{ms}", *DASH, "--kp-scale", kp, "--latency-ms", ms)
    add("gain", "lat40", *DASH, "--latency-ms", 40)
    for v in (1, 2, 3, 4, 5, 6, 7):
        add("track", f"vx{v}", "--cmd-vel", v, 0, 0, "--duration", 12)
    for v in (0.25, 0.5, -0.5, -1.0):                       # r2a: low speed and reverse (owner, 30 Nov)
        add("track", f"vx{v:+g}", "--cmd-vel", v, 0, 0, "--duration", 14)
    for ms in (0, 15, 20, 30):                              # r5t: mid-speed tracking per delay (owner, 30 Nov)
        for v in (2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5):
            add("mid", f"mid{v}_lat{ms}", "--cmd-vel", v, 0, 0, "--duration", 14, "--latency-ms", ms)
    # r6a: launch posture on low friction (owner, 30 Nov) and lateral commands
    for mu in (0.2, 0.25, 0.4, 1.0):
        for ms in (0, 20):
            add("launch", f"launch_mu{mu}_lat{ms}", "--cmd-vel", 7, 0, 0, "--duration", 6, "--friction", mu,
                "--latency-ms", ms)
        add("launch", f"launch4_mu{mu}", "--cmd-vel", 4, 0, 0, "--duration", 6, "--friction", mu)
        add("launch", f"relaunch_mu{mu}", "--cmd-schedule", "0:7,0,0", "4:0,0,0", "7:7,0,0", "--duration", 11,
            "--friction", mu)
    # r6b: 2 m ramps up and down (owner, 30 Nov): climb, descent overspeed, payload
    for deg in (20, 25, 30):
        for v in (1, 2, 3, 4, 5, 6):                            # 3 - 6 m/s: owner, 1 Dec (speed on slopes)
            add("slope", f"slope{deg}_v{v}", "--cmd-vel", v, 0, 0, "--distance", 20 if v == 1 else 30,
                "--heading-hold", "line", "--terrain", "slope", "--slope-deg", deg)
        add("slope", f"slope{deg}_10kg", "--cmd-vel", 2, 0, 0, "--distance", 30, "--heading-hold", "line",
            "--terrain", "slope", "--slope-deg", deg, "--payload-kg", 10, "--com-shift", 0, 0, 0)
    for v in (-0.25, -0.75):                                    # r6a3: reverse between the old gate points
        add("track", f"vx{v:+g}", "--cmd-vel", v, 0, 0, "--duration", 14)
    for vx in (0, 2):
        for vy in (0.25, 0.5, -0.5, 1.0):
            add("lat", f"lat_vx{vx}_vy{vy:+g}", "--cmd-vel", vx, vy, 0, "--duration", 10)
    for v in (2, 4):
        add("track", f"vx{v}_wz1", "--cmd-vel", v, 0, 1, "--duration", 10)
    # obstacles at the top command (the team battery's group E)
    for tn, kinds, h in (("uneven4", ["uneven"], 0.04), ("uneven8", ["uneven"], 0.08), ("bars10", ["bars"], 0.10),
                         ("blocks10", ["blocks"], 0.10), ("step10", ["step"], 0.10),
                         ("mixed", ["uneven", "bars", "blocks", "step"], None)):
        for s in range(3):
            extra = [] if h is None else ["--terrain-height", h]
            add("obst", f"{tn}_s{s}", *DASH, "--terrain", *kinds, *extra, "--seed", s)
    # trunk pushes, 250 N x 0.1 s (the team battery's group D, plus fore-aft at speed)
    for side, az in (("left", 90), ("right", 270)):
        add("push", f"stand_{side}", "--cmd-vel", 0, 0, 0, "--duration", 6, *PUSH, "--push-times", 2,
            "--push-angle-deg", az)
        for s in range(2):
            add("push", f"half_{side}_s{s}", "--cmd-vel", 3.5, 0, 0, "--distance", 30, "--heading-hold", "line",
                *PUSH, "--push-angle-deg", az, "--seed", s)
            add("push", f"max_{side}_s{s}", *DASH, *PUSH, "--push-angle-deg", az, "--seed", s)
    for s in range(2):
        add("push", f"max_three_s{s}", *DASH, *PUSH, "--push-count", 3, "--push-side", "alternate", "--seed", s)
        add("push", f"max_back_s{s}", *DASH, *PUSH, "--push-angle-deg", 180, "--seed", s)
        add("push", f"max_fwd_s{s}", *DASH, *PUSH, "--push-angle-deg", 0, "--seed", s)
    add("push", "brake_front", *STOP, *PUSH, "--push-times", 8.3, "--push-angle-deg", 0)
    # 10 kg corner payload: turns and stops (critique 3.1), plus the straight dash
    for cn in ("c_mm", "c_mp"):
        pl = ["--payload-kg", 10, "--com-shift", *CORNER[cn]]
        for v in (2, 4):
            for wz in (-1, 1):
                add("payload", f"turn_{cn}_vx{v}_wz{wz}", "--cmd-vel", v, 0, wz, "--duration", 10, *pl)
    for cn in ("c_pp", "c_pm"):
        pl = ["--payload-kg", 10, "--com-shift", *CORNER[cn]]
        for v in (3, 5, 7):
            add("payload", f"stop_{cn}_v{v}", "--cmd-schedule", f"0:{v},0,0", "8:0,0,0", "--duration", 13,
                "--heading-hold", "heading", *pl)
        add("payload", f"dash_{cn}", *DASH, *pl)
    add("payload", "dash_10kg_centre", *DASH, "--payload-kg", 10, "--com-shift", 0, 0, 0)
    add("stand", "stand_30s", "--cmd-vel", 0, 0, 0, "--duration", 30)
    add("stand", "stand_10kg", "--cmd-vel", 0, 0, 0, "--duration", 20, "--payload-kg", 10, "--com-shift", 0, 0, 0)
    names = [n for _, n, _ in c]
    assert len(names) == len(set(names))
    return c


def run_one(item):
    policy, label, law, group, name, args = item
    out = OUT / label / law / name
    if (out / "metrics.json").exists():
        return "skip"
    out.mkdir(parents=True, exist_ok=True)
    cmd = [sys.executable, str(EVAL), "--policy", str(policy), "--name", name, "--out", str(out),
           "--actuator-model", "measured", "--no-plot", *[str(a) for a in NOISE], *args]
    if law == "flip":
        cmd.append("--brake-flip")
    env = dict(os.environ, OMP_NUM_THREADS="1")
    env.pop("PYTHONPATH", None)
    with open(out / "run.log", "w") as fh:
        fh.write(" ".join(cmd) + "\n")
        fh.flush()
        rc = subprocess.call(cmd, stdout=fh, stderr=subprocess.STDOUT, env=env, cwd=REPO)
    if rc != 0 or not (out / "metrics.json").exists():   # scene files are shared: one retry covers a write race
        rc = subprocess.call(cmd, stdout=open(out / "run.log", "a"), stderr=subprocess.STDOUT, env=env, cwd=REPO)
    return "ok" if rc == 0 and (out / "metrics.json").exists() else "ERROR"


def summary(labels, n_dash):
    import numpy as np
    groups = {}
    for g, n, _ in cases(n_dash):
        groups.setdefault(g, []).append(n)
    rows = []
    for label in labels:
        for law in ("plateau", "flip"):
            r = {"policy": label, "law": law}
            for g, names in groups.items():
                ok = fell = selfc = n = 0
                for nm in names:
                    p = OUT / label / law / nm / "metrics.json"
                    if not p.exists():
                        continue
                    m = json.loads(p.read_text())["metrics"]
                    n += 1
                    fell += bool(m.get("fell"))
                    selfc += bool(m.get("self_collision"))
                    ok += bool(m.get("completed")) and not m.get("fell") and not m.get("self_collision")
                r[g] = f"{ok}/{n}" + (f" (fell {fell}, self {selfc})" if ok < n else "")

            def met(nm, key):
                p = OUT / label / law / nm / "metrics.json"
                return json.loads(p.read_text())["metrics"].get(key) if p.exists() else None

            for ms in (0, 15, 20, 30):
                pk = [met(f"dash_lat{ms}_s{s}", "speed_peak") for s in range(n_dash)]
                hd = [met(f"dash_lat{ms}_s{s}", "vx_held") for s in range(n_dash)]
                tm = [met(f"dash_lat{ms}_s{s}", "dash_time_s") for s in range(n_dash)]
                pk, hd, tm = ([v for v in x if v is not None] for x in (pk, hd, tm))
                r[f"peak_{ms}"] = round(float(np.mean(pk)), 3) if pk else None
                r[f"held_{ms}"] = round(float(np.mean(hd)), 3) if hd else None
                r[f"t100_{ms}"] = round(float(np.mean(tm)), 2) if tm else None
            for nm in ("kp0.8_lat0", "kp1.2_lat0", "kp0.8_lat30", "kp1.2_lat30", "lat40"):
                v = met(nm, "vx_held")
                r[nm] = None if v is None else round(v, 2)
            r["track"] = " ".join(f"{(met(f'vx{v}', 'vx_mean') or float('nan')):.2f}" for v in (1, 2, 3, 4, 5, 6, 7))
            for ms in (0, 15, 20, 30):                       # steady speed error (after 6 s) per command, m/s
                e = []
                for v in (2.5, 3.0, 3.5, 4.0, 4.5, 5.0, 5.5):
                    d = OUT / label / law / f"mid{v}_lat{ms}" / "timeseries.npz"
                    if d.exists():
                        t = np.load(d)
                        e.append(float(t["vx"][t["t"] > 6.0].mean()) - v)
                if e:
                    r[f"mid_err_{ms}"] = " ".join(f"{x:+.2f}" for x in e)
                    r[f"mid_rms_{ms}"] = round(float(np.sqrt(np.mean(np.square(e)))), 3)
            for mu in (0.2, 0.4, 1.0):                       # launch: lowest body height [m] / widest hip [deg]
                hh, hp = [], []
                for nm in (f"launch_mu{mu}_lat0", f"launch_mu{mu}_lat20", f"launch4_mu{mu}", f"relaunch_mu{mu}"):
                    d = OUT / label / law / nm / "timeseries.npz"
                    if d.exists():
                        t = np.load(d)
                        w = t["t"] > 0.2
                        hh.append(float(t["height"][w].min()))
                        hp.append(float(np.degrees(np.abs(t["jpos"][w][:, [0, 4, 8, 12]]).max())))
                if hh:
                    r[f"launch_mu{mu}"] = f"{min(hh):.3f} / {max(hp):.0f}"
            sv = []                                          # slope: mean speed / peak speed at a 1 m/s command
            for deg in (20, 25, 30):
                d = OUT / label / law / f"slope{deg}_v1" / "timeseries.npz"
                if d.exists():
                    t = np.load(d)
                    sv.append(f"{float(t['vx'].mean()):.2f}/{float(t['vx'].max()):.2f}")
            if sv:
                r["slope_v1_mean/peak"] = " ".join(sv)
            rv = [met(f"vx{v:+g}", "vx_mean") for v in (-0.25, -0.75)]
            if all(v is not None for v in rv):
                r["rev_mid"] = " ".join(f"{v:+.2f}" for v in rv)
            lv = []
            for vx in (0, 2):
                for vy in (0.25, 0.5, -0.5, 1.0):
                    d = OUT / label / law / f"lat_vx{vx}_vy{vy:+g}" / "timeseries.npz"
                    if d.exists():
                        t = np.load(d)
                        lv.append(f"{float(t['vy'][t['t'] > 4.0].mean()):+.2f}")
            if lv:
                r["lat_vy"] = " ".join(lv)
            r["stand_creep_m"] = met("stand_30s", "stand_creep_m")
            r["low"] = " ".join(f"{(met(f'vx{v:+g}', 'vx_mean') or float('nan')):+.2f}" for v in (0.25, 0.5, -0.5, -1.0))
            d = OUT / label / law / "stand_30s" / "timeseries.npz"
            if d.exists():
                t = np.load(d)
                st = t["t"] > 10.0
                dflt = np.array([0, .65, -1.44, 0] * 2 + [0, .87, -1.37528, 0] * 2)
                legs = [0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14]
                dq = t["jpos"][st].mean(0) - dflt
                r["stand_leg_rms"] = round(float(np.sqrt((dq[legs] ** 2).mean())), 3)
                s0 = t["t"] > 0.5
                r["stand_net_m"] = round(float(np.hypot(t["px"][s0][-1] - t["px"][s0][0], t["py"][s0][-1] - t["py"][s0][0])), 3)
            rows.append(r)
    keys = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    print("| " + " | ".join(keys) + " |")
    print("|" + "---|" * len(keys))
    for r in rows:
        print("| " + " | ".join("" if r.get(k) is None else (f"{r[k]:.3f}" if isinstance(r[k], float) else str(r[k]))
                                 for k in keys) + " |")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy")
    ap.add_argument("--label")
    ap.add_argument("--laws", default="plateau,flip")
    ap.add_argument("--groups", default=None)
    ap.add_argument("--cases", default=None, help="comma-separated case names (r9t edge-case screen)")
    ap.add_argument("--n-dash", type=int, default=6)
    ap.add_argument("--jobs", type=int, default=os.cpu_count())
    ap.add_argument("--summary", nargs="+", default=None)
    ap.add_argument("--all", action="store_true", help="also the cases eval_critic/lean.py drops")
    a = ap.parse_args()
    if a.summary:
        summary(a.summary, a.n_dash)
        return
    policy = Path(a.policy).resolve()
    sel = set(a.groups.split(",")) if a.groups else None
    csel = set(a.cases.split(",")) if a.cases else None
    import lean
    todo = [(policy, a.label, law, g, n, args) for law in a.laws.split(",") for g, n, args in cases(a.n_dash)
            if a.all or lean.keep_gate(n)
            if (sel is None or g in sel) and (csel is None or n in csel)]
    print(f"{a.label}: {len(todo)} runs", flush=True)
    res = {"ok": 0, "skip": 0, "ERROR": 0}
    with ThreadPoolExecutor(a.jobs) as ex:
        for item, r in zip(todo, ex.map(run_one, todo)):
            res[r] += 1
            if r == "ERROR":
                print("ERROR", item[2], item[4], flush=True)
    print("finished", res, flush=True)


if __name__ == "__main__":
    main()
