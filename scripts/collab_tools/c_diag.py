"""Tables for c_diag.sh (Objective C step 1). Usage: c_diag.py <out dir>
Per run: verdict ok / fell / self (same-robot contact) / body (body-ground contact) / dnf; event = the fall (last tick)
or the first self-contact tick (or first body-contact tick).
At the event: progress, trunk world x, vx 2 s / 1 s before and at the event, and over the 1 s before it: max |roll|,
max |pitch|, leg saturation share (terminal padded tick excluded), min same-side front-rear wheel-centre 3-D gap and
base-frame fore-aft spacing (forward kinematics, base fixed; wheels touch below 172 mm 3-D), mean vertical wheel force
per wheel FL FR RL RR (XT_EVAL_WHEEL_LOG runs only). On bars: index of the bar nearest the trunk (bar centres at world
x = runup + 1 + 2k, 5 cm deep, 10 cm high), the trunk offset from it, each wheel's offset from its nearest bar now and
1 s before (cm, full FK with the base pose), and vx when the trunk passed the first bar.
Table gap column: min same-side 3-D gap of the run over the whole course (the team lead's rule: obstacle >= 182.5 mm)."""
import glob
import json
import math
import os
import sys
from collections import defaultdict

import mujoco
import numpy as np

O = sys.argv[1]
XML = os.path.expanduser("~/claude_stab/rith/xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml")
m = mujoco.MjModel.from_xml_path(XML)
d = mujoco.MjData(m)
LEGS = ("FL", "FR", "RL", "RR")
ADR = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{l}_{p}_joint")]
       for l in LEGS for p in ("hip", "thigh", "calf", "wheel")]
WB = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{l}_wheel") for l in LEGS]
POS = ("c0", "x+7", "x-7", "y+7", "y-7", "cFL", "cFR", "cRL", "cRR")


def quat(r, p, y):
    cr, sr, cp, sp, cy, sy = (math.cos(r / 2), math.sin(r / 2), math.cos(p / 2), math.sin(p / 2), math.cos(y / 2),
                              math.sin(y / 2))
    return [cr * cp * cy + sr * sp * sy, sr * cp * cy - cr * sp * sy, cr * sp * cy + sr * cp * sy, cr * cp * sy - sr * sp * cy]


def gaps(q):
    """Per tick: (min same-side 3-D wheel-centre distance, min same-side base-frame fore-aft spacing), mm."""
    g, fa = np.empty(len(q)), np.empty(len(q))
    for i, row in enumerate(q):
        d.qpos[:] = m.qpos0
        d.qpos[ADR] = row
        mujoco.mj_kinematics(m, d)
        x = [d.xpos[b].copy() for b in WB]
        g[i] = min(np.linalg.norm(x[0] - x[2]), np.linalg.norm(x[1] - x[3]))
        fa[i] = min(x[0][0] - x[2][0], x[1][0] - x[3][0])
    return 1000 * g, 1000 * fa


def wheel_bar_off(z, ii, ru):
    d.qpos[:] = m.qpos0
    d.qpos[0:3] = [z["px"][ii], z["py"][ii], z["pz"][ii]]
    d.qpos[3:7] = quat(z["roll"][ii], z["pitch"][ii], z["yaw"][ii])
    d.qpos[ADR] = z["jpos"][ii]
    mujoco.mj_kinematics(m, d)
    out = []
    for b in WB:
        x = d.xpos[b][0]
        out.append(100 * (x - (ru + 1.0 + 2.0 * round((x - ru - 1.0) / 2.0))))
    return out


def one(p):
    n = os.path.basename(p)
    part, *rest = n.split("__")
    mt = json.load(open(os.path.join(p, "metrics.json")))
    me = mt["metrics"]
    z = np.load(os.path.join(p, "timeseries.npz"))
    t, prog = z["t"], z["progress"]
    ru = float(rest[1][2:]) if part == "R" else 3.0
    bars = part == "R" or "bars" in n
    fell, sc, bc = bool(me.get("fell")), bool(me.get("self_collision")), bool(me.get("body_contact"))
    ver = "fell" if fell else "self" if sc else "body" if bc else "ok" if me.get("completed") else "dnf"
    run = t >= t[0] + 1.0
    g_all = gaps(z["jpos"][run])[0] if run.any() else np.array([np.nan])
    r = dict(name=n, part=part, key=rest[:-1], seed=rest[-1], ver=ver, dist=float(prog[-1]),
             cause=me.get("fall_cause") or "", gap_min=float(np.nanmin(g_all)), sc_also=sc, bc_also=bc)
    use = (prog > 10) & (t < t[-1] - 1.0)
    r["vx_run"] = float(z["vx"][use].mean()) if use.any() else float("nan")
    if bars:
        k1 = np.nonzero(z["px"] >= ru + 1.0)[0]
        r["vx_bar1"] = float(z["vx"][k1[0]]) if k1.size else float("nan")
    if ver in ("fell", "self", "body"):
        if ver == "self":
            i = int(np.argmax(z["self_contacts"] > 0))
        elif ver == "body":
            i = int(np.argmax(z["body_contacts"] > 0))
        else:
            i = len(t) - 1
        idx = np.arange(len(t))
        w = (t >= t[i] - 1.0) & (t <= t[i])
        ws = w & (idx < len(t) - 1)
        g1, fa1 = gaps(z["jpos"][w])
        j1, j2 = int(np.searchsorted(t, t[i] - 1.0)), int(np.searchsorted(t, t[i] - 2.0))
        r.update(t_ev=float(t[i]), prog_ev=float(prog[i]), x_ev=float(z["px"][i]), vx_ev=float(z["vx"][i]),
                 vx_1=float(z["vx"][j1]), vx_2=float(z["vx"][j2]),
                 roll1=float(np.degrees(np.abs(z["roll"][w])).max()), pitch1=float(np.degrees(np.abs(z["pitch"][w])).max()),
                 sat1=float(z["leg_sat"][ws].mean()) if ws.any() else float("nan"),
                 gap1=float(g1.min()), fa1=float(fa1.min()))
        if "wheel_force_w" in z.files and len(z["wheel_force_w"]):
            f = z["wheel_force_w"]
            nw = min(len(f), len(t))
            wf = w[:nw] & (idx[:nw] < len(t) - 1)
            fz = f[:nw][wf][..., 2] if f.ndim == 3 else f[:nw][wf]
            r["fz1"] = fz.mean(0) if len(fz) else None
        if bars:
            k = round((z["px"][i] - ru - 1.0) / 2.0)
            r.update(bar=int(k), bar_off=float(z["px"][i] - (ru + 1.0 + 2.0 * k)),
                     woff=wheel_bar_off(z, i, ru), woff1=wheel_bar_off(z, j1, ru))
        pairs = (mt.get("contacts") or {}).get("self_pairs") or {}
        r["pair"] = max(pairs, key=pairs.get) if pairs else ""
    return r


rows = []
for p in sorted(glob.glob(os.path.join(O, "*__*"))):
    if os.path.isdir(p):
        try:
            rows.append(one(p))
        except Exception as e:                                       # noqa: BLE001
            print("ERR", os.path.basename(p), type(e).__name__, e)


def cell(r):
    if r is None:
        return "MISSING"
    if r["ver"] == "ok":
        return "ok"
    if r["ver"] == "dnf":
        return f"dnf@{r['dist']:.0f}"
    tag = r["ver"] + ("+sc" if r["ver"] == "fell" and r["sc_also"] else "")
    return f"{tag}@{r.get('prog_ev', r['dist']):.0f}"


def ev_lines(sel):
    for r in sel:
        if r["ver"] in ("fell", "self", "body"):
            b = f" bar {r['bar']:2d} off {100 * r['bar_off']:+5.1f}" if "bar" in r else ""
            w = (" | wheel-bar cm FL FR RL RR now " + " ".join(f"{v:+4.0f}" for v in r["woff"]) + " -1s " +
                 " ".join(f"{v:+4.0f}" for v in r["woff1"])) if "woff" in r else ""
            f = (" | Fz N " + " ".join(f"{v:4.0f}" for v in r["fz1"])) if r.get("fz1") is not None else ""
            print(f"    {r['name']:30s} {r['ver']:4s} t {r['t_ev']:5.2f} prog {r['prog_ev']:5.1f} x {r['x_ev']:5.1f}{b} "
                  f"| vx -2s {r['vx_2']:4.2f} -1s {r['vx_1']:4.2f} now {r['vx_ev']:4.2f} | 1 s: roll {r['roll1']:5.1f} "
                  f"pitch {r['pitch1']:5.1f} sat {r['sat1']:.2f} gap {r['gap1']:5.1f} fa {r['fa1']:5.1f}{f} | "
                  f"{r['cause']} {r['pair'][:36]}{w}")


by = defaultdict(list)
for r in rows:
    by[r["part"]].append(r)


def get(part, key, s):
    for r in by[part]:
        if r["key"] == key and r["seed"] == f"s{s}":
            return r
    return None


def table(title, part, keys, terrs, seeds=(0, 1, 2)):
    print(f"\n=== {title}")
    for k in keys:
        line = f"  {k:6s}"
        for tt in terrs:
            sel = [get(part, [k, tt], s) for s in seeds]
            ok = [r for r in sel if r]
            line += f" | {tt[:3]} " + " ".join(f"{cell(r):10s}" for r in sel)
            if ok:
                line += f" v{np.nanmean([r['vx_run'] for r in ok]):4.2f} g{min(r['gap_min'] for r in ok):5.1f}"
                if tt == "bars" or part == "R":
                    line += f" vb1 {np.nanmean([r.get('vx_bar1', np.nan) for r in ok]):4.2f}"
        print(line)
    ev_lines(sorted(by[part], key=lambda r: r["name"]))


table("R  bars run-up shift, noise-free, full command (key = payload, column = run-up m)", "R",
      ["nopay", "c0", "cFL"], ["ru2.0", "ru2.5", "ru3.0", "ru3.5", "ru4.0"], seeds=(0,))
for r in sorted(by["R"], key=lambda r: r["name"]):
    if "bar" in r:
        print(f"    {r['name']:30s} fell at bar index {r['bar']} (world x {r['x_ev']:.1f}, progress {r['prog_ev']:.1f})")
table("U  uneven layouts s0-2 noise-free 0 ms", "U", ["nopay", "c0", "cFL"], ["uneven"])
table("P  10 kg at the 9 PS COM cases (z +0.14), full command, obs-noise 1, s0 s1 s2  (v = vx after 10 m, g = min gap mm)",
      "P", list(POS), ["uneven", "bars"])
table("V  cFL speed bracket (max = P cFL)", "V", ["c3.0", "c4.0", "c5.0"], ["uneven", "bars"])
table("L  unloaded rough delay, full command", "L", ["l0", "l10", "l20"], ["uneven", "bars"])
table("LP payload + 20 ms, full command", "LP", ["c0", "cFL"], ["uneven", "bars"])
exp = {"R": 15, "U": 9, "P": 54, "V": 18, "L": 18, "LP": 12}
print("\nruns read: " + ", ".join(f"{k} {len(by[k])}/{v}" for k, v in exp.items()))
