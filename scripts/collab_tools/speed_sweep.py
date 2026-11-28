"""Gait-quantisation diagnostic (ChatGPT Round 73): forward-speed command sweep with the judge-style evaluator (measured
leg law, line hold, obs-noise 1, wheel log). Protocols per policy and noise seed (0-2):
  ASC  2.5 3 3.25 3.5 3.75 4 4.25 4.5 4.75 5 6, 8 s each (one run, stepped commands)
  DESC the same sequence reversed
  IND  each command from a fresh standing reset (separate 8 s runs)
Per segment, statistics over its final 4 s: mean / sd of vx, instantaneous MAE to the command, stride frequency
(touchdowns per wheel per s), flight fraction, mean |wheel speed| (rad/s), stance retraction (body minus axle speed along
the body x, loaded wheels), mean |action|. Usage (Mars ~/claude_stab): speed_sweep.py <out_dir> <label>=<jit> [...]"""
import concurrent.futures as cf
import json
import os
import subprocess
import sys

import numpy as np

OUT = os.path.abspath(sys.argv[1])
POL = dict(a.split("=", 1) for a in sys.argv[2:])
RITH, PY = os.path.expanduser("~/claude_stab/rith"), os.path.expanduser("~/venvs/dhav/bin/python")
CMDS = [2.5, 3.0, 3.25, 3.5, 3.75, 4.0, 4.25, 4.5, 4.75, 5.0, 6.0]
SEG, SEEDS, WHEEL_J = 8.0, (0, 1, 2), (3, 7, 11, 15)


def run(label, pol, proto, ns, c=None):
    name = f"{label}_{proto}{'' if c is None else c}_n{ns}".replace(".", "p")
    out = os.path.join(OUT, name)
    if not os.path.exists(os.path.join(out, "metrics.json")):
        cmd = [PY, "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--name", name, "--leg-curve", "measured",
               "--no-plot", "--seed", "0", "--noise-seed", str(ns), "--obs-noise", "1", "--heading-hold", "line",
               "--out", out, "--settle-s", "1", "--ramp-s", "0"]
        if proto == "ind":
            cmd += ["--cmd-vel", str(c), "0", "0", "--duration", str(SEG)]
        else:
            seq = CMDS if proto == "asc" else CMDS[::-1]
            cmd += ["--cmd-schedule"] + [f"{i * SEG:g}:{v},0,0" for i, v in enumerate(seq)] + ["--duration", str(SEG * len(seq))]
        env = {**os.environ, "PYTHONPATH": RITH, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1",
               "XT_EVAL_WHEEL_LOG": "1"}
        subprocess.run(cmd, cwd=RITH, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return label, proto, ns, c, out


def seg_stats(z, t, a, b):
    s = (t >= a) & (t < b)
    if s.sum() < 10:
        return None
    dt = float(np.median(np.diff(t)))
    vx, cmd = z["vx"][s], z["cmd_vx"][s]
    F = -z["wheel_force_w"][s][:, :, 2]
    loaded = F > 10.0
    td = (loaded[1:] & ~loaded[:-1]).sum(0).mean() / (s.sum() * dt)
    P, Rb, Bp = z["wheel_pos_w"][s], z["base_rot"][s], z["base_pos"][s]
    xb = Rb[:, :, 0]
    va = np.einsum("tki,ti->tk", np.gradient(P, dt, axis=0), xb)
    vb = np.einsum("ti,ti->t", np.gradient(Bp, dt, axis=0), xb)
    ret = np.clip(vb[:, None] - va, 0, None)
    return dict(cmd=float(np.median(cmd)), v=float(vx.mean()), sd=float(vx.std()), mae=float(np.abs(vx - cmd).mean()),
                f=float(td), flight=float(np.mean(~loaded.any(1))),
                wheel=float(np.abs(z["jvel"][s][:, list(WHEEL_J)]).mean()),
                ret=float(ret[loaded].mean()) if loaded.any() else np.nan, act=float(np.abs(z["actions"][s]).mean()))


def analyse(proto, out, c):
    try:
        z = dict(np.load(os.path.join(out, "timeseries.npz")))
        meta = json.load(open(os.path.join(out, "metrics.json")))
    except Exception:                                       # noqa: BLE001
        return []
    t = z["t"]
    for k in ("wheel_force_w", "wheel_pos_w", "base_rot", "base_pos"):
        if len(z[k]) < len(t):
            z[k] = np.concatenate([z[k]] + [z[k][-1:]] * (len(t) - len(z[k])))
    on = np.nonzero(np.abs(z["cmd_vx"]) > 0.1)[0]
    t0 = t[on[0]] if len(on) else 1.0
    nseg = 1 if proto == "ind" else len(CMDS)
    rows = []
    for i in range(nseg):
        r = seg_stats(z, t, t0 + i * SEG + 4.0, t0 + (i + 1) * SEG)
        if r:
            r["fell"] = bool(meta["metrics"]["fell"])
            rows.append(r)
    return rows


os.makedirs(OUT, exist_ok=True)
jobs = [(lab, pol, p, n, None) for lab, pol in POL.items() for p in ("asc", "desc") for n in SEEDS] + \
       [(lab, pol, "ind", n, c) for lab, pol in POL.items() for n in SEEDS for c in CMDS]
with cf.ThreadPoolExecutor(6) as ex:
    done = [f.result() for f in [ex.submit(run, *j) for j in jobs]]
res = {}
for lab, proto, ns, c, out in done:
    for r in analyse(proto, out, c):
        res.setdefault(lab, {}).setdefault(proto, {}).setdefault(round(r["cmd"], 2), []).append(r)
json.dump(res, open(os.path.join(OUT, "summary.json"), "w"), indent=1, default=float)
for lab, g in res.items():
    print(f"== {lab}   per command: ASC | DESC | IND  (mean over seeds of the last-4-s segment stats)")
    print("  cmd   v_asc  v_desc v_ind | sd_asc sd_desc sd_ind | mae_a mae_d mae_i | f_a  f_d  f_i | flt_a flt_d flt_i |"
          " whl_a whl_i | ret_a ret_i | act_a act_i | falls")
    for c in CMDS:
        def m(p, k):
            v = [r[k] for r in g.get(p, {}).get(round(c, 2), [])]
            return float(np.mean(v)) if v else np.nan
        falls = sum(r["fell"] for p in g for r in g[p].get(round(c, 2), []))
        print(f"  {c:4.2f} {m('asc','v'):6.2f} {m('desc','v'):6.2f} {m('ind','v'):6.2f} | {m('asc','sd'):5.2f} {m('desc','sd'):6.2f}"
              f" {m('ind','sd'):6.2f} | {m('asc','mae'):5.2f} {m('desc','mae'):5.2f} {m('ind','mae'):5.2f} | {m('asc','f'):4.1f}"
              f" {m('desc','f'):4.1f} {m('ind','f'):4.1f} | {m('asc','flight'):5.2f} {m('desc','flight'):5.2f} {m('ind','flight'):5.2f} |"
              f" {m('asc','wheel'):5.1f} {m('ind','wheel'):5.1f} | {m('asc','ret'):5.2f} {m('ind','ret'):5.2f} |"
              f" {m('asc','act'):5.2f} {m('ind','act'):5.2f} | {falls}")
