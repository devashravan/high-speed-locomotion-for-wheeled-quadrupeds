"""Arm21 checkpoint evaluation (ChatGPT Round 68 acceptance) with the judge-style evaluator (measured leg law, line hold),
wheel forces logged (XT_EVAL_WHEEL_LOG=1). Per package:
  LAUNCH: 100 m from standing, settle 1 s and 3 s, obs-noise 1, noise seeds 0-4 (10 runs):
    t4 (time to 4 m/s), plateau (time with 2.8 <= vx <= 3.4 in the first 3 s), dip (max nose-down pitch, deg, first 3 s),
    launch hmin (first 3 s), stand_h (mean height over the last 0.2 s of the stand), 100 m time, falls, self-contact
  STANCE: fixed 4 / 5 / 6 m/s for 10 s, settle 1 s, obs-noise 1, noise seeds 0-1 (6 runs): loaded-wheel inward
    displacement (fore-aft / lateral median, p95), load-weighted stance cost, flight fraction, same-side gap p1 / min
Usage (Mars, ~/claude_stab): a21_eval.py <out_dir> <label>=<policy_jit> [...]  -> prints one block per label, writes
<out_dir>/summary.json. Workers: 6."""
import concurrent.futures as cf
import json
import os
import subprocess
import sys

import numpy as np

OUT = os.path.abspath(sys.argv[1])
POL = dict(a.split("=", 1) for a in sys.argv[2:])
RITH, PY = os.path.expanduser("~/claude_stab/rith"), os.path.expanduser("~/venvs/dhav/bin/python")
R_WHEEL = 0.086
NOM = np.array([[0.229, 0.1976], [0.229, -0.1976], [-0.308, 0.1976], [-0.308, -0.1976]])   # FL FR RL RR
SIDE_PAIRS = ((0, 2), (1, 3))
JOBS = [("dash", s, n) for s in (1, 3) for n in range(5)] + [("fix", v, n) for v in (4, 5, 6) for n in range(2)]
if os.environ.get("XT_A21_FIX"):                 # Round 99 sweep: fixed commands only, 2 noise seeds
    JOBS = [("fix", float(v), n) for v in os.environ["XT_A21_FIX"].split(",") for n in range(2)]


def run(label, pol, kind, arg, ns):
    name = f"{label}_{kind}{arg}_n{ns}"
    out = os.path.join(OUT, name)
    if not os.path.exists(os.path.join(out, "metrics.json")):
        cmd = [PY, "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--name", name, "--leg-curve", "measured",
               "--no-plot", "--seed", "0", "--noise-seed", str(ns), "--obs-noise", "1", "--heading-hold", "line", "--out", out]
        if kind == "dash":
            cmd += ["--cmd-vel", "max", "0", "0", "--distance", "100", "--settle-s", str(arg), "--duration", "40"]
        else:
            cmd += ["--cmd-vel", str(arg), "0", "0", "--settle-s", "1", "--duration", "10"]
        env = {**os.environ, "PYTHONPATH": RITH, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1",
               "XT_EVAL_WHEEL_LOG": "1"}
        subprocess.run(cmd, cwd=RITH, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return label, kind, arg, ns, out


def analyse(kind, out):
    try:
        r = json.load(open(os.path.join(out, "metrics.json")))
        z = np.load(os.path.join(out, "timeseries.npz"))
    except Exception:                                       # noqa: BLE001
        return None
    m, t, vx, h = r["metrics"], z["t"], z["vx"], z["height"]
    z = dict(z)
    for k in ("wheel_force_w", "wheel_pos_w", "base_rot", "base_pos", "com_w"):   # window series: one short at the end
        if k in z and len(z[k]) < len(t):
            z[k] = np.concatenate([z[k]] + [z[k][-1:]] * (len(t) - len(z[k])))
    on = np.nonzero(z["cmd_vx"] > 0.1)[0]
    k0 = on[0] if len(on) else 0
    t0 = t[k0]
    res = {"fell": bool(m["fell"]), "self": bool(m["self_collision"]), "cot": m.get("cot_steady"),
           "leg_sat": m.get("leg_sat_frac"), "thigh_p95": m.get("thigh_tau_p95_frac"), "wheel_sat": m.get("wheel_sat_frac")}
    dt = float(np.median(np.diff(t)))
    mg = r["meta"]["mass_total_kg"] * 9.81
    has_f = "wheel_force_w" in z
    fup_all = -z["wheel_force_w"][:, :, 2] if has_f else None
    if kind == "dash":
        w = (t >= t0) & (t <= t0 + 3.0)
        n02 = int(round(0.2 / dt))

        def t_sust(v):                                      # first time vx stays >= v for 0.2 s
            ok = (t >= t0) & (vx >= v)
            run_ = np.convolve(ok.astype(int), np.ones(n02, int), "valid") >= n02
            k = np.nonzero(run_)[0]
            return float(t[k[0]] - t0) if len(k) else np.nan
        cmd = float(np.max(z["cmd_vx"]))
        pl = w & (vx >= 2.8) & (vx <= 3.4)
        res.update(t4=t_sust(4.0), t90=t_sust(0.9 * cmd), plateau=float(np.sum(pl) * dt),
                   v38=float(np.mean(vx[(t >= t0 + 3.0) & (t <= t0 + 8.0)])),
                   dip=float(np.degrees(np.max(z["pitch"][w]))), noseup=float(np.degrees(-np.min(z["pitch"][w]))),
                   hmin=float(np.min(h[w])),
                   stand_h=float(np.mean(h[(t >= t0 - 0.2) & (t < t0)])) if k0 > 5 else np.nan,
                   time100=m.get("dash_time_s") or np.nan)
        if has_f:
            fr = fup_all[:, :2].sum(1) / np.maximum(fup_all.sum(1), 1e-3)
            res["front_share_plateau"] = float(np.mean(fr[pl])) if pl.any() else np.nan
            k25 = np.nonzero((t >= t0) & (vx >= 2.5))[0]       # leg-propulsion onset: first swing after vx reaches 2.5
            sw = (t >= (t[k25[0]] if len(k25) else np.inf)) & (fup_all < 10.0).any(1)
            n04 = int(round(0.04 / dt))
            run_ = np.convolve(sw.astype(int), np.ones(n04, int), "valid") >= n04
            k = np.nonzero(run_)[0]
            res["t_first_swing"] = float(t[k[0]] - t0) if len(k) else np.nan
        return res
    if not has_f:
        return res
    mv = t >= t0 + 1.0
    F = -z["wheel_force_w"][mv]
    fup = F[:, :, 2]
    rel = np.einsum("tji,tkj->tki", z["base_rot"][mv], z["wheel_pos_w"][mv] - z["base_pos"][mv][:, None, :])
    e_x = np.sign(NOM[:, 0]) * (NOM[:, 0] - rel[..., 0])
    e_y = np.sign(NOM[:, 1]) * (NOM[:, 1] - rel[..., 1])
    loaded = fup > 10.0
    lam = np.clip(fup / mg, 0, 0.5) * loaded
    px = np.clip((e_x - 0.060) / 0.040, 0, 2) ** 2
    py = np.clip((e_y - 0.025) / 0.040, 0, 2) ** 2
    Pw = z["wheel_pos_w"][mv]
    d = np.stack([np.linalg.norm(Pw[:, a] - Pw[:, b], axis=1) for a, b in SIDE_PAIRS], axis=1)
    fa = np.stack([rel[:, 0, 0] - rel[:, 2, 0], rel[:, 1, 0] - rel[:, 3, 0]], 1)        # same-side fore-aft (FL-RL, FR-RR)
    swing_pair = np.stack([~loaded[:, a] | ~loaded[:, b] for a, b in SIDE_PAIRS], 1)
    air = ~loaded.any(1)
    runs, c = [], 0
    for a_ in air:
        if a_:
            c += 1
        elif c:
            runs.append(c * dt)
            c = 0
    runs = np.array(runs or [0.0])
    ex_raw, ey_raw = (e_x - 0.060) / 0.040, (e_y - 0.025) / 0.040
    res.update(clip_x=float(np.mean(ex_raw[loaded] >= 2.0)) if loaded.any() else np.nan,
               clip_y=float(np.mean(ey_raw[loaded] >= 2.0)) if loaded.any() else np.nan,
               v_last5=float(np.mean(vx[t >= t[-1] - 5.0])))
    res.update(vx=float(np.mean(vx[mv])),
               inx_med=1000 * float(np.median(e_x[loaded])) if loaded.any() else np.nan,
               inx_p95=1000 * float(np.percentile(e_x[loaded], 95)) if loaded.any() else np.nan,
               iny_med=1000 * float(np.median(e_y[loaded])) if loaded.any() else np.nan,
               iny_p95=1000 * float(np.percentile(e_y[loaded], 95)) if loaded.any() else np.nan,
               cost=float(np.mean((lam * px).sum(1) * 0.15 + (lam * py).sum(1) * 0.05)),
               cost_x=float(np.mean((lam * px).sum(1) * 0.15)), cost_y=float(np.mean((lam * py).sum(1) * 0.05)),
               track_f=1000 * float(np.median(rel[:, 0, 1] - rel[:, 1, 1])),
               track_r=1000 * float(np.median(rel[:, 2, 1] - rel[:, 3, 1])),
               fa_p5=1000 * float(np.percentile(fa, 5)), fa_med=1000 * float(np.median(fa)),
               fa_p95=1000 * float(np.percentile(fa, 95)),
               stance_med=1000 * float(np.nanmedian(_stance_runs(loaded, dt))),
               land_p99=float(np.percentile(fup.sum(1) / mg, 99)),
               vy_mean=float(np.mean(z["vy"][mv])) if "vy" in z else np.nan,
               flight=float(np.mean(air)), flight_p95=float(np.percentile(runs, 95)), flight_max=float(runs.max()),
               land_p95=float(np.percentile(fup.sum(1) / mg, 95)),
               gap_p1=1000 * float(np.percentile(d, 1)), gap_min=1000 * float(d.min()),
               clear_min=1000 * float(d.min() - 2 * R_WHEEL),
               gap_swing_min=1000 * float(d[swing_pair].min()) if swing_pair.any() else np.nan)
    return res


def _stance_runs(loaded, dt):
    out = []
    for j in range(loaded.shape[1]):
        c = 0
        for a_ in loaded[:, j]:
            if a_:
                c += 1
            elif c:
                out.append(c * dt)
                c = 0
    return np.array(out or [np.nan])


def agg(rows, key):
    v = np.array([r[key] for r in rows if key in r and r[key] is not None], dtype=float)
    v = v[np.isfinite(v)]
    return (float(v.mean()), float(v.std()), len(v)) if len(v) else (np.nan, np.nan, 0)


os.makedirs(OUT, exist_ok=True)
with cf.ThreadPoolExecutor(6) as ex:
    futs = [ex.submit(run, lab, pol, k, a, n) for lab, pol in POL.items() for k, a, n in JOBS]
    done = [f.result() for f in futs]
res = {}
for lab, kind, arg, ns, out in done:
    a = analyse(kind, out)
    if a is not None:
        res.setdefault(lab, {}).setdefault(f"{kind}{arg}", []).append(a)
for lab, g in res.items():
    json.dump(g, open(os.path.join(OUT, f"summary_{lab}.json"), "w"), indent=1, default=float)
    print(f"== {lab}")
    for grp, rows in g.items():
        keys = ("t4", "t90", "plateau", "t_first_swing", "front_share_plateau", "dip", "noseup", "hmin", "stand_h", "v38",
                "time100", "cot") if grp.startswith("dash") else \
            ("vx", "v_last5", "clip_x", "clip_y", "inx_med", "inx_p95", "iny_med", "iny_p95", "cost", "cost_x", "cost_y", "track_f", "track_r", "fa_p5",
             "fa_med", "fa_p95", "stance_med", "land_p99", "vy_mean", "flight", "flight_p95", "flight_max", "land_p95", "gap_p1", "gap_min", "clear_min",
             "gap_swing_min", "cot", "leg_sat", "thigh_p95", "wheel_sat")
        s = " ".join(f"{k}={agg(rows, k)[0]:.3g}±{agg(rows, k)[1]:.2g}" for k in keys)
        miss = sum(1 for r in rows if grp.startswith("dash") and not np.isfinite(r.get("t4", np.nan)))
        print(f"  {grp:6s} n={len(rows)} fell={sum(r['fell'] for r in rows)} self={sum(r['self'] for r in rows)}"
              f" no4={miss} {s}")
    gl = [r for k, rows in g.items() if k.startswith("fix") for r in rows if "gap_min" in r]
    if gl:
        print(f"  stance gap_min worst {min(r['gap_min'] for r in gl):.0f} mm")
