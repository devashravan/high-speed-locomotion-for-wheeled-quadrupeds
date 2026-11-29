"""W3B diagnostics for ChatGPT Round 91 (26 Nov, the team lead's three remaining failures). Judge-style evaluator, measured law,
obs-noise 1, noise seeds 0-2, W3B @587 with deploy caps 6.0 / 6.5 / 7.0.
  A) 100 m dash at max command per cap: held / peak speed, 100 m time, launch dip.
  B) wheel speed: per run max |wheel joint velocity| and share of time above 40 / 45 rad/s, with what the robot was doing
     at the max (vx, airborne-ish = total vertical GRF < 30 N, the wheel's own command), from the logged jvel / actions.
  C) turning at speed: 12 s at (vx, 0, wz) for (2,0,1), (3,0,1), (4,0,1), (4,0,0.5), (5,0,0.5), (3,0,-1): held vx and wz
     (last 6 s), lateral body speed (sideslip), wheel slip mean, hip ab/ad range, share of time with < 4 wheels
     loaded (stepping), leg joint speed RMS.
Usage (Mars): w3b_diag.py <out_dir>"""
import concurrent.futures as cf
import json
import os
import subprocess
import sys

import numpy as np

OUT = os.path.abspath(sys.argv[1])
RITH, PY = os.path.expanduser("~/claude_stab/rith"), os.path.expanduser("~/venvs/dhav/bin/python")
CK = os.path.expanduser("~/claude_stab/ckpt")
PKG = {6.0: f"{CK}/pkg_w3b_587_c60/model_587_jit.pt", 6.5: f"{CK}/pkg_w3b_587_c65/model_jit.pt",
       7.0: f"{CK}/pkg_w3b_587_c70/model_jit.pt"}
WHEEL = [3, 7, 11, 15]
TURNS = [(2, 0, 1), (3, 0, 1), (4, 0, 1), (4, 0, 0.5), (5, 0, 0.5), (3, 0, -1)]


def run(name, pol, args, s):
    out = os.path.join(OUT, f"{name}_s{s}")
    if not os.path.exists(os.path.join(out, "metrics.json")):
        cmd = [PY, "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--name", "diag", "--leg-curve", "measured",
               "--no-plot", "--seed", "0", "--noise-seed", str(s), "--obs-noise", "1", "--out", out] + args
        env = {**os.environ, "PYTHONPATH": RITH, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1"}
        subprocess.run(cmd, cwd=RITH, env=env, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return name, out


jobs = []
for cap, pol in PKG.items():
    jobs += [(f"dash_c{cap}", pol, ["--cmd-vel", "max", "0", "0", "--distance", "100", "--heading-hold", "line"])]
for vx, vy, wz in TURNS:
    jobs += [(f"turn_{vx}_{wz}", PKG[6.0], ["--cmd-vel", str(vx), str(vy), str(wz), "--duration", "12"])]
os.makedirs(OUT, exist_ok=True)
with cf.ThreadPoolExecutor(8) as ex:
    res = [f.result() for f in [ex.submit(run, n, p, a, s) for n, p, a in jobs for s in range(3)]]

rows = {}
for name, out in res:
    try:
        m = json.load(open(os.path.join(out, "metrics.json")))["metrics"]
        z = np.load(os.path.join(out, "timeseries.npz"))
    except Exception as e:                                       # noqa: BLE001
        print("failed", out, e)
        continue
    t, vx, vy, wz, jv = z["t"], z["vx"], z["vy"], z["wz"], z["jvel"]
    cv = z["cmd_vx"]
    t0 = t[np.nonzero(np.abs(cv) > 0.1)[0][0]]
    wv = np.abs(jv[:, WHEEL])
    i, w = np.unravel_index(np.argmax(wv), wv.shape)
    grf = z["grf_total"] if "grf_total" in z.files else np.full_like(t, np.nan)
    r = dict(fell=float(bool(m.get("fell"))), sc=float(bool(m.get("self_collision"))),
             wmax=float(wv.max()), w40=float((wv > 40).mean()), w45=float((wv > 45).mean()),
             wmax_vx=float(vx[i]), wmax_grf=float(grf[i]), wmax_cmd=float(z["actions"][i, WHEEL[w]] * 5.0)
             if "actions" in z.files else np.nan)
    if name.startswith("dash"):
        p = np.degrees(z["pitch"][(t >= t0) & (t < t0 + 2.5)])
        r.update(held=m.get("vx_held") or np.nan, peak=m.get("vx_peak") or np.nan, dash=m.get("dash_time_s") or np.nan,
                 dip=float(p.max()))
    else:
        late = t >= t[-1] - 6.0
        hips = np.degrees(jv[late][:, [0, 4, 8, 12]])
        jp = z["jpos"]
        r.update(vxh=float(vx[late].mean()), wzh=float(wz[late].mean()), vyh=float(np.abs(vy[late]).mean()),
                 slip=float(m.get("wheel_slip_mean") or np.nan),
                 hip_rng=float(np.degrees(jp[late][:, [0, 4, 8, 12]].max(0) - jp[late][:, [0, 4, 8, 12]].min(0)).mean()),
                 legspd=float(np.sqrt((jv[late][:, [1, 2, 5, 6, 9, 10, 13, 14]] ** 2).mean())),
                 grf_min=float(np.percentile(grf[late], 5)) if np.isfinite(grf).all() else np.nan)
    rows.setdefault(name, []).append(r)

print("A) DASH (3 noisy seeds): cap | held | peak | 100 m | dip | wheel max rad/s, share >40 / >45 | falls sc")
for cap in PKG:
    a = rows.get(f"dash_c{cap}", [])
    if a:
        g = lambda k: np.nanmean([x[k] for x in a])  # noqa: E731
        print(f"  {cap:.1f} | {g('held'):.2f} | {np.nanmax([x['peak'] for x in a]):.2f} | {g('dash'):.2f} | {g('dip'):.1f} | "
              f"{np.max([x['wmax'] for x in a]):.1f}, {100 * g('w40'):.0f} % / {100 * g('w45'):.1f} % | "
              f"{sum(x['fell'] for x in a):.0f} {sum(x['sc'] for x in a):.0f}")
print("B) at the wheel-speed maximum (dash, cap 6.0, seed 0..2): vx, total vertical GRF (N), that wheel's command (rad/s)")
for x in rows.get("dash_c6.0", []):
    print(f"  wmax {x['wmax']:.1f} at vx {x['wmax_vx']:.2f}, GRF {x['wmax_grf']:.0f}, wheel cmd {x['wmax_cmd']:.1f}")
print("C) TURNING, 12 s, last 6 s (3 seeds): cmd | vx held | wz held | |vy| | wheel slip | hip range deg | leg joint "
      "speed RMS rad/s | GRF p5 (N) | wheel max / >45 % | falls sc")
for vx_, vy_, wz_ in TURNS:
    a = rows.get(f"turn_{vx_}_{wz_}", [])
    if a:
        g = lambda k: np.nanmean([x[k] for x in a])  # noqa: E731
        print(f"  ({vx_}, 0, {wz_}) | {g('vxh'):.2f} | {g('wzh'):.2f} | {g('vyh'):.2f} | {g('slip'):.3f} | "
              f"{g('hip_rng'):.1f} | {g('legspd'):.2f} | {g('grf_min'):.0f} | {np.max([x['wmax'] for x in a]):.1f} / "
              f"{100 * g('w45'):.1f} | {sum(x['fell'] for x in a):.0f} {sum(x['sc'] for x in a):.0f}")
