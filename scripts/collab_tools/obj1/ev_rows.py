"""Objective 1 baseline, evaluator side (MuJoCo CPU, laptop evaluator copy): the same rows as mj_rows.py.
Flat, no sensor noise, fixed latency, measured leg curve with flipped braking, 1 s settle (the evaluator's own) then
10 s at the command. Metrics on the same windows: signed peak over [0, 10) s after onset, mean over [6, 10) s.
Usage: python ev_rows.py <pkg_dir> <out.json> [--lat-ms 0] [--tag name]"""
import argparse, glob, json, os, subprocess
from concurrent.futures import ThreadPoolExecutor
import numpy as np

PY = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\.venv\Scripts\python.exe"
EV = r"D:\inter iit\rith-eval-local"
HERE = os.path.dirname(os.path.abspath(__file__))
ROWS = "stand:0,0,0;vx1:1,0,0;vx4:4,0,0;vx7:7,0,0;vxm1:-1,0,0;vy05:0,0.5,0;wz1:0,0,1"
ap = argparse.ArgumentParser()
ap.add_argument("pkg"); ap.add_argument("out"); ap.add_argument("--lat-ms", default="0"); ap.add_argument("--tag", default="x")
ap.add_argument("--rows", default=ROWS); ap.add_argument("--rep", default="0")
a = ap.parse_args()
rows = [(r.split(":")[0], r.split(":")[1].split(",")) for r in a.rows.split(";")]


def run(row):
    nm, c = row
    out = os.path.join(HERE, "ev", f"{a.tag}_{nm}_l{a.lat_ms}_r{a.rep}")
    f = glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True)
    if not f:
        cmd = [PY, "-W", "ignore", "scripts/eval_scenario_dhav1w.py", "--policy", os.path.join(a.pkg, "final.pt"),
               "--deploy-cfg", os.path.join(a.pkg, "deploy.yaml"), "--name", nm, "--seed", "0", "--leg-curve", "measured",
               "--obs-noise", "0", "--no-plot", "--out", out, "--cmd-vel", *c, "--duration", "10", "--latency-ms", a.lat_ms]
        env = {**os.environ, "PYTHONPATH": EV, "XT_LEG_BRAKE": "mirror", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "2"}
        r = subprocess.run(cmd, cwd=EV, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        f = glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True)
        if not f:
            return nm, {"err": (r.stderr or r.stdout)[-300:]}
    z = np.load(f[0]); t = z["t"]
    cv = np.stack([z["cmd_vx"], z["cmd_vy"], z["cmd_wz"]], 1)
    cf = [float(v) for v in c]
    nz = np.nonzero(np.abs(cv).sum(1) > 1e-9)[0]
    t0 = t[nz[0]] if len(nz) else t[-1] - 10.0
    s = t - t0
    win = (s >= 0) & (s < 10.0); late = (s >= 6.0) & (s < 10.0)
    ax = int(np.argmax(np.abs(cf))) if any(cf) else 0
    key = ("vx", "vy", "wz")[ax]
    sgn = np.sign(cf[ax]) if cf[ax] != 0 else 1.0
    sig = z[key]
    mj = json.load(open(glob.glob(os.path.join(out, "**", "metrics.json"), recursive=True)[0]))["metrics"]
    return nm, dict(cmd=cf, axis=key, onset_s=float(t0), peak=float(sgn * np.max(sgn * sig[win])), late_mean=float(sig[late].mean()),
                    vx_late=float(z["vx"][late].mean()), vy_late=float(z["vy"][late].mean()), wz_late=float(z["wz"][late].mean()),
                    h_mean=float(z["height"][late].mean()), pitch_deg=float(np.degrees(z["pitch"][late].mean())),
                    fell=bool(mj.get("fell")), selfc=bool(mj.get("self_collision")),
                    clr_mm=(1000 * mj["min_clearance_m"] if mj.get("min_clearance_m") is not None else None), end=mj.get("end_reason"))


with ThreadPoolExecutor(2) as ex:
    res = dict(ex.map(run, rows))
json.dump({"pkg": a.pkg, "lat_ms": a.lat_ms, "rows": res}, open(a.out, "w"), indent=1)
for nm, r in res.items():
    if "err" in r:
        print(nm, "ERR", r["err"]); continue
    print(f"{nm:6s} peak {r['peak']:+.3f} late {r['late_mean']:+.3f} | vx {r['vx_late']:+.2f} vy {r['vy_late']:+.2f} wz {r['wz_late']:+.2f} "
          f"h {r['h_mean']:.3f} pitch {r['pitch_deg']:+.1f} onset {r['onset_s']:.2f} fell {r['fell']} self {r['selfc']} clr {r['clr_mm']}")
