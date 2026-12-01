"""Mars (1 Dec, team lead: "analyse properly many cases of obstacles (10 cm blocks) with payload 10 kg at various
positions, analyse all failure cases"). 100 m runs over one terrain at the top command, line hold, measured leg curve,
flipped braking (set XT_LEG_BRAKE=mirror), sensor noise on, for every payload case x terrain seed x noise seed.
Each run is analysed in the worker and its time series deleted (disk): one JSON line per run in <out>/runs.jsonl.

Payload cases (battery group C wording: --com-shift moves the WHOLE robot's centre of mass):
  none 0 kg | p0 10 kg centred | x+7 / x-7 / y+7 / y-7 (7 cm) | z+14 | corner (7, 7, 14 cm) | xt = 10 kg AT (5, 5, 10) cm
  in the base frame (the organiser's payload test)
Usage: python tools/pb_blocks.py <out dir> <label>=<abs path to model_jit.pt> [...]
  env PB_TERR=blocks PB_H=0.10 PB_CMD=max PB_TS="0 1 2 3 4 5" PB_NS="0 1 2" PB_CASES="none p0 ..." XT_JOBS=16
"""
import concurrent.futures as cf
import json
import os
import subprocess
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
_argv, sys.argv = sys.argv, sys.argv[:1]
import yaw_gate as yg  # noqa: E402
sys.argv = _argv

OUT = os.path.abspath(sys.argv[1])
POL = dict(a.split("=", 1) for a in sys.argv[2:])
RITH, PY = yg.RITH, yg.PY
JOBS = int(os.environ.get("XT_JOBS", "16"))
TERR, H, CMD = os.environ.get("PB_TERR", "blocks"), os.environ.get("PB_H", "0.10"), os.environ.get("PB_CMD", "max")
TS = os.environ.get("PB_TS", "0 1 2 3 4 5").split()
NS = os.environ.get("PB_NS", "0 1 2").split()
ALL = {"none": [], "p0": ["--payload-kg", "10", "--com-shift", "0", "0", "0"],
       "x+7": ["--payload-kg", "10", "--com-shift", "0.07", "0", "0"], "x-7": ["--payload-kg", "10", "--com-shift", "-0.07", "0", "0"],
       "y+7": ["--payload-kg", "10", "--com-shift", "0", "0.07", "0"], "y-7": ["--payload-kg", "10", "--com-shift", "0", "-0.07", "0"],
       "z+14": ["--payload-kg", "10", "--com-shift", "0", "0", "0.14"], "corner": ["--payload-kg", "10", "--com-shift", "0.07", "0.07", "0.14"],
       "xt": ["--payload-kg", "10", "--payload-pos", "0.05", "0.05", "0.10"]}
CASES = os.environ.get("PB_CASES", " ".join(ALL)).split()
LEG = ("FL", "FR", "RL", "RR")


def trace(z, k, n=15, step=5):
    """the last n samples before index k, every `step` ticks (0.1 s): speed, roll, pitch, height"""
    idx = list(range(max(k - n * step, 0), k + 1, step))
    return dict(vx=[round(float(z["vx"][i]), 2) for i in idx], roll=[round(float(np.degrees(z["roll"][i])), 1) for i in idx],
                pitch=[round(float(np.degrees(z["pitch"][i])), 1) for i in idx], h=[round(float(z["height"][i]), 3) for i in idx])


def analyse(lab, case, ts, ns, out):
    r = dict(label=lab, case=case, ts=int(ts), ns=int(ns))
    try:
        mj = json.load(open(os.path.join(out, "metrics.json")))
        z = np.load(os.path.join(out, "timeseries.npz"))
    except Exception as e:                                         # noqa: BLE001
        r.update(result="no result", err=str(e)[:80])
        return r
    me = mj["metrics"]
    t = z["t"]
    k0 = int(np.argmax(z["cmd_vx"] > 0.1))
    t = t - t[k0]
    vx, pr = z["vx"], z["progress"] - z["progress"][k0]
    fell, selfc = bool(me.get("fell")), bool(me.get("self_collision"))
    done = bool(me.get("completed"))
    res = "fall" if fell else ("self" if selfc else ("clean" if done else "stuck"))
    wm = z["jvel"][:, 3::4].mean(axis=1)
    s = slice(k0, len(t))
    r.update(result=res, cause=str(me.get("fall_cause")), t_end=round(float(t[-1]), 2), dist=round(float(pr[-1]), 1),
             time100=me.get("dash_time_s"), vmean=round(float(vx[s].mean()), 2), vmax=round(float(vx[s].max()), 2),
             slow=round(float((vx[s] < 1.5).mean()), 3), fast=round(float((vx[s] > 3.6).mean()), 3),
             ymax=round(float(np.abs(z["py"][s] - z["py"][k0]).max()), 2) if "py" in z.files else None,
             wzsat=round(float((np.abs(z["cmd_wz"][s]) > 0.95).mean()), 3), clr=me.get("min_clearance_m"),
             pairs=mj.get("contacts", {}).get("self_pairs"), body=bool(me.get("body_contact")),
             rollmax=round(float(np.degrees(np.abs(z["roll"][s])).max()), 1), pitchmax=round(float(np.degrees(z["pitch"][s]).max()), 1),
             pitchmin=round(float(np.degrees(z["pitch"][s]).min()), 1))
    sc = z["self_contacts"] if "self_contacts" in z.files else np.zeros(len(t))
    ks = np.nonzero(sc[k0:] > 0)[0]
    if len(ks):
        k = k0 + int(ks[0])
        q = z["jpos"][k]
        r["selfev"] = dict(t=round(float(t[k]), 2), x=round(float(pr[k]), 1), v=round(float(vx[k]), 2), v05=round(float(vx[max(k - 25, 0)]), 2),
                           wm=round(float(wm[k]), 1), roll=round(float(np.degrees(z["roll"][k])), 1), pitch=round(float(np.degrees(z["pitch"][k])), 1),
                           hip=np.degrees(q[0::4]).round(0).tolist(), thigh=np.degrees(q[1::4]).round(0).tolist(), knee=np.degrees(q[2::4]).round(0).tolist(),
                           n=int((np.diff((sc[k0:] > 0).astype(int)) == 1).sum() + 1), trace=trace(z, k))
    if fell or res == "stuck":
        k = len(t) - 1
        k1 = max(k - 50, 0)                                        # 1 s before the end
        r["endev"] = dict(t=round(float(t[k]), 2), x=round(float(pr[k]), 1), v1=round(float(vx[k1]), 2), v=round(float(vx[k]), 2),
                          roll1=round(float(np.degrees(z["roll"][k1])), 1), roll=round(float(np.degrees(z["roll"][k])), 1),
                          pitch1=round(float(np.degrees(z["pitch"][k1])), 1), pitch=round(float(np.degrees(z["pitch"][k])), 1),
                          wm1=round(float(wm[k1]), 1), cmdwz=round(float(z["cmd_wz"][k1]), 2), trace=trace(z, k, n=20))
    return r


def run(job):
    lab, pol, case, ts, ns = job
    out = os.path.join(OUT, lab, f"{case}__t{ts}__n{ns}".replace("+", "p").replace("-", "m"))
    a = [PY, "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--name", "pb", "--out", out, "--noise-seed", ns, "--seed", ts, "--leg-curve", "measured",
         "--no-plot", "--obs-noise", "1", "--cmd-vel", CMD, "0", "0", "--distance", "100", "--heading-hold", "line", "--terrain", TERR,
         "--terrain-height", H] + ALL[case]
    env = {**os.environ, "PYTHONPATH": RITH, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1", "PYTHONUTF8": "1"}
    os.makedirs(os.path.dirname(out), exist_ok=True)
    with open(out + ".log", "w") as lg:
        subprocess.run(a, cwd=RITH, env=env, stdout=lg, stderr=subprocess.STDOUT)
    r = analyse(lab, case, ts, ns, out)
    for f in ("timeseries.npz",):                                  # keep the disk free
        try:
            os.remove(os.path.join(out, f))
        except OSError:
            pass
    if r.get("result") != "no result":
        try:
            os.remove(out + ".log")
        except OSError:
            pass
    return r


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    jobs = [(lab, pol, c, ts, ns) for lab, pol in POL.items() for c in CASES for ts in TS for ns in NS]
    with cf.ThreadPoolExecutor(max_workers=JOBS) as ex, open(os.path.join(OUT, "runs.jsonl"), "a") as fo:
        for r in ex.map(run, jobs):
            fo.write(json.dumps(r) + "\n")
            fo.flush()
    print(f"PB_DONE {len(jobs)} runs: terrain {TERR} {H} m, command {CMD}, cases {' '.join(CASES)}")
