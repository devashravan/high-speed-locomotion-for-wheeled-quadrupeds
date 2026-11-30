"""Laptop (30 Nov night, the team lead: "more robust on obstacles ... the 10 cm blocks course"): where and how a policy fails
on the evaluator's blocks course (100 m at the top command, heading hold, measured leg curve, flipped braking, noise).
Per run: finished / fell / self-contact; for the FIRST self-contact: time, distance, trunk speed, pair, mean wheel
speed, roll / pitch, same-side wheel distance, leg angles; then the number of contact episodes over the run.
Usage: python blocks_diag.py <label>=<jit> [...]   env BD_TS="0 1 2" (terrain seeds), BD_NS="0 1" (noise seeds),
       BD_JOBS=3, BD_TERR=blocks, BD_H=0.10, BD_CMD=max """
import concurrent.futures as cf
import glob
import json
import os
import subprocess
import sys

import mujoco
import numpy as np

EV = r"D:\inter iit\rith-eval-local"
PY = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\.venv\Scripts\python.exe"
DEPLOY = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\runs\m3_2380\deploy.yaml"
POL = dict(a.split("=", 1) for a in sys.argv[1:])
TS, NS = os.environ.get("BD_TS", "0 1 2").split(), os.environ.get("BD_NS", "0 1").split()
TERR, H, CMD = os.environ.get("BD_TERR", "blocks"), os.environ.get("BD_H", "0.10"), os.environ.get("BD_CMD", "max")
m = mujoco.MjModel.from_xml_path(os.path.join(EV, "xterra_loco", "mjlab", "assets", "dhav1w", "xmls", "dhav1w.xml"))
d = mujoco.MjData(m)
LEGS = ("FL", "FR", "RL", "RR")
ADR = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{l}_{p}_joint")] for l in LEGS for p in ("hip", "thigh", "calf", "wheel")]
WB = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{l}_wheel") for l in LEGS]


def gaps(q):
    d.qpos[:] = m.qpos0
    d.qpos[ADR] = q
    mujoco.mj_kinematics(m, d)
    p = np.array([d.xpos[b] for b in WB])
    return 1000 * np.linalg.norm(p[0] - p[2]), 1000 * np.linalg.norm(p[1] - p[3])


def run(job):
    lab, pol, ts, ns = job
    out = os.path.join(EV, "out", f"bd_{lab}_{TERR}{H}_t{ts}_n{ns}_c{CMD}")
    f = glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True)
    if not f:
        a = [PY, "-W", "ignore", "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--deploy-cfg", DEPLOY, "--name", "bd", "--leg-curve", "measured",
             "--obs-noise", "1", "--noise-seed", ns, "--seed", ts, "--no-plot", "--out", out, "--cmd-vel", CMD, "0", "0", "--distance", "100",
             "--heading-hold", "line", "--terrain", TERR, "--terrain-height", H]
        env = {**os.environ, "PYTHONPATH": EV, "XT_LEG_BRAKE": "mirror", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "2"}
        subprocess.run(a, cwd=EV, env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
        f = glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True)
    if not f:
        return lab, ts, ns, None
    z = np.load(f[0])
    mj = json.load(open(os.path.join(os.path.dirname(f[0]), "metrics.json")))
    me = mj["metrics"]
    t = z["t"]
    k0 = int(np.argmax(z["cmd_vx"] > 0.1))
    t = t - t[k0]
    pr = z["progress"] - z["progress"][k0]
    vx = z["vx"]
    wm = z["jvel"][:, 3::4].mean(axis=1)
    sc = z["self_contacts"]
    r = dict(fin=bool(me.get("completed")), fell=bool(me.get("fell")), cause=str(me.get("fall_cause")), selfc=bool(me.get("self_collision")), time=me.get("dash_time_s"),
             pairs=mj.get("contacts", {}).get("self_pairs"), vmean=float(vx[k0:].mean()), vmax=float(vx[k0:].max()), end=float(pr[-1]))
    ks = np.nonzero(sc[k0:] > 0)[0]
    if len(ks):
        k = k0 + int(ks[0])
        g = gaps(z["jpos"][k])
        gb = gaps(z["jpos"][max(k - 5, 0)])
        r["first"] = dict(t=float(t[k]), x=float(pr[k]), v=float(vx[k]), v05=float(vx[max(k - 25, 0)]), wm=float(wm[k]), roll=float(np.degrees(z["roll"][k])),
                          pitch=float(np.degrees(z["pitch"][k])), gapL=g[0], gapR=g[1], gapL01=gb[0], gapR01=gb[1],
                          thigh=np.degrees(z["jpos"][k, 1::4]).round(0).tolist(), knee=np.degrees(z["jpos"][k, 2::4]).round(0).tolist(),
                          cmdw=float(z["cmd_wz"][k]), nev=int((np.diff((sc[k0:] > 0).astype(int)) == 1).sum() + 1))
    return lab, ts, ns, r


jobs = [(lab, pol, ts, ns) for lab, pol in POL.items() for ts in TS for ns in NS]
with cf.ThreadPoolExecutor(max_workers=int(os.environ.get("BD_JOBS", "3"))) as ex:
    res = list(ex.map(run, jobs))
for lab in POL:
    rs = [(ts, ns, r) for l, ts, ns, r in res if l == lab and r is not None]
    ok = sum(1 for _, _, r in rs if r["fin"] and not r["fell"] and not r["selfc"])
    print(f"== {lab}: {TERR} {H} m, command {CMD}: clean {ok} of {len(rs)} | falls {sum(r['fell'] for _, _, r in rs)} | self-contact runs {sum(r['selfc'] for _, _, r in rs)}")
    for ts, ns, r in rs:
        state = "clean" if (r["fin"] and not r["fell"] and not r["selfc"]) else ("FELL " + r["cause"] if r["fell"] else ("SELF" if r["selfc"] else "not finished"))
        s = f"   terrain {ts} noise {ns}: {state}, time {r['time']}, mean speed {r['vmean']:.2f}, max {r['vmax']:.2f}, reached {r['end']:.0f} m"
        if "first" in r:
            q = r["first"]
            s += (f"\n        first self-contact at {q['t']:.2f} s, {q['x']:.1f} m, speed {q['v']:.2f} (0.5 s before {q['v05']:.2f}), mean wheel speed {q['wm']:.0f} rad/s, roll {q['roll']:+.0f} pitch {q['pitch']:+.0f} deg, "
                  f"wheel distance L / R {q['gapL']:.0f} / {q['gapR']:.0f} mm (0.1 s before {q['gapL01']:.0f} / {q['gapR01']:.0f}), thigh deg {q['thigh']}, knee deg {q['knee']}, yaw cmd {q['cmdw']:+.2f}, "
                  f"contact episodes {q['nev']}, pairs {r['pairs']}")
        print(s)
print("BLOCKS_DIAG_DONE")
