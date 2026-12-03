"""Objective 3 baseline (3 Dec): stance geometry and cost of transport of a policy package.
Evaluator (MuJoCo CPU), measured leg curve, flipped braking, sensor noise 1, seeds 0 and 1; steady window t >= 4 s.
Per scenario:
  hip     per-leg hip side angle (rad -> deg, + = joint positive), steady mean and p95 of |angle|
  wheel x per-leg wheel-centre position along the body x axis relative to the whole-robot centre of mass (mm, FK with
          the base fixed; + = ahead of the COM), steady mean
  track   lateral distance between the left and right wheel centres, front and rear (mm), steady mean
  gap     same-side front-rear wheel-centre distance, min over the run (mm)
  cot     evaluator's cot_steady (mechanical: sum |tau dq| / (m g v)), power_mean_W, achieved vx
Usage: python stance_base.py <label> <pkg_dir>"""
import glob, json, os, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import mujoco
import numpy as np

PY = r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\.venv\Scripts\python.exe"
EV = r"D:\inter iit\rith-eval-local"
XML = os.path.join(EV, "xterra_loco", "mjlab", "assets", "dhav1w", "xmls", "dhav1w.xml")
HERE = os.path.dirname(os.path.abspath(__file__))
lab, pkg = sys.argv[1], os.path.abspath(sys.argv[2])
SC = {"v1": ["--cmd-vel", "1", "0", "0"], "v3": ["--cmd-vel", "3", "0", "0"], "v5": ["--cmd-vel", "5", "0", "0"],
      "v7": ["--cmd-vel", "7", "0", "0"], "yaw": ["--cmd-vel", "0", "0", "1"], "side": ["--cmd-vel", "0", "0.5", "0"]}
SEEDS = ("0", "1")
LEGS = ("FL", "FR", "RL", "RR")
m = mujoco.MjModel.from_xml_path(XML); d = mujoco.MjData(m)
adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{l}_{p}_joint")] for l in LEGS for p in ("hip", "thigh", "calf", "wheel")]
wid = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{l}_wheel") for l in LEGS]


def fk(q):
    """Wheel centres in the base frame minus the whole-robot COM (base frame), for each row of joint angles."""
    out = np.zeros((len(q), 4, 3))
    for i, row in enumerate(q):
        d.qpos[:] = m.qpos0; d.qpos[adr] = row
        mujoco.mj_kinematics(m, d); mujoco.mj_comPos(m, d)
        com = d.subtree_com[0].copy()
        base = d.xpos[1].copy(); R = d.xmat[1].reshape(3, 3)
        for k, b in enumerate(wid):
            out[i, k] = R.T @ (d.xpos[b] - com)
    return out


def run(job):
    sc, s = job
    out = os.path.join(HERE, "runs", lab, f"{sc}_s{s}")
    f = glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True)
    if not f:
        cmd = [PY, "-W", "ignore", "scripts/eval_scenario_dhav1w.py", "--policy", os.path.join(pkg, "final.pt"), "--deploy-cfg",
               os.path.join(pkg, "deploy.yaml"), "--name", sc, "--seed", s, "--noise-seed", s, "--obs-noise", "1",
               "--leg-curve", "measured", "--no-plot", "--out", out, "--duration", "10"] + SC[sc]
        if sc.startswith("v"):
            cmd += ["--heading-hold", "heading"]
        subprocess.run(cmd, cwd=EV, env={**os.environ, "PYTHONPATH": EV, "XT_LEG_BRAKE": "mirror", "OMP_NUM_THREADS": "2"},
                       capture_output=True)
        f = glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True)
    z = np.load(f[0]); me = json.load(open(glob.glob(os.path.join(out, "**", "metrics.json"), recursive=True)[0]))["metrics"]
    t = z["t"]; w = t >= 4.0
    q = z["jpos"]
    W = fk(q[w][::5])
    Wall = fk(q[::5])
    hip = np.degrees(q[w][:, [0, 4, 8, 12]])
    gap = min(np.linalg.norm(Wall[:, 0] - Wall[:, 2], axis=1).min(), np.linalg.norm(Wall[:, 1] - Wall[:, 3], axis=1).min())
    return job, dict(hip_mean=hip.mean(0).tolist(), hip_p95=np.percentile(np.abs(hip), 95, axis=0).tolist(),
                     wx=(1000 * W[:, :, 0].mean(0)).tolist(), track_f=float(1000 * np.abs(W[:, 0, 1] - W[:, 1, 1]).mean()),
                     track_r=float(1000 * np.abs(W[:, 2, 1] - W[:, 3, 1]).mean()), gap=float(1000 * gap),
                     cot=me.get("cot_steady"), power=me.get("power_mean_W"), vx=float(z["vx"][w].mean()),
                     wz=float(z["wz"][w].mean()), vy=float(z["vy"][w].mean()), fell=bool(me.get("fell")),
                     selfc=bool(me.get("self_collision")))


jobs = [(sc, s) for sc in SC for s in SEEDS]
with ThreadPoolExecutor(2) as ex:
    res = list(ex.map(run, jobs))
R = {f"{sc}_s{s}": r for (sc, s), r in res}
json.dump(R, open(os.path.join(HERE, f"stance_{lab}.json"), "w"), indent=1)
print(f"== {lab}, mean of seeds {SEEDS}, steady t >= 4 s")
print(f"{'scen':5s} | {'hip side deg FL FR RL RR (mean / p95 |.|)':44s} | {'wheel x vs COM mm FL FR RL RR':30s} | track F/R mm | gap mm | cot  power W | achieved")
for sc in SC:
    rr = [R[f"{sc}_s{s}"] for s in SEEDS]
    a = lambda k: np.mean([r[k] for r in rr], axis=0)
    hm, hp, wx = a("hip_mean"), a("hip_p95"), a("wx")
    print(f"{sc:5s} | " + " ".join(f"{x:+5.1f}/{y:4.1f}" for x, y in zip(hm, hp)) + " | " + " ".join(f"{x:+6.0f}" for x in wx)
          + f" | {a('track_f'):4.0f}/{a('track_r'):4.0f} | {min(r['gap'] for r in rr):5.0f} | {np.nanmean([r['cot'] or np.nan for r in rr]):.2f} {a('power'):6.0f}"
          + f" | vx {a('vx'):.2f} vy {a('vy'):.2f} wz {a('wz'):.2f}" + ("  FELL" if any(r["fell"] for r in rr) else "") + ("  SELF" if any(r["selfc"] for r in rr) else ""))
