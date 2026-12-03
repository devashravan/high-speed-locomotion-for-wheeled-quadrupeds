"""Objective 3 panel (autopilot, 3 Dec): stance operators (stance.py) around a parent; energy and geometry metrics.
Cells: stand (cmd 0, 8 s), v1 / v3 (straight, heading hold, 10 s), dash0 / dash20 (100 m at 7, line hold; must equal
the parent: the operators are gated off at sprint commands), yaw (0, 0, 1) and side (0, 0.5, 0) (gate off: identity
check), uneven4 (3 m/s on 4 cm uneven ground, 40 m). Measured leg curve, flipped braking, sensor noise 1.
Energy (steady window t >= 4 s; whole run for stand):
  mech_W  = mean sum |tau dq| over all 16 joints (W);  pos_W = mean sum max(tau dq, 0)
  cu      = mean sum (tau / tau_lim)^2 over all 16 (copper proxy, every motor alike); cu_legs, cu_hip, cu_thigh, cu_calf
  E(beta) = pos_W + beta x cu  for beta in BETAS (W-equivalent copper weights spanning plausible motor constants)
Geometry (steady window, FK with the base fixed): hip side angle per leg (deg, mean), wheel-minus-hip lateral offset
(mm, mean, outward +), wheel-minus-thigh fore-aft offset (mm, mean, forward +), front / rear track (mm), same-side
wheel gap min over the run (mm).
Env: S3_PY, S3_EV, S3_PARENT, S3_XML, S3_JOBS, S3_KEEP."""
import glob, hashlib, json, os, shutil, subprocess, sys
from concurrent.futures import ThreadPoolExecutor
import numpy as np

PY = os.environ.get("S3_PY", r"D:\inter iit\high-speed-locomotion-for-wheeled-quadrupeds\.venv\Scripts\python.exe")
EV = os.environ.get("S3_EV", r"D:\inter iit\rith-eval-local")
HERE = os.path.dirname(os.path.abspath(__file__))
PARENT = os.environ.get("S3_PARENT", r"D:/inter iit/collab/sub_m18s/m18v_4724")
XML = os.environ.get("S3_XML", os.path.join(EV, "xterra_loco", "mjlab", "assets", "dhav1w", "xmls", "dhav1w.xml"))
JOBS = int(os.environ.get("S3_JOBS", "2"))
KEEP = os.environ.get("S3_KEEP", "1") == "1"
ENV = {**os.environ, "PYTHONPATH": EV, "XT_LEG_BRAKE": "mirror", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1"}
PTAG = os.path.basename(os.path.normpath(PARENT))
DASH = ["--cmd-vel", "7", "0", "0", "--distance", "100", "--heading-hold", "line"]
CELLS = {"stand": ["--cmd-vel", "0", "0", "0", "--duration", "8"],
         "v1": ["--cmd-vel", "1", "0", "0", "--duration", "10", "--heading-hold", "heading"],
         "v3": ["--cmd-vel", "3", "0", "0", "--duration", "10", "--heading-hold", "heading"],
         "dash0": DASH + ["--latency-ms", "0"], "dash20": DASH + ["--latency-ms", "20"],
         "yaw": ["--cmd-vel", "0", "0", "1", "--duration", "10"], "side": ["--cmd-vel", "0", "0.5", "0", "--duration", "10"],
         "uneven4": ["--cmd-vel", "3", "0", "0", "--distance", "40", "--heading-hold", "line", "--terrain", "uneven", "--terrain-height", "0.04"]}
STAND = ["--cmd-vel", "0", "0", "0", "--duration", "8"]
CELLS.update({
    "v05": ["--cmd-vel", "0.5", "0", "0", "--duration", "10", "--heading-hold", "heading"],
    "stand_pf": STAND + ["--payload-kg", "10", "--payload-pos", "0.2", "0", "0.1"],
    "stand_pr": STAND + ["--payload-kg", "10", "--payload-pos", "-0.2", "0", "0.1"],
    "stand_up15": STAND, "stand_dn15": STAND + ["--spawn-yaw", "3.1416"],
    "stand_pushf": STAND + ["--push-force", "150", "--push-dur", "0.1", "--push-side", "front", "--push-times", "4"],
    "stand_pushl": STAND + ["--push-force", "150", "--push-dur", "0.1", "--push-side", "left", "--push-times", "4"],
    "brake": ["--cmd-schedule", "0:7,0,0", "8:0,0,0", "--duration", "14"],
    "gostop": ["--cmd-schedule", "0:0,0,0", "2:2,0,0", "6:0,0,0", "--duration", "10", "--heading-hold", "heading"],
})
CELL_ENV = {"stand_up15": {"XT_SLOPE_TILT": "15"}, "stand_dn15": {"XT_SLOPE_TILT": "15"}}
KNOBS = ("kappa", "h_ref", "cap", "dx_f", "dx_r", "v_off", "w_on")
OFF = dict(kappa=0.0, h_ref=0.0, cap=0.1, dx_f=0.0, dx_r=0.0, v_off=3.5, w_on=0.0)
LIM = np.array([40, 40, 80, 14] * 4, dtype=float)
BETAS = (100.0, 300.0, 1000.0)
G = {"hip": [0, 4, 8, 12], "thigh": [1, 5, 9, 13], "calf": [2, 6, 10, 14], "wheel": [3, 7, 11, 15]}
_fk = None


def fk_tools():
    global _fk
    if _fk is None:
        import mujoco
        m = mujoco.MjModel.from_xml_path(XML); d = mujoco.MjData(m)
        L = ("FL", "FR", "RL", "RR")
        adr = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{l}_{p}_joint")] for l in L for p in ("hip", "thigh", "calf", "wheel")]
        bid = lambda n: mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, n)
        ids = ([bid(f"{l}_wheel") for l in L], [bid(f"{l}_hip_link") for l in L], [bid(f"{l}_thigh_link") for l in L])

        def fk(q):
            out = np.zeros((len(q), 3, 4, 3))
            for i, row in enumerate(q):
                d.qpos[:] = m.qpos0; d.qpos[adr] = row; mujoco.mj_kinematics(m, d)
                R = d.xmat[1].reshape(3, 3); b = d.xpos[1]
                for k, grp in enumerate(ids):
                    out[i, k] = [R.T @ (d.xpos[j] - b) for j in grp]
            return out
        _fk = fk
    return _fk


def package(th):
    if th is None:
        return PTAG, PARENT
    k = {**OFF, **th}
    spec = " ".join(f"{k[n]:g}" for n in KNOBS)
    tag = "t_" + hashlib.md5((PTAG + " " + spec).encode()).hexdigest()[:10]
    d = os.path.join(HERE, "s3_wr", tag)
    if not os.path.exists(os.path.join(d, "final.pt")):
        os.makedirs(d, exist_ok=True)
        r = subprocess.run([PY, "-W", "ignore", os.path.join(HERE, "stance.py"), PARENT + "/final.pt", os.path.join(d, "final.pt")] + spec.split(),
                           capture_output=True, text=True)
        assert os.path.exists(os.path.join(d, "final.pt")), r.stderr[-400:]
        shutil.copy(os.path.join(PARENT, "deploy.yaml"), d)
    return tag, d


def _run(job):
    tag, pkg, cell, seed = job
    out = os.path.join(HERE, "s3_runs", tag, f"{cell}_s{seed}")
    res = os.path.join(out, "res.json")
    if os.path.exists(res):
        return json.load(open(res))
    cmd = [PY, "-W", "ignore", "scripts/eval_scenario_dhav1w.py", "--policy", os.path.join(pkg, "final.pt"), "--deploy-cfg",
           os.path.join(pkg, "deploy.yaml"), "--name", cell, "--seed", str(seed), "--noise-seed", str(seed), "--leg-curve", "measured",
           "--obs-noise", "1", "--no-plot", "--out", out] + CELLS[cell]
    r = subprocess.run(cmd, cwd=EV, env={**ENV, **CELL_ENV.get(cell, {})}, capture_output=True, text=True, encoding="utf-8", errors="replace")
    f = glob.glob(os.path.join(out, "**", "timeseries.npz"), recursive=True)
    mj = glob.glob(os.path.join(out, "**", "metrics.json"), recursive=True)
    if not f or not mj:
        return dict(cell=cell, seed=seed, err=(r.stderr or r.stdout)[-300:])
    z = dict(np.load(f[0])); me = json.load(open(mj[0]))["metrics"]; t = z["t"]
    w = t >= (1.0 if cell.startswith("stand") else 4.0)
    if cell == "brake":
        w = t >= 9.0
    if cell == "gostop":
        w = t >= 0.0
    if cell.startswith("dash") or cell == "uneven4":
        w = t >= 2.0
    tau, om = z["tau"][w], z["jvel"][w]
    p = tau * om
    cu = (tau / LIM) ** 2
    d = dict(cell=cell, seed=seed, fell=bool(me.get("fell")), selfc=bool(me.get("self_collision")),
             clr=1000.0 * float(me["min_clearance_m"]) if me.get("min_clearance_m") is not None else 100.0,
             mech_W=float(np.abs(p).sum(1).mean()), pos_W=float(np.clip(p, 0, None).sum(1).mean()), cu=float(cu.sum(1).mean()),
             cot=me.get("cot_steady"), vx=float(z["vx"][w].mean()), vy=float(z["vy"][w].mean()), wz=float(z["wz"][w].mean()),
             peak=float(me["speed_peak"]), time=float(me.get("dash_time_s") or np.nan), dip=float(np.degrees(np.max(z["pitch"][t < 3.0]))))
    for g, ix in G.items():
        d[f"cu_{g}"] = float(cu[:, ix].sum(1).mean())
    d["cu_legs"] = d["cu_hip"] + d["cu_thigh"] + d["cu_calf"]
    for b in BETAS:
        d[f"E{int(b)}"] = d["pos_W"] + b * d["cu"]
    q = z["jpos"]
    F = fk_tools()(q[w][::5]); Fall = fk_tools()(q[::5])
    W, Hh, T = F[:, 0], F[:, 1], F[:, 2]
    side = np.array([1, -1, 1, -1])
    d["hip_deg"] = np.degrees(q[w][:, [0, 4, 8, 12]].mean(0)).tolist()
    d["lat_mm"] = (1000 * ((W - Hh)[:, :, 1] * side).mean(0)).tolist()
    d["fa_mm"] = (1000 * (W - T)[:, :, 0].mean(0)).tolist()
    d["track_f"] = float(1000 * np.abs(W[:, 0, 1] - W[:, 1, 1]).mean()); d["track_r"] = float(1000 * np.abs(W[:, 2, 1] - W[:, 3, 1]).mean())
    Wa = Fall[:, 0]
    d["gap"] = float(1000 * min(np.linalg.norm(Wa[:, 0] - Wa[:, 2], axis=1).min(), np.linalg.norm(Wa[:, 1] - Wa[:, 3], axis=1).min()))
    d["drift_m"] = float(np.hypot(z["px"][-1] - z["px"][0], z["py"][-1] - z["py"][0])) if cell.startswith("stand") else 0.0
    d["pitch_max"] = float(np.degrees(np.abs(z["pitch"]).max())); d["roll_max"] = float(np.degrees(np.abs(z["roll"]).max()))
    d["hmin"] = float(z["height"].min())
    d["ok"] = (not d["fell"]) and (not d["selfc"]) and (bool(me.get("completed")) if (cell.startswith("dash") or cell == "uneven4") else True)
    json.dump(d, open(res, "w"))
    if not KEEP:
        for e in os.listdir(out):
            if e != "res.json":
                pth = os.path.join(out, e)
                shutil.rmtree(pth, ignore_errors=True) if os.path.isdir(pth) else os.remove(pth)
    return d


def evaluate_many(cands, seeds, cells=tuple(CELLS)):
    pk = {k: package(th) for k, th in cands}
    jobs = [(pk[k][0], pk[k][1], c, s) for k, th in cands for c in cells for s in seeds]
    with ThreadPoolExecutor(JOBS) as ex:
        runs = list(ex.map(_run, jobs))
    return {k: [r for j, r in zip(jobs, runs) if j[0] == pk[k][0]] for k, th in cands}
