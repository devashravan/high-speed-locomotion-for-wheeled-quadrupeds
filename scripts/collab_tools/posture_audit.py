"""Posture audit from saved evaluator runs (the team lead 27 Nov: payload robustness must not cost posture - nose dip, leg
tuck). Usage: posture_audit.py <root dir with <label>/<case>__s<seed>/timeseries.npz> [label filter substring ...]
Per label x case (mean over seeds), in the xTerra rubric's terms:
  dip      launch nose dip: largest nose-down pitch (deg, + = nose down) in the first 3 s after the command starts
  pitch    mean pitch while running (after 3 s, vx >= 80 % of its run median)
  height   mean base height while running (m)
  Fwheel   front wheel centre minus front hip, fore-aft, base frame (mm; negative = wheel BEHIND the hip), running median
  Rwheel   the same for the rear legs
  fore-aft same-side front-to-rear wheel spacing (mm), running median / 5th percentile (small = legs tucked together)
  trackF / trackR  left-right wheel spacing per axle (mm), running median
  hipF / hipR  hip joint angle, + = outward (deg), running median (rubric: keep ~0; negative = legs pulled in)
  gap      minimum same-side wheel-centre distance over the run (mm)
Forward kinematics on the plain robot model from the logged joint angles."""
import glob
import json
import os
import sys
from collections import defaultdict

import mujoco
import numpy as np

H = os.path.expanduser("~/claude_stab")
m = mujoco.MjModel.from_xml_path(f"{H}/rith/xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml")
d = mujoco.MjData(m)
LEGS = ("FL", "FR", "RL", "RR")
ADR = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{l}_{p}_joint")]
       for l in LEGS for p in ("hip", "thigh", "calf", "wheel")]
WB = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{l}_wheel") for l in LEGS]
# "hip" for the rubric = the leg's thigh joint (where the leg swings fore-aft): the wheel body's grandparent
HB = [int(m.body_parentid[m.body_parentid[b]]) for b in WB]
assert min(WB) > 0 and min(HB) > 0 and all("thigh" in mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in HB), \
    ("body names", WB, [mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_BODY, b) for b in HB])
HIP_SIGN = np.array([1.0, -1.0, 1.0, -1.0])            # + hip joint = outward on the left legs


def fk(q):
    d.qpos[:] = m.qpos0
    d.qpos[ADR] = q
    mujoco.mj_kinematics(m, d)
    R, p = d.xmat[1].reshape(3, 3), d.xpos[1]
    w = np.array([R.T @ (d.xpos[b] - p) for b in WB])
    h = np.array([R.T @ (d.xpos[b] - p) for b in HB])
    return w, h


def one(p):
    z = np.load(f"{p}/timeseries.npz")
    me = json.load(open(f"{p}/metrics.json"))["metrics"]
    t, vx, pitch = z["t"], z["vx"], np.degrees(z["pitch"])
    cmd = z["cmd_vx"] if "cmd_vx" in z.files else np.ones_like(vx)
    k0 = int(np.argmax(cmd > 0.1))
    n = len(t)
    fell = bool(me.get("fell"))
    end = n - (60 if fell else 1)                                  # drop the last ~1.2 s of a falling run
    w3 = (t >= t[k0]) & (t <= t[k0] + 3.0) & (np.arange(n) < end)
    run = (t > t[k0] + 3.0) & (np.arange(n) < end)
    if run.sum() > 20:
        run &= vx >= 0.8 * np.median(vx[run])
    r = dict(dip=float(pitch[w3].max()) if w3.any() else np.nan, fell=fell)
    if run.sum() < 10:
        return r
    idx = np.nonzero(run)[0][::3]
    W, Hh = zip(*(fk(z["jpos"][i]) for i in idx))
    W, Hh = np.array(W), np.array(Hh)
    q = z["jpos"][idx]
    hip = np.degrees(q[:, [0, 4, 8, 12]] * HIP_SIGN)
    fa = np.minimum(W[:, 0, 0] - W[:, 2, 0], W[:, 1, 0] - W[:, 3, 0])
    gap = np.minimum(np.linalg.norm(W[:, 0] - W[:, 2], axis=1), np.linalg.norm(W[:, 1] - W[:, 3], axis=1))
    fw = W[:, :2, 0] - Hh[:, :2, 0]                                  # per front leg, fore-aft wheel minus hip
    roll = np.degrees(z["roll"]) if "roll" in z.files else np.zeros_like(pitch)
    r.update(dip2=float(pitch[run].max()), rollmax=float(np.abs(roll[run]).max()), hstd=1000 * float(z["pz"][run].std()),
             fworst=1000 * float(np.percentile(fw.min(1), 5)),          # the more-behind front wheel, 5th percentile
             trmin=1000 * float(np.percentile(np.minimum(W[:, 0, 1] - W[:, 1, 1], W[:, 2, 1] - W[:, 3, 1]), 5)),
             hipin=float(np.percentile(hip.min(1), 5)))                 # most-inward hip, 5th percentile (deg)
    r.update(pitch=float(pitch[run].mean()), height=float(z["pz"][run].mean()),
             fwheel=1000 * float(np.median((W[:, :2, 0] - Hh[:, :2, 0]).mean(1))),
             rwheel=1000 * float(np.median((W[:, 2:, 0] - Hh[:, 2:, 0]).mean(1))),
             fa50=1000 * float(np.median(fa)), fa5=1000 * float(np.percentile(fa, 5)),
             trf=1000 * float(np.median(W[:, 0, 1] - W[:, 1, 1])), trr=1000 * float(np.median(W[:, 2, 1] - W[:, 3, 1])),
             hipf=float(np.median(hip[:, :2].mean(1))), hipr=float(np.median(hip[:, 2:].mean(1))),
             gap=1000 * float(gap.min()), vx=float(np.median(vx[run])))
    return r


root, filt = sys.argv[1], sys.argv[2:]
rows = defaultdict(list)
for p in sorted(glob.glob(f"{root}/*/*__*")):
    if not (os.path.isdir(p) and os.path.exists(f"{p}/timeseries.npz") and os.path.exists(f"{p}/metrics.json")):
        continue
    lab, name = os.path.basename(os.path.dirname(p)), os.path.basename(p)
    if filt and not any(f in lab for f in filt):
        continue
    parts = name.split("__")
    case = "__".join(parts[:-1]) if parts[-1][:1] == "s" and parts[-1][1:].isdigit() else name
    if os.environ.get("XT_PA_CASE") and not any(name.startswith(c) for c in os.environ["XT_PA_CASE"].split(",")):
        continue
    if os.environ.get("XT_PA_PER_SEED"):                                 # Codex 139: one row per seed (paired reading)
        case = name
    try:
        rows[(case, lab)].append(one(p))
    except Exception as e:                                               # noqa: BLE001
        print("ERR", lab, name, type(e).__name__, e)
print("worst-seed / extreme columns (27 Nov, Codex 137): dipW = worst seed's launch dip; dip2 = largest nose-down pitch after\n"
      "the launch (worst seed); roll = largest |roll| while running (worst seed); hstd = base height std (mm); Fworst = the\n"
      "more-behind front wheel, 5th percentile (worst seed); trmin = narrower axle track p5; hipin = most-inward hip p5 (deg)")
print("case               label                  |  n fell | vx   | dip deg | pitch | height | Fwheel Rwheel mm | fore-aft med/p5 | trackF trackR | hipF  hipR deg | gap mm"
      " || dipW  dip2  roll  hstd | Fworst trmin hipin")
last = None
for (case, lab), v in sorted(rows.items()):
    if case != last:
        print()
        last = case
    f = lambda k: float(np.nanmean([x[k] for x in v if k in x])) if any(k in x for x in v) else float("nan")  # noqa: E731
    gmin = np.nanmin([x["gap"] for x in v if "gap" in x]) if any("gap" in x for x in v) else float("nan")
    wmax = lambda k: float(np.nanmax([x[k] for x in v if k in x])) if any(k in x for x in v) else float("nan")  # noqa: E731
    wmin = lambda k: float(np.nanmin([x[k] for x in v if k in x])) if any(k in x for x in v) else float("nan")  # noqa: E731
    print(f"{case:18s} {lab:22s} | {len(v):2d} {sum(x['fell'] for x in v):3d}  | {f('vx'):4.2f} | {f('dip'):6.1f}  | {f('pitch'):+5.1f} | {f('height'):5.3f}  | "
          f"{f('fwheel'):+6.0f} {f('rwheel'):+6.0f}    | {f('fa50'):5.0f} / {f('fa5'):5.0f}   | {f('trf'):5.0f}  {f('trr'):5.0f}  | {f('hipf'):+5.1f} {f('hipr'):+5.1f}   | {gmin:6.1f}"
          f" || {wmax('dip'):5.1f} {wmax('dip2'):5.1f} {wmax('rollmax'):5.1f} {f('hstd'):5.0f} | {wmin('fworst'):+6.0f} {wmin('trmin'):5.0f} {wmin('hipin'):+5.1f}")
print("POSTURE_DONE")
