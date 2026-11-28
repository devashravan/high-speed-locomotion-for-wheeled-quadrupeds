"""Mars side (28 Nov, posture step 1, Codex 166): WHERE in the stride the stance goes wrong. Straight runs from standing,
10 s, measured leg law, sensor noise on, noise seeds 0-2, wheel contact forces logged (XT_EVAL_WHEEL_LOG=1). Over the
last 6 s, per policy and command, front pair / rear pair (mean of the two legs, median over strides):
  x at TD / mid / LO   wheel centre minus its hip, fore-aft, mm (negative = behind the hip; standing: front +6, rear -84)
                       at touchdown, mid-stance and lift-off; and the furthest-back point of the swing
  stance ms, duty %    stance time and share of the stride on the ground; strides per second
  leg mm               hip-to-wheel distance at mid-stance (standing: see STANDING line)
  hip deg              hip angle (+ = outward) in stance / in swing
  spacing              same-side front-to-rear wheel spacing, mm, at the moment the FRONT wheel lifts off and at the
                       moment the REAR wheel touches down, and the run's 5th percentile
  load                 mean vertical ground force front pair / rear pair, N;  pitch deg (+ = nose down), height m
Usage (Mars ~/claude_stab): s1_stride.py <out_dir> <label>=<jit> [...]     [XT_S1_CMDS="5,7"]"""
import concurrent.futures as cf
import json
import os
import subprocess
import sys

import mujoco
import numpy as np

H = os.path.expanduser("~/claude_stab")
RITH, PY = f"{H}/rith", os.path.expanduser("~/venvs/dhav/bin/python")
OUT = os.path.abspath(sys.argv[1])
POL = dict(a.split("=", 1) for a in sys.argv[2:])
CMDS = [float(v) for v in os.environ.get("XT_S1_CMDS", "5,7").split(",")]
F_ON = 10.0
m = mujoco.MjModel.from_xml_path(f"{RITH}/xterra_loco/mjlab/assets/dhav1w/xmls/dhav1w.xml")
d = mujoco.MjData(m)
LEGS = ("FL", "FR", "RL", "RR")
ADR = [m.jnt_qposadr[mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_JOINT, f"{l}_{p}_joint")]
       for l in LEGS for p in ("hip", "thigh", "calf", "wheel")]
WB = [mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, f"{l}_wheel") for l in LEGS]
HB = [int(m.body_parentid[m.body_parentid[b]]) for b in WB]
HIP_SIGN = np.array([1.0, -1.0, 1.0, -1.0])


def fk(q):
    d.qpos[:] = m.qpos0
    d.qpos[ADR] = q
    mujoco.mj_kinematics(m, d)
    R, p = d.xmat[1].reshape(3, 3), d.xpos[1]
    return (np.array([R.T @ (d.xpos[b] - p) for b in WB]), np.array([R.T @ (d.xpos[b] - p) for b in HB]))


def run(lab, pol, c, s):
    out = os.path.join(OUT, lab, f"S__c{c:g}__s{s}")
    if not (os.path.exists(os.path.join(out, "metrics.json")) and os.path.exists(os.path.join(out, "timeseries.npz"))):
        a = [PY, "scripts/eval_scenario_dhav1w.py", "--policy", pol, "--name", "s1", "--out", out, "--leg-curve", "measured",
             "--no-plot", "--seed", "0", "--obs-noise", "1", "--noise-seed", str(s), "--heading-hold", "line",
             "--cmd-vel", f"{c:g}", "0", "0", "--duration", "10"]
        env = {**os.environ, "PYTHONPATH": RITH, "MUJOCO_GL": "egl", "CUDA_VISIBLE_DEVICES": "-1", "OMP_NUM_THREADS": "1",
               "PYTHONUTF8": "1", "XT_EVAL_WHEEL_LOG": "1"}
        os.makedirs(os.path.dirname(out), exist_ok=True)
        with open(out + ".log", "w") as lg:
            subprocess.run(a, cwd=RITH, env=env, stdout=lg, stderr=subprocess.STDOUT)
    return lab, c, s, out


def read(out):
    z = np.load(os.path.join(out, "timeseries.npz"))
    t = z["t"]
    n = min(len(t), len(z["wheel_force_w"]), len(z["jpos"]))
    idx = np.nonzero(t[:n] >= t[n - 1] - 6.0)[0]
    dt = float(np.median(np.diff(t[idx])))
    fz = np.abs(z["wheel_force_w"][idx][..., 2])
    on = fz >= F_ON
    W, Hh = zip(*(fk(z["jpos"][i]) for i in idx))
    W, Hh = np.array(W), np.array(Hh)
    x = 1000 * (W[..., 0] - Hh[..., 0])                      # (T, 4) wheel minus hip, fore-aft
    leg = 1000 * np.linalg.norm(W - Hh, axis=-1)
    hip = np.degrees(z["jpos"][idx][:, [0, 4, 8, 12]] * HIP_SIGN)
    sp = 1000 * np.stack([W[:, 0, 0] - W[:, 2, 0], W[:, 1, 0] - W[:, 3, 0]], 1)   # left side, right side
    r = dict(vx=float(z["vx"][idx].mean()), pitch=float(np.degrees(z["pitch"][idx]).mean()), height=float(z["pz"][idx].mean()),
             sp5=float(np.percentile(sp.min(1), 5)), load=fz.mean(0))
    # joint angles and TARGETS (default + 0.25 action) of thigh / calf: at lift-off and at the furthest-back swing point
    qd = np.array([0.0, 0.65, -1.44, 0.0] * 2 + [0.0, 0.87, -1.3752800226211548, 0.0] * 2)
    jq = z["jpos"][idx]
    tg = qd[None, :] + 0.25 * z["actions"][idx] if "actions" in z.files and len(z["actions"]) >= n else jq * np.nan
    ang = {k: [[] for _ in range(4)] for k in ("th_lo", "th_bk", "tht_lo", "tht_mx", "ca_lo", "ca_bk", "cat_mn", "lag")}
    per = {k: [[] for _ in range(4)] for k in ("td", "mid", "lo", "back", "st", "legm")}
    sp_flo, sp_rtd, strides = [], [], []
    for j in range(4):
        a = on[:, j].astype(int)
        td = np.nonzero(np.diff(a) == 1)[0] + 1
        lo = np.nonzero(np.diff(a) == -1)[0] + 1
        for u in td:
            e = lo[lo > u]
            if not e.size or e[0] - u < 2:
                continue
            e0 = int(e[0])
            mid = (u + e0) // 2
            per["td"][j].append(x[u, j]); per["mid"][j].append(x[mid, j]); per["lo"][j].append(x[e0 - 1, j])
            per["st"][j].append((e0 - u) * dt * 1000); per["legm"][j].append(leg[mid, j])
            nxt = td[td > e0]
            if nxt.size:
                per["back"][j].append(x[e0:int(nxt[0]), j].min())
                kb = e0 + int(np.argmin(x[e0:int(nxt[0]), j]))
                ang["th_lo"][j].append(jq[e0 - 1, 4 * j + 1]); ang["th_bk"][j].append(jq[kb, 4 * j + 1])
                ang["tht_lo"][j].append(tg[e0 - 1, 4 * j + 1]); ang["tht_mx"][j].append(tg[e0 - 1:kb + 1, 4 * j + 1].max())
                ang["ca_lo"][j].append(jq[e0 - 1, 4 * j + 2]); ang["ca_bk"][j].append(jq[kb, 4 * j + 2])
                ang["cat_mn"][j].append(tg[e0 - 1:kb + 1, 4 * j + 2].min()); ang["lag"][j].append((kb - e0 + 1) * dt * 1000)
            side = j % 2
            if j < 2:
                sp_flo.append(sp[e0 - 1, side])
            else:
                sp_rtd.append(sp[u, side])
        if len(td) > 1:
            strides.append((len(td) - 1) / ((td[-1] - td[0]) * dt))
    med = lambda v: float(np.median(v)) if len(v) else float("nan")     # noqa: E731
    for k in per:
        r[k] = np.array([med(per[k][j]) for j in range(4)])
    for k in ang:
        r[k] = np.array([med(ang[k][j]) for j in range(4)])
    r.update(duty=100 * on.mean(0), hz=med(strides), sp_flo=med(sp_flo), sp_rtd=med(sp_rtd),
             hip_st=np.array([med(hip[on[:, j], j]) for j in range(4)]),
             hip_sw=np.array([med(hip[~on[:, j], j]) for j in range(4)]))
    return r


jobs = [(lab, pol, c, s) for lab, pol in POL.items() for c in CMDS for s in (0, 1, 2)]
with cf.ThreadPoolExecutor(int(os.environ.get("XT_JOBS", "14"))) as ex:
    done = list(ex.map(lambda j: run(*j), jobs))
res, bad = {}, 0
for lab, c, s, out in done:
    try:
        res.setdefault((c, lab), []).append(read(out))
    except Exception as e:                                               # noqa: BLE001
        bad += 1
        print("ERR", lab, c, s, type(e).__name__, e)
print(f"runs {len(done)}, unreadable {bad}; stance = vertical wheel force >= {F_ON:g} N; front = mean of FL FR, rear = mean of RL RR")
print("cmd label        | vx   | pitch height | strides/s | FRONT x TD / mid / LO / swing-back | stance ms duty % | leg mm | hip st / sw "
      "|| REAR x TD / mid / LO / swing-back | stance ms duty % | leg mm | hip st / sw || spacing F-liftoff R-touchdown p5 | load F / R N")
for (c, lab), rs in sorted(res.items()):
    g = lambda k: np.nanmean([r[k] for r in rs], axis=0)                 # noqa: E731
    F, R = slice(0, 2), slice(2, 4)
    row = f"{c:3g} {lab:12s} | {g('vx'):4.2f} | {g('pitch'):+5.1f} {g('height'):5.3f} | {g('hz'):5.2f}     | "
    for S in (F, R):
        row += (f"{g('td')[S].mean():+5.0f} / {g('mid')[S].mean():+5.0f} / {g('lo')[S].mean():+5.0f} / {g('back')[S].mean():+5.0f} | "
                f"{g('st')[S].mean():4.0f} {g('duty')[S].mean():4.0f}   | {g('legm')[S].mean():4.0f} | "
                f"{g('hip_st')[S].mean():+5.1f} / {g('hip_sw')[S].mean():+5.1f} || ")
    row += f"{g('sp_flo'):4.0f} {g('sp_rtd'):4.0f} {g('sp5'):4.0f} | {g('load')[F].sum():4.0f} / {g('load')[R].sum():4.0f}"
    print(row)
print("\nthigh / calf angle (rad) at lift-off and at the furthest-back swing point, and the TARGET the policy asked for "
      "(thigh + = leg back, calf more negative = knee more bent); lag = ms from lift-off to the furthest-back point")
print("cmd label        | FRONT thigh LO / back, target LO / max | calf LO / back, target min | lag ms || REAR thigh LO / back, "
      "target LO / max | calf LO / back, target min | lag ms")
for (c, lab), rs in sorted(res.items()):
    g = lambda k: np.nanmean([r[k] for r in rs], axis=0)                 # noqa: E731
    row = f"{c:3g} {lab:12s} | "
    for S in (slice(0, 2), slice(2, 4)):
        row += (f"{g('th_lo')[S].mean():+5.2f} / {g('th_bk')[S].mean():+5.2f}, {g('tht_lo')[S].mean():+5.2f} / "
                f"{g('tht_mx')[S].mean():+5.2f} | {g('ca_lo')[S].mean():+5.2f} / {g('ca_bk')[S].mean():+5.2f}, "
                f"{g('cat_mn')[S].mean():+5.2f} | {g('lag')[S].mean():3.0f} || ")
    print(row)
print("S1_DONE")
