"""Run teammate A's eval_scenario_dhav1w.py unchanged, but record every physics substep (Objective C corner check).
Usage (from ~/claude_stab/rith): substep_eval.py <the evaluator's own arguments, incl. --out DIR>
Wraps rt.actuator.clip (requested torque tau_des, allowed lo / hi at that joint speed, applied tau, joint speed) and
mujoco.mj_step (time and the 16 policy-joint positions BEFORE the step, i.e. the state the torque was computed on).
Writes DIR/substep.npz: t, q, dq, tau_des, tau, lo, hi (substeps x 16), names, jnt_lo, jnt_hi, jnt_limited."""
import atexit
import os
import sys

import mujoco
import numpy as np

sys.path.insert(0, os.path.join(os.getcwd(), "scripts"))
import eval_scenario_dhav1w as es  # noqa: E402

OUT = sys.argv[sys.argv.index("--out") + 1]
NAMES = list(es.drv.POLICY_JOINT_NAMES)
REC = {k: [] for k in ("t", "q", "k", "dq", "tau_des", "tau", "lo", "hi")}
META = {}

_build = es.build_runtime


def build(*a, **k):
    rt = _build(*a, **k)
    clip0 = rt.actuator.clip

    def clip(tau_des, dq):
        out = clip0(tau_des, dq)
        if np.shape(tau_des) == (len(NAMES),):
            REC["k"].append(len(REC["t"]))       # index of the mj_step this torque goes into
            REC["tau_des"].append(np.array(tau_des, dtype=np.float32))
            REC["dq"].append(np.array(dq, dtype=np.float32))
            REC["tau"].append(np.array(out[0], dtype=np.float32))
            REC["lo"].append(np.array(out[1], dtype=np.float32))
            REC["hi"].append(np.array(out[2], dtype=np.float32))
        return out

    rt.actuator.clip = clip
    return rt


es.build_runtime = build
_step = mujoco.mj_step


def step(model, data, *a, **k):
    if "adr" not in META:
        jid = []
        for n in NAMES:
            j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, n)
            if j < 0:                                                   # attached scene: match by suffix
                j = next(i for i in range(model.njnt) if (mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, i) or "").endswith(n))
            jid.append(j)
        META["adr"] = np.array([model.jnt_qposadr[j] for j in jid])
        META["jnt_lo"] = np.array([model.jnt_range[j][0] for j in jid])
        META["jnt_hi"] = np.array([model.jnt_range[j][1] for j in jid])
        META["jnt_limited"] = np.array([bool(model.jnt_limited[j]) for j in jid])
    REC["t"].append(float(data.time))
    REC["q"].append(data.qpos[META["adr"]].astype(np.float32))
    return _step(model, data, *a, **k)


mujoco.mj_step = step
es.mujoco.mj_step = step


@atexit.register
def _save():
    n = len(REC["tau_des"])
    if not n:
        return
    os.makedirs(OUT, exist_ok=True)
    k = np.asarray(REC["k"])
    ok = k < len(REC["t"])
    t, q = np.asarray(REC["t"]), np.asarray(REC["q"])
    clip_rec = {kk: np.asarray(REC[kk])[ok] for kk in ("dq", "tau_des", "tau", "lo", "hi")}
    np.savez_compressed(os.path.join(OUT, "substep.npz"), names=np.array(NAMES), t=t[k[ok]], q=q[k[ok]],
                        **clip_rec, **{kk: v for kk, v in META.items() if kk != "adr"})
    print(f"[substep] wrote {n} substeps ({len(REC['t'])} steps, {len(REC['tau_des'])} clips) to {OUT}/substep.npz")


sys.argv = [os.path.join(os.getcwd(), "scripts", "eval_scenario_dhav1w.py")] + sys.argv[1:]
es.main()
