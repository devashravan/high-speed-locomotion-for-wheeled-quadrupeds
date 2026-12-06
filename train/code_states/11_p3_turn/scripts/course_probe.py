"""Per-tick log of xTerra's UNMODIFIED obstacle-course eval (scripts/eval_course_dhav1w.py).

Wraps three things from outside the file (none of its code changes):

* ``rollout_course``: keeps the per-tick log it already builds (t, s, lat, vx, vy, wz, cmd_vx,
  cmd_wz, roll, pitch, wheel_slip, section, ...) instead of dropping it after the summary;
* ``build_runtime``: wraps the policy call to record every action (for action-rate / jerk);
* ``mujoco.mj_step``: counts, every 10 ms, robot NON-wheel geoms touching the world (body,
  hips, thighs, calves on the ground or an obstacle: the "falls and gets back up" events).

    .venv/Scripts/python.exe -I scripts/course_probe.py OUT.npz --policy CKPT --speeds 1 2 3 5

OUT.npz holds, per speed v: log_<v>_<key> arrays, act_<v> (ticks x 16), body_contact_<v>
(t, n_contacts) and the section names.
"""
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import mujoco  # noqa: E402

import eval_course_dhav1w as ec  # noqa: E402

out = sys.argv[1]
store: dict = {}
cur = {"acts": [], "contacts": [], "n": 0}

_orig_build = ec.build_runtime


def _build(*a, **k):
    rt = _orig_build(*a, **k)
    pol = rt.policy
    if rt.kind == "mlp":
        f = pol.act_inference

        def act(obs):
            y = f(obs)
            cur["acts"].append(y.squeeze(0).detach().cpu().numpy().copy())
            return y
        pol.act_inference = act
    else:
        class _Wrap:
            def __init__(self, p):
                self.p = p

            def __call__(self, obs):
                y = self.p(obs)
                cur["acts"].append(y.squeeze(0).detach().cpu().numpy().copy())
                return y

            def __getattr__(self, n):
                return getattr(self.p, n)
        rt.policy = _Wrap(pol)
    return rt


_orig_step = mujoco.mj_step
_ids: dict = {}


def _step(m, d, *a, **k):
    _orig_step(m, d, *a, **k)
    cur["n"] += 1
    if cur["n"] % 20:
        return
    if "robot" not in _ids:
        wheel = {mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{l}_wheel_collision")
                 for l in ("FL", "FR", "RL", "RR")}
        _ids["robot"] = {g for g in range(m.ngeom) if m.geom_bodyid[g] != 0} - wheel
        _ids["world"] = {g for g in range(m.ngeom) if m.geom_bodyid[g] == 0}
    n = 0
    for c in d.contact[: d.ncon]:
        g1, g2 = int(c.geom1), int(c.geom2)
        if (g1 in _ids["robot"] and g2 in _ids["world"]) or (g2 in _ids["robot"] and g1 in _ids["world"]):
            n += 1
    cur["contacts"].append((d.time, n))


_orig_roll = ec.rollout_course


def _rollout(model, data, rt, idx, course, path, speed, *a, **k):
    cur["acts"], cur["contacts"] = [], []
    lg = _orig_roll(model, data, rt, idx, course, path, speed, *a, **k)
    tag = f"{speed:g}"
    for key, val in lg.items():
        try:
            arr = np.asarray(val, dtype=float)
        except (TypeError, ValueError):
            continue
        if arr.ndim == 1 and arr.size > 1:
            store[f"log_{tag}_{key}"] = arr
    store[f"act_{tag}"] = np.asarray(cur["acts"])
    store[f"body_contact_{tag}"] = np.asarray(cur["contacts"])
    store["sections"] = np.asarray([s[0] for s in course.sections])
    store[f"end_{tag}"] = np.asarray(str(lg.get("end_reason", "")))
    np.savez(out, **store)
    return lg


ec.build_runtime = _build
ec.rollout_course = _rollout
mujoco.mj_step = _step
sys.argv = ["eval_course_dhav1w.py", *sys.argv[2:]]
ec.main()
