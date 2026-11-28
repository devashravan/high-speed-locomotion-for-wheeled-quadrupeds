"""Turning-aid groundwork: wheel-centre displacement (base frame) per radian of each leg joint, at the default standing
pose, by finite differences on the plain MuJoCo model; plus the leg action scales of the CleanScratch env. Prints the
3x3 Jacobian per leg (rows x, y, z; columns hip, thigh, calf) and the joint offsets for a 25 mm lift and a 35 mm
outward / inward shift of each wheel. Usage (Mars): cs_leg_jacobian.py"""
import importlib

import mujoco
import numpy as np

const = importlib.import_module("xterra_loco.mjlab.assets.dhav1w.dhav1w_constants")
cs = importlib.import_module("xterra_loco.mjlab.tasks.velocity.config.dhav1w.clean_scratch_env_cfg")
m = mujoco.MjModel.from_xml_path(str(const.DHAV1W_XML))
d = mujoco.MjData(m)
init = const.__dict__
default = None
for v in init.values():
    jp = getattr(v, "joint_pos", None) if not isinstance(v, dict) else None
    if isinstance(jp, dict) and "FL_thigh_joint" in jp:
        default = jp
        break
if default is None:
    for v in init.values():
        st = getattr(v, "init_state", None)
        if st is not None and isinstance(getattr(st, "joint_pos", None), dict):
            default = st.joint_pos
            break
print("default pose:", default)
LEGS = ("FL", "FR", "RL", "RR")


def wheel_pos_base():
    mujoco.mj_kinematics(m, d)
    base = m.body("base_link").id if mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_BODY, "base_link") >= 0 else 1
    R = d.xmat[base].reshape(3, 3)
    out = {}
    for leg in LEGS:
        g = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_GEOM, f"{leg}_wheel_collision")
        out[leg] = R.T @ (d.geom_xpos[g] - d.xpos[base])
    return out


def set_pose(offsets=None):
    d.qpos[:] = m.qpos0
    for j in range(m.njnt):
        nm = mujoco.mj_id2name(m, mujoco.mjtObj.mjOBJ_JOINT, j)
        if nm in default:
            d.qpos[m.jnt_qposadr[j]] = default[nm] + (offsets or {}).get(nm, 0.0)


set_pose()
p0 = wheel_pos_base()
eps = 1e-4
for leg in LEGS:
    J = np.zeros((3, 3))
    for c, part in enumerate(("hip", "thigh", "calf")):
        set_pose({f"{leg}_{part}_joint": eps})
        J[:, c] = (wheel_pos_base()[leg] - p0[leg]) / eps
    print(f"\n{leg}: wheel centre (base frame, m) {np.round(p0[leg], 4)}")
    print("   d(x,y,z)/d(hip, thigh, calf) [m/rad]:\n" + "\n".join("     " + " ".join(f"{x:+.4f}" for x in r) for r in J))
    side = 1.0 if p0[leg][1] > 0 else -1.0
    for name, dp in (("lift 25 mm", (0, 0, 0.025)), ("outward 35 mm", (0, 0.035 * side, 0)),
                     ("inward 35 mm", (0, -0.035 * side, 0))):
        dq = np.linalg.solve(J, np.array(dp, dtype=float))
        set_pose({f"{leg}_{p}_joint": float(x) for p, x in zip(("hip", "thigh", "calf"), dq)})
        got = wheel_pos_base()[leg] - p0[leg]
        print(f"   {name:14s}: dq hip/thigh/calf {np.round(dq, 4)} rad -> actual d(x,y,z) mm {np.round(1000 * got, 1)}")
set_pose()
cfg = cs.clean_scratch_env_cfg(play=False)
for name, term in cfg.actions.items():
    print("action term", name, type(term).__name__, getattr(term, "actuator_names", None) or getattr(term, "joint_names", None),
          "scale", getattr(term, "scale", None), "use_default_offset", getattr(term, "use_default_offset", None))
