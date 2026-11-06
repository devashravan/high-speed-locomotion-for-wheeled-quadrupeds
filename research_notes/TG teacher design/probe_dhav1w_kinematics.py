"""Throwaway probe: DHAV-1W joint/site order, leg geometry and a closed-form
3-DoF leg IK (abduction + thigh + calf -> axle site) checked against MuJoCo FK.

Run:  PYTHONUTF8=1 .venv/Scripts/python.exe "research_notes/TG teacher design/probe_dhav1w_kinematics.py"
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import mujoco
import numpy as np

REPO = Path(__file__).resolve().parents[2]
XML = REPO / "xterra_loco" / "mjlab" / "assets" / "dhav1w" / "xmls" / "dhav1w.xml"

spec = mujoco.MjSpec.from_file(str(XML))
model = spec.compile()
data = mujoco.MjData(model)

jnames = [model.joint(i).name for i in range(model.njnt)]
snames = [model.site(i).name for i in range(model.nsite)]
bnames = [model.body(i).name for i in range(model.nbody)]
print("joints (model order):", jnames)
print("sites  (model order):", snames)
print("bodies (model order):", bnames)
print("nq", model.nq, "nv", model.nv, "nu", model.nu)

LEGS = ("FL", "FR", "RL", "RR")
# Tree offsets read off the XML (lines 106-212).
HIP_OFF = {
    "FL": np.array([0.2235, 0.0535, 0.0]),
    "FR": np.array([0.2235, -0.0535, 0.0]),
    "RL": np.array([-0.2235, 0.0535, 0.0]),
    "RR": np.array([-0.2235, -0.0535, 0.0]),
}
SIDE = {"FL": +1.0, "FR": -1.0, "RL": +1.0, "RR": -1.0}
D_HIP_THIGH = 0.09815       # hip_link -> thigh_link lateral offset (y)
D_CALF_AXLE = 0.04596966    # calf_link -> axle site lateral offset (y)
L1 = 0.25                   # thigh length (thigh joint -> calf joint, -z)
L2 = 0.22088353             # calf joint -> axle, -z in calf frame
DY = D_HIP_THIGH + D_CALF_AXLE  # 0.14411966 total lateral offset from abduction axis


def fk_leg(leg: str, q_h: float, q_t: float, q_c: float) -> np.ndarray:
    """Axle site position in the BASE frame (base at origin, identity rot)."""
    s = SIDE[leg]
    # sagittal (x,z) from the thigh joint; rotations about +y
    px = -L1 * math.sin(q_t) - L2 * math.sin(q_t + q_c)
    pz = -L1 * math.cos(q_t) - L2 * math.cos(q_t + q_c)
    py = s * DY
    # abduction about +x (hip joint), applied to (py, pz)
    y = py * math.cos(q_h) - pz * math.sin(q_h)
    z = py * math.sin(q_h) + pz * math.cos(q_h)
    return HIP_OFF[leg] + np.array([px, y, z])


def ik_leg(leg: str, p: np.ndarray) -> tuple[float, float, float]:
    """Closed-form inverse of fk_leg. Knee branch: q_c < 0 (XML range -2.80..-0.86)."""
    s = SIDE[leg]
    x, y, z = p - HIP_OFF[leg]
    py = s * DY
    r2 = y * y + z * z
    pz = -math.sqrt(max(r2 - py * py, 1e-12))          # sagittal drop (negative)
    q_h = math.atan2(z, y) - math.atan2(pz, py)
    q_h = (q_h + math.pi) % (2 * math.pi) - math.pi
    d2 = x * x + pz * pz
    c = (d2 - L1 * L1 - L2 * L2) / (2 * L1 * L2)
    c = max(-1.0, min(1.0, c))
    q_c = -math.acos(c)                                   # knee bends negative
    # angle of the thigh: solve for q_t from px,pz
    k1 = L1 + L2 * math.cos(q_c)
    k2 = L2 * math.sin(q_c)
    # px = -(k1 sin q_t + k2 cos q_t); pz = -(k1 cos q_t - k2 sin q_t)
    q_t = math.atan2(-x, -pz) - math.atan2(k2, k1)
    q_t = (q_t + math.pi) % (2 * math.pi) - math.pi
    return q_h, q_t, q_c


def mj_axle_in_base(q: dict[str, float]) -> dict[str, np.ndarray]:
    mujoco.mj_resetData(model, data)
    data.qpos[:] = 0.0
    data.qpos[3] = 1.0  # unit quat (w,x,y,z)
    for name, val in q.items():
        jid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
        data.qpos[model.jnt_qposadr[jid]] = val
    mujoco.mj_kinematics(model, data)
    base = data.xpos[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")]
    out = {}
    for leg in LEGS:
        sid = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{leg}_axle")
        out[leg] = data.site_xpos[sid] - base
    return out


# 1) default pose check
default = {
    "FL_hip_joint": 0.0, "FR_hip_joint": 0.0, "RL_hip_joint": 0.0, "RR_hip_joint": 0.0,
    "FL_thigh_joint": 0.65, "FR_thigh_joint": 0.65, "RL_thigh_joint": 0.87, "RR_thigh_joint": 0.87,
    "FL_calf_joint": -1.44, "FR_calf_joint": -1.44, "RL_calf_joint": -1.37528, "RR_calf_joint": -1.37528,
}
mj = mj_axle_in_base(default)
print("\nDefault pose axle positions in base frame (MuJoCo FK vs analytic):")
for leg in LEGS:
    a = fk_leg(leg, default[f"{leg}_hip_joint"], default[f"{leg}_thigh_joint"], default[f"{leg}_calf_joint"])
    print(f"  {leg}: mj={np.round(mj[leg], 5)}  analytic={np.round(a, 5)}  |err|={np.linalg.norm(mj[leg]-a):.2e}")
print("  stance height (axle drop + wheel radius 0.086):", round(-mj["FL"][2] + 0.086, 5), "(front)",
      round(-mj["RL"][2] + 0.086, 5), "(rear)")

# 2) random round-trip IK check inside joint ranges
rng = np.random.default_rng(0)
worst_fk = 0.0
worst_ik = 0.0
for _ in range(2000):
    q = {}
    for leg in LEGS:
        q[f"{leg}_hip_joint"] = rng.uniform(-0.8378, 0.8378)
        q[f"{leg}_thigh_joint"] = rng.uniform(-1.7169, 2.5758)
        q[f"{leg}_calf_joint"] = rng.uniform(-2.80, -0.86)
    mj = mj_axle_in_base(q)
    for leg in LEGS:
        qh, qt, qc = q[f"{leg}_hip_joint"], q[f"{leg}_thigh_joint"], q[f"{leg}_calf_joint"]
        a = fk_leg(leg, qh, qt, qc)
        worst_fk = max(worst_fk, float(np.linalg.norm(mj[leg] - a)))
        qh2, qt2, qc2 = ik_leg(leg, mj[leg])
        p2 = fk_leg(leg, qh2, qt2, qc2)
        worst_ik = max(worst_ik, float(np.linalg.norm(mj[leg] - p2)))
print(f"\nrandom poses: max |mj_fk - analytic_fk| = {worst_fk:.2e} m, max IK round-trip position error = {worst_ik:.2e} m")

# 3) reach / workspace numbers for the TG
print("\nleg reach from thigh joint: L1+L2 =", L1 + L2, " lateral offset DY =", DY)
print("hip joint range", (-0.8378, 0.8378), "thigh", (-1.7169, 2.5758), "calf", (-2.80, -0.86))
# nominal axle (x, z) in the hip-link frame at the default pose:
for leg, qt, qc in (("front", 0.65, -1.44), ("rear", 0.87, -1.37528)):
    px = -L1 * math.sin(qt) - L2 * math.sin(qt + qc)
    pz = -L1 * math.cos(qt) - L2 * math.cos(qt + qc)
    print(f"  {leg}: nominal sagittal axle offset from thigh joint x={px:+.4f} z={pz:+.4f}")
