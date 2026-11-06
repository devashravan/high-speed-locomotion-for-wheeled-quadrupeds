"""Throwaway: (1) IK input recovered from world-frame quantities under random base poses;
(2) inferred joint-rate table for swing lifts at running-gait frequencies.

Run from the repo root:
  PYTHONUTF8=1 .venv/Scripts/python.exe "research_notes/TG teacher design/ik_check_basepose.py"
"""
import os
import sys
import numpy as np
import mujoco

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from ik_check import XML, LEGS, SIDE, HIP_POS, L_Y, DEFAULT_Q, RANGE, leg_fk, leg_ik, in_range, wrap  # noqa: E402


def quat_to_mat(q):
    m = np.zeros(9)
    mujoco.mju_quat2Mat(m, q)
    return m.reshape(3, 3)


def main():
    np.set_printoptions(precision=6, suppress=True, linewidth=140)
    model = mujoco.MjModel.from_xml_path(XML)
    data = mujoco.MjData(model)
    rng = np.random.default_rng(1)
    jid = {}
    for leg in LEGS:
        for jn in ("hip", "thigh", "calf"):
            name = f"{leg}_{jn}_joint"
            jid[name] = model.jnt_qposadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)]
    sid = {leg: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{leg}_axle") for leg in LEGS}
    bid_base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")

    N = 2000
    worst_pos = 0.0
    worst_j = 0.0
    worst_grav = 0.0
    for i in range(N):
        data.qpos[:] = 0.0
        data.qpos[0:3] = rng.uniform(-1, 1, 3)
        q = rng.normal(size=4); q /= np.linalg.norm(q)
        data.qpos[3:7] = q
        truth = {}
        for leg in LEGS:
            th = (rng.uniform(*RANGE["hip"]), rng.uniform(-0.6, 1.8), rng.uniform(*RANGE["calf"]))
            truth[leg] = th
            data.qpos[jid[f"{leg}_hip_joint"]] = th[0]
            data.qpos[jid[f"{leg}_thigh_joint"]] = th[1]
            data.qpos[jid[f"{leg}_calf_joint"]] = th[2]
        mujoco.mj_kinematics(model, data)
        R_wb = quat_to_mat(data.xquat[bid_base])
        p_base_w = data.xpos[bid_base]
        # gravity-aligned yaw-free frame from projected gravity (body-frame unit vector)
        g_b = R_wb.T @ np.array([0.0, 0.0, -1.0])
        z_H = -g_b
        x_H = np.array([1.0, 0.0, 0.0]) - np.dot(np.array([1.0, 0.0, 0.0]), z_H) * z_H
        nx = np.linalg.norm(x_H)
        if nx < 1e-6:
            continue  # body x vertical: frame undefined (gimbal)
        x_H /= nx
        y_H = np.cross(z_H, x_H)
        R_bH = np.stack([x_H, y_H, z_H], axis=1)
        # check: R_bH maps H->body; world-up expressed in H must be (0,0,1): R_wb R_bH (0,0,1) == e_z
        up_w = R_wb @ R_bH @ np.array([0.0, 0.0, 1.0])
        worst_grav = max(worst_grav, np.linalg.norm(up_w - np.array([0, 0, 1.0])))
        for leg in LEGS:
            p_w = data.site_xpos[sid[leg]]
            p_hip = R_wb.T @ (p_w - p_base_w) - np.array(HIP_POS[leg])
            t1, t2, t3, ok = leg_ik(p_hip[None], SIDE[leg])
            p_re, _ = leg_fk(t1, t2, t3, SIDE[leg])
            worst_pos = max(worst_pos, np.linalg.norm(p_re[0] - p_hip))
            zp = leg_fk(*truth[leg], SIDE[leg])[1]
            if zp < 0:
                worst_j = max(worst_j, np.max(np.abs(wrap(np.array([t1[0], t2[0], t3[0]]) - np.array(truth[leg])))))
            # round trip through the gravity-aligned frame
            p_H = R_bH.T @ p_hip
            p_back = R_bH @ p_H
            worst_pos = max(worst_pos, np.linalg.norm(p_back - p_hip))
    print(f"random base pose check N={N}: worst IK re-FK |err| {worst_pos:.2e}, worst joint err (leg-down) {worst_j:.2e}, "
          f"worst gravity-frame up-vector err {worst_grav:.2e}")

    # fore-aft shift of a gravity-aligned stance target when the body pitches (inferred feasibility input)
    h = 0.354489
    for deg in (5, 10, 15, 20):
        a = np.deg2rad(deg)
        print(f"  body pitch {deg:2d} deg: a target (0,0,-h) in the gravity-aligned frame appears in the body frame at "
              f"x = {h*np.sin(a):+.4f} m, z = {-h*np.cos(a):.4f} m  (h = {h})")

    # inferred swing-rate table: lift-off half of the swing = DF/(2f); Hermite peak slope = 1.5 x mean
    print("\n== inferred joint-rate table for a straight lift from default (FL numbers; RL in brackets) ==")
    lifts = {0.06: ((0.151011, -0.354813), (0.200845, -0.354483)),
             0.10: ((0.234059, -0.565319), (0.327785, -0.560707)),
             0.15: ((0.31916, -0.810766), (0.489277, -0.795851))}
    print("  f[Hz] DF_sw  T_half[s] | lift  thigh_mean thigh_peak | knee_mean knee_peak  (rad/s; no-load thigh 19.03, knee 9.52)")
    for f in (3.0, 3.5, 4.0):
        for df in (0.55, 0.60, 0.65):
            T = df / (2 * f)
            for dz, ((dt_f, dk_f), (dt_r, dk_r)) in lifts.items():
                print(f"  {f:3.1f}  {df:4.2f}  {T:7.4f}   | {dz:4.2f}  "
                      f"{abs(dt_f)/T:6.2f} [{abs(dt_r)/T:5.2f}]  {1.5*abs(dt_f)/T:6.2f} | "
                      f"{abs(dk_f)/T:6.2f} [{abs(dk_r)/T:5.2f}]  {1.5*abs(dk_f)/T:6.2f}"
                      f"{'  <-- knee peak > 9.52' if 1.5*abs(dk_f)/T > 9.52 else ''}")


if __name__ == "__main__":
    main()
