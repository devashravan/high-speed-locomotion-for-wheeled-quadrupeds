"""Throwaway validation of the closed-form DHAV-1W leg IK against MuJoCo FK.

Run from the repo root:
  PYTHONUTF8=1 .venv/Scripts/python.exe "research_notes/TG teacher design/ik_check.py"
"""
import os
import numpy as np
import mujoco

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
XML = os.path.join(REPO, "xterra_loco", "mjlab", "assets", "dhav1w", "xmls", "dhav1w.xml")

LEGS = ("FL", "FR", "RL", "RR")
SIDE = {"FL": +1.0, "FR": -1.0, "RL": +1.0, "RR": -1.0}
# Link constants read from dhav1w.xml
HIP_POS = {"FL": (0.2235, 0.0535, 0.0), "FR": (0.2235, -0.0535, 0.0),
           "RL": (-0.2235, 0.0535, 0.0), "RR": (-0.2235, -0.0535, 0.0)}
L_HIP_THIGH = 0.09815        # |thigh_link pos y| in hip_link frame
L_CALF_AXLE_Y = 0.04596966   # |axle site pos y| in calf_link frame
L_Y = L_HIP_THIGH + L_CALF_AXLE_Y   # 0.14411966 effective lateral offset
L2 = 0.25                    # |calf_link pos z| in thigh frame = thigh length
L3 = 0.22088353              # |axle site pos z| in calf frame = calf length to axle
WHEEL_R = 0.086
DEFAULT_Q = {  # dhav1w_constants.INIT_STATE
    "FL": (0.0, 0.65, -1.44), "FR": (0.0, 0.65, -1.44),
    "RL": (0.0, 0.87, -1.37528), "RR": (0.0, 0.87, -1.37528),
}
RANGE = {"hip": (-0.8378, 0.8378), "thigh": (-1.7169, 2.5758), "calf": (-2.80, -0.86)}


def wrap(a):
    return (a + np.pi) % (2 * np.pi) - np.pi


def leg_fk(th1, th2, th3, side):
    """Axle position in the body-fixed hip frame (origin = hip joint, axes = base)."""
    xp = -L2 * np.sin(th2) - L3 * np.sin(th2 + th3)
    zp = -L2 * np.cos(th2) - L3 * np.cos(th2 + th3)
    yp = side * L_Y
    c, s = np.cos(th1), np.sin(th1)
    x = xp
    y = c * yp - s * zp
    z = s * yp + c * zp
    return np.stack([x, y, z], axis=-1), zp


def leg_ik(p, side, leg_down=True):
    """Closed-form IK. p: (N,3) axle in body-fixed hip frame. Returns th1, th2, th3, ok."""
    px, py, pz = p[..., 0], p[..., 1], p[..., 2]
    yp = side * L_Y
    rho2 = py ** 2 + pz ** 2 - yp ** 2
    ok_lat = rho2 >= 0.0
    zp = -np.sqrt(np.maximum(rho2, 0.0))
    if not leg_down:
        zp = -zp
    th1 = wrap(np.arctan2(pz, py) - np.arctan2(zp, yp))
    xp = px
    r2 = xp ** 2 + zp ** 2
    c3 = (r2 - L2 ** 2 - L3 ** 2) / (2.0 * L2 * L3)
    ok_reach = np.abs(c3) <= 1.0
    c3 = np.clip(c3, -1.0, 1.0)
    th3 = -np.arccos(c3)  # knee branch: joint range [-2.80, -0.86] is all-negative
    th2 = wrap(np.arctan2(-xp, -zp) - np.arctan2(L3 * np.sin(th3), L2 + L3 * np.cos(th3)))
    return th1, th2, th3, ok_lat & ok_reach


def in_range(th1, th2, th3):
    return ((th1 >= RANGE["hip"][0]) & (th1 <= RANGE["hip"][1]) &
            (th2 >= RANGE["thigh"][0]) & (th2 <= RANGE["thigh"][1]) &
            (th3 >= RANGE["calf"][0]) & (th3 <= RANGE["calf"][1]))


def main():
    np.set_printoptions(precision=6, suppress=True, linewidth=140)
    model = mujoco.MjModel.from_xml_path(XML)
    data = mujoco.MjData(model)
    print("model nq", model.nq, "nv", model.nv, "nu", model.nu)

    # ---- joint ordering, as the model/env use it -----------------------------
    print("\n== joint order (model qpos order) ==")
    for j in range(model.njnt):
        name = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, j)
        print(f"  jnt {j:2d} qposadr {model.jnt_qposadr[j]:2d} dofadr {model.jnt_dofadr[j]:2d} "
              f"{name:16s} axis {model.jnt_axis[j]} range {model.jnt_range[j]}")
    print("== actuator order ==")
    for a in range(model.nu):
        jname = mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_JOINT, model.actuator_trnid[a, 0])
        print(f"  act {a:2d} {mujoco.mj_id2name(model, mujoco.mjtObj.mjOBJ_ACTUATOR, a):10s} -> joint {jname}")

    jid = {}
    for leg in LEGS:
        for jn in ("hip", "thigh", "calf", "wheel"):
            name = f"{leg}_{jn}_joint"
            j = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, name)
            jid[name] = model.jnt_qposadr[j]
    sid = {leg: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_SITE, f"{leg}_axle") for leg in LEGS}
    bid_hip = {leg: mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, f"{leg}_hip_link") for leg in LEGS}
    bid_base = mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_BODY, "base")
    for leg in LEGS:
        print(f"  {leg}_hip_link body_pos {model.body_pos[bid_hip[leg]]} quat {model.body_quat[bid_hip[leg]]}")

    def set_base_identity():
        data.qpos[:] = 0.0
        data.qpos[3] = 1.0  # quat w

    def fk_all(qleg):
        """qleg: dict leg -> (th1,th2,th3). Returns axle in base, body-fixed hip, rotating hip-link frames."""
        set_base_identity()
        for leg in LEGS:
            data.qpos[jid[f"{leg}_hip_joint"]] = qleg[leg][0]
            data.qpos[jid[f"{leg}_thigh_joint"]] = qleg[leg][1]
            data.qpos[jid[f"{leg}_calf_joint"]] = qleg[leg][2]
        mujoco.mj_kinematics(model, data)
        out = {}
        for leg in LEGS:
            p_world = data.site_xpos[sid[leg]].copy()
            base_pos = data.xpos[bid_base]
            p_base = p_world - base_pos  # base at identity so world == base
            hip_o = data.xpos[bid_hip[leg]]
            R_hip = data.xmat[bid_hip[leg]].reshape(3, 3)
            p_hipfixed = p_world - hip_o
            p_hiplink = R_hip.T @ (p_world - hip_o)
            out[leg] = (p_base, p_hipfixed, p_hiplink)
        return out

    # ---- default pose ----------------------------------------------------------
    print("\n== default pose (INIT_STATE) ==")
    res = fk_all(DEFAULT_Q)
    for leg in LEGS:
        p_base, p_hf, p_hl = res[leg]
        p_cf, zp = leg_fk(*DEFAULT_Q[leg], SIDE[leg])
        print(f"  {leg}: axle base {p_base}  hip-fixed {p_hf}  hip-link(rot) {p_hl}  "
              f"closed-form {p_cf} |err| {np.linalg.norm(p_cf - p_hf):.2e}")
    zmin = min(res[leg][0][2] for leg in LEGS)
    print(f"  standing height (hip=0 so wheel lowest point = axle z - r): {-(zmin - WHEEL_R):.5f} m")
    print(f"  front axle z {res['FL'][0][2]:.5f}, rear axle z {res['RL'][0][2]:.5f}, "
          f"diff {res['FL'][0][2] - res['RL'][0][2]:.2e}")
    print(f"  wheelbase {res['FL'][0][0] - res['RL'][0][0]:.5f} m, track {res['FL'][0][1] - res['FR'][0][1]:.5f} m")

    # Jacobian of axle site wrt leg joints at default
    print("\n== numeric Jacobian d(axle base xyz)/d(hip,thigh,calf) at default pose (m/rad) ==")
    set_base_identity()
    for leg in LEGS:
        data.qpos[jid[f"{leg}_hip_joint"]] = DEFAULT_Q[leg][0]
        data.qpos[jid[f"{leg}_thigh_joint"]] = DEFAULT_Q[leg][1]
        data.qpos[jid[f"{leg}_calf_joint"]] = DEFAULT_Q[leg][2]
    mujoco.mj_kinematics(model, data)
    mujoco.mj_comPos(model, data)
    for leg in LEGS:
        jacp = np.zeros((3, model.nv))
        jacr = np.zeros((3, model.nv))
        mujoco.mj_jacSite(model, data, jacp, jacr, sid[leg])
        cols = [model.jnt_dofadr[mujoco.mj_name2id(model, mujoco.mjtObj.mjOBJ_JOINT, f"{leg}_{jn}_joint")]
                for jn in ("hip", "thigh", "calf")]
        J = jacp[:, cols]
        print(f"  {leg} (rows x,y,z; cols hip,thigh,calf):\n{J}")

    # ---- random validation -----------------------------------------------------
    rng = np.random.default_rng(0)
    N = 5000
    print(f"\n== random validation, N={N} per leg, uniform in joint ranges ==")
    tot = {}
    for leg in LEGS:
        s = SIDE[leg]
        th1 = rng.uniform(*RANGE["hip"], N)
        th2 = rng.uniform(*RANGE["thigh"], N)
        th3 = rng.uniform(*RANGE["calf"], N)
        P_hf = np.zeros((N, 3)); P_hl = np.zeros((N, 3)); P_base = np.zeros((N, 3))
        q = {l: DEFAULT_Q[l] for l in LEGS}
        for i in range(N):
            q[leg] = (th1[i], th2[i], th3[i])
            r = fk_all(q)
            P_base[i], P_hf[i], P_hl[i] = r[leg]
        # closed-form FK check
        P_cf, zp_cf = leg_fk(th1, th2, th3, s)
        fk_err = np.linalg.norm(P_cf - P_hf, axis=1)
        # rotating hip-link frame: y must be constant = s*L_Y
        y_hl_err = np.abs(P_hl[:, 1] - s * L_Y)
        zp_true = P_hl[:, 2]
        leg_down = zp_true < 0
        # IK on the MuJoCo position
        i1, i2, i3, ok = leg_ik(P_hf, s, leg_down=True)
        P_re, _ = leg_fk(i1, i2, i3, s)
        refk_err = np.linalg.norm(P_re - P_hf, axis=1)
        jerr = np.stack([np.abs(wrap(i1 - th1)), np.abs(wrap(i2 - th2)), np.abs(wrap(i3 - th3))], axis=1)
        jerr_down = jerr[leg_down]
        # leg-up samples: the other branch must recover them
        u1, u2, u3, oku = leg_ik(P_hf, s, leg_down=False)
        jerr_up = np.stack([np.abs(wrap(u1 - th1)), np.abs(wrap(u2 - th2)), np.abs(wrap(u3 - th3))], axis=1)[~leg_down]
        inr = in_range(i1, i2, i3)
        radius = np.linalg.norm(P_hf, axis=1)
        print(f"  {leg}: closed-form FK vs MuJoCo |err| max {fk_err.max():.2e} mean {fk_err.mean():.2e}")
        print(f"       rotating hip-link frame y const check: max |y - s*L_Y| {y_hl_err.max():.2e}")
        print(f"       leg-down fraction (z_prime<0 in rotating hip-link frame): {leg_down.mean():.4f}")
        print(f"       IK ok(flag) {ok.mean():.4f}; IK solution within joint ranges: {inr.mean():.4f} "
              f"(leg-down subset {inr[leg_down].mean():.4f})")
        print(f"       re-FK |err| (all samples, leg-down branch) max {refk_err.max():.2e} mean {refk_err.mean():.2e}")
        print(f"       joint err (leg-down subset, n={leg_down.sum()}) max [hip thigh calf] {jerr_down.max(axis=0)} "
              f"mean {jerr_down.mean(axis=0)}")
        if jerr_up.size:
            print(f"       joint err (leg-UP subset, n={(~leg_down).sum()}, leg_down=False branch) max {jerr_up.max(axis=0)}")
        print(f"       axle radius from hip joint: min {radius.min():.4f} max {radius.max():.4f}; "
              f"leg-down&in-range subset min {radius[leg_down & inr].min():.4f} max {radius[leg_down & inr].max():.4f}")
        print(f"       x_prime (thigh-plane fore-aft) range [{P_hl[:, 0].min():.4f}, {P_hl[:, 0].max():.4f}], "
              f"z_prime range [{zp_true.min():.4f}, {zp_true.max():.4f}]")
        tot[leg] = dict(fk=fk_err.max(), refk=refk_err.max(), refk_mean=refk_err.mean(), j=jerr_down.max(),
                        jmean=jerr_down.mean(), rmin=radius.min(), rmax=radius.max())
    print("  SUMMARY max over legs: FK err %.2e, re-FK err max %.2e mean %.2e, joint err max %.2e mean %.2e" % (
        max(v["fk"] for v in tot.values()), max(v["refk"] for v in tot.values()),
        max(v["refk_mean"] for v in tot.values()), max(v["j"] for v in tot.values()),
        max(v["jmean"] for v in tot.values())))

    # analytic planar reach from knee range
    r_min = np.sqrt(L2 ** 2 + L3 ** 2 + 2 * L2 * L3 * np.cos(RANGE["calf"][0]))
    r_max = np.sqrt(L2 ** 2 + L3 ** 2 + 2 * L2 * L3 * np.cos(RANGE["calf"][1]))
    print("\n== analytic workspace ==")
    print(f"  thigh-plane reach r=|(x_prime,z_prime)|: min {r_min:.4f} (calf=-2.80) max {r_max:.4f} (calf=-0.86); "
          f"fully straight would be {L2 + L3:.4f}")
    print(f"  axle distance from hip joint origin: min {np.sqrt(r_min ** 2 + L_Y ** 2):.4f} "
          f"max {np.sqrt(r_max ** 2 + L_Y ** 2):.4f}  (L_Y={L_Y:.8f})")
    print(f"  hip->axle lateral at hip=0: {L_Y:.5f}; body centre->axle lateral at hip=0: {0.0535 + L_Y:.5f}")

    # reachable z range directly under the virtual hip (x_prime=0, y = s*L_Y, hip=0) within thigh/calf limits
    zs = np.linspace(-0.47, -0.05, 4201)
    pts = np.stack([np.zeros_like(zs), L_Y * np.ones_like(zs), zs], axis=1)
    a1, a2, a3, ok = leg_ik(pts, +1.0)
    good = ok & in_range(a1, a2, a3)
    print(f"  x_prime=0 column: reachable z_prime in [{zs[good].min():.4f}, {zs[good].max():.4f}] -> "
          f"standing height (hip=0, +r) [{-zs[good].max() + WHEEL_R:.4f}, {-zs[good].min() + WHEEL_R:.4f}]")
    z0 = leg_fk(*DEFAULT_Q["FL"], +1.0)[0][2]
    xs = np.linspace(-0.45, 0.45, 9001)
    pts = np.stack([xs, L_Y * np.ones_like(xs), z0 * np.ones_like(xs)], axis=1)
    a1, a2, a3, ok = leg_ik(pts, +1.0)
    good = ok & in_range(a1, a2, a3)
    print(f"  at default height z_prime={z0:.4f}: reachable x_prime in [{xs[good].min():.4f}, {xs[good].max():.4f}] "
          f"(joint limits incl.)")
    for dz in (0.06, 0.10, 0.15):
        pts = np.stack([xs, L_Y * np.ones_like(xs), (z0 + dz) * np.ones_like(xs)], axis=1)
        a1, a2, a3, ok = leg_ik(pts, +1.0)
        good = ok & in_range(a1, a2, a3)
        print(f"  at z_prime={z0 + dz:.4f} (lift {dz:.2f}): reachable x_prime in [{xs[good].min():.4f}, {xs[good].max():.4f}]")

    # ---- lift / sweep tables ---------------------------------------------------
    print("\n== joint changes for axle lifts and fore-aft sweeps from the default pose (body-fixed hip frame) ==")
    for leg in ("FL", "RL"):
        s = SIDE[leg]
        q0 = np.array(DEFAULT_Q[leg])
        p0, _ = leg_fk(*q0, s)
        print(f"  {leg}: default q {q0}, axle in hip frame {p0}")
        rows = []
        for dz in (0.06, 0.10, 0.15):
            tgt = p0 + np.array([0, 0, dz])
            a1, a2, a3, ok = leg_ik(tgt[None], s)
            qn = np.array([a1[0], a2[0], a3[0]])
            rows.append((f"lift +{dz:.2f} m", tgt, qn, qn - q0, bool(ok[0] and in_range(*qn))))
        for dx in (-0.10, +0.10):
            tgt = p0 + np.array([dx, 0, 0])
            a1, a2, a3, ok = leg_ik(tgt[None], s)
            qn = np.array([a1[0], a2[0], a3[0]])
            rows.append((f"sweep x {dx:+.2f} m", tgt, qn, qn - q0, bool(ok[0] and in_range(*qn))))
        for dx in (-0.10, +0.10):
            tgt = p0 + np.array([dx, 0, 0.10])
            a1, a2, a3, ok = leg_ik(tgt[None], s)
            qn = np.array([a1[0], a2[0], a3[0]])
            rows.append((f"x {dx:+.2f} & lift +0.10", tgt, qn, qn - q0, bool(ok[0] and in_range(*qn))))
        for dy in (+0.05 * s, -0.05 * s):
            tgt = p0 + np.array([0, dy, 0])
            a1, a2, a3, ok = leg_ik(tgt[None], s)
            qn = np.array([a1[0], a2[0], a3[0]])
            lab = "outboard" if dy * s > 0 else "inboard"
            rows.append((f"lateral {lab} 0.05 m", tgt, qn, qn - q0, bool(ok[0] and in_range(*qn))))
        # wheel directly under the hip joint (y=0) at default height
        tgt = np.array([p0[0], 0.0, p0[2]])
        a1, a2, a3, ok = leg_ik(tgt[None], s)
        qn = np.array([a1[0], a2[0], a3[0]])
        rows.append(("under hip joint (y=0)", tgt, qn, qn - q0, bool(ok[0] and in_range(*qn))))
        for lab, tgt, qn, dq, feas in rows:
            print(f"    {lab:24s} target {tgt}  q {qn}  dq {dq}  feasible {feas}")

    # ---- sign table numerically: +0.1 rad on each joint at default, delta axle ----
    print("\n== sign table: axle displacement (base frame, m) for +0.1 rad on each joint from default ==")
    for leg in LEGS:
        q0 = np.array(DEFAULT_Q[leg])
        p0, _ = leg_fk(*q0, SIDE[leg])
        for k, jn in enumerate(("hip", "thigh", "calf")):
            q1 = q0.copy(); q1[k] += 0.1
            p1, _ = leg_fk(*q1, SIDE[leg])
            print(f"  {leg} +0.1 {jn:5s}: d(axle) {p1 - p0}")

    # ---- full-model check of the default standing height ----
    print("\n== MuJoCo check of default pose at base z = 0.44049 ==")
    set_base_identity()
    data.qpos[2] = 0.44049
    for leg in LEGS:
        data.qpos[jid[f"{leg}_hip_joint"]] = DEFAULT_Q[leg][0]
        data.qpos[jid[f"{leg}_thigh_joint"]] = DEFAULT_Q[leg][1]
        data.qpos[jid[f"{leg}_calf_joint"]] = DEFAULT_Q[leg][2]
    mujoco.mj_forward(model, data)
    for leg in LEGS:
        z = data.site_xpos[sid[leg]][2]
        print(f"  {leg} axle world z {z:.5f}, minus r = {z - WHEEL_R:.6f}")
    print(f"  ncon {data.ncon}; contact dists: {[round(float(data.contact[i].dist), 7) for i in range(data.ncon)]}")


if __name__ == "__main__":
    main()
