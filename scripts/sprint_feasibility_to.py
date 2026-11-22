"""Sprint feasibility: how fast can DHAV-1W run a periodic trot within its
motors' torque-speed limits? Planar (sagittal) direct-collocation trajectory
optimisation, CasADi + IPOPT, CPU, a few minutes per solve.

Model (from ``assets/dhav1w``; nothing tuned):
  * body: trunk 8.079 kg + the four hip-abduction links 4 x 0.954 kg (held at
    0 rad), pitch inertia about the COM incl. the hip links; optional payload
    on the body at ``--payload_z`` above the base origin.
  * 4 legs in the sagittal plane: hips at x = +-0.2235 m; thigh 0.25 m (1.456
    kg), calf to axle 0.2209 m (0.737 kg), wheel r = 0.086 m (0.562 kg); link
    COMs and pitch inertias from the XML; joint armature 0.013841 (legs) /
    0.01 (wheel); joint damping 0.1 + frictionloss 0.2 (legs), damping 0.0339
    + frictionloss 0.2 (wheel), smoothed.
  * motors: mjlab ``dc_motor_clip`` exactly: tau in [max(-F, -S(1 + w/W)),
    min(F, S(1 - w/W))] with (S = F, W) = thigh (40, 19.03), calf (80, 9.516),
    wheel (14, 45). Joint torque is free inside that band (ideal torque
    control: an UPPER bound on what the PD-controlled robot can do).
  * contact: a stance wheel rolls without slip (planar rolling is holonomic:
    ``x_axle - r * wheel_angle`` and ``z_axle`` are constant), ground force in
    a friction cone ``|Fx| <= mu Fz``, ``Fz >= 0``.
  * lateral / roll dynamics are not modelled (a sagittal trot has the two legs
    of a diagonal on the same side of the pitch axis, so pitch is).
  * ``--abd_torque_max`` [N.m]: the hip-abduction motor (40 N.m). Each stance
    wheel touches ``ABD_LEVER`` = 0.144 m outboard of the abduction axis (XML:
    thigh link y 0.09815 + axle y 0.04597, abduction at 0 rad) and the axis'
    height ``z`` above the ground (the base height ``q[1]``), so the ground
    force loads it with ``tau = ABD_LEVER Fz - z Fy`` (``Fy`` >= 0 pointing
    inward). ``Fy`` is a free variable per stance wheel, bounded by
    ``tau <= abd_torque_max`` and sharing the friction cone with ``Fx``:
    ``Fx^2 + Fy^2 <= (mu Fz)^2``. It is left out of the planar dynamics: a
    trot's two stance wheels sit on opposite sides, so equal inward forces
    cancel. (model_43200 in mjlab, flat dash at 5.5 m/s: hip torque p95
    12-22 N.m at wheel loads up to 450 N, i.e. an effective lever of
    0.04-0.07 m: the policy pushes inward.) Off by default: the
    runs/to_speedcap references have no abduction or lateral-friction limit.

Gait (half a cycle, the other half by symmetry): diagonal A = FL + RR on the
ground for ``T_st``, then all four wheels in the air for ``T_fl`` (``T_fl``
may go to 0: a plain trot); at the end diagonal B touches down with zero
contact velocity (no impact). The end state equals the start state with the
diagonals swapped and x moved on by ``v (T_st + T_fl)``. ``--gait roll``:
all four wheels on the ground the whole time (wheels-only check, must give
~3.44 m/s = the 40 rad/s free-spin speed).

Modes:
  * ``--vmax``: maximise v.        * ``--v 6.5``: fixed v, minimum effort.
Both report infeasibility honestly (IPOPT status).

    python scripts/sprint_feasibility_to.py --vmax --payload 0 --out analysis/feasibility
"""

from __future__ import annotations

import argparse
import json
import math
import os
import time

import casadi as ca
import numpy as np

# ------------------------------------------------------------------ robot ---
G = 9.81
R_WHEEL = 0.086
L_THIGH, L_CALF = 0.25, 0.22088353
HIP_X = (0.2235, -0.2235, 0.2235, -0.2235)  # FA(FL), RA(RR), FB(FR), RB(RL)
M_TRUNK, M_HIPLINK = 8.07906075, 0.954
COM_TRUNK_Z = -0.011647
I_TRUNK_YY, I_HIPLINK_YY = 0.09728527, 0.00114266
M_THIGH, COM_THIGH, I_THIGH = 1.456, (-0.0074643, -0.074231), 0.00864128
M_CALF, COM_CALF, I_CALF = 0.73669, (0.0040567, -0.11950147), 0.00467138
M_WHEEL, I_WHEEL = 0.562, 0.0012
ABD_LEVER = 0.09815 + 0.04596966  # [m] abduction axis -> wheel centre plane, laterally
ARM_LEG, ARM_WHEEL = 0.013841, 0.01
DAMP_LEG, FRIC_LEG = 0.1, 0.2
DAMP_WHEEL, FRIC_WHEEL = 0.03388889, 0.2
THIGH = dict(S=40.0, W=19.0315)
CALF = dict(S=80.0, W=19.0315 / 2.0)
WHEEL = dict(S=14.0, W=45.0)
Q1_RANGE, Q2_RANGE = (-1.7169, 2.5758), (-2.80, -0.86)
NQ = 3 + 4 * 3  # x, z, pitch, then (thigh, calf, wheel) x 4


def rot(a, p):
    """Point p (x, z) in a frame rotated by a about +y (MuJoCo convention)."""
    return ca.vertcat(p[0] * ca.cos(a) + p[1] * ca.sin(a), -p[0] * ca.sin(a) + p[1] * ca.cos(a))


def build_model(payload_kg: float, payload_z: float):
    q = ca.SX.sym("q", NQ)
    qd = ca.SX.sym("qd", NQ)
    base = q[0:2]
    th = q[2]
    m_body = M_TRUNK + 4 * M_HIPLINK + payload_kg
    # body COM and pitch inertia about it (hip links are point-ish masses at the hips)
    pts = [(M_TRUNK, 0.0, COM_TRUNK_Z)] + [(M_HIPLINK, hx, 0.0) for hx in HIP_X] + [(payload_kg, 0.0, payload_z)]
    cx = sum(m * x for m, x, _ in pts) / m_body
    cz = sum(m * z for m, _, z in pts) / m_body
    i_body = I_TRUNK_YY + 4 * I_HIPLINK_YY + sum(m * ((x - cx) ** 2 + (z - cz) ** 2) for m, x, z in pts)
    body_com = base + rot(th, (cx, cz))
    vel = lambda p: ca.jtimes(p, q, qd)  # noqa: E731

    T = 0.5 * m_body * ca.sumsqr(vel(body_com)) + 0.5 * i_body * qd[2] ** 2
    V = m_body * G * body_com[1]
    axles, knees, contact = [], [], []
    for i, hx in enumerate(HIP_X):
        q1, q2, qw = q[3 + 3 * i], q[4 + 3 * i], q[5 + 3 * i]
        a1, a2 = th + q1, th + q1 + q2
        a3 = a2 + qw
        hip = base + rot(th, (hx, 0.0))
        knee = hip + rot(a1, (0.0, -L_THIGH))
        axle = knee + rot(a2, (0.0, -L_CALF))
        p_th = hip + rot(a1, COM_THIGH)
        p_ca = knee + rot(a2, COM_CALF)
        a1d, a2d = ca.jtimes(a1, q, qd), ca.jtimes(a2, q, qd)
        a3d = ca.jtimes(a3, q, qd)
        T += 0.5 * M_THIGH * ca.sumsqr(vel(p_th)) + 0.5 * I_THIGH * a1d ** 2
        T += 0.5 * M_CALF * ca.sumsqr(vel(p_ca)) + 0.5 * I_CALF * a2d ** 2
        T += 0.5 * M_WHEEL * ca.sumsqr(vel(axle)) + 0.5 * I_WHEEL * a3d ** 2
        T += 0.5 * ARM_LEG * (qd[3 + 3 * i] ** 2 + qd[4 + 3 * i] ** 2) + 0.5 * ARM_WHEEL * qd[5 + 3 * i] ** 2
        V += G * (M_THIGH * p_th[1] + M_CALF * p_ca[1] + M_WHEEL * axle[1])
        axles.append(axle)
        knees.append(knee)
        contact.append(ca.vertcat(axle[0] - R_WHEEL * a3, axle[1]))  # rolling contact "position"

    M = ca.hessian(T, qd)[0]
    dTdq = ca.gradient(T, q)
    dVdq = ca.gradient(V, q)
    cor = ca.jtimes(ca.mtimes(M, qd), q, qd) - dTdq + dVdq  # Mdot qd - dT/dq + dV/dq
    qdd = ca.SX.sym("qdd", NQ)
    tau = ca.SX.sym("tau", 12)
    F = ca.SX.sym("F", 8)  # (Fx, Fz) per leg
    Q = ca.SX.zeros(NQ)
    for i in range(4):
        for j, (damp, fric) in enumerate(((DAMP_LEG, FRIC_LEG), (DAMP_LEG, FRIC_LEG), (DAMP_WHEEL, FRIC_WHEEL))):
            k = 3 + 3 * i + j
            Q[k] += tau[3 * i + j] - damp * qd[k] - fric * ca.tanh(qd[k] / 0.05)
        Jc = ca.jacobian(contact[i], q)
        Q += ca.mtimes(Jc.T, F[2 * i:2 * i + 2])
    resid = ca.mtimes(M, qdd) + cor - Q
    f_dyn = ca.Function("dyn", [q, qd, qdd, tau, F], [resid])
    f_c = ca.Function("contact", [q], [ca.horzcat(*contact)])  # 2 x 4
    f_cv = ca.Function("contact_vel", [q, qd], [ca.jtimes(ca.horzcat(*contact), q, qd)])
    f_knee = ca.Function("knee_z", [q], [ca.vertcat(*[k[1] for k in knees])])
    f_axle = ca.Function("axle", [q], [ca.horzcat(*axles)])
    f_com = ca.Function("com", [q], [body_com])
    mass_total = m_body + 4 * (M_THIGH + M_CALF + M_WHEEL)
    return dict(dyn=f_dyn, c=f_c, cv=f_cv, knee=f_knee, axle=f_axle, com=f_com, mass=mass_total)


# ------------------------------------------------------------- problem ---
def swap_legs(v):
    """Swap diagonals A <-> B in a q-like vector (legs FA, RA, FB, RB)."""
    idx = list(range(3)) + [3 + 3 * j + k for j in (2, 3, 0, 1) for k in range(3)]
    return v[idx]


def solve(args, v_fixed=None, init=None):
    mdl = build_model(args.payload, args.payload_z)
    opti = ca.Opti()
    roll = args.gait == "roll"
    n1, n2 = args.n_stance, (0 if roll else args.n_flight)
    N = n1 + n2 + 1  # nodes
    Tst = opti.variable()
    Tfl = opti.variable() if not roll else 0.0
    v = opti.variable() if v_fixed is None else v_fixed
    Q = opti.variable(NQ, N)
    QD = opti.variable(NQ, N)
    QDD = opti.variable(NQ, N)
    TAU = opti.variable(12, N)
    FRC = opti.variable(8, N)
    FY = opti.variable(4, N)  # inward lateral force per wheel (only with --abd_torque_max)
    phase = ["st"] * n1 + ["fl"] * n2  # interval phases
    dt = [Tst / n1 if p == "st" else Tfl / n2 for p in phase]
    # which legs are on the ground at node k
    def down(k):
        if roll:
            return (0, 1, 2, 3)
        return (0, 1) if k <= n1 else ()

    for k in range(N):
        opti.subject_to(mdl["dyn"](Q[:, k], QD[:, k], QDD[:, k], TAU[:, k], FRC[:, k]) == 0)
        on = down(k)
        cz = mdl["c"](Q[:, k])
        for i in range(4):
            fx, fz = FRC[2 * i, k], FRC[2 * i + 1, k]
            if i in on:
                opti.subject_to(fz >= 0)
                if args.abd_torque_max is not None:  # inward Fy relieves the hip, from the shared cone
                    fy = FY[i, k]
                    opti.subject_to(fy >= 0)
                    opti.subject_to(ABD_LEVER * fz - Q[1, k] * fy <= args.abd_torque_max)
                    opti.subject_to(fx ** 2 + fy ** 2 <= (args.mu * fz) ** 2)
                else:
                    opti.subject_to(fx <= args.mu * fz)
                    opti.subject_to(fx >= -args.mu * fz)
                opti.subject_to(cz[1, i] == R_WHEEL)
            else:
                opti.subject_to(fx == 0)
                opti.subject_to(fz == 0)
                if not (k == N - 1 and i in (2, 3)):
                    opti.subject_to(cz[1, i] >= R_WHEEL + args.clearance)
        opti.subject_to(mdl["knee"](Q[:, k]) >= 0.06)
        for i in range(4):
            opti.subject_to(opti.bounded(Q1_RANGE[0], Q[3 + 3 * i, k], Q1_RANGE[1]))
            opti.subject_to(opti.bounded(Q2_RANGE[0], Q[4 + 3 * i, k], Q2_RANGE[1]))
            for j, m in enumerate((THIGH, CALF, WHEEL)):
                # the dc_motor_clip band as four linear inequalities (smooth for IPOPT)
                w, t, S, W, f = QD[3 + 3 * i + j, k], TAU[3 * i + j, k], m["S"], m["W"], args.torque_frac
                opti.subject_to(t <= f * S)
                opti.subject_to(t >= -f * S)
                opti.subject_to(t <= f * S * (1 - w / W))
                opti.subject_to(t >= -f * S * (1 + w / W))
                if args.speed_frac is not None:  # the sim2sim evaluator fails a joint past its no-load speed
                    opti.subject_to(opti.bounded(-W * args.speed_frac, w, W * args.speed_frac))
        opti.subject_to(opti.bounded(-0.35, Q[2, k], 0.35))  # pitch
    # trapezoidal collocation
    for k in range(N - 1):
        h = dt[k]
        opti.subject_to(Q[:, k + 1] == Q[:, k] + 0.5 * h * (QD[:, k] + QD[:, k + 1]))
        opti.subject_to(QD[:, k + 1] == QD[:, k] + 0.5 * h * (QDD[:, k] + QDD[:, k + 1]))
    # stance wheels roll: contact x constant over the stance
    for i in down(0):
        last = N - 1 if roll else n1
        for k in range(1, last + 1):
            opti.subject_to(mdl["c"](Q[:, k])[0, i] == mdl["c"](Q[:, 0])[0, i])
    # touchdown without impact (start of stance): contact velocity 0
    cv0 = mdl["cv"](Q[:, 0], QD[:, 0])
    for i in down(0):
        opti.subject_to(cv0[:, i] == 0)
    # periodicity with the diagonals swapped (roll: no swap needed but harmless)
    Thalf = Tst + Tfl
    q_end, qd_end = Q[:, N - 1], QD[:, N - 1]
    q0s, qd0s = swap_legs(Q[:, 0]), swap_legs(QD[:, 0])
    keep = [1, 2] + [3 + 3 * i + j for i in range(4) for j in (0, 1)]  # wheel angles drift
    opti.subject_to(q_end[keep] == q0s[keep])
    opti.subject_to(q_end[0] == q0s[0] + v * Thalf)
    opti.subject_to(qd_end == qd0s)
    # B lands at the end with zero contact velocity (= A at the start, by the swap)
    if not roll:
        opti.subject_to(Tst >= args.min_stance)
        opti.subject_to(Tst <= 0.3)
        opti.subject_to(Tfl >= 0.0)
        opti.subject_to(Tfl <= 0.2)
    else:
        opti.subject_to(Tst == 0.2)  # steady rolling: the duration is arbitrary
    opti.subject_to(Q[0, 0] == 0)
    if v_fixed is None:
        opti.subject_to(v >= 0.5)
        opti.subject_to(v <= 12.0)

    # objective: effort (normalised torque^2, time-weighted) and, for --vmax, -v
    eff = 0
    for k in range(N):
        h = dt[min(k, N - 2)]
        for i in range(4):
            for j, m in enumerate((THIGH, CALF, WHEEL)):
                eff += h * (TAU[3 * i + j, k] / m["S"]) ** 2
    eff = eff / Thalf
    smooth = sum(ca.sumsqr(TAU[:, k + 1] - TAU[:, k]) for k in range(N - 1)) * 1e-5
    smooth += 1e-6 * ca.sumsqr(FY)  # keeps the unused / free lateral forces at their smallest
    opti.minimize((-v * 10.0 + 0.01 * eff if v_fixed is None else eff) + smooth)

    # initial guess: default stance, rolling at v0
    v0 = v_fixed if v_fixed is not None else args.v_guess
    th0 = 0.0
    q_def = np.zeros(NQ)
    q_def[1] = 0.44
    for i, hx in enumerate(HIP_X):
        q_def[3 + 3 * i] = 0.65 if hx > 0 else 0.87
        q_def[4 + 3 * i] = -1.44
    Ts0, Tf0 = (0.08, 0.04) if not roll else (0.2, 0.0)
    for k in range(N):
        t = (Ts0 / n1) * min(k, n1) + ((Tf0 / n2) * (k - n1) if (k > n1 and n2) else 0.0)
        g = q_def.copy()
        g[0] = v0 * t
        g[2] = th0
        for i in range(4):
            g[5 + 3 * i] = v0 * t / R_WHEEL
        opti.set_initial(Q[:, k], g)
        gd = np.zeros(NQ)
        gd[0] = v0
        for i in range(4):
            gd[5 + 3 * i] = v0 / R_WHEEL
        opti.set_initial(QD[:, k], gd)
        opti.set_initial(FRC[:, k], [0.0, mdl["mass"] * G / 2.0] * 4)
    opti.set_initial(Tst, Ts0)
    if not roll:
        opti.set_initial(Tfl, Tf0)
    if v_fixed is None:
        opti.set_initial(v, v0)

    if init is not None:  # warm start from a neighbouring solution, x rescaled to the new speed
        tr = init["traj"]
        q_i = np.array(tr["q"])
        vi = init["v"]
        if v_fixed is not None and vi > 0:
            q_i = q_i.copy()
            q_i[0] *= v_fixed / vi
        opti.set_initial(Q, q_i)
        opti.set_initial(QD, np.array(tr["qd"]))
        opti.set_initial(QDD, np.array(tr["qdd"]))
        opti.set_initial(TAU, np.array(tr["tau"]))
        opti.set_initial(FRC, np.array(tr["F"]))
        if "fy" in init:
            opti.set_initial(FY, np.array(init["fy"]))
        opti.set_initial(Tst, init["T_stance"])
        if not roll:
            opti.set_initial(Tfl, init["T_flight"])
    opti.solver("ipopt", {"print_time": False, "expand": True},
                {"max_iter": args.max_iter, "print_level": 0, "sb": "yes", "tol": 1e-6,
                 "acceptable_tol": 1e-4, "mu_strategy": "adaptive"})
    t0 = time.time()
    try:
        sol = opti.solve()
        ok, stats = True, sol.stats()
        val = sol.value
    except RuntimeError:
        ok, stats = False, opti.stats()
        val = opti.debug.value
    out = dict(ok=ok, status=stats.get("return_status"), iters=stats.get("iter_count"), wall_s=time.time() - t0)
    q, qd, qdd, tau, frc = val(Q), val(QD), val(QDD), val(TAU), val(FRC)
    Tst_v = float(val(Tst))
    Tfl_v = float(val(Tfl)) if not roll else 0.0
    v_v = float(val(v)) if v_fixed is None else float(v_fixed)
    out.update(v=v_v, T_stance=Tst_v, T_flight=Tfl_v, period=2 * (Tst_v + Tfl_v),
               duty=Tst_v / (2 * (Tst_v + Tfl_v)) if Tst_v + Tfl_v > 0 else float("nan"))
    use = {}
    for j, (nm, m) in enumerate((("thigh", THIGH), ("calf", CALF), ("wheel", WHEEL))):
        w = qd[[3 + 3 * i + j for i in range(4)], :]
        t = tau[[3 * i + j for i in range(4)], :]
        cap = np.where(t >= 0, np.minimum(m["S"], m["S"] * (1 - w / m["W"])),
                       -np.maximum(-m["S"], m["S"] * (-1 - w / m["W"])))
        use[nm] = dict(max_speed=float(np.abs(w).max()), max_speed_frac=float(np.abs(w).max() / m["W"]),
                       max_torque=float(np.abs(t).max()),
                       max_curve_use=float(np.max(np.abs(t) / np.maximum(cap, 1e-6))))
    out["joints"] = use
    out["stance_calf"] = [float(q[4, 0]), float(q[4, n1 if not roll else 0])]  # FA at TD / LO
    out["stance_calf_rear"] = [float(q[7, 0]), float(q[7, n1 if not roll else 0])]
    out["body_z"] = [float(q[1].min()), float(q[1].max())]
    out["pitch_deg"] = [math.degrees(float(q[2].min())), math.degrees(float(q[2].max()))]
    out["peak_Fz"] = float(frc[1::2].max())
    fy = val(FY) if args.abd_torque_max is not None else np.zeros((4, N))
    on_mask = np.array([[i in down(k) for k in range(N)] for i in range(4)])
    abd = np.where(on_mask, ABD_LEVER * frc[1::2] - q[1][None, :] * fy, 0.0)
    out["peak_abd_torque"] = float(abd.max())
    out["peak_fy_frac"] = float(np.max(np.where(on_mask, fy / np.maximum(frc[1::2], 1.0), 0.0)))
    out["fy"] = fy.tolist()
    out["mass"] = float(mdl["mass"])
    out["traj"] = dict(q=q.tolist(), qd=qd.tolist(), qdd=qdd.tolist(), tau=tau.tolist(), F=frc.tolist())
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gait", choices=("trot", "roll"), default="trot")
    ap.add_argument("--vmax", action="store_true")
    ap.add_argument("--v", type=float, nargs="*", default=[])
    ap.add_argument("--sweep", type=float, nargs=3, metavar=("V0", "V1", "DV"), default=None,
                    help="fixed-speed solves from V0 up by DV (warm-started), until one fails; then halves DV twice")
    ap.add_argument("--v_guess", type=float, default=5.0)
    ap.add_argument("--payload", type=float, default=0.0)
    ap.add_argument("--payload_z", type=float, default=0.05)
    ap.add_argument("--torque_frac", type=float, default=1.0, help="scale the whole motor curve (0.9 = training's soft limit)")
    ap.add_argument("--mu", type=float, default=0.8)
    ap.add_argument("--abd_torque_max", type=float, default=None,
                    help="[N.m] hip-abduction torque bound, with inward lateral force sharing the friction cone; "
                         "off by default")
    ap.add_argument("--speed_frac", type=float, default=None,
                    help="bound every joint speed by this fraction of its no-load speed (1.0 = runs/to_speedcap)")
    ap.add_argument("--clearance", type=float, default=0.005, help="[m] swing wheel above the floor")
    ap.add_argument("--min_stance", type=float, default=0.03)
    ap.add_argument("--n_stance", type=int, default=20)
    ap.add_argument("--n_flight", type=int, default=12)
    ap.add_argument("--max_iter", type=int, default=3000)
    ap.add_argument("--out", default="analysis/feasibility")
    ap.add_argument("--tag", default="")
    ap.add_argument("--init", default=None, help="a solution JSON to warm-start the first solve from")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    def report(r, vf):
        name = f"{args.gait}_{'vmax' if vf is None else f'v{vf:g}'}_p{args.payload:g}_t{args.torque_frac:g}{args.tag}"
        with open(os.path.join(args.out, name + ".json"), "w") as fh:
            json.dump({"args": vars(args), **r}, fh)
        j = r["joints"]
        print(f"{name}: {'OK ' if r['ok'] else 'FAIL'} [{r['status']}, {r['iters']} it, {r['wall_s']:.0f} s] "
              f"v {r['v']:.2f} m/s | period {r['period']:.3f} s duty {r['duty']:.2f} flight {r['T_flight']:.3f} s | "
              f"thigh w {j['thigh']['max_speed']:.1f} ({j['thigh']['max_speed_frac']:.2f}) use {j['thigh']['max_curve_use']:.2f} | "
              f"calf w {j['calf']['max_speed']:.1f} ({j['calf']['max_speed_frac']:.2f}) use {j['calf']['max_curve_use']:.2f} | "
              f"wheel w {j['wheel']['max_speed']:.1f} use {j['wheel']['max_curve_use']:.2f} | "
              f"calf FA td/lo {r['stance_calf'][0]:+.2f}/{r['stance_calf'][1]:+.2f} RA {r['stance_calf_rear'][0]:+.2f}/{r['stance_calf_rear'][1]:+.2f} | "
              f"body z {r['body_z'][0]:.3f}-{r['body_z'][1]:.3f} pitch {r['pitch_deg'][0]:+.1f}..{r['pitch_deg'][1]:+.1f} deg | "
              f"Fz peak {r['peak_Fz']:.0f} N (abd {r['peak_abd_torque']:.0f} N.m, Fy/Fz {r['peak_fy_frac']:.2f})", flush=True)

    init = None
    if args.init:
        with open(args.init) as fh:
            init = json.load(fh)
    for vf in ([None] if args.vmax else []) + list(args.v):
        report(solve(args, vf, init), vf)
    if args.sweep:
        v, v1, dv = args.sweep
        prev, best, refine = init, None, 0
        while v <= v1 + 1e-9:
            r = solve(args, round(v, 4), prev)
            report(r, round(v, 4))
            if r["ok"]:
                prev, best = r, r
                v += dv
            elif refine < 2 and best is not None:
                dv /= 2.0
                v = best["v"] + dv
                refine += 1
            else:
                break
        print(f"SWEEP highest feasible v = {best['v'] if best else float('nan'):.3f} m/s "
              f"(payload {args.payload:g} kg, torque x{args.torque_frac:g}, mu {args.mu:g}, abd {args.abd_torque_max})", flush=True)


if __name__ == "__main__":
    main()
