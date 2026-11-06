#!/usr/bin/env python3
"""Pre-flight gate of the TG teacher (spec 2026-11-07-tg-teacher-design.md, section 9 step 0).

    PYTHONUTF8=1 .venv/Scripts/python.exe scripts/tg_preflight.py ctrl
    PYTHONUTF8=1 .venv/Scripts/python.exe scripts/tg_preflight.py swing --corner all
    PYTHONUTF8=1 .venv/Scripts/python.exe scripts/tg_preflight.py swing --leads m0g,rne --phase-adv 0.5

``ctrl`` (step 0a): builds the stage-5 Phase3 env (XT_STAGE=5, 4 envs), steps it 10 times with a zero
action and prints max |data.ctrl[:, :16]| -- the 16 motors of the MJCF that mjlab keeps beside its
own actuators must never carry a torque.

``swing`` (step 0b): a CPU MuJoCo model of dhav1w.xml with the free joint removed (the base is welded
to the world, upright, at the 0.44049 m standing height) and contacts disabled, so the four legs are
dynamically decoupled single legs swinging in the air (the wheel spins freely; stance is position
tracked in the air too). Every leg joint runs mjlab's DcMotor law, reproduced here:
tau = clip_dc(Kp (q* - q) + Kd (0 - qd)) with the torque-speed clip of
``mjlab.actuator.dc_actuator.dc_motor_clip`` (hip/thigh 40 N.m, 19.0315 rad/s; calf 80 N.m,
9.51575 rad/s), computed every 5 ms physics step from the current qpos/qvel and written to the MJCF
motor (gear 1, ctrl range opened); targets are zero-order held over the 4 substeps of a 20 ms
control step and computed from the gait clock at the start of the step, exactly like an mjlab action.
Physics: timestep 0.005, implicitfast, iterations 10 / ls 20 (the velocity env's MujocoCfg); armature,
joint damping 0.1 and frictionloss 0.2 from the MJCF.

Targets: the TG nominal (Task 2 swing table + Hermite lift + stance sweep, x_c = 0, z_c = -0.3545,
y = Y_C) through the closed-form IK, plus the position lead of spec section 3B step 7 (local helper
``position_lead``; Task 5 moves it into the decoder), clamped to the soft joint limits.

Per corner (row, f, s, h_s, v_cmd; hub 3.44) the clock runs 6.5 cycles; evaluated are the 4 swings
per leg whose planned lift-off lies in cycles 2-5 (the tail only lets a late touchdown be seen).
Metrics, worst over the four legs and the evaluated swings:
  dx    axle x (hip frame) at the planned touchdown instant minus the nominal +L/2
  dvx   axle x-velocity there minus the nominal -v_ret
  rms   thigh / calf RMS of (q - q_IK nominal) over the swing samples
  dtd   touchdown timing in cycles: the first instant after the apex at which axle z is back within
        2 mm of z_c, measured path minus nominal path (the same detector on both; on the nominal it
        fires sqrt(2 mm / (12 h_s)) * s = 0.03-0.045 cycle BEFORE psi = 1, because the Hermite lift
        lands with zero slope, so a perfect tracker would fail a comparison against psi = 1)
  dtdLit the literal variant, measured detector instant minus planned psi = 1 (printed, not gated)
GATE: |dx| < 2 cm, |dvx| < 0.2 m/s, rms < 0.1 rad, |dtd| < 0.03 cycle, at every corner, with the
spec lead. ``--leads`` adds diagnostic leads (``id_lead``: m0, m0g, rne) and ``--phase-adv 0.5``
evaluates the targets half a control step ahead (both off the spec, reported only).
"""
from __future__ import annotations

import argparse
import math
import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as C  # noqa: E402
from xterra_loco.mjlab.tg.kinematics import (  # noqa: E402
    HIP_POS_B, SOFT_HI, SOFT_LO, Y_C, Z_C, leg_fk, leg_ik,
)
from xterra_loco.mjlab.tg.profiles import SwingTable, hermite_lift, stance_x, swing_x  # noqa: E402

LEGS = ("FL", "FR", "RL", "RR")
V_HUB = C.WHEEL_MAX_SPEED * C.DHAV1W_WHEEL_RADIUS   # 3.44 m/s
STAND_HEIGHT = 0.44049
PHYS_DT = 0.005
DECIMATION = 4
CTRL_DT = PHYS_DT * DECIMATION

# Position lead (spec 3B step 7): mass-matrix diagonals, PD gains, joint damping.
M_THIGH_FRONT, M_THIGH_REAR, M_CALF = 0.168, 0.175, 0.058
KP, KD, B_JOINT = C.STIFFNESS_HIP, C.DAMPING_HIP, 0.1
D_PHI = 1e-3

# DcMotor parameters per joint slot (hip, thigh, calf).
SAT = np.array([C.EFFORT_HIP, C.EFFORT_HIP, C.EFFORT_KNEE])
FLIM = np.array([C.EFFORT_HIP, C.EFFORT_HIP, C.EFFORT_KNEE])
VLIM = np.array([C.HIP_NO_LOAD_SPEED, C.HIP_NO_LOAD_SPEED, C.KNEE_NO_LOAD_SPEED])
KP_J = np.array([C.STIFFNESS_HIP, C.STIFFNESS_HIP, C.STIFFNESS_KNEE])
KD_J = np.array([C.DAMPING_HIP, C.DAMPING_HIP, C.DAMPING_KNEE])

ROWS = {
    "trot": (0.0, 0.5, 0.5, 0.0),
    "bound": (0.0, 0.0, 0.5, 0.5),
    "gallop": (0.6, 0.5, 0.0, 0.1),
}
H_S = (0.04, 0.06)

GATE_DX, GATE_DVX, GATE_RMS, GATE_DTD = 0.02, 0.2, 0.1, 0.03


@dataclass(frozen=True)
class Corner:
    row: str
    f: float
    s: float
    h: float
    v: float

    @property
    def name(self) -> str:
        return f"{self.row}_v{self.v:.1f}_f{self.f:.1f}_s{self.s:.2f}_h{self.h:.2f}"


def library_corners() -> list[Corner]:
    """Spec 3A corners at 5.0 m/s, plus the 5.5 m/s feasible subset (Task 2 ruling)."""
    cells_50 = {
        "trot": [(f, s) for f in (2.5, 3.0) for s in (0.60, 0.70)],
        "bound": [(2.5, 0.60), (2.5, 0.65), (3.0, 0.60), (3.0, 0.65), (3.5, 0.65)],
        "gallop": [(f, s) for f in (2.5, 3.0) for s in (0.70, 0.75)],
    }
    cells_55 = {
        "trot": [(2.5, 0.65), (2.5, 0.70), (3.0, 0.70)],
        "bound": [(2.5, 0.65)],
        "gallop": [(2.5, 0.75), (3.0, 0.70), (3.0, 0.75)],
    }
    out = []
    for v, cells in ((5.0, cells_50), (5.5, cells_55)):
        for row, fs in cells.items():
            for f, s in fs:
                for h in H_S:
                    out.append(Corner(row, f, s, h, v))
    return out


# ----------------------------------------------------------------------------------------------
# Nominal path, IK and position lead
# ----------------------------------------------------------------------------------------------

class Nominal:
    def __init__(self, c: Corner, table: SwingTable):
        self.c = c
        self.table = table
        self.v_ret = c.v - min(c.v, V_HUB)
        self.L = self.v_ret * (1.0 - c.s) / c.f
        self.off = torch.tensor(ROWS[c.row], dtype=torch.float64)
        self.y = Y_C.to(torch.float64)
        self.m_lead = torch.tensor([[0.0, M_THIGH_FRONT, M_CALF]] * 2 + [[0.0, M_THIGH_REAR, M_CALF]] * 2,
                                   dtype=torch.float64)
        self.lead_on = torch.tensor([0.0, 1.0, 1.0], dtype=torch.float64)

    def leg_phase(self, t: torch.Tensor, dphi: float = 0.0) -> torch.Tensor:
        """[N] times -> [N, 4] leg phases in [0, 1)."""
        return torch.remainder(self.c.f * t[:, None] + self.off[None, :] + dphi, 1.0)

    def axle(self, phi: torch.Tensor) -> torch.Tensor:
        """[N, 4] leg phases -> nominal axle targets [N, 4, 3] in the hip frame."""
        c = self.c
        s = torch.full_like(phi, c.s)
        st = phi < 1.0 - c.s
        u = (phi / (1.0 - c.s)).clamp(0.0, 1.0)
        psi = ((phi - (1.0 - c.s)) / c.s).clamp(0.0, 1.0)
        x_sw = self.L * swing_x(psi, s, torch.full_like(phi, self.v_ret), self.table)
        x = torch.where(st, self.L * stance_x(u), x_sw)
        z = torch.where(st, torch.full_like(phi, Z_C), Z_C + c.h * hermite_lift(psi))
        return torch.stack([x, self.y.expand_as(x), z], dim=-1)

    def joints(self, t: torch.Tensor):
        """q_IK, qd_nom, qdd_nom [N, 4, 3] (central differences in phase, scaled by f, f^2)."""
        q0 = leg_ik(self.axle(self.leg_phase(t)))
        qp = leg_ik(self.axle(self.leg_phase(t, +D_PHI)))
        qm = leg_ik(self.axle(self.leg_phase(t, -D_PHI)))
        f = self.c.f
        qd = (qp - qm) / (2 * D_PHI) * f
        qdd = (qp - 2 * q0 + qm) / D_PHI**2 * f * f
        return q0, qd, qdd


def position_lead(q_ik: torch.Tensor, qd: torch.Tensor, qdd: torch.Tensor, m: torch.Tensor,
                  on: torch.Tensor) -> torch.Tensor:
    """Spec 3B step 7: q_des = q_IK + (M q.. + (Kd + b) q.)/Kp on thigh and calf, 0 on the hip."""
    return q_ik + on * (m * qdd + (KD + B_JOINT) * qd) / KP


def soft_clamp(q: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    lo, hi = SOFT_LO.to(q), SOFT_HI.to(q)
    qc = torch.maximum(torch.minimum(q, hi), lo)
    return qc, (qc - q).abs() > 1e-3


# ----------------------------------------------------------------------------------------------
# Single-leg MuJoCo model with the DcMotor law
# ----------------------------------------------------------------------------------------------

def dc_motor_clip(tau, vel):
    """numpy copy of mjlab.actuator.dc_actuator.dc_motor_clip (per joint slot hip/thigh/calf)."""
    vel_at = VLIM * (1.0 + FLIM / SAT)
    vc = np.clip(vel, -vel_at, vel_at)
    top = np.minimum(SAT * (1.0 - vc / VLIM), FLIM)
    bot = np.maximum(SAT * (-1.0 - vc / VLIM), -FLIM)
    return np.clip(tau, bot, top)


def build_model():
    import mujoco

    spec = mujoco.MjSpec.from_file(str(C.DHAV1W_XML))
    base = spec.body("base")
    for j in list(base.joints):
        if j.type == mujoco.mjtJoint.mjJNT_FREE:
            spec.delete(j)
    for key in list(spec.keys):          # keyframes carry the free joint's 7 qpos
        spec.delete(key)
    base.pos = [0.0, 0.0, STAND_HEIGHT]
    for a in spec.actuators:
        a.ctrllimited = mujoco.mjtLimited.mjLIMITED_FALSE
    m = spec.compile()
    m.opt.timestep = PHYS_DT
    m.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    m.opt.iterations = 10
    m.opt.ls_iterations = 20
    m.opt.disableflags |= mujoco.mjtDisableBit.mjDSBL_CONTACT
    return m


class Leg:
    """qpos / dof / actuator / axle-site indices of the 12 leg joints, [leg, (hip, thigh, calf)]."""

    def __init__(self, m):
        jn = ("hip", "thigh", "calf")
        self.qadr = np.array([[m.joint(f"{l}_{j}_joint").qposadr[0] for j in jn] for l in LEGS])
        self.dadr = np.array([[m.joint(f"{l}_{j}_joint").dofadr[0] for j in jn] for l in LEGS])
        self.act = np.array([[m.actuator(f"{l}_{j}").id for j in jn] for l in LEGS])
        self.site = [m.site(f"{l}_axle").id for l in LEGS]
        assert np.allclose(m.actuator_gear[self.act.ravel(), 0], 1.0)   # ctrl = joint torque


DEFAULT_Q = np.array([[0.0, 0.65, -1.44]] * 2 + [[0.0, 0.87, -1.37528]] * 2)


def id_lead(m, leg: "Leg", q_ik: torch.Tensor, qd: torch.Tensor, qdd: torch.Tensor, mode: str
            ) -> np.ndarray:
    """Diagnostic leads (NOT the spec's): q_IK + (tau + Kd q.)/Kp on all three joints, with
      "m0"   tau = M0 q.. + b q.            M0 = the leg's full 3x3 mass-matrix block at the default pose
      "m0g"  tau = M0 q.. + b q. + g(q)     plus the gravity torque at the nominal pose
      "rne"  tau = M(q) q.. + c(q, q.) + g(q) + b q.   exact inverse dynamics (MuJoCo, couplings)"""
    import mujoco

    d = mujoco.MjData(m)
    Mf = np.zeros((m.nv, m.nv))
    d.qpos[leg.qadr] = DEFAULT_Q
    mujoco.mj_forward(m, d)
    mujoco.mj_fullM(m, d, Mf)
    M0 = Mf.copy()
    out = np.zeros(q_ik.shape)
    for n in range(q_ik.shape[0]):
        d.qpos[:] = 0.0
        d.qvel[:] = 0.0
        d.qpos[leg.qadr] = q_ik[n].numpy()
        if mode == "rne":
            d.qvel[leg.dadr] = qd[n].numpy()
        mujoco.mj_forward(m, d)
        acc = np.zeros(m.nv)
        acc[leg.dadr] = qdd[n].numpy()
        if mode == "rne":
            mujoco.mj_fullM(m, d, Mf)
            tau = (Mf @ acc + d.qfrc_bias)[leg.dadr]
        elif mode == "m0g":
            tau = (M0 @ acc + d.qfrc_bias)[leg.dadr]      # qvel = 0: bias = gravity only
        else:
            tau = (M0 @ acc)[leg.dadr]
        tau = tau + B_JOINT * qd[n].numpy()
        out[n] = q_ik[n].numpy() + (tau + KD_J * qd[n].numpy()) / KP_J
    return out


def simulate(c: Corner, table: SwingTable, lead: str = "diag", n_cycles: float = 6.5,
             gravity: bool = True, clip: bool = True, phase_adv: float = 0.0) -> dict:
    """lead: "diag" (spec 3B step 7), "none", or a diagnostic lead of ``id_lead`` (m0, m0g, rne).
    gravity / clip / phase_adv (targets evaluated phase_adv control steps after the step start)
    are diagnostics; the gate uses the defaults."""
    import mujoco

    m = build_model()
    if not gravity:
        m.opt.gravity[:] = 0.0
    d = mujoco.MjData(m)
    leg = Leg(m)
    nom = Nominal(c, table)
    n_ctrl = int(math.ceil(n_cycles / c.f / CTRL_DT))
    n_phys = n_ctrl * DECIMATION

    # Control-step targets (clock at the start of each step, zero-order held).
    t_ctrl = torch.arange(n_ctrl, dtype=torch.float64) * CTRL_DT
    q_ik, qd, qdd = nom.joints(t_ctrl + phase_adv * CTRL_DT)
    if lead == "diag":
        q_des = position_lead(q_ik, qd, qdd, nom.m_lead, nom.lead_on)
    elif lead in ("m0", "m0g", "rne"):
        q_des = torch.from_numpy(id_lead(m, leg, q_ik, qd, qdd, lead))
    else:
        q_des = q_ik.clone()
    q_des, clamped = soft_clamp(q_des)
    q_des = q_des.numpy()

    # Nominal at every physics sample (for tracking error).
    t_phys = torch.arange(n_phys + 1, dtype=torch.float64) * PHYS_DT
    q_nom_phys = nom.joints(t_phys)[0].numpy()
    p_nom_phys = nom.axle(nom.leg_phase(t_phys)).numpy()

    # Initial state on the nominal path.
    q0, qd0, _ = nom.joints(torch.zeros(1, dtype=torch.float64))
    d.qpos[leg.qadr] = q0[0].numpy()
    d.qvel[leg.dadr] = qd0[0].numpy()
    mujoco.mj_forward(m, d)

    # Frame check: site position relative to the hip == leg_fk(q).
    hip_w = d.xpos[m.body("base").id] + HIP_POS_B.numpy()
    p_site = np.stack([d.site_xpos[s] for s in leg.site]) - hip_w
    p_fk = leg_fk(torch.from_numpy(d.qpos[leg.qadr])[None])[0].numpy()
    assert np.abs(p_site - p_fk).max() < 1e-6, (p_site, p_fk)

    Q = np.zeros((n_phys + 1, 4, 3))
    P = np.zeros((n_phys + 1, 4, 3))
    V = np.zeros((n_phys + 1, 4, 3))
    TAU = np.zeros((n_phys, 4, 3))
    jac = np.zeros((3, m.nv))

    def record(i):
        Q[i] = d.qpos[leg.qadr]
        P[i] = np.stack([d.site_xpos[s] for s in leg.site]) - hip_w
        for k, s in enumerate(leg.site):
            mujoco.mj_jacSite(m, d, jac, None, s)
            V[i, k] = jac @ d.qvel

    record(0)
    i = 0
    for k in range(n_ctrl):
        for _ in range(DECIMATION):
            q, v = d.qpos[leg.qadr], d.qvel[leg.dadr]
            tau = KP_J * (q_des[k] - q) + KD_J * (0.0 - v)
            tau = dc_motor_clip(tau, v) if clip else tau
            d.ctrl[leg.act] = tau
            TAU[i] = tau
            mujoco.mj_step(m, d)
            i += 1
            record(i)

    return dict(t=t_phys.numpy(), Q=Q, P=P, V=V, TAU=TAU, q_nom=q_nom_phys, p_nom=p_nom_phys, nom=nom,
                clamp_frac=float(clamped.any(-1).double().mean()), q_des=q_des, t_ctrl=t_ctrl.numpy())


def touchdown_detect(t: np.ndarray, z: np.ndarray, tl: float, T: float, band: float = 0.002) -> float:
    """First instant after the apex of the swing lifting off at ``tl`` (apex searched over one
    cycle) at which z is back within ``band`` of z_c, linearly interpolated; NaN if never lifted."""
    wa = np.flatnonzero((t >= tl) & (t < tl + T))
    ia = wa[np.argmax(z[wa])]
    if z[ia] <= Z_C + band:
        return float("nan")
    ws = np.flatnonzero((t > t[ia]) & (t < tl + 1.5 * T))
    hit = np.flatnonzero(z[ws] - (Z_C + band) <= 0.0)
    if hit.size == 0:
        return float("nan")
    j = ws[hit[0]]
    z1, z0 = z[j] - (Z_C + band), z[j - 1] - (Z_C + band)
    return float(t[j - 1] + (t[j] - t[j - 1]) * z0 / (z0 - z1))


def metrics(c: Corner, r: dict) -> dict:
    t, P, V, Q, q_nom, nom = r["t"], r["P"], r["V"], r["Q"], r["q_nom"], r["nom"]
    f, s = c.f, c.s
    T = 1.0 / f
    per_leg = []
    for k in range(4):
        off = ROWS[c.row][k]
        # planned lift-offs: f t + off = n + 1 - s
        lifts = [(n + 1.0 - s - off) / f for n in range(-2, 10)]
        lifts = [tl for tl in lifts if T - 1e-9 <= tl < 5 * T - 1e-9][:4]
        assert len(lifts) == 4, (c, k, lifts)
        dx, dvx, dtd, dtd_lit, e_th, e_ca = [], [], [], [], [], []
        for tl in lifts:
            ttd = tl + s * T
            dx.append(np.interp(ttd, t, P[:, k, 0]) - nom.L / 2)
            dvx.append(np.interp(ttd, t, V[:, k, 0]) + nom.v_ret)
            sw = (t >= tl - 1e-9) & (t <= ttd + 1e-9)
            e = Q[sw, k] - q_nom[sw, k]
            e_th.append(e[:, 1])
            e_ca.append(e[:, 2])
            tm = touchdown_detect(t, P[:, k, 2], tl, T)
            tn = touchdown_detect(t, r["p_nom"][:, k, 2], tl, T)
            dtd.append((tm - tn) * f)
            dtd_lit.append((tm - ttd) * f)
        # thigh fundamental (cycles 2-5, exactly 4 periods): phase lag [cycles] and gain vs nominal
        w4 = (t >= T - 1e-9) & (t < 5 * T - 1e-9)
        ph = np.exp(-2j * np.pi * f * t[w4])
        cm, cn = (Q[w4, k, 1] * ph).sum(), (q_nom[w4, k, 1] * ph).sum()
        lag1 = float(-np.angle(cm / cn) / (2 * np.pi))
        gain1 = float(abs(cm) / abs(cn))
        per_leg.append(dict(lag1=lag1, gain1=gain1,
            dx=np.array(dx), dvx=np.array(dvx), dtd=np.array(dtd), dtd_lit=np.array(dtd_lit),
            rms_th=float(np.sqrt(np.mean(np.concatenate(e_th) ** 2))),
            rms_ca=float(np.sqrt(np.mean(np.concatenate(e_ca) ** 2)))))

    def worst(key, legs):
        vals = np.concatenate([np.atleast_1d(per_leg[k][key]) for k in legs])
        if np.isnan(vals).any():
            return float("nan")
        return float(vals[np.argmax(np.abs(vals))])

    out = {}
    for tag, legs in (("F", (0, 1)), ("R", (2, 3)), ("all", (0, 1, 2, 3))):
        out[tag] = {key: worst(key, legs)
                    for key in ("dx", "dvx", "dtd", "dtd_lit", "rms_th", "rms_ca", "lag1", "gain1")}
    a = out["all"]
    out["pass"] = bool(abs(a["dx"]) < GATE_DX and abs(a["dvx"]) < GATE_DVX
                       and a["rms_th"] < GATE_RMS and a["rms_ca"] < GATE_RMS
                       and abs(a["dtd"]) < GATE_DTD)  # NaN compares False -> FAIL
    out["tau_peak"] = np.abs(r["TAU"]).max(axis=(0, 1)).tolist()
    out["clamp_frac"] = r["clamp_frac"]
    return out


# ----------------------------------------------------------------------------------------------
# Subcommands
# ----------------------------------------------------------------------------------------------

def cmd_ctrl(_args) -> None:
    os.environ["XT_STAGE"] = "5"
    from mjlab.envs import ManagerBasedRlEnv

    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase3_env_cfg import (
        dhav1w_phase3_env_cfg,
    )

    device = "cuda:0" if torch.cuda.is_available() else "cpu"
    cfg = dhav1w_phase3_env_cfg(stage=5)
    cfg.scene.num_envs = 4
    env = ManagerBasedRlEnv(cfg, device=device)
    env.reset()
    act = torch.zeros(4, env.action_manager.total_action_dim, device=device)
    for _ in range(10):
        env.step(act)
    ctrl = env.sim.data.ctrl
    mjm = env.sim.mj_model
    names = [mjm.actuator(i).name for i in range(mjm.nu)]
    print(f"device {device}, stage 5, 4 envs, 10 zero-action steps")
    print(f"nu = {mjm.nu}; actuators[:16] = {names[:16]}")
    print(f"actuators[16:] = {names[16:]}")
    print(f"max |data.ctrl[:, :16]| = {ctrl[:, :16].abs().max().item():.6g}")
    if mjm.nu > 16:
        print(f"max |data.ctrl[:, 16:]| = {ctrl[:, 16:].abs().max().item():.6g}  (mjlab's own actuators)")
    env.close()


def fmt(x, w=7, p=3):
    return f"{x:+{w}.{p}f}" if not math.isnan(x) else f"{'nan':>{w}}"


def cmd_swing(args) -> None:
    table = SwingTable.load().to(dtype=torch.float64)
    corners = library_corners()
    if args.corner != "all":
        corners = [c for c in corners if args.corner in c.name]
        if not corners:
            raise SystemExit(f"no corner matches {args.corner!r}")
    leads = args.leads.split(",")

    m = build_model()
    import mujoco
    d = mujoco.MjData(m)
    leg = Leg(m)
    d.qpos[leg.qadr] = DEFAULT_Q
    mujoco.mj_forward(m, d)
    M = np.zeros((m.nv, m.nv))
    mujoco.mj_fullM(m, d, M)
    diag = np.diag(M)[leg.dadr]
    print(f"MuJoCo mass-matrix diagonal at the default pose (incl. armature), hip/thigh/calf: "
          f"FL {np.round(diag[0], 4).tolist()}  RL {np.round(diag[2], 4).tolist()}")
    print(f"lead uses thigh {M_THIGH_FRONT}/{M_THIGH_REAR}, calf {M_CALF}; Kp {KP}, Kd {KD}, b {B_JOINT}\n")

    results = {}
    for lead in leads:
        tag = {"diag": "WITH lead (spec 3B.7, diagonal M)", "none": "WITHOUT lead",
               "m0": "diagnostic lead m0 (constant full 3x3 M)",
               "m0g": "diagnostic lead m0g (constant full M + gravity)",
               "rne": "diagnostic lead rne (exact inverse dynamics)"}[lead]
        if args.phase_adv:
            tag += f", targets {args.phase_adv:g} control step ahead"
        print(f"=== {tag} ===")
        print(f"{'corner':28s} {'L[cm]':>5s} | {'dx[cm]':>7s} {'dvx':>7s} {'rmsTh':>6s} {'rmsCa':>6s} "
              f"{'dtd':>7s} {'dtdLit':>7s} | {'dtdF':>6s} {'dtdR':>6s} | {'lag1':>6s} {'gain1':>5s} | "
              f"{'tauPk h/t/c':>11s} | gate")
        n_pass, clamp_max = 0, 0.0
        for c in corners:
            r = simulate(c, table, lead, phase_adv=args.phase_adv)
            mt = metrics(c, r)
            results[(lead, c.name)] = mt
            a = mt["all"]
            n_pass += mt["pass"]
            clamp_max = max(clamp_max, mt["clamp_frac"])
            tp = "/".join(f"{x:.0f}" for x in mt["tau_peak"])
            print(f"{c.name:28s} {100 * r['nom'].L:5.1f} | {fmt(100 * a['dx'], 7, 2)} {fmt(a['dvx'])} "
                  f"{a['rms_th']:6.3f} {a['rms_ca']:6.3f} {fmt(a['dtd'])} {fmt(a['dtd_lit'])} | "
                  f"{fmt(mt['F']['dtd'], 6)} {fmt(mt['R']['dtd'], 6)} | {fmt(a['lag1'], 6)} {a['gain1']:5.2f} | "
                  f"{tp:>11s} | "
                  f"{'PASS' if mt['pass'] else 'FAIL'}", flush=True)
        print(f"{tag}: {n_pass}/{len(corners)} corners pass the gate "
              f"(|dx| < {100 * GATE_DX:.0f} cm, |dvx| < {GATE_DVX} m/s, rms < {GATE_RMS} rad, "
              f"|dtd| < {GATE_DTD} cycle); max soft-limit clamp fraction {clamp_max:.3f}\n")
    if "diag" in leads:
        ok = all(results[("diag", c.name)]["pass"] for c in corners)
        print(f"OVERALL (spec lead): {'PASS' if ok else 'FAIL'}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("ctrl", help="max |data.ctrl[:, :16]| in the stage-5 env after 10 zero steps")
    sp = sub.add_parser("swing", help="single-leg swing tracking gate")
    sp.add_argument("--corner", default="all", help="'all' or a substring of a corner name")
    sp.add_argument("--leads", default="diag,none",
                    help="comma list of none, diag (spec, gated), m0, m0g, rne (diagnostics)")
    sp.add_argument("--phase-adv", type=float, default=0.0,
                    help="evaluate targets this many control steps after the step start (diagnostic)")
    args = ap.parse_args()
    {"ctrl": cmd_ctrl, "swing": cmd_swing}[args.cmd](args)


if __name__ == "__main__":
    main()
