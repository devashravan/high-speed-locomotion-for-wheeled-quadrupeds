"""Leg inverse dynamics and the PD position lead of the TG teacher (batched torch, stateless).

Spec v2.1 section 3B step 7 (changed by the pre-flight gate, ``scripts/tg_preflight.py``): the
diagonal-mass lead of v2 failed every library corner because the calf sees a thigh-calf
coupling (M_tc 0.050-0.053) about as large as its own inertia (0.058). This module replaces it.

Model: each leg is the serial chain hip_link (abduction, x) -> thigh_link (y) -> calf_link (y)
-> wheel (y), on a base held fixed (accelerations of the base are not modelled; gravity enters
through ``gravity_b``). Link masses, COMs, inertia tensors, joint axes, body offsets, armature,
damping (and, for reference, frictionloss) are read from the compiled dhav1w.xml (``DHAV1W_XML``); Kp / Kd from
``dhav1w_constants``. The wheel is taken locked to the calf (relative q = q. = q.. = 0): its mass
and inertia ride on the calf, its spin is not modelled. Recursive Newton-Euler in the body
frames, so the full 3-D inertia (products of inertia, off-plane COMs, the hip roll) is exact;
``tests/test_tg_dynamics.py`` checks it against ``mujoco.mj_inverse`` to 1e-6 N.m.

    tau_ID(q, q., q..) = M(q) q.. + C(q, q.) q. + g(q) + b q.        (M includes the armature)
    lead               = (tau_ID + Kd q.) / Kp                      on hip, thigh and calf
    q_des              = q_IK + lead

where b = joint damping 0.1, Kp = 40, Kd = 1 (velocity target 0, so the PD's own damping must be
fed forward too). No friction feed-forward: compensating the MJCF's 0.2 N.m frictionloss as full
Coulomb overshoots MuJoCo's soft frictionloss constraint and cost 0.04-0.07 m/s of touchdown
velocity at the gate; a zero hip lead let the leg sag 0.07 rad under its own weight in the air
and fail touchdown timing (pre-flight fix rounds 1-2). The caller
evaluates (q_nom, q._nom, q.._nom) at the clock phase + f * step_dt / 2 (half-step advance: the
target is zero-order held for one 20 ms control step) -- that lives in the decoder, not here.
"""
from __future__ import annotations

import torch

from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as C

LEGS = ("FL", "FR", "RL", "RR")
_BODIES = ("hip_link", "thigh_link", "calf_link", "wheel")
_JOINTS = ("hip_joint", "thigh_joint", "calf_joint", "wheel_joint")


KP = torch.tensor([C.STIFFNESS_HIP, C.STIFFNESS_HIP, C.STIFFNESS_KNEE], dtype=torch.float64)
KD = torch.tensor([C.DAMPING_HIP, C.DAMPING_HIP, C.DAMPING_KNEE], dtype=torch.float64)

_CACHE: dict = {}


def _load_params() -> dict[str, torch.Tensor]:
    """Chain parameters [4 legs, 4 bodies, ...] (float64, CPU) from the compiled MJCF."""
    if "cpu64" in _CACHE:
        return _CACHE["cpu64"]
    import mujoco
    import numpy as np

    m = mujoco.MjModel.from_xml_path(str(C.DHAV1W_XML))
    pos = np.zeros((4, 4, 3))
    axis = np.zeros((4, 4, 3))
    mass = np.zeros((4, 4))
    com = np.zeros((4, 4, 3))
    inertia = np.zeros((4, 4, 3, 3))
    arm = np.zeros((4, 3))
    damp = np.zeros((4, 3))
    fric = np.zeros((4, 3))
    for i, leg in enumerate(LEGS):
        for k, (bn, jn) in enumerate(zip(_BODIES, _JOINTS)):
            b = m.body(f"{leg}_{bn}")
            j = m.joint(f"{leg}_{jn}")
            assert np.allclose(b.quat, [1, 0, 0, 0]) and np.allclose(m.jnt_pos[j.id], 0.0)
            pos[i, k] = b.pos
            axis[i, k] = m.jnt_axis[j.id]
            mass[i, k] = b.mass[0]
            com[i, k] = b.ipos
            R = np.zeros(9)
            mujoco.mju_quat2Mat(R, b.iquat)
            R = R.reshape(3, 3)
            inertia[i, k] = R @ np.diag(b.inertia) @ R.T
            if k < 3:
                dof = m.jnt_dofadr[j.id]
                arm[i, k] = m.dof_armature[dof]
                damp[i, k] = m.dof_damping[dof]
                fric[i, k] = m.dof_frictionloss[dof]
    t = lambda a: torch.as_tensor(a, dtype=torch.float64)  # noqa: E731
    p = dict(pos=t(pos), axis=t(axis), mass=t(mass), com=t(com), inertia=t(inertia),
             armature=t(arm), damping=t(damp), frictionloss=t(fric),
             g=t(float(np.linalg.norm(m.opt.gravity))))
    _CACHE["cpu64"] = p
    return p


def _params(like: torch.Tensor) -> dict[str, torch.Tensor]:
    key = (like.dtype, like.device)
    if key not in _CACHE:
        _CACHE[key] = {k: v.to(dtype=like.dtype, device=like.device)
                       for k, v in _load_params().items()}
    return _CACHE[key]


def _rot(axis: torch.Tensor, q: torch.Tensor) -> torch.Tensor:
    """Rotation by q [B, 4] about the unit axis [4, 3] -> [B, 4, 3, 3] (child -> parent)."""
    ax = axis.expand(q.shape + (3,))
    x, y, z = ax.unbind(-1)
    zero = torch.zeros_like(x)
    K = torch.stack([zero, -z, y, z, zero, -x, -y, x, zero], dim=-1).reshape(q.shape + (3, 3))
    s, c = torch.sin(q)[..., None, None], torch.cos(q)[..., None, None]
    eye = torch.eye(3, dtype=q.dtype, device=q.device)
    return eye + s * K + (1.0 - c) * (K @ K)


def _mv(R: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return (R @ v[..., None])[..., 0]


def _mtv(R: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
    return (R.transpose(-1, -2) @ v[..., None])[..., 0]


def leg_inverse_dynamics(q: torch.Tensor, qd: torch.Tensor, qdd: torch.Tensor,
                         gravity_b: torch.Tensor | None = None) -> torch.Tensor:
    """Joint torques [B, 4, 3] (hip, thigh, calf) that realise (q, q., q..) [B, 4, 3]:
    M(q) q.. + C(q, q.) q. + g(q) + b q. (armature in M, wheel locked to the calf, no friction).
    ``gravity_b`` [B, 3]: unit gravity direction in the body frame (``projected_gravity_b``);
    default level (0, 0, -1)."""
    P = _params(q)
    B = q.shape[0]
    if gravity_b is None:
        gravity_b = torch.tensor([0.0, 0.0, -1.0], dtype=q.dtype, device=q.device).expand(B, 3)
    a0 = -(P["g"] * gravity_b.to(q))[:, None, :].expand(B, 4, 3)   # base "acceleration" = -g

    zero = torch.zeros_like(q[..., 0])
    w_prev = torch.zeros_like(a0)
    al_prev = torch.zeros_like(a0)
    a_prev = a0
    Rs, Fs, Ns = [], [], []
    for k in range(4):
        qk = q[..., k] if k < 3 else zero
        qdk = qd[..., k] if k < 3 else zero
        qddk = qdd[..., k] if k < 3 else zero
        ax = P["axis"][:, k].expand_as(a0)
        pk = P["pos"][:, k].expand_as(a0)
        R = _rot(P["axis"][:, k], qk)
        w_in = _mtv(R, w_prev)
        w = w_in + ax * qdk[..., None]
        al = _mtv(R, al_prev) + torch.cross(w_in, ax * qdk[..., None], dim=-1) + ax * qddk[..., None]
        a = _mtv(R, a_prev + torch.cross(al_prev, pk, dim=-1)
                 + torch.cross(w_prev, torch.cross(w_prev, pk, dim=-1), dim=-1))
        c = P["com"][:, k].expand_as(a0)
        ac = a + torch.cross(al, c, dim=-1) + torch.cross(w, torch.cross(w, c, dim=-1), dim=-1)
        I = P["inertia"][:, k]
        Fs.append(P["mass"][:, k][None, :, None] * ac)
        Ns.append(_mv(I, al) + torch.cross(w, _mv(I, w), dim=-1))
        Rs.append(R)
        w_prev, al_prev, a_prev = w, al, a

    tau = []
    f_next = n_next = None
    for k in range(3, -1, -1):
        c = P["com"][:, k].expand_as(a0)
        f = Fs[k]
        n = Ns[k] + torch.cross(c, Fs[k], dim=-1)
        if f_next is not None:
            Rn = Rs[k + 1]
            fn = _mv(Rn, f_next)
            f = f + fn
            n = n + _mv(Rn, n_next) + torch.cross(P["pos"][:, k + 1].expand_as(a0), fn, dim=-1)
        if k < 3:
            tau.append((P["axis"][:, k].expand_as(a0) * n).sum(-1))
        f_next, n_next = f, n
    tau = torch.stack(tau[::-1], dim=-1)
    return tau + P["armature"] * qdd + P["damping"] * qd


def leg_lead(q_nom: torch.Tensor, qd_nom: torch.Tensor, qdd_nom: torch.Tensor,
             gravity_b: torch.Tensor | None = None) -> torch.Tensor:
    """Position-target offset [B, 4, 3] for a PD (Kp 40, Kd 1, velocity target 0) to follow the
    nominal (q_nom, q._nom, q.._nom) [B, 4, 3], on all three joints (hip, thigh, calf):
        lead = (tau_ID(q_nom, q._nom, q.._nom) + Kd q._nom) / Kp,
        tau_ID = M(q) q.. + C(q, q.) q. + g(q) + b q.  (``leg_inverse_dynamics``), no friction term.
    q_des = q_nom + leg_lead(...)."""
    tau = leg_inverse_dynamics(q_nom, qd_nom, qdd_nom, gravity_b)
    return (tau + KD.to(q_nom) * qd_nom) / KP.to(q_nom)
