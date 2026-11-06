"""Leg inverse dynamics and position lead of the TG teacher (xterra_loco/mjlab/tg/dynamics.py).

Reference: ``mujoco.mj_inverse`` on dhav1w.xml with the base welded (free joint deleted), the wheel
locked relative to the calf (qvel = qacc = 0 on the wheel dof), contacts, joint limits and
frictionloss disabled (frictionloss is a constraint in MuJoCo, modelled separately in the lead).
With the base welded the four legs are decoupled, so one mj_inverse checks all four.
"""
from __future__ import annotations

import mujoco
import numpy as np
import pytest
import torch

from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as C
from xterra_loco.mjlab.tg.dynamics import leg_inverse_dynamics, leg_lead
from xterra_loco.mjlab.tg.kinematics import SOFT_HI, SOFT_LO

LEGS = ("FL", "FR", "RL", "RR")
N = 200


def _welded_model(gravity=(0.0, 0.0, -9.81)):
    spec = mujoco.MjSpec.from_file(str(C.DHAV1W_XML))
    for j in list(spec.body("base").joints):
        spec.delete(j)
    for k in list(spec.keys):
        spec.delete(k)
    m = spec.compile()
    m.opt.disableflags |= (mujoco.mjtDisableBit.mjDSBL_CONTACT | mujoco.mjtDisableBit.mjDSBL_LIMIT
                           | mujoco.mjtDisableBit.mjDSBL_FRICTIONLOSS)
    m.opt.gravity[:] = gravity
    return m


def _dofs(m):
    jn = ("hip", "thigh", "calf")
    qadr = np.array([[m.joint(f"{l}_{j}_joint").qposadr[0] for j in jn] for l in LEGS])
    dadr = np.array([[m.joint(f"{l}_{j}_joint").dofadr[0] for j in jn] for l in LEGS])
    return qadr, dadr


def _random_state(seed):
    g = torch.Generator().manual_seed(seed)
    u = torch.rand(N, 4, 3, generator=g, dtype=torch.float64)
    q = SOFT_LO.double() + u * (SOFT_HI - SOFT_LO).double()
    qd = (torch.rand(N, 4, 3, generator=g, dtype=torch.float64) * 2 - 1) * 20.0
    qdd = (torch.rand(N, 4, 3, generator=g, dtype=torch.float64) * 2 - 1) * 600.0
    return q, qd, qdd


def _mj_inverse(m, q, qd, qdd):
    d = mujoco.MjData(m)
    qadr, dadr = _dofs(m)
    out = np.zeros((q.shape[0], 4, 3))
    for n in range(q.shape[0]):
        d.qpos[:] = 0.0
        d.qvel[:] = 0.0
        d.qacc[:] = 0.0
        d.qpos[qadr] = q[n].numpy()
        d.qvel[dadr] = qd[n].numpy()
        d.qacc[dadr] = qdd[n].numpy()
        mujoco.mj_inverse(m, d)
        out[n] = d.qfrc_inverse[dadr]
    return torch.from_numpy(out)


def test_inverse_dynamics_matches_mj_inverse():
    """200 random (q, q., q..) per leg, front and rear, within 1e-6 N.m."""
    q, qd, qdd = _random_state(0)
    ref = _mj_inverse(_welded_model(), q, qd, qdd)
    tau = leg_inverse_dynamics(q, qd, qdd)
    assert tau.shape == (N, 4, 3)
    err = (tau - ref).abs()
    assert err[:, :2].max() < 1e-6, f"front legs: {err[:, :2].max():.3e}"
    assert err[:, 2:].max() < 1e-6, f"rear legs: {err[:, 2:].max():.3e}"


def test_inverse_dynamics_tilted_gravity():
    """Gravity given in the body frame (projected_gravity_b) == MuJoCo with the world gravity
    rotated (the welded base is the identity, so body frame = world frame)."""
    q, qd, qdd = _random_state(1)
    gdir = torch.tensor([0.3, -0.2, -0.93], dtype=torch.float64)
    gdir = gdir / gdir.norm()
    ref = _mj_inverse(_welded_model(tuple((9.81 * gdir).tolist())), q, qd, qdd)
    tau = leg_inverse_dynamics(q, qd, qdd, gravity_b=gdir.expand(N, 3))
    assert (tau - ref).abs().max() < 1e-6


def test_default_gravity_is_level():
    q, qd, qdd = _random_state(2)
    level = torch.tensor([0.0, 0.0, -1.0], dtype=torch.float64).expand(N, 3)
    assert torch.equal(leg_inverse_dynamics(q, qd, qdd),
                       leg_inverse_dynamics(q, qd, qdd, gravity_b=level))


def test_lead_formula():
    """lead = (tau_ID + Kd q.)/Kp on all three joints (hip included), no friction term."""
    q, qd, qdd = _random_state(3)
    tau = leg_inverse_dynamics(q, qd, qdd)
    kp = torch.tensor([C.STIFFNESS_HIP, C.STIFFNESS_HIP, C.STIFFNESS_KNEE], dtype=torch.float64)
    kd = torch.tensor([C.DAMPING_HIP, C.DAMPING_HIP, C.DAMPING_KNEE], dtype=torch.float64)
    lead = leg_lead(q, qd, qdd)
    assert lead.shape == (N, 4, 3)
    assert torch.allclose(lead, (tau + kd * qd) / kp, atol=1e-12, rtol=0)
    assert lead[..., 0].abs().max() > 1e-3          # the hip carries a lead


def test_lead_has_no_friction_term():
    """A Coulomb term would jump by 2 F / Kp = 0.01 rad across q. = 0; the lead is smooth there and
    equals the mj_inverse torque (frictionloss disabled) plus Kd q., over Kp, on every joint."""
    q, _, qdd = _random_state(6)
    m = _welded_model()
    _, dadr = _dofs(m)
    assert np.all(m.dof_frictionloss[dadr] > 0)    # the MJCF has frictionloss; the lead ignores it
    for v in (1e-4, -1e-4):
        qd = torch.full_like(q, v)
        ref = _mj_inverse(m, q, qd, qdd)
        want = (ref + C.DAMPING_HIP * qd) / C.STIFFNESS_HIP
        assert torch.allclose(leg_lead(q, qd, qdd), want, atol=1e-8, rtol=0)
    jump = leg_lead(q, torch.full_like(q, 1e-4), qdd) - leg_lead(q, torch.full_like(q, -1e-4), qdd)
    assert jump.abs().max() < 1e-4


def test_lead_static_is_gravity_compensation():
    """At rest the lead is g(q)/Kp on all three joints (hip, thigh, calf): the PD then holds the
    leg on the nominal against its weight, the hip included (2.8 N.m at the default pose)."""
    q, _, _ = _random_state(4)
    z = torch.zeros_like(q)
    ref = _mj_inverse(_welded_model(), q, z, z)
    lead = leg_lead(q, z, z)
    assert torch.allclose(lead, ref / C.STIFFNESS_HIP, atol=1e-8, rtol=0)
    assert lead[..., 0].abs().max() > 0.02


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
def test_dtype_preserved_and_finite(dtype):
    q, qd, qdd = (t.to(dtype) for t in _random_state(5))
    lead = leg_lead(q, qd, qdd)
    assert lead.dtype == dtype and torch.isfinite(lead).all()
    tau64 = leg_inverse_dynamics(*(t.double() for t in (q, qd, qdd)))
    tau = leg_inverse_dynamics(q, qd, qdd)
    tol = 1e-6 if dtype == torch.float64 else 2e-2
    assert (tau.double() - tau64).abs().max() < tol
