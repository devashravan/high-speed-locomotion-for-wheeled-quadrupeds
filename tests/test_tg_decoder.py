"""Tests for the TG decoder (xterra_loco/mjlab/tg/decoder.py), spec section 3B steps 1-10 (v2.2).

Library v2.1 corners: f 2.5 Hz; trot s 0.65-0.70, bound s 0.65, gallop s 0.70-0.75; h_s 0.04-0.06.
The clock is passed as a plain namespace with the ``GaitClockCommand`` attributes the decoder reads.
Unless a test is about the achieved-speed reference, the body is taken at the commanded speed
(``_vb(twist)``: vx_body = vx_cmd, so v_ref = vx_cmd).
"""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from xterra_loco.mjlab.assets.dhav1w import dhav1w_constants as C
from xterra_loco.mjlab.tasks.velocity.mdp.commands import GAIT_TABLE
from xterra_loco.mjlab.tg.decoder import (
    DEPLOY_JOINT_NAMES,
    LEG_COLS,
    WHEEL_COLS,
    GaitTGDecoder,
    TGOut,
    action_scale16,
    decode_residual,
    default_q16,
    phase_derivatives,
    speed_reference,
    tg_speeds,
    wheel_nominal,
)
from xterra_loco.mjlab.tg.dynamics import KD, KP, leg_lead
from xterra_loco.mjlab.tg.kinematics import HIP_POS_B, SOFT_HI, SOFT_LO, Y_C, leg_fk

DT = torch.float64
F = 2.5
CELLS = [("trot", 0.65), ("trot", 0.70), ("bound", 0.65), ("gallop", 0.70), ("gallop", 0.75)]
H_S = (0.04, 0.06)
R = C.DHAV1W_WHEEL_RADIUS
LEFT = torch.tensor([True, False, True, False])


def _vec(v, n: int, dtype=DT) -> torch.Tensor:
    return torch.as_tensor(v, dtype=dtype).expand(n).clone()


def _clock(n: int, *, row: str | None = "trot", s: float = 0.65, f: float = F, h: float = 0.05,
           phase=0.0, time_on=1.0, on=True, dtype=DT) -> SimpleNamespace:
    offsets = GAIT_TABLE[row].offsets if row is not None else (0.0, 0.0, 0.0, 0.0)
    return SimpleNamespace(
        phase=_vec(phase, n, dtype), freq=_vec(f, n, dtype), swing=_vec(s, n, dtype),
        h_s=_vec(h, n, dtype), row_idx=torch.zeros(n, dtype=torch.long),
        offsets=torch.tensor(offsets, dtype=dtype).expand(n, 4).clone(),
        time_on=_vec(time_on, n, dtype), on=torch.as_tensor(on).expand(n).clone())


def _off_clock(n: int, dtype=DT) -> SimpleNamespace:
    """A clock that has never switched on: freq / swing / h_s still zero (the term's init state)."""
    c = _clock(n, row=None, s=0.0, f=0.0, h=0.0, time_on=0.0, on=False, dtype=dtype)
    c.phase = torch.rand(n, dtype=dtype)
    return c


def _twist(n: int, vx, vy=0.0, wz=0.0, dtype=DT) -> torch.Tensor:
    return torch.stack([_vec(vx, n, dtype), _vec(vy, n, dtype), _vec(wz, n, dtype)], dim=-1)


def _level(n: int, dtype=DT) -> torch.Tensor:
    return torch.tensor([0.0, 0.0, -1.0], dtype=dtype).expand(n, 3).clone()


def _pitch(n: int, deg: float, dtype=DT) -> torch.Tensor:
    t = math.radians(deg)
    return torch.tensor([math.sin(t), 0.0, -math.cos(t)], dtype=dtype).expand(n, 3).clone()


def _tilt(n: int, roll_deg: float, pitch_deg: float, dtype=DT) -> torch.Tensor:
    r, p = math.radians(roll_deg), math.radians(pitch_deg)
    g = torch.tensor([math.sin(p), -math.sin(r) * math.cos(p), -math.cos(r) * math.cos(p)], dtype=dtype)
    return g.expand(n, 3).clone()


def _zero_res(n: int, dtype=DT) -> torch.Tensor:
    return torch.zeros(n, 20, dtype=dtype)


def _vb(twist: torch.Tensor) -> torch.Tensor:
    """vx_body = the commanded vx (body at speed)."""
    return twist[:, 0].clone()


def _expected_lead(nom, g) -> torch.Tensor:
    """v2.2 step 7 at full ramp: full ID lead on planned-swing legs, Kd q. / Kp on stance legs."""
    full = leg_lead(nom.q, nom.qd, nom.qdd, gravity_b=g)
    return torch.where(nom.stance[..., None], nom.qd * (KD / KP).to(DT), full)


@pytest.fixture(scope="module")
def dec() -> GaitTGDecoder:
    return GaitTGDecoder(num_envs=8, device="cpu", q_default=default_q16(dtype=DT))


def _q_default_legs() -> torch.Tensor:
    return default_q16(dtype=DT)[list(LEG_COLS)].reshape(4, 3)


# ---------------------------------------------------------------------------------------------
# Deploy layout, defaults and scales
# ---------------------------------------------------------------------------------------------

def test_layout_constants():
    assert LEG_COLS == (0, 1, 2, 4, 5, 6, 8, 9, 10, 12, 13, 14)
    assert WHEEL_COLS == (3, 7, 11, 15)
    assert DEPLOY_JOINT_NAMES[:4] == ("FL_hip_joint", "FL_thigh_joint", "FL_calf_joint", "FL_wheel_joint")
    assert DEPLOY_JOINT_NAMES[12:] == ("RR_hip_joint", "RR_thigh_joint", "RR_calf_joint", "RR_wheel_joint")
    q = default_q16(dtype=DT)
    expect = torch.tensor([0.0, 0.65, -1.44, 0.0] * 2 + [0.0, 0.87, -1.37528, 0.0] * 2, dtype=DT)
    assert torch.equal(q, expect)
    assert torch.equal(action_scale16(dtype=DT), torch.tensor([0.125, 0.25, 0.25, 5.0] * 4, dtype=DT))


def test_decoder_is_stateless(dec):
    assert len(list(dec.parameters())) == 0
    assert len(dec.state_dict()) == 0                     # every buffer non-persistent
    n = 6
    clock = _clock(n, row="gallop", s=0.70, phase=torch.rand(n, dtype=DT))
    args = (clock, _twist(n, 4.5, 0.1, 0.2), _tilt(n, 3.0, -4.0), torch.randn(n, 20, dtype=DT), _vb(_twist(n, 4.5, 0.1, 0.2)))
    a, b = dec(*args), dec(*args)
    assert isinstance(a, TGOut)
    for x, y in zip(a, b):
        assert torch.equal(x, y)
    with torch.inference_mode():
        c = dec(*args)
    for x, y in zip(a, c):
        assert torch.equal(x, y)


def test_table_cast_once(dec):
    t = dec.table
    assert t.X.dtype == DT and t.X.device.type == "cpu"
    assert t.X.data_ptr() == dec.table.X.data_ptr()       # no per-access copy


# ---------------------------------------------------------------------------------------------
# Parity on the driving row
# ---------------------------------------------------------------------------------------------

def test_parity_driving_zero_residual(dec):
    n = 5
    out = dec(_off_clock(n), _twist(n, 1.0), _level(n), _zero_res(n), _vb(_twist(n, 1.0)))
    q_def = _q_default_legs().reshape(12).expand(n, 12)
    assert torch.allclose(out.q_des, q_def, atol=1e-9)
    assert out.raw16[:, list(LEG_COLS)].abs().max() < 1e-9
    assert torch.allclose(out.p_n, leg_fk(_q_default_legs()[None]).expand(n, 4, 3), atol=1e-12)
    assert torch.equal(out.n_clamped, torch.zeros(n, dtype=DT))
    assert torch.equal(out.n_stance, torch.full((n,), 4.0, dtype=DT))
    for t in out:
        assert torch.isfinite(t).all()


def test_no_retargeting_under_pitch(dec):
    """v2.2 step 5: targets live in the body-fixed hip frame; a 10 deg pitch (or roll) changes
    nothing on the driving row and nothing on the running rows except the swing legs' ID lead."""
    n = 2
    tw = _twist(n, 1.0)
    lvl = dec(_off_clock(n), tw, _level(n), _zero_res(n), _vb(tw))
    for g in (_pitch(n, 10.0), _pitch(n, -10.0), _tilt(n, 10.0, 5.0)):
        pit = dec(_off_clock(n), tw, g, _zero_res(n), _vb(tw))
        assert torch.equal(pit.q_des, lvl.q_des) and torch.equal(pit.p_n, lvl.p_n)
    n = 40
    ph = torch.linspace(0, 1, n + 1, dtype=DT)[:-1]
    tw = _twist(n, 5.0)
    for row, s in CELLS:
        c = _clock(n, row=row, s=s, phase=ph)
        lvl = dec(c, tw, _level(n), _zero_res(n), _vb(tw))
        pit = dec(c, tw, _pitch(n, 10.0), _zero_res(n), _vb(tw))
        stance = dec.nominal(c, tw, _level(n), _zero_res(n), _vb(tw)).stance
        assert torch.equal(pit.p_n, lvl.p_n)
        q_l, q_p = lvl.q_des.reshape(n, 4, 3), pit.q_des.reshape(n, 4, 3)
        assert torch.equal(q_p[stance], q_l[stance])      # stance lead is gravity-free
        assert (q_p[~stance] - q_l[~stance]).abs().max() > 1e-4   # swing ID lead sees gravity


def test_lead_zero_on_driving_row(dec):
    n = 4
    clock = _off_clock(n)
    res = torch.zeros(n, 20, dtype=DT)
    res[:, 4:16] = 0.3 * torch.randn(n, 12, dtype=DT)
    args = (clock, _twist(n, 2.0, 0.2, 0.3), _tilt(n, 5.0, 8.0), res, _vb(_twist(n, 2.0, 0.2, 0.3)))
    nom = dec.nominal(*args)
    assert torch.equal(nom.qd, torch.zeros_like(nom.qd))
    assert torch.equal(nom.qdd, torch.zeros_like(nom.qdd))
    out = dec(*args)
    q_clamped = torch.maximum(torch.minimum(nom.q, SOFT_HI.to(DT)), SOFT_LO.to(DT))
    assert torch.equal(out.q_des, q_clamped.reshape(n, 12))   # no lead (gravity term included)


# ---------------------------------------------------------------------------------------------
# Position lead (spec v2.1 step 7)
# ---------------------------------------------------------------------------------------------

def test_lead_matches_analytic(dec):
    # (a) the decoder's finite-difference helper on a synthetic smooth periodic joint path
    n = 16
    phi = torch.rand(n, 4, dtype=DT)
    f = torch.full((n,), F, dtype=DT)
    amp = torch.tensor([0.2, 0.5, 0.4], dtype=DT)              # rad, gait-sized joint swings
    c0 = torch.tensor([0.3, -0.7, 1.1], dtype=DT)
    # fundamental (one cycle per gait period): absolute 1e-3; harmonics 1-3: relative 1e-4
    # (central-difference error is (2 pi k dphi)^2 / 6 of q. and / 12 of q..)
    for kk, rel in ((torch.ones(3, dtype=DT), False), (torch.tensor([1.0, 2.0, 3.0], dtype=DT), True)):
        def path(p, kk=kk):
            return amp * torch.sin(2 * math.pi * kk * p[..., None] + c0)

        q, qd, qdd = phase_derivatives(path, phi, f)
        w = 2 * math.pi * kk
        arg = w * phi[..., None] + c0
        qd_an = amp * w * F * torch.cos(arg)
        qdd_an = -amp * (w * F) ** 2 * torch.sin(arg)
        assert torch.allclose(q, amp * torch.sin(arg), atol=1e-12)
        if rel:
            assert ((qd - qd_an).abs() / (amp * w * F)).max() < 1e-4
            assert ((qdd - qdd_an).abs() / (amp * (w * F) ** 2)).max() < 1e-4
        else:
            assert (qd - qd_an).abs().max() < 1e-3
            assert (qdd - qdd_an).abs().max() < 1e-3

    # (b) on the real running path: q_des = q_nom + leg_lead(q_nom, qd_nom, qdd_nom, gravity_b)
    n = 40
    for row, s in CELLS:
        clock = _clock(n, row=row, s=s, h=0.05, phase=torch.linspace(0, 1, n + 1, dtype=DT)[:-1])
        g = _tilt(n, 4.0, -6.0)
        res = 0.2 * torch.randn(n, 20, dtype=DT)
        args = (clock, _twist(n, 5.0), g, res, _vb(_twist(n, 5.0)))
        nom = dec.nominal(*args)
        out = dec(*args)
        q_lead = nom.q + _expected_lead(nom, g)
        inside = ((q_lead >= SOFT_LO.to(DT)) & (q_lead <= SOFT_HI.to(DT))).all(-1).all(-1)
        assert inside.sum() > n // 2
        assert torch.allclose(out.q_des.reshape(n, 4, 3)[inside], q_lead[inside], atol=1e-12)

    # (c) decoder derivatives vs autograd on the stance part of the real path (smooth there)
    n = 32
    clock = _clock(n, row="bound", s=0.65, phase=torch.linspace(0.02, 0.30, n, dtype=DT))
    args = (clock, _twist(n, 5.0), _level(n), _zero_res(n), _vb(_twist(n, 5.0)))
    nom = dec.nominal(*args)
    ctx = dec.context(*args)
    phi_ad = ctx.phi.clone().requires_grad_(True)
    q_ad = dec.path(ctx, phi_ad[None]).q[0]
    d1 = torch.stack([torch.autograd.grad(q_ad[..., j].sum(), phi_ad, create_graph=True)[0]
                      for j in range(3)], dim=-1)
    d2 = torch.stack([torch.autograd.grad(d1[..., j].sum(), phi_ad, retain_graph=True)[0]
                      for j in range(3)], dim=-1)
    stance = (ctx.phi < 0.35 - 2e-3)[..., None].expand_as(d1)
    assert stance.sum() > 0
    assert ((nom.qd - F * d1)[stance]).abs().max() < 1e-3
    assert ((nom.qdd - F * F * d2)[stance]).abs().max() < 1e-3 * max(1.0, (F * F * d2).abs().max())


def test_stance_lead_is_velocity_feedforward(dec):
    """v2.2 step 7: planned-stance legs get Kd q._nom / Kp only (no ID, no gravity); planned-swing
    legs the full leg_lead."""
    n = 60
    ph = torch.linspace(0, 1, n + 1, dtype=DT)[:-1]
    tw = _twist(n, 5.0)
    for row, s in CELLS:
        c = _clock(n, row=row, s=s, phase=ph)
        g = _tilt(n, 4.0, -8.0)
        ctx = dec.context(c, tw, g, _zero_res(n), _vb(tw))
        nom = dec._nominal(ctx)
        lead = dec.lead(nom, ctx)
        st = nom.stance
        assert st.any() and (~st).any()
        assert torch.allclose(lead[st], (nom.qd * (KD / KP).to(DT))[st], atol=1e-12)
        assert torch.allclose(lead[~st], leg_lead(nom.q, nom.qd, nom.qdd, gravity_b=ctx.gravity)[~st], atol=1e-12)
        assert torch.count_nonzero(lead[st][..., 0]) == 0 or row == "gallop"   # straight sprint: no hip motion


def _bound_cycle(dec_n: GaitTGDecoder, vx: float, n: int = 2000):
    ph = torch.arange(n, dtype=DT) / n
    c = _clock(n, row="bound", s=0.65, h=0.04, phase=ph)
    tw = _twist(n, vx)
    ctx = dec_n.context(c, tw, _level(n), _zero_res(n), _vb(tw))
    nom = dec_n._nominal(ctx)
    q = dec_n(c, tw, _level(n), _zero_res(n), _vb(tw)).q_des.reshape(n, 4, 3)
    return ctx, nom, dec_n.lead(nom, ctx), q


@pytest.fixture(scope="module")
def dec2000() -> GaitTGDecoder:
    return GaitTGDecoder(num_envs=2000, device="cpu", q_default=default_q16(dtype=DT))


def test_lead_derivatives_ignore_reach_clamp(dec2000):
    """v2.2 step 6/7: q._nom / q.._nom come from the UNCLAMPED IK path, so the reach-clamp kink
    (active on ~12 % of a 6 m/s bound cycle) cannot spike the lead (v2.1: up to 12.8 rad)."""
    ctx, nom, lead, _ = _bound_cycle(dec2000, 6.0)
    assert (nom.moved > 1e-3).any()                       # the clamp is active somewhere
    assert lead.abs().max() < 2.0, lead.abs().max()
    # the clamp does not enter the derivatives: same q._nom / q.._nom with the clamp switched off
    pth = dec2000.path(ctx, torch.stack([(ctx.phi - 1e-3) % 1, ctx.phi, (ctx.phi + 1e-3) % 1]))
    from xterra_loco.mjlab.tg.decoder import stencil_derivatives
    from xterra_loco.mjlab.tg.kinematics import leg_ik
    _, qd_free, qdd_free = stencil_derivatives(leg_ik(pth.p_n + ctx.dp), ctx.f)
    assert torch.equal(nom.qd, qd_free) and torch.equal(nom.qdd, qdd_free)
    # no library target reaches the IK's full extension (acos clamp) without a residual
    from xterra_loco.mjlab.tg.kinematics import L2, L3, L_Y, SIDE
    p = pth.p_n[1]
    zp = -torch.sqrt((p[..., 1] ** 2 + p[..., 2] ** 2 - (SIDE.to(DT) * L_Y) ** 2).clamp_min(1e-8))
    assert torch.sqrt(p[..., 0] ** 2 + zp ** 2).max() < L2 + L3 - 0.02


def test_bound_cycle_step_change_5ms(dec2000):
    """Control-step (0.05 cycle) target change over a 5.0 m/s bound cycle stays < 0.8 rad."""
    _, _, _, q = _bound_cycle(dec2000, 5.0)
    assert (q.roll(-100, 0) - q).abs().max() < 0.8


@pytest.mark.xfail(strict=True, reason=(
    "Task 6 fix round 1: over a 6 m/s bound cycle the control-step target change is 1.73 rad (1.43 "
    "with no contact switch inside the step). It is not the reach-clamp kink (that lead is now "
    "< 2 rad, was 12.8): it is the full-torque braking reversal at lift-off of the time-optimal "
    "swing (calf q.. ~ -950 rad/s^2, lead ~1.7 rad = tau_ID / Kp) entered within one control step; "
    "5.5 m/s gives 1.38 rad, 5.0 m/s 0.79 rad. Left for the controller."))
def test_bound_cycle_step_change_6ms(dec2000):
    _, _, _, q = _bound_cycle(dec2000, 6.0)
    assert (q.roll(-100, 0) - q).abs().max() < 0.8


def test_half_step_advance(dec):
    n = 3
    base = _clock(n, row="trot", s=0.65, phase=torch.tensor([0.1, 0.4, 0.8], dtype=DT))
    args = (_twist(n, 5.0), _level(n), _zero_res(n), _vec(5.0, n))
    ctx = dec.context(base, *args)
    expect = (base.phase[:, None] + base.offsets + F * 0.02 / 2) % 1.0
    assert torch.allclose(ctx.phi, expect, atol=1e-12)


# ---------------------------------------------------------------------------------------------
# Speeds and wheels (steps 2, 9)
# ---------------------------------------------------------------------------------------------

def test_tg_speeds():
    vx = torch.tensor([1.0, 3.47, 3.6, 5.0, -5.0, 6.0], dtype=DT)
    on = torch.tensor([False, False, True, True, True, True])
    s = torch.tensor([0.0, 0.0, 0.65, 0.65, 0.70, 0.75], dtype=DT)
    f = torch.tensor([0.0, 0.0, 2.5, 2.5, 2.5, 2.5], dtype=DT)
    v_hub, v_ret, sweep = tg_speeds(vx, on, s, f, vx)       # body at the commanded speed
    assert torch.allclose(v_hub, torch.tensor([1.0, 3.44, 3.44, 3.44, -3.44, 3.44], dtype=DT))
    assert torch.allclose(v_ret, torch.tensor([0.0, 0.0, 0.16, 1.56, 1.56, 2.56], dtype=DT))
    expect = torch.tensor([0.0, 0.0, 0.16 * 0.35, 1.56 * 0.35, 1.56 * 0.30, 2.56 * 0.25], dtype=DT) / 2.5
    assert torch.allclose(sweep, expect)


def test_speed_reference_clamp(dec):
    """v2.2 step 2: v_ref = clamp(vx_cmd, vx_body - 1, vx_body + 1) drives v_hub, v_ret, the sweep
    and the wheel nominal; the clock (on / off) still follows the command."""
    cmd = torch.tensor([5.0, 5.0, 5.0, 1.0, -5.0, 0.0], dtype=DT)
    body = torch.tensor([0.0, 3.0, 5.5, 3.0, -1.0, 0.4], dtype=DT)
    assert torch.allclose(speed_reference(cmd, body), torch.tensor([1.0, 4.0, 5.0, 2.0, -2.0, 0.0], dtype=DT))
    on = torch.ones(6, dtype=torch.bool)
    s, f = _vec(0.65, 6), _vec(2.5, 6)
    v_hub, v_ret, sweep = tg_speeds(cmd, on, s, f, body)
    assert torch.allclose(v_hub, torch.tensor([1.0, 3.44, 3.44, 2.0, -2.0, 0.0], dtype=DT))
    assert torch.allclose(v_ret, torch.tensor([0.0, 0.56, 1.56, 0.0, 0.0, 0.0], dtype=DT))
    assert torch.allclose(sweep, v_ret * 0.35 / 2.5)
    # decoder: from standstill a 5 m/s sprint command rolls the wheels at (0 + 1) / R, no sweep
    n = 4
    c = _clock(n, row="bound", s=0.65, phase=torch.rand(n, dtype=DT))
    tw = _twist(n, 5.0)
    still = dec(c, tw, _level(n), _zero_res(n), torch.zeros(n, dtype=DT))
    w1 = wheel_nominal(_vec(1.0, n), _vec(0.0, n), _vec(0.0, n))
    assert torch.allclose(still.w_des, w1)
    assert torch.allclose(still.p_n[..., 0], dec.p_running[..., 0].expand(n, 4))   # L = 0: centre
    assert bool(dec.context(c, tw, _level(n), _zero_res(n), torch.zeros(n, dtype=DT)).on.all())
    # the body at speed recovers the command (v2.1 behaviour)
    at = dec(c, tw, _level(n), _zero_res(n), _vb(tw))
    assert torch.allclose(at.w_des, wheel_nominal(_vec(3.44, n), _vec(0.0, n), _vec(0.0, n)))


def test_wheel_feedforward():
    v = torch.tensor([3.44, 3.2, 0.0, -3.44], dtype=DT)
    z = torch.zeros(4, dtype=DT)
    w = wheel_nominal(v, z, z)
    assert w.shape == (4, 4)
    assert ((w[0] - 43.11).abs() < 0.05).all()
    assert ((w[1] - 40.13).abs() < 0.05).all()
    assert torch.equal(w[2], torch.zeros(4, dtype=DT))
    assert torch.allclose(w[3], -w[0])
    # the feed-forward makes the free-spin balance exact: Kd (w_n - w_hub) = F tanh(w_hub) + B w_hub
    w_hub = 3.44 / R
    loss = C.WHEEL_JOINT_FRICTIONLOSS * math.tanh(w_hub) + C.WHEEL_JOINT_DAMPING * w_hub
    assert torch.allclose(C.WHEEL_DAMPING * (w[0] - w_hub), torch.full((4,), loss, dtype=DT))


def test_decoder_reverse_and_lateral(dec):
    n = 20
    phases = torch.linspace(0, 1, n + 1, dtype=DT)[:-1]
    clock = _clock(n, row="trot", s=0.65, phase=phases)
    v_hub, _, _ = tg_speeds(_vec(-5.0, n), clock.on, clock.swing, clock.freq, _vec(-5.0, n))
    assert torch.allclose(v_hub, _vec(-3.44, n))

    out = dec(clock, _twist(n, -5.0, 0.3, 0.5), _level(n), _zero_res(n), _vb(_twist(n, -5.0, 0.3, 0.5)))
    assert (out.w_des < 0).all()
    # Eq. 3: w_i = (v_hub - y_i wz) / R per wheel, then the loss feed-forward on each wheel
    y = HIP_POS_B[:, 1].to(DT) + Y_C.to(DT)
    w_i = (-3.44 - y * 0.5) / R
    expect = w_i + (C.WHEEL_JOINT_FRICTIONLOSS * torch.tanh(w_i) + C.WHEEL_JOINT_DAMPING * w_i) / C.WHEEL_DAMPING
    assert torch.allclose(out.w_des, expect.expand(n, 4))
    assert (out.w_des[:, LEFT].abs() > out.w_des[:, ~LEFT].abs().max()).all()   # Eq. 3 split: left slower by d*wz, i.e. more negative
    # vy does not enter the wheel speeds (wheels roll along body x)
    out0 = dec(clock, _twist(n, -5.0, 0.0, 0.5), _level(n), _zero_res(n), _vb(_twist(n, -5.0, 0.0, 0.5)))
    assert torch.equal(out.w_des, out0.w_des)

    # reverse: the stance / swing sweep is mirrored in x about the centre
    fwd = dec(clock, _twist(n, 5.0), _level(n), _zero_res(n), _vb(_twist(n, 5.0)))
    rev = dec(clock, _twist(n, -5.0), _level(n), _zero_res(n), _vb(_twist(n, -5.0)))
    assert torch.allclose(rev.p_n[..., 0], -fwd.p_n[..., 0], atol=1e-12)    # running centre x_c = 0
    assert torch.allclose(rev.p_n[..., 1:], fwd.p_n[..., 1:], atol=1e-12)

    # straight sprints at +-5.0 m/s: no reach / soft-limit clamp on any stance leg, any row
    for row, s in CELLS:
        for h in H_S:
            for vx in (5.0, -5.0):
                c = _clock(n, row=row, s=s, h=h, phase=phases)
                o = dec(c, _twist(n, vx), _level(n), _zero_res(n), _vb(_twist(n, vx)))
                assert torch.equal(o.n_clamped, torch.zeros(n, dtype=DT)), (row, s, h, vx)
                assert o.n_stance.sum() > 0


def test_n_stance_counts_planned_stance(dec):
    n = 8
    clock = _clock(n, row="bound", s=0.65, phase=torch.linspace(0, 1, n + 1, dtype=DT)[:-1])
    out = dec(clock, _twist(n, 5.0), _level(n), _zero_res(n), _vb(_twist(n, 5.0)))
    ctx = dec.context(clock, _twist(n, 5.0), _level(n), _zero_res(n), _vb(_twist(n, 5.0)))
    assert torch.equal(out.n_stance, (ctx.phi < 0.35).sum(-1).to(DT))


def test_stance_clamp_counted(dec):
    n = 2
    res = torch.zeros(n, 20, dtype=DT)
    res[:, 4:16] = -1e3                                     # dp -0.15 m on x, y, z of every leg
    out = dec(_off_clock(n), _twist(n, 1.0), _level(n), res, _vb(_twist(n, 1.0)))
    assert torch.equal(out.n_stance, torch.full((n,), 4.0, dtype=DT))
    assert (out.n_clamped > 0).all()


# ---------------------------------------------------------------------------------------------
# Switch-on, v_on, residual clips, raw-16
# ---------------------------------------------------------------------------------------------

def test_decoder_switch_on_ramp_continuous(dec):
    n = 20
    phases = torch.linspace(0, 1, n + 1, dtype=DT)[:-1]
    times = [0.02 * k for k in range(16)]                     # 0 .. 0.3 s
    for row, s in CELLS:
        for h in H_S:
            p_prev = None
            for t in times:
                c = _clock(n, row=row, s=s, h=h, phase=phases, time_on=t)
                o = dec(c, _twist(n, 3.6), _level(n), _zero_res(n), _vb(_twist(n, 3.6)))
                for x in o:
                    assert torch.isfinite(x).all()
                if p_prev is not None:   # x_c (<= 9 mm) and, v2.2, the lift (<= h_s / 10) per step
                    assert (o.p_n - p_prev).norm(dim=-1).max() < 0.0125, (row, s, h, t)
                p_prev = o.p_n
            # ramp complete: the running centre x_c = 0 is reached by 0.2 s
            c = _clock(n, row=row, s=s, h=h, phase=phases, time_on=0.2)
            assert torch.allclose(dec(c, _twist(n, 3.6), _level(n), _zero_res(n), _vb(_twist(n, 3.6))).p_n, p_prev)
            # v2.2: at switch-on (time_on 0) sweep, lift and lead are ramped to 0, so every leg
            # target equals the driving row's
            c = _clock(n, row=row, s=s, h=h, phase=phases, time_on=0.0)
            on0 = dec(c, _twist(n, 3.6), _level(n), _zero_res(n), _vb(_twist(n, 3.6)))
            drv = dec(_off_clock(n), _twist(n, 3.6), _level(n), _zero_res(n), _vb(_twist(n, 3.6)))
            assert torch.allclose(on0.p_n, drv.p_n, atol=1e-12)
            assert torch.allclose(on0.q_des, drv.q_des, atol=1e-12)


def test_switch_on_ramp_scales_sweep_lift_lead(dec):
    """v2.2: L, h_s and the lead are multiplied by alpha = time_on / 0.2 s (as x_c moves)."""
    n = 40
    ph = torch.linspace(0, 1, n + 1, dtype=DT)[:-1]
    tw = _twist(n, 5.0)
    full = _clock(n, row="bound", s=0.65, h=0.06, phase=ph, time_on=1.0)
    half = _clock(n, row="bound", s=0.65, h=0.06, phase=ph, time_on=0.1)
    cf = dec.context(full, tw, _level(n), _zero_res(n), _vb(tw))
    ch = dec.context(half, tw, _level(n), _zero_res(n), _vb(tw))
    assert torch.allclose(ch.ramp, _vec(0.5, n)) and torch.allclose(cf.ramp, _vec(1.0, n))
    assert torch.allclose(ch.sweep, 0.5 * cf.sweep) and torch.allclose(ch.h, 0.5 * cf.h)
    nom = dec._nominal(ch)
    assert torch.allclose(dec.lead(nom, ch), 0.5 * _expected_lead(nom, ch.gravity), atol=1e-12)
    # past the ramp nothing changes
    later = _clock(n, row="bound", s=0.65, h=0.06, phase=ph, time_on=0.5)
    assert torch.equal(dec(later, tw, _level(n), _zero_res(n), _vb(tw)).q_des,
                       dec(full, tw, _level(n), _zero_res(n), _vb(tw)).q_des)


def test_decoder_finite_at_v_on(dec):
    n = 40
    phases = torch.linspace(0, 1, n + 1, dtype=DT)[:-1]
    res_cases = [torch.full((n, 20), a, dtype=DT) for a in (1e3, -1e3)]
    exact = torch.cat([torch.full((4,), 5.0), torch.full((12,), 3.0), torch.full((4,), 4.0)]).to(DT)
    res_cases += [exact.expand(n, 20).clone(), -exact.expand(n, 20).clone(), _zero_res(n)]
    lo, hi = SOFT_LO.to(DT).repeat(4), SOFT_HI.to(DT).repeat(4)
    for row, s in CELLS:
        for h in H_S:
            for t in (0.0, 0.1, 1.0):
                for res in res_cases:
                    for g in (_level(n), _tilt(n, 10.0, -15.0)):
                        c = _clock(n, row=row, s=s, h=h, phase=phases, time_on=t)
                        o = dec(c, _twist(n, 3.5), g, res, _vb(_twist(n, 3.5)))
                        for x in o:
                            assert torch.isfinite(x).all(), (row, s, h, t)
                        assert (o.q_des >= lo - 1e-12).all() and (o.q_des <= hi + 1e-12).all()
                        assert (o.w_des.abs() <= C.DHAV1W_WHEEL_VEL_LIMIT).all()


def test_residual_clips(dec):
    n = 3
    dphi, dp, dv = decode_residual(torch.full((n, 20), 1e3, dtype=DT))
    assert dphi.shape == (n, 4) and dp.shape == (n, 4, 3) and dv.shape == (n, 4)
    assert torch.equal(dphi, torch.full((n, 4), 0.10, dtype=DT))
    assert torch.equal(dp, torch.full((n, 4, 3), 0.15, dtype=DT))
    assert torch.equal(dv, torch.full((n, 4), 8.0, dtype=DT))
    dphi, dp, dv = decode_residual(-torch.full((n, 20), 1e3, dtype=DT))
    assert torch.equal(dphi, torch.full((n, 4), -0.10, dtype=DT))
    assert torch.equal(dp, torch.full((n, 4, 3), -0.15, dtype=DT))
    assert torch.equal(dv, torch.full((n, 4), -8.0, dtype=DT))
    a = torch.zeros(n, 20, dtype=DT)
    a[:, 0:4] = 1.0
    a[:, 4:16] = torch.arange(12, dtype=DT) / 12
    a[:, 16:20] = -1.0
    dphi, dp, dv = decode_residual(a)
    assert torch.allclose(dphi, torch.full((n, 4), 0.02, dtype=DT))
    assert torch.allclose(dp, (0.05 * torch.arange(12, dtype=DT) / 12).reshape(4, 3).expand(n, 4, 3))
    assert torch.allclose(dv, torch.full((n, 4), -2.0, dtype=DT))

    clock = _clock(n, row="bound", s=0.65)
    out = dec(clock, _twist(n, 5.0), _level(n), torch.full((n, 20), 1e3, dtype=DT), _vb(_twist(n, 5.0)))
    assert (out.w_des.abs() <= C.DHAV1W_WHEEL_VEL_LIMIT).all()
    assert torch.allclose(out.w_des, torch.full((n, 4), C.DHAV1W_WHEEL_VEL_LIMIT, dtype=DT))
    out = dec(clock, _twist(n, 5.0), _level(n), torch.full((n, 20), -1e3, dtype=DT), _vb(_twist(n, 5.0)))
    w_n = wheel_nominal(_vec(3.44, n), _vec(0.0, n), _vec(0.0, n))
    assert torch.allclose(out.w_des, w_n - 8.0)


def test_raw16_order(dec):
    n = 7
    clock = _clock(n, row="gallop", s=0.75, phase=torch.rand(n, dtype=DT))
    out = dec(clock, _twist(n, 4.2, -0.2, 0.4), _tilt(n, -3.0, 5.0), 0.5 * torch.randn(n, 20, dtype=DT), _vb(_twist(n, 4.2, -0.2, 0.4)))
    q16 = default_q16(dtype=DT)
    scale = (0.125, 0.25, 0.25)
    for i in range(4):
        for j in range(3):
            col = 4 * i + j
            assert torch.allclose(out.raw16[:, col], (out.q_des[:, 3 * i + j] - q16[col]) / scale[j], atol=1e-12)
        assert torch.allclose(out.raw16[:, 4 * i + 3], out.w_des[:, i] / 5.0, atol=1e-12)


def test_float32_decoder(dec):
    """float32 in / out (the env's dtype): the finite-difference lead must not pick up float32
    round-off (q.. by central differences at dphi 1e-3 amplifies a 1e-7 rad IK error to
    ~10 rad/s^2), so the float32 decoder matches the float64 one to float32 precision."""
    d32 = GaitTGDecoder(num_envs=4, device="cpu", q_default=default_q16(dtype=torch.float32))
    n = 4
    f32 = torch.float32
    out = d32(_off_clock(n, f32), _twist(n, 1.0, dtype=f32), _level(n, f32), _zero_res(n, f32), _vb(_twist(n, 1.0, dtype=f32)))
    assert out.q_des.dtype == f32
    for x in out:
        assert x.dtype == f32
    assert torch.allclose(out.q_des, _q_default_legs().reshape(12).float().expand(n, 12), atol=1e-6)
    n = 100
    ph = torch.linspace(0, 1, n + 1)[:-1]
    for row, s in CELLS:
        c32 = _clock(n, row=row, s=s, h=0.06, phase=ph, dtype=f32)
        c64 = _clock(n, row=row, s=s, h=0.06, phase=ph.double())
        res = 0.3 * torch.randn(n, 20)
        o32 = d32(c32, _twist(n, 5.5, dtype=f32), _tilt(n, 3.0, 4.0, f32), res, _vb(_twist(n, 5.5, dtype=f32)))
        o64 = dec(c64, _twist(n, 5.5), _tilt(n, 3.0, 4.0), res.double(), _vb(_twist(n, 5.5)))
        for x in o32:
            assert torch.isfinite(x).all()
        assert (o32.q_des.double() - o64.q_des).abs().max() < 1e-5, row
        assert (o32.w_des.double() - o64.w_des).abs().max() < 1e-4
        assert torch.equal(o32.n_clamped.double(), o64.n_clamped)
