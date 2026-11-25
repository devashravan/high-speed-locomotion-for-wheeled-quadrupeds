"""Unit tests for the Exp A8 "landing" reward terms (fake env, no simulator):
signs, gating, per-stance / per-touchdown bookkeeping, and the routes around
each term that its guard is meant to close."""

import math
from types import SimpleNamespace

import pytest
import torch

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

DT, PDT = 0.02, 0.005  # policy and physics step (decimation 4)


class _Contact:
    def __init__(self, n=2, h=4):
        self.data = SimpleNamespace(
            force_history=torch.zeros(1, n, h, 3),
            current_contact_time=torch.zeros(1, n),
        )
        self.first = torch.zeros(1, n, dtype=torch.bool)

    def compute_first_contact(self, dt):
        return self.first


def _env(vx=6.0, n_wheels=2, **robot):
    data = SimpleNamespace(heading_w=torch.zeros(1), **robot)
    env = SimpleNamespace(
        scene={"robot": SimpleNamespace(data=data), "contact": _Contact(n_wheels)},
        command_manager=SimpleNamespace(get_command=lambda n: torch.tensor([[vx, 0.0, 0.0]])),
        step_dt=DT,
        physics_dt=PDT,
        num_envs=1,
        device="cpu",
        episode_length_buf=torch.tensor([10]),
    )
    return env


GATE = {"command_name": "twist", "v0": 3.0, "v1": 4.0}


# ----------------------------------------------------------------- braking --
def _brake(env, fx, fz, **kw):
    """One policy step with wheel 0 pushing (fx, 0, fz) on the ground on every
    substep (fz < 0 = loaded); wheel 1 in the air."""
    fh = torch.zeros(1, 2, 4, 3)
    fh[0, 0, :, 0] = fx
    fh[0, 0, :, 2] = fz
    env.scene["contact"].data.force_history = fh
    return float(xr.front_stance_braking(env, sensor_name="contact", wheel_ids=(0, 1), **GATE, **kw))


def test_braking_counted_once_at_lift_off():
    env = _env()
    # ground pushes the wheel back = the wheel pushes the ground forward (+x)
    assert _brake(env, 20.0, -300.0) == 0.0
    assert _brake(env, 20.0, -300.0) == 0.0
    out = _brake(env, 0.0, 0.0)  # lift-off
    jx, jz = -20.0 * 8 * PDT, 300.0 * 8 * PDT
    assert out == pytest.approx(-jx / jz / DT)
    assert _brake(env, 0.0, 0.0) == 0.0  # nothing carried over


def test_braking_pushed_back_within_the_stance_is_free():
    env = _env()
    _brake(env, 30.0, -300.0)  # landing brakes
    _brake(env, -35.0, -300.0)  # the same stance pushes it back
    assert _brake(env, 0.0, 0.0) == 0.0


def test_unloading_the_wheel_does_not_lower_it():
    a, b = _env(), _env()
    for env, s in ((a, 1.0), (b, 0.5)):
        _brake(env, 20.0 * s, -300.0 * s)
        _brake(env, 20.0 * s, -300.0 * s)
    assert _brake(a, 0.0, 0.0) == pytest.approx(_brake(b, 0.0, 0.0))


def test_braking_tap_uses_the_floor_and_the_cap():
    env = _env()
    # a 15 N tap: Jz 0.3 N s < floor 2 N s, so ratio = relu(-Jx) / 2
    _brake(env, 15.0, -10.0)
    assert _brake(env, 0.0, 0.0) == pytest.approx(15.0 * 4 * PDT / 2.0 / DT)
    env = _env()
    _brake(env, 600.0, -300.0)  # absurd ratio 2 -> capped at 0.5
    assert _brake(env, 0.0, 0.0) == pytest.approx(0.5 / DT)


@pytest.mark.parametrize("vx", [2.5, -6.0])
def test_braking_gated_off(vx):
    env = _env(vx=vx)
    _brake(env, 20.0, -300.0)
    assert _brake(env, 0.0, 0.0) == 0.0


def test_braking_state_cleared_on_reset():
    env = _env()
    _brake(env, 20.0, -300.0)
    env.episode_length_buf = torch.tensor([1])
    assert _brake(env, 0.0, 0.0) == 0.0


# ------------------------------------------------------------ knee overlap --
def _overlap(w, tau, in_contact=False, vx=6.0):
    """w, tau: (thigh, calf) of leg 0; leg 1 idle."""
    env = _env(vx=vx, joint_vel=torch.tensor([[w[0], w[1], 0.0, 0.0]]),
               qfrc_actuator=torch.tensor([[tau[0], tau[1], 0.0, 0.0]]))
    if in_contact:
        env.scene["contact"].data.force_history[0, 0, :, 2] = -300.0
    cfg = SimpleNamespace(name="robot", joint_ids=[0, 1, 2, 3])
    return float(xr.front_swing_knee_overlap(env, sensor_name="contact", asset_cfg=cfg, wheel_ids=(0, 1), **GATE))


def test_overlap_prices_the_late_swing_fight():
    # thigh swings forward (-5) and brakes (+20 N m -> -100 W); knee
    # straightens (+6) and drives (+10 N m -> +60 W): min = 60 W
    assert _overlap((-5.0, 6.0), (20.0, 10.0)) == pytest.approx(60.0)
    assert _overlap((-5.0, 6.0), (20.0, 40.0)) == pytest.approx(100.0)


@pytest.mark.parametrize("w,tau", [
    ((3.0, -6.0), (-20.0, -10.0)),  # early swing: thigh still moving back, knee folding
    ((3.0, 6.0), (-20.0, 10.0)),  # thigh moving back: not the forward swing
    ((-5.0, 6.0), (-20.0, 10.0)),  # thigh drives the forward swing: no braking
    ((-5.0, -6.0), (20.0, -10.0)),  # knee folds: nothing thrown forward
    ((-5.0, 6.0), (20.0, -10.0)),  # knee straightening passively (braked)
])
def test_overlap_zero_elsewhere(w, tau):
    assert _overlap(w, tau) == 0.0


def test_overlap_zero_on_the_ground_and_gated():
    assert _overlap((-5.0, 6.0), (20.0, 10.0), in_contact=True) == 0.0
    assert _overlap((-5.0, 6.0), (20.0, 10.0), vx=2.0) == 0.0
    assert _overlap((-5.0, 6.0), (20.0, 10.0), vx=-6.0) == 0.0


# ------------------------------------------------------ touchdown guards --
def _load(env, substeps=(0, 1, 2, 3), wheels=(0, 1), fz=-300.0):
    """Set this step's contact history: ``wheels`` loaded on ``substeps``
    (index 0 = newest), everything else in the air."""
    fh = torch.zeros(1, 2, 4, 3)
    for w in wheels:
        for h in substeps:
            fh[0, w, h, 2] = fz
    env.scene["contact"].data.force_history = fh


def test_touchdown_thigh_forward_reads_the_step_before():
    env = _env(joint_vel=torch.tensor([[-2.0, 3.0]]))
    cfg = SimpleNamespace(name="robot", joint_ids=[0, 1])
    f = lambda: float(xr.front_touchdown_thigh_forward(env, sensor_name="contact", asset_cfg=cfg, wheel_ids=(0, 1), **GATE))
    _load(env, substeps=())
    assert f() == 0.0  # in the air: no touchdown
    env.scene["robot"].data.joint_vel = torch.tensor([[4.0, 3.0]])  # thigh flipped on landing
    _load(env, substeps=(0, 1))
    # leg 0 was swinging forward at -2 rad/s one step earlier: (0 - -2) / 2 = 1
    assert f() == pytest.approx(1.0 / DT)
    env.scene["robot"].data.joint_vel = torch.tensor([[-2.0, 3.0]])
    assert f() == 0.0  # still in the same stance: counted once, whatever the thigh does
    assert f() == 0.0


def test_touchdown_light_kiss_is_not_a_landing():
    env = _env(joint_vel=torch.tensor([[-2.0, -2.0]]))
    cfg = SimpleNamespace(name="robot", joint_ids=[0, 1])
    f = lambda: float(xr.front_touchdown_thigh_forward(env, sensor_name="contact", asset_cfg=cfg, wheel_ids=(0, 1), **GATE))
    _load(env, substeps=())
    f()
    _load(env, substeps=(0, 1), fz=-5.0)  # rim brushing the ground at 5 N
    assert f() == 0.0


def test_touchdown_knee_bend():
    env = _env(joint_pos=torch.tensor([[-1.74, -1.44]]), default_joint_pos=torch.tensor([[-1.44, -1.44]]))
    cfg = SimpleNamespace(name="robot", joint_ids=[0, 1])
    f = lambda: float(xr.front_touchdown_knee_bend(env, sensor_name="contact", asset_cfg=cfg, wheel_ids=(0, 1), **GATE))
    _load(env, substeps=())
    f()
    _load(env)
    # leg 0 was 0.30 rad more bent than default: (0.30 - 0.1396) / 0.1; leg 1 at default: 0
    assert f() == pytest.approx((0.30 - 0.1396) / 0.1 / DT, rel=1e-4)


def test_touchdown_ahead():
    a = SimpleNamespace(name="robot", body_ids=[0, 1])
    s = SimpleNamespace(name="robot", site_ids=[0, 1])

    def run(axle_x, axle_v, substeps, **kw):
        env = _env(body_link_pos_w=torch.zeros(1, 2, 3),
                   site_pos_w=torch.tensor([[[axle_x, 0.0, 0.0], [0.05, 0.0, 0.0]]]),
                   root_link_lin_vel_w=torch.tensor([[6.0, 0.0, 0.0]]),
                   site_lin_vel_w=torch.tensor([[[axle_v, 0.0, 0.0], [6.0, 0.0, 0.0]]]))
        f = lambda: float(xr.front_touchdown_ahead(env, sensor_name="contact", asset_cfg=a, site_cfg=s, wheel_ids=(0, 1), **GATE, **kw))
        _load(env, substeps=())
        f()
        _load(env, substeps=substeps)
        return f()

    # landed on the newest substep, no sweep yet: 13 cm -> (13 - 8) / 5; leg 1 at 5 cm: free
    assert run(0.13, 6.0, (0,), x_max=0.08) == pytest.approx((0.13 - 0.08) / 0.05 / DT)
    # landed 3.5 substeps ago (oldest loaded index 3), sweeping back at 2 m/s since:
    # seen at 13 - 2 x 0.0175 = 9.5 cm, moved back to 13 cm
    assert run(0.13 - 2.0 * 3.5 * PDT, 4.0, (0, 1, 2, 3), x_max=0.08) == pytest.approx((0.13 - 0.08) / 0.05 / DT, rel=1e-4)
    # default cap 10 cm: a 9 cm landing is free, 13 cm costs (13 - 10) / 5
    assert run(0.09, 6.0, (0,)) == 0.0
    assert run(0.13, 6.0, (0,)) == pytest.approx((0.13 - 0.10) / 0.05 / DT, rel=1e-4)


def test_swing_floor():
    heights = torch.full((1, 4 * 9), 0.30)
    heights[0, 4] = 0.086 + 0.005  # leg 0: rim 5 mm above the ground
    env = _env(joint_vel=torch.tensor([[-3.0, -3.0]]))
    env.scene["patch"] = SimpleNamespace(data=SimpleNamespace(heights=heights, distances=torch.ones(1, 36)))
    s = SimpleNamespace(name="robot", site_ids=[0, 1, 2, 3])
    a = SimpleNamespace(name="robot", joint_ids=[0, 1])
    f = lambda: float(xr.front_swing_floor(env, sensor_name="contact", height_sensor_name="patch", site_cfg=s,
                                           asset_cfg=a, wheel_ids=(0, 1), **GATE))
    assert f() == pytest.approx((0.015 - 0.005) / 0.015)
    env.scene["robot"].data.joint_vel = torch.tensor([[2.0, -3.0]])  # leg 0 retracting: landing is fine
    assert f() == 0.0


# ------------------------------------------------------------- safety ----
def test_joint_default_offset_excess():
    env = _env(joint_pos=torch.tensor([[0.65 + math.radians(30.0), -1.44 - math.radians(40.0)]]),
               default_joint_pos=torch.tensor([[0.65, -1.44]]))
    up = SimpleNamespace(name="robot", joint_ids=[0])
    lo = SimpleNamespace(name="robot", joint_ids=[1])
    assert float(xr.joint_default_offset_excess(env, up, upper=math.radians(25.0))) == pytest.approx(
        (math.radians(5.0) / 0.1) ** 2, rel=1e-4, abs=1e-5)
    assert float(xr.joint_default_offset_excess(env, lo, lower=-math.radians(35.0), **GATE)) == pytest.approx(
        (math.radians(5.0) / 0.1) ** 2, rel=1e-4, abs=1e-5)
    assert float(xr.joint_default_offset_excess(env, up, upper=math.radians(35.0))) == 0.0
    env2 = _env(vx=2.0, joint_pos=env.scene["robot"].data.joint_pos, default_joint_pos=env.scene["robot"].data.default_joint_pos)
    assert float(xr.joint_default_offset_excess(env2, lo, lower=-math.radians(35.0), **GATE)) == 0.0


def test_wheel_clearance():
    p = torch.tensor([[[0.2, 0.2, 0.0], [0.2, -0.2, 0.0], [0.0, 0.2, 0.0], [-0.4, -0.2, 0.0]]])
    env = _env(body_link_pos_w=p)
    cfg = SimpleNamespace(name="robot", body_ids=[0, 1, 2, 3])
    # only FL-RL is inside 2 x 0.086 + 0.06 = 0.232 m (0.20 apart)
    assert float(xr.wheel_clearance(env, cfg)) == pytest.approx(0.232 - 0.20)


def test_motor_operating_region():
    act = SimpleNamespace(
        target_ids=torch.tensor([0, 1]), stiffness=torch.tensor([[40.0, 40.0]]), damping=torch.tensor([[1.0, 1.0]]),
        saturation_effort=torch.tensor([[40.0, 40.0]]), velocity_limit_motor=torch.tensor([[19.0, 19.0]]),
        force_limit=torch.tensor([[40.0, 40.0]]))
    wheel = SimpleNamespace(target_ids=torch.tensor([2]))  # no saturation_effort: skipped
    data = SimpleNamespace(
        joint_pos=torch.zeros(1, 3), joint_vel=torch.tensor([[9.5, 9.5, 30.0]]),
        joint_pos_target=torch.tensor([[0.25, 1.0, 0.0]]), joint_vel_target=torch.tensor([[9.5, 9.5, 0.0]]),
        joint_effort_target=torch.zeros(1, 3))
    env = _env()
    env.scene["robot"] = SimpleNamespace(data=data, actuators=[act, wheel])
    cfg = SimpleNamespace(name="robot", joint_ids=[0, 1])
    # at 9.5 rad/s the motor gives 40 (1 - 9.5/19) = 20 N m: joint 0 asks 10 (inside),
    # joint 1 asks 40 -> 20 over -> (20/40)^2
    assert float(xr.motor_operating_region(env, cfg)) == pytest.approx(0.25)
    # a selected joint whose actuator has no torque-speed curve is skipped, not an error
    cfg_all = SimpleNamespace(name="robot", joint_ids=[0, 1, 2])
    assert float(xr.motor_operating_region(env, cfg_all)) == pytest.approx(0.25)
