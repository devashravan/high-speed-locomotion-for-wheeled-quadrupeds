"""Stage-5 sprint fine-tune rewards (Phase3-Sprint task): the wheel braking penalty and the
air-time floor. Physics: wheel rim speed caps at 3.44 m/s, so above that every grounded wheel
skids and brakes; the penalty prices that skid (friction power ~ |F| x slip)."""
from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from mjlab.managers.scene_entity_config import SceneEntityCfg
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr


def _env(cmd_vx, v_body, v_axle_x, omega, force_n, air=None):
    """4 wheels. ``v_axle_x``, ``omega``, ``force_n`` are per-wheel lists; identity base quat."""
    B, W = 1, 4
    twist = torch.tensor([[cmd_vx, 0.0, 0.0]])
    force = torch.zeros(B, W, 3)
    force[0, :, 2] = torch.tensor(force_n)
    sensor = SimpleNamespace(data=SimpleNamespace(
        force=force, force_history=force.unsqueeze(2),
        current_air_time=torch.tensor([air]) if air is not None else None))
    site_v = torch.zeros(B, W, 3)
    site_v[0, :, 0] = torch.tensor(v_axle_x)
    robot = SimpleNamespace(data=SimpleNamespace(
        site_lin_vel_w=site_v,
        root_link_quat_w=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        root_link_lin_vel_b=torch.tensor([[v_body, 0.0, 0.0]]),
        joint_vel=torch.tensor([omega]),
    ))
    scene = {"wheels_ground_contact": sensor, "robot": robot}
    return SimpleNamespace(num_envs=B, device="cpu", step_dt=0.02, scene=scene,
                           command_manager=SimpleNamespace(get_command=lambda n: twist))


SITE = SceneEntityCfg("robot", site_names=("FL_axle", "FR_axle", "RL_axle", "RR_axle"), preserve_order=True)
SITE.site_ids = [0, 1, 2, 3]
WHEEL = SceneEntityCfg("robot", joint_names=("FL_wheel_joint", "FR_wheel_joint", "RL_wheel_joint", "RR_wheel_joint"),
                       preserve_order=True)
WHEEL.joint_ids = [0, 1, 2, 3]
KW = dict(sensor_name="wheels_ground_contact", site_cfg=SITE, wheel_cfg=WHEEL, command_name="twist",
          v0=3.0, v1=3.5)


def test_wheel_brake_prices_skid_times_load():
    # Two wheels down carrying 100 N each, axle moving 4.65 m/s, wheel spinning 38 rad/s
    # (rim 3.27 m/s): skid 1.38 m/s each -> 2 x 100 x 1.38 = 276. Full gate at cmd 5.
    r = xr.wheel_brake(_env(5.0, 4.65, [4.65] * 4, [38.0] * 4, [100.0, 100.0, 0.0, 0.0]), **KW)
    assert r.item() == pytest.approx(2 * 100.0 * (4.65 - 38.0 * 0.086), rel=1e-4)


def test_wheel_brake_zero_when_rolling_or_airborne():
    # Clean rolling (rim = axle speed) and wheels in the air both cost nothing.
    assert xr.wheel_brake(_env(5.0, 3.0, [3.0] * 4, [3.0 / 0.086] * 4, [100.0] * 4), **KW).item() == pytest.approx(0.0, abs=1e-6)
    assert xr.wheel_brake(_env(5.0, 4.65, [4.65] * 4, [38.0] * 4, [0.0] * 4), **KW).item() == 0.0


def test_wheel_brake_ignores_overspin_and_is_gated_by_command():
    # Wheel spinning faster than the axle (spin-up, rim 4.3 > 4.0) is not a brake: 0.
    assert xr.wheel_brake(_env(5.0, 4.0, [4.0] * 4, [50.0] * 4, [100.0] * 4), **KW).item() == 0.0
    # Below the gate (cmd 2.0 < v0 3.0) the term is off even if skidding.
    assert xr.wheel_brake(_env(2.0, 4.65, [4.65] * 4, [38.0] * 4, [100.0] * 4), **KW).item() == 0.0
    # Skid is capped at max_slip per wheel.
    r = xr.wheel_brake(_env(5.0, 9.0, [9.0] * 4, [0.0] * 4, [100.0, 0, 0, 0]), max_slip=2.0, **KW)
    assert r.item() == pytest.approx(200.0)


def test_wheel_air_time_floor():
    # Below min_air nothing is paid; above it, the excess up to the cap.
    e = _env(5.0, 4.0, [4.0] * 4, [40.0] * 4, [0.0] * 4, air=[0.04, 0.10, 0.30, 0.00])
    r = xr.wheel_air_time(e, sensor_name="wheels_ground_contact", command_name="twist", v0=3.0, v1=3.5,
                          max_air=0.25, min_air=0.05)
    assert r.item() == pytest.approx((0.0 + 0.05 + 0.20 + 0.0) / 4)
    r0 = xr.wheel_air_time(e, sensor_name="wheels_ground_contact", command_name="twist", v0=3.0, v1=3.5,
                           max_air=0.25)
    assert r0.item() == pytest.approx((0.04 + 0.10 + 0.25 + 0.0) / 4)  # default min_air 0: unchanged
