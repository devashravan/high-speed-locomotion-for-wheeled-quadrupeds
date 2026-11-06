"""Unit tests for the log-only gait / propulsion metrics (mdp/gait_metrics.py).

CPU only, no simulator: a hand-built fake env with known forces, joint
torques/velocities and contact states.

    pytest tests/test_gait_metrics.py -q
"""

from __future__ import annotations

import math
from types import SimpleNamespace

import pytest
import torch

from xterra_loco.mjlab.tasks.velocity.mdp import gait_metrics as gm

LEGS = gm.LEG_ORDER
JOINTS = [f"{leg}_{j}_joint" for leg in LEGS for j in ("hip", "thigh", "calf", "wheel")]
SITES = [f"{leg}_axle" for leg in LEGS]
B = 2


def _env(yaw=0.0, cmd_x=3.0):
    nj = len(JOINTS)
    data = SimpleNamespace(
        heading_w=torch.full((B,), yaw),
        root_link_lin_vel_w=torch.zeros(B, 3),
        qfrc_actuator=torch.zeros(B, nj),
        joint_vel=torch.zeros(B, nj),
        site_lin_vel_w=torch.zeros(B, 4, 3),
    )
    robot = SimpleNamespace(data=data, joint_names=tuple(JOINTS), site_names=tuple(SITES))
    sensor_data = SimpleNamespace(
        force=torch.zeros(B, 4, 3),
        found=torch.zeros(B, 4),
        last_air_time=torch.zeros(B, 4),
    )
    first = torch.zeros(B, 4)
    sensor = SimpleNamespace(data=sensor_data, compute_first_contact=lambda dt: first)
    cmd = torch.zeros(B, 3)
    cmd[:, 0] = cmd_x
    env = SimpleNamespace(
        scene={"robot": robot, "wheels_ground_contact": sensor},
        command_manager=SimpleNamespace(get_command=lambda name: cmd),
        step_dt=0.02,
    )
    return env, robot.data, sensor_data, first, cmd


def _j(leg, joint):
    return JOINTS.index(f"{leg}_{joint}_joint")


def _stand(sensor_data, fz=50.0):
    sensor_data.force[..., 2] = fz / gm.FORCE_ON_ROBOT_SIGN
    sensor_data.found[:] = 1.0


# ------------------------------------------------------------------ thrust
def test_thrust_splits_propulsion_and_braking_along_heading():
    env, data, s, _, _ = _env(yaw=0.0)
    _stand(s)
    s.force[:, 0, 0] = 30.0 / gm.FORCE_ON_ROBOT_SIGN   # FL pushes forward
    s.force[:, 1, 0] = -10.0 / gm.FORCE_ON_ROBOT_SIGN  # FR brakes
    assert torch.allclose(gm.contact_thrust(env, part="pos"), torch.full((B,), 30.0))
    assert torch.allclose(gm.contact_thrust(env, part="neg"), torch.full((B,), -10.0))
    assert torch.allclose(gm.contact_thrust(env, part="net"), torch.full((B,), 20.0))


def test_thrust_uses_heading_not_world_x():
    env, data, s, _, _ = _env(yaw=math.pi / 2)  # facing +y
    _stand(s)
    s.force[:, 2, 1] = 40.0 / gm.FORCE_ON_ROBOT_SIGN  # world +y = forward
    s.force[:, 3, 0] = 40.0 / gm.FORCE_ON_ROBOT_SIGN  # world +x = sideways
    assert torch.allclose(gm.contact_thrust(env, part="net"), torch.full((B,), 40.0), atol=1e-4)


def test_thrust_ignores_unloaded_or_light_contacts():
    env, data, s, _, _ = _env()
    _stand(s, fz=5.0)  # below the 20 N load threshold
    s.force[..., 0] = 30.0 / gm.FORCE_ON_ROBOT_SIGN
    assert torch.allclose(gm.contact_thrust(env, part="pos"), torch.zeros(B))


# ------------------------------------------------------------------- power
def test_wheel_and_leg_power_signs_and_load_split():
    env, data, s, _, _ = _env()
    _stand(s)
    s.found[:, 3] = 0.0  # RR in the air
    data.qfrc_actuator[:, _j("FL", "wheel")] = 2.0
    data.joint_vel[:, _j("FL", "wheel")] = 30.0          # +60 W
    data.qfrc_actuator[:, _j("FL", "thigh")] = 10.0
    data.joint_vel[:, _j("FL", "thigh")] = 2.0           # +20 W, loaded leg
    data.qfrc_actuator[:, _j("FR", "calf")] = 5.0
    data.joint_vel[:, _j("FR", "calf")] = -1.0           # -5 W, loaded leg
    data.qfrc_actuator[:, _j("RR", "hip")] = 3.0
    data.joint_vel[:, _j("RR", "hip")] = 4.0             # +12 W, swing leg
    assert torch.allclose(gm.wheel_power(env), torch.full((B,), 60.0))
    assert torch.allclose(gm.leg_power_loaded(env, part="pos"), torch.full((B,), 20.0))
    assert torch.allclose(gm.leg_power_loaded(env, part="neg"), torch.full((B,), -5.0))
    assert torch.allclose(gm.leg_power_unloaded(env, part="pos"), torch.full((B,), 12.0))


# ---------------------------------------------------------- speed / stroke
def test_body_minus_wheel_and_zero_without_load():
    env, data, s, _, _ = _env()
    _stand(s)
    data.root_link_lin_vel_w[:, 0] = 3.2
    for leg in LEGS:
        data.joint_vel[:, _j(leg, "wheel")] = 3.0 / gm.WHEEL_RADIUS * (1 if leg[1] == "L" else -1)
    assert torch.allclose(gm.body_minus_wheel(env), torch.full((B,), 0.2), atol=1e-5)
    s.found[:] = 0.0
    assert torch.allclose(gm.body_minus_wheel(env), torch.zeros(B))


def test_leg_stroke_counts_backward_axle_motion_under_load_only():
    env, data, s, _, _ = _env()
    _stand(s)
    s.force[:, 1, 2] = 0.0  # FR unloaded
    data.root_link_lin_vel_w[:, 0] = 3.0
    data.site_lin_vel_w[:, :, 0] = 3.0
    data.site_lin_vel_w[:, 0, 0] = 2.0  # FL axle 1 m/s behind the base (stroke)
    data.site_lin_vel_w[:, 1, 0] = 1.0  # FR also behind, but unloaded -> ignored
    data.site_lin_vel_w[:, 2, 0] = 3.5  # RL ahead (return) -> clipped to 0
    # loaded: FL, RL, RR with equal F_z -> mean stroke = (1 + 0 + 0) / 3
    assert torch.allclose(gm.leg_stroke_loaded(env), torch.full((B,), 1.0 / 3.0), atol=1e-5)


# ----------------------------------------------------------------- pattern
@pytest.mark.parametrize(
    "contacts,trot,agree",
    [
        ([1, 0, 0, 1], 1.0, 1.0),  # FL+RR down, FR+RL up: trot phase
        ([0, 1, 1, 0], 1.0, 1.0),
        ([1, 1, 1, 1], 0.0, 1.0),  # rolling: diagonals agree but no alternation
        ([1, 1, 0, 0], 0.0, 0.0),  # front pair down: bound-like
    ],
)
def test_trot_pattern_and_diag_agree(contacts, trot, agree):
    env, data, s, _, _ = _env()
    s.found[:] = torch.tensor(contacts, dtype=torch.float)
    assert torch.allclose(gm.trot_pattern(env), torch.full((B,), trot))
    assert torch.allclose(gm.diag_agree(env), torch.full((B,), agree))


def test_contact_frac_touchdowns_and_swing_time():
    env, data, s, first, _ = _env()
    s.found[:] = torch.tensor([1.0, 1.0, 0.0, 1.0])
    first[:, 0] = 1.0
    s.last_air_time[:, 0] = 0.25
    s.last_air_time[:, 2] = 9.0  # not touching down -> ignored
    assert torch.allclose(gm.contact_frac(env), torch.full((B,), 0.75))
    assert torch.allclose(gm.touchdowns(env), torch.ones(B))
    assert torch.allclose(gm.swing_time_td(env), torch.full((B,), 0.25))


# -------------------------------------------------------------------- gate
def test_high_speed_gate_uses_the_forward_command():
    env, data, s, _, cmd = _env(cmd_x=3.0)
    _stand(s)
    s.force[:, 0, 0] = 30.0 / gm.FORCE_ON_ROBOT_SIGN
    assert torch.allclose(gm.hs_command(env, v_min=2.8), torch.ones(B))
    assert torch.allclose(gm.contact_thrust(env, part="pos", v_min=2.8), torch.full((B,), 30.0))
    cmd[0, 0] = 2.0   # below the gate
    cmd[1, 0] = -3.0  # fast REVERSE: not a forward high-speed command
    assert torch.allclose(gm.hs_command(env, v_min=2.8), torch.zeros(B))
    assert torch.allclose(gm.contact_thrust(env, part="pos", v_min=2.8), torch.zeros(B))
    assert torch.allclose(gm.contact_thrust(env, part="pos"), torch.full((B,), 30.0))  # ungated


def test_bad_part_rejected():
    env, *_ = _env()
    with pytest.raises(ValueError):
        gm.contact_thrust(env, part="up")
    with pytest.raises(ValueError):
        gm.leg_power_loaded(env, part="net")
