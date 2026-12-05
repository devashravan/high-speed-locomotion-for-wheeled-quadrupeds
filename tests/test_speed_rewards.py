"""CPU unit tests for the Phase4 speed rewards."""

from math import pi, sqrt
from types import SimpleNamespace

import pytest
import torch
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.sensor import ContactSensor

from xterra_loco.mjlab.actuator.measured_leg import MeasuredLegActuator, MeasuredLegActuatorCfg
from xterra_loco.mjlab.tasks.velocity.mdp.speed_rewards import (
    motor_operating_region,
    touchdown_rim_match,
    wheel_brake_abs_spin,
)


def _motor_env(request, velocity, *, gear=1.0):
    request = torch.tensor(request, dtype=torch.float64)
    zeros = torch.zeros_like(request)
    data = SimpleNamespace(
        joint_pos=zeros.clone(),
        joint_vel=torch.tensor(velocity, dtype=request.dtype),
        joint_pos_target=zeros.clone(),
        joint_vel_target=zeros.clone(),
        joint_effort_target=request,
    )
    ids = list(range(request.shape[1]))
    robot = SimpleNamespace(data=data)
    cfg = MeasuredLegActuatorCfg(
        target_names_expr=(".*_calf_joint",),
        stiffness=0.0,
        damping=0.0,
        effort_limit=40.0 * gear,
        saturation_effort=40.0 * gear,
        velocity_limit=20.0 / gear,
        gear=gear,
    )
    actuator = MeasuredLegActuator(cfg, robot, ids, [f"joint_{i}" for i in ids])
    actuator._target_ids = torch.tensor(ids)
    params = {
        "stiffness": 0.0,
        "damping": 0.0,
        "force_limit": cfg.effort_limit,
        "saturation_effort": cfg.saturation_effort,
        "velocity_limit_motor": cfg.velocity_limit,
        "law_measured": 0.0,
        "sat_nominal": cfg.saturation_effort,
        "vel_nominal": cfg.velocity_limit,
        "gear": gear,
        "drive_offset": 0.0,
        "brake_frac": 1.0,
        "derate_kp": 1.0,
        "derate_margin": 0.0,
        "pos_lo": -1.0,
        "pos_hi": 1.0,
        "os_alpha": 0.0,     # stage-67 overspeed braking floor, off
    }
    assert set(params) == set(actuator.param_names)
    for name, value in params.items():
        setattr(actuator, name, torch.full_like(request, value))
    robot.actuators = (actuator,)
    return SimpleNamespace(num_envs=request.shape[0], scene={"robot": robot}), actuator


def test_mor_sums_selected_joints_and_caps_each_joint():
    env, actuator = _motor_env(
        [[60, 10, -40], [60, 60, -60], [60, 120, -20]],
        [[0, 0, 0], [0, 0, 0], [0, 0, 0]],
    )
    actuator.force_limit[0, 1] = 10.0
    result = motor_operating_region(env, SceneEntityCfg("robot", joint_ids=[1, 2]))
    torch.testing.assert_close(result, torch.tensor([0.0, 0.5, 1.0], dtype=result.dtype))


@pytest.mark.parametrize("direction", [1, -1])
def test_mor_switches_per_env_and_uses_measured_scatter_braking_and_scales(direction):
    env, actuator = _motor_env(
        [[direction * 30], [direction * 30], [direction * 60], [direction * -80]],
        [[direction * 9]] * 4,
        gear=2.0,
    )
    actuator.law_measured[1:] = 1.0
    actuator.drive_offset.fill_(3.0)
    actuator.brake_frac.fill_(0.75)
    actuator.saturation_effort.fill_(64.0)
    actuator.velocity_limit_motor.fill_(12.0)

    # Knee at 9 rad/s with a 1.2 speed scale is 15 rad/s at the motor.
    drive_at_15 = 53.34 - 0.9759 * 15 - 0.04997 * 15**2
    stall = 2.0 * 0.8 * (38.71 + 3.0)
    drive = 2.0 * 0.8 * (drive_at_15 + 3.0)
    brake = max(0.75 * stall, drive)
    expected = [(14.0 / 64.0)**2, 0.0, ((60.0 - drive) / stall)**2,
                ((80.0 - brake) / stall)**2]
    result = motor_operating_region(env, SceneEntityCfg("robot"))
    torch.testing.assert_close(result, torch.tensor(expected, dtype=result.dtype))


def test_mor_reconstructs_derated_pd_with_velocity_and_feedforward():
    env, actuator = _motor_env([[5], [5]], [[0], [0]])
    actuator.stiffness.fill_(100.0)
    actuator.damping.fill_(5.0)
    actuator.derate_margin.fill_(0.2)
    actuator.derate_kp.fill_(0.25)
    data = env.scene["robot"].data
    data.joint_pos[:, 0] = torch.tensor([0.875, 0.0], dtype=data.joint_pos.dtype)
    data.joint_pos_target[:] = data.joint_pos + 0.5
    data.joint_vel_target.fill_(2.0)

    result = motor_operating_region(env, SceneEntityCfg("robot"))
    torch.testing.assert_close(result, torch.tensor([0.0, (25.0 / 40.0)**2], dtype=result.dtype))


def _wheel_env(axle_speed, command):
    axle_speed = torch.tensor(axle_speed, dtype=torch.float64)
    num_envs, num_wheels = axle_speed.shape
    leg_order = ("FL", "FR")
    joint_names = tuple(
        f"{leg}_{joint}_joint" for leg in leg_order for joint in ("hip", "thigh", "calf", "wheel")
    )
    data = SimpleNamespace(
        joint_pos=axle_speed.new_zeros((num_envs, len(joint_names))),
        joint_vel=axle_speed.new_zeros((num_envs, len(joint_names))),
        root_link_ang_vel_b=axle_speed.new_zeros((num_envs, 3)),
        heading_w=axle_speed.new_full((num_envs,), pi / 2),
        root_link_quat_w=axle_speed.new_tensor([sqrt(0.5), 0.0, 0.0, sqrt(0.5)]).repeat(num_envs, 1),
        site_lin_vel_w=axle_speed.new_zeros((num_envs, num_wheels, 3)),
    )
    # With +90 degrees yaw, world +y is forward and world +x is lateral.
    data.site_lin_vel_w[..., 0] = 0.7
    data.site_lin_vel_w[..., 1] = axle_speed
    command_tensor = axle_speed.new_zeros((num_envs, 3))
    command_tensor[:, 0] = axle_speed.new_tensor(command)
    sensor_name = "wheels_ground_contact"

    def get_command(name):
        assert name == "twist"
        return command_tensor

    env = SimpleNamespace(
        step_dt=0.02,
        scene={"robot": SimpleNamespace(data=data, joint_names=joint_names)},
        command_manager=SimpleNamespace(get_command=get_command),
    )
    params = {
        "sensor_name": sensor_name,
        "site_cfg": SceneEntityCfg("robot", site_ids=[0, 1]),
        "wheel_cfg": SceneEntityCfg("robot", joint_ids=[3, 7]),
        "command_name": "twist",
    }
    return env, data, params


def test_touchdown_only_charges_first_contact_and_slower_signed_rim():
    env, data, params = _wheel_env([[1, 1], [1, 3], [1, 3], [1, 3]], [5.0, 5.0, 3.25, 3.0])
    sensor = ContactSensor.__new__(ContactSensor)
    sensor._air_time_state = SimpleNamespace(
        current_contact_time=data.joint_vel.new_tensor([[0.02, 0.02], [0.04, 0.01],
                                                        [0.0, 0.02], [0.02, 0.02]])
    )
    env.scene[params["sensor_name"]] = sensor
    # First row: FL matches via wheel, thigh, calf and trunk spin. FR overspins.
    data.joint_vel[0, [1, 2, 3, 7]] = data.joint_vel.new_tensor([2.0, 1.0, 5.0, 15.0])
    data.joint_pos[0, 0] = pi / 2
    data.root_link_ang_vel_b[0, 2] = 2.0
    # Later rows: FR spins backwards and reaches the per-wheel cap.
    data.joint_vel[1:, 7] = -30.0

    result = touchdown_rim_match(env, **params, wheel_radius=0.1)
    torch.testing.assert_close(result, result.new_tensor([0.0, 2.0, 1.0, 0.0]))


def test_wheel_brake_uses_contact_force_and_absolute_spin_in_base_frame():
    env, data, params = _wheel_env([[1, 1], [3, 1], [3, 1], [3, 1], [3, 1]],
                                  [5.0, 5.0, 3.7, 3.2, 5.0])
    # FL is rolling in row zero and spinning backwards in the other rows.
    data.joint_vel[0, [1, 2, 3]] = data.joint_vel.new_tensor([6.0, -2.0, 5.0])
    data.root_link_ang_vel_b[0, 1] = 1.0
    data.joint_vel[1:, [1, 2, 3]] = data.joint_vel.new_tensor([-6.0, 2.0, 3.0])
    data.joint_vel[:, 7] = 15.0
    data.joint_vel[-1, 7] = 0.0
    force = torch.zeros_like(data.site_lin_vel_w)
    force[:-1, 0, :] = force.new_tensor([3.0, 4.0, 0.0])
    force[:-1, 1, 2] = 8.0
    env.scene[params["sensor_name"]] = SimpleNamespace(data=SimpleNamespace(force=force))

    result = wheel_brake_abs_spin(env, **params, wheel_radius=0.1)
    torch.testing.assert_close(result, result.new_tensor([0.0, 10.0, 5.0, 0.0, 0.0]))
