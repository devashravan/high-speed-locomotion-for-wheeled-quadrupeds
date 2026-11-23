"""Unit checks for the hw-clean gait terms (no simulator: mock env objects)."""

from __future__ import annotations

from types import SimpleNamespace

import torch

from xterra_loco.mjlab.tasks.velocity.mdp import hw_rewards as hw
from xterra_loco.mjlab.tasks.velocity.mdp.hw_commands import yaw_envelope


def _env(air, cmd, heights=None, ep_steps=100, step_dt=0.02, default_height=0.44049):
    sensors = {"wc": SimpleNamespace(data=SimpleNamespace(current_air_time=torch.tensor(air)))}
    if heights is not None:
        sensors["hs"] = SimpleNamespace(data=SimpleNamespace(heights=torch.tensor(heights)))
    cmd_t = torch.tensor(cmd)
    return SimpleNamespace(
        scene=sensors,
        command_manager=SimpleNamespace(
            get_command=lambda name: cmd_t,
            get_term=lambda name: SimpleNamespace(cfg=SimpleNamespace(default_height=default_height))),
        episode_length_buf=torch.full((len(cmd),), ep_steps),
        step_dt=step_dt,
        common_step_counter=0,
    )


def test_airborne_time_is_min_over_wheels():
    env = _env([[0.1, 0.0, 0.2, 0.3], [0.05, 0.06, 0.07, 0.08]], [[1.0, 0, 0], [1.0, 0, 0]])
    assert torch.allclose(hw.robot_airborne_time(env, "wc"), torch.tensor([0.0, 0.05]))


def test_flight_budget_by_band():
    air = [[0.06] * 4] * 3
    env = _env(air, [[2.0, 0, 0], [4.75, 0, 0], [6.5, 0, 0]])
    c = hw.flight_budget_excess(env, "wc", "ref")
    # 2 m/s: allowed 0.02 -> (0.06-0.02)/0.04 = 1; 4.75: allowed 0.06 -> 0; 6.5: allowed 0.10 -> 0
    assert torch.allclose(c, torch.tensor([1.0, 0.0, 0.0]))
    env = _env([[0.14] * 4], [[6.5, 0, 0]])
    assert torch.allclose(hw.flight_budget_excess(env, "wc", "ref"), torch.tensor([1.0]))


def test_flight_budget_spawn_grace():
    env = _env([[0.3] * 4], [[1.0, 0, 0]], ep_steps=5)   # 0.1 s into the episode
    assert hw.flight_budget_excess(env, "wc", "ref").item() == 0.0


def _rise_env(air, base_z, axle_z_b, ep_steps=100):
    """Level trunk (identity quat) at world z ``base_z``; axles at base-frame z ``axle_z_b``."""
    B = len(air)
    root = torch.zeros(B, 3)
    root[:, 2] = torch.tensor(base_z)
    sites = root.unsqueeze(1).repeat(1, 4, 1)
    sites[..., 2] += torch.tensor(axle_z_b)
    env = _env(air, [[1.0, 0, 0]] * B, ep_steps=ep_steps)
    env.scene["robot"] = SimpleNamespace(data=SimpleNamespace(
        root_link_pos_w=root, root_link_quat_w=torch.tensor([[1.0, 0, 0, 0]] * B), site_pos_w=sites))
    return env


_AXLES = SimpleNamespace(name="robot", site_ids=[0, 1, 2, 3])
_H0 = 0.44049 - 0.086


def test_body_rise_stand_tall_on_grounded_legs():
    # env 0: default stance; env 1: stance legs 4 cm longer (stand tall); env 2: only the
    # airborne swing leg is long (ignored); env 3: on a 10 cm step-down (trunk high above the
    # ground below, legs nominal) -> 0, the terrain does not matter
    air = [[0.0] * 4, [0.0] * 4, [0.0, 0.0, 0.0, 0.1], [0.0] * 4]
    legs = [[-_H0] * 4, [-_H0 - 0.04] * 4, [-_H0, -_H0, -_H0, -_H0 - 0.08], [-_H0] * 4]
    env = _rise_env(air, [0.44, 0.48, 0.44, 0.54], legs)
    c = hw.body_rise_excess(env, "wc", _AXLES)
    assert torch.allclose(c, torch.tensor([0.0, 1.0, 0.0, 0.0]), atol=1e-4)


def test_body_rise_hop_from_takeoff():
    legs = [[-_H0] * 4] * 2
    env = _rise_env([[0.0] * 4] * 2, [0.42, 0.42], legs)
    assert hw.body_rise_excess(env, "wc", _AXLES).abs().max().item() < 1e-4   # grounded: take-off stored
    # next step, all wheels up: env 0 rose 3 cm (hop), env 1 dropped 5 cm (driving off a step)
    env.common_step_counter = 1
    env.scene["wc"].data.current_air_time = torch.tensor([[0.02] * 4] * 2)
    env.scene["robot"].data.root_link_pos_w[:, 2] = torch.tensor([0.45, 0.37])
    env.scene["robot"].data.site_pos_w[..., 2] = env.scene["robot"].data.root_link_pos_w[:, 2:3] - _H0
    c = hw.body_rise_excess(env, "wc", _AXLES)
    assert abs(c[0].item() - (0.03 - 0.015) / 0.02) < 1e-4 and c[1].item() == 0.0


def test_low_speed_airborne_wheels():
    air = [[0.1, 0.0, 0.0, 0.0], [0.1, 0.1, 0.0, 0.0], [0.1, 0.0, 0.0, 0.0]]
    env = _env(air, [[1.0, 0.0, 0], [4.0, 0.0, 0], [1.0, 0.5, 0]])
    assert torch.allclose(hw.low_speed_airborne_wheels(env, "wc", "ref"), torch.tensor([1.0, 0.0, 0.0]))


def test_yaw_envelope():
    v = torch.tensor([0.5, 2.0, 2.5, 5.0, 6.5])
    lim = yaw_envelope(v, 2.5, 1.5)
    assert torch.allclose(lim, torch.tensor([1.5, 1.25, 1.0, 0.5, 2.5 / 6.5]))
