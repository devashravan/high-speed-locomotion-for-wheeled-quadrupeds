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


def test_body_rise_absolute_and_hop():
    # first call seeds the mean at h: only the absolute part can fire
    env = _env([[0.0] * 4] * 2, [[1.0, 0, 0]] * 2, heights=[[0.40, 0.40], [0.46, 0.46]])
    c = hw.body_rise_excess(env, "hs")
    assert c[0].item() == 0.0 and abs(c[1].item() - (0.46 - 0.44049) / 0.02) < 1e-4
    # next step, a 3 cm hop above the ridden height (still below nominal): hop part fires
    env.common_step_counter = 1
    env.scene["hs"].data.heights = torch.tensor([[0.43, 0.43], [0.46, 0.46]])
    c = hw.body_rise_excess(env, "hs")
    assert c[0].item() > 0.0


def test_low_speed_airborne_wheels():
    air = [[0.1, 0.0, 0.0, 0.0], [0.1, 0.1, 0.0, 0.0], [0.1, 0.0, 0.0, 0.0]]
    env = _env(air, [[1.0, 0.0, 0], [4.0, 0.0, 0], [1.0, 0.5, 0]])
    assert torch.allclose(hw.low_speed_airborne_wheels(env, "wc", "ref"), torch.tensor([1.0, 0.0, 0.0]))


def test_yaw_envelope():
    v = torch.tensor([0.5, 2.0, 2.5, 5.0, 6.5])
    lim = yaw_envelope(v, 2.5, 1.5)
    assert torch.allclose(lim, torch.tensor([1.5, 1.25, 1.0, 0.5, 2.5 / 6.5]))
