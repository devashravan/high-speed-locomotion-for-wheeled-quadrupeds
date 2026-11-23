"""Unit tests for ``rewards.launch_speed_deficit`` on a fake env."""

from types import SimpleNamespace

import pytest
import torch

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

DT = 0.02


class _Env:
    def __init__(self):
        self.robot = SimpleNamespace(data=SimpleNamespace(root_link_lin_vel_b=torch.zeros(1, 3)))
        self.scene = {"robot": self.robot}
        self.term = SimpleNamespace(time_since_resample=torch.zeros(1))
        self.cmd = torch.zeros(1, 3)
        self.command_manager = SimpleNamespace(get_term=lambda n: self.term, get_command=lambda n: self.cmd)
        self.episode_length_buf = torch.tensor([5])

    def step(self, t, cmd_x, v):
        self.term.time_since_resample = torch.tensor([t])
        self.cmd[0, 0] = cmd_x
        self.robot.data.root_link_lin_vel_b[0, 0] = v
        return float(xr.launch_speed_deficit(self, "twist"))


def test_launch_from_rest_is_charged_then_stops():
    env = _Env()
    env.step(3.0, 0.0, 0.0)  # old standing segment
    assert env.step(DT, 4.5, 0.0) == pytest.approx(4.5)  # new segment
    assert env.step(1.0, 4.5, 3.0) == pytest.approx(1.5)
    assert env.step(1.99, 4.5, 4.0) == pytest.approx(0.5)
    assert env.step(2.01, 4.5, 4.0) == 0.0  # window over


def test_overshoot_and_small_steps_are_free():
    env = _Env()
    env.step(3.0, 4.0, 4.0)
    assert env.step(DT, 4.5, 4.0) == 0.0  # jump 0.5 < 1 m/s: not a launch
    assert env.step(0.5, 4.5, 3.0) == 0.0  # still the same small-step segment
    env.step(3.0, 4.5, 4.5)
    assert env.step(DT, 1.0, 4.5) == 0.0  # slowing down
    env.step(3.0, 1.0, 1.0)
    assert env.step(DT, 4.0, 1.0) == pytest.approx(3.0)
    assert env.step(0.5, 4.0, 4.6) == 0.0  # overshoot


def test_reverse_command_uses_its_direction():
    env = _Env()
    env.step(3.0, 0.0, 0.0)
    assert env.step(DT, -2.0, 0.0) == pytest.approx(2.0)
    assert env.step(0.5, -2.0, -1.5) == pytest.approx(0.5)
