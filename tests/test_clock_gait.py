import pytest
import torch

from tests.conftest import make_clock as _clock
from xterra_loco.mjlab.tasks.velocity.mdp.rewards import clock_gait, planned_stance

# Bound (0, 0, .5, .5) at phase 0.3, swing duty 0.4 (stance iff frac < 0.6):
# front pair frac 0.3 -> planned stance, rear pair frac 0.8 -> planned swing.
BOUND = ((0, 0, .5, .5), 0.3, 0.4)


def test_perfect_bound_pattern_scores_one(stub_env):
    F = torch.zeros(1, 4, 3)
    F[0, :2, 2] = 100.0  # front pair down, rear pair up
    env = stub_env(1, twist_vx=5.0, contact_force=F, clock=_clock(*BOUND))
    assert clock_gait(env, "wheels_ground_contact").item() == pytest.approx(1.0, abs=0.02)


def test_inverted_pattern_scores_zero(stub_env):
    F = torch.zeros(1, 4, 3)
    F[0, 2:, 2] = 100.0
    env = stub_env(1, twist_vx=5.0, contact_force=F, clock=_clock(*BOUND))
    assert clock_gait(env, "wheels_ground_contact").item() == pytest.approx(0.0, abs=0.02)


def test_gated_off_below_speed(stub_env):
    F = torch.zeros(1, 4, 3)
    F[0, :2, 2] = 100.0
    env = stub_env(1, twist_vx=2.0, contact_force=F, clock=_clock(*BOUND))
    assert clock_gait(env, "wheels_ground_contact").item() == 0.0


def test_clock_gait_is_zero_when_clock_off(stub_env):
    F = torch.zeros(1, 4, 3)
    F[0, :, 2] = 100.0
    env = stub_env(1, twist_vx=5.0, contact_force=F, clock=torch.zeros(1, 10))
    assert clock_gait(env, "wheels_ground_contact").item() == 0.0


def test_planned_stance_gallop():
    assert planned_stance(_clock((0, .1, .6, .5), 0.0, 0.35))[0].tolist() == [True, True, True, True]
    assert planned_stance(_clock((0, .1, .6, .5), 0.3, 0.35))[0].tolist() == [True, True, False, False]
