"""Clock-locked gait rewards for the stage-5c teacher (run 2).

Three bounded, separately logged terms replace the symmetric ``clock_gait``
match reward, which paid ~0.5 for any contact pattern and had no local
gradient:

* ``clock_swing_clear``: planned-swing wheels follow a phase-indexed clearance
  profile ``h_swing * sin(pi * s)`` (dense, kinematic: the Walk-These-Ways
  ``feet_clearance_cmd_linear`` idea);
* ``clock_swing_unload``: planned-swing wheels carry no load;
* ``clock_stance_load``: planned-stance wheels carry load.
"""
import math

import pytest
import torch

from tests.conftest import make_clock as _clock
from xterra_loco.mjlab.tasks.velocity.mdp.rewards import (
    clock_stance_load,
    clock_swing_clear,
    clock_swing_unload,
    planned_stance,
    swing_progress,
    wheel_clearance,
)

# Bound (0, 0, .5, .5) at phase 0.3, swing duty 0.4 (stance iff frac < 0.6):
# front pair frac 0.3 -> planned stance, rear pair frac 0.8 -> planned swing, half way through it.
BOUND = ((0, 0, .5, .5), 0.3, 0.4)
R = 0.086  # wheel radius: an axle 0.086 m above the terrain is a wheel on the ground
SENSOR, HS = "wheels_ground_contact", "foot_terrain_patch"


def _heights(front: float, rear: float) -> torch.Tensor:
    return torch.tensor([[R + front, R + front, R + rear, R + rear]])


def _forces(front: float, rear: float) -> torch.Tensor:
    F = torch.zeros(1, 4, 3)
    F[0, :2, 2] = front
    F[0, 2:, 2] = rear
    return F


def test_swing_progress_is_zero_in_stance_and_fraction_of_swing():
    s = swing_progress(_clock(*BOUND))
    assert torch.allclose(s, torch.tensor([[0.0, 0.0, 0.5, 0.5]]), atol=1e-5)
    # phase 0.65: front frac 0.65 -> swing 0.125 in, rear frac 0.15 -> stance
    s = swing_progress(_clock((0, 0, .5, .5), 0.65, 0.4))
    assert torch.allclose(s, torch.tensor([[0.125, 0.125, 0.0, 0.0]]), atol=1e-5)


def test_wheel_clearance_subtracts_radius_and_clamps(stub_env):
    env = stub_env(1, twist_vx=5.0, heights=torch.tensor([[0.186, 0.086, 0.05, 0.3]]))
    assert torch.allclose(wheel_clearance(env, HS), torch.tensor([[0.1, 0.0, 0.0, 0.214]]), atol=1e-6)


def test_wheel_clearance_reads_the_centre_ray_of_a_patch(stub_env):
    # [B, 4, 3]: the middle ray is the one straight under the axle
    env = stub_env(1, twist_vx=5.0, heights=torch.tensor([[[0.9, 0.2, 0.9], [0.0, 0.3, 9.0], [0.5, 0.1, 0.5], [0.1, 0.5, 0.1]]]))
    assert torch.allclose(wheel_clearance(env, HS), torch.tensor([[0.2, 0.3, 0.1, 0.5]]) - R, atol=1e-6)
    # a ray-miss sentinel (8 m) cannot explode the error
    assert wheel_clearance(stub_env(1, 5.0, heights=torch.tensor([[8.0, 8.0, 8.0, 8.0]])), HS).max().item() == 0.5


def test_swing_clear_is_one_on_the_profile(stub_env):
    # rear pair half way through swing: target 0.06 * sin(pi/2) = 0.06 above the ground
    env = stub_env(1, twist_vx=5.0, clock=_clock(*BOUND), heights=_heights(front=0.0, rear=0.06))
    assert clock_swing_clear(env, HS).item() == pytest.approx(1.0, abs=1e-5)


def test_swing_clear_pays_a_grounded_swing_wheel_partially(stub_env):
    # mid-swing target 6 cm, tol 10 cm: a wheel left on the ground scores 1 - 6/10 = 0.4
    env = stub_env(1, twist_vx=5.0, clock=_clock(*BOUND), heights=_heights(front=0.0, rear=0.0))
    assert clock_swing_clear(env, HS).item() == pytest.approx(0.4, abs=1e-5)


def test_swing_clear_is_linear_inside_the_tolerance(stub_env):
    # 1.5 cm short of the 6 cm target with tol 10 cm -> 0.85; the front (stance) wheels do not count
    env = stub_env(1, twist_vx=5.0, clock=_clock(*BOUND), heights=_heights(front=0.3, rear=0.045))
    assert clock_swing_clear(env, HS).item() == pytest.approx(0.85, abs=1e-5)


def _swing_clear_at(stub_env, s: float, lift: float) -> float:
    """Rear (swing) pair at swing progress ``s`` of a bound with swing duty 0.6, lifted ``lift`` m."""
    phase = (0.4 + 0.6 * s - 0.5) % 1.0
    clock = _clock((0, 0, .5, .5), phase, 0.6)
    return clock_swing_clear(stub_env(1, 5.0, clock=clock, heights=_heights(0.0, lift)), HS).item()


@pytest.mark.parametrize("s", [0.25, 0.5, 0.75])
def test_swing_clear_rewards_every_cm_of_lift_from_the_ground(stub_env, s):
    # Run 2's tol 3 cm < 6 cm target left 0-3 cm of lift worth exactly 0 at mid-swing: no gradient
    # for a policy whose wheels stay down. Every centimetre from the ground to the target must pay.
    target = 0.06 * math.sin(math.pi * s)
    lifts = [0.0] + [c / 100 for c in range(1, 7) if c / 100 <= target + 1e-9]
    vals = [_swing_clear_at(stub_env, s, c) for c in lifts]
    assert all(b - a > 0.05 for a, b in zip(vals, vals[1:])), vals


def test_swing_unload_rewards_every_newton_taken_off_a_loaded_wheel(stub_env):
    # Run 2's exp(-F^2/25^2) was flat (< 0.01) at the ~56 N a wheel carries; a 10 N reduction paid nothing.
    clock = _clock(*BOUND)
    vals = [clock_swing_unload(stub_env(1, 5.0, _forces(front=56.0, rear=F), clock), SENSOR).item()
            for F in (90.0, 70.0, 56.0, 46.0, 30.0, 10.0, 0.0)]
    assert all(b - a > 0.05 for a, b in zip(vals, vals[1:])), vals


def test_stance_load_rewards_load_up_to_the_reference(stub_env):
    clock = _clock(*BOUND)
    vals = [clock_stance_load(stub_env(1, 5.0, _forces(front=F, rear=0.0), clock), SENSOR).item()
            for F in (0.0, 10.0, 20.0, 30.0, 40.0)]
    assert all(b - a > 0.1 for a, b in zip(vals, vals[1:])), vals


def test_swing_clear_pays_nothing_with_no_planned_swing(stub_env):
    # bound at phase 0.05, duty 0.4: front frac 0.05 and rear frac 0.55 are both < 0.6 -> all stance
    env = stub_env(1, twist_vx=5.0, clock=_clock((0, 0, .5, .5), 0.05, 0.4), heights=_heights(0.1, 0.1))
    assert clock_swing_clear(env, HS).item() == 0.0


def test_swing_clear_gated_and_off(stub_env):
    on_profile = _heights(front=0.0, rear=0.06)
    assert clock_swing_clear(stub_env(1, twist_vx=2.0, clock=_clock(*BOUND), heights=on_profile), HS).item() == 0.0
    assert clock_swing_clear(stub_env(1, twist_vx=5.0, clock=torch.zeros(1, 10), heights=on_profile), HS).item() == 0.0


def test_swing_unload_scores_unloaded_swing_wheels(stub_env):
    clock = _clock(*BOUND)
    assert clock_swing_unload(stub_env(1, 5.0, _forces(front=100.0, rear=0.0), clock), SENSOR).item() == pytest.approx(1.0, abs=1e-4)
    assert clock_swing_unload(stub_env(1, 5.0, _forces(front=100.0, rear=100.0), clock), SENSOR).item() == pytest.approx(0.0, abs=1e-4)
    assert clock_swing_unload(stub_env(1, 2.0, _forces(front=100.0, rear=0.0), clock), SENSOR).item() == 0.0
    assert clock_swing_unload(stub_env(1, 5.0, _forces(front=100.0, rear=0.0), torch.zeros(1, 10)), SENSOR).item() == 0.0


def test_stance_load_scores_loaded_stance_wheels(stub_env):
    clock = _clock(*BOUND)
    assert clock_stance_load(stub_env(1, 5.0, _forces(front=100.0, rear=0.0), clock), SENSOR).item() == pytest.approx(1.0, abs=1e-4)
    assert clock_stance_load(stub_env(1, 5.0, _forces(front=0.0, rear=0.0), clock), SENSOR).item() == pytest.approx(0.0, abs=1e-4)
    assert clock_stance_load(stub_env(1, 2.0, _forces(front=100.0, rear=0.0), clock), SENSOR).item() == 0.0
    assert clock_stance_load(stub_env(1, 5.0, _forces(front=100.0, rear=0.0), torch.zeros(1, 10)), SENSOR).item() == 0.0


def test_planned_stance_gallop():
    assert planned_stance(_clock((0, .1, .6, .5), 0.0, 0.35))[0].tolist() == [True, True, True, True]
    assert planned_stance(_clock((0, .1, .6, .5), 0.3, 0.35))[0].tolist() == [True, True, False, False]
