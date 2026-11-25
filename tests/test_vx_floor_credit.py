"""Arm 18 (ChatGPT round 13): an optional per-env speed floor in the loaded tracking credit. Envs with a floor get full
forward tracking credit down to it, whatever the turn command (the uneven cohort drives with the eval line hold, wz != 0).
Envs without one (NaN, or no attribute) keep the existing straight-only rule with its 4.5 m/s floor."""
import types

import torch


def _env(floor=None):
    e = types.SimpleNamespace(_xt_loaded=torch.tensor([True, True, True, False]))
    if floor is not None:
        e._xt_vx_floor = torch.tensor(floor)
    return e


def test_existing_rule_unchanged_without_floor():
    from xterra_loco.mjlab.tasks.velocity.mdp.rewards import _credit_loaded_forward_speed
    cmd = torch.tensor([[6.0, 0.0, 0.0], [6.0, 0.0, 0.3], [6.0, 0.0, 0.0], [6.0, 0.0, 0.0]])
    v = torch.tensor([3.5, 3.5, 5.0, 3.5])
    out = _credit_loaded_forward_speed(_env(), cmd, torch.full((4,), 6.0), v, 1.5)
    assert torch.allclose(out, torch.tensor([5.0, 3.5, 6.0, 3.5]))   # 4.5 floor; turning: none; capped at target; unloaded: none
    nan = float("nan")
    out2 = _credit_loaded_forward_speed(_env([nan, nan, nan, nan]), cmd, torch.full((4,), 6.0), v, 1.5)
    assert torch.allclose(out2, out)


def test_floor_gives_credit_down_to_it_even_when_turning():
    from xterra_loco.mjlab.tasks.velocity.mdp.rewards import _credit_loaded_forward_speed
    nan = float("nan")
    cmd = torch.tensor([[6.0, 0.0, 0.3], [6.0, 0.0, -0.5], [6.0, 0.0, 0.0], [6.0, 0.0, 0.0]])
    v = torch.tensor([3.2, 2.5, 4.0, 3.5])
    out = _credit_loaded_forward_speed(_env([3.0, 3.0, nan, nan]), cmd, torch.full((4,), 6.0), v, 1.5)
    assert torch.allclose(out, torch.tensor([6.0, 5.5, 5.5, 3.5]))   # full credit at 3.2; 2.5 -> 2.5 + 3.0; others as before
