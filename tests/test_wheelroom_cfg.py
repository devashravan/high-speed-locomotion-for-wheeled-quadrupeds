"""Exp A7 "wheel room": only the wheel target soft limit and the curriculum
start move against A6 (no simulator)."""

import dataclasses

import pytest
import torch

from xterra_loco.mjlab.rl.split_vpies import soft_limit
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase2_env_cfg_split_vpies_legwork import (
    dhav1w_phase2_split_vpies_legwork_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase2_env_cfg_split_vpies_wheelroom import (
    dhav1w_phase2_split_vpies_wheelroom_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.split_vpies_legwork_rl_cfg import (
    dhav1w_split_vpies_legwork_ppo_runner_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.split_vpies_wheelroom_rl_cfg import (
    dhav1w_split_vpies_wheelroom_ppo_runner_cfg,
)

_LIMIT_FIELDS = {"wheel_target_knee", "wheel_target_max"}


def test_rl_cfg_moves_only_the_wheel_limit():
    a6, a7 = dhav1w_split_vpies_legwork_ppo_runner_cfg(), dhav1w_split_vpies_wheelroom_ppo_runner_cfg()
    assert (a6.actor.wheel_target_knee, a6.actor.wheel_target_max) == (38.0, 40.0)
    assert (a7.actor.wheel_target_knee, a7.actor.wheel_target_max) == (40.0, 42.0)
    d6, d7 = dataclasses.asdict(a6), dataclasses.asdict(a7)
    assert {k: v for k, v in d6["actor"].items() if k not in _LIMIT_FIELDS} == {
        k: v for k, v in d7["actor"].items() if k not in _LIMIT_FIELDS
    }
    for key in d6:
        if key not in ("actor", "experiment_name"):
            assert d6[key] == d7[key], key
    assert a7.experiment_name == "mjlab/dhav1w_split_vpies_wheelroom"
    assert a7.clip_actions == a6.clip_actions == 100.0
    assert a7.actor.split_cap == a6.actor.split_cap == 32.0
    # The A6 config is not mutated by building A7.
    assert dhav1w_split_vpies_legwork_ppo_runner_cfg().actor.wheel_target_max == 40.0


def test_wheel_limit_stays_under_the_env_clip():
    a7 = dhav1w_split_vpies_wheelroom_ppo_runner_cfg()
    assert a7.actor.wheel_target_max < 45.0  # WHEEL_NO_LOAD_SPEED, deploy clip


@pytest.mark.parametrize("knee,limit", [(38.0, 40.0), (40.0, 42.0)])
def test_soft_limit_shape(knee, limit):
    t = torch.linspace(-60.0, 60.0, 2401)
    y = soft_limit(t, knee, limit)
    below = t.abs() <= knee
    assert torch.equal(y[below], t[below])
    assert (y.abs() < limit).all()
    assert (y[1:] >= y[:-1]).all()  # monotone
    # slope 1 just above the knee, so no kink
    eps = 1e-3
    s = (soft_limit(torch.tensor(knee + eps), knee, limit) - knee) / eps
    assert float(s) == pytest.approx(1.0, abs=1e-3)


def test_new_limit_passes_targets_the_old_one_bent():
    t = torch.tensor([39.0, 40.0, 41.0])
    old, new = soft_limit(t, 38.0, 40.0), soft_limit(t, 40.0, 42.0)
    assert (old < t).all()
    assert torch.equal(new[:2], t[:2])
    assert (new > old).all()


def test_env_cfg_changes_only_the_start_caps():
    a6, a7 = dhav1w_phase2_split_vpies_legwork_env_cfg(), dhav1w_phase2_split_vpies_wheelroom_env_cfg()
    p6 = a6.curriculum["speed_terrain_levels"].params
    p7 = a7.curriculum["speed_terrain_levels"].params
    assert p7["start_cap_by_column"] == {"flat": 5.9, "uneven": 5.2, "blocks": 2.0, "hurdles": 2.5}
    assert {k: v for k, v in p6.items() if k != "start_cap_by_column"} == {
        k: v for k, v in p7.items() if k != "start_cap_by_column"
    }
    assert set(a6.rewards) == set(a7.rewards)
    for name in a6.rewards:
        assert a6.rewards[name].weight == a7.rewards[name].weight, name
    assert set(a6.terminations) == set(a7.terminations)
    assert set(a6.events) == set(a7.events)
    assert a6.decimation == a7.decimation and a6.sim.mujoco.timestep == a7.sim.mujoco.timestep
