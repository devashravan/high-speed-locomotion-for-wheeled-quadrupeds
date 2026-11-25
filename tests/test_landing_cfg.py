"""Exp A8 "landing": only reward terms are added to A7 (and the curriculum
start moves); the actor, observations, actions, terminations and events stay
A7's (no simulator)."""

import dataclasses

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase2_env_cfg_split_vpies_landing import (
    LANDING_REWARD_NAMES,
    dhav1w_phase2_split_vpies_landing_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase2_env_cfg_split_vpies_wheelroom import (
    dhav1w_phase2_split_vpies_wheelroom_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.split_vpies_landing_rl_cfg import (
    dhav1w_split_vpies_landing_ppo_runner_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.split_vpies_wheelroom_rl_cfg import (
    dhav1w_split_vpies_wheelroom_ppo_runner_cfg,
)


def test_rewards_only_added_and_all_penalties():
    a7, a8 = dhav1w_phase2_split_vpies_wheelroom_env_cfg(), dhav1w_phase2_split_vpies_landing_env_cfg()
    assert set(a8.rewards) == set(a7.rewards) | set(LANDING_REWARD_NAMES)
    assert not set(a7.rewards) & set(LANDING_REWARD_NAMES)
    for name in a7.rewards:
        assert a8.rewards[name].weight == a7.rewards[name].weight, name
        assert a8.rewards[name].func is a7.rewards[name].func, name
    for name in LANDING_REWARD_NAMES:
        assert a8.rewards[name].weight < 0.0, name  # nothing to farm


def test_everything_but_rewards_and_start_caps_is_a7():
    a7, a8 = dhav1w_phase2_split_vpies_wheelroom_env_cfg(), dhav1w_phase2_split_vpies_landing_env_cfg()
    assert repr(a8.observations) == repr(a7.observations)  # actor input unchanged: no privileged obs
    assert repr(a8.actions) == repr(a7.actions)
    assert repr(a8.terminations) == repr(a7.terminations)
    assert repr(a8.events) == repr(a7.events)
    assert repr(a8.commands) == repr(a7.commands)
    assert a8.decimation == a7.decimation and a8.sim.mujoco.timestep == a7.sim.mujoco.timestep
    p7 = a7.curriculum["speed_terrain_levels"].params
    p8 = a8.curriculum["speed_terrain_levels"].params
    assert p8["start_cap_by_column"] == {"flat": 6.1, "uneven": 5.2, "blocks": 2.0, "hurdles": 2.5}
    assert {k: v for k, v in p7.items() if k != "start_cap_by_column"} == {
        k: v for k, v in p8.items() if k != "start_cap_by_column"}
    assert set(a8.curriculum) == set(a7.curriculum)


def test_contact_history_covers_every_substep():
    a8 = dhav1w_phase2_split_vpies_landing_env_cfg()
    sensors = a8.scene.sensors
    contact = next(s for s in (sensors.values() if isinstance(sensors, dict) else sensors)
                   if getattr(s, "name", None) == "wheels_ground_contact")
    assert contact.history_length >= a8.decimation


def test_play_cfg_builds_and_keeps_its_curriculum():
    a7p, a8p = dhav1w_phase2_split_vpies_wheelroom_env_cfg(play=True), dhav1w_phase2_split_vpies_landing_env_cfg(play=True)
    assert set(a8p.rewards) == set(a7p.rewards) | set(LANDING_REWARD_NAMES)


def test_rl_cfg_is_a7_with_its_own_experiment():
    r7, r8 = dhav1w_split_vpies_wheelroom_ppo_runner_cfg(), dhav1w_split_vpies_landing_ppo_runner_cfg()
    d7, d8 = dataclasses.asdict(r7), dataclasses.asdict(r8)
    assert d8.pop("experiment_name") == "mjlab/dhav1w_split_vpies_landing"
    d7.pop("experiment_name")
    assert d7 == d8  # same network and PPO: A7 checkpoints warm-start it
    assert dhav1w_split_vpies_wheelroom_ppo_runner_cfg().experiment_name == "mjlab/dhav1w_split_vpies_wheelroom"
