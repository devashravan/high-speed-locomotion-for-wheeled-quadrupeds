"""step_contact_penalty: counts each latched contact group once per policy step, caps, then clears."""

from types import SimpleNamespace

import torch

from xterra_loco.mjlab.sensor.episode_contact import EpisodeContactSensor
from xterra_loco.mjlab.tasks.velocity.mdp.deploy_rewards import step_contact_penalty


def _sensor(flags):
    s = EpisodeContactSensor.__new__(EpisodeContactSensor)
    s.touched = torch.tensor(flags, dtype=torch.bool)
    return s


def test_counts_groups_caps_and_clears():
    scene = {"a": _sensor([True, False, True]), "b": _sensor([True, False, False]),
             "c": _sensor([True, False, False])}
    env = SimpleNamespace(num_envs=3, device="cpu", scene=scene)
    first = step_contact_penalty(env, ("a", "b", "c"), cap=2.0)
    assert first.tolist() == [2.0, 0.0, 1.0]          # env 0: three groups, capped at 2
    assert not any(s.touched.any() for s in scene.values())
    second = step_contact_penalty(env, ("a", "b", "c"), cap=2.0)
    assert second.tolist() == [0.0, 0.0, 0.0]         # the next policy step starts clean


def test_motor_arms_differ_only_in_contact_handling():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase4_motor_env_cfg import PEN_GROUPS, _motor_env_cfg

    a, b = _motor_env_cfg(False, False, None), _motor_env_cfg(False, True, None)
    assert "self_collision" in a.terminations and "self_collision" not in b.terminations
    for n in PEN_GROUPS:
        assert n not in b.terminations
    assert set(a.terminations) - {"self_collision"} == set(b.terminations)
    assert set(a.rewards) - {"self_collision", "leg_terrain_contact"} == set(b.rewards) - {"limb_contact"}
    assert list(a.events) == list(b.events)
    assert a.commands["twist"].dash_range == b.commands["twist"].dash_range
