"""Exp A8b "landing, steady-state cap": only the speed cap's settle time and
the curriculum start caps move against A8 (no simulator)."""

import dataclasses

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase2_env_cfg_split_vpies_landing import (
    dhav1w_phase2_split_vpies_landing_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase2_env_cfg_split_vpies_landing_settle import (
    dhav1w_phase2_split_vpies_landing_settle_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.split_vpies_landing_rl_cfg import (
    dhav1w_split_vpies_landing_ppo_runner_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.split_vpies_landing_settle_rl_cfg import (
    dhav1w_split_vpies_landing_settle_ppo_runner_cfg,
)


def _twist_fields(cfg):
    tw = cfg.commands["twist"]
    return {f.name: repr(getattr(tw, f.name)) for f in dataclasses.fields(tw)}


def test_settle_moves_and_nothing_else_in_the_command():
    a8, a8b = dhav1w_phase2_split_vpies_landing_env_cfg(), dhav1w_phase2_split_vpies_landing_settle_env_cfg()
    assert a8.commands["twist"].band_settle_s == 1.0
    assert a8b.commands["twist"].band_settle_s == 2.5
    t8, t8b = _twist_fields(a8), _twist_fields(a8b)
    assert {k for k in t8 if t8[k] != t8b[k]} == {"band_settle_s"}
    assert repr(a8.commands["base_pose"]) == repr(a8b.commands["base_pose"])


def test_start_caps_move_and_nothing_else_in_the_curriculum():
    a8, a8b = dhav1w_phase2_split_vpies_landing_env_cfg(), dhav1w_phase2_split_vpies_landing_settle_env_cfg()
    p8 = a8.curriculum["speed_terrain_levels"].params
    p8b = a8b.curriculum["speed_terrain_levels"].params
    assert p8b["start_cap_by_column"] == {"flat": 5.8, "uneven": 5.2, "blocks": 2.0, "hurdles": 2.5}
    assert {k: v for k, v in p8.items() if k != "start_cap_by_column"} == {
        k: v for k, v in p8b.items() if k != "start_cap_by_column"}
    # falls are still judged as in A8 (launch falls count through band_x_seen)
    assert p8b["fall_terms"] == p8["fall_terms"]
    assert p8b["max_fall_frac_up"] == p8["max_fall_frac_up"]
    assert p8b["max_abs_err_up"] is None  # no absolute bar added
    assert set(a8.curriculum) == set(a8b.curriculum)


def test_rewards_obs_actions_terminations_events_are_a8():
    a8, a8b = dhav1w_phase2_split_vpies_landing_env_cfg(), dhav1w_phase2_split_vpies_landing_settle_env_cfg()
    assert set(a8.rewards) == set(a8b.rewards)
    for name in a8.rewards:
        assert a8.rewards[name].weight == a8b.rewards[name].weight, name
        assert a8.rewards[name].func is a8b.rewards[name].func, name
        assert repr(a8.rewards[name].params) == repr(a8b.rewards[name].params), name
    for part in ("observations", "actions", "terminations", "events"):
        assert repr(getattr(a8, part)) == repr(getattr(a8b, part)), part
    assert a8.decimation == a8b.decimation and a8.episode_length_s == a8b.episode_length_s


def test_play_cfg_is_a8_play():
    a8p, a8bp = dhav1w_phase2_split_vpies_landing_env_cfg(play=True), dhav1w_phase2_split_vpies_landing_settle_env_cfg(play=True)
    assert _twist_fields(a8p) == _twist_fields(a8bp)
    assert repr(a8p.curriculum) == repr(a8bp.curriculum)


def test_rl_cfg_is_a8_with_its_own_experiment():
    r8, r8b = dhav1w_split_vpies_landing_ppo_runner_cfg(), dhav1w_split_vpies_landing_settle_ppo_runner_cfg()
    d8, d8b = dataclasses.asdict(r8), dataclasses.asdict(r8b)
    assert d8b.pop("experiment_name") == "mjlab/dhav1w_split_vpies_landing_settle"
    d8.pop("experiment_name")
    assert d8 == d8b
    assert dhav1w_split_vpies_landing_ppo_runner_cfg().experiment_name == "mjlab/dhav1w_split_vpies_landing"
