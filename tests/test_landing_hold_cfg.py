"""Exp A8c "landing, cap holds": only the speed cap's demote bar and the flat
start cap move against A8b (no simulator)."""

import dataclasses

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase2_env_cfg_split_vpies_landing_hold import (
    dhav1w_phase2_split_vpies_landing_hold_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase2_env_cfg_split_vpies_landing_settle import (
    dhav1w_phase2_split_vpies_landing_settle_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.split_vpies_landing_hold_rl_cfg import (
    dhav1w_split_vpies_landing_hold_ppo_runner_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.split_vpies_landing_settle_rl_cfg import (
    dhav1w_split_vpies_landing_settle_ppo_runner_cfg,
)


def _cfgs(play=False):
    return dhav1w_phase2_split_vpies_landing_settle_env_cfg(play=play), dhav1w_phase2_split_vpies_landing_hold_env_cfg(play=play)


def test_only_demote_bar_and_start_caps_move():
    b, c = _cfgs()
    pb = b.curriculum["speed_terrain_levels"].params
    pc = c.curriculum["speed_terrain_levels"].params
    assert pb["demote_err"] == 0.20 and pc["demote_err"] == 0.12
    assert pc["start_cap_by_column"] == {"flat": 6.0, "uneven": 5.2, "blocks": 2.0, "hurdles": 2.5}
    moved = {k for k in pb if pb[k] != pc[k]}
    assert moved == {"demote_err", "start_cap_by_column"}
    assert set(pb) == set(pc)
    assert set(b.curriculum) == set(c.curriculum)


def test_cap_band_is_sane_and_no_absolute_bar():
    _, c = _cfgs()
    p = c.curriculum["speed_terrain_levels"].params
    assert p["promote_err"] < p["demote_err"]  # a band to settle in, no promote/demote overlap
    assert p["promote_abs_err"] < p["demote_abs_err"]
    assert p["max_abs_err_up"] is None and p["max_abs_err_down"] is None
    assert p["fall_terms"] == ("fell_over", "base_contact", "self_collision")
    assert p["max_fall_frac_up"] == 0.06


def test_everything_else_is_a8b():
    b, c = _cfgs()
    assert set(b.rewards) == set(c.rewards)
    for name in b.rewards:
        assert b.rewards[name].weight == c.rewards[name].weight, name
        assert b.rewards[name].func is c.rewards[name].func, name
        assert repr(b.rewards[name].params) == repr(c.rewards[name].params), name
    for part in ("observations", "actions", "terminations", "events", "commands"):
        assert repr(getattr(b, part)) == repr(getattr(c, part)), part
    assert c.commands["twist"].band_settle_s == 2.5
    assert b.decimation == c.decimation and b.episode_length_s == c.episode_length_s
    assert b.sim.mujoco.timestep * b.decimation == c.sim.mujoco.timestep * c.decimation


def test_play_cfg_is_a8b_play():
    b, c = _cfgs(play=True)
    assert repr(b.curriculum) == repr(c.curriculum)
    assert repr(b.commands) == repr(c.commands)


def test_rl_cfg_is_a8b_with_its_own_experiment():
    rb, rc = dhav1w_split_vpies_landing_settle_ppo_runner_cfg(), dhav1w_split_vpies_landing_hold_ppo_runner_cfg()
    db, dc = dataclasses.asdict(rb), dataclasses.asdict(rc)
    assert dc.pop("experiment_name") == "mjlab/dhav1w_split_vpies_landing_hold"
    db.pop("experiment_name")
    assert db == dc
