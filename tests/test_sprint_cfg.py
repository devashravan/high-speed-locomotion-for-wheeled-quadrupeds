"""Exp A10 "sprint": the sprint_relaxed wrapper, and the config's changes
against A8c (no simulator)."""

import dataclasses
from types import SimpleNamespace

import torch

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase2_env_cfg_split_vpies_landing_hold import (
    dhav1w_phase2_split_vpies_landing_hold_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase2_env_cfg_split_vpies_sprint import (
    _RELAXED,
    dhav1w_phase2_split_vpies_sprint_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.split_vpies_landing_hold_rl_cfg import (
    dhav1w_split_vpies_landing_hold_ppo_runner_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.split_vpies_sprint_rl_cfg import (
    dhav1w_split_vpies_sprint_ppo_runner_cfg,
)
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

GUARDS = (
    "termination", "self_collision", "leg_contact", "joint_pos_limits", "front_thigh_back_stop",
    "front_knee_fold_cap", "rear_knee_stop", "wheel_clearance", "front_swing_floor",
    "front_touchdown_thigh_forward", "front_touchdown_knee_bend", "motor_operating_region",
    "front_stance_braking", "front_swing_knee_overlap", "action_rate", "smoothness",
    "wheel_action_rate", "wheel_action_smoothness", "command_overspeed",
)


def _env(cmd_x):
    cmd = torch.tensor([[v, 0.0, 0.0] for v in cmd_x])
    return SimpleNamespace(command_manager=SimpleNamespace(get_command=lambda name: cmd))


def _term(env, scale, command_name="other"):
    # a wrapped term with its own command_name, to show the prefixes never collide
    assert command_name == "mine"
    return torch.full((env.command_manager.get_command("twist").shape[0],), scale)


def test_sprint_relaxed_blend():
    env = _env([0.0, 3.0, 4.5, 5.0, 5.5, 7.0, -6.0])
    out = xr.sprint_relaxed(env, relax_func=_term, relax_v_lo=4.5, relax_v_hi=5.5, relax_scale=0.5,
                            scale=-2.0, command_name="mine")
    want = torch.tensor([-2.0, -2.0, -2.0, -1.5, -1.0, -1.0, -1.0])  # |cmd| blends: reverse sprints too
    assert torch.allclose(out, want)


def test_sprint_relaxed_scale_one_is_identity():
    env = _env([0.0, 6.0])
    out = xr.sprint_relaxed(env, relax_func=_term, relax_scale=1.0, scale=-3.0, command_name="mine")
    assert torch.allclose(out, torch.tensor([-3.0, -3.0]))


def _cfgs(play=False):
    return dhav1w_phase2_split_vpies_landing_hold_env_cfg(play=play), dhav1w_phase2_split_vpies_sprint_env_cfg(play=play)


def test_rewards_added_wrapped_and_reparametrised_only():
    h, s = _cfgs()
    assert set(s.rewards) - set(h.rewards) == {"sprint_speed"}
    assert set(h.rewards) <= set(s.rewards)
    sp = s.rewards["sprint_speed"]
    assert sp.func is xr.sprint_speed and sp.weight == 2.0
    assert sp.params == {"command_name": "twist", "cmd_min": 5.0, "v_floor": 5.0, "v_ceiling": 7.0}
    for n in _RELAXED:
        a, b = h.rewards[n], s.rewards[n]
        assert b.func is xr.sprint_relaxed and b.params["relax_func"] is a.func, n
        assert b.weight == a.weight < 0, n  # same penalty, same weight, only scaled at sprint
        inner = {k: v for k, v in b.params.items() if not k.startswith("relax_")}
        assert repr(inner) == repr(a.params), n
        assert (b.params["relax_v_lo"], b.params["relax_v_hi"], b.params["relax_scale"]) == (4.5, 5.5, 0.5)
    moved = {n for n in h.rewards if h.rewards[n].func is not s.rewards[n].func
             or repr(h.rewards[n].params) != repr(s.rewards[n].params) or h.rewards[n].weight != s.rewards[n].weight}
    assert moved == set(_RELAXED) | {"front_touchdown_ahead"}
    assert s.rewards["front_touchdown_ahead"].params["x_max"] == 0.15
    for g in GUARDS:  # every guard and the motor-protection terms untouched
        assert g in s.rewards and g not in moved, g


def test_cap_start_ceiling_floor():
    h, s = _cfgs()
    ph, ps = h.curriculum["speed_terrain_levels"].params, s.curriculum["speed_terrain_levels"].params
    ceil = {n: ps["target"] * f for n, f in ps["column_fracs"].items()}
    ceil_h = {n: ph["target"] * f for n, f in ph["column_fracs"].items()}
    assert abs(ceil["flat"] - 7.0) < 1e-9
    for n in ("uneven", "blocks", "hurdles"):
        assert abs(ceil[n] - ceil_h[n]) < 1e-9, n
    assert ps["start_cap_by_column"] == {"flat": 5.8, "uneven": 5.2, "blocks": 2.0, "hurdles": 2.5}
    assert ps["min_cap_by_column"] == {"flat": 5.5, "uneven": 4.8}
    for n, m in ps["min_cap_by_column"].items():
        assert m <= ps["start_cap_by_column"][n] <= ceil[n]
    assert ps["demote_err"] == 0.12 and ps["promote_err"] == 0.10
    assert ps["max_abs_err_up"] is None and ps["max_abs_err_down"] is None
    moved = {k for k in ph if repr(ph[k]) != repr(ps.get(k))} | (set(ps) - set(ph))
    assert moved == {"target", "column_fracs", "start_cap_by_column", "min_cap_by_column"}


def test_everything_else_is_a8c():
    h, s = _cfgs()
    for part in ("observations", "actions", "terminations", "events", "commands"):
        assert repr(getattr(h, part)) == repr(getattr(s, part)), part
    assert set(h.curriculum) == set(s.curriculum)
    assert h.decimation == s.decimation and h.episode_length_s == s.episode_length_s


def test_play_cfg_keeps_a8c_curriculum():
    h, s = _cfgs(play=True)
    assert repr(h.curriculum) == repr(s.curriculum)


def test_rl_cfg_is_a8c_with_its_own_experiment():
    dh = dataclasses.asdict(dhav1w_split_vpies_landing_hold_ppo_runner_cfg())
    ds = dataclasses.asdict(dhav1w_split_vpies_sprint_ppo_runner_cfg())
    assert ds.pop("experiment_name") == "mjlab/dhav1w_split_vpies_sprint"
    dh.pop("experiment_name")
    assert dh == ds
