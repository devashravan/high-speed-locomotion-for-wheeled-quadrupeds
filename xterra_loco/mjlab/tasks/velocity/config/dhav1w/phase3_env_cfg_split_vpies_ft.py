"""dhav1w split-head VPIES ladder, fine-tune stage / Phase 3: one-change runs
warm-started from Phase 2's ``model_2999.pt`` (Deva, run of 22-23 Nov).

Every function here builds on
:func:`.phase2_env_cfg_split_vpies.dhav1w_phase2_split_vpies_env_cfg` and
changes ONE thing against the control, so a run that moves a number can be
traced to its change. Train with
:func:`.split_vpies_ft_rl_cfg.dhav1w_split_vpies_ft_ppo_runner_cfg` (Phase 2's
PPO at lr 1e-4, the donor's wheel std kept).

Control (``...SplitVpiesFt-Dhav1w-Phase3``): Phase 2 as trained, except that
the speed curriculum starts every column at the cap the donor reached
(``model_2999.pt``'s ``xt_curriculum``: flat 4.9, uneven 4.4, blocks 2.0,
hurdles 2.5 m/s) instead of 0.5 m/s. A warm start does not restore the
curriculum, and the climb back at 0.1 m/s per episode would spend the short
run on commands the donor already tracks. The policy, rewards, randomisation
and terrain are Phase 2's.

Speed (``...SplitVpiesFtSpeed``), one change: a sprint lane on the flat
column. ``_SPRINT_FLAT_FRAC`` of the flat column's non-standing envs are
commanded straight ahead at ``_SPRINT_RANGE`` m/s whatever the cap. The donor's
flat cap stopped at 4.9 m/s under a 6.5 m/s ceiling (pooled error 16 % against
the 12 % promotion bar), so the ceiling is not what holds the speed back: the
fleet is simply never asked for more than ~5.4 m/s (cap + probe). Sprint envs
never certify a cap; the rest of the fleet keeps Phase 2's command mix.

Yaw (``...SplitVpiesFtYaw``), one change: a turn-at-speed lane. Of the envs
commanded faster than 2.5 m/s, ``_TURN_FRAC`` get a yaw rate near the turn
envelope ``min(1.5, 3.0 / |vx|)`` (60-100 % of it, either sign, y = 0); 3.0 is
Phase 2's ``max_turn_accel``, the envelope every yaw command is already
clipped to. Under Phase 2's uniform sampling a 4-5 m/s env is rarely asked for
a turn near it (the donor holds 26 % of the commanded yaw at 5 m/s, 94 % in a
spin). Lane envs never certify a cap.
"""

from __future__ import annotations

from xterra_loco.mjlab.tasks.velocity.mdp.commands import XTerraVelocityCommandCfg

from .phase2_env_cfg_split_vpies import dhav1w_phase2_split_vpies_env_cfg

# Per-column forward caps of the donor (model_2999.pt, xt_curriculum).
_DONOR_CAPS = {"flat": 4.9, "uneven": 4.4, "blocks": 2.0, "hurdles": 2.5}

# Speed run
_SPRINT_FLAT_FRAC = 0.35
_SPRINT_RANGE = (5.0, 7.0)

# Yaw run
_TURN_FRAC = 0.3
_TURN_MIN_VX = 2.5
_TURN_MIN_FRAC = 0.6


def dhav1w_phase3_split_vpies_ft_env_cfg(play: bool = False):
    """Control: Phase 2 with the speed curriculum started at the donor's caps."""
    cfg = dhav1w_phase2_split_vpies_env_cfg(play=play)
    if play:
        return cfg
    params = cfg.curriculum["speed_terrain_levels"].params
    params["start_cap_by_column"] = dict(_DONOR_CAPS)
    return cfg


def dhav1w_phase3_split_vpies_ft_speed_env_cfg(play: bool = False):
    """Control + a sprint lane on the flat column (see the module docstring)."""
    cfg = dhav1w_phase3_split_vpies_ft_env_cfg(play=play)
    if play:
        return cfg
    twist = cfg.commands["twist"]
    assert isinstance(twist, XTerraVelocityCommandCfg)
    twist.sprint_terrains = {"flat": _SPRINT_FLAT_FRAC}
    twist.sprint_range = _SPRINT_RANGE
    return cfg


def dhav1w_phase3_split_vpies_ft_yaw_env_cfg(play: bool = False):
    """Control + a turn-at-speed lane (see the module docstring)."""
    cfg = dhav1w_phase3_split_vpies_ft_env_cfg(play=play)
    if play:
        return cfg
    twist = cfg.commands["twist"]
    assert isinstance(twist, XTerraVelocityCommandCfg)
    twist.rel_turn_at_speed_envs = _TURN_FRAC
    twist.turn_at_speed_min_vx = _TURN_MIN_VX
    twist.turn_at_speed_accel = float(twist.max_turn_accel)
    twist.turn_at_speed_min_frac = _TURN_MIN_FRAC
    return cfg
