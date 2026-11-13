"""Checks for the highspeed_stride3_gait_sprint8 pieces (CPU only).

    python -m pytest tests/test_sprint8.py -q

* ``track_lin_vel_x_fixed_exp`` (fixed-k kernel, ignores the band coefficient);
* ``diag_touchdown_sync_rate`` on trot / gallop / pace / bound touchdowns, paid
  per second of stride;
* ``launch_transient`` (only inside the launch window, only on forward dashes);
* the sprint8 env / rl cfgs against sprint6: added / removed / changed terms,
  the envelope, the tilt cut, the schedule, observations / actions untouched
  (variant A) and only the actor history changed (variant B).
"""

from __future__ import annotations

import math
import types

import pytest
import torch

from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr


class _Cmd:
    def __init__(self, cmd, term=None):
        self._cmd = cmd
        self._term = term

    def get_command(self, name):
        return self._cmd

    def get_term(self, name):
        return self._term


class _Contact:
    def __init__(self, con, first, last_air, last_con):
        self._first = torch.as_tensor(first, dtype=torch.bool)
        f = lambda x: torch.as_tensor(x, dtype=torch.float32)
        self.data = types.SimpleNamespace(current_contact_time=f(con), last_air_time=f(last_air),
                                          last_contact_time=f(last_con))

    def compute_first_contact(self, dt):
        return self._first


def _robot(vx):
    return types.SimpleNamespace(data=types.SimpleNamespace(
        root_link_lin_vel_b=torch.tensor([[v, 0.0, 0.0] for v in vx], dtype=torch.float32)))


def _env(cmd=(6.0, 0.0, 0.0), term=None, n=1, **scene):
    env = types.SimpleNamespace(step_dt=0.02, device="cpu", num_envs=n, common_step_counter=0)
    env.command_manager = _Cmd(torch.tensor([list(cmd)] * n, dtype=torch.float32), term)
    env.scene = scene
    return env


# --------------------------------------------------------------------------- #
# track_lin_vel_x_fixed_exp
# --------------------------------------------------------------------------- #
def test_track_lin_vel_x_fixed_exp():
    env = _env(cmd=(5.0, 0.0, 0.0), n=3, robot=_robot([5.0, 5.5, 4.5]))
    env._xt_speed_stdk_x = 2.0                      # a published band coefficient must be ignored
    v = xr.track_lin_vel_x_fixed_exp(env, "twist", k=0.15, std_min=0.2, std_max=1.0)
    std = 0.75
    assert torch.allclose(v, torch.tensor([1.0, math.exp(-(0.5 / std) ** 2), math.exp(-(0.5 / std) ** 2)]))
    assert float(v[1]) < 0.65                       # a 0.5 m/s miss at cmd 5 costs more than a third
    low = _env(cmd=(0.5, 0.0, 0.0), robot=_robot([0.5]))
    assert float(xr.track_lin_vel_x_fixed_exp(low, "twist", k=0.15, std_min=0.2, std_max=1.0)) == 1.0


# --------------------------------------------------------------------------- #
# diag_touchdown_sync_rate
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("con,first,expected", [
    # FL + RR land 5 ms apart (trot): +1 each x the 0.23 s stride just ended
    ([0.010, 0.0, 0.0, 0.005], [True, False, False, True], 2.0 * 0.23),
    # FL lands, RR landed 55 ms earlier (rotary gallop): nothing
    ([0.010, 0.0, 0.0, 0.065], [True, False, False, False], 0.0),
    # FL + RL together (pace): -1 each
    ([0.010, 0.0, 0.008, 0.0], [True, False, True, False], -2.0 * 0.23),
    # FL + FR together (bound): -1 each
    ([0.010, 0.012, 0.0, 0.0], [True, True, False, False], -2.0 * 0.23),
    # no touchdown this step: nothing
    ([0.03, 0.0, 0.0, 0.03], [False, False, False, False], 0.0),
])
def test_diag_touchdown_sync_rate(con, first, expected):
    c = _Contact([con], [first], [[0.19] * 4], [[0.04] * 4])
    env = _env(c=c)
    assert float(xr.diag_touchdown_sync_rate(env, "c", "twist")) == pytest.approx(expected / 0.02)
    slow = _env(cmd=(3.0, 0.0, 0.0), c=c)
    assert float(xr.diag_touchdown_sync_rate(slow, "c", "twist")) == 0.0


def test_diag_touchdown_sync_rate_per_second():
    # the same trot at twice the cadence pays the same per second: half the pay per landing
    fast = _Contact([[0.010, 0.0, 0.0, 0.005]], [[True, False, False, True]], [[0.08] * 4], [[0.035] * 4])
    slow = _Contact([[0.010, 0.0, 0.0, 0.005]], [[True, False, False, True]], [[0.195] * 4], [[0.035] * 4])
    vf = float(xr.diag_touchdown_sync_rate(_env(c=fast), "c", "twist"))
    vs = float(xr.diag_touchdown_sync_rate(_env(c=slow), "c", "twist"))
    assert vf == pytest.approx(vs / 2.0)
    # flicker (air < min_air) is not a stride
    flick = _Contact([[0.010, 0.0, 0.0, 0.005]], [[True, False, False, True]], [[0.02] * 4], [[0.035] * 4])
    assert float(xr.diag_touchdown_sync_rate(_env(c=flick), "c", "twist")) == 0.0


# --------------------------------------------------------------------------- #
# launch_transient
# --------------------------------------------------------------------------- #
def test_launch_transient():
    term = types.SimpleNamespace(cfg=types.SimpleNamespace(launch_window_s=6.0),
                                 launch_time_left=torch.tensor([5.0, 2.0, 0.0, 5.0]))
    env = _env(cmd=(6.0, 0.0, 0.0), term=term, n=4, robot=_robot([2.0, 2.0, 2.0, 6.5]))
    env.command_manager._cmd[3, 0] = 1.0                  # below cmd_min
    v = xr.launch_transient(env, "twist", window_s=3.0, cmd_min=2.0)
    assert torch.allclose(v, torch.tensor([4.0, 0.0, 0.0, 0.0]))   # inside the window / past it / closed / slow cmd
    none = _env(term=types.SimpleNamespace(cfg=types.SimpleNamespace()), robot=_robot([2.0]))
    assert float(xr.launch_transient(none, "twist")) == 0.0


# --------------------------------------------------------------------------- #
# configs
# --------------------------------------------------------------------------- #
def test_sprint8_cfgs():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_stride3_gait_sprint6_env_cfg import (
        dhav1w_highspeed_stride3_gait_sprint6_env_cfg,
    )
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_stride3_gait_sprint8_env_cfg import (
        dhav1w_highspeed_stride3_gait_sprint8_env_cfg,
        dhav1w_highspeed_stride3_gait_sprint8_hist12_env_cfg,
    )
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_stride3_gait_sprint8_rl_cfg import (
        dhav1w_highspeed_stride3_gait_sprint8_hist12_ppo_runner_cfg,
        dhav1w_highspeed_stride3_gait_sprint8_polish_ppo_runner_cfg,
        dhav1w_highspeed_stride3_gait_sprint8_ppo_runner_cfg,
    )
    from xterra_loco.mjlab.tasks.velocity.mdp import go2_parity_rewards as gr

    old, new = dhav1w_highspeed_stride3_gait_sprint6_env_cfg(), dhav1w_highspeed_stride3_gait_sprint8_env_cfg()
    R0, R1 = old.rewards, new.rewards
    assert set(R1) - set(R0) == {"diag_touchdown_sync_rate", "launch_transient", "fall_penalty"}
    assert set(R0) - set(R1) == {"trot_gait", "diag_pair_state", "diag_contact_mismatch", "stance_duration"}
    changed = {n for n in R0 if n in R1 and (R0[n].weight, R0[n].params) != (R1[n].weight, R1[n].params)}
    assert changed == {"track_lin_vel_x", "sprint_speed", "overspeed", "directional_progress", "lin_vel_z",
                       "ang_vel_xy", "flat_orientation", "base_motion_run", "touchdown_rim_match",
                       "wheel_brake", "launch_accel", "heading_hold"}, changed
    # E: speed as tracking
    tx = R1["track_lin_vel_x"]
    assert tx.params["_inner"].endswith("track_lin_vel_x_fixed_exp") and tx.params["_relax"] == -1.0
    assert tx.params["k"] == 0.15 and tx.params["std_max"] == 1.0 and tx.weight == 2.0
    assert R1["sprint_speed"].weight == 1.0 and R1["sprint_speed"].params["v_ceiling"] == 6.6
    assert R1["overspeed"].weight == -2.0 and R1["directional_progress"].params["max_progress_rate"] == 7.0
    # G
    assert R1["diag_touchdown_sync_rate"].weight == 0.6
    assert R1["lin_vel_z"].params["_relax"] == 0.5 and R1["ang_vel_xy"].params["_relax"] == 0.5
    assert R1["flat_orientation"].params["_relax"] == 0.0
    assert R1["base_motion_run"].weight == -3.0 and R1["touchdown_rim_match"].weight == -3.0
    assert R1["wheel_brake"].weight == -0.02
    # L
    assert R1["launch_accel"].weight == 2.0 and R1["launch_accel"].params["a_ref"] == 5.0
    assert R1["launch_transient"].weight == -0.5 and R1["launch_transient"].params["window_s"] == 3.0
    # S
    assert R1["fall_penalty"].func is gr.is_terminated and R1["fall_penalty"].weight == -1000.0
    assert new.terminations["fell_over"].params["limit_angle"] == pytest.approx(math.radians(55.0))
    assert new.terminations["fell_over"].time_out is False
    assert R1["heading_hold"].weight == -1.0
    # deploy contract: actor / critic / cat groups and actions untouched (A)
    assert repr(new.observations) == repr(old.observations)
    assert repr(new.actions) == repr(old.actions)
    assert new.observations["actor"].history_length == 6
    # envelope
    tw = new.commands["twist"]
    assert tw.dash_range == (4.5, 6.6) and tw.evaldash_range == (6.0, 6.6)
    assert tw.cruise_range == (4.0, 6.6) and tw.step_range_hi == (3.5, 6.6)
    assert new.curriculum["speed_levels"].params["x_max"] == 6.6
    # everything sprint6 had stays (real calf stop, CaT group, wheel clearance)
    assert "cat" in new.observations and R1["wheel_clearance"].weight == -60.0
    g0, g1 = old.scene.terrain.terrain_generator, new.scene.terrain.terrain_generator
    assert set(g1.sub_terrains) == set(g0.sub_terrains)
    for name, t in g0.sub_terrains.items():
        assert vars(g1.sub_terrains[name]) == vars(t), name
    assert new.scene.terrain.max_init_terrain_level == old.scene.terrain.max_init_terrain_level
    # schedule
    terms = new.curriculum["phase_b"].params["terms"]
    assert not terms["diag_touchdown_sync_rate"].get("always_on", False)
    assert not terms["launch_transient"].get("always_on", False)
    assert terms["calf_target_excess"]["always_on"] and terms["base_motion_run"]["always_on"]
    assert not ({"stance_duration", "diag_pair_state", "diag_contact_mismatch"} & set(terms))
    assert "fall_penalty" not in terms
    # play
    play = dhav1w_highspeed_stride3_gait_sprint8_env_cfg(play=True)
    assert play.rewards["fall_penalty"].weight == -1000.0 and "launch_transient" in play.rewards
    # variant B: only the actor history differs
    b = dhav1w_highspeed_stride3_gait_sprint8_hist12_env_cfg()
    assert b.observations["actor"].history_length == 12
    assert repr(b.observations["critic"]) == repr(new.observations["critic"])
    assert repr(b.rewards) == repr(new.rewards) and repr(b.commands) == repr(new.commands)
    # rl
    rl = dhav1w_highspeed_stride3_gait_sprint8_ppo_runner_cfg()
    assert rl.experiment_name == "mjlab/dhav1w_highspeed_stride3_gait_sprint8" and rl.max_iterations == 1500
    assert rl.actor.distribution_cfg["std_range"][1] == 0.5 and rl.algorithm.entropy_coef == 0.003
    assert rl.algorithm.learning_rate == 3.0e-4 and rl.algorithm.cat_group == "cat" and rl.actor.mirror
    rb = dhav1w_highspeed_stride3_gait_sprint8_hist12_ppo_runner_cfg()
    assert rb.experiment_name == "mjlab/dhav1w_highspeed_stride3_gait_sprint8_hist12"
    rp = dhav1w_highspeed_stride3_gait_sprint8_polish_ppo_runner_cfg()
    assert rp.actor.distribution_cfg["std_range"][1] == 0.25 and rp.algorithm.entropy_coef == 0.0005
    assert rp.algorithm.learning_rate == 1.0e-4 and rp.max_iterations == 500
    assert rp.experiment_name == "mjlab/dhav1w_highspeed_stride3_gait_sprint8_polish"
