"""Checks for the highspeed_stride3_gait_sprint7 pieces (CPU only).

    python -m pytest tests/test_sprint7.py -q

* ``diag_touchdown_sync`` on trot / gallop / pace / bound touchdowns;
* ``heading_error_on_columns`` (only on the named columns, reads the
  ``heading_hold`` reference);
* the per-column cap curriculum (``terrain_target_speed_caps``);
* the sprint7 env / rl cfgs against sprint6: the reward-side command and which
  terms read it, added / removed / changed terms, terrain ranges and mix, the
  full-stick lane, curricula, and observations / actions untouched.
"""

from __future__ import annotations

import types

import pytest
import torch

from xterra_loco.mjlab.tasks.velocity.mdp import curriculums as xc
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
    def __init__(self, con, first):
        self._first = torch.as_tensor(first, dtype=torch.bool)
        self.data = types.SimpleNamespace(current_contact_time=torch.as_tensor(con, dtype=torch.float32))

    def compute_first_contact(self, dt):
        return self._first


def _env(cmd=(6.0, 0.0, 0.0), term=None, n=1, **scene):
    env = types.SimpleNamespace(step_dt=0.02, device="cpu", num_envs=n, common_step_counter=0)
    env.command_manager = _Cmd(torch.tensor([list(cmd)] * n, dtype=torch.float32), term)
    env.scene = scene
    return env


# --------------------------------------------------------------------------- #
# diag_touchdown_sync
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize("con,first,expected", [
    # FL + RR land 5 ms apart (trot): +1 each
    ([0.010, 0.0, 0.0, 0.005], [True, False, False, True], 2.0),
    # FL lands, RR landed 55 ms earlier (rotary gallop): nothing
    ([0.010, 0.0, 0.0, 0.065], [True, False, False, False], 0.0),
    # FL + RL together (pace): -1 each
    ([0.010, 0.0, 0.008, 0.0], [True, False, True, False], -2.0),
    # FL + FR together (bound): -1 each
    ([0.010, 0.012, 0.0, 0.0], [True, True, False, False], -2.0),
    # pronk: each lands with all three others -> +1 - 2 per wheel
    ([0.01, 0.01, 0.01, 0.01], [True, True, True, True], -4.0),
    # no touchdown this step: nothing, whatever is down
    ([0.03, 0.0, 0.0, 0.03], [False, False, False, False], 0.0),
])
def test_diag_touchdown_sync(con, first, expected):
    env = _env(c=_Contact([con], [first]))
    assert float(xr.diag_touchdown_sync(env, "c", "twist")) == pytest.approx(expected / 0.02)
    slow = _env(cmd=(3.0, 0.0, 0.0), c=_Contact([con], [first]))
    assert float(xr.diag_touchdown_sync(slow, "c", "twist")) == 0.0


# --------------------------------------------------------------------------- #
# heading_error_on_columns
# --------------------------------------------------------------------------- #
class _Target:
    def __init__(self, cols, names=("flat", "slope")):
        self.col_names = list(names)
        self._col = torch.tensor(cols)

    def _resolve_grid(self):
        pass

    def current_column(self):
        return self._col


def test_heading_error_on_columns():
    robot = types.SimpleNamespace(data=types.SimpleNamespace(heading_w=torch.tensor([0.3, 0.3, 0.3])))
    env = _env(term=_Target([1, 0, -1]), n=3, robot=robot)
    assert float(xr.heading_error_on_columns(env, "t", ("slope",)).abs().sum()) == 0.0   # no reference yet
    env._xt_heading_ref = torch.zeros(3)
    v = xr.heading_error_on_columns(env, "t", ("slope",))
    assert torch.allclose(v, torch.tensor([0.3, 0.0, 0.0]))                               # only on the slope column
    env.command_manager._cmd[:, 2] = 0.8                                                   # turning: exempt
    assert float(xr.heading_error_on_columns(env, "t", ("slope",)).sum()) == 0.0


# --------------------------------------------------------------------------- #
# cap curriculum
# --------------------------------------------------------------------------- #
def _cap_env(fell):
    cfg = types.SimpleNamespace(caps={"stairs": (1.5, 2.0), "obstacles": (3.0, 5.5)})
    term = types.SimpleNamespace(cfg=cfg, col_names=["flat", "obstacles", "stairs"],
                                 caps=torch.tensor([float("inf"), 3.0, 1.5]),
                                 stat_steps=torch.tensor([0.0, 3000.0, 3000.0]),
                                 stat_ratio=torch.tensor([0.0, 3000.0 * 0.5, 3000.0 * 0.9]),
                                 col=torch.tensor([1] * 30 + [2] * 30), _resolve_grid=lambda: None)
    env = _env(term=term, n=60)
    env.termination_manager = types.SimpleNamespace(terminated=torch.as_tensor(fell))
    env.common_step_counter = 10
    return env, term


def test_terrain_target_speed_caps():
    # obstacles: 30 % fell -> down (clamped at start 3.0); stairs: none fell, ratio 0.9 -> up 0.25
    fell = [True] * 9 + [False] * 21 + [False] * 30
    env, term = _cap_env(fell)
    ids = torch.arange(60)
    xc.terrain_target_speed_caps(env, ids, "t", period_steps=100)   # first call: counts, window opens
    env.common_step_counter = 200
    out = xc.terrain_target_speed_caps(env, torch.tensor([], dtype=torch.long), "t", period_steps=100)
    assert float(term.caps[2]) == pytest.approx(1.75) and float(term.caps[1]) == pytest.approx(3.0)
    assert float(out["fall/obstacles"]) == pytest.approx(0.3) and float(out["ratio/stairs"]) == pytest.approx(0.9)
    assert float(term.stat_steps[2]) == 0.0                           # window statistics cleared
    # capped at the max
    term.caps[2] = 2.0
    term.stat_steps[2], term.stat_ratio[2] = 3000.0, 2700.0
    xc.terrain_target_speed_caps(env, ids, "t", period_steps=100)
    env.common_step_counter = 400
    xc.terrain_target_speed_caps(env, torch.tensor([], dtype=torch.long), "t", period_steps=100)
    assert float(term.caps[2]) == pytest.approx(2.0)


# --------------------------------------------------------------------------- #
# configs
# --------------------------------------------------------------------------- #
def test_sprint7_cfgs():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_stride3_gait_sprint6_env_cfg import (
        dhav1w_highspeed_stride3_gait_sprint6_env_cfg,
    )
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_stride3_gait_sprint7_env_cfg import (
        dhav1w_highspeed_stride3_gait_sprint7_env_cfg,
    )
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w.highspeed_stride3_gait_sprint7_rl_cfg import (
        dhav1w_highspeed_stride3_gait_sprint7_ppo_runner_cfg,
    )
    from xterra_loco.mjlab.tasks.velocity.mdp.commands import TerrainTargetVelocityCommandCfg

    old, new = dhav1w_highspeed_stride3_gait_sprint6_env_cfg(), dhav1w_highspeed_stride3_gait_sprint7_env_cfg()
    R0, R1 = old.rewards, new.rewards
    assert set(R1) - set(R0) == {"diag_touchdown_sync", "heading_slope"}
    assert set(R0) - set(R1) == {"diag_pair_state", "stance_duration"}
    # every term that read the stick reads the capped target now, except overspeed
    stick = {n for n, t in R1.items() if "twist" in (t.params.get("command_name"), t.params.get("_cmd"))}
    assert stick == {"overspeed"}, stick
    assert R1["sprint_speed"].weight == 2.6 and R1["track_lin_vel_x"].weight == 1.3
    assert R1["diag_touchdown_sync"].weight == 0.06 and R1["heading_slope"].weight == -1.5
    # deploy contract: actor / critic / cat groups and actions untouched; twist observed, not the target
    assert repr(new.observations) == repr(old.observations)
    assert repr(new.actions) == repr(old.actions)
    assert "twist_target" not in repr(new.observations)
    tgt = new.commands["twist_target"]
    assert isinstance(tgt, TerrainTargetVelocityCommandCfg) and tgt.source == "twist"
    assert tgt.caps["stairs"] == (1.5, 4.0) and set(tgt.caps) == {
        "stairs", "obstacles", "hf_pyramid_slope", "hf_pyramid_slope_inv", "random_rough"}
    # terrain
    sub = new.scene.terrain.terrain_generator.sub_terrains
    assert sub["stairs"].step_height_range == (0.05, 0.17)
    assert sub["obstacles"].obstacle_height_range == (0.02, 0.20) and sub["obstacles"].num_obstacles == 200
    assert sub["hf_pyramid_slope"].slope_range == (0.0, 0.50) and sub["random_rough"].noise_range == (0.005, 0.12)
    assert sum(t.proportion for t in sub.values()) == pytest.approx(1.0)
    assert sub["flat"].proportion == 0.25 and sub["stairs"].proportion == 0.20
    assert new.scene.terrain.max_init_terrain_level == 10
    # full-stick lane
    tw = new.commands["twist"]
    assert tw.terrain_speed_caps == {} and "stairs" in tw.dash_terrains and "hf_pyramid_slope" in tw.dash_terrains
    assert tw.dash_terrain_ranges["stairs"] == (4.5, 7.0)
    # curricula
    assert new.curriculum["terrain_levels"].params["command_name"] == "twist_target"
    assert new.curriculum["speed_levels"].params["command_name"] == "twist"
    assert new.curriculum["target_caps"].params["command_name"] == "twist_target"
    terms = new.curriculum["phase_b"].params["terms"]
    assert not terms["diag_touchdown_sync"].get("always_on", False) and terms["calf_target_excess"]["always_on"]
    assert "stance_duration" not in terms and "diag_pair_state" not in terms
    # play
    play = dhav1w_highspeed_stride3_gait_sprint7_env_cfg(play=True)
    assert "twist_target" in play.commands and "target_caps" not in play.curriculum
    # rl
    rl = dhav1w_highspeed_stride3_gait_sprint7_ppo_runner_cfg()
    assert rl.experiment_name == "mjlab/dhav1w_highspeed_stride3_gait_sprint7" and rl.max_iterations == 2000
    assert rl.algorithm.cat_group == "cat"
