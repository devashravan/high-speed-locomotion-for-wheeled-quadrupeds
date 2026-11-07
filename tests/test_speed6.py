"""6 m/s speed curriculum tasks (M3bEstV2S6, M3bEstV2ContS6): config, gates, yaw limit, weight ramp.

    pytest tests/test_speed6.py -q
"""

from __future__ import annotations

import re
from types import SimpleNamespace

import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from xterra_loco.mjlab.tasks.velocity.mdp import curriculums

TASK = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6-Dhav1w-Phase1"
PAIRS = [("xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2S6-Dhav1w-Phase1",
          "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2-Dhav1w-Phase1"),
         (TASK, "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2Cont-Dhav1w-Phase1")]


def _norm(cfg) -> str:
    return re.sub(r" at 0x[0-9A-Fa-f]+", "", repr(cfg))


@pytest.mark.parametrize("task, parent", PAIRS)
def test_only_speed_settings_change(task, parent):
    env, ref = load_env_cfg(task), load_env_cfg(parent)
    sp = env.curriculum["speed_levels"].params
    assert (sp["x_max"], sp["max_abs_err_up_frac"], sp["max_abs_err_down_frac"]) == (6.0, 0.10, 0.15)
    for k, v in ref.curriculum["speed_levels"].params.items():  # every other gate unchanged
        if k != "x_max":
            assert sp[k] == v, k
    assert list(env.curriculum) == list(ref.curriculum) + ["tracking_weights"]
    assert env.commands["twist"].max_lat_acc == 4.0 and ref.commands["twist"].max_lat_acc is None
    assert env.rewards["track_lin_vel_x"].params["std_max"] == pytest.approx(2.4)
    assert env.rewards["track_avg_lin_vel_xy"].params["std_max"] == pytest.approx(1.62)
    assert env.rewards["directional_progress"].params["max_progress_rate"] == 6.0
    assert env.terminations["bad_root_state"].params["max_lin_vel"] > 6.0
    # Revert the listed changes: the rest of the env is the parent's.
    env.curriculum.pop("tracking_weights")
    env.curriculum["speed_levels"] = ref.curriculum["speed_levels"]
    env.commands["twist"].max_lat_acc = None
    for k in ("track_lin_vel_x", "track_avg_lin_vel_xy", "directional_progress"):
        env.rewards[k] = ref.rewards[k]
    assert _norm(env) == _norm(ref)
    assert _norm(load_rl_cfg(task)) == _norm(load_rl_cfg(parent))  # same network: resumable
    assert load_env_cfg(task, play=True).commands["twist"].ranges.lin_vel_x[1] == 6.0


class _Twist:
    """Just what speed_from_tracking touches on the twist term."""

    def __init__(self, n):
        z = torch.zeros(n)
        self.metrics = {"band_x_err": z.clone(), "band_x_mag": z.clone(), "band_x_cnt": z.clone()}
        self.cfg = SimpleNamespace(ranges=SimpleNamespace(lin_vel_x=(-0.5, 0.5)))


def _fake_env(cap, n=300):
    twist = _Twist(n)
    env = SimpleNamespace(
        command_manager=SimpleNamespace(get_term=lambda name: twist),
        termination_manager=SimpleNamespace(terminated=torch.zeros(n, dtype=torch.bool)),
        common_step_counter=10_000, scene=None,
        _xt_speed_cap_x=cap, _xt_speed_last_change=0, _xt_speed_win_err=0.0, _xt_speed_win_mag=0.0,
        _xt_speed_win_cnt=0.0, _xt_speed_win_eps=0.0, _xt_speed_win_falls=0.0,
        _xt_speed_rel_err=float("nan"), _xt_speed_abs_err=float("nan"), _xt_speed_fall_frac=float("nan"),
    )
    return env, twist


def _judge(cap, abs_err, frac_up):
    """One window at the cap with the given mean absolute error, no falls."""
    env, twist = _fake_env(cap)
    n = 300
    twist.metrics["band_x_cnt"][:] = 200.0
    twist.metrics["band_x_err"][:] = 200.0 * abs_err
    twist.metrics["band_x_mag"][:] = 200.0 * cap
    params = {**load_env_cfg(TASK).curriculum["speed_levels"].params, "exam_terrains": None}  # fake env: no terrain
    if not frac_up:
        params = {**params, "max_abs_err_up_frac": None, "max_abs_err_down_frac": None}
    curriculums.speed_from_tracking(env, torch.arange(n), **params)
    return env._xt_speed_cap_x


def test_abs_bar_scales_with_the_cap():
    # 0.45 m/s at a 5 m/s cap is 9 % relative: promoted with the scaled bar (0.50),
    # blocked by the fixed 0.35 bar.
    assert _judge(5.0, 0.45, frac_up=True) == pytest.approx(5.1)
    assert _judge(5.0, 0.45, frac_up=False) == pytest.approx(5.0)
    # Below 3.5 m/s the scaled bar is the old 0.35: same decision as before.
    assert _judge(3.3, 0.30, frac_up=True) == _judge(3.3, 0.30, frac_up=False) == pytest.approx(3.4)
    assert _judge(3.3, 0.36, frac_up=True) == _judge(3.3, 0.36, frac_up=False) == pytest.approx(3.3)
    assert _judge(5.95, 0.10, frac_up=True) == pytest.approx(6.0)  # clipped at x_max


def test_tracking_weights_follow_the_cap():
    terms = {"a": SimpleNamespace(weight=1.0), "b": SimpleNamespace(weight=0.3)}
    env = SimpleNamespace(reward_manager=SimpleNamespace(get_term_cfg=lambda t: terms[t]))
    kw = dict(terms=("a", "b"), cap_ref=3.4, cap_full=6.0, gain=0.5)
    for cap, scale in ((0.5, 1.0), (3.4, 1.0), (4.7, 1.25), (6.0, 1.5)):
        env._xt_speed_cap_x = cap
        out = curriculums.tracking_weight_from_speed_cap(env, torch.arange(1), **kw)
        assert float(out["weight_scale"]) == pytest.approx(scale)
        assert terms["a"].weight == pytest.approx(scale) and terms["b"].weight == pytest.approx(0.3 * scale)


def test_yaw_limited_by_lateral_acceleration():
    from xterra_loco.mjlab.tasks.velocity.mdp.commands import XTerraVelocityCommand

    t = SimpleNamespace(cfg=SimpleNamespace(max_lat_acc=4.0),
                        vel_command_b=torch.tensor([[6.0, 0, 1.0], [2.0, 0, -1.0], [0.0, 0, 1.0], [5.0, 0, -0.5]]),
                        vel_command_w=torch.zeros(4, 3))
    XTerraVelocityCommand._apply_lat_acc_limit(t, slice(None))
    assert torch.allclose(t.vel_command_b[:, 2], torch.tensor([4.0 / 6.0, -1.0, 1.0, -0.5]))
    assert torch.equal(t.vel_command_w[:, 2], t.vel_command_b[:, 2])
    t.cfg.max_lat_acc = None  # off: untouched
    before = t.vel_command_b.clone()
    t.vel_command_b[0, 2] = 1.0
    XTerraVelocityCommand._apply_lat_acc_limit(t, slice(None))
    assert t.vel_command_b[0, 2] == 1.0 and torch.equal(t.vel_command_b[1:], before[1:])
