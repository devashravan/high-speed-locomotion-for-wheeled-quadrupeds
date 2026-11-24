"""MoeStdSchedulePPO (staged std caps and entropy) and the Tile40PrivLat12AbsCapsSettle task.

    pytest tests/test_std_schedule.py -q
"""

from __future__ import annotations

import copy

import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from test_moe_ppo import _FakeEnv, _cfg
from test_moe_route import _o, _rollout
from xterra_loco.mjlab.rl.moe_std_schedule_ppo import MoeStdSchedulePPO, StdSchedule

TASK = (
    "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRef"
    "Lat15SpeedUnlockTile40PrivLat12AbsCapsSettleScratchH12BlendXml-Dhav1w-Phase1"
)
LOWCAPS = TASK.replace("Lat12AbsCapsSettle", "Lat1LowCaps")
WHEELS = (3, 7, 11, 15)
STAGES = ((10, 0.0, 2.0, 0.8, 0.006), (30, 5.0, 1.0, 0.5, 0.004), (50, 5.5, 0.5, 0.4, 0.002))


# ----------------------------------------------------------- the schedule alone
def test_no_cap_before_the_first_stage_and_the_first_ramp_leaves_from_the_current_std():
    s = StdSchedule(STAGES, 10)
    assert s.levels(0) is None
    assert not s.advance(9, None, (4.0, 1.0, 0.01))  # iteration 10 not reached
    assert s.advance(10, None, (4.0, 1.0, 0.01))
    assert s.levels(10) == pytest.approx((4.0, 1.0, 0.01))  # no jump at the start
    assert s.levels(15) == pytest.approx((3.0, 0.9, 0.008))  # halfway
    assert s.levels(20) == pytest.approx((2.0, 0.8, 0.006))
    assert s.levels(99) == pytest.approx((2.0, 0.8, 0.006))


def test_no_update_moves_a_cap_by_more_than_its_ramp_step():
    s = StdSchedule(STAGES, 10)
    s.advance(10, None, (4.0, 1.0, 0.01))
    prev = s.levels(10)
    for it in range(11, 25):
        cur = s.levels(it)
        assert prev[0] - cur[0] <= (4.0 - 2.0) / 10 + 1e-9 and prev[1] - cur[1] <= (1.0 - 0.8) / 10 + 1e-9
        prev = cur


def test_a_first_ramp_leaves_from_a_std_already_below_the_cap():
    s = StdSchedule(STAGES, 10)
    s.advance(10, None, (1.5, 0.6, 0.01))  # the gradient already took the std below the first targets
    assert s.levels(10) == pytest.approx((1.5, 0.6, 0.01))
    assert s.levels(20) == pytest.approx((2.0, 0.8, 0.006)) or s.levels(20)[0] <= 2.0 + 1e-9


def test_a_stage_waits_for_the_previous_ramp_then_starts_on_the_iteration_or_the_speed():
    s = StdSchedule(STAGES, 10)
    s.advance(10, None, (4.0, 1.0, 0.01))
    assert not s.advance(15, 6.0, (3.0, 0.9, 0.008))  # speed reached, but the ramp is not done
    assert not s.advance(20, 4.9, (2.0, 0.8, 0.006))  # ramp done; neither condition yet
    assert s.advance(21, 5.0, (2.0, 0.8, 0.006))  # speed
    assert s.stage == 1 and s.levels(21) == pytest.approx((2.0, 0.8, 0.006))
    assert not s.advance(30, 5.6, (1.4, 0.7, 0.005))  # its own ramp is running (started at 21)
    assert not s.advance(31, 5.2, (1.0, 0.5, 0.004))  # ramp done; stage 2 needs 50 iterations or 5.5 m/s
    assert s.advance(50, 5.2, (1.0, 0.5, 0.004))  # iteration 50 reached
    assert s.stage == 2


def test_a_later_ramp_leaves_from_the_previous_targets_or_a_lower_std():
    s = StdSchedule(STAGES, 10)
    s.advance(10, None, (4.0, 1.0, 0.01))
    s.advance(30, None, (2.0, 0.5, 0.006))  # leg std is already under the previous 0.8 target
    assert s.levels(30) == pytest.approx((2.0, 0.5, 0.006))


def test_state_round_trips_and_a_bad_state_is_refused():
    s = StdSchedule(STAGES, 10)
    s.advance(10, None, (4.0, 1.0, 0.01))
    t = StdSchedule(STAGES, 10)
    t.load_state_dict(s.state_dict())
    assert t.levels(14) == pytest.approx(s.levels(14))
    with pytest.raises(ValueError):
        StdSchedule(STAGES[:1], 10).load_state_dict({"stage": 2, "t0": 0, "frm": [1, 1, 1]})
    with pytest.raises(ValueError):
        StdSchedule(((1, 0, 0.0, 0.4, 0.002),), 10)
    with pytest.raises(ValueError):
        StdSchedule(STAGES, 0)


# ------------------------------------------------------ inside the algorithm
def _sched_cfg(**kw) -> dict:
    cfg = _cfg(routing="sparse_st", aux=0.0)
    cfg["actor"]["estimator_hidden_dims"] = (32, 16)
    cfg["algorithm"].update(
        class_name="xterra_loco.mjlab.rl.moe_std_schedule_ppo:MoeStdSchedulePPO",
        project_std=True, wheel_action_ids=WHEELS, std_stages=STAGES, std_ramp_iters=10,
    )
    cfg["algorithm"].update(kw)
    return cfg


def _build(**kw) -> MoeStdSchedulePPO:
    torch.manual_seed(0)
    alg = MoeStdSchedulePPO.construct_algorithm(_o(0), _FakeEnv(), copy.deepcopy(_sched_cfg(**kw)), "cpu")
    p = alg._raw_actor.distribution.std_param
    with torch.no_grad():
        p.fill_(1.0)
        p[list(WHEELS)] = 4.0
    return alg


def test_caps_come_down_over_updates_not_at_once():
    alg = _build()
    p = alg._raw_actor.distribution.std_param
    wheels, legs = list(WHEELS), [i for i in range(p.numel()) if i not in WHEELS]
    caps, seen = [], []
    for k in range(21):
        caps.append(alg.std_schedule.levels(alg._route_iter))  # what this update projects onto
        _rollout(alg, k + 1)
        alg.update()
        seen.append((float(p[wheels].max().detach()), float(p[legs].max().detach())))
    assert caps[0] is None and seen[0] == pytest.approx((4.0, 1.0), abs=0.05)  # nothing capped on the first update
    for cap, (w, g) in zip(caps, seen):
        if cap is not None:
            assert w <= cap[0] + 1e-5 and g <= cap[1] + 1e-5  # every update stays under its cap
    wheel_caps = [c[0] for c in caps if c is not None]
    assert max(a - b for a, b in zip(wheel_caps, wheel_caps[1:])) <= (4.0 - 2.0) / 10 + 1e-6  # gentle steps
    assert seen[-1][0] <= 2.0 + 1e-5 and seen[-1][1] <= 0.8 + 1e-5
    assert alg.std_schedule.stage >= 0  # (the fake batch's speed also starts stage 1 once the ramp is done)


def test_entropy_coef_and_logs_follow_the_stage():
    alg = _build()
    assert alg.entropy_coef == pytest.approx(0.01)
    out = {}
    for k in range(21):
        _rollout(alg, k + 1)
        out = alg.update()
    assert alg.entropy_coef == pytest.approx(0.006, abs=1e-6)
    assert out["moe/std_stage"] in (0.0, 1.0) and out["moe/std_cap_wheel"] <= 2.0 + 1e-6
    assert 0.0 < out["moe/speed_ema"] < 7.0


def test_the_stage_state_is_saved_and_a_resume_carries_on_mid_ramp():
    a = _build()
    for k in range(13):
        _rollout(a, k + 1)
        a.update()
    saved = a.save()
    b = _build()
    b.load(saved, None, True)
    assert b._route_iter == a._route_iter and b.std_schedule.stage == a.std_schedule.stage
    assert b.std_schedule.levels(b._route_iter) == pytest.approx(a.std_schedule.levels(a._route_iter))


def test_an_old_checkpoint_without_the_state_starts_at_stage_zero():
    a = _build()
    saved = a.save()
    saved.pop("xt_std_schedule", None)
    b = _build()
    b.load(saved, None, True)
    assert b.std_schedule.stage == -1


def test_the_adaptive_learning_rate_schedule_is_not_shadowed_by_the_std_schedule():
    """``self.schedule`` is PPO's learning-rate schedule string: the staged caps must not replace it, or the adaptive
    learning rate and its KL logs are off (Settle run: LR frozen at the resumed value, no ``Loss/moe/kl_all``)."""
    for kw in ({}, {"std_stages": ()}):
        alg = _build(**kw)
        assert alg.schedule == "adaptive"
    alg = _build()
    assert isinstance(alg.std_schedule, StdSchedule)
    lr0 = alg.learning_rate
    _rollout(alg, 1)
    out = alg.update()
    assert "moe/kl_all" in out
    assert alg.learning_rate != lr0 or [g["lr"] for g in alg.optimizer.param_groups] != [lr0] * len(alg.optimizer.param_groups)


def test_without_stages_it_is_moe_route_ppo():
    alg = _build(std_stages=())
    assert alg.std_schedule is None and alg.schedule == "adaptive"
    _rollout(alg)
    assert "moe/std_stage" not in alg.update()


def test_stages_replace_the_fixed_caps():
    with pytest.raises(ValueError, match="replaces"):
        _build(wheel_std_max=0.5)
    with pytest.raises(ValueError, match="project_std"):
        _build(project_std=False)


# ------------------------------------------------------------------ the task
def test_rl_cfg_stages_start_at_the_current_std_and_end_at_the_moe_line_caps():
    rl = load_rl_cfg(TASK)
    a = rl.algorithm
    assert a.class_name.endswith("moe_std_schedule_ppo:MoeStdSchedulePPO")
    assert a.project_std and a.wheel_std_max is None and a.leg_std_max is None
    first, last = a.std_stages[0], a.std_stages[-1]
    assert first[0] == 3200 and first[2] < 4.0 and first[3] < 1.0
    assert last[2:] == (0.5, 0.4, 0.002)
    for hi, lo in zip(a.std_stages, a.std_stages[1:]):  # caps and entropy only go down
        assert lo[2] < hi[2] and lo[3] < hi[3] and lo[4] < hi[4] and lo[0] > hi[0]
    ref = load_rl_cfg(LOWCAPS)
    for k in ("num_learning_epochs", "num_mini_batches", "gamma", "lam", "desired_kl", "route_v0", "tie_until_fast_share"):
        assert getattr(a, k) == getattr(ref.algorithm, k)
    assert rl.experiment_name == ref.experiment_name and rl.actor == ref.actor and rl.critic == ref.critic


def test_env_cfg_changes_against_the_low_caps_task():
    new, old = load_env_cfg(TASK), load_env_cfg(LOWCAPS)
    R, R0 = new.rewards, old.rewards
    assert (R["sprint_pitch"].weight, R0["sprint_pitch"].weight) == (-10.0, -20.0)
    assert (R["self_collision"].weight, R0["self_collision"].weight) == (-20.0, -1.0)
    assert (R["diagonal_swing"].weight, R["non_diagonal_lift"].weight) == (2.0, -2.0)
    xz = R["leg_pair_clearance_xz"]
    assert xz.weight == -2.0 and xz.params["pairs"] == ((0, 2), (1, 3)) and "leg_pair_clearance_xz" not in R0
    assert set(R) - set(R0) == {"leg_pair_clearance_xz", "zero_command_speed"}
    assert R["zero_command_speed"].weight == -2.0
    changed = {k for k in R0 if R[k].weight != R0[k].weight or R[k].params != R0[k].params}
    assert changed == {"sprint_pitch", "self_collision", "diagonal_swing", "non_diagonal_lift"}
    up = new.curriculum["speed_levels"].params
    assert (up["max_abs_err_up"], up["max_abs_err_up_frac"]) == (0.35, 0.10)
    assert up["max_abs_err_down"] == old.curriculum["speed_levels"].params["max_abs_err_down"]
    tw = new.commands["twist"]
    assert tw.ranges.lin_vel_y == (-1.2, 1.2) and tw.lateral_cap_by_row == (0.5, 1.2)
    assert new.curriculum["terrain_speed_caps"].params["promote_abs_err"] == 0.25
    play = load_env_cfg(TASK, play=True)
    assert play.commands["twist"].ranges.lin_vel_y == (-1.2, 1.2)


def test_zero_command_speed_penalises_creep_only_while_the_linear_command_is_zero():
    from types import SimpleNamespace as NS

    from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

    cmd = torch.tensor([[0.0, 0.0, 0.0], [0.0, 0.0, 0.8], [1.0, 0.0, 0.0], [0.05, 0.0, 0.05]])
    lin = torch.tensor([[0.10, 0.0, 0.0], [0.0, -0.10, 0.0], [3.0, 0.0, 0.0], [0.0, 0.0, 0.0]])
    ang = torch.tensor([[0.0, 0.0, 0.4], [0.0, 0.0, 0.8], [0.0, 0.0, 0.0], [0.0, 0.0, 2.0]])
    env = NS(
        command_manager=NS(get_command=lambda name: cmd),
        scene={"robot": NS(data=NS(root_link_lin_vel_b=lin, root_link_ang_vel_b=ang))},
    )
    r = xr.zero_command_speed(env)
    assert r.tolist() == pytest.approx([0.10 + 0.5 * 0.4, 0.10, 0.0, 0.5 * 1.0], abs=1e-6)  # last: yaw clamped at 1
    big = NS(
        command_manager=env.command_manager,
        scene={"robot": NS(data=NS(root_link_lin_vel_b=lin * 0 + 9.0, root_link_ang_vel_b=ang))},
    )
    assert float(xr.zero_command_speed(big)[0]) <= 1.0 + 0.5 * 1.0  # bounded
