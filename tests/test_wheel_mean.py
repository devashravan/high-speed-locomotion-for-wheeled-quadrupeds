"""MoeWheelMeanPPO (penalty on the wheel actor mean beyond the clip) and the
Tile40PrivLat12AbsCapsWheelMean task.

    pytest tests/test_wheel_mean.py -q
"""

from __future__ import annotations

import copy
from dataclasses import asdict
from pathlib import Path

import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

from test_moe_ppo import _FakeEnv
from test_moe_route import _o, _rollout
from test_std_schedule import _sched_cfg, WHEELS
from xterra_loco.mjlab.assets.dhav1w.dhav1w_constants import DHAV1W_WHEEL_ACTION_SCALE, DHAV1W_WHEEL_VEL_LIMIT
from xterra_loco.mjlab.rl.moe_wheel_mean_ppo import MoeWheelMeanPPO, wheel_mean_hinge

P = ("xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRef"
     "Lat15SpeedUnlockTile40PrivLat12AbsCaps")
SETTLE = P + "SettleScratchH12BlendXml-Dhav1w-Phase1"
TASK = P + "WheelMeanH12BlendXml-Dhav1w-Phase1"
CKPT = Path(__file__).resolve().parents[1] / "runs" / "lowcaps_cands" / "model_4400.pt"


def _build(**kw) -> MoeWheelMeanPPO:
    kw = {"wheel_mean_coef": 0.5, "wheel_mean_limit": 9.0, **kw}
    cfg = _sched_cfg(class_name="xterra_loco.mjlab.rl.moe_wheel_mean_ppo:MoeWheelMeanPPO", **kw)
    torch.manual_seed(0)
    return MoeWheelMeanPPO.construct_algorithm(_o(0), _FakeEnv(), copy.deepcopy(cfg), "cpu")


# ------------------------------------------------------------------ the term alone
def test_hinge_is_zero_inside_the_range_and_squared_beyond_it():
    mu = torch.zeros(3, 16)
    mu[0, 3], mu[1, 7], mu[2, 11] = 9.0, -9.0, 8.99  # inside or on the limit: no cost
    assert wheel_mean_hinge(mu, WHEELS, 9.0).abs().sum() == 0
    mu[0, 3], mu[1, 7] = 14.0, -11.0
    h = wheel_mean_hinge(mu, WHEELS, 9.0)
    assert h[0, 0] == pytest.approx(25.0) and h[1, 1] == pytest.approx(4.0)  # relu(|mu| - 9)^2, either sign
    assert h.shape == (3, 4)


def test_hinge_ignores_the_leg_columns():
    mu = torch.zeros(2, 16)
    mu[:, [0, 1, 2, 4, 5, 6]] = 50.0  # legs far outside +-9 mean nothing for the wheel term
    assert wheel_mean_hinge(mu, WHEELS, 9.0).sum() == 0


# ------------------------------------------------------------------ inside the algorithm
def test_wheel_means_are_pulled_into_the_range():
    alg = _build(schedule="fixed", learning_rate=1e-2, wheel_mean_coef=2.0)
    with torch.no_grad():  # wheel means ~12 units outside the range through every expert's output bias
        for m in alg._raw_actor.mlp.modules():
            if isinstance(m, torch.nn.Linear) and m.out_features == 16:
                m.bias[list(WHEELS)] += 12.0
    obs = _o(0)
    alg.actor(obs, stochastic_output=True)
    start = alg.actor.output_mean[:, list(WHEELS)].abs().mean().item()
    assert start > 9.0, "setup must put the wheel means outside the range"
    outs = []
    for k in range(30):
        _rollout(alg, k + 1)
        outs.append(alg.update())
    alg.actor(obs, stochastic_output=True)
    end = alg.actor.output_mean[:, list(WHEELS)].abs().mean().item()
    assert end < start - 1.0  # moved towards the range
    assert outs[0]["moe/wheel_mean_over_frac"] > 0.9 and outs[0]["moe/wheel_mean_excess"] > 0
    assert outs[-1]["moe/wheel_mean_excess"] < 0.7 * outs[0]["moe/wheel_mean_excess"]  # the excess falls
    legs = [i for i in range(16) if i not in WHEELS]
    assert alg.actor.output_mean[:, legs].abs().mean().item() < 50.0  # the legs were not dragged along


def test_zero_coefficient_adds_nothing_to_the_loss_but_still_logs():
    a, b = _build(), _build()
    b.wheel_mean_coef = 0.0
    a.wheel_mean_coef = 0.0
    sa = {k: v.clone() for k, v in a.actor.state_dict().items()}
    for alg in (a, b):
        torch.manual_seed(7)  # same sampled actions and minibatch order for both
        _rollout(alg, 1)
        out = alg.update()
    for k in ("moe/wheel_mean_abs", "moe/wheel_mean_over_frac", "moe/wheel_mean_excess",
              "moe/wheel_mean_loss", "moe/wheel_mean_grad_norm"):
        assert k in out
    # same seed, same rollout, coefficient 0: both runs end on identical weights
    for (k, x), y in zip(a.actor.state_dict().items(), b.actor.state_dict().values()):
        assert torch.equal(x, y), k
    assert any(not torch.equal(sa[k], v) for k, v in a.actor.state_dict().items())  # and it did train


def test_a_positive_coefficient_changes_the_update_only_when_a_mean_is_outside_the_range():
    inside, outside = _build(), _build()
    inside.wheel_mean_coef = 0.0
    with torch.no_grad():
        # shift the last layer of every expert so the wheel means are far outside +-9
        for m in outside._raw_actor.mlp.modules():
            if isinstance(m, torch.nn.Linear) and m.out_features == 16:
                m.bias[list(WHEELS)] += 30.0
    for alg in (inside, outside):
        _rollout(alg, 1)
    out_in, out_out = inside.update(), outside.update()
    assert out_out["moe/wheel_mean_excess"] > 5.0 and out_out["moe/wheel_mean_over_frac"] > 0.9
    assert out_in["moe/wheel_mean_excess"] < out_out["moe/wheel_mean_excess"]
    assert out_out["moe/wheel_mean_grad_norm"] > 0.0


def test_it_runs_with_the_mirror_loss_on_and_measures_the_unmirrored_pass():
    """The parent's mirror loss re-runs the actor on mirrored observations (replacing ``output_mean``); the
    penalty reads the mean before that, so its log is the PPO pass's own."""
    alg = _build()
    alg.symmetry_coef = 0.3
    from xterra_loco.mjlab.rl.velocity_estimator import mirror_maps
    oi, os_, ai, as_ = mirror_maps(alg._raw_actor.obs_dim)
    alg._m_obs_idx, alg._m_obs_sgn, alg._m_act_idx, alg._m_act_sgn = oi, os_, ai, as_
    with torch.no_grad():
        for m in alg._raw_actor.mlp.modules():
            if isinstance(m, torch.nn.Linear) and m.out_features == 16:
                m.bias[list(WHEELS)] += 30.0  # wheel means far out of range on the real pass
    _rollout(alg, 1)
    out = alg.update()
    assert "moe/sym_loss" in out and out["moe/wheel_mean_over_frac"] > 0.9


def test_the_coefficient_warms_up_from_zero_over_the_runs_own_updates():
    alg = _build(wheel_mean_coef=0.5, wheel_mean_warmup_iters=4)
    assert alg.wheel_mean_coef_now() == 0.0  # the first update takes no step on the term
    seen, grads = [], []
    for k in range(6):
        _rollout(alg, k + 1)
        out = alg.update()
        seen.append(out["moe/wheel_mean_coef"])
        grads.append(out["moe/wheel_mean_grad_norm"])
    assert seen == pytest.approx([0.0, 0.125, 0.25, 0.375, 0.5, 0.5])
    assert all(g >= 0 for g in grads) and alg.wheel_mean_coef_now() == pytest.approx(0.5)


def test_warm_up_counts_updates_of_this_run_not_the_checkpoints_update_count():
    a = _build(wheel_mean_coef=0.5, wheel_mean_warmup_iters=4)
    for k in range(5):
        _rollout(a, k + 1)
        a.update()
    saved = a.save()
    b = _build(wheel_mean_coef=0.5, wheel_mean_warmup_iters=4)
    b.load(saved, None, True)
    assert b._route_iter == a._route_iter > 4 and b.wheel_mean_coef_now() == 0.0  # a resume warms up again


def test_without_warm_up_the_full_coefficient_applies_at_once():
    alg = _build(wheel_mean_coef=0.5, wheel_mean_warmup_iters=0)
    assert alg.wheel_mean_coef_now() == 0.5


def test_bad_arguments_are_refused():
    with pytest.raises(ValueError):
        _build(wheel_mean_limit=0.0)
    with pytest.raises(ValueError):
        _build(wheel_mean_coef=-1.0)
    with pytest.raises(ValueError):
        _build(wheel_mean_warmup_iters=-1)
    with pytest.raises(ValueError):
        _build(wheel_action_ids=())


# ------------------------------------------------------------------ the task
def test_limit_is_the_wheel_clip_over_the_action_scale():
    a = load_rl_cfg(TASK).algorithm
    assert a.wheel_mean_limit == pytest.approx(DHAV1W_WHEEL_VEL_LIMIT / DHAV1W_WHEEL_ACTION_SCALE[".*_wheel_joint"])
    assert a.wheel_mean_limit == pytest.approx(9.0)
    assert 0.0 < a.wheel_mean_coef < 1.0 and a.wheel_mean_warmup_iters == 100


def test_rl_cfg_changes_only_the_algorithm_class_and_the_two_new_fields():
    new, old = asdict(load_rl_cfg(TASK)), asdict(load_rl_cfg(SETTLE))
    na, oa = new.pop("algorithm"), old.pop("algorithm")
    assert new == old  # actor, critic, obs groups, clip, steps, names
    assert na.pop("class_name").endswith("moe_wheel_mean_ppo:MoeWheelMeanPPO")
    assert oa.pop("class_name").endswith("moe_std_schedule_ppo:MoeStdSchedulePPO")
    assert {k for k in na if k not in oa} == {"wheel_mean_coef", "wheel_mean_limit", "wheel_mean_warmup_iters"}
    assert {k: v for k, v in na.items() if k in oa} == oa
    assert load_rl_cfg(TASK).clip_actions == 100.0  # deploy contract: raw action clip untouched


def test_env_is_the_settle_task_unchanged():
    a, b = load_env_cfg(SETTLE), load_env_cfg(TASK)
    assert list(a.rewards) == list(b.rewards) and list(a.terminations) == list(b.terminations)
    for k, t in a.rewards.items():
        assert (t.weight, t.func, dict(t.params)) == (b.rewards[k].weight, b.rewards[k].func, dict(b.rewards[k].params)), k
    for g in ("actor", "critic"):
        assert list(a.observations[g].terms) == list(b.observations[g].terms)
    assert asdict(a.commands["twist"]) == asdict(b.commands["twist"])
    assert a.scene.entities["robot"].articulation.actuators == b.scene.entities["robot"].articulation.actuators
    assert load_runner_cls(SETTLE) is load_runner_cls(TASK)
    assert load_env_cfg(TASK, play=True) is not None


def _runner(task, log_dir, n=4):
    env_cfg = load_env_cfg(task)
    env_cfg.scene.num_envs = n
    agent = load_rl_cfg(task)
    agent.num_steps_per_env = 4
    agent.logger = "tensorboard"
    env = RslRlVecEnvWrapper(ManagerBasedRlEnv(cfg=env_cfg, device="cpu"), clip_actions=agent.clip_actions)
    return load_runner_cls(task)(env, asdict(agent), str(log_dir), "cpu")


@pytest.mark.skipif(not CKPT.exists(), reason="model_4400.pt is not in runs/lowcaps_cands")
def test_model_4400_resumes_strictly_with_its_std_schedule_and_learning_rate(tmp_path, monkeypatch):
    monkeypatch.delenv("XTERRA_LR_OVERRIDE", raising=False)
    r = _runner(TASK, tmp_path)
    try:
        assert isinstance(r.alg, MoeWheelMeanPPO)
        r.load(str(CKPT))  # strict: same network as the Settle checkpoint
        assert r.alg.std_schedule.stage >= 0 and r.alg._route_iter > 3200  # the schedule carries on mid-ramp
        lr = r.alg.learning_rate
        assert [g["lr"] for g in r.alg.optimizer.param_groups] == pytest.approx([lr] * len(r.alg.optimizer.param_groups))
        print(f"\nresumed model_4400: update {r.alg._route_iter}, std stage {r.alg.std_schedule.stage}, lr {lr:.3g}")
    finally:
        r.env.close()


@pytest.mark.skipif(not CKPT.exists(), reason="model_4400.pt is not in runs/lowcaps_cands")
def test_learning_rate_override_survives_the_resume(tmp_path, monkeypatch):
    monkeypatch.setenv("XTERRA_LR_OVERRIDE", "1")
    r = _runner(TASK, tmp_path)
    try:
        r.alg.learning_rate = 1e-5
        for g in r.alg.optimizer.param_groups:
            g["lr"] = 1e-5
        r.load(str(CKPT))
        assert r.alg.learning_rate == pytest.approx(1e-5)
        assert [g["lr"] for g in r.alg.optimizer.param_groups] == pytest.approx([1e-5] * len(r.alg.optimizer.param_groups))
    finally:
        r.env.close()
