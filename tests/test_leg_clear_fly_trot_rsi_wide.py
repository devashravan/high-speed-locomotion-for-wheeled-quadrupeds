"""SprintTrotStrideLegClearFlyTrotRsiWide (H12, H30Phase) and SprintTrotRefScratchH30Phase:
task diffs, the row fade, the tied MoE experts and the privileged critic terms (CPU, no
simulator).

    pytest tests/test_leg_clear_fly_trot_rsi_wide.py -q
"""

from __future__ import annotations

import copy
import dataclasses
from types import SimpleNamespace

import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

from test_moe_route import _build, _rollout
from test_sprint import _norm
from xterra_loco.mjlab.tasks.velocity import mdp
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import moe_ref_scratch_h30_phase_rl_cfg as scratch_rl
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import sprint_trot_ref_scratch_h30_phase_env_cfg as scratch
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import sprint_trot_stride_leg_clear_fly_trot_rsi_wide_h12_env_cfg as wide
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import sprint_trot_stride_leg_clear_fly_trot_rsi_wide_h30_phase_env_cfg as wide30
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import to_rsi_reference_wide as ref
from xterra_loco.mjlab.tasks.velocity.mdp import observations as xo
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

P = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrot"
IMIT = P + "RsiImitH12BlendXml-Dhav1w-Phase1"
IMIT30 = P + "RsiImitH30PhaseBlendXml-Dhav1w-Phase1"
WIDE = P + "RsiWideH12BlendXml-Dhav1w-Phase1"
WIDE30 = P + "RsiWideH30PhaseBlendXml-Dhav1w-Phase1"
SCRATCH = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstSprintTrotRefScratchH30PhaseBlendXml-Dhav1w-Phase1"


# ------------------------------------------------------------------ task diffs
def test_wide_changes_only_rsi_and_rewards():
    env, par = load_env_cfg(WIDE), load_env_cfg(IMIT)
    for k in ("observations", "actions", "terminations", "events", "scene", "sim", "curriculum"):
        assert _norm(getattr(env, k)) == _norm(getattr(par, k)), k
    assert set(env.commands) == set(par.commands)
    for k in set(par.commands) - {"rsi"}:
        assert _norm(env.commands[k]) == _norm(par.commands[k]), k
    assert _norm(load_rl_cfg(WIDE)) == _norm(load_rl_cfg(IMIT))
    assert load_runner_cls(WIDE) is load_runner_cls(IMIT)
    rsi = env.commands["rsi"]
    assert rsi.reference_module == ref.__name__ and rsi.prob == wide.RSI_PROB and rsi.v_range == wide.RSI_V
    assert rsi.terrain_names == wide.RSI_TERRAINS and rsi.respect_terrain_caps
    assert (rsi.roll_frac, rsi.roll_v_range, rsi.roll_terrain_names) == (wide.ROLL_FRAC, wide.ROLL_V, ("flat",))
    assert (rsi.lag_frac, rsi.lag_dv, rsi.lag_v_max) == (wide.LAG_FRAC, wide.LAG_DV, 7.5)
    assert load_env_cfg(WIDE, play=True).commands["rsi"].prob == 0.0
    assert set(env.rewards) == set(par.rewards)
    changed = set(wide.REF_TERMS) | set(wide.FLIGHT_GATED)
    for name in set(par.rewards) - changed:
        assert _norm(env.rewards[name]) == _norm(par.rewards[name]), name
    for name, (k0, k1) in wide.FLIGHT_GATED.items():
        assert (env.rewards[name].params[k0], env.rewards[name].params[k1]) == wide.REF_V, name
    for name in wide.REF_TERMS:
        p = env.rewards[name].params
        assert (p["v0"], p["v1"]) == wide.REF_V, name
    jr = env.rewards["sprint_joint_ref"]
    assert jr.func is mdp.row_faded and jr.params["_inner"].endswith(".sprint_joint_ref_to")
    assert jr.params["_fade"] == wide.ROW_FADE and jr.params["joint_ref"] == ref.JOINT_REF
    assert jr.params["v_grid"] == ref.V_GRID and jr.weight == par.rewards["sprint_joint_ref"].weight
    assert env.rewards["sprint_trunk_ref"].func is mdp.sprint_trunk_ref_to  # flat only: not faded
    assert env.rewards["sprint_trunk_ref"].params["base_ref"] == ref.BASE


def test_wide30_is_wide_plus_the_phase_history():
    env, par, imit30 = load_env_cfg(WIDE30), load_env_cfg(WIDE), load_env_cfg(IMIT30)
    for k in ("actions", "terminations", "events", "scene", "sim", "curriculum", "commands", "rewards"):
        assert _norm(getattr(env, k)) == _norm(getattr(par, k)), k
    assert env.observations["actor"].history_length == 30
    assert set(env.observations) == set(imit30.observations)
    assert env.observations["phase_target"].terms["gait_phase"].params["tau_max"] == wide30.PHASE_TAU_MAX
    assert max(max(r) for r in ref.PERIOD) < wide30.PHASE_TAU_MAX
    assert _norm(load_rl_cfg(WIDE30)) == _norm(load_rl_cfg(IMIT30))
    assert load_runner_cls(WIDE30) is load_runner_cls(IMIT30)


def test_scratch_adds_only_the_privileged_critic_and_its_rl_settings():
    env, par = load_env_cfg(SCRATCH), load_env_cfg(WIDE30)
    for k in ("actions", "terminations", "events", "scene", "sim", "curriculum", "commands", "rewards"):
        assert _norm(getattr(env, k)) == _norm(getattr(par, k)), k
    for g in set(par.observations) - {"critic"}:
        assert _norm(env.observations[g]) == _norm(par.observations[g]), g
    ct, pt = env.observations["critic"].terms, par.observations["critic"].terms
    assert list(ct) == list(pt) + list(scratch.CRITIC_PRIVILEGED)
    assert ct["wheel_friction"].params["asset_cfg"].geom_names == scratch.WHEEL_GEOMS
    rl, prl = load_rl_cfg(SCRATCH), load_rl_cfg(WIDE30)
    assert rl.critic.obs_normalization and not prl.critic.obs_normalization
    assert not rl.actor.obs_normalization
    assert rl.algorithm.tie_until_fast_share == scratch_rl.TIE_UNTIL_FAST_SHARE
    assert prl.algorithm.tie_until_fast_share is None
    assert (rl.max_iterations, rl.experiment_name) == (scratch_rl.MAX_ITERATIONS, scratch_rl.EXPERIMENT_NAME)
    assert (rl.save_interval, prl.save_interval) == (scratch_rl.SAVE_INTERVAL, 100)
    a, b = dataclasses.asdict(rl), dataclasses.asdict(prl)
    for d in (a, b):
        d.pop("max_iterations"), d.pop("experiment_name"), d.pop("save_interval")
        d["critic"].pop("obs_normalization"), d["algorithm"].pop("tie_until_fast_share")
    assert _norm(a) == _norm(b)


# ------------------------------------------------------------------ row fade
def _terrain_env(types, levels, rows=20, cols=("flat", "random_rough", "obstacles")):
    gen = SimpleNamespace(curriculum=True, num_rows=rows, sub_terrains={c: None for c in cols})
    terrain = SimpleNamespace(terrain_types=torch.tensor(types), terrain_levels=torch.tensor(levels))
    return SimpleNamespace(
        num_envs=len(types), device="cpu", scene=SimpleNamespace(terrain=terrain),
        cfg=SimpleNamespace(scene=SimpleNamespace(terrain=SimpleNamespace(terrain_generator=gen))),
    )


def test_row_fade_scale():
    env = _terrain_env([0, 0, 1, 1, 1, 2], [19, 0, 0, 19, 10, 19])
    s = xr.row_fade_scale(env, {"random_rough": 1.0, "obstacles": 0.5})
    torch.testing.assert_close(s, torch.tensor([1.0, 1.0, 1.0, 0.0, 1.0 - 10 / 19, 0.5]))
    assert torch.equal(xr.row_fade_scale(env, {}), torch.ones(6))
    with pytest.raises(ValueError):
        xr.row_fade_scale(env, {"uneven": 1.0})
    env.cfg.scene.terrain.terrain_generator.curriculum = False  # play: no column meaning
    assert torch.equal(xr.row_fade_scale(env, {"random_rough": 1.0}), torch.ones(6))


def test_row_faded_wraps_the_inner_term():
    env = _terrain_env([0, 1], [19, 19])
    inner = "test_leg_clear_fly_trot_rsi_wide._inner_term"
    out = xr.row_faded(env, inner, {"random_rough": 1.0}, k=3.0)
    torch.testing.assert_close(out, torch.tensor([3.0, 0.0]))


def _inner_term(env, k: float) -> torch.Tensor:
    return torch.full((env.num_envs,), k)


# ------------------------------------------------------------------ tied experts
def _identical(alg) -> bool:
    e0, e1 = alg._raw_actor.mlp.experts
    return all(torch.equal(a, b) for a, b in zip(e0.parameters(), e1.parameters()))


def test_tied_experts_stay_copies_until_the_fast_share_then_untie():
    # _o() spreads the true speed over 0-6 m/s: ~60% of the batch is above 3.6 m/s
    a = _build(seed=3, tie_until_fast_share=0.99)  # never reached: stays tied
    assert not _identical(a)
    _rollout(a, seed=4)
    out = a.update()
    assert a._tied and out["moe/tied"] == 1.0 and _identical(a)
    for p in a._raw_actor.mlp.experts[1].parameters():
        assert p not in a.optimizer.state  # the copy's Adam moments are dropped
    assert a.save()["moe_route_state"] == {"iter": 1, "tied": True}

    b = _build(seed=3, tie_until_fast_share=0.01)  # reached at once: untied, no copy
    _rollout(b, seed=4)
    out = b.update()
    assert not b._tied and out["moe/tied"] == 0.0 and not _identical(b)
    saved = copy.deepcopy(b.save())
    c = _build(seed=5, tie_until_fast_share=0.01)
    c.load(saved, None, True)
    assert not c._tied  # untying is for good, also across a resume


def test_tie_off_keeps_the_old_route_state():
    a = _build(seed=3)
    _rollout(a, seed=4)
    out = a.update()
    assert "moe/tied" not in out and a.save()["moe_route_state"] == {"iter": 1}
    with pytest.raises(ValueError):
        _build(seed=3, tie_until_fast_share=0.01, upcycle_from=None)


# ------------------------------------------------------------------ privileged critic terms
def test_wheel_friction_and_external_wrench_terms():
    fr = torch.tensor([[[0.3, 0.0, 0.0], [0.9, 0, 0], [1.2, 0, 0], [0.5, 0, 0], [0.7, 0, 0]]] * 2)
    xfrc = torch.zeros(2, 3, 6)
    xfrc[0, 1] = torch.tensor([300.0, 0.0, 0.0, 0.0, 0.0, 1.5])
    yaw90 = torch.tensor([0.7071068, 0.0, 0.0, 0.7071068])  # wxyz, +90 deg about z
    quat = torch.stack([yaw90, torch.tensor([1.0, 0.0, 0.0, 0.0])])[:, None]  # [B, 1 body, 4]
    robot = SimpleNamespace(
        indexing=SimpleNamespace(geom_ids=torch.tensor([1, 2, 3, 4]), body_ids=torch.tensor([1])),
        body_names=["base"], data=SimpleNamespace(body_link_quat_w=quat),
    )
    env = SimpleNamespace(scene={"robot": robot},
                          sim=SimpleNamespace(model=SimpleNamespace(geom_friction=fr), data=SimpleNamespace(xfrc_applied=xfrc)))
    cfg = SimpleNamespace(name="robot", geom_ids=slice(None), body_names=("base",))
    torch.testing.assert_close(xo.wheel_friction_privileged(env, cfg), torch.tensor([[0.9, 1.2, 0.5, 0.7]] * 2))
    w = xo.base_external_wrench_privileged(env, cfg)
    # a world +x push on a trunk yawed +90 deg is a push to its right (-y body)
    torch.testing.assert_close(w[0], torch.tensor([0.0, -1.0, 0.0, 0.0, 0.0, 1.0]), atol=1e-5, rtol=0)
    assert torch.equal(w[1], torch.zeros(6))


# ------------------------------------------------------------------ RefScratchExplore
EXPLORE = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstSprintTrotRefScratchExploreH30PhaseBlendXml-Dhav1w-Phase1"


def test_explore_adds_the_cost_curriculum_lin_tracking_and_phase1_exploration():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import moe_ref_scratch_explore_h30_phase_rl_cfg as erl
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import sprint_trot_ref_scratch_explore_h30_phase_env_cfg as ex
    from xterra_loco.mjlab.tasks.velocity.mdp import curriculums

    env, par = load_env_cfg(EXPLORE), load_env_cfg(SCRATCH)
    for k in ("observations", "actions", "terminations", "events", "scene", "sim", "commands"):
        assert _norm(getattr(env, k)) == _norm(getattr(par, k)), k
    assert set(env.rewards) == set(par.rewards) | {"track_lin_vel_x_lin"}
    for n in par.rewards:
        assert _norm(env.rewards[n]) == _norm(par.rewards[n]), n
    lin = env.rewards["track_lin_vel_x_lin"]
    assert lin.func is xr.track_lin_vel_x_lin and lin.weight == ex.LIN_TRACK_WEIGHT
    assert lin.params["scale"] >= env.curriculum["speed_levels"].params["x_max"]
    assert list(env.curriculum) == list(par.curriculum) + ["cost_weights"]
    cw = env.curriculum["cost_weights"]
    assert cw.func is curriculums.cost_weight_curriculum and cw.params["exclude"] == ("fall_penalty",)
    assert not load_env_cfg(EXPLORE, play=True).curriculum
    rl, prl = load_rl_cfg(EXPLORE), load_rl_cfg(SCRATCH)
    assert rl.algorithm.entropy_coef == erl.ENTROPY_COEF and prl.algorithm.entropy_coef == 0.002
    assert (rl.algorithm.wheel_std_max, rl.algorithm.leg_std_max) == (None, None)
    assert rl.actor.distribution_cfg["std_range"] == erl.STD_RANGE and prl.actor.distribution_cfg["std_range"] == (1e-6, 0.5)
    a, b = dataclasses.asdict(rl), dataclasses.asdict(prl)
    for d in (a, b):
        for k in ("entropy_coef", "wheel_std_max", "leg_std_max"):
            d["algorithm"].pop(k)
        d["actor"]["distribution_cfg"].pop("std_range")
    assert _norm(a) == _norm(b)
    assert load_runner_cls(EXPLORE) is load_runner_cls(SCRATCH)


def test_cost_weight_curriculum_schedule():
    from xterra_loco.mjlab.tasks.velocity.mdp import curriculums

    cfgs = {"track": SimpleNamespace(weight=1.0), "fall_penalty": SimpleNamespace(weight=-200.0),
            "slip": SimpleNamespace(weight=-0.05), "bias": SimpleNamespace(weight=-3.0)}
    rm = SimpleNamespace(active_terms=list(cfgs), get_term_cfg=lambda n: cfgs[n])
    env = SimpleNamespace(reward_manager=rm, common_step_counter=0)
    out = curriculums.cost_weight_curriculum(env, None)
    assert out["cost_scale"].item() == pytest.approx(0.3)
    assert (cfgs["slip"].weight, cfgs["bias"].weight) == pytest.approx((-0.015, -0.9))
    assert (cfgs["track"].weight, cfgs["fall_penalty"].weight) == (1.0, -200.0)
    env.common_step_counter = 24 * 1000
    k = curriculums.cost_weight_curriculum(env, None)["cost_scale"].item()
    assert k == pytest.approx(0.3 ** (0.997 ** 1000)) and 0.93 < k < 0.95
    assert cfgs["bias"].weight == pytest.approx(-3.0 * k)  # from the stored base, not compounded
    env.common_step_counter = 24 * 2000
    assert curriculums.cost_weight_curriculum(env, None)["cost_scale"].item() > 0.99


CAPPED = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstSprintTrotRefScratchExploreCappedH30PhaseBlendXml-Dhav1w-Phase1"


def test_capped_changes_only_the_noise_caps_and_entropy():
    from xterra_loco.mjlab.tasks.velocity.config.dhav1w import moe_ref_scratch_explore_capped_h30_phase_rl_cfg as crl

    assert _norm(load_env_cfg(CAPPED)) == _norm(load_env_cfg(EXPLORE))
    rl, prl = load_rl_cfg(CAPPED), load_rl_cfg(EXPLORE)
    assert (rl.algorithm.wheel_std_max, rl.algorithm.leg_std_max) == (crl.WHEEL_STD_MAX, crl.LEG_STD_MAX)
    assert rl.algorithm.entropy_coef == crl.ENTROPY_COEF and rl.algorithm.project_std
    a, b = dataclasses.asdict(rl), dataclasses.asdict(prl)
    for d in (a, b):
        for k in ("entropy_coef", "wheel_std_max", "leg_std_max"):
            d["algorithm"].pop(k)
    assert _norm(a) == _norm(b)  # same experiment, network and everything else: --resume works
    assert load_runner_cls(CAPPED) is load_runner_cls(EXPLORE)
