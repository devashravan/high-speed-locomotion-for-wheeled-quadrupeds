"""SprintTrotStrideLegClearFlyTrotRsiWideRowCapsH12Phase: RsiWide with the
gait-phase estimator's target and one speed cap per terrain row band
(sprint_trot_stride_leg_clear_fly_trot_rsi_wide_row_caps_h12_phase_env_cfg.py,
mdp.curriculums.terrain_band_speed_caps_from_tracking)."""

from __future__ import annotations

import dataclasses
import math
from types import SimpleNamespace

import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.envs import ManagerBasedRlEnv
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

from xterra_loco.mjlab.tasks.velocity.config.dhav1w import (
    sprint_trot_stride_leg_clear_fly_trot_rsi_wide_row_caps_h12_phase_env_cfg as rowcaps,
)
from mjlab.envs import mdp as mjlab_mdp

from xterra_loco.mjlab.tasks.velocity import mdp as xmdp
from xterra_loco.mjlab.tasks.velocity.mdp import curriculums
from xterra_loco.mjlab.tasks.velocity.mdp import observations as xobs
from xterra_loco.mjlab.tasks.velocity.mdp.commands import XTerraVelocityCommand

WIDE = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiWideH12BlendXml-Dhav1w-Phase1"
H12_PHASE = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiImitH12PhaseBlendXml-Dhav1w-Phase1"
ROWCAPS = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiWideRowCapsH12PhaseBlendXml-Dhav1w-Phase1"
COLUMNS = ("flat", "random_rough", "obstacles", "blocks", "drop", "uneven")
BLOCKS = COLUMNS.index("blocks")


# ------------------------------------------------------------------ config
def test_rowcaps_changes_only_the_phase_target_and_the_cap_curriculum():
    new, base = load_env_cfg(ROWCAPS), load_env_cfg(WIDE)
    assert set(new.observations) - set(base.observations) == {"phase_target"}
    for g in ("critic", "estimator_target"):
        assert dataclasses.asdict(new.observations[g]) == dataclasses.asdict(base.observations[g]), g
    # the actor's layout is RsiWide's; only its command term reads the over-askable command
    a, ba = new.observations["actor"], base.observations["actor"]
    assert list(a.terms) == list(ba.terms) and a.history_length == ba.history_length
    for name, t in a.terms.items():
        bt = ba.terms[name]
        assert (t.params, t.scale, t.clip, t.noise) == (bt.params, bt.scale, bt.clip, bt.noise), name
        if name != "command":
            assert t.func is bt.func, name
    assert a.terms["command"].func is xobs.generated_commands
    assert a.terms["command"].func.__name__ == ba.terms["command"].func.__name__  # deploy.yaml unchanged
    assert new.observations["critic"].terms["command"].func is mjlab_mdp.generated_commands
    assert new.commands["twist"].terrain_cap_overask_frac == rowcaps.OVERASK_FRAC
    assert load_env_cfg(ROWCAPS, play=True).commands["twist"].terrain_cap_overask_frac == 0.0
    assert new.observations["actor"].history_length == 12
    assert new.observations["phase_target"].terms["gait_phase"].params["tau_max"] == rowcaps.PHASE_TAU_MAX
    assert new.rewards.keys() == base.rewards.keys()
    for name in new.rewards:
        assert new.rewards[name].weight == base.rewards[name].weight, name
    assert new.events.keys() == base.events.keys() and new.actions.keys() == base.actions.keys()

    col = base.curriculum["terrain_speed_caps"]
    band = new.curriculum["terrain_band_speed_caps"]
    assert "terrain_speed_caps" not in new.curriculum
    assert band.func is curriculums.terrain_band_speed_caps_from_tracking
    assert band.params == {**col.params, "row_edges": rowcaps.ROW_EDGES}
    assert set(new.curriculum) - {"terrain_band_speed_caps"} == set(base.curriculum) - {"terrain_speed_caps"}

    tw, btw = new.commands["twist"], base.commands["twist"]
    assert tw.terrain_cap_row_edges == rowcaps.ROW_EDGES
    assert tw.terrain_band_speed_caps == {n: (s,) * 4 for n, (s, _c) in col.params["caps"].items()}
    assert tw.terrain_speed_caps == {} and set(btw.terrain_speed_caps) == set(col.params["caps"])


def test_rowcaps_uses_the_h12_phase_network():
    new, ref = load_rl_cfg(ROWCAPS), load_rl_cfg(H12_PHASE)
    assert dataclasses.asdict(new) == dataclasses.asdict(ref)


def test_play_cfg_has_no_cap_curriculum():
    play = load_env_cfg(ROWCAPS, play=True)
    assert not play.curriculum
    assert play.observations["actor"].history_length == 12


# ------------------------------------------------------------------ band curriculum
def _band_env(n, levels):
    gen = SimpleNamespace(sub_terrains={k: None for k in COLUMNS}, curriculum=True)
    terrain = SimpleNamespace(cfg=SimpleNamespace(terrain_generator=gen),
                              terrain_types=torch.full((n,), BLOCKS))
    z = lambda: torch.zeros(n)  # noqa: E731
    cfg = SimpleNamespace(terrain_cap_row_edges=rowcaps.ROW_EDGES, terrain_band_speed_caps={})
    twist = SimpleNamespace(
        metrics={"tcap_err": z(), "tcap_mag": z(), "tcap_cnt": z()},
        is_sprint_env=torch.zeros(n, dtype=torch.bool),
        episode_terrain_level=torch.as_tensor(levels, dtype=torch.long),
        cfg=cfg, _band_table="cached",
    )
    twist.terrain_band = lambda lv: XTerraVelocityCommand.terrain_band(twist, lv)
    env = SimpleNamespace(
        command_manager=SimpleNamespace(get_term=lambda name: twist),
        termination_manager=SimpleNamespace(terminated=torch.zeros(n, dtype=torch.bool)),
        common_step_counter=10_000, scene=SimpleNamespace(terrain=terrain),
    )
    return env, twist


def _params(**override):
    return {**load_env_cfg(ROWCAPS).curriculum["terrain_band_speed_caps"].params, **override}


def _window(env, twist, rel_err, cap=3.0, **override):
    """Every env finishes an in-band episode on blocks with ``rel_err[i]``."""
    n = twist.metrics["tcap_cnt"].numel()
    twist.metrics["tcap_cnt"][:] = 200.0
    twist.metrics["tcap_mag"][:] = 200.0 * cap
    twist.metrics["tcap_err"][:] = 200.0 * cap * torch.as_tensor(rel_err, dtype=torch.float)
    return curriculums.terrain_band_speed_caps_from_tracking(env, torch.arange(n), **_params(**override))


def _caps(env):
    return [st["cap"] for st in env._xt_speed_tcap_band["blocks"]]


def test_each_band_is_judged_on_its_own_episodes():
    # 200 episodes on rows 0-4 tracking well, 200 on rows 15-19 tracking badly
    levels = [2] * 200 + [17] * 200
    env, twist = _band_env(400, levels)
    out = _window(env, twist, rel_err=[0.05] * 200 + [0.5] * 200)
    assert _caps(env) == pytest.approx([3.25, 3.0, 3.0, 2.75])
    assert twist.cfg.terrain_band_speed_caps["blocks"] == pytest.approx((3.25, 3.0, 3.0, 2.75))
    assert twist._band_table is None
    assert float(out["rel_err/blocks/r0-4"]) == pytest.approx(0.05)
    assert float(out["rel_err/blocks/r15+"]) == pytest.approx(0.5)
    assert math.isnan(float(out["rel_err/blocks/r5-9"]))  # no episodes there: not judged
    assert float(out["cap/random_rough/r10-14"]) == pytest.approx(4.5)


def test_a_band_is_credited_with_the_row_its_episode_ran_on():
    env, twist = _band_env(200, [9] * 200)  # ran on row 9 (band 1) ...
    env.scene.terrain.terrain_levels = torch.full((200,), 10)  # ... just promoted to row 10
    _window(env, twist, rel_err=[0.05] * 200)
    assert _caps(env) == pytest.approx([3.0, 3.0, 3.0, 3.0])  # band 1 would rise, but band 0 caps it
    out = _window(env, twist, rel_err=[0.05] * 200)
    assert float(out["rel_err/blocks/r5-9"]) == pytest.approx(0.05)
    assert math.isnan(float(out["rel_err/blocks/r10-14"]))


def test_a_harder_band_is_never_faster_than_the_easier_one():
    env, twist = _band_env(400, [2] * 200 + [12] * 200)
    _window(env, twist, rel_err=[0.5] * 200 + [0.05] * 200)  # easy rows fail, hard rows pass
    assert _caps(env) == pytest.approx([2.75, 2.75, 2.75, 2.75])


def test_a_per_column_checkpoint_seeds_every_band_once():
    env, twist = _band_env(200, [2] * 200)
    env.common_step_counter = 0  # the first reset, before the checkpoint is restored
    curriculums.terrain_band_speed_caps_from_tracking(env, torch.arange(200), **_params())
    assert _caps(env) == pytest.approx([3.0] * 4)
    env._xt_speed_tcap = {"blocks": {**curriculums._fresh_tcap_state(3.5)},
                          "uneven": {**curriculums._fresh_tcap_state(9.0)}}  # restored from model_43200
    out = curriculums.terrain_band_speed_caps_from_tracking(env, torch.arange(200), **_params())
    assert _caps(env) == pytest.approx([3.5] * 4)
    assert [st["cap"] for st in env._xt_speed_tcap_band["uneven"]] == pytest.approx([5.5] * 4)  # its ceiling
    assert [st["cap"] for st in env._xt_speed_tcap_band["drop"]] == pytest.approx([3.0] * 4)
    assert not hasattr(env, "_xt_speed_tcap")
    assert float(out["cap/blocks/r15+"]) == pytest.approx(3.5)


def test_row_edges_must_match_the_command():
    env, twist = _band_env(10, [0] * 10)
    with pytest.raises(ValueError, match="row_edges"):
        _window(env, twist, rel_err=[0.1] * 10, row_edges=(10,))


# ------------------------------------------------------------------ real env
N = 12


def test_env_caps_commands_and_reference_starts_per_row_band():
    cfg = load_env_cfg(ROWCAPS)
    cfg.scene.num_envs = N
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    try:
        tw = env.command_manager.get_term("twist")
        rsi = env.command_manager.get_term("rsi")
        terrain = env.scene.terrain
        names = list(cfg.scene.terrain.terrain_generator.sub_terrains)
        ids = torch.arange(N)
        terrain.terrain_types[:] = names.index("uneven")
        terrain.terrain_levels[:] = torch.tensor([0, 3, 5, 9, 10, 14, 15, 19, 0, 7, 12, 18])
        tw.cfg.terrain_band_speed_caps = {**tw.cfg.terrain_band_speed_caps, "uneven": (5.0, 4.0, 3.0, 2.0)}
        tw._band_table = None
        expect = torch.tensor([5.0, 5.0, 4.0, 4.0, 3.0, 3.0, 2.0, 2.0, 5.0, 4.0, 3.0, 2.0])
        assert torch.equal(tw.terrain_band(terrain.terrain_levels), torch.tensor([0, 0, 1, 1, 2, 2, 3, 3, 0, 1, 2, 3]))
        assert torch.allclose(tw.terrain_speed_cap(ids), expect)
        tw.vel_command_b[:, :2] = torch.tensor([7.0, 0.0])
        tw._apply_terrain_speed_caps(ids)
        assert torch.allclose(torch.linalg.norm(tw.vel_command_b[:, :2], dim=1), expect)
        tw.cfg.ranges.lin_vel_x = (-1.0, 7.5)
        rsi.cfg.respect_terrain_caps = True
        assert torch.allclose(rsi._v_hi(ids), torch.minimum(expect, torch.tensor(rsi.cfg.v_range[1])))
        env.reset()  # the command reset records the row each episode runs on
        assert torch.equal(tw.episode_terrain_level, terrain.terrain_levels.long())
    finally:
        env.close()


# ------------------------------------------------------------------ resume
def test_an_rsi_imit_checkpoint_resumes_onto_rowcaps(tmp_path):
    from test_phase_head import RSI_IMIT, _runner

    from xterra_loco.mjlab.rl.history_widen import checkpoint_has_phase

    r12 = _runner(RSI_IMIT, tmp_path / "base")
    r12.current_learning_iteration = 43200
    uenv = r12.env.unwrapped
    uenv._xt_speed_tcap["uneven"]["cap"] = 5.0  # as model_43200 left it
    uenv._xt_speed_tcap["blocks"]["cap"] = 3.25
    path = tmp_path / "base" / "model_43200.pt"
    r12.save(str(path))
    obs = r12.env.get_observations()
    with torch.no_grad():
        a12 = r12.alg.get_policy().as_jit()(obs["actor"])
    r12.env.close()

    rp = _runner(ROWCAPS, tmp_path / "rowcaps")
    rp.load(str(path))  # a --resume: same history, phase head added
    assert rp.current_learning_iteration == 43200
    with torch.no_grad():
        assert torch.allclose(rp.alg.get_policy().as_jit()(obs["actor"]), a12, atol=1e-5)
    env = rp.env.unwrapped
    env.episode_length_buf[:] = env.max_episode_length  # end every episode: the band curriculum
    rp.learn(num_learning_iterations=1)  # seeds from the column caps at the next reset
    assert not hasattr(env, "_xt_speed_tcap")
    assert [st["cap"] for st in env._xt_speed_tcap_band["uneven"]] == pytest.approx([5.0] * 4)
    assert [st["cap"] for st in env._xt_speed_tcap_band["blocks"]] == pytest.approx([3.25] * 4)
    assert env.command_manager.get_term("twist").cfg.terrain_band_speed_caps["uneven"] == pytest.approx((5.0,) * 4)
    rp.save(str(tmp_path / "rowcaps" / "model_43201.pt"))
    ckpt = torch.load(tmp_path / "rowcaps" / "model_43201.pt", map_location="cpu", weights_only=False)
    assert checkpoint_has_phase(ckpt["actor_state_dict"])
    assert "_xt_speed_tcap_band" in ckpt["xt_curriculum"] and "_xt_speed_tcap" not in ckpt["xt_curriculum"]
    rp.env.close()


def test_mdp_namespace_keeps_mjlabs_generated_commands():
    assert xmdp.generated_commands is mjlab_mdp.generated_commands
    assert xobs.generated_commands is not mjlab_mdp.generated_commands


def test_overask_shows_the_uncut_command_and_scores_the_cut_one():
    cfg = load_env_cfg(ROWCAPS)
    cfg.scene.num_envs = N
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    try:
        tw = env.command_manager.get_term("twist")
        terrain = env.scene.terrain
        names = list(cfg.scene.terrain.terrain_generator.sub_terrains)
        ids = torch.arange(N)
        terrain.terrain_types[:] = names.index("blocks")
        terrain.terrain_levels[:] = 0
        tw.cfg.terrain_band_speed_caps = {**tw.cfg.terrain_band_speed_caps, "blocks": (3.0, 3.0, 3.0, 3.0)}
        tw._band_table = None
        tw.cfg.ranges.lin_vel_x = (-1.0, 6.0)
        tw.cfg.terrain_cap_overask_frac = 1.0
        tw.vel_command_b[:] = torch.tensor([5.0, 0.0, 0.2])
        tw.vel_command_b[0] = torch.tensor([2.0, 0.0, 0.0])  # under the cap: not cut, not over-asked
        tw.vel_command_b[1] = torch.tensor([8.0, 0.0, 0.0])  # above the fleet cap: shown at most 6
        tw._apply_terrain_speed_caps(ids)
        cut = torch.linalg.norm(tw.command[:, :2], dim=1)
        shown = torch.linalg.norm(tw.observed_command[:, :2], dim=1)
        assert torch.allclose(cut, torch.tensor([2.0] + [3.0] * (N - 1)))
        assert torch.allclose(shown, torch.tensor([2.0, 6.0] + [5.0] * (N - 2)))
        assert torch.equal(tw.observed_command[:, 2], tw.command[:, 2])
        obs = xobs.generated_commands(env, "twist")
        assert torch.equal(obs, tw.observed_command)
        assert torch.equal(mjlab_mdp.generated_commands(env, "twist"), tw.command)  # what the critic reads
        tw.cfg.terrain_cap_overask_frac = 0.0
        assert torch.equal(xobs.generated_commands(env, "twist"), tw.command)
    finally:
        env.close()
