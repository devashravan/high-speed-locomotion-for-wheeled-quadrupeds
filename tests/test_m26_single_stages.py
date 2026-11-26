"""Stage M.26: the single-change stages of M.25 (Clear + one change each) against Clear and against the all-in
GapSpeed stage.

    pytest tests/test_m26_single_stages.py -q
"""

from __future__ import annotations

from dataclasses import asdict

import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg

B = ("xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRef"
     "Lat15SpeedUnlockTile40PrivLat12AbsCaps")
S = "H12BlendXml-Dhav1w-Phase1"


def T(name: str) -> str:
    return B + name + S


CLEAR, BOTH = T("Clear"), T("ClearStackWheelGapSpeed")
WHEEL = {"wheel_command_excess", "wheel_speed_band", "wheel_idle_spin", "wheel_torque_at_speed"}
TRACK = {"track_lin_vel_x_overshoot", "track_lin_vel_x_shortfall"}
BARRIER = {"wheel_pair_clearance", "wheel_calf_clearance"}
STRIDE = {"front_touchdown_reach", "swing_negative_work"}
BARS = {"leg_torque_soft_limit", "sprint_pitch", "track_ang_vel_z_barrier"}  # 'bars' joins 'blocks'

# stage -> (rewards added, removed, changed, curriculum terms added, terrain changed)
EXPECT = {
    "ClearJudgeTerrain": (set(), set(), BARS, set(), True),
    "ClearStack": (set(), set(), set(), {"stack_levels"}, False),
    "ClearWheel": (WHEEL, set(), set(), {"wheel_headroom_ramp"}, False),
    "ClearTrack": (TRACK, set(), {"directional_progress"}, set(), False),
    "ClearBarrier": (BARRIER, {"leg_pair_clearance_xz"}, set(), set(), False),
    "ClearStride": (STRIDE, set(), {"action_rate", "smoothness", "touchdown_rim_match", "stance_wheel_headroom"}, set(), False),
}


def _key(t):
    return (t.func, t.weight, repr(t.params))


def _diff(a, b):
    ra, rb = a.rewards, b.rewards
    return (set(rb) - set(ra), set(ra) - set(rb), {k for k in set(ra) & set(rb) if _key(ra[k]) != _key(rb[k])})


@pytest.mark.parametrize("stage", list(EXPECT))
def test_single_stage_changes_only_its_part(stage):
    clear, cfg = load_env_cfg(CLEAR), load_env_cfg(T(stage))
    added, removed, changed, curr, terrain = EXPECT[stage]
    assert _diff(clear, cfg) == (added, removed, changed)
    assert set(cfg.curriculum) - set(clear.curriculum) == curr and not set(clear.curriculum) - set(cfg.curriculum)
    tg, tc = cfg.scene.terrain.terrain_generator, clear.scene.terrain.terrain_generator
    assert (list(tg.sub_terrains) != list(tc.sub_terrains) or repr(tg) != repr(tc)) == terrain
    assert repr(clear.terminations) == repr(cfg.terminations)
    for g in ("actor", "critic"):
        assert list(clear.observations[g].terms) == list(cfg.observations[g].terms)
    assert asdict(load_rl_cfg(T(stage))) == asdict(load_rl_cfg(CLEAR))
    if stage != "ClearStack":  # only the stack stage touches the events
        assert repr(clear.events) == repr(cfg.events)
    load_env_cfg(T(stage), play=True)


def test_stack_alone_runs_on_clears_columns():
    cfg = load_env_cfg(T("ClearStack"))
    assert cfg.curriculum["stack_levels"].params["terrains"] == ("uneven", "blocks", "obstacles")
    assert list(cfg.curriculum)[-1] == "stack_levels"


def test_barrier_alone_gains_cover_clears_columns_only():
    g = load_env_cfg(T("ClearBarrier")).rewards["wheel_pair_clearance"].params["_gains"]
    assert set(g) == {"random_rough", "obstacles", "blocks", "drop", "uneven"} and set(g.values()) == {2.0}


def test_singles_add_up_to_the_all_in_stage():
    """The six single changes plus the straight-running term (axis_zero_command, Speed's only other piece) are
    exactly GapSpeed's reward set."""
    clear, both = load_env_cfg(CLEAR), load_env_cfg(BOTH)
    added = set().union(*(e[0] for e in EXPECT.values())) | {"axis_zero_command"}
    removed = set().union(*(e[1] for e in EXPECT.values())) | {"zero_command_speed"}
    assert set(both.rewards) == (set(clear.rewards) | added) - removed
    for stage, (a, _r, c, _cu, _t) in EXPECT.items():
        single = load_env_cfg(T(stage)).rewards
        for k in a | c:
            if k in BARRIER:  # GapSpeed's barriers carry the bars gain too
                assert single[k].params["_inner"] == both.rewards[k].params["_inner"]
                continue
            if k in BARS:
                continue
            assert _key(single[k]) == _key(both.rewards[k]), (stage, k)


@pytest.mark.parametrize("stage", ["ClearStack", "ClearBarrier"])
def test_live_env_builds_and_steps(stage):
    from mjlab.envs import ManagerBasedRlEnv

    from xterra_loco.mjlab.tasks.velocity.mdp.domain_randomization import terrain_column_mask

    cfg = load_env_cfg(T(stage))
    cfg.scene.num_envs = 32
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    try:
        env.reset()
        env.step(torch.zeros(env.num_envs, env.action_manager.total_action_dim))
        if stage == "ClearStack":
            s = env._xt_stack_scale
            on = terrain_column_mask(env, torch.arange(env.num_envs), ("uneven", "blocks", "obstacles"))
            assert not bool((s > 0)[~on].any())
        else:
            t = env.reward_manager.get_term_cfg("wheel_calf_clearance")
            out = t.func(env, **t.params)
            assert out.shape == (env.num_envs,) and torch.isfinite(out).all()
    finally:
        env.close()
