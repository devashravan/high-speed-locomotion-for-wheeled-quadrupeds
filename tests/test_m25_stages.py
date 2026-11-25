"""Stage M.25 (ClearStackWheel base, Gap, Speed, GapSpeed, GapSpeedRobust): terrains, config deltas against
Clear, and the stack curriculum, its event hooks and the wheel / tracking terms on a live env.

    pytest tests/test_m25_stages.py -q
"""

from __future__ import annotations

from dataclasses import asdict

import mujoco
import numpy as np
import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from xterra_loco.mjlab.terrains import BoxBarRingsTerrainCfg, HfPerlinPotholeTerrainCfg

B = ("xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRef"
     "Lat15SpeedUnlockTile40PrivLat12AbsCaps")
S = "H12BlendXml-Dhav1w-Phase1"
CLEAR = B + "Clear" + S
BASE, GAP, SPEED, BOTH, ROBUST = (B + n + S for n in (
    "ClearStackWheel", "ClearStackWheelGap", "ClearStackWheelSpeed", "ClearStackWheelGapSpeed",
    "ClearStackWheelGapSpeedRobust"))
BASE_ADDED = {"wheel_command_excess", "wheel_speed_excess", "wheel_torque_at_speed",
              "track_lin_vel_x_overshoot", "track_lin_vel_x_shortfall"}
BARS_ADDED = {"leg_torque_soft_limit", "sprint_pitch", "track_ang_vel_z_barrier"}  # 'bars' joins 'blocks'


def _build(cfg, d, seed=0):
    spec = mujoco.MjSpec()
    spec.worldbody.add_body(name="terrain")
    out = cfg.function(d, spec, np.random.default_rng(seed))
    return spec, spec.compile(), out


# ---------------------------------------------------------------- terrains
@pytest.mark.parametrize("d", [0.0, 0.5, 1.0])
def test_bar_rings_heights_follow_difficulty_and_spawn_is_clear(d):
    cfg = BoxBarRingsTerrainCfg(proportion=1.0, size=(40.0, 40.0))
    spec, m, out = _build(cfg, d)
    h = 0.03 + d * (0.15 - 0.03)
    bars = spec.geoms[1:]
    assert len(bars) % 4 == 0 and len(bars) >= 16
    for g in bars:
        assert 0.7 * h - 1e-6 <= 2 * g.size[2] <= h + 1e-6
        # no bar inside the spawn square (half side 1.5 m)
        assert max(abs(g.pos[0] - 20.0) - g.size[0], abs(g.pos[1] - 20.0) - g.size[1]) >= 1.5 - 1e-6
        assert 0.5 - 1e-6 <= min(g.pos[0] - g.size[0], g.pos[1] - g.size[1])  # edge margin
    assert np.allclose(out.origin, (20.0, 20.0, 0.0))


def _hfield(d, seed=0):
    cfg = HfPerlinPotholeTerrainCfg(proportion=1.0, size=(40.0, 40.0), height_range=(0.02, 0.12), octaves=3,
                                    scale=13.333)
    _, m, out = _build(cfg, d, seed)
    z = m.hfield_data.reshape(m.hfield_nrow[0], m.hfield_ncol[0]) * m.hfield_size[0][2]
    return cfg, z, out


def test_potholes_absent_on_row_zero():
    _, z, _ = _hfield(0.0)
    assert z.max() <= 0.02 + 1e-6  # bumps only (2 cm at difficulty 0), no deck, no pit


def test_potholes_at_full_difficulty_match_the_sweep():
    cfg, z, out = _hfield(1.0)
    deck = 0.12
    inner = z[15:-15, 15:-15]  # off the 1.2 m edge ramp
    pits = inner < deck - 1e-6
    assert 0.10 <= pits.mean() <= 0.20  # the sweep's rows of pits cover ~0.12
    assert inner[pits].min() >= -1e-6 and inner[pits].max() <= deck * 0.5 + 1e-6  # 50-100 % of the deck deep
    c = slice(185, 215)  # spawn square (3 m, 0.1 m grid)
    assert (z[c, c] >= deck - 1e-6).all() and out.origin[2] == pytest.approx(z[c, c].max(), abs=1e-4)  # hfield data is float32
    assert z[0].max() <= 0.12 + 1e-6 and z[:, 0].max() <= 0.12 + 1e-6  # ramp: no deck step at the tile edge


# ---------------------------------------------------------------- configs
def _rdiff(a, b):
    added = set(b.rewards) - set(a.rewards)
    removed = set(a.rewards) - set(b.rewards)
    changed = {k for k in set(a.rewards) & set(b.rewards)
               if (a.rewards[k].func, a.rewards[k].weight, repr(a.rewards[k].params))
               != (b.rewards[k].func, b.rewards[k].weight, repr(b.rewards[k].params))}
    return added, removed, changed


def test_base_adds_only_its_terms_and_leaves_clear_alone():
    clear, base = load_env_cfg(CLEAR), load_env_cfg(BASE)
    added, removed, changed = _rdiff(clear, base)
    assert added == BASE_ADDED and not removed and changed == BARS_ADDED | {"directional_progress"}
    assert base.rewards["directional_progress"].params["cmd_cap_factor"] == 1.0
    gen = base.scene.terrain.terrain_generator
    assert list(gen.sub_terrains)[-1] == "bars" and isinstance(gen.sub_terrains["uneven"], HfPerlinPotholeTerrainCfg)
    assert sum(t.proportion for t in gen.sub_terrains.values()) == pytest.approx(1.0)
    # the registered Clear config did not change under the new stages
    cg = clear.scene.terrain.terrain_generator
    assert "bars" not in cg.sub_terrains and cg.sub_terrains["flat"].proportion == 0.3
    assert type(cg.sub_terrains["uneven"]).__name__ == "HfPerlinNoiseTerrainCfg"
    assert list(base.curriculum)[-1] == "stack_levels"
    assert base.curriculum["terrain_levels"].params["exclude_stack"] and base.curriculum["terrain_speed_caps"].params["exclude_stack"]
    assert base.curriculum["terrain_speed_caps"].params["caps"]["bars"] == (2.0, 5.5)
    assert base.events["payload"].params["stack"] and base.events["push_force"].params["stack"]
    assert base.events["actuator_latency"].params["stack_lag"] == (4, 5)
    for sec in ("terminations", "commands"):
        if sec == "commands":
            assert base.commands["twist"].terrain_speed_caps == {**clear.commands["twist"].terrain_speed_caps, "bars": 2.0}
        else:
            assert repr(getattr(clear, sec)) == repr(getattr(base, sec))
    for g in ("actor", "critic"):
        assert list(clear.observations[g].terms) == list(base.observations[g].terms)


def test_stage_deltas_against_the_base():
    base = load_env_cfg(BASE)
    a, r, c = _rdiff(base, load_env_cfg(GAP))
    assert a == {"wheel_pair_clearance"} and r == {"leg_pair_clearance_xz"} and not c
    a, r, c = _rdiff(base, load_env_cfg(SPEED))
    assert a == {"calf_envelope", "axis_zero_command"} and r == {"zero_command_speed"} and c == {"action_rate", "smoothness"}
    a, r, c = _rdiff(base, load_env_cfg(BOTH))
    assert a == {"calf_envelope", "axis_zero_command", "wheel_pair_clearance"}
    assert r == {"zero_command_speed", "leg_pair_clearance_xz"} and c == {"action_rate", "smoothness"}
    both, rob = load_env_cfg(BOTH), load_env_cfg(ROBUST)
    assert _rdiff(both, rob) == (set(), set(), set())
    assert rob.events["payload"].params["zero_frac"] == 0.10 and tuple(rob.events["push_force"].params["cooldown_s"]) == (3.0, 6.0)
    gap = load_env_cfg(GAP).rewards["wheel_pair_clearance"]
    assert gap.params["_gains"]["bars"] == 2.0 and "flat" not in gap.params["_gains"]
    for name in ("action_rate", "smoothness"):
        p = load_env_cfg(SPEED).rewards[name].params
        assert (p["_relax"], p["_relax2"], p["_v2"], p["_v3"]) == (0.5, 0.3, 5.0, 6.0)


@pytest.mark.parametrize("task", [BASE, GAP, SPEED, BOTH, ROBUST])
def test_play_configs_build_and_rl_cfg_is_clears(task):
    cfg = load_env_cfg(task, play=True)
    assert "bars" in cfg.scene.terrain.terrain_generator.sub_terrains and not cfg.curriculum
    assert asdict(load_rl_cfg(task)) == asdict(load_rl_cfg(CLEAR))


# ---------------------------------------------------------------- live env
@pytest.fixture(scope="module")
def env():
    from mjlab.envs import ManagerBasedRlEnv

    cfg = load_env_cfg(BOTH)
    cfg.scene.num_envs = 64
    e = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    e.reset()
    yield e
    e.close()


def test_stack_episodes_only_on_stack_columns_with_their_disturbances(env):
    from xterra_loco.mjlab.tasks.velocity.mdp.domain_randomization import payload_kg, terrain_column_mask

    s = env._xt_stack_scale
    ids = torch.arange(env.num_envs)
    on = terrain_column_mask(env, ids, ("bars", "uneven", "blocks", "obstacles"))
    assert bool(on.any()) and not bool((s > 0)[~on].any())
    stack = s > 0
    assert bool(stack.any()), "with 64 envs some stack episode is expected"
    assert torch.all((s[stack] >= 0.3 * 0.6 - 1e-6) & (s[stack] <= 0.3 + 1e-6))  # start level 0.3, draw [0.6, 1]
    assert torch.all(payload_kg(env)[stack] >= 10.0)  # always carries in a stack episode
    for act in [a for a in env.scene["robot"].actuators if a.has_delay]:
        lag = act._delay_buffer.current_lags
        assert torch.all((lag[stack] >= 4) & (lag[stack] <= 5))  # 20-25 ms in a stack episode
        assert torch.all(lag[~stack] <= 3)  # the parent's 0-15 ms elsewhere


def test_stack_level_moves_on_its_window(env):
    from xterra_loco.mjlab.tasks.velocity.mdp import curriculums as xc

    st = env._xt_stack
    lvl = st["level"]
    saved = env.common_step_counter
    env.common_step_counter = max(saved, 1)
    try:
        st.update(n=400.0, k=390.0)
        xc.stack_levels(env, torch.zeros(0, dtype=torch.long), terrains=("bars",))
        assert st["level"] == pytest.approx(lvl + 0.1) and st["n"] == 0.0
        st.update(n=400.0, k=100.0)
        xc.stack_levels(env, torch.zeros(0, dtype=torch.long), terrains=("bars",))
        assert st["level"] == pytest.approx(lvl)
        st.update(n=400.0, k=260.0)  # pass 0.65: between the bars, level stays
        xc.stack_levels(env, torch.zeros(0, dtype=torch.long), terrains=("bars",))
        assert st["level"] == pytest.approx(lvl)
    finally:
        env.common_step_counter = saved
        st["level"] = lvl


def test_wheel_and_tracking_terms_on_the_live_env(env):
    from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

    rm = env.reward_manager
    assert rm.get_term_cfg("wheel_command_excess").weight == 0.0  # ramp starts at 0
    act = torch.zeros(env.num_envs, env.action_manager.total_action_dim)
    act[:, [3, 7, 11, 15]] = 13.0  # wheel columns of the [3 leg, 1 wheel] x 4 layout
    env.step(act)
    p = rm.get_term_cfg("wheel_command_excess").params
    v = xr.wheel_command_excess(env, **p)
    assert torch.allclose(v, torch.full_like(v, (65.0 - 40.5) / 4.5), atol=1e-4)
    act[:, [3, 7, 11, 15]] = -8.0  # 40 rad/s backwards: under the limit
    env.step(act)
    assert torch.all(xr.wheel_command_excess(env, **p) == 0.0)
    for name in ("wheel_speed_excess", "wheel_torque_at_speed", "track_lin_vel_x_overshoot", "track_lin_vel_x_shortfall",
                 "calf_envelope", "axis_zero_command", "wheel_pair_clearance"):
        t = rm.get_term_cfg(name)
        out = t.func(env, **t.params)
        assert out.shape == (env.num_envs,) and torch.isfinite(out).all() and (out >= 0).all(), name
