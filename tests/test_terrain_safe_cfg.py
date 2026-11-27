"""Exp B1c "terrain, safe rows": the per-row fall limits of
row_speed_and_terrain_levels and the config's changes against B1b (no
simulator)."""

import dataclasses
from types import SimpleNamespace

import torch

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase2_env_cfg_split_vpies_terrain_relaxed import (
    dhav1w_phase2_split_vpies_terrain_relaxed_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase2_env_cfg_split_vpies_terrain_safe import (
    dhav1w_phase2_split_vpies_terrain_safe_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.split_vpies_terrain_relaxed_rl_cfg import (
    dhav1w_split_vpies_terrain_relaxed_ppo_runner_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.split_vpies_terrain_safe_rl_cfg import (
    dhav1w_split_vpies_terrain_safe_ppo_runner_cfg,
)
from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import row_speed_and_terrain_levels

NAMES = ["flat", "uneven"]
_ROWS = {"uneven": (3.0, 6.0)}
_PARAMS = dict(target=7.0, column_fracs={"flat": 6.5 / 7.0}, start_cap_by_column={"flat": 5.0},
               min_cap_by_column={"flat": 5.0}, fall_terms=("fell_over",), promote_ratio=0.6,
               demote_ratio=0.3, row_min_band_steps=0, row_promote_err=float("inf"))
_LIMITS = dict(row_max_fall_up=0.05, row_fall_down=0.15, row_fall_min_episodes=20)


class _Terrain:
    def __init__(self, n, level, nrow=6):
        self.cfg = SimpleNamespace(terrain_generator=SimpleNamespace(sub_terrains={k: None for k in NAMES}))
        self.terrain_types = torch.ones(n, dtype=torch.long)  # all on uneven
        self.terrain_levels = torch.full((n,), level, dtype=torch.long)
        self.terrain_origins = torch.zeros(nrow, len(NAMES), 3)
        self.env_origins = torch.zeros(n, 3)

    def update_env_origins(self, env_ids, up, down):
        lv = self.terrain_levels[env_ids] + up.long() - down.long()
        self.terrain_levels[env_ids] = lv.clamp(0, self.terrain_origins.shape[0] - 1)


def _env(n, level, fell, ratio=1.0):
    z = torch.zeros(n)
    metrics = {"expected_net_dx": torch.full((n,), 10.0), "expected_net_dy": z.clone(), "band_x_cnt": z.clone(),
               "band_x_mag": z.clone(), "band_x_err": z.clone(), "band_x_seen": z.clone()}
    term = SimpleNamespace(metrics=metrics, column_cap_x=None, column_x_reverse=1.0,
                           cfg=SimpleNamespace(ranges=SimpleNamespace(lin_vel_x=(-1.0, 1.0))))
    pos = torch.zeros(n, 3)
    pos[:, 0] = 10.0 * ratio
    robot = SimpleNamespace(data=SimpleNamespace(root_link_pos_w=pos))
    terrain = _Terrain(n, level)
    falls = torch.tensor(fell, dtype=torch.bool)

    class _Scene(SimpleNamespace):
        def __getitem__(self, k):
            return {"robot": robot}[k]

    return SimpleNamespace(scene=_Scene(terrain=terrain, env_origins=torch.zeros(n, 3)),
                           command_manager=SimpleNamespace(get_term=lambda name: term),
                           termination_manager=SimpleNamespace(active_terms=["fell_over"], get_term=lambda nm: falls),
                           common_step_counter=10_000, max_episode_length=400, device="cpu", num_envs=n)


def _call(env, **limits):
    n = env.num_envs
    return row_speed_and_terrain_levels(env, torch.arange(n), "twist", _ROWS, **_PARAMS, **limits)


def test_without_limits_survivors_promote():
    env = _env(20, level=2, fell=[1] * 6 + [0] * 14)  # 30 % falls on row 2
    _call(env)
    lv = env.scene.terrain.terrain_levels
    assert int((lv == 3).sum()) == 14 and int((lv == 1).sum()) == 6


def test_risky_row_walks_everyone_down():
    env = _env(20, level=2, fell=[1] * 6 + [0] * 14)  # 30 % > 15 %
    _call(env, **_LIMITS)
    assert env.scene.terrain.terrain_levels.tolist() == [1] * 20
    assert abs(env._xt_speed_rowfall_frac[1][2] - 0.3) < 1e-9


def test_middle_band_holds():
    env = _env(20, level=2, fell=[1] * 2 + [0] * 18)  # 10 %: above 5 %, under 15 %
    _call(env, **_LIMITS)
    lv = env.scene.terrain.terrain_levels
    assert int((lv == 2).sum()) == 18 and int((lv == 1).sum()) == 2  # survivors hold, fallers drop


def test_safe_row_promotes_unless_next_row_risky():
    env = _env(20, level=2, fell=[0] * 20)
    env._xt_speed_rowfall_win = [[[0.0, 0.0] for _ in range(6)] for _ in NAMES]
    env._xt_speed_rowfall_frac = [[float("nan")] * 6 for _ in NAMES]
    env._xt_speed_rowfall_frac[1][3] = 0.2  # row 3 known risky
    _call(env, **_LIMITS)
    assert env.scene.terrain.terrain_levels.tolist() == [2] * 20  # no move into row 3
    env2 = _env(20, level=2, fell=[0] * 20)  # row 3 unmeasured: counts as safe
    _call(env2, **_LIMITS)
    assert env2.scene.terrain.terrain_levels.tolist() == [3] * 20


def test_window_needs_min_episodes():
    env = _env(10, level=2, fell=[1] * 5 + [0] * 5)  # 10 episodes < 20: no fraction yet
    _call(env, **_LIMITS)
    assert env._xt_speed_rowfall_frac[1][2] != env._xt_speed_rowfall_frac[1][2]  # still NaN
    assert int((env.scene.terrain.terrain_levels == 3).sum()) == 5  # plain survival rule meanwhile


def test_config_only_adds_limits():
    a, b = dhav1w_phase2_split_vpies_terrain_relaxed_env_cfg(), dhav1w_phase2_split_vpies_terrain_safe_env_cfg()
    for part in ("observations", "actions", "terminations", "events", "rewards", "commands"):
        assert repr(getattr(a, part)) == repr(getattr(b, part)), part
    assert repr(a.scene.terrain.terrain_generator) == repr(b.scene.terrain.terrain_generator)
    pa, pb = a.curriculum["speed_terrain_levels"].params, b.curriculum["speed_terrain_levels"].params
    assert {k for k in pb if repr(pa.get(k)) != repr(pb[k])} == {"row_max_fall_up", "row_fall_down", "row_fall_min_episodes"}
    assert pb["row_max_fall_up"] == 0.05 and pb["row_fall_down"] == 0.15
    dhav1w_phase2_split_vpies_terrain_safe_env_cfg(play=True)


def test_rl_cfg_is_b1b_with_its_own_experiment():
    da = dataclasses.asdict(dhav1w_split_vpies_terrain_relaxed_ppo_runner_cfg())
    db = dataclasses.asdict(dhav1w_split_vpies_terrain_safe_ppo_runner_cfg())
    assert db.pop("experiment_name") == "mjlab/dhav1w_split_vpies_terrain_safe"
    da.pop("experiment_name")
    assert da == db
