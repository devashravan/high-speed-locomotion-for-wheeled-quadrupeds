"""Exp B1b "terrain, relaxed": tracking_relaxed, start rows in the per-tile
curriculum, and the config's changes against B1 (no simulator)."""

import dataclasses
import math
from types import SimpleNamespace

import torch

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase2_env_cfg_split_vpies_terrain import (
    dhav1w_phase2_split_vpies_terrain_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase2_env_cfg_split_vpies_terrain_relaxed import (
    _RELAXED_TRACKING,
    dhav1w_phase2_split_vpies_terrain_relaxed_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.split_vpies_terrain_relaxed_rl_cfg import (
    dhav1w_split_vpies_terrain_relaxed_ppo_runner_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.split_vpies_terrain_rl_cfg import (
    dhav1w_split_vpies_terrain_ppo_runner_cfg,
)
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr
from xterra_loco.mjlab.tasks.velocity.mdp.curriculums import row_speed_and_terrain_levels

NAMES = ["flat", "uneven", "potholes"]
_ROWS = {"uneven": (3.0, 6.0), "potholes": (2.0, 5.0)}
_PARAMS = dict(target=7.0, column_fracs={"flat": 6.5 / 7.0}, start_cap_by_column={"flat": 5.0},
               min_cap_by_column={"flat": 5.0}, fall_terms=("fell_over",))


class _Terrain:
    def __init__(self, types, levels, nrow=4):
        self.cfg = SimpleNamespace(terrain_generator=SimpleNamespace(sub_terrains={n: None for n in NAMES}))
        self.terrain_types = torch.tensor(types)
        self.terrain_levels = torch.tensor(levels)
        self.terrain_origins = torch.zeros(nrow, len(NAMES), 3)
        self.env_origins = torch.zeros(len(types), 3)

    def update_env_origins(self, env_ids, up, down):
        lv = self.terrain_levels[env_ids] + up.long() - down.long()
        self.terrain_levels[env_ids] = lv.clamp(0, self.terrain_origins.shape[0] - 1)


def _curr_env(types, levels, step=0):
    n = len(types)
    z = torch.zeros(n)
    metrics = {"expected_net_dx": torch.full((n,), 10.0), "expected_net_dy": z.clone(), "band_x_cnt": z.clone(),
               "band_x_mag": z.clone(), "band_x_err": z.clone(), "band_x_seen": z.clone()}
    term = SimpleNamespace(metrics=metrics, column_cap_x=None, column_x_reverse=1.0,
                           cfg=SimpleNamespace(ranges=SimpleNamespace(lin_vel_x=(-1.0, 1.0))))
    robot = SimpleNamespace(data=SimpleNamespace(root_link_pos_w=torch.zeros(n, 3)))
    terrain = _Terrain(types, levels)

    class _Scene(SimpleNamespace):
        def __getitem__(self, k):
            return {"robot": robot}[k]

    tm = SimpleNamespace(active_terms=["fell_over"], get_term=lambda name: torch.zeros(n, dtype=torch.bool))
    return SimpleNamespace(scene=_Scene(terrain=terrain, env_origins=torch.zeros(n, 3)),
                           command_manager=SimpleNamespace(get_term=lambda name: term), termination_manager=tm,
                           common_step_counter=step, max_episode_length=400, device="cpu", num_envs=n), term


# --------------------------------------------------------------------------- tracking_relaxed
def _relax_env(types, wz):
    terrain = _Terrain(types=types, levels=[0] * len(types))
    cmd = torch.tensor([[3.0, 0.0, w] for w in wz])
    return SimpleNamespace(scene=SimpleNamespace(terrain=terrain), num_envs=len(types), device="cpu",
                           command_manager=SimpleNamespace(get_command=lambda name: cmd))


def test_tracking_relaxed_scales():
    # flat straight | flat turning 0.6 | uneven straight | potholes turning | flat wz 0.4 (under threshold)
    env = _relax_env(types=[0, 0, 1, 2, 0], wz=[0.0, 0.6, 0.0, -0.8, 0.4])
    ones = lambda env, **k: torch.full((env.num_envs,), 2.0)
    out = xr.tracking_relaxed(env, ones)
    assert torch.allclose(out, torch.tensor([2.0, 1.0, 1.0, 1.0, 2.0]))  # min, not product


def test_tracking_relaxed_passes_params_and_keeps_sign():
    env = _relax_env(types=[1], wz=[0.0])
    neg = lambda env, scale: torch.tensor([-scale])
    assert torch.allclose(xr.tracking_relaxed(env, neg, scale=0.8), torch.tensor([-0.4]))


# --------------------------------------------------------------------------- start rows
def test_start_rows_once_then_free():
    env, _ = _curr_env(types=[0, 1, 1, 2], levels=[0, 0, 0, 0])
    starts = {"uneven": 2, "potholes": 9}  # 9 is past the 4-row grid: clipped to 3
    row_speed_and_terrain_levels(env, torch.arange(0), "twist", _ROWS, start_level_by_column=starts, **_PARAMS)
    assert env.scene.terrain.terrain_levels.tolist() == [0, 2, 2, 3]
    env.scene.terrain.terrain_levels[:] = torch.tensor([0, 1, 1, 1])  # rows move on later
    row_speed_and_terrain_levels(env, torch.arange(0), "twist", _ROWS, start_level_by_column=starts, **_PARAMS)
    assert env.scene.terrain.terrain_levels.tolist() == [0, 1, 1, 1]  # not re-applied


# --------------------------------------------------------------------------- config against B1
def _cfgs(play=False):
    return dhav1w_phase2_split_vpies_terrain_env_cfg(play=play), dhav1w_phase2_split_vpies_terrain_relaxed_env_cfg(play=play)


def test_contract_and_rewards():
    a, b = _cfgs()
    for part in ("observations", "actions", "terminations", "events"):
        assert repr(getattr(a, part)) == repr(getattr(b, part)), part
    assert set(a.rewards) == set(b.rewards)
    changed = {n for n in a.rewards if repr(a.rewards[n]) != repr(b.rewards[n])}
    assert changed == set(_RELAXED_TRACKING)
    for n in _RELAXED_TRACKING:
        assert b.rewards[n].func is xr.tracking_relaxed and b.rewards[n].params["relax_func"] is a.rewards[n].func
        assert b.rewards[n].weight == a.rewards[n].weight
        assert b.rewards[n].params["relax_yaw_threshold"] == 0.5
    assert "track_ang_vel_z" not in _RELAXED_TRACKING  # yaw keeps full pay


def test_commands_curriculum_terrain():
    a, b = _cfgs()
    assert b.commands["twist"].max_turn_accel == 4.5
    p = b.curriculum["speed_terrain_levels"].params
    assert p["row_cap_by_column"] == {"uneven": (3.0, 6.4), "potholes": (4.5, 6.4),
                                      "blocks": (3.5, 6.4), "hurdles": (3.5, 6.4)}
    assert p["promote_ratio"] == 0.6 and p["demote_ratio"] == 0.3 and p["promote_ratio_by_column"] == {}
    assert p["row_min_band_steps"] == 0 and math.isinf(p["row_promote_err"])
    assert abs(p["target"] * p["column_fracs"]["flat"] - 6.4) < 1e-9
    assert p["start_cap_by_column"] == {"flat": 5.8} and p["min_cap_by_column"] == {"flat": 5.5}
    g = b.scene.terrain.terrain_generator.sub_terrains
    assert g["blocks"].height_range[1] == 0.10 and g["hurdles"].height_range[1] == 0.10
    assert g["hurdles"].max_radius == 30.0 and g["blocks"].max_radius == 12.0 and g["potholes"].max_radius == 12.5
    ga = a.scene.terrain.terrain_generator.sub_terrains
    assert repr(ga["flat"]) == repr(g["flat"]) and repr(ga["uneven"]) == repr(g["uneven"])


def test_play_cfg_builds():
    _, b = _cfgs(play=True)
    assert b.rewards["track_lin_vel_x"].func is xr.tracking_relaxed


def test_rl_cfg_only_std_cap():
    da = dataclasses.asdict(dhav1w_split_vpies_terrain_ppo_runner_cfg())
    db = dataclasses.asdict(dhav1w_split_vpies_terrain_relaxed_ppo_runner_cfg())
    assert db.pop("experiment_name") == "mjlab/dhav1w_split_vpies_terrain_relaxed"
    da.pop("experiment_name")
    assert db["actor"]["distribution_cfg"]["std_range"] == (1e-6, 0.4)
    for d in (da, db):
        d["actor"]["distribution_cfg"].pop("std_range")
        d["actor"]["distribution_cfg"].pop("init_std")
    assert da == db
