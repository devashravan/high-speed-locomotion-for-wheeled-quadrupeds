"""Exp B3 "terrain, clean": rough_zone, the zone-aware wrappers
(tracking_relaxed_zone, rough_zone_only) and the config's changes against B2
(no simulator)."""

import dataclasses
from types import SimpleNamespace

import torch

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase2_env_cfg_split_vpies_terrain_clean import (
    dhav1w_phase2_split_vpies_terrain_clean_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase2_env_cfg_split_vpies_terrain_relaxed import _RELAXED_TRACKING
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase2_env_cfg_split_vpies_terrain_smooth import (
    _TERRAIN_EXTRA,
    dhav1w_phase2_split_vpies_terrain_smooth_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.split_vpies_terrain_clean_rl_cfg import (
    dhav1w_split_vpies_terrain_clean_ppo_runner_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.split_vpies_terrain_smooth_rl_cfg import (
    dhav1w_split_vpies_terrain_smooth_ppo_runner_cfg,
)
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

# column -> sub-terrain cfg (only max_radius is read)
SUBS = {
    "flat": SimpleNamespace(),
    "uneven": SimpleNamespace(),  # no max_radius: rough over the whole tile
    "potholes": SimpleNamespace(max_radius=12.5),
    "blocks": SimpleNamespace(max_radius=12.0),
    "hurdles": SimpleNamespace(max_radius=30.0),
}


def _env(types, xy, wz=0.0):
    n = len(types)
    origins = torch.tensor([[100.0, 200.0, 0.0]] * n)
    pos = origins.clone()
    pos[:, :2] += torch.tensor(xy, dtype=torch.float32)
    robot = SimpleNamespace(data=SimpleNamespace(root_link_pos_w=pos))
    terrain = SimpleNamespace(cfg=SimpleNamespace(terrain_generator=SimpleNamespace(sub_terrains=SUBS)),
                              terrain_types=torch.tensor(types))

    class _Scene(SimpleNamespace):
        def __getitem__(self, k):
            return {"robot": robot}[k]

    c = torch.tensor([[6.0, 0.0, wz]] * n)
    return SimpleNamespace(scene=_Scene(terrain=terrain, env_origins=origins), num_envs=n, device="cpu",
                           command_manager=SimpleNamespace(get_command=lambda name: c))


FLAT, UNEVEN, POT, BLOCKS, HURDLES = range(5)


def test_rough_zone():
    types = [FLAT, UNEVEN, UNEVEN, BLOCKS, BLOCKS, BLOCKS, POT, POT, HURDLES, HURDLES]
    xy = [(0, 0), (0, 0), (45, -40), (12.9, 0), (0, -13.1), (20, 20), (13.4, 1), (-13.6, 0), (30.9, 5), (5, -31.2)]
    out = xr.rough_zone(_env(types, xy), margin=1.0)
    assert out.tolist() == [False, True, True, True, False, False, True, False, True, False]


def test_tracking_relaxed_zone():
    one = lambda env: torch.ones(env.num_envs)  # noqa: E731
    types, xy = [FLAT, UNEVEN, BLOCKS, BLOCKS], [(0, 0), (40, 0), (5, 5), (30, 0)]
    out = xr.tracking_relaxed_zone(_env(types, xy), one, relax_terrain_scale=0.3, relax_yaw_threshold=0.2)
    assert torch.allclose(out, torch.tensor([1.0, 0.3, 0.3, 1.0]))  # deck at full pay
    # a 0.3 rad/s turn: halved where not already lower (min, not product)
    out = xr.tracking_relaxed_zone(_env(types, xy, wz=0.3), one, relax_terrain_scale=0.3, relax_yaw_threshold=0.2)
    assert torch.allclose(out, torch.tensor([0.5, 0.3, 0.3, 0.5]))
    out = xr.tracking_relaxed_zone(_env(types, xy, wz=0.3), one, relax_terrain_scale=0.3, relax_yaw_threshold=0.5)
    assert torch.allclose(out, torch.tensor([1.0, 0.3, 0.3, 1.0]))


def test_rough_zone_only():
    types, xy = [FLAT, UNEVEN, HURDLES, HURDLES], [(0, 0), (0, 0), (10, 10), (40, 0)]
    out = xr.rough_zone_only(_env(types, xy), lambda env, k: torch.full((env.num_envs,), k), k=4.0)
    assert out.tolist() == [0.0, 4.0, 4.0, 0.0]


def test_zone_matches_built_terrain_fields():
    gen = dhav1w_phase2_split_vpies_terrain_clean_env_cfg().scene.terrain.terrain_generator
    subs = gen.sub_terrains
    assert list(subs) == ["flat", "uneven", "potholes", "blocks", "hurdles"]
    assert getattr(subs["flat"], "max_radius", None) is None
    assert getattr(subs["uneven"], "max_radius", None) is None
    assert (subs["potholes"].max_radius, subs["blocks"].max_radius, subs["hurdles"].max_radius) == (12.5, 12.0, 30.0)


def test_config_changes_against_b2():
    a, b = dhav1w_phase2_split_vpies_terrain_smooth_env_cfg(), dhav1w_phase2_split_vpies_terrain_clean_env_cfg()
    for part in ("observations", "actions", "terminations", "events", "commands"):
        assert repr(getattr(a, part)) == repr(getattr(b, part)), part
    assert repr(a.scene.terrain.terrain_generator) == repr(b.scene.terrain.terrain_generator)
    assert set(a.rewards) == set(b.rewards)
    extra = {n for n, _, _ in _TERRAIN_EXTRA}
    changed = {n for n in a.rewards if repr(a.rewards[n]) != repr(b.rewards[n])}
    assert changed == set(_RELAXED_TRACKING) | extra
    for n in _RELAXED_TRACKING:
        ta, tb = a.rewards[n], b.rewards[n]
        assert ta.func is xr.tracking_relaxed and tb.func is xr.tracking_relaxed_zone
        assert tb.weight == ta.weight
        pa, pb = dict(ta.params), dict(tb.params)
        assert pb.pop("relax_zone_margin") == 1.0
        assert pb.pop("relax_yaw_threshold") == 0.2 and pa.pop("relax_yaw_threshold") == 0.5
        assert pa == pb and pb["relax_terrain_scale"] == 0.3
    for n in extra:
        ta, tb = a.rewards[n], b.rewards[n]
        assert ta.func is xr.terrain_only and tb.func is xr.rough_zone_only and tb.weight == ta.weight
        pa, pb = dict(ta.params), dict(tb.params)
        assert pb.pop("zone_func") is pa.pop("terrain_func")
        assert pb.pop("zone_free_columns") == pa.pop("terrain_free_columns") == ("flat",)
        assert pb.pop("zone_margin") == 1.0
        assert pa == pb
    pa, pb = a.curriculum["speed_terrain_levels"].params, b.curriculum["speed_terrain_levels"].params
    assert {k for k in pb if repr(pa.get(k)) != repr(pb[k])} == {"start_level_by_column"}
    assert pb["start_level_by_column"] == {"uneven": 0, "potholes": 0, "blocks": 0, "hurdles": 0}
    assert pb["start_cap_by_column"] == {"flat": 6.0}
    play = dhav1w_phase2_split_vpies_terrain_clean_env_cfg(play=True)
    assert play.rewards["track_lin_vel_x"].func is xr.tracking_relaxed_zone


def test_rl_cfg_is_b2_with_its_own_experiment():
    da = dataclasses.asdict(dhav1w_split_vpies_terrain_smooth_ppo_runner_cfg())
    db = dataclasses.asdict(dhav1w_split_vpies_terrain_clean_ppo_runner_cfg())
    assert db.pop("experiment_name") == "mjlab/dhav1w_split_vpies_terrain_clean"
    da.pop("experiment_name")
    assert da == db
