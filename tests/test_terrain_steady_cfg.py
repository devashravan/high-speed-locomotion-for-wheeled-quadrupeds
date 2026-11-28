"""Exp B3g "terrain, steady": stability_gated and the config's changes
against B3c (no simulator)."""

import dataclasses
import math
from types import SimpleNamespace

import torch

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase2_env_cfg_split_vpies_terrain_relaxed import _RELAXED_TRACKING
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase2_env_cfg_split_vpies_terrain_steady import (
    dhav1w_phase2_split_vpies_terrain_steady_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase2_env_cfg_split_vpies_terrain_yaw import (
    dhav1w_phase2_split_vpies_terrain_yaw_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.split_vpies_terrain_steady_rl_cfg import (
    dhav1w_split_vpies_terrain_steady_ppo_runner_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.split_vpies_terrain_yaw_rl_cfg import (
    dhav1w_split_vpies_terrain_yaw_ppo_runner_cfg,
)
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

SUBS = {"flat": SimpleNamespace(), "uneven": SimpleNamespace(), "blocks": SimpleNamespace(max_radius=12.0)}
FLAT, UNEVEN, BLOCKS = range(3)


def _env(types, tilt_deg, rate, xy=None, cmd=(6.0, 0.0, 0.0)):
    n = len(types)
    t = torch.deg2rad(torch.tensor(tilt_deg, dtype=torch.float32))
    grav = torch.stack([torch.sin(t), torch.zeros(n), -torch.cos(t)], dim=1)
    origins = torch.zeros(n, 3)
    pos = origins.clone()
    if xy is not None:
        pos[:, :2] = torch.tensor(xy, dtype=torch.float32)
    data = SimpleNamespace(projected_gravity_b=grav, root_link_pos_w=pos,
                           root_link_ang_vel_b=torch.tensor([[r, 0.0, 0.0] for r in rate]))
    robot = SimpleNamespace(data=data)
    terrain = SimpleNamespace(cfg=SimpleNamespace(terrain_generator=SimpleNamespace(sub_terrains=SUBS)),
                              terrain_types=torch.tensor(types))

    class _Scene(SimpleNamespace):
        def __getitem__(self, k):
            return {"robot": robot}[k]

    c = torch.tensor([list(cmd)] * n)
    return SimpleNamespace(scene=_Scene(terrain=terrain, env_origins=origins), num_envs=n, device="cpu",
                           command_manager=SimpleNamespace(get_command=lambda name: c))


KW = {"stab_tilt_free_deg": 10.0, "stab_tilt_sigma_deg": 15.0, "stab_rate_free": 1.0, "stab_rate_sigma": 2.0,
      "stab_floor": 0.3}


def test_stability_gated_values():
    one = lambda env: torch.ones(env.num_envs)  # noqa: E731
    types = [UNEVEN, UNEVEN, UNEVEN, UNEVEN, UNEVEN, FLAT]
    tilt = [5.0, 25.0, 5.0, 25.0, 60.0, 60.0]
    rate = [0.5, 0.5, 3.0, 3.0, 0.5, 5.0]
    out = xr.stability_gated(_env(types, tilt, rate), one, **KW)
    # calm; tilt 15 deg over; rate 2 rad/s over; both (exp(-2) = 0.135 -> floor); far over -> floor; flat free
    exp = [1.0, math.exp(-1.0), math.exp(-1.0), 0.3, 0.3, 1.0]
    assert torch.allclose(out, torch.tensor(exp), atol=1e-5)


def test_stability_gated_flat_deck_of_obstacle_tile_is_free():
    one = lambda env: torch.ones(env.num_envs)  # noqa: E731
    out = xr.stability_gated(_env([BLOCKS, BLOCKS], [40.0, 40.0], [4.0, 4.0], xy=[(5.0, 0.0), (30.0, 0.0)]), one, **KW)
    assert out[0] == 0.3 and out[1] == 1.0


def test_nested_in_tracking_relaxed_turn():
    term = lambda env, k: torch.full((env.num_envs,), k)  # noqa: E731
    env = _env([UNEVEN, FLAT], [25.0, 25.0], [0.5, 0.5])
    out = xr.tracking_relaxed_turn(env, xr.stability_gated, relax_terrain_scale=0.3, relax_turn_accel_free=2.0,
                                   relax_turn_floor=0.25, stab_func=term, k=2.0, **KW)
    assert torch.allclose(out, torch.tensor([2.0 * 0.3 * math.exp(-1.0), 2.0]))


def test_config_changes_against_b3c():
    a, b = dhav1w_phase2_split_vpies_terrain_yaw_env_cfg(), dhav1w_phase2_split_vpies_terrain_steady_env_cfg()
    for part in ("observations", "actions", "terminations", "events", "commands"):
        assert repr(getattr(a, part)) == repr(getattr(b, part)), part
    assert repr(a.scene.terrain.terrain_generator) == repr(b.scene.terrain.terrain_generator)
    assert b.terminations["self_collision"].params["force_threshold"] == 10.0
    assert set(a.rewards) == set(b.rewards)
    changed = {n for n in a.rewards if repr(a.rewards[n]) != repr(b.rewards[n])}
    assert changed == set(_RELAXED_TRACKING) | {"self_collision"}
    sa, sb = a.rewards["self_collision"], b.rewards["self_collision"]
    assert sa.weight == -1.0 and sb.weight == -2.0 and sa.func is sb.func
    assert sa.params["force_threshold"] == 10.0 and sb.params == {**sa.params, "force_threshold": 1.0}
    for n in _RELAXED_TRACKING:
        ra, rb = a.rewards[n], b.rewards[n]
        assert ra.func is rb.func is xr.tracking_relaxed_turn and ra.weight == rb.weight
        pa, pb = dict(ra.params), dict(rb.params)
        assert pb.pop("relax_func") is xr.stability_gated and pb.pop("stab_func") is pa.pop("relax_func")
        stab = {k: pb.pop(k) for k in list(pb) if k.startswith("stab_")}
        assert stab == {"stab_free_columns": ("flat",), "stab_zone_margin": 1.0, **KW}
        assert pa == pb
    # yaw setup untouched
    for n in ("track_ang_vel_z", "track_ang_vel_z_lin", "track_ang_vel_z_fast", "track_bias_yaw"):
        assert repr(a.rewards[n]) == repr(b.rewards[n])
    pa, pb = a.curriculum["speed_terrain_levels"].params, b.curriculum["speed_terrain_levels"].params
    assert {k for k in pb if repr(pa.get(k)) != repr(pb[k])} == {"min_cap_by_column"}
    assert pa["min_cap_by_column"] == {"flat": 5.5} and pb["min_cap_by_column"] == {"flat": 6.0}
    assert pb["start_cap_by_column"] == {"flat": 6.0}
    assert pb["start_level_by_column"] == {"uneven": 13, "potholes": 6, "blocks": 8, "hurdles": 4}
    assert set(a.curriculum) == set(b.curriculum)
    play = dhav1w_phase2_split_vpies_terrain_steady_env_cfg(play=True)
    assert play.rewards["self_collision"].params["force_threshold"] == 1.0


def test_rl_cfg_is_b3c_with_its_own_experiment():
    da = dataclasses.asdict(dhav1w_split_vpies_terrain_yaw_ppo_runner_cfg())
    db = dataclasses.asdict(dhav1w_split_vpies_terrain_steady_ppo_runner_cfg())
    assert db.pop("experiment_name") == "mjlab/dhav1w_split_vpies_terrain_steady"
    da.pop("experiment_name")
    assert da == db and db["max_iterations"] == 150 and db["save_interval"] == 50
