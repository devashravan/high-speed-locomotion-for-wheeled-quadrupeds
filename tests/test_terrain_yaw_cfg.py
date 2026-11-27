"""Exp B3c "terrain, yaw": turn_accel_scale, tracking_relaxed_turn,
track_ang_vel_z_at_speed and the config's changes against B3 (no simulator)."""

import dataclasses
import math
from types import SimpleNamespace

import torch

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase2_env_cfg_split_vpies_terrain_clean import (
    dhav1w_phase2_split_vpies_terrain_clean_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase2_env_cfg_split_vpies_terrain_relaxed import _RELAXED_TRACKING
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase2_env_cfg_split_vpies_terrain_yaw import (
    dhav1w_phase2_split_vpies_terrain_yaw_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.split_vpies_terrain_clean_rl_cfg import (
    dhav1w_split_vpies_terrain_clean_ppo_runner_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.split_vpies_terrain_yaw_rl_cfg import (
    dhav1w_split_vpies_terrain_yaw_ppo_runner_cfg,
)
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

SUBS = {"flat": SimpleNamespace(), "uneven": SimpleNamespace(), "blocks": SimpleNamespace(max_radius=12.0)}
FLAT, UNEVEN, BLOCKS = range(3)


def _env(cmds, types=None, wz=None):
    n = len(cmds)
    types = types if types is not None else [FLAT] * n
    origins = torch.zeros(n, 3)
    data = SimpleNamespace(root_link_pos_w=origins.clone(),
                           root_link_ang_vel_b=torch.tensor([[0.0, 0.0, w] for w in (wz or [0.0] * n)]))
    robot = SimpleNamespace(data=data)
    terrain = SimpleNamespace(cfg=SimpleNamespace(terrain_generator=SimpleNamespace(sub_terrains=SUBS)),
                              terrain_types=torch.tensor(types))

    class _Scene(SimpleNamespace):
        def __getitem__(self, k):
            return {"robot": robot}[k]

    c = torch.tensor(cmds, dtype=torch.float32)
    return SimpleNamespace(scene=_Scene(terrain=terrain, env_origins=origins), num_envs=n, device="cpu",
                           command_manager=SimpleNamespace(get_command=lambda name: c))


def test_turn_accel_scale():
    cmds = [(6.0, 0.0, 0.0), (6.0, 0.0, 0.3), (2.5, 0.0, 1.0), (4.5, 0.0, 1.0), (6.0, 0.0, -1.0), (0.0, 0.0, 1.5),
            (4.0, 0.0, 1.5), (6.0, 0.0, 1.5)]
    out = xr.turn_accel_scale(_env(cmds), accel_free=2.0, floor=0.25)
    # the 6 m/s^2 command cap tops out at 1/3; the floor binds only past 8 m/s^2
    assert torch.allclose(out, torch.tensor([1.0, 1.0, 0.8, 2.0 / 4.5, 1.0 / 3.0, 1.0, 1.0 / 3.0, 0.25]))


def test_tracking_relaxed_turn_min_with_rough_zone():
    one = lambda env: torch.ones(env.num_envs)  # noqa: E731
    cmds = [(6.0, 0.0, 0.0), (6.0, 0.0, 0.0), (4.5, 0.0, 1.0), (4.0, 0.0, 1.5), (2.5, 0.0, 1.0)]
    out = xr.tracking_relaxed_turn(_env(cmds, types=[FLAT, UNEVEN, FLAT, UNEVEN, UNEVEN]), one,
                                   relax_terrain_scale=0.3, relax_turn_accel_free=2.0, relax_turn_floor=0.25)
    assert torch.allclose(out, torch.tensor([1.0, 0.3, 2.0 / 4.5, 0.3, 0.3]))  # min, not product


def test_track_ang_vel_z_at_speed():
    cmds = [(1.5, 0.0, 1.0), (3.0, 0.0, 1.0), (4.5, 0.0, 1.0), (4.5, 0.0, 1.0), (6.0, 0.0, 0.05), (6.0, 0.0, -0.3)]
    wz = [1.0, 1.0, 1.0, 0.2, 0.0, -0.3]
    out = xr.track_ang_vel_z_at_speed(_env(cmds, wz=wz), "twist", scale=1.0, vx_min=2.0, vx_full=4.0, wz_min=0.1)
    # slow: 0; half ramp; full; 0.8 rad/s short -> 0.2; under wz_min: 0; exact
    assert torch.allclose(out, torch.tensor([0.0, 0.5, 1.0, 0.2, 0.0, 1.0]))


def test_config_changes_against_b3():
    a, b = dhav1w_phase2_split_vpies_terrain_clean_env_cfg(), dhav1w_phase2_split_vpies_terrain_yaw_env_cfg()
    for part in ("observations", "actions", "terminations", "events"):
        assert repr(getattr(a, part)) == repr(getattr(b, part)), part
    assert repr(a.scene.terrain.terrain_generator) == repr(b.scene.terrain.terrain_generator)
    # commands: only the twist turn cap and heading envs
    ta, tb = a.commands["twist"], b.commands["twist"]
    assert repr(a.commands["base_pose"]) == repr(b.commands["base_pose"])
    diff = {f.name for f in dataclasses.fields(ta) if repr(getattr(ta, f.name)) != repr(getattr(tb, f.name))}
    assert diff == {"max_turn_accel", "heading_command", "rel_heading_envs", "ranges"}
    assert tb.max_turn_accel == 6.0 and ta.max_turn_accel == 4.5
    assert tb.heading_command and tb.rel_heading_envs == 0.3 and tb.heading_control_stiffness == 0.5
    assert tb.ranges.heading == (-math.pi, math.pi)
    assert dataclasses.replace(tb.ranges, heading=None) == ta.ranges
    assert tb.ranges.ang_vel_z == (-1.5, 1.5)
    assert 6.0 / 4.0 == 1.5 and 6.0 / 6.0 == 1.0  # full 1.5 rad/s up to 4 m/s, 1.0 at 6 m/s
    # rewards
    assert set(b.rewards) - set(a.rewards) == {"track_ang_vel_z_fast"}
    assert set(a.rewards) <= set(b.rewards)
    changed = {n for n in a.rewards if repr(a.rewards[n]) != repr(b.rewards[n])}
    assert changed == set(_RELAXED_TRACKING) | {"command_overspeed_avg"}
    for n in _RELAXED_TRACKING:
        ra, rb = a.rewards[n], b.rewards[n]
        assert ra.func is xr.tracking_relaxed_zone and rb.func is xr.tracking_relaxed_turn and ra.weight == rb.weight
        pa, pb = dict(ra.params), dict(rb.params)
        assert pa.pop("relax_yaw_threshold") == 0.2 and pa.pop("relax_yaw_scale") == 0.5
        assert pb.pop("relax_turn_accel_free") == 2.0 and pb.pop("relax_turn_floor") == 0.25
        assert pa == pb and pb["relax_terrain_scale"] == 0.3
    assert a.rewards["command_overspeed_avg"].weight == -2.0 and b.rewards["command_overspeed_avg"].weight == -4.0
    assert repr(a.rewards["command_overspeed_avg"].params) == repr(b.rewards["command_overspeed_avg"].params)
    fast = b.rewards["track_ang_vel_z_fast"]
    assert fast.func is xr.track_ang_vel_z_at_speed and fast.weight == 2.0
    assert fast.params == {"command_name": "twist", "scale": 1.0, "vx_min": 2.0, "vx_full": 4.0, "wz_min": 0.1}
    # curriculum: start rows from B3 at 500, flat cap start still 6.0
    pa, pb = a.curriculum["speed_terrain_levels"].params, b.curriculum["speed_terrain_levels"].params
    assert {k for k in pb if repr(pa.get(k)) != repr(pb[k])} == {"start_level_by_column"}
    assert pb["start_level_by_column"] == {"uneven": 13, "potholes": 6, "blocks": 8, "hurdles": 4}
    assert pb["start_cap_by_column"] == {"flat": 6.0}
    assert set(a.curriculum) == set(b.curriculum)
    play = dhav1w_phase2_split_vpies_terrain_yaw_env_cfg(play=True)
    assert play.commands["twist"].heading_command and "track_ang_vel_z_fast" in play.rewards


def test_rl_cfg_is_b3_with_150_iterations_saved_every_50():
    da = dataclasses.asdict(dhav1w_split_vpies_terrain_clean_ppo_runner_cfg())
    db = dataclasses.asdict(dhav1w_split_vpies_terrain_yaw_ppo_runner_cfg())
    assert db.pop("experiment_name") == "mjlab/dhav1w_split_vpies_terrain_yaw"
    assert db.pop("max_iterations") == 150 and db.pop("save_interval") == 50
    for k in ("experiment_name", "max_iterations", "save_interval"):
        da.pop(k)
    assert da == db
