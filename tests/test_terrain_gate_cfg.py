"""Exp B3e "terrain, yaw gate": yaw_gated, its nesting inside
tracking_relaxed_turn, and the config's changes against B3d (no simulator)."""

import dataclasses
import math
from types import SimpleNamespace

import torch

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase2_env_cfg_split_vpies_terrain_gate import (
    dhav1w_phase2_split_vpies_terrain_gate_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase2_env_cfg_split_vpies_terrain_turn import (
    dhav1w_phase2_split_vpies_terrain_turn_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.split_vpies_terrain_gate_rl_cfg import (
    dhav1w_split_vpies_terrain_gate_ppo_runner_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.split_vpies_terrain_turn_rl_cfg import (
    dhav1w_split_vpies_terrain_turn_ppo_runner_cfg,
)
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

GATED = ("track_lin_vel_x", "track_lin_vel_x_lin", "track_avg_lin_vel_xy")


def _env(cmds, wz, types=None):
    n = len(cmds)
    origins = torch.zeros(n, 3)
    data = SimpleNamespace(root_link_ang_vel_b=torch.tensor([[0.0, 0.0, w] for w in wz]),
                           root_link_pos_w=origins.clone())
    robot = SimpleNamespace(data=data)
    subs = {"flat": SimpleNamespace(), "uneven": SimpleNamespace()}
    terrain = SimpleNamespace(cfg=SimpleNamespace(terrain_generator=SimpleNamespace(sub_terrains=subs)),
                              terrain_types=torch.tensor(types or [0] * n))

    class _Scene(SimpleNamespace):
        def __getitem__(self, k):
            return {"robot": robot}[k]

    c = torch.tensor(cmds, dtype=torch.float32)
    return SimpleNamespace(scene=_Scene(terrain=terrain, env_origins=origins), num_envs=n, device="cpu",
                           command_manager=SimpleNamespace(get_command=lambda name: c))


def test_yaw_gated():
    one = lambda env: torch.ones(env.num_envs)  # noqa: E731
    cmds = [(6.0, 0.0, 0.0),   # straight: 1
            (6.0, 0.0, 0.3),   # 1.8 m/s^2, gentle: 1 even with no turn
            (4.0, 0.0, 1.5),   # hard, not turning (0.4): ~0
            (4.0, 0.0, 1.5),   # hard, turning 1.2: exp(-(0.3/0.45)^2)
            (2.0, 0.0, 1.5),   # hard, exact: 1
            (4.0, 0.0, -1.5)]  # sign: -1.2 on -1.5
    wz = [0.0, 0.0, 0.4, 1.2, 1.5, -1.2]
    out = xr.yaw_gated(_env(cmds, wz), one, gate_accel_min=2.0, gate_sigma_frac=0.3, gate_sigma_min=0.15)
    g = math.exp(-(0.3 / 0.45) ** 2)
    assert torch.allclose(out, torch.tensor([1.0, 1.0, math.exp(-(1.1 / 0.45) ** 2), g, 1.0, g]), atol=1e-6)
    assert out[2] < 0.01


def test_yaw_gated_sigma_floor():
    one = lambda env: torch.ones(env.num_envs)  # noqa: E731
    out = xr.yaw_gated(_env([(8.0, 0.0, 0.3)], [0.15]), one, gate_accel_min=2.0, gate_sigma_frac=0.3,
                       gate_sigma_min=0.15)
    assert torch.allclose(out, torch.tensor([math.exp(-1.0)]))  # sigma = max(0.09, 0.15)


def test_nested_in_tracking_relaxed_turn():
    """The config's nesting: tracking_relaxed_turn(relax_func=yaw_gated, gate_func=term)."""
    term = lambda env, k: torch.full((env.num_envs,), k)  # noqa: E731
    cmds = [(4.0, 0.0, 1.5), (4.0, 0.0, 1.5), (6.0, 0.0, 0.0)]
    out = xr.tracking_relaxed_turn(_env(cmds, [0.4, 1.5, 0.0]), xr.yaw_gated, relax_terrain_scale=0.3,
                                   relax_turn_accel_free=2.0, relax_turn_floor=0.25, gate_func=term,
                                   gate_accel_min=2.0, gate_sigma_frac=0.3, gate_sigma_min=0.15, k=2.0)
    assert torch.allclose(out, torch.tensor([2.0 / 3.0 * math.exp(-(1.1 / 0.45) ** 2), 2.0 / 3.0, 2.0]), atol=1e-6)


def test_config_changes_against_b3d():
    a, b = dhav1w_phase2_split_vpies_terrain_turn_env_cfg(), dhav1w_phase2_split_vpies_terrain_gate_env_cfg()
    for part in ("observations", "actions", "terminations", "events"):
        assert repr(getattr(a, part)) == repr(getattr(b, part)), part
    assert repr(a.scene.terrain.terrain_generator) == repr(b.scene.terrain.terrain_generator)
    ta, tb = a.commands["twist"], b.commands["twist"]
    diff = {f.name for f in dataclasses.fields(ta) if repr(getattr(ta, f.name)) != repr(getattr(tb, f.name))}
    assert diff == {"rel_turn_ladder_envs", "turn_ladder_v_start"}
    assert tb.rel_turn_ladder_envs == 0.15 and tb.turn_ladder_v_start == 3.0
    assert set(a.rewards) == set(b.rewards)
    changed = {n for n in a.rewards if repr(a.rewards[n]) != repr(b.rewards[n])}
    assert changed == set(GATED)
    for n in GATED:
        ra, rb = a.rewards[n], b.rewards[n]
        assert ra.func is rb.func is xr.tracking_relaxed_turn and ra.weight == rb.weight
        pa, pb = dict(ra.params), dict(rb.params)
        assert pb.pop("relax_func") is xr.yaw_gated and pb.pop("gate_func") is pa.pop("relax_func")
        assert {k: pb.pop(k) for k in ("gate_accel_min", "gate_sigma_frac", "gate_sigma_min")} == \
            {"gate_accel_min": 2.0, "gate_sigma_frac": 0.3, "gate_sigma_min": 0.15}
        assert pa == pb
    assert set(a.curriculum) == set(b.curriculum)
    la, lb = a.curriculum["turn_ladder"].params, b.curriculum["turn_ladder"].params
    assert {k for k in lb if la[k] != lb[k]} == {"up_rel_err", "down_rel_err"}
    assert lb["up_rel_err"] == 0.4 and lb["down_rel_err"] == 0.6 and lb["v_min"] == 2.5 and lb["v_max"] == 6.0
    pa, pb = a.curriculum["speed_terrain_levels"].params, b.curriculum["speed_terrain_levels"].params
    assert {k for k in pb if repr(pa.get(k)) != repr(pb[k])} == {"start_level_by_column"}
    assert pb["start_level_by_column"] == {"uneven": 13, "potholes": 6, "blocks": 8, "hurdles": 4}
    assert pb["start_cap_by_column"] == {"flat": 6.0}
    play = dhav1w_phase2_split_vpies_terrain_gate_env_cfg(play=True)
    assert play.rewards["track_lin_vel_x"].params["relax_func"] is xr.yaw_gated
    assert play.commands["twist"].rel_turn_ladder_envs == 0.0


def test_rl_cfg_is_b3d_with_its_own_experiment():
    da = dataclasses.asdict(dhav1w_split_vpies_terrain_turn_ppo_runner_cfg())
    db = dataclasses.asdict(dhav1w_split_vpies_terrain_gate_ppo_runner_cfg())
    assert db.pop("experiment_name") == "mjlab/dhav1w_split_vpies_terrain_gate"
    da.pop("experiment_name")
    assert da == db and db["max_iterations"] == 150 and db["save_interval"] == 50
