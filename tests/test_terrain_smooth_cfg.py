"""Exp B2 "terrain, smooth": the new reward terms (roll_sin2, track_bias_avg,
front_hip_splay, terrain_only) and the config's changes against B1c (no
simulator)."""

import dataclasses
import math
from types import SimpleNamespace

import torch

from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase2_env_cfg_split_vpies_terrain_relaxed import _RELAXED_TRACKING
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase2_env_cfg_split_vpies_terrain_safe import (
    dhav1w_phase2_split_vpies_terrain_safe_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.phase2_env_cfg_split_vpies_terrain_smooth import (
    dhav1w_phase2_split_vpies_terrain_smooth_env_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.split_vpies_terrain_safe_rl_cfg import (
    dhav1w_split_vpies_terrain_safe_ppo_runner_cfg,
)
from xterra_loco.mjlab.tasks.velocity.config.dhav1w.split_vpies_terrain_smooth_rl_cfg import (
    dhav1w_split_vpies_terrain_smooth_ppo_runner_cfg,
)
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

NAMES = ["flat", "uneven"]


def _env(n=2, cmd=(3.0, 0.0, 0.0), types=None, grav_y=0.0, wz=0.0, vy=0.0, hip=(0.0, 0.0), since=5.0, ep=100):
    data = SimpleNamespace(
        projected_gravity_b=torch.tensor([[0.0, grav_y, -1.0]] * n),
        root_link_ang_vel_b=torch.tensor([[0.0, 0.0, wz]] * n),
        root_link_lin_vel_b=torch.tensor([[cmd[0], vy, 0.0]] * n),
        joint_pos=torch.tensor([list(hip)] * n),
        default_joint_pos=torch.zeros(n, 2),
    )
    robot = SimpleNamespace(data=data)
    terrain = SimpleNamespace(cfg=SimpleNamespace(terrain_generator=SimpleNamespace(sub_terrains={k: None for k in NAMES})),
                              terrain_types=torch.tensor(types if types is not None else [0] * n))

    class _Scene(SimpleNamespace):
        def __getitem__(self, k):
            return {"robot": robot}[k]

    c = torch.tensor([list(cmd)] * n)
    term = SimpleNamespace(time_since_resample=torch.full((n,), since))
    return SimpleNamespace(scene=_Scene(terrain=terrain), num_envs=n, device="cpu", step_dt=0.02,
                           episode_length_buf=torch.full((n,), ep),
                           command_manager=SimpleNamespace(get_command=lambda name: c, get_term=lambda name: term))


def test_roll_sin2():
    out = xr.roll_sin2(_env(grav_y=math.sin(math.radians(10))))
    assert torch.allclose(out, torch.full((2,), math.sin(math.radians(10)) ** 2))


def test_track_bias_ema_dead_zone_and_warmup():
    env = _env(wz=0.11)  # steady 0.11 rad/s offset on a straight command
    for _ in range(200):
        out = xr.track_bias_avg(env, "twist", "yaw", dead_zone=0.01)
    assert torch.allclose(out, torch.full((2,), 0.10), atol=1e-4)
    env2 = _env(wz=0.11, since=0.5)  # inside the warm-up after a resample
    assert torch.all(xr.track_bias_avg(env2, "twist", "yaw", dead_zone=0.01) == 0)
    env3 = _env(vy=0.015)  # under the lateral dead zone
    for _ in range(200):
        out = xr.track_bias_avg(env3, "twist", "y", dead_zone=0.02)
    assert torch.all(out == 0)


def test_track_bias_restarts_on_new_episode():
    env = _env(wz=0.5)
    for _ in range(100):
        xr.track_bias_avg(env, "twist", "yaw")
    env.episode_length_buf[:] = 1
    env.scene["robot"].data.root_link_ang_vel_b[:, 2] = 0.0
    out = xr.track_bias_avg(env, "twist", "yaw")
    assert torch.all(out == 0)  # mean restarted from the current (zero) error


def _hip_cfg():
    return SimpleNamespace(name="robot", joint_ids=[0, 1])


def test_front_hip_splay_outward_only():
    tol = 0.035
    # FL +0.10 (out), FR -0.10 (out): both charged
    out = xr.front_hip_splay(_env(hip=(0.10, -0.10)), "twist", _hip_cfg(), tol=tol)
    assert torch.allclose(out, torch.full((2,), 2 * (0.10 - tol)))
    # FL -0.10 (in), FR +0.10 (in): free
    assert torch.all(xr.front_hip_splay(_env(hip=(-0.10, 0.10)), "twist", _hip_cfg(), tol=tol) == 0)


def test_front_hip_splay_gates():
    hip = (0.2, -0.2)
    assert torch.all(xr.front_hip_splay(_env(cmd=(3.0, 0.0, 0.8), hip=hip), "twist", _hip_cfg()) == 0)  # turn
    assert torch.all(xr.front_hip_splay(_env(cmd=(3.0, 0.5, 0.0), hip=hip), "twist", _hip_cfg()) == 0)  # sidestep
    assert torch.all(xr.front_hip_splay(_env(cmd=(0.5, 0.0, 0.0), hip=hip), "twist", _hip_cfg()) == 0)  # slow
    assert torch.all(xr.front_hip_splay(_env(cmd=(-3.0, 0.0, 0.0), hip=hip), "twist", _hip_cfg()) == 0)  # backward


def test_terrain_only():
    env = _env(n=3, types=[0, 1, 1])
    out = xr.terrain_only(env, lambda env, k: torch.full((env.num_envs,), k), k=4.0)
    assert out.tolist() == [0.0, 4.0, 4.0]


def test_config_changes_against_b1c():
    a, b = dhav1w_phase2_split_vpies_terrain_safe_env_cfg(), dhav1w_phase2_split_vpies_terrain_smooth_env_cfg()
    for part in ("observations", "actions", "terminations", "events", "commands"):
        assert repr(getattr(a, part)) == repr(getattr(b, part)), part
    assert repr(a.scene.terrain.terrain_generator) == repr(b.scene.terrain.terrain_generator)
    new = set(b.rewards) - set(a.rewards)
    assert new == {"roll_attitude", "track_bias_yaw", "track_bias_y", "front_hip_splay",
                   "action_rate_terrain", "smoothness_terrain", "ang_vel_xy_terrain"}
    assert set(a.rewards) <= set(b.rewards)
    changed = {n for n in a.rewards if repr(a.rewards[n]) != repr(b.rewards[n])}
    assert changed == set(_RELAXED_TRACKING)
    for n in _RELAXED_TRACKING:
        assert b.rewards[n].params["relax_terrain_scale"] == 0.3
        assert b.rewards[n].params["relax_yaw_scale"] == 0.5
        assert a.rewards[n].params["relax_terrain_scale"] == 0.5
    R = b.rewards
    assert R["roll_attitude"].weight == -30.0
    assert R["track_bias_yaw"].weight == -3.0 and R["track_bias_y"].weight == -3.0
    assert R["front_hip_splay"].weight == -2.0 and R["front_hip_splay"].params["tol"] == 0.035
    for name, base, w in (("action_rate_terrain", "action_rate", -0.01), ("smoothness_terrain", "smoothness", -0.005),
                          ("ang_vel_xy_terrain", "ang_vel_xy", -0.1)):
        assert R[name].func is xr.terrain_only and R[name].weight == w
        assert R[name].params["terrain_func"] is a.rewards[base].func
        assert R[name].params["terrain_free_columns"] == ("flat",)
    pa, pb = a.curriculum["speed_terrain_levels"].params, b.curriculum["speed_terrain_levels"].params
    assert {k for k in pb if repr(pa.get(k)) != repr(pb[k])} == {"start_level_by_column", "start_cap_by_column"}
    assert pb["start_level_by_column"] == {"uneven": 14, "potholes": 8, "blocks": 9, "hurdles": 5}
    assert pb["start_cap_by_column"] == {"flat": 6.0}
    play = dhav1w_phase2_split_vpies_terrain_smooth_env_cfg(play=True)
    assert "roll_attitude" in play.rewards


def test_rl_cfg_is_b1c_with_its_own_experiment():
    da = dataclasses.asdict(dhav1w_split_vpies_terrain_safe_ppo_runner_cfg())
    db = dataclasses.asdict(dhav1w_split_vpies_terrain_smooth_ppo_runner_cfg())
    assert db.pop("experiment_name") == "mjlab/dhav1w_split_vpies_terrain_smooth"
    da.pop("experiment_name")
    assert da == db
