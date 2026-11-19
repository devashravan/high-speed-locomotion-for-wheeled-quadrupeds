"""SprintTrotStrideLegClearFlyTrot: task diff vs ToGait, the exploration
runner cfg, and the sprint fade of lin_vel_z (CPU).

    pytest tests/test_leg_clear_fly_trot.py -q
"""

from __future__ import annotations

from types import SimpleNamespace

import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls

from test_sprint import _norm
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import moe_fly_trot_explore_rl_cfg as rx
from xterra_loco.mjlab.tasks.velocity.config.dhav1w import sprint_trot_stride_leg_clear_fly_trot_h12_env_cfg as ft
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

TO_GAIT = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearToGaitH12BlendXml-Dhav1w-Phase1"
LEG_CLEAR = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearH12BlendXml-Dhav1w-Phase1"
FLY = "xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotH12BlendXml-Dhav1w-Phase1"
RELAXED = {"wheel_air_dwell", "wheel_contact_cycles"}
CHANGED = RELAXED | {"lin_vel_z"} | set(ft._TERRAIN_KEYS)


def test_fly_trot_task_changes_only_what_it_says():
    env, ref = load_env_cfg(FLY), load_env_cfg(TO_GAIT)
    for k in ("observations", "actions", "terminations", "curriculum", "commands", "events", "scene", "sim"):
        assert _norm(getattr(env, k)) == _norm(getattr(ref, k)), k
    assert (env.decimation, env.episode_length_s) == (ref.decimation, ref.episode_length_s)
    assert load_runner_cls(FLY) is load_runner_cls(TO_GAIT)

    assert set(env.rewards) == set(ref.rewards)
    for name in set(ref.rewards) - CHANGED:
        assert _norm(env.rewards[name]) == _norm(ref.rewards[name]), name

    # 1. flight terms off at a sprint command on the fly terrains, unchanged inside
    for name in RELAXED:
        t, r = env.rewards[name], ref.rewards[name]
        assert t.func is xr.speed_terrain_relaxed and t.weight == r.weight
        assert t.params["_inner"] == f"{r.func.__module__}.{r.func.__name__}"
        assert (t.params["_v0"], t.params["_v1"], t.params["_relax"], t.params["_terrains"]) == (4.5, 5.5, 1.0, ft.FLY_TERRAINS)
        assert _norm({k: v for k, v in t.params.items() if not k.startswith("_")}) == _norm(r.params)
    lz, lr = env.rewards["lin_vel_z"], ref.rewards["lin_vel_z"]
    assert lz.func is xr.speed_relaxed_two_stage and lr.func is xr.speed_relaxed and lz.weight == lr.weight
    extra = {k: lz.params[k] for k in ("_v2", "_v3", "_relax2")}
    assert extra == {"_v2": 4.5, "_v3": 5.5, "_relax2": 1.0 - lr.params["_relax"]}
    assert _norm({k: v for k, v in lz.params.items() if k not in extra}) == _norm(lr.params)

    # 2. gait terms on every fly terrain, otherwise as ToGait
    for name, key in ft._TERRAIN_KEYS.items():
        t, r = dict(env.rewards[name].params), dict(ref.rewards[name].params)
        assert r[key] == ("flat",) and t.pop(key) == ft.FLY_TERRAINS
        r.pop(key)
        assert _norm(t) == _norm(r) and env.rewards[name].func is ref.rewards[name].func, name

    # 3. gait pay doubled
    for name, w in (("sprint_flight_time_to", ft.FLIGHT_WEIGHT), ("sprint_stride_period_to", ft.PERIOD_WEIGHT)):
        assert env.rewards[name].weight == w == 2 * ref.rewards[name].weight
    for name in set(ft._TERRAIN_KEYS) - {"sprint_flight_time_to", "sprint_stride_period_to"}:
        assert env.rewards[name].weight == ref.rewards[name].weight

    # blocks and drop stay out; the parent config is not edited in place
    assert not {"blocks", "drop"} & set(ft.FLY_TERRAINS)
    assert set(ft.FLY_TERRAINS) <= set(env.scene.terrain.terrain_generator.sub_terrains)
    assert load_env_cfg(TO_GAIT).rewards["wheel_air_dwell"].func is xr.wheel_air_dwell


def test_fly_trot_rl_cfg_changes_only_exploration():
    cfg, ref = load_rl_cfg(FLY), load_rl_cfg(LEG_CLEAR)
    assert (cfg.algorithm.leg_std_max, cfg.algorithm.entropy_coef) == (rx.LEG_STD_MAX, rx.ENTROPY_COEF) == (0.40, 0.002)
    assert (ref.algorithm.leg_std_max, ref.algorithm.entropy_coef) == (0.30, 0.001)
    assert cfg.algorithm.wheel_std_max == ref.algorithm.wheel_std_max
    assert rx.LEG_STD_MAX <= cfg.actor.distribution_cfg["std_range"][1]
    cfg.algorithm.leg_std_max, cfg.algorithm.entropy_coef = ref.algorithm.leg_std_max, ref.algorithm.entropy_coef
    assert _norm(cfg) == _norm(ref)  # network, PPO and everything else as LegClear: model_35900 resumes


def test_fly_trot_play_builds():
    play = load_env_cfg(FLY, play=True)
    assert play.rewards["sprint_flight_time_to"].weight == ft.FLIGHT_WEIGHT


def test_lin_vel_z_fades_to_zero_at_sprint():
    """lin_vel_z keeps LegClear's 0.5 at 4.2 m/s and is off from 5.5 m/s."""
    lz = load_env_cfg(FLY).rewards["lin_vel_z"]
    cmd = torch.tensor([[0.0, 0, 0], [3.2, 0, 0], [4.2, 0, 0], [4.5, 0, 0], [5.0, 0, 0], [5.5, 0, 0], [6.5, 0, 0]])
    env = SimpleNamespace(command_manager=SimpleNamespace(get_command=lambda name: cmd))
    p = {k: v for k, v in lz.params.items() if k.startswith("_")}
    p["_inner"] = f"{__name__}._ones"
    out = xr.speed_relaxed_two_stage(env, **p)
    assert out.tolist() == pytest.approx([1.0, 1.0, 0.5, 0.5, 0.25, 0.0, 0.0])


def _ones(env):
    return torch.ones(env.command_manager.get_command("twist").shape[0])
