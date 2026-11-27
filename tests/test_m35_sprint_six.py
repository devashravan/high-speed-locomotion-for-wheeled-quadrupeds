"""Stage M.35: ClearStackWheelSpeedSprintSix (csw_sprint6) against csw_sprint, its parent; the motor_heat derating
guard; the stacked-disturbance state saved on resume.

    pytest tests/test_m35_sprint_six.py -q
"""

from __future__ import annotations

import subprocess
from dataclasses import asdict
from types import SimpleNamespace

import pytest
import torch

import xterra_loco.mjlab.tasks.velocity.config.dhav1w  # noqa: F401  (registers the tasks)
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg
from xterra_loco.mjlab.tasks.velocity.mdp import rewards as xr

B = ("xTerra-Mjlab-Velocity-HighSpeedMoeM3bEstV2ContS6SprintTrotStrideLegClearFlyTrotRsiStableFastNoRefLat15SpeedUnlock"
     "Tile40PrivLat12AbsCaps")
S = "H12BlendXml-Dhav1w-Phase1"
SPRINT, SIX = B + "ClearStackWheelSpeedSprint" + S, B + "ClearStackWheelSpeedSprintSix" + S


def _key(t):
    return (t.func, t.weight, repr(t.params))


def test_six_changes_only_its_parts():
    parent, cfg = load_env_cfg(SPRINT), load_env_cfg(SIX)
    a, b = parent.rewards, cfg.rewards
    assert set(b) - set(a) == {"motor_heat"} and not set(a) - set(b)
    assert all(_key(a[k]) == _key(b[k]) for k in a)
    h = b["motor_heat"]
    assert h.func is xr.motor_heat and h.weight == -1.0 and h.params == {"tau_s": 2.0, "safe": 0.5}
    # commands: only the sprint lane's lower bound
    tp, tc = parent.commands["twist"], cfg.commands["twist"]
    assert tp.sprint_range == (3.5, 7.5) and tc.sprint_range == (5.0, 7.5)
    tc.sprint_range = tp.sprint_range
    assert repr(parent.commands) == repr(cfg.commands)
    for part in ("curriculum", "terminations", "events"):
        assert repr(getattr(parent, part)) == repr(getattr(cfg, part)), part
    for g in ("actor", "critic"):
        assert list(parent.observations[g].terms) == list(cfg.observations[g].terms)
    assert asdict(load_rl_cfg(SIX)) == asdict(load_rl_cfg(SPRINT))
    load_env_cfg(SIX, play=True)


def test_terrain_only_bars_and_uneven_tops():
    parent = load_env_cfg(SPRINT).scene.terrain.terrain_generator
    six = load_env_cfg(SIX).scene.terrain.terrain_generator
    assert list(parent.sub_terrains) == list(six.sub_terrains)
    for name in parent.sub_terrains:
        if name not in ("bars", "uneven"):
            assert repr(parent.sub_terrains[name]) == repr(six.sub_terrains[name]), name
    assert six.sub_terrains["bars"].height_range == (0.03, 0.12)
    assert six.sub_terrains["uneven"].height_range == (0.02, 0.10)
    assert six.sub_terrains["uneven"].pothole_depth_range == (0.0, 0.10)
    # the parent's generator is not changed by building this stage
    assert parent.sub_terrains["bars"].height_range == (0.03, 0.15)
    assert load_env_cfg(SPRINT).scene.terrain.terrain_generator.sub_terrains["uneven"].pothole_depth_range == (0.0, 0.12)
    rows = {k: getattr(six, k) for k in ("num_rows", "num_cols", "size", "curriculum")}
    assert rows == {k: getattr(parent, k) for k in rows}


def _heat_env(n=1, j=2):
    return SimpleNamespace(step_dt=0.02, episode_length_buf=torch.full((n,), 10), scene={"robot": None})


def _run(env, uses, monkeypatch):
    it = iter(uses)
    monkeypatch.setattr(xr, "dc_torque_use", lambda env_, asset, ids: next(it))
    sel = SimpleNamespace(name="robot", joint_ids=slice(None))
    return [xr.motor_heat(env, tau_s=2.0, safe=0.5, asset_cfg=sel) for _ in uses]


def test_motor_heat_pinned_motor_costs_one(monkeypatch):
    env = _heat_env()
    out = _run(env, [torch.tensor([[1.0, 0.3]])] * 1000, monkeypatch)  # 20 s
    assert abs(float(out[-1]) - 1.0) < 1e-3  # pinned motor -> 1, the 30 % motor -> 0


def test_motor_heat_brief_saturation_is_free(monkeypatch):
    env = _heat_env()
    _run(env, [torch.tensor([[0.55, 0.0]])] * 500, monkeypatch)  # settle at h = 0.30
    out = _run(env, [torch.tensor([[1.0, 0.0]])] * 15, monkeypatch)  # 0.3 s at full use
    assert float(env._xt_motor_heat[0, 0]) < 0.45 and float(out[-1]) == 0.0


def test_motor_heat_sustained_71_percent_is_the_margin(monkeypatch):
    env = _heat_env()
    out = _run(env, [torch.tensor([[0.70, 0.73]])] * 1000, monkeypatch)
    assert float(env._xt_motor_heat[0, 0]) < 0.5 < float(env._xt_motor_heat[0, 1])
    assert 0.0 < float(out[-1]) < 0.1


def test_motor_heat_restarts_cool(monkeypatch):
    env = _heat_env()
    _run(env, [torch.tensor([[1.0, 1.0]])] * 500, monkeypatch)
    env.episode_length_buf = torch.ones(1)
    out = _run(env, [torch.tensor([[1.0, 1.0]])], monkeypatch)
    assert float(out[0]) == 0.0 and float(env._xt_motor_heat.abs().max()) == 0.0


def test_runner_saves_stack_state():
    from xterra_loco.mjlab.rl import runner as rn

    assert rn._CURRICULUM_PREFIXES == ("_xt_speed", "_xt_stack")
    env = SimpleNamespace(_xt_speed_cap_x=6.2, _xt_stack={"level": 0.7, "n": 3.0, "k": 2.0},
                          _xt_stack_scale=torch.zeros(4), _xt_motor_heat=torch.zeros(4, 16), other=1)
    state = rn.XTerraOnPolicyRunner._curriculum_state(SimpleNamespace(env=env))
    assert set(state) == {"_xt_speed_cap_x", "_xt_stack", "_xt_stack_scale"}
    assert state["_xt_stack"]["level"] == 0.7


def test_queue_resumes_csw_sprint_10000():
    out = subprocess.run(["bash", "scripts/mjlab/queue_stages.sh", "csw_sprint6"], capture_output=True, text=True,
                         check=True, env={"DRY_RUN": "1", "PATH": "/usr/bin:/bin"}).stdout
    assert "ClearStackWheelSpeedSprintSixH12BlendXml" in out and "--run_name csw_sprint6" in out
    assert "--load_run 2026-11-27_03-21-33_csw_sprint --checkpoint model_10000.pt" in out


def test_live_env_builds_and_steps():
    from mjlab.envs import ManagerBasedRlEnv

    cfg = load_env_cfg(SIX)
    cfg.scene.num_envs = 16
    env = ManagerBasedRlEnv(cfg=cfg, device="cpu")
    try:
        env.reset()
        for _ in range(3):
            env.step(torch.zeros(env.num_envs, env.action_manager.total_action_dim))
        t = env.reward_manager.get_term_cfg("motor_heat")
        out = t.func(env, **t.params)
        assert out.shape == (env.num_envs,) and torch.isfinite(out).all() and (out >= 0).all()
        assert env._xt_motor_heat.shape == (env.num_envs, 16)
    finally:
        env.close()
